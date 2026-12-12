"""Score exported charger findings against independently reviewed evidence."""
import argparse
import base64
import binascii
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from .iot_acn import replay_session as replay_acn_session
from .iot_ocpp import replay_ocpp_content
from .iot_replay import MAX_POLICY_BYTES, MAX_UPLOAD_BYTES, ConnectorThresholds, ReplayPolicy, Thresholds, replay_content


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["device_fault", "transaction_mismatch", "meter_decrease",
                  "current_while_idle", "telemetry_gap", "voltage_out_of_range", "current_out_of_range"]
    charger_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,48}$")
    connector: int = Field(ge=0, le=255)
    input_line: int = Field(ge=1)
    timestamp: AwareDatetime | None

    def key(self):
        return self.kind, self.charger_id, self.connector, self.input_line, self.timestamp


class ReviewedReplay(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input: Path
    input_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    input_format: Literal["jsonl", "csv", "ocpp16", "acn_csv"]
    policy: ReplayPolicy | None = None
    expected: list[Evidence]
    source_group: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


class ReviewSuite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    manifests: list[Path] = Field(min_length=1)


class ReviewPacket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    manifest: ReviewedReplay
    log_base64: str = Field(max_length=4 * ((MAX_UPLOAD_BYTES + 2) // 3))


class ThresholdCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    defaults: Thresholds | None = None
    connectors: list[ConnectorThresholds] = Field(default_factory=list, max_length=32)

    def apply(self, baseline):
        baseline = baseline or ReplayPolicy()
        overrides = {(row.charger_id, row.connector): row for row in self.connectors}
        if len(overrides) != len(self.connectors):
            raise ValueError("Cấu hình thử nghiệm lặp đầu sạc")
        original = {(row.charger_id, row.connector): row for row in baseline.connectors}
        original.update(overrides)
        defaults = baseline.defaults.model_dump()
        if self.defaults is not None:
            defaults.update(self.defaults.model_dump(exclude_unset=True))
        return ReplayPolicy.model_validate({
            **baseline.model_dump(),
            "defaults": defaults,
            "connectors": [item.model_dump() for item in original.values()],
        })


def evaluate_packet(body):
    packet = ReviewPacket.model_validate_json(body)
    try:
        content = base64.b64decode(packet.log_base64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Nội dung log Base64 không hợp lệ") from exc
    return evaluate_content(packet.manifest, content)


def observations(report):
    for row in report["findings"]:
        kind = row["kind"]
        if kind == "reported_fault":
            if report["input_format"] == "ocpp16":
                continue
            kind = "device_fault"
        yield evidence_from_row(kind, row)
    for row in report.get("ocpp_fault_notifications", []):
        yield evidence_from_row("device_fault", row)
    for check in report.get("ocpp_transaction_meter_checks", []):
        for row in check["issues"]:
            yield evidence_from_row("transaction_mismatch", {**row, "charger_id": check["charger_id"]})


def evidence_from_row(kind, row):
    return Evidence(kind=kind, charger_id=row["charger_id"], connector=row["connector"],
                    input_line=row["input_line"], timestamp=row["timestamp"])


def evaluate(manifest_path, candidate=None):
    definition = manifest_path.read_bytes()
    manifest = ReviewedReplay.model_validate_json(definition)
    if candidate is not None:
        manifest = manifest.model_copy(update={"policy": candidate.apply(manifest.policy)})
    path = manifest_path.parent / manifest.input
    with path.open("rb") as stream:
        content = stream.read(MAX_UPLOAD_BYTES + 1)
    return {**evaluate_content(manifest, content), "manifest_sha256": hashlib.sha256(definition).hexdigest()}


def evaluate_content(manifest, content):
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Tệp vượt giới hạn 1 MiB của Agent Office")
    if hashlib.sha256(content).hexdigest() != manifest.input_sha256:
        raise ValueError("SHA-256 của tệp không khớp bản đã rà soát")
    expected = {item.key(): item for item in manifest.expected}
    if len(expected) != len(manifest.expected):
        raise ValueError("Nhãn bằng chứng bị trùng")
    if manifest.input_format == "ocpp16":
        report = replay_ocpp_content(content, manifest.policy)
    elif manifest.input_format == "acn_csv":
        report = replay_acn_session(content, manifest.policy)
    else:
        report = replay_content(content, manifest.policy, manifest.input_format)
    actual = {item.key(): item for item in observations(report)}
    matched = expected.keys() & actual.keys()
    expected_counts = Counter(key[0] for key in expected)
    actual_counts = Counter(key[0] for key in actual)
    matched_counts = Counter(key[0] for key in matched)

    def difference(first, second):
        keys = sorted(first.keys() - second.keys(), key=lambda key: (key[3], key[0], key[1], key[2], str(key[4])))
        return [first[key].model_dump(mode="json") for key in keys]

    return {
        "input_sha256": manifest.input_sha256, "input_format": manifest.input_format,
        "source_group": manifest.source_group,
        **score(len(expected), len(actual), len(matched)),
        "by_kind": {kind: score(expected_counts[kind], actual_counts[kind], matched_counts[kind])
                    for kind in sorted(expected_counts.keys() | actual_counts.keys())},
        "missing": difference(expected, actual), "unexpected": difference(actual, expected),
    }


def score(expected, observed, matched):
    return {
        "expected_count": expected, "observed_count": observed, "true_positive": matched,
        "false_negative": expected - matched, "false_positive": observed - matched,
        "precision": matched / observed if observed else None,
        "recall": matched / expected if expected else None,
    }


def evaluate_suite(path, candidate=None):
    suite = ReviewSuite.model_validate_json(path.read_bytes())
    reports = []
    digests = set()
    kinds = {}
    for entry in suite.manifests:
        try:
            report = evaluate(path.parent / entry, candidate)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{entry}: {exc}") from exc
        digest = report["input_sha256"]
        if digest in digests:
            raise ValueError(f"{entry}: SHA-256 đã xuất hiện trong bộ đánh giá")
        digests.add(digest)
        reports.append({"manifest": str(entry), **report})
        for kind, metrics in report["by_kind"].items():
            kinds.setdefault(kind, []).append(metrics)

    def aggregate(rows):
        return score(*(sum(row[field] for row in rows)
                       for field in ("expected_count", "observed_count", "true_positive")))

    return {"logs": len(reports), **aggregate(reports),
            "by_kind": {kind: aggregate(kinds[kind]) for kind in sorted(kinds)},
            "reports": reports}


def compare_suite(path, candidate):
    baseline = evaluate_suite(path)
    trial = evaluate_suite(path, candidate)

    def provenance(report):
        return [(row["input_sha256"], row["manifest_sha256"]) for row in report["reports"]]

    if provenance(baseline) != provenance(trial):
        raise ValueError("Hai lượt chấm không dùng cùng bộ log và nhãn")

    def delta(previous, new):
        return {field: new.get(field, 0) - previous.get(field, 0)
                for field in ("true_positive", "false_negative", "false_positive")}

    kinds = baseline["by_kind"].keys() | trial["by_kind"].keys()
    return {
        "baseline": baseline, "candidate": trial,
        "threshold_candidate": candidate.model_dump(mode="json", exclude_none=True, exclude_unset=True),
        "delta": delta(baseline, trial),
        "delta_by_kind": {kind: delta(baseline["by_kind"].get(kind, {}), trial["by_kind"].get(kind, {}))
                          for kind in sorted(kinds)},
    }


def validate_candidate(tuning_path, holdout_path, candidate):
    tuning = compare_suite(tuning_path, candidate)
    holdout = compare_suite(holdout_path, candidate)
    tuning_rows = tuning["baseline"]["reports"]
    holdout_rows = holdout["baseline"]["reports"]
    tuning_digests = {row["input_sha256"] for row in tuning_rows}
    holdout_digests = {row["input_sha256"] for row in holdout_rows}
    if tuning_digests & holdout_digests:
        raise ValueError("Bộ chọn ngưỡng và bộ kiểm chứng có log trùng SHA-256")
    tuning_groups = {row["source_group"] for row in tuning_rows if row["source_group"]}
    holdout_groups = {row["source_group"] for row in holdout_rows if row["source_group"]}
    if tuning_groups & holdout_groups:
        raise ValueError("Bộ chọn ngưỡng và bộ kiểm chứng trùng nhóm nguồn")
    return {
        "tuning": tuning, "holdout": holdout,
        "split_check": {
            "tuning_logs": len(tuning_rows), "holdout_logs": len(holdout_rows),
            "tuning_logs_with_source_group": sum(bool(row["source_group"]) for row in tuning_rows),
            "holdout_logs_with_source_group": sum(bool(row["source_group"]) for row in holdout_rows),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--suite", action="store_true", help="Evaluate a list of review manifests")
    parser.add_argument("--compare", type=Path, help="Compare a threshold candidate on the same suite")
    parser.add_argument("--holdout", type=Path, help="Also evaluate an independent suite")
    args = parser.parse_args()
    if args.compare and not args.suite:
        parser.error("--compare cần --suite")
    if args.holdout and not args.compare:
        parser.error("--holdout cần --compare")
    try:
        if args.compare:
            with args.compare.open("rb") as stream:
                raw = stream.read(MAX_POLICY_BYTES + 1)
            if len(raw) > MAX_POLICY_BYTES:
                raise ValueError("Cấu hình thử nghiệm vượt quá 4 KiB")
            candidate = ThresholdCandidate.model_validate_json(raw)
            report = (validate_candidate(args.manifest, args.holdout, candidate)
                      if args.holdout else compare_suite(args.manifest, candidate))
        else:
            report = evaluate_suite(args.manifest) if args.suite else evaluate(args.manifest)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    scored = (report["holdout"]["candidate"] if args.holdout
              else report["candidate"] if args.compare else report)
    return int(bool(scored["false_negative"] or scored["false_positive"]))


if __name__ == "__main__":
    raise SystemExit(main())
