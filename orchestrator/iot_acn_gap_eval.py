"""Check gap detection after controlled sample deletion in an ACN session."""
import argparse
import csv
import io
import json
from datetime import datetime
from pathlib import Path

from .iot_acn import read_content, replay_session
from .iot_replay import ReplayPolicy, Thresholds


def evaluate(content, spans, limit=90):
    policy = ReplayPolicy(defaults=Thresholds(max_gap_seconds=limit))
    original = replay_session(content, policy)
    physical = io.BytesIO(content).readlines()
    spans = sorted(spans)
    if not spans:
        raise ValueError("Cần ít nhất một đoạn để tạo thử khoảng trống")
    removed = set()
    previous_end = 0
    for start, count in spans:
        if count < 1 or start < 3 or start + count > len(physical):
            raise ValueError("Đoạn bỏ mẫu phải có hai dòng đo giữ lại ở hai phía")
        if start <= previous_end + 1:
            raise ValueError("Các đoạn bỏ mẫu cần tách nhau bởi ít nhất một mẫu giữ lại")
        removed.update(range(start, start + count))
        previous_end = start + count - 1

    data = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    timestamps = {line: datetime.fromisoformat(row[""]) for line, row in enumerate(data, 2)}
    kept = [line for line in range(1, len(physical) + 1) if line not in removed]
    simulated = replay_session(b"".join(physical[line - 1] for line in kept), policy)
    def compare(report, source_lines):
        expected = {
            end: seconds
            for start, end in zip(source_lines, source_lines[1:])
            if (seconds := (timestamps[end] - timestamps[start]).total_seconds()) > limit
        }
        observed = {
            source_lines[row["input_line"] - 2]: row["evidence"]["elapsed_seconds"]
            for row in report["findings"] if row["kind"] == "telemetry_gap"
        }
        return {
            "expected_alerts": len(expected),
            "observed_alerts": len(observed),
            "missing_source_lines": sorted(expected.keys() - observed.keys()),
            "unexpected_source_lines": sorted(observed.keys() - expected.keys()),
            "incorrect_elapsed_source_lines": sorted(
                line for line in expected.keys() & observed.keys() if expected[line] != observed[line]
            ),
            "passed": expected == observed,
        }, observed

    baseline, _ = compare(original, list(timestamps))
    modified, after = compare(simulated, kept[1:])
    probes = []
    for start, count in spans:
        end_line = start + count
        seconds = (timestamps[end_line] - timestamps[start - 1]).total_seconds()
        probes.append({
            "removed_start_line": start, "removed_samples": count,
            "before_gap_source_line": start - 1, "after_gap_source_line": end_line,
            "elapsed_seconds": seconds, "expected_alert": seconds > limit,
            "observed_alert": end_line in after,
        })
    return {
        "mode": "controlled_sample_deletion", "input_sha256": original["input_sha256"],
        "sample_count": original["samples"], "removed_samples": len(removed),
        "max_gap_seconds": limit, "probes": probes,
        **modified, "baseline": baseline,
        "passed": baseline["passed"] and modified["passed"],
    }


def span_arg(raw):
    try:
        start, count = map(int, raw.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Dùng DÒNG:SỐ_MẪU") from exc
    return start, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--drop", action="append", type=span_arg, required=True)
    parser.add_argument("--gap-seconds", type=float, default=90)
    args = parser.parse_args()
    try:
        report = evaluate(read_content(args.input), args.drop, args.gap_seconds)
    except (OSError, ValueError, EOFError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
