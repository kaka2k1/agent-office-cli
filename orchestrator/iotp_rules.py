"""Alert-rule authoring + backtest on telemetry history (any device type).

Rule (YAML/JSON):
  id: pump_vibration_high
  device_type: pump_motor          # optional filter
  field: vibration_mm_s
  op: gt | lt | outside | rate_gt | stuck_for | missing_for
  value: 7.1                       # gt/lt/rate_gt (rate per minute)
  low: 0, high: 7.1                # outside
  for_samples: 3                   # persistence (consecutive samples) before firing; missing_for: seconds
  severity: warning
  cooldown_samples: 30             # minimum samples between two alerts of this rule on one device

backtest(rule, rows, truth) -> alerts, false alarms per device-day, recall, median detection delay.
Ground truth = list of {"device", "start_ts", "end_ts"[, "kind"]} (e.g. iotp_sim truth or labelled incidents).
Rules only READ telemetry; they never actuate.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

import yaml

from .iotp_analytics import _epoch, load_file

OPS = {"gt", "lt", "outside", "rate_gt", "stuck_for", "missing_for"}


@dataclass
class Rule:
    id: str
    field: str
    op: str
    value: float | None = None
    low: float | None = None
    high: float | None = None
    for_samples: int = 1
    severity: str = "warning"
    device_type: str | None = None
    cooldown_samples: int = 30

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError(f"op phải thuộc {sorted(OPS)}")
        if self.op in ("gt", "lt", "rate_gt", "missing_for", "stuck_for") and self.value is None \
                and self.op not in ("stuck_for",):
            raise ValueError(f"op {self.op} cần value")
        if self.op == "outside" and (self.low is None or self.high is None):
            raise ValueError("op outside cần low và high")
        if self.severity not in ("info", "warning", "critical"):
            raise ValueError("severity không hợp lệ")
        if not (1 <= int(self.for_samples) <= 10_000):
            raise ValueError("for_samples ngoài [1, 10000]")


def load_rule(path_or_dict) -> Rule:
    d = path_or_dict
    if not isinstance(d, dict):
        d = yaml.safe_load(Path(path_or_dict).read_text(encoding="utf-8"))
    return Rule(**{k: v for k, v in d.items() if k in Rule.__dataclass_fields__})


def _cond(rule: Rule, prev: dict | None, r: dict) -> bool:
    v = r.get(rule.field)
    if not isinstance(v, float):
        return False
    if rule.op == "gt":
        return v > rule.value
    if rule.op == "lt":
        return v < rule.value
    if rule.op == "outside":
        return v < rule.low or v > rule.high
    if rule.op == "rate_gt" and prev is not None and isinstance(prev.get(rule.field), float):
        dt_min = max(1e-9, (r["_t"] - prev["_t"]) / 60)
        return abs(v - prev[rule.field]) / dt_min > rule.value
    if rule.op == "stuck_for" and prev is not None:
        return prev.get(rule.field) == v
    return False


def evaluate_rule(rule: Rule, rows: list[dict]) -> list[dict]:
    by_dev: dict[str, list[dict]] = {}
    for r in rows:
        if rule.device_type and r.get("device_type", rule.device_type) != rule.device_type:
            continue
        by_dev.setdefault(str(r["device_id"]), []).append(r)
    alerts = []
    for dev, series in by_dev.items():
        series.sort(key=lambda r: r["_t"])
        run, last_fire = 0, -10 ** 9
        for i, r in enumerate(series):
            prev = series[i - 1] if i else None
            if rule.op == "missing_for":
                fire = prev is not None and r["_t"] - prev["_t"] > float(rule.value)
                run = 1 if fire else 0
                need = 1
            else:
                run = run + 1 if _cond(rule, prev, r) else 0
                need = int(rule.for_samples)
            if run >= need and i - last_fire >= rule.cooldown_samples:
                start = i - need + 1
                alerts.append({"rule": rule.id, "device_id": dev, "severity": rule.severity, "ts": r["ts"],
                               "t": r["_t"], "first_ts": series[start]["ts"],
                               "lines": [series[k]["_line"] for k in range(max(0, start), i + 1)][-10:],
                               "value": r.get(rule.field)})
                last_fire = i
    return alerts


def backtest(rule: Rule, rows: list[dict], truth: list[dict] | None = None, tolerance_s: float = 300) -> dict:
    alerts = evaluate_rule(rule, rows)
    devs = {str(r["device_id"]) for r in rows if not rule.device_type or r.get("device_type") in (None, rule.device_type)}
    ts = [r["_t"] for r in rows]
    days = max(1e-9, (max(ts) - min(ts)) / 86400) if ts else 1e-9
    out = {"rule": asdict(rule), "alerts": len(alerts), "devices": len(devs), "days": round(days, 3),
           "alerts_per_device_day": round(len(alerts) / max(1, len(devs)) / days, 3), "sample_alerts": alerts[:5]}
    if truth is not None:
        win = [(str(t["device"]), _epoch(t["start_ts"]) - tolerance_s, _epoch(t["end_ts"]) + tolerance_s, t)
               for t in truth]
        tp = [a for a in alerts if any(a["device_id"] == d and s <= a["t"] <= e for d, s, e, _ in win)]
        fa = len(alerts) - len(tp)
        delays, detected = [], 0
        for d, s, e, t in win:
            hits = [a["t"] for a in alerts if a["device_id"] == d and s <= a["t"] <= e]
            if hits:
                detected += 1
                delays.append(max(0.0, min(hits) - (s + tolerance_s)))
        out.update({"true_alerts": len(tp), "false_alerts": fa,
                    "precision": round(len(tp) / len(alerts), 3) if alerts else None,
                    "recall": round(detected / len(win), 3) if win else None,
                    "false_alarms_per_device_day": round(fa / max(1, len(devs)) / days, 3),
                    "median_detection_delay_s": round(median(delays), 1) if delays else None})
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Backtest 1 luật cảnh báo trên lịch sử telemetry (chỉ đọc)")
    ap.add_argument("rule", help="file YAML/JSON của luật")
    ap.add_argument("input", help="telemetry JSONL/CSV")
    ap.add_argument("--truth", help="JSON danh sách sự cố có nhãn / truth của iotp_sim")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rows, sha = load_file(a.input)
    truth = json.loads(Path(a.truth).read_text(encoding="utf-8")) if a.truth else None
    res = backtest(load_rule(a.rule), rows, truth)
    res["input_sha256"] = sha
    txt = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
