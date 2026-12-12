"""Markdown table (base vs rounds) from an rl_loop summary.json: python -m orchestrator.rl_report <run>/summary.json"""
from __future__ import annotations

import json
import sys

from .rl_episodes import FINDING_TYPES


def table(summary: dict) -> str:
    ev = summary.get("evals", {})
    cols = list(ev)
    if not cols:
        return "(chưa có eval)\n"

    def f(x):
        return "–" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
    rows = [("Reward trung bình", "mean_reward"), ("Tỉ lệ JSON hợp lệ", "schema_valid_rate"),
            ("Vi phạm an toàn (số ca)", "safety_violations"), ("Tỉ lệ ảo giác (finding)", "hallucination_rate"),
            ("Báo giả trên đội sạch", "clean_false_alarm_rate"), ("Đúng leo thang", "escalation_accuracy"),
            ("Độ đúng theo lỗi (macro)", "per_fault_macro")]
    out = ["| Chỉ số | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for label, k in rows:
        out.append(f"| {label} | " + " | ".join(f(ev[c].get(k)) for c in cols) + " |")
    for t in FINDING_TYPES:
        n = ev[cols[0]].get("per_fault_n", {}).get(t)
        out.append(f"| {t} (n={n}) | " + " | ".join(f(ev[c].get("per_fault_accuracy", {}).get(t)) for c in cols) + " |")
    tr = summary.get("train", {})
    if tr:
        out += ["", "| Vòng | Reward mẫu TB | JSON hợp lệ (mẫu) | Mẫu vi phạm | Cặp | DPO loss đầu→cuối | acc | thời gian |",
                "|---|---|---|---|---|---|---|---|"]
        for k, v in tr.items():
            s, d = v.get("sampling") or {}, v.get("dpo") or {}
            out.append(f"| {k} | {f(s.get('mean_sample_reward'))} | {f(s.get('valid_rate'))} | "
                       f"{s.get('unsafe_samples')} | {s.get('pairs')} | {f(d.get('first_loss'))}→{f(d.get('last40_loss'))} | "
                       f"{f(d.get('reward_acc'))} | {s.get('seconds')}+{d.get('seconds')} s |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    with open(argv[0], encoding="utf-8") as fh:
        print(table(json.load(fh)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
