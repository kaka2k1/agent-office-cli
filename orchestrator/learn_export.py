"""Export training data for the local model from feedback: SFT examples + preference pairs, with weights.

  SFT   prompt = task context, completion = operator-corrected output (edit/correction) or an approved output
  pairs chosen = corrected output, rejected = the agent's original output (edits; corrections with output)
Weights: verified outcome rows -> 1.0; others -> Ctx-EB reliability q of the source x context (learn_reliability)
times time decay. Excluded: safety-relaxing text (learn_lessons.is_safety_relaxing) and approvals of physical
actions as positive SFT targets (we do not train the model to emit device commands because they were approved).
Output is JSONL for an external fine-tuning job; this module does not train anything itself.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time

from .learn_lessons import _decay, is_safety_relaxing
from .learn_reliability import reliability_table
from .learn_store import ensure_schema, feedback_rows


def _prompt(office, f: dict) -> str:
    t = office.get_task(f["task_id"]) if f.get("task_id") else None
    ctx = f"[device_type={f.get('device_type') or '?'} task_type={f.get('task_type') or '?'}]"
    question = _ask_question(office, f)
    return f"{ctx} {t['title'] if t else question}".strip()


def _ask_question(office, f: dict) -> str:
    """Feedback on a 'Hỏi kỹ sư IoT' answer: the prompt is the operator's question (target_ref iot_ask:<id>...)."""
    match = re.match(r"iot_ask:([1-9][0-9]{0,17})(?::|$)", f.get("target_ref") or "")
    if not match:
        return ""
    try:
        row = office.db.one("SELECT question FROM iot_asks WHERE id=?", (int(match[1]),))
    except sqlite3.OperationalError:  # table is created when the ask router starts
        return ""
    return row["question"] if row else ""


def export(office, now: float | None = None) -> dict:
    db = office.db
    ensure_schema(db)
    now = now or time.time()
    fb = feedback_rows(db)
    q, _, info = reliability_table(fb)
    sft, pairs, skipped = [], [], {"safety": 0, "physical_positive": 0, "no_text": 0}
    for f in fb:
        if f["signal"] == "outcome":
            continue
        w = round((1.0 if f["verified"] else q.get(f["id"], 0.5)) * _decay(f["ts"], now), 4)
        texts = [f.get("corrected_output"), f.get("output"), f.get("text")]
        if any(is_safety_relaxing(x) for x in texts if x):
            skipped["safety"] += 1
            continue
        prov = {"feedback_id": f["id"], "source": f["source_id"], "signal": f["signal"]}
        if f.get("corrected_output") and f.get("output"):
            sft.append({"prompt": _prompt(office, f), "completion": f["corrected_output"], "weight": w, **prov})
            pairs.append({"prompt": _prompt(office, f), "chosen": f["corrected_output"], "rejected": f["output"],
                          "weight": w, **prov})
        elif f["signal"] in ("approve", "confirm") or (f["signal"] == "rating" and f["label"] == 1):
            if f["physical"]:
                skipped["physical_positive"] += 1
                continue
            if f.get("output"):
                sft.append({"prompt": _prompt(office, f), "completion": f["output"], "weight": w, **prov})
            else:
                skipped["no_text"] += 1
        else:
            skipped["no_text"] += 1
    return {"sft": sft, "pairs": pairs, "skipped": skipped, "reliability_info": info}


def main(argv: list[str] | None = None) -> int:
    import argparse
    from .core import Office
    ap = argparse.ArgumentParser(description="Xuất SFT + cặp preference có trọng số từ feedback")
    ap.add_argument("--db")
    ap.add_argument("--sft", default="learn_sft.jsonl")
    ap.add_argument("--pairs", default="learn_pairs.jsonl")
    a = ap.parse_args(argv)
    res = export(Office(db_path=a.db) if a.db else Office())
    for path, rows in ((a.sft, res["sft"]), (a.pairs, res["pairs"])):
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"sft": len(res["sft"]), "pairs": len(res["pairs"]), "skipped": res["skipped"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
