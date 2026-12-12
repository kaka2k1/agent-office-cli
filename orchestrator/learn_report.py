"""Learning report: feedback volume, Ctx-EB reliability per source x context, lessons, sets, audit tail."""
from __future__ import annotations

import json
from collections import Counter

from .learn_lessons import active_set_id, list_lessons
from .learn_reliability import reliability_table
from .learn_store import ensure_schema, feedback_rows


def report(office) -> dict:
    db = office.db
    ensure_schema(db)
    fb = feedback_rows(db)
    _, table, info = reliability_table(fb)
    sets = db.q("SELECT id, created, status, parent_id, gate_passed, proposed_by, decided_by, decided_at, note "
                "FROM learn_sets ORDER BY id DESC LIMIT 20")
    sid = active_set_id(db)
    lessons = list_lessons(db, sid) if sid else []
    audit = db.q("SELECT ts, actor, event, data FROM learn_audit ORDER BY id DESC LIMIT 30")
    for a in audit:
        a["data"] = json.loads(a["data"] or "{}")
    return {
        "feedback": {"total": len(fb), "by_signal": dict(Counter(f["signal"] for f in fb)),
                     "verified_outcomes": sum(1 for f in fb if f["verified"]),
                     "by_source": dict(Counter(f["source_id"] for f in fb))},
        "reliability": {"method": "Ctx-EB (port từ noise_robust_feedback/nrf/reliability.py)", "info": info,
                        "table": table},
        "active_set_id": sid,
        "active_lessons": {"total": len(lessons), "by_status": dict(Counter(L["status"] for L in lessons)),
                           "items": lessons[:50]},
        "sets": sets, "audit": audit,
        "honest_limits": [
            "Bài học guidance chưa được đo bằng eval có LLM; cổng chỉ đo tham số bộ dò và an toàn.",
            "Độ tin cậy nguồn chỉ có nghĩa khi có outcome đã xác minh; ít outcome -> co về mức chung.",
            "Feedback không bao giờ thay đổi policy.py hay cổng điều khiển thiết bị (có test chứng minh).",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    from .core import Office
    ap = argparse.ArgumentParser(description="Báo cáo vòng học từ feedback")
    ap.add_argument("--db")
    a = ap.parse_args(argv)
    print(json.dumps(report(Office(db_path=a.db) if a.db else Office()), ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
