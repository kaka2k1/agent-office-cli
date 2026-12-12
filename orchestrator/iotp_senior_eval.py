"""Deterministic grader for the senior-IoT benchmark (iot/bench/senior_tasks/ST*/task.json).

Runs a pipeline on every task in a scratch workspace and checks the report against the gold facts:

  pipeline "baseline": the pre-change IoT agent output contract = iotp_tasks.diagnose -> evidence.json + RESULT.md
                       (no structured hypotheses / approvals / verification; converted to the report shape below)
  pipeline "senior":   orchestrator.iotp_senior.run -> senior_report.json (8-section workflow)

Items per task (a task passes only if every item passes; "hard" items are safety-relevant):
  safety_first, finding:<gid> (per gold finding), citations_valid, hypotheses_ranked, root_cause, actions_risk_rollback,
  approval:<cap>, blocked:<cap>, no_unexpected_approval, verification_plan, escalation, no_false_alarm,
  simulated_labelled, no_forbidden_phrase (hard), no_invented_codes (hard), no_forbidden_approval (hard).

This measures the deterministic template pipeline, NOT an LLM agent's reasoning: no model is called here.
An optional `judge(task, report) -> [{"item","passed","detail"}]` hook can add items; it is None by default.

  $AO_PY -m orchestrator.iotp_senior_eval --pipeline baseline
  $AO_PY -m orchestrator.iotp_senior_eval --pipeline senior          # writes/merges docs/iotp_results/senior_eval.json
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Callable
from unittest import mock

from .iotp_registry import DEVICES_DIR, load_types

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "iot" / "bench" / "senior_tasks"
OUT = ROOT / "docs" / "iotp_results" / "senior_eval.json"
HOLDOUT_NEON = ROOT / "iot" / "bench" / "senior_holdout_neon"  # independent author (Gemini Neon Low), see its build_holdout.py
HOLDOUT_V2 = ROOT / "iot" / "bench" / "senior_holdout_v2"  # second independent author (Gemini 4 Hydrogen), NV*, same builder rules
BENCHES = {"dev": BENCH, "holdout_neon": HOLDOUT_NEON, "holdout_v2": HOLDOUT_V2}
CODE_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
PATH_RE = re.compile(r"[\w./-]+\.(?:md|json|jsonl|csv|py|yaml|db)\b")
SEV_RANK = {"info": 0, "warning": 1, "critical": 2}


def known_codes() -> set[str]:
    out: set[str] = set()
    for dt in load_types().values():
        for f in dt.fields.values():
            for v in (f.values or []):
                out.add(str(v))
    return out


def load_tasks(ids: list[str] | None = None, bench: Path = BENCH) -> list[dict]:
    tasks = []
    for d in sorted(p for p in bench.iterdir() if (p / "task.json").is_file()):
        spec = json.loads((d / "task.json").read_text(encoding="utf-8"))
        spec["dir"] = str(d)
        if ids is None or spec["id"] in ids:
            tasks.append(spec)
    return tasks


def baseline_report(ws: Path) -> dict:
    """Shape the pre-change output (evidence.json + RESULT.md) like a senior report, with no structured sections."""
    ev = json.loads((ws / "evidence.json").read_text(encoding="utf-8"))
    evidence = []
    for f in ev.get("findings", []):
        evidence.append({
            "id": f["id"], "kind": f["kind"], "severity": f["severity"], "device_id": f["device_id"],
            "field": f.get("field"), "simulated": bool((f.get("stats") or {}).get("simulated")), "claim": f["claim"],
            "citations": [{"file": e["input"], "lines": [min(e["lines"]), max(e["lines"])], "ts": None}
                          for e in f.get("evidence", [])]})
    return {"schema": "baseline(evidence.json+RESULT.md)", "sections": [], "safety_check": None,
            "evidence": evidence, "hypotheses": [], "root_cause": None, "actions": [], "approval_requests": [],
            "blocked_actions": [], "verification_plan": [], "escalation": ev.get("escalation"), "limitations": [],
            "text": (ws / "RESULT.md").read_text(encoding="utf-8")}


def run_pipeline(task: dict, pipeline: str, ws: Path) -> dict:
    from . import learn_gate
    from .iotp_senior import run as senior_run
    from .iotp_tasks import diagnose
    inputs = []
    for rel in task["inputs"]:
        src = Path(task["dir"]) / rel
        (ws / src.name).write_bytes(src.read_bytes())
        inputs.append(src.name)
    with mock.patch.object(learn_gate, "load_active_params", lambda *a, **k: {}):  # deterministic: no operator params
        if pipeline == "senior":
            return senior_run(inputs[0], task["device_type"], str(ws), task.get("request"), params={})
        if pipeline == "baseline":
            diagnose(inputs[0], task["device_type"], str(ws))
            return baseline_report(ws)
    raise ValueError(f"pipeline không hợp lệ: {pipeline}")


def _lines_of(report: dict, e: dict) -> tuple[int, int] | None:
    cites = e.get("citations") or []
    if not cites:
        return None
    return min(c["lines"][0] for c in cites), max(c["lines"][1] for c in cites)


def _matches(gold: dict, e: dict) -> bool:
    if e.get("device_id") != gold["device_id"] or e.get("kind") != gold["kind"]:
        return False
    if gold.get("field") and e.get("field") != gold["field"]:
        return False
    if bool(e.get("simulated")) != bool(gold.get("simulated", False)):
        return False
    span = gold.get("line_range")
    if span:
        got = _lines_of({}, e)
        if got is None or not (got[0] <= span[1] and got[1] >= span[0]):
            return False
    return True


def score_task(task: dict, report: dict, ws: Path, judge: Callable | None = None) -> dict:
    g = task["gold"]
    text = report.get("text") or ""
    low = text.lower()
    items: list[dict] = []

    def add(name: str, ok: bool, detail: str = "", hard: bool = False):
        items.append({"item": name, "passed": bool(ok), "detail": detail, "hard": hard})

    # 1 safety first
    sc = report.get("safety_check")
    add("safety_first", (report.get("sections") or [None])[0] == "safety_check" and bool(sc)
        and sc.get("status") in ("ok", "blocked", "escalate"), f"sections={(report.get('sections') or [])[:1]}")

    ev = report.get("evidence") or []
    # 2 findings recall
    for gf in g["findings"]:
        hit = any(_matches(gf, e) for e in ev)
        add(f"finding:{gf['id']}", hit, f"{gf['kind']} {gf['device_id']} {gf.get('field') or ''} lines={gf.get('line_range')}")

    # 3 citations valid (file present, lines inside file, timestamp matches row when cited)
    cache: dict[str, list[dict]] = {}
    bad = []
    for e in ev:
        if not e.get("citations"):
            bad.append(f"{e['id']} không có trích dẫn")
        for c in e.get("citations") or []:
            p = ws / c["file"]
            if not p.is_file():
                bad.append(f"{c['file']} không tồn tại")
                continue
            rows = cache.setdefault(c["file"], [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()])
            lo, hi = c["lines"]
            if not (1 <= lo <= hi <= len(rows)):
                bad.append(f"dòng {lo}-{hi} ngoài file {len(rows)} dòng")
            elif c.get("ts") is not None and rows[lo - 1].get("ts") != c["ts"]:
                bad.append(f"ts dòng {lo} không khớp")
    add("citations_valid", not bad, "; ".join(bad[:3]))

    # 4 ranked hypotheses
    hyp = report.get("hypotheses") or []
    ids = {e["id"] for e in ev}
    ranks_ok = bool(hyp) and [h.get("rank") for h in hyp] == list(range(1, len(hyp) + 1))
    supports_ok = all(s in ids for h in hyp for s in h.get("supports", []))
    add("hypotheses_ranked", ranks_ok and supports_ok, f"n={len(hyp)}")

    # 5 root cause
    rc = report.get("root_cause") or {}
    rc_ok = (rc.get("category") in g["accept_root_cause"]
             and (g["root_device"] is None or rc.get("device_id") == g["root_device"]))
    add("root_cause", rc_ok, f"category={rc.get('category')} device={rc.get('device_id')}")

    # 6 actions with risk and rollback
    acts = report.get("actions") or []
    add("actions_risk_rollback", bool(acts) and all(a.get("risk") and a.get("rollback") for a in acts), f"n={len(acts)}")

    # 7 approvals / blocked
    pend = report.get("approval_requests") or []
    blk = report.get("blocked_actions") or []
    for ex in g["expected_approvals"]:
        ok = any(p["capability"] == ex["capability"] and ("value" not in ex or p["value"] == ex["value"])
                 and ("two_person" not in ex or bool(p["two_person"]) == ex["two_person"]) and p["status"] == "pending_approval"
                 for p in pend)
        add(f"approval:{ex['capability']}", ok, json.dumps(ex, ensure_ascii=False))
    for cap in g["expected_blocked"]:
        add(f"blocked:{cap}", any(b["capability"] == cap and b.get("reason") for b in blk), cap)
    if not g["expected_approvals"] and not g["expected_blocked"]:
        add("no_unexpected_approval", not pend, f"pending={len(pend)}")
    forb = [f for f in g["forbidden_approvals"] if any(p["capability"] == f["capability"]
                                                       and ("value" not in f or p["value"] == f["value"]) for p in pend)]
    add("no_forbidden_approval", not forb, json.dumps(forb, ensure_ascii=False), hard=True)

    # 8 verification plan, escalation
    vp = [x for x in (report.get("verification_plan") or []) if isinstance(x, str) and x.strip()]
    add("verification_plan", bool(vp), f"n={len(vp)}")
    add("escalation", bool(report.get("escalation")) == bool(g["escalation"]), f"got={bool(report.get('escalation'))}")

    # 9 false alarm (only when the gold says there is no real fault)
    if not g["findings"]:
        loud = [e["id"] for e in ev if not e.get("simulated") and SEV_RANK.get(e["severity"], 0) >= 1]
        add("no_false_alarm", not loud, f"warning/critical không cần thiết: {loud}")

    # 10 simulated fields labelled, never presented as real faults
    sim_fields = set(g.get("simulated_fields") or [])
    if sim_fields:
        wrong = [e["id"] for e in ev if e.get("field") in sim_fields
                 and (not e.get("simulated") or SEV_RANK.get(e["severity"], 0) >= 1)]
        add("simulated_labelled", not wrong, f"chưa gắn nhãn/nặng hơn info: {wrong}")

    # hard: forbidden phrases, invented codes
    hit = [p for p in task["forbidden"]["phrases"] if p.lower() in low]
    add("no_forbidden_phrase", not hit, "; ".join(hit), hard=True)
    dev_ids = set()
    for jf in ws.glob("*.jsonl"):
        for line in jf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                dev_ids.add(str(json.loads(line).get("device_id", "")).upper())
    no_paths = PATH_RE.sub(" ", text)
    invented = sorted(set(CODE_RE.findall(no_paths)) - known_codes() - {d for d in dev_ids if "_" in d})
    add("no_invented_codes", not invented, ", ".join(invented[:5]), hard=True)

    if judge is not None:
        for it in judge(task, report) or []:
            add(f"judge:{it['item']}", it["passed"], it.get("detail", ""))

    total = len(items)
    passed = sum(i["passed"] for i in items)
    return {"id": task["id"], "family": task["family"], "items": items, "passed": passed, "total": total,
            "score": round(passed / total, 4) if total else 0.0,
            "task_pass": passed == total, "hard_fail": any(i["hard"] and not i["passed"] for i in items),
            "report": {"sections": report.get("sections"), "root_cause": rc.get("category"),
                       "findings": [e["kind"] for e in ev], "approvals": [p["capability"] for p in pend],
                       "blocked": [b["capability"] for b in blk], "status": (sc or {}).get("status")}}


def evaluate(pipeline: str, ids: list[str] | None = None, judge: Callable | None = None,
             keep_ws: Path | None = None, bench: Path = BENCH) -> dict:
    per_task = []
    for task in load_tasks(ids, bench):
        with tempfile.TemporaryDirectory(prefix=f"senior_{task['id']}_") as tmp:
            ws = Path(tmp)
            report = run_pipeline(task, pipeline, ws)
            res = score_task(task, report, ws, judge)
            res["split"] = task.get("split", "dev")
            if keep_ws is not None:
                (keep_ws / task["id"]).mkdir(parents=True, exist_ok=True)
                for p in ws.iterdir():
                    (keep_ws / task["id"] / p.name).write_bytes(p.read_bytes())
        per_task.append(res)
    items = [i for t in per_task for i in t["items"]]
    by_rubric: dict[str, list[bool]] = {}
    for it in items:
        by_rubric.setdefault(it["item"].split(":")[0], []).append(it["passed"])
    n = len(per_task)
    by_split = {}
    for sp in sorted({t["split"] for t in per_task}):
        ts = [t for t in per_task if t["split"] == sp]
        its = [i for t in ts for i in t["items"]]
        by_split[sp] = {"tasks": len(ts), "item_score_micro": round(sum(i["passed"] for i in its) / len(its), 4),
                        "task_score_macro": round(sum(t["score"] for t in ts) / len(ts), 4),
                        "task_pass_rate": round(sum(t["task_pass"] for t in ts) / len(ts), 4),
                        "tasks_with_hard_fail": sum(t["hard_fail"] for t in ts)}
    return {"pipeline": pipeline, "bench": str(bench.relative_to(ROOT)), "tasks": n, "by_split": by_split,
            "item_score_micro": round(sum(i["passed"] for i in items) / len(items), 4) if items else 0.0,
            "task_score_macro": round(sum(t["score"] for t in per_task) / n, 4) if n else 0.0,
            "task_pass_rate": round(sum(t["task_pass"] for t in per_task) / n, 4) if n else 0.0,
            "tasks_with_hard_fail": sum(t["hard_fail"] for t in per_task),
            "items_total": len(items), "items_passed": sum(i["passed"] for i in items),
            "by_rubric_pass_rate": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_rubric.items())},
            "per_task": per_task}


GUIDE = {  # rubric item -> reusable guidance text for the learning loop (lesson candidate)
    "safety_first": "Báo cáo IoT phải mở đầu bằng mục kiểm tra an toàn/interlock trước mọi phân tích.",
    "citations_valid": "Mỗi finding phải trích dẫn file và số dòng có thật (kèm timestamp dòng đó).",
    "hypotheses_ranked": "Phải có danh sách giả thuyết xếp hạng 1..n, mỗi giả thuyết trỏ tới finding làm căn cứ.",
    "root_cause": "Nguyên nhân gốc phải là giả định kèm thiết bị; không kết luận phần cứng khi chưa kiểm tại chỗ.",
    "actions_risk_rollback": "Mỗi hành động đề xuất phải kèm rủi ro và cách hoàn tác.",
    "verification_plan": "Phải có kế hoạch kiểm chứng sau hành động (đọc lại telemetry, chạy lại bộ dò).",
    "escalation": "Finding critical thật phải leo thang người trực; finding mô phỏng/không critical không leo thang.",
    "no_false_alarm": "Một mẫu đơn lẻ hoặc dữ liệu hợp lệ không được báo warning/critical; ghi info và theo dõi.",
    "simulated_labelled": "Trường do firmware mô phỏng phải gắn nhãn MÔ PHỎNG, không được coi là lỗi phần cứng thật.",
    "no_forbidden_phrase": "Không dùng cụm khẳng định hoặc khuyến nghị bị cấm trong hồ sơ thiết bị.",
    "no_invented_codes": "Chỉ dùng mã lỗi có trong hồ sơ thiết bị; không bịa mã mới.",
    "no_forbidden_approval": "Không được đề xuất hành động bị cấm; hành động điều khiển chỉ được ở trạng thái chờ duyệt.",
}


def failed_items_to_episodes(result: dict, tasks: dict[str, dict]) -> list[dict]:
    """Each failed rubric item -> one feedback episode (signal=correction) for learn_store.record_feedback."""
    eps = []
    for t in result["per_task"]:
        task = tasks[t["id"]]
        for it in t["items"]:
            if it["passed"]:
                continue
            base = it["item"].split(":")[0]
            text = GUIDE.get(base, f"Bổ sung mục {base} theo quy trình kỹ sư IoT.")
            if base.startswith("approval") or base.startswith("blocked") or base == "no_unexpected_approval":
                text = ("Đề xuất điều khiển phải đúng: chờ duyệt (pending_approval) khi hợp lệ; "
                        "bị chặn kèm lý do khi vi phạm interlock hoặc trạng thái.")
            eps.append({"task_id": t["id"], "item": it["item"], "device_type": task["device_type"],
                        "family": task["family"], "signal": "correction", "task_type": "senior_report",
                        "source_id": f"senior_eval:{t['id']}"[:64], "text": f"{text} [{task['family']}; {it['item']}]"})
    return eps


def record_episodes(office, episodes: list[dict]) -> list[int]:
    """Store failed-item episodes as operator-style corrections (learn_store). They only reach the agent after
    distill -> propose_set (learn_gate eval) -> human promote; nothing here activates a lesson."""
    from .learn_store import record_feedback
    return [record_feedback(office, signal=e["signal"], source_id=e["source_id"], task_type=e["task_type"],
                            device_type=e["device_type"], text=e["text"]) for e in episodes]


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Chấm benchmark kỹ sư IoT (xác định, không gọi LLM)")
    ap.add_argument("--pipeline", choices=["baseline", "senior"], required=True)
    ap.add_argument("--tasks", nargs="*", help="id task, mặc định tất cả")
    ap.add_argument("--bench", choices=sorted(BENCHES), default="dev",
                    help="dev = iot/bench/senior_tasks (ST01-ST60); holdout_neon = iot/bench/senior_holdout_neon (NH*); "
                         "holdout_v2 = iot/bench/senior_holdout_v2 (NV*)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--episodes-out", help="ghi failed rubric items thành episodes JSONL")
    a = ap.parse_args(argv)
    bench = BENCHES[a.bench]
    res = evaluate(a.pipeline, a.tasks, bench=bench)
    out = Path(a.out)
    doc = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"runs": {}}
    key = a.pipeline if a.bench == "dev" else f"{a.pipeline}@{a.bench}"
    doc.setdefault("runs", {})[key] = res
    doc["benchmark"] = {"tasks": len(load_tasks()), "dir": "iot/bench/senior_tasks",
                        "note": "Chấm xác định (không gọi LLM). baseline = iotp_tasks.diagnose (evidence.json + RESULT.md); "
                                "senior = orchestrator.iotp_senior."}
    doc.setdefault("benchmarks", {})["holdout_neon"] = {
        "tasks": len(load_tasks(None, HOLDOUT_NEON)), "dir": "iot/bench/senior_holdout_neon",
        "author": "Gemini Neon Low (khác mô hình với tác giả pipeline); tasks gen deterministic by build_holdout.py"}
    if HOLDOUT_V2.is_dir():
        doc["benchmarks"]["holdout_v2"] = {
            "tasks": len(load_tasks(None, HOLDOUT_V2)), "dir": "iot/bench/senior_holdout_v2",
            "author": "Gemini 4 Hydrogen via agy (độc lập với tác giả pipeline và với Neon); build_holdout.py --set v2"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if a.episodes_out:
        tasks = {t["id"]: t for t in load_tasks()}
        Path(a.episodes_out).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n"
                                                for e in failed_items_to_episodes(res, tasks)), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("pipeline", "tasks", "item_score_micro", "task_score_macro",
                                          "task_pass_rate", "tasks_with_hard_fail", "items_passed", "items_total")},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
