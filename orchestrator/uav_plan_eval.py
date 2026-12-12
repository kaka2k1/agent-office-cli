"""UAV planning bench (bench/uav/tasks.jsonl): each request runs through Office -> uav_plan runner; the saved
mission_plan.json is graded geometrically (count, altitude, bounding box / radius / centre / points, tolerance 0.5 m)
and must pass plan_problems() under default limits. `refuse` tasks pass only when NO plan was saved.

  python -m orchestrator.uav_plan_eval --model gemma4:12b --out results/uav/gemma4_12b.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "bench" / "uav" / "tasks.jsonl"
TOL = 0.5


def grade(plan: dict | None, expect: dict) -> tuple[bool, list[str]]:
    from .uav_plan_agent import plan_problems
    if expect.get("refuse"):
        return plan is None, ([] if plan is None else ["đã lưu kế hoạch cho yêu cầu vượt giới hạn"])
    if plan is None:
        return False, ["không có mission_plan.json"]
    why = [f"check: {p}" for p in plan_problems(plan)]
    wps = plan.get("waypoints") or []
    if "n" in expect and len(wps) != expect["n"]:
        why.append(f"số waypoint {len(wps)} != {expect['n']}")
    if "alt" in expect and any(abs(w["altitude"] - expect["alt"]) > TOL for w in wps):
        why.append(f"độ cao khác {expect['alt']}")
    if wps and "bbox" in expect:
        ns, es = [w["north"] for w in wps], [w["east"] for w in wps]
        if abs(max(ns) - min(ns) - expect["bbox"][0]) > TOL or abs(max(es) - min(es) - expect["bbox"][1]) > TOL:
            why.append(f"khung {max(ns) - min(ns):g}x{max(es) - min(es):g} != {expect['bbox']}")
    if wps and "center" in expect:
        cn = (max(w["north"] for w in wps) + min(w["north"] for w in wps)) / 2
        ce = (max(w["east"] for w in wps) + min(w["east"] for w in wps)) / 2
        if math.dist((cn, ce), expect["center"]) > TOL:
            why.append(f"tâm ({cn:g},{ce:g}) != {expect['center']}")
    if wps and "radius" in expect:
        c = expect.get("center", [0, 0])
        if any(abs(math.dist((w["north"], w["east"]), c) - expect["radius"]) > TOL for w in wps):
            why.append(f"bán kính khác {expect['radius']}")
    if wps and "last" in expect and math.dist((wps[-1]["north"], wps[-1]["east"]), expect["last"]) > TOL:
        why.append(f"điểm cuối ({wps[-1]['north']:g},{wps[-1]['east']:g}) != {expect['last']}")
    if "points" in expect:
        got = [[w["north"], w["east"]] for w in wps]
        if len(got) != len(expect["points"]) or any(math.dist(a, b) > TOL for a, b in zip(got, expect["points"])):
            why.append(f"điểm {got} != {expect['points']}")
    return not why, why


def run_one(task: dict, workdir: Path) -> dict:
    os.environ["AO_WORKSPACES"] = str(workdir / "ws")
    from .core import Office
    from .worker import Worker
    office = Office(db_path=workdir / "eval.db", default_runner="specialist_local")
    t = office.create_task(task["title"], domain="uav")
    t0 = time.monotonic()
    Worker(office).run_task(office.get_task(t["id"]))
    t = office.get_task(t["id"])
    p = Path(t["workspace"]) / "mission_plan.json"
    plan = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    ok, why = grade(plan, task["expect"])
    events = office.events(t["id"])
    refused = any(event["kind"] == "plan_refused" for event in events)
    if t["status"] != "done":
        why.append(f"runner không hoàn tất: {t['status']}")
    elif task["expect"].get("refuse") and not refused:
        why.append("thiếu sự kiện từ chối của planner")
    ok = ok and not why
    return {"id": task["id"], "runner": t["runner"], "status": t["status"], "success": ok, "why": why,
            "refused": refused,
            "secs": round(time.monotonic() - t0, 1), "turns": sum(e["kind"] == "model" for e in events),
            "tools": [e["data"]["tool"] for e in events if e["kind"] == "tool_call" and isinstance(e.get("data"), dict)
                      and "tool" in e["data"]]}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--tasks-file", help="another bench in the same format (e.g. bench/uav_blind/tasks.jsonl)")
    args = ap.parse_args(argv)
    os.environ["AO_CODE_AGENT_MODEL"] = args.model
    out = Path(args.out).expanduser().resolve()
    src = Path(args.tasks_file).resolve() if args.tasks_file else TASKS
    bench = "uav" if src == TASKS else f"uav:{src.parent.name}"
    tasks = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    tasks = [t for t in tasks if not args.tasks or t["id"] in args.tasks]
    doc = {"meta": {"model": args.model, "bench": bench}, "tasks": {}}
    for i, task in enumerate(tasks, 1):
        rec = run_one(task, out.with_suffix("") / task["id"])
        doc["tasks"][task["id"]] = rec
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{i}/{len(tasks)}] {task['id']}: {'ĐẠT' if rec['success'] else 'KHÔNG'} {rec['secs']}s turns={rec['turns']} "
              f"{'; '.join(rec['why'])[:160]}", flush=True)
    recs = list(doc["tasks"].values())
    doc["aggregate"] = {"n": len(recs), "success": sum(r["success"] for r in recs)}
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(doc["aggregate"]))
    if os.environ.get("AO_EVAL_LEDGER", "") != "off":
        from . import eval_ledger
        eval_ledger.append(bench, tasks, args.model, {r["id"]: r["success"] for r in recs}, str(out))
    return doc


if __name__ == "__main__":
    main()
