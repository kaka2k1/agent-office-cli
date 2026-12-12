"""Per-task run metrics from the event log (audit gap G9): turns, tokens, model latency, tool calls/failures,
policy denials and approvals, repeat-guard hits, finish bounces, routing. Read-only over `events`; no new storage.
Served by GET /api/tasks/{id}/metrics; `summary(office)` aggregates every finished task per runner."""
from __future__ import annotations


def task_metrics(office, tid: int) -> dict:
    t = office.get_task(tid)
    if t is None:
        raise KeyError(tid)
    ev = office.events(tid, limit=100000)
    model = [e for e in ev if e["kind"] == "model"]
    data = [e.get("data") or {} for e in model]
    tools = [e for e in ev if e["kind"] == "tool_call"]
    tool_ok = [((e.get("data") or {}).get("ok")) for e in tools]
    routing = next(((e.get("data") or {}) for e in ev if e["kind"] == "routing"), {})
    dur = (t["finished_at"] or 0) - (t["started_at"] or 0) if t["finished_at"] and t["started_at"] else None
    return {
        "task_id": tid, "agent": t["agent_id"], "runner": t["runner"], "status": t["status"],
        "routed_via": routing.get("via"), "duration_s": round(dur, 1) if dur is not None else None,
        "turns": len(model), "model": next((d.get("model") for d in data if d.get("model")), None),
        "model_latency_s": round(sum(float(d.get("latency_s") or 0) for d in data), 2),
        "prompt_tokens": sum(int(d.get("prompt_eval_count") or 0) for d in data),
        "output_tokens": sum(int(d.get("eval_count") or 0) for d in data),
        "tool_calls": len(tools), "tool_failures": sum(1 for x in tool_ok if x is False),
        "repeats_blocked": sum(1 for e in tools if (e.get("data") or {}).get("repeat") or "lặp lại" in e["message"]
                               or "KHÔNG chạy lại" in e["message"]),
        "finish_bounces": sum(1 for e in ev if e["kind"] == "agent" and ("Finish bị" in e["message"])),
        "policy_denied": sum(1 for e in ev if e["kind"] == "policy_deny"),
        "approvals": sum(1 for e in ev if e["kind"] == "approval"),
        "subagent": next(((e.get("data") or {}).get("name") for e in ev if e["kind"] == "subagent"), None),
        "cost_usd": t["cost_usd"] or 0,
    }


def summary(office) -> dict:
    """Per-runner aggregate over finished tasks: n, success rate, mean turns/duration, tool failure rate."""
    out: dict[str, dict] = {}
    for t in office.list_tasks():
        if t["status"] not in ("done", "failed"):
            continue
        m = task_metrics(office, t["id"])
        r = out.setdefault(t["runner"], {"n": 0, "done": 0, "turns": 0, "duration_s": 0.0, "tool_calls": 0,
                                         "tool_failures": 0, "repeats_blocked": 0})
        r["n"] += 1
        r["done"] += t["status"] == "done"
        for k in ("turns", "tool_calls", "tool_failures", "repeats_blocked"):
            r[k] += m[k]
        r["duration_s"] += m["duration_s"] or 0
    for r in out.values():
        n = r["n"] or 1
        r.update(success_rate=round(r["done"] / n, 3), mean_turns=round(r["turns"] / n, 1),
                 mean_duration_s=round(r["duration_s"] / n, 1),
                 tool_failure_rate=round(r["tool_failures"] / max(1, r["tool_calls"]), 3))
    return out
