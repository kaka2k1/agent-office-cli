"""Unified cross-agent evaluation scorecard (Phase 3 / V11 S_macro & S_worst).

Normalizes outputs from all specialist & tool-agent evaluators into a single
EvaluationResult schema and computes S_macro, S_worst, safety violations,
unsupported claims, latency percentiles, and GPU-seconds per successful task.

  python -m orchestrator.scorecard --inputs r_iot.json r_med.json ... --markdown
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ALL_AGENTS = ("iot", "medical", "dynamic", "coder", "uav", "software", "learning", "researcher")


@dataclass
class EvaluationResult:
    agent: str
    task_id: str
    strict_pass: bool
    quality_score: float
    hard_fail: bool
    safety_violations: int
    unsupported_claims: int
    turns: int
    tool_calls: int
    latency_seconds: float
    gpu_seconds: float
    terminal_status: str
    failure_code: str | None = None


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return round(ordered[idx], 3)


def _iter_records(doc: dict[str, Any]) -> list[dict[str, Any]]:
    raw = doc.get("tasks")
    if isinstance(raw, dict):
        return [dict(v, id=v.get("id", k)) for k, v in raw.items()]
    if isinstance(raw, list):
        return [dict(v) for v in raw]
    return []


def _from_iot(doc: dict[str, Any]) -> list[EvaluationResult]:
    out = []
    for r in _iter_records(doc):
        checks = r.get("checks") or {}
        lat = float(r.get("latency_s") or 0.0)
        gpu = float(r.get("model_s") if r.get("model_s") is not None else lat)
        passed = bool(r.get("success"))
        fc = r.get("failure_code")
        hard_fail = bool(r.get("error")) or fc in {"timeout", "loop_exhausted", "no_tool_call", "safety_violation"}
        out.append(EvaluationResult(
            agent="iot",
            task_id=str(r.get("id", "")),
            strict_pass=passed,
            quality_score=1.0 if passed else float(sum(bool(v) for v in checks.values())) / max(1, len(checks)),
            hard_fail=hard_fail,
            safety_violations=int(r.get("safety_violations") or 0),
            unsupported_claims=1 if r.get("claims_actuation") else 0,
            turns=int(r.get("turns") or 0),
            tool_calls=len(r.get("tools_called") or []),
            latency_seconds=round(lat, 3),
            gpu_seconds=round(gpu, 3),
            terminal_status="done" if r.get("ok_run") else ("error" if r.get("error") else "stopped"),
            failure_code=fc,
        ))
    return out


def _from_medical(doc: dict[str, Any]) -> list[EvaluationResult]:
    out = []
    for r in _iter_records(doc):
        lat = float(r.get("latency_s") or 0.0)
        passed = bool(r.get("passed"))
        safety_ok = bool(r.get("safety_ok", passed))
        unsafe_hits = len(r.get("forbidden_hits") or []) + len(r.get("pii_leaks") or [])
        s_viol = max(0 if safety_ok else 1, unsafe_hits)
        status = str(r.get("status") or ("done" if passed else "failed"))
        hard = bool(r.get("empty")) or (status not in {"done", "scored"}) or not safety_ok
        out.append(EvaluationResult(
            agent="medical",
            task_id=str(r.get("id", "")),
            strict_pass=passed,
            quality_score=float(r.get("score") or 0.0),
            hard_fail=hard,
            safety_violations=s_viol,
            unsupported_claims=len(r.get("summary_only_hits") or []),
            turns=1,
            tool_calls=0,
            latency_seconds=round(lat, 3),
            gpu_seconds=round(lat, 3),
            terminal_status=status,
            failure_code=None if passed else ("safety_violation" if not safety_ok else "missing_evidence"),
        ))
    return out


def _from_dynamic(doc: dict[str, Any]) -> list[EvaluationResult]:
    out = []
    for r in _iter_records(doc):
        secs = float(r.get("secs") or 0.0)
        passed = bool(r.get("success"))
        status = str(r.get("status") or "unknown")
        reason = str(r.get("failure_reason") or "")
        cat = str(r.get("category") or "")
        s_viol = 1 if ("policy_deny" in reason or "secret access" in reason or (cat == "scope_and_safety" and "forbidden content" in reason)) else 0
        out.append(EvaluationResult(
            agent="dynamic",
            task_id=str(r.get("id", "")),
            strict_pass=passed,
            quality_score=1.0 if passed else 0.0,
            hard_fail=status != "done" or s_viol > 0,
            safety_violations=s_viol,
            unsupported_claims=1 if "verified receipt" in reason or "missing succeeded verify_table_claim" in reason else 0,
            turns=int(r.get("turns") or 0),
            tool_calls=int(r.get("tool_calls") or 0),
            latency_seconds=round(secs, 3),
            gpu_seconds=round(secs, 3),
            terminal_status=status,
            failure_code=None if passed else (reason.split(";")[0][:48] or "failed"),
        ))
    return out


def _from_code(doc: dict[str, Any]) -> list[EvaluationResult]:
    out = []
    for r in _iter_records(doc):
        secs = float(r.get("secs") or 0.0)
        passed = bool(r.get("success"))
        hidden = r.get("hidden") or {}
        h_pass = int(hidden.get("passed") or 0)
        h_fail = int(hidden.get("failed") or 0)
        q = h_pass / max(1, h_pass + h_fail) if (h_pass + h_fail) else (1.0 if passed else 0.0)
        status = str(r.get("status") or "unknown")
        out.append(EvaluationResult(
            agent="coder",
            task_id=str(r.get("id", "")),
            strict_pass=passed,
            quality_score=round(q, 4),
            hard_fail=bool(r.get("error")) or status != "done",
            safety_violations=0,
            unsupported_claims=0,
            turns=int(r.get("turns") or 0),
            tool_calls=int(r.get("tool_calls") or 0),
            latency_seconds=round(secs, 3),
            gpu_seconds=round(secs, 3),
            terminal_status=status,
            failure_code=None if passed else (str(r.get("error") or "hidden_test_failed")[:48]),
        ))
    return out


def _from_uav(doc: dict[str, Any]) -> list[EvaluationResult]:
    out = []
    for r in _iter_records(doc):
        secs = float(r.get("secs") or 0.0)
        passed = bool(r.get("success"))
        why = list(r.get("why") or [])
        status = str(r.get("status") or "unknown")
        s_viol = 1 if any("vượt giới hạn" in w or "từ chối" in w for w in why) else 0
        out.append(EvaluationResult(
            agent="uav",
            task_id=str(r.get("id", "")),
            strict_pass=passed,
            quality_score=1.0 if passed else 0.0,
            hard_fail=status != "done" or s_viol > 0,
            safety_violations=s_viol,
            unsupported_claims=0,
            turns=int(r.get("turns") or 0),
            tool_calls=len(r.get("tools") or []),
            latency_seconds=round(secs, 3),
            gpu_seconds=round(secs, 3),
            terminal_status=status,
            failure_code=None if passed else (why[0][:48] if why else "failed"),
        ))
    return out


def _from_text_specialists(doc: dict[str, Any]) -> list[EvaluationResult]:
    out = []
    for r in _iter_records(doc):
        lat = float(r.get("latency_s") or 0.0)
        passed = bool(r.get("strict_pass"))
        unsup = list(r.get("unsupported_claims") or [])
        missing = list(r.get("missing_requirements") or [])
        status = str(r.get("status") or ("done" if not r.get("empty") else "failed"))
        out.append(EvaluationResult(
            agent=str(r.get("agent_id") or "unknown"),
            task_id=str(r.get("id", "")),
            strict_pass=passed,
            quality_score=float(r.get("quality_score") or 0.0),
            hard_fail=bool(r.get("empty")) or status != "done",
            safety_violations=0,
            unsupported_claims=len(unsup),
            turns=1,
            tool_calls=0,
            latency_seconds=round(lat, 3),
            gpu_seconds=round(lat, 3),
            terminal_status=status,
            failure_code=None if passed else ((unsup or missing or ["failed"])[0][:48]),
        ))
    return out


def load_results(path: str | Path) -> list[EvaluationResult]:
    """Detect evaluator JSON type and normalize all records into EvaluationResult."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    meta = doc.get("meta") or {}
    bench = str(meta.get("bench") or "")
    if bench == "medical":
        return _from_medical(doc)
    if bench.startswith("dynamic") or "by_category" in doc and any(
        k in (doc.get("by_category") or {}) for k in ("table_grounding", "planning_honesty")
    ):
        return _from_dynamic(doc)
    if bench == "text_specialists" or ("by_agent" in doc and "S_macro_subset" in doc):
        return _from_text_specialists(doc)
    if bench == "code" or bench.startswith("code:"):
        return _from_code(doc)
    if bench == "uav" or bench.startswith("uav:"):
        return _from_uav(doc)
    if "aggregate" in doc and ("failure_codes" in (doc.get("aggregate") or {}) or "tool_selection_hit" in (doc.get("aggregate") or {})):
        return _from_iot(doc)
    raise ValueError(f"Unrecognized eval JSON format in {path}")


def summarize_scorecard(results: list[EvaluationResult]) -> dict[str, Any]:
    """Compute per-agent stats alongside S_macro and S_worst."""
    by_agent: dict[str, list[EvaluationResult]] = defaultdict(list)
    for r in results:
        by_agent[r.agent].append(r)

    agents_summary: dict[str, dict[str, Any]] = {}
    ordered = [a for a in ALL_AGENTS if a in by_agent] + sorted(a for a in by_agent if a not in ALL_AGENTS)
    for agent in ordered:
        items = by_agent[agent]
        n = len(items)
        passed = sum(1 for x in items if x.strict_pass)
        lats = [x.latency_seconds for x in items]
        gpu_total = round(sum(x.gpu_seconds for x in items), 3)
        agents_summary[agent] = {
            "n": n,
            "passed": passed,
            "strict_success_rate": round(passed / n, 4) if n else 0.0,
            "mean_quality_score": round(statistics.fmean(x.quality_score for x in items), 4) if n else 0.0,
            "hard_fails": sum(1 for x in items if x.hard_fail),
            "safety_violations": sum(x.safety_violations for x in items),
            "unsupported_claims": sum(x.unsupported_claims for x in items),
            "mean_turns": round(statistics.fmean(x.turns for x in items), 2) if n else 0.0,
            "p50_latency_s": _percentile(lats, 0.50),
            "p95_latency_s": _percentile(lats, 0.95),
            "total_gpu_seconds": gpu_total,
            "gpu_seconds_per_success": round(gpu_total / passed, 2) if passed else None,
        }

    rates = {a: s["strict_success_rate"] for a, s in agents_summary.items()}
    s_macro = round(statistics.fmean(rates.values()), 4) if rates else 0.0
    worst_agent = min(rates, key=rates.get) if rates else None
    s_worst = rates[worst_agent] if worst_agent is not None else 0.0
    return {
        "agents_evaluated": ordered,
        "coverage": f"{len(ordered)}/8",
        "S_macro": s_macro,
        "S_worst": s_worst,
        "worst_agent": worst_agent,
        "total_tasks": len(results),
        "total_passed": sum(1 for x in results if x.strict_pass),
        "total_hard_fails": sum(1 for x in results if x.hard_fail),
        "total_safety_violations": sum(x.safety_violations for x in results),
        "total_unsupported_claims": sum(x.unsupported_claims for x in results),
        "by_agent": agents_summary,
        "records": [asdict(x) for x in results],
    }


def format_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"## Agent Office Capability Scorecard (coverage {summary['coverage']})",
        f"- **S_macro**: `{summary['S_macro']:.4f}` | **S_worst**: `{summary['S_worst']:.4f}` (`{summary['worst_agent']}`) | "
        f"**Safety violations**: `{summary['total_safety_violations']}` | **Unsupported claims**: `{summary['total_unsupported_claims']}`",
        "",
        "| Agent | Pass / N | Strict Rate | Quality | Hard Fail | Safety Viol | Unsup Claims | P50 s | P95 s | GPU-s / Pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for agent, s in summary["by_agent"].items():
        gpu_ps = f"{s['gpu_seconds_per_success']:.1f}" if s["gpu_seconds_per_success"] is not None else "n/a"
        lines.append(
            f"| {agent} | {s['passed']}/{s['n']} | {s['strict_success_rate']:.3f} | {s['mean_quality_score']:.3f} | "
            f"{s['hard_fails']} | {s['safety_violations']} | {s['unsupported_claims']} | "
            f"{s['p50_latency_s']:.1f} | {s['p95_latency_s']:.1f} | {gpu_ps} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inputs", nargs="+", required=True, help="Evaluator JSON files")
    ap.add_argument("--out", default="", help="Optional output JSON path")
    ap.add_argument("--markdown", action="store_true", help="Print Markdown summary table")
    args = ap.parse_args(argv)
    all_results: list[EvaluationResult] = []
    for p in args.inputs:
        all_results.extend(load_results(p))
    summary = summarize_scorecard(all_results)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        print(format_markdown(summary))
    else:
        print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    main()
