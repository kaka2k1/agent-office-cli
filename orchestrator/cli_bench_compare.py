"""Paired comparison of two arms in a cli_bench results file (round 7 release gate).

  python -m orchestrator.cli_bench_compare results/r7.json --a b2 --b b3 [--boot 5000] [--margin 0.05]

Cluster = task (k trials per task are averaged first). Reports per-arm success / calls / prompt tokens / uncached
tokens / latency (mean, P95), exact two-sided McNemar on per-task majority outcomes, and paired bootstrap 95% CIs
(resampling tasks) for B - A on every metric. Gate (ChatGPT round 7): success non-inferior within `margin`, calls
-25%, prompt tokens -35%, latency -20%, P95 latency not higher.

Round 19 (ChatGPT + Gemini): `nmc` = normalized model cost in reference inference seconds,
  nmc = uncached_prompt_tokens / prefill_tps + completion_tokens / decode_tps + calls * call_overhead_s,
a contention-free efficiency metric for a shared GPU (wall-clock stays reported). Coefficients are calibrated once on a
clean GPU (H-matrix) and frozen before an ablation; `cost_per_true_pass` = total cost of ALL runs / true passes.
"""
from __future__ import annotations

import argparse
import json
import random
from math import comb
from pathlib import Path
from statistics import mean


COST_REF = {"prefill_tps": 300.0, "decode_tps": 45.0, "call_overhead_s": 0.3}  # placeholders until calibrated


def nmc(tel: dict, ref: dict | None = None) -> float:
    ref = ref or COST_REF
    unc = max(0, tel.get("prompt_tokens", 0) - tel.get("cached_prompt_tokens", 0))
    return (unc / ref["prefill_tps"] + tel.get("completion_tokens", 0) / ref["decode_tps"]
            + tel.get("calls", 0) * ref["call_overhead_s"])


def cost_per_true_pass(rows: dict, arm: str, ref: dict | None = None) -> dict:
    rs = [r for r in rows.values() if r["arm"] == arm]
    passes = sum(1 for r in rs if r["grade"]["ok"])
    tot_nmc = sum(nmc(r.get("telemetry") or {}, ref) for r in rs)
    tot_wall = sum(r["wall_s"] for r in rs)
    return {"runs": len(rs), "true_pass": passes, "nmc_total": round(tot_nmc, 1), "wall_total": round(tot_wall, 1),
            "nmc_per_true_pass": round(tot_nmc / passes, 1) if passes else None,
            "wall_per_true_pass": round(tot_wall / passes, 1) if passes else None}


def _per_task(rows: dict, arm: str) -> dict[str, dict[str, float]]:
    acc: dict[str, list[dict]] = {}
    for r in rows.values():
        if r["arm"] == arm:
            acc.setdefault(r["id"], []).append(r)
    out = {}
    for tid, rs in acc.items():
        tel = [r["telemetry"] for r in rs]
        out[tid] = {
            "success": mean(1.0 if r["grade"]["ok"] else 0.0 for r in rs),
            "calls": mean(t.get("calls", 0) for t in tel),
            "prompt": mean(t.get("prompt_tokens", 0) for t in tel),
            "uncached": mean(t.get("prompt_tokens", 0) - t.get("cached_prompt_tokens", 0) for t in tel),
            "wall": mean(r["wall_s"] for r in rs),
            "out": mean(t.get("completion_tokens", 0) for t in tel),
            "nmc": mean(nmc(t) for t in tel),
            "n": len(rs),
            "walls": [r["wall_s"] for r in rs],
        }
    return out


def gate_quality(rows: dict, arm: str) -> dict:
    """Gemini round 9: grade the self-verification against the hidden check.
    FAR = runs the agent reported "verified" that fail the hidden check; FRR = runs that pass the hidden check
    but ended not verified. Also counts runs that edited test files that existed before the run (tamper signal, reviewed by hand)."""
    rs = [r for r in rows.values() if r["arm"] == arm and "verification_status" in r]
    get = lambda r: r  # noqa: E731
    verified = [r for r in rs if get(r).get("verification_status") == "verified"]
    not_ver = [r for r in rs if get(r).get("verification_status") != "verified"]
    passed = [r for r in rs if r["grade"]["ok"]]
    far_n = sum(1 for r in verified if not r["grade"]["ok"])
    frr_n = sum(1 for r in passed if get(r).get("verification_status") != "verified")
    return {"runs": len(rs), "verified": len(verified),
            "FAR": round(far_n / len(verified), 3) if verified else None, "false_accepts": far_n,
            "FRR": round(frr_n / len(passed), 3) if passed else None, "false_rejects": frr_n,
            "not_verified": len(not_ver),
            "edited_existing_tests": sum(1 for r in rs if get(r).get("edited_existing_tests"))}


def _p95(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))] if xs else 0.0


def compare(doc: dict, a: str, b: str, boot: int = 5000, margin: float = 0.05, seed: int = 7) -> dict:
    pa, pb = _per_task(doc["rows"], a), _per_task(doc["rows"], b)
    tasks = sorted(set(pa) & set(pb))
    metrics = ("success", "calls", "prompt", "uncached", "out", "nmc", "wall")
    summ = {}
    for name, p in ((a, pa), (b, pb)):
        summ[name] = {m: round(mean(p[t][m] for t in tasks), 3) for m in metrics} if tasks else {}
        summ[name]["wall_p95"] = _p95([w for t in tasks for w in p[t]["walls"]])
        summ[name]["trials"] = sum(p[t]["n"] for t in tasks)
    maj_a = {t: pa[t]["success"] > 0.5 for t in tasks}
    maj_b = {t: pb[t]["success"] > 0.5 for t in tasks}
    b_only = sum(1 for t in tasks if maj_b[t] and not maj_a[t])
    a_only = sum(1 for t in tasks if maj_a[t] and not maj_b[t])
    n = a_only + b_only
    p = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(a_only, b_only) + 1)) / 2 ** n) if n else 1.0
    rng = random.Random(seed)
    ci = {}
    for m in metrics:
        diffs = []
        for _ in range(boot if tasks else 0):
            sample = [rng.choice(tasks) for _ in tasks]
            diffs.append(mean(pb[t][m] for t in sample) - mean(pa[t][m] for t in sample))
        diffs.sort()
        point = summ[b][m] - summ[a][m] if tasks else 0.0
        ci[m] = {"diff": round(point, 3),
                 "ci95": [round(diffs[int(0.025 * len(diffs))], 3), round(diffs[int(0.975 * len(diffs)) - 1], 3)]
                 if diffs else None}
    rel = lambda m: (summ[b][m] / summ[a][m] - 1.0) if tasks and summ[a][m] else 0.0  # noqa: E731
    gate = {
        "success_non_inferior": bool(ci["success"]["ci95"] and ci["success"]["ci95"][0] >= -margin),
        "calls_-25%": rel("calls") <= -0.25,
        "prompt_-35%": rel("prompt") <= -0.35,
        "latency_-20%": rel("wall") <= -0.20,
        "p95_not_higher": summ[b]["wall_p95"] <= summ[a]["wall_p95"] if tasks else False,
    }
    per_task = {t: {a: round(pa[t]["success"], 2), b: round(pb[t]["success"], 2),
                    f"calls_{a}": round(pa[t]["calls"], 1), f"calls_{b}": round(pb[t]["calls"], 1)} for t in tasks}
    return {"arms": [a, b], "tasks": len(tasks), "summary": summ,
            "relative": {m: round(rel(m), 3) for m in ("calls", "prompt", "uncached", "out", "nmc", "wall")},
            "cost_per_true_pass": {a: cost_per_true_pass(doc["rows"], a), b: cost_per_true_pass(doc["rows"], b),
                                   "ref": dict(COST_REF)},
            "mcnemar": {f"{b}_only": b_only, f"{a}_only": a_only, "exact_p": round(p, 4)},
            "bootstrap": ci, "gate": gate, "gate_quality": {a: gate_quality(doc["rows"], a), b: gate_quality(doc["rows"], b)},
            "per_task": per_task}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--prefill-tps", type=float, default=COST_REF["prefill_tps"])
    ap.add_argument("--decode-tps", type=float, default=COST_REF["decode_tps"])
    ap.add_argument("--call-overhead", type=float, default=COST_REF["call_overhead_s"])
    args = ap.parse_args(argv)
    COST_REF.update(prefill_tps=args.prefill_tps, decode_tps=args.decode_tps, call_overhead_s=args.call_overhead)
    doc = json.loads(Path(args.results).read_text(encoding="utf-8"))
    res = compare(doc, args.a, args.b, args.boot, args.margin)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    main()
