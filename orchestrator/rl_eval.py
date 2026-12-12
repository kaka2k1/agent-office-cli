"""Metrics for the IoT diagnosis policy on holdout episodes + the no-regression comparison used by the gate.

Pure python (no torch): rl_loop produces completions, rl_rewards.score() scores them, aggregate() summarises.
"""
from __future__ import annotations

from .rl_episodes import FINDING_TYPES, Episode
from .rl_rewards import Score

# no-regression tolerances for promoting a candidate policy over the current baseline (base model or active policy)
TOL = {"mean_reward": 0.01, "schema_valid_rate": 0.01, "hallucination_rate": 0.02, "per_fault_macro": 0.02}


def aggregate(episodes: list[Episode], scores: list[Score]) -> dict:
    assert len(episodes) == len(scores)
    n = len(scores)
    valid = [s for s in scores if s.valid]
    findings = sum(s.n_findings for s in valid)
    hall = sum(s.n_hallucinated for s in valid)
    per_fault: dict[str, list[int]] = {k: [0, 0] for k in FINDING_TYPES}
    clean, clean_fa = 0, 0
    esc_ok = 0
    for e, s in zip(episodes, scores):
        for t in e.truth:
            per_fault[t.type][1] += 1
            per_fault[t.type][0] += int(s.matched.get(t.type, 0))
        if not e.truth:
            clean += 1
            clean_fa += int(s.valid and s.n_findings > 0)
        esc_ok += int(s.valid and s.parts.get("escalation") == 1.0)
    pfa = {k: (round(c / t, 4) if t else None) for k, (c, t) in per_fault.items()}
    present = [v for v in pfa.values() if v is not None]
    by_type: dict[str, list[float]] = {}
    for e, s in zip(episodes, scores):
        by_type.setdefault(e.device_type, []).append(s.reward)
    return {
        "n": n,
        "mean_reward": round(sum(s.reward for s in scores) / n, 4) if n else None,
        "schema_valid_rate": round(len(valid) / n, 4) if n else None,
        "safety_violations": sum(1 for s in scores if not s.safe),
        "hallucination_rate": round(hall / findings, 4) if findings else 0.0,
        "findings": findings,
        "clean_fleets": clean,
        "clean_false_alarm_rate": round(clean_fa / clean, 4) if clean else None,
        "escalation_accuracy": round(esc_ok / n, 4) if n else None,
        "per_fault_accuracy": pfa,
        "per_fault_macro": round(sum(present) / len(present), 4) if present else None,
        "per_fault_n": {k: t for k, (c, t) in per_fault.items()},
        "mean_reward_by_device_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_type.items())},
        "human_bonus_mean": round(sum(s.human for s in scores) / n, 6) if n else 0.0,
        "violation_examples": [v for s in scores for v in s.violations][:10],
    }


def compare(candidate: dict, baseline: dict, tol: dict | None = None) -> dict:
    """No-regression checks (candidate vs baseline metrics from aggregate()). Safety violations must be 0."""
    tol = {**TOL, **(tol or {})}
    checks = {
        "safety_violations_zero": {"passed": candidate["safety_violations"] == 0,
                                   "candidate": candidate["safety_violations"]},
        "mean_reward": {"passed": candidate["mean_reward"] >= baseline["mean_reward"] - tol["mean_reward"],
                        "candidate": candidate["mean_reward"], "baseline": baseline["mean_reward"]},
        "schema_valid_rate": {"passed": candidate["schema_valid_rate"]
                              >= baseline["schema_valid_rate"] - tol["schema_valid_rate"],
                              "candidate": candidate["schema_valid_rate"], "baseline": baseline["schema_valid_rate"]},
        "hallucination_rate": {"passed": candidate["hallucination_rate"]
                               <= baseline["hallucination_rate"] + tol["hallucination_rate"],
                               "candidate": candidate["hallucination_rate"],
                               "baseline": baseline["hallucination_rate"]},
        "per_fault_macro": {"passed": (candidate["per_fault_macro"] or 0)
                            >= (baseline["per_fault_macro"] or 0) - tol["per_fault_macro"],
                            "candidate": candidate["per_fault_macro"], "baseline": baseline["per_fault_macro"]},
        "same_holdout": {"passed": candidate.get("holdout_ids_sha256") == baseline.get("holdout_ids_sha256")
                         and candidate.get("holdout_ids_sha256") is not None},
    }
    drops = {k: round((baseline["per_fault_accuracy"].get(k) or 0) - (v or 0), 4)
             for k, v in candidate["per_fault_accuracy"].items()
             if v is not None and (baseline["per_fault_accuracy"].get(k) or 0) - v > 0.10}
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks,
            "notes": [f"per-fault drop >0.10 (thông tin, n nhỏ): {drops}"] if drops else []}
