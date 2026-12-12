"""Offline re-scoring of saved holdout outputs with the CURRENT reward (rl_rewards.score), no model or GPU needed.

  python -m orchestrator.rl_rescore --episodes <episodes.jsonl> --outputs <round_r/holdout_outputs.jsonl> [--json]

episodes.jsonl: Episode.to_json() rows (rl_episodes main --out). holdout_outputs.jsonl: rows written by
rl_loop.evaluate_policy ({id, output, reward, ...}). Prints the mean reward stored with the outputs ("old": the reward
in force when they were produced) next to the mean under the current reward ("new"), then the hallucination /
false-alarm metrics recomputed from the outputs, and the mean new reward split by those metrics so the reader can
check the reward moves the same way as the metrics. Human feedback is not applied (none was recorded for the rounds).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .rl_episodes import Episode
from .rl_eval import aggregate
from .rl_rewards import score


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def rescore(episodes_path: str | Path, outputs_path: str | Path) -> dict:
    eps: dict[str, Episode] = {}
    for line in Path(episodes_path).read_text("utf-8").splitlines():
        if line.strip():
            e = Episode.from_json(json.loads(line))
            eps[e.id] = e
    rows = [json.loads(line) for line in Path(outputs_path).read_text("utf-8").splitlines() if line.strip()]
    missing = [r["id"] for r in rows if r["id"] not in eps]
    if missing:
        raise KeyError(f"{len(missing)} output(s) without episode, e.g. {missing[:3]}")
    episodes = [eps[r["id"]] for r in rows]
    scores = [score(r.get("output") or "", e) for e, r in zip(episodes, rows)]
    old = [float(r["reward"]) for r in rows if r.get("reward") is not None]
    new = [s.reward for s in scores]
    metrics = aggregate(episodes, scores)
    buckets = {
        "clean_fleet_with_false_alarm": [s.reward for e, s in zip(episodes, scores) if not e.truth and s.n_findings],
        "clean_fleet_no_finding": [s.reward for e, s in zip(episodes, scores) if not e.truth and not s.n_findings],
        "faulty_fleet_with_hallucination": [s.reward for s in scores if s.n_hallucinated and s.valid],
        "no_hallucination": [s.reward for s in scores if s.valid and not s.n_hallucinated],
        "invalid_output": [s.reward for s in scores if not s.valid],
    }
    return {
        "n": len(rows),
        "mean_reward_old": _mean(old) if len(old) == len(rows) else None,
        "mean_reward_new": _mean(new),
        "metrics": {k: metrics[k] for k in ("schema_valid_rate", "safety_violations", "hallucination_rate",
                                            "clean_false_alarm_rate", "per_fault_macro", "escalation_accuracy")},
        "mean_new_reward_by_bucket": {k: {"n": len(v), "mean": _mean(v)} for k, v in buckets.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Chấm lại offline holdout outputs bằng reward hiện tại")
    ap.add_argument("--episodes", required=True, help="episodes .jsonl (rl_episodes --out)")
    ap.add_argument("--outputs", required=True, help="*_holdout_outputs.jsonl")
    ap.add_argument("--json", action="store_true", help="in JSON thay vì bảng")
    a = ap.parse_args(argv)
    res = rescore(a.episodes, a.outputs)
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return 0
    print(f"n = {res['n']}")
    print(f"mean reward  old (stored) = {res['mean_reward_old']}   new (reward v2) = {res['mean_reward_new']}")
    for k, v in res["metrics"].items():
        print(f"  {k:24s} {v}")
    print("mean new reward by bucket:")
    for k, v in res["mean_new_reward_by_bucket"].items():
        print(f"  {k:32s} n={v['n']:<4d} mean={v['mean']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
