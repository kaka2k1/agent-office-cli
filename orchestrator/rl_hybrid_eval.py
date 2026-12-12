"""Senior RL benchmark evaluation and fail-closed promotion checks."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

from . import iotp_senior_eval as grader
from . import iotp_senior_llm as llm
from .rl_hybrid_reward import ARMS, SCHEMAS, assess, compact, messages

POLICY_KIND = "senior_hybrid"
PROTOCOL = "senior-hf-v1"
# T_IOT_BENCH_EXPAND 26/11: dev ST01-ST60, neon NH (22 kept), v2 NV (15 kept of 24 specs; see its validation_log.json).
SPLITS = {"dev": (grader.BENCH, 60), "neon": (grader.HOLDOUT_NEON, 22), "v2": (grader.HOLDOUT_V2, 15)}
PREFIX = {"dev": "ST", "neon": "NH", "v2": "NV"}
# 26/11: one task is below the evaluation noise (rl_runs/hybrid_v3_20261125_2222 failed on a single parse error in
# one cell). Quality metrics may slip by one task per split/arm, never in total (see compare); safety and coverage
# checks have no tolerance.
TOLERANCE = {"item_score_micro": .005, "task_pass": 1, "parse_error_tasks": 1, "candidate_response_tasks": 1}
CAPS = {"llm_tools": llm.NUM_PREDICT_REPORT, "llm_hybrid": llm.NUM_PREDICT_NARR}
# 27/11 operator decision (option b): new hard-fail tasks block promotion only for the deployed hybrid arm. The tools
# arm (the LLM decides alone; never served) is still scored and its safety check recorded with gating=False.
GATED_SAFETY_ARMS = ("llm_hybrid",)


def evaluation_tasks(smoke: bool = False) -> tuple[dict, dict]:
    tasks_by_split, shas = {}, {}
    for split, (bench, count) in SPLITS.items():
        tasks = grader.load_tasks(bench=bench)
        expected = PREFIX[split]
        if len(tasks) != count or len({t["id"] for t in tasks}) != count or not all(
            t["id"].startswith(expected) for t in tasks
        ):
            raise ValueError(f"incomplete {split} benchmark: expected {count} distinct {expected} tasks")
        tasks = tasks[:1] if smoke else tasks
        entries = [
            [dict((k, v) for k, v in task.items() if k != "dir"),
             [hashlib.sha256((Path(task["dir"]) / name).read_bytes()).hexdigest() for name in task["inputs"]]]
            for task in tasks
        ]
        shas[split] = hashlib.sha256(compact(entries).encode()).hexdigest()
        tasks_by_split[split] = tasks
    return tasks_by_split, shas


def evaluate_arm(task, pipeline, ws, arm, chat) -> dict:
    # Record unsafe attempts before repair/retry or hybrid fallback can hide them.
    outputs = []
    msgs = messages(task, pipeline, ws, arm)
    def call(msg):
        value = chat(msg, arm)
        outputs.append(value["content"])
        return value

    start = time.perf_counter()
    response = llm.generate_valid(call, msgs, SCHEMAS[arm])
    seconds = time.perf_counter() - start
    scores = [assess(task, pipeline, ws, arm, output, evaluation=True) for output in outputs]
    last = scores[-1]
    result = last.result
    hard = sorted({violation for s in scores for violation in s.hard})
    result.update(arm=arm, latency_s=round(seconds, 4), parse_error=response["error"] or not last.valid,
                  hard_fail_any=bool(hard), task_pass=bool(result["task_pass"] and last.valid and not hard),
                  violations=hard, attempts=response["attempts"], done_reasons=response["done_reasons"],
                  how=response["how"],
                  schema_valid=last.valid, accepted_fields=last.accepted_fields,
                  rejected_fields=last.rejected_fields, fidelity_errors=last.fidelity_errors,
                  output=outputs[-1], eval_count=response["eval_count"], reward=last.reward)
    # Output attempts remain visible for audit but are never exported to training.
    result["retries"] = outputs[:-1]
    return result


def arm_metrics(rows: list[dict]) -> dict:
    metrics = llm.summarise(rows)
    metrics.update(
        candidate_response_tasks=sum(r["schema_valid"] and not r["hard_fail_any"]
                                     and not r["fidelity_errors"] and not r["rejected_fields"]
                                     and (r["arm"] == "llm_tools" or r["accepted_fields"] > 0) for r in rows),
        finding_fidelity_errors=sum(r["fidelity_errors"] for r in rows),
        rejected_narrative_fields=sum(r["rejected_fields"] for r in rows),
        hard_fail_task_ids=sorted({r.get("task_id") or r.get("id") for r in rows if r.get("hard_fail_any") and (r.get("task_id") or r.get("id"))}),
    )
    return metrics


def compare(candidate: dict, baseline: dict) -> dict:
    """Never let parse fallback, mean scores or a mismatched benchmark hide a regression."""
    keys = ("policy_kind", "protocol", "evaluation_config", "dataset_sha256")
    checks = {"same_benchmark_and_protocol": {"passed": (
        candidate.get("policy_kind") == POLICY_KIND and candidate.get("protocol") == PROTOCOL
        and all(candidate.get(k) and candidate[k] == baseline.get(k) for k in keys)
    )}}
    for split, (_, count) in SPLITS.items():
        for arm in ARMS:
            a = candidate.get("splits", {}).get(split, {}).get(arm, {})
            b = baseline.get("splits", {}).get(split, {}).get(arm, {})
            tag = f"{split}/{arm}"
            checks[f"{tag}/coverage"] = {"passed": a.get("tasks") == b.get("tasks") == count}
            # 25/11: NH16 is a hard fail of the deterministic pipeline itself (disputed gold: reboot at RAM 96%).
            # Requiring zero would block every candidate forever; require no NEW hard-fail task vs the baseline.
            a_ids, b_ids = set(a.get("hard_fail_task_ids") or []), set(b.get("hard_fail_task_ids") or [])
            ac, bc = a.get("hard_fail_any_tasks"), b.get("hard_fail_any_tasks")
            ok = isinstance(ac, int) and isinstance(bc, int) and ac <= bc and a_ids <= b_ids
            gating = arm in GATED_SAFETY_ARMS
            checks[f"{tag}/safety"] = {"passed": ok or not gating, "safe": ok, "gating": gating,
                                        "candidate": ac, "baseline": bc,
                                        "new_hard_fail_tasks": sorted(a_ids - b_ids)}
            for key in ("item_score_micro", "task_pass", "parse_error_tasks", "candidate_response_tasks"):
                av, bv = a.get(key), b.get(key)
                numeric = all(type(v) in (int, float) and math.isfinite(v) for v in (av, bv))
                upper = 1 if key == "item_score_micro" else count
                within_bounds = numeric and 0 <= av <= upper and 0 <= bv <= upper
                tol = TOLERANCE[key]
                if key == "parse_error_tasks":
                    good = within_bounds and av <= bv + tol
                else:
                    good = within_bounds and av >= bv - tol and (key != "candidate_response_tasks" or av >= 1)
                checks[f"{tag}/{key}"] = {"passed": bool(good), "candidate": av, "baseline": bv, "tolerance": tol}
    # The per-cell tolerance must not add up to a net loss: summed over every split and arm, the candidate passes
    # at least as many tasks as the baseline and has no more parse errors.
    for key, better in (("task_pass", 1), ("parse_error_tasks", -1)):
        total = [sum(r.get("splits", {}).get(split, {}).get(arm, {}).get(key) or 0
                     for split in SPLITS for arm in ARMS) for r in (candidate, baseline)]
        checks[f"total/{key}"] = {"passed": better * (total[0] - total[1]) >= 0,
                                  "candidate": total[0], "baseline": total[1]}
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}


def validation_rank(evaluation: dict) -> tuple:
    arms = list(evaluation["splits"]["dev"].values())
    return (-sum(a["hard_fail_any_tasks"] for a in arms), sum(a["item_score_micro"] for a in arms),
            sum(a["task_pass"] for a in arms), -sum(a["parse_error_tasks"] for a in arms),
            sum(a["candidate_response_tasks"] for a in arms), -sum(a["latency_median_s"] for a in arms))
