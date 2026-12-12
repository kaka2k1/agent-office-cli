"""Paired CPU benchmark for reliability-weighted IoT feedback distillation."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .iotp_analytics import analyze, config_with
from .iotp_eval import scenarios, score
from .iotp_registry import get_type
from .learn_gate import TOL_FA, TOL_PREC, TOL_RECALL
from .learn_lessons import distill_rows
from .learn_reliability import detector_score
from .learn_store import pick_for_verification

DEV_SEEDS = tuple(range(3100, 3120))
CONFIRMATION_SEEDS = tuple(range(8100, 8120))
RHOS = (.02, .05, .10, .25)
TYPES = ("pump_motor", "ev_charger", "env_sensor", "modbus_plc")
SOURCES = {
    "senior": (.93, .76, .86, .92),
    "junior": (.76, .59, .82, .69),
    "field": (.83, .88, .58, .72),
    "judge": (.58, .83, .75, .61),
    "threshold_advocate": (.77, .70, .81, .73),
}
BASE_METHODS = ("naive", "verified_only", "ctx_eb", "small_loss", "hybrid")
RHO_THRESHOLDS = (.10, .15, .25)
METRICS = ("recall", "precision", "clean_fa", "f1", "lesson_accuracy")
SHIFT = (1.0, 2.2)
N_DEVICES = 3
SAMPLES = 320
BOOTSTRAPS = 4000


def workload(dtype: str, seed: int):
    hours = (SAMPLES + .5) * get_type(dtype).sample_interval_s / 3600
    return scenarios(dtype, seed, hours, N_DEVICES, SHIFT)


def simulate_feedback(seed: int) -> tuple[list[dict], dict[str, int]]:
    """Sample one source per finding. Keep the oracle outside the feedback presented to learners."""
    rng = random.Random(seed)
    hidden, feedback = {}, []
    for type_idx, dtype in enumerate(TYPES):
        interval = get_type(dtype).sample_interval_s
        for batch in range(2):
            for scenario, rows, faults, _, index in workload(dtype, seed * 10 + batch):
                findings = analyze(rows, dtype)["findings"]
                labels, _ = score(findings, faults, index, interval)
                for i, (finding, truth) in enumerate(zip(findings, labels)):
                    source = rng.choice(tuple(SOURCES))
                    kind = finding["kind"]
                    accuracy = SOURCES[source][type_idx]
                    if kind in ("drift", "noise"):
                        accuracy += -.11 if source in ("junior", "judge") else .04
                    claim = truth if rng.random() < accuracy else not truth
                    if source == "threshold_advocate" and rng.random() < .75:
                        claim = False
                    correction = not claim and rng.random() < .25
                    signal = "correction" if correction else ("confirm" if claim else "false_alarm")
                    ref = f"sim:{seed}:{dtype}:{batch}:{scenario}:{i}"
                    hidden[ref] = int(truth)
                    advice = (f"Kiểm tra nguyên nhân {kind} trên {dtype} tại vị trí đã nêu." if claim else
                              f"Đối chiếu {kind} trên {dtype} với nhiễu trước khi ghi nhận lỗi.")
                    feedback.append({"id": len(feedback) + 1, "source_id": source, "device_type": dtype,
                                     "task_type": "diagnose_device", "target_kind": kind, "target_ref": ref,
                                     "label": int(claim), "signal": signal, "detector_score": detector_score(finding, interval),
                                     "verified": 0, "physical": 0, "ts": 1.0, "text": advice,
                                     "output": finding["claim"] if correction else None,
                                     "corrected_output": advice if correction else None})
    return feedback, hidden


def add_verification(feedback: list[dict], hidden: dict, rho: float, seed: int) -> list[dict]:
    sampled = pick_for_verification(feedback, round(rho * len(feedback)), seed)
    outcomes = [{**row, "id": len(feedback) + i, "signal": "outcome", "source_id": "sim_verifier",
                 "verified": 1, "label": hidden[row["target_ref"]], "text": None,
                 "output": None, "corrected_output": None} for i, row in enumerate(sampled, 1)]
    return feedback + outcomes


def measure(dtype: str, panel, overrides: dict) -> dict:
    cfg = config_with(dtype, overrides)
    interval = get_type(dtype).sample_interval_s
    counts = Counter()
    for scenario, rows, faults, dev_days, index in panel:
        findings = analyze(rows, dtype, cfg)["findings"]
        matches, detections = score(findings, faults, index, interval)
        counts.update(tp=sum(matches), found=len(matches), hit=sum(hit for _, hit, _ in detections),
                      faults=len(detections), clean_alarms=len(matches) if scenario is None else 0,
                      device_days=dev_days if scenario is None else 0)
    return dict(counts)


def metrics(counts: dict) -> dict:
    recall = counts["hit"] / counts["faults"]
    precision = counts["tp"] / counts["found"] if counts["found"] else 0.0
    lessons = counts.get("lessons", 0)
    return {"recall": recall, "precision": precision, "clean_fa": counts["clean_alarms"] / counts["device_days"],
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "lesson_accuracy": counts.get("correct", 0) / lessons if lessons else None}


def within_gate(base: dict, candidate: dict) -> bool:
    return (candidate["recall"] >= base["recall"] - TOL_RECALL
            and candidate["precision"] >= base["precision"] - TOL_PREC
            and candidate["clean_fa"] <= base["clean_fa"] + TOL_FA)


def evaluate_seed(seed: int, rho_thresholds: tuple[float, ...]):
    feedback, hidden = simulate_feedback(seed)
    by_id = {f["id"]: f for f in feedback}
    panels = {dtype: workload(dtype, seed * 10 + 5) for dtype in TYPES}
    cache = {}

    def measured(dtype, overrides):
        key = dtype, tuple(sorted(overrides.items()))
        if key not in cache:
            cache[key] = measure(dtype, panels[dtype], overrides)
        return cache[key]

    def combined(overrides):
        total = Counter()
        for dtype in TYPES:
            total.update(measured(dtype, overrides.get(dtype, {})))
        return total

    base = combined({})
    yield {"seed": seed, "rho": None, "method": "unchanged", "counts": dict(base)}
    variants = [(method, None) for method in BASE_METHODS] + [("hybrid_rho", t) for t in rho_thresholds]
    for rho in RHOS:
        labelled = add_verification(feedback, hidden, rho, seed + int(rho * 1000))
        for method, threshold in variants:
            lessons = distill_rows(labelled, now=1.0, method=method, rho_threshold=threshold)
            overrides, correct, total = {}, 0, 0
            for lesson in lessons:
                if lesson["status"] != "ok":
                    continue
                total += 1
                if lesson["kind"] == "param":
                    param = lesson["param"]
                    dtype = param["device_type"]
                    change = {param["param"]: param["value"]}
                    overrides.setdefault(dtype, {}).update(change)
                    old = metrics(measured(dtype, {}))
                    new = metrics(measured(dtype, change))
                    correct += int(within_gate(old, new) and new["f1"] > old["f1"] + 1e-12)
                else:
                    claims = [by_id[i] for i in lesson["provenance"]]
                    correct += int(sum(f["label"] == hidden[f["target_ref"]] for f in claims) > len(claims) / 2)
            counts = combined(overrides)
            counts.update(correct=correct, lessons=total)
            yield {"seed": seed, "rho": rho, "method": method, "threshold": threshold,
                   "n_feedback": len(feedback), "n_verified": len(labelled) - len(feedback), "counts": dict(counts),
                   "overrides": overrides, "within_gate": within_gate(metrics(base), metrics(counts)),
                   "quarantined": sum(lesson["status"] == "quarantined" for lesson in lessons)}


def aggregate(rows: list[dict], resamples: list[list[int]], reference: list[dict] | None = None) -> dict:
    def pooled(records, indexes):
        counts = Counter()
        for i in indexes:
            counts.update(records[i]["counts"])
        return metrics(counts)

    def compute(indexes):
        values = pooled(rows, indexes)
        if reference is None:
            return values
        baseline = pooled(reference, indexes)
        return {k: values[k] - baseline[k] if values[k] is not None and baseline[k] is not None else None
                for k in METRICS}

    means = compute(range(len(rows)))
    draws = [compute(sample) for sample in resamples]
    result = {}
    for key, mean in means.items():
        vals = sorted(d[key] for d in draws if d[key] is not None)
        ci = [vals[round(p * (len(vals) - 1))] for p in (.025, .975)] if vals else None
        result[key] = {"value": mean, "ci95": ci}
    return result


def summarize(rows: list[dict]) -> list[dict]:
    by_key = {}
    for row in sorted(rows, key=lambda x: x["seed"]):
        by_key.setdefault((row["rho"], row["method"], row.get("threshold")), []).append(row)
    n = len(next(iter(by_key.values())))
    rng = random.Random(1528)
    samples = [[rng.randrange(n) for _ in range(n)] for _ in range(BOOTSTRAPS)]
    result = []
    for (rho, method, threshold), group in by_key.items():
        reference = by_key.get((rho, "ctx_eb", None))
        unchanged = by_key[(None, "unchanged", None)]
        result.append({"rho": rho, "method": method, "threshold": threshold,
                       "metrics": aggregate(group, samples),
                       "delta_ctx_eb": aggregate(group, samples, reference) if reference else None,
                       "delta_unchanged": aggregate(group, samples, unchanged),
                       "seed_gate_passes": sum(r.get("within_gate", True) for r in group),
                       "lessons": sum(r["counts"].get("lessons", 0) for r in group),
                       "changed_seeds": sum(bool(r.get("overrides")) for r in group)})
    return result


def choose_default(summary: list[dict]) -> dict:
    # Require paired evidence of an F1 gain at some budget and no material degradation at any budget.
    variants = {(r["method"], r["threshold"]) for r in summary if r["rho"] is not None}
    ranks = {}
    for variant in variants:
        rows = [r for r in summary if (r["method"], r["threshold"]) == variant]
        deltas = [r["delta_ctx_eb"] for r in rows]
        rank = sum(d["f1"]["value"] for d in deltas) / len(deltas)
        qualifies = (any(d["f1"]["ci95"][0] > 0 for d in deltas) and all(
            d["recall"]["ci95"][0] >= -TOL_RECALL and d["precision"]["ci95"][0] >= -TOL_PREC
            and d["clean_fa"]["ci95"][1] <= TOL_FA and d["f1"]["ci95"][0] >= -.02
            and (d["lesson_accuracy"]["ci95"] is None or d["lesson_accuracy"]["ci95"][0] >= -.05)
            for d in deltas))
        ranks[variant] = rank, qualifies
    best_rho = max(RHO_THRESHOLDS, key=lambda t: (ranks[("hybrid_rho", t)][0], t))
    eligible = [v for v, (_, ok) in ranks.items() if ok and (v[0] != "hybrid_rho" or v[1] == best_rho)]
    method, threshold = max(eligible, key=lambda v: (ranks[v][0], v[0])) if eligible else ("ctx_eb", None)
    return {"method": method, "threshold": threshold, "rho_rule_threshold": best_rho,
            "rho_dev_mean_f1_delta": {str(t): ranks[("hybrid_rho", t)][0] for t in RHO_THRESHOLDS}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "confirmation"))
    parser.add_argument("--out", type=Path, default=Path("docs/iotp_results/iot_nrf"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    raw_path = args.out / "results.jsonl"
    lock_path = args.out / "dev-selection.json"
    summary_path = args.out / f"{args.phase}-metrics.json"
    if summary_path.exists() or (args.phase == "dev" and raw_path.exists()):
        parser.error("results already present; use a new output path")
    if args.phase == "dev":
        seeds, thresholds = DEV_SEEDS, RHO_THRESHOLDS
    else:
        locked = json.loads(lock_path.read_text(encoding="utf-8"))
        seeds, thresholds = CONFIRMATION_SEEDS, (locked["rho_rule_threshold"],)
    rows = []
    for seed in seeds:
        rows.extend(dict(row, split=args.phase) for row in evaluate_seed(seed, thresholds))
        print(f"{args.phase} {seed}: {len(rows)} paired rows", flush=True)
    summary = summarize(rows)
    with raw_path.open("a", encoding="utf-8") as dest:
        for row in rows:
            dest.write(json.dumps(row, allow_nan=False) + "\n")
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.phase == "dev":
        locked = choose_default(summary)
        lock_path.write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(locked), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
