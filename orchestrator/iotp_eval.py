"""Eval harness for the generic IoT analytics on noisy simulated fleets (train/holdout seeds kept apart).

Per (device type, seed): one clean fleet + one fleet per supported fault kind (1 faulty device of 5).
* recall per fault kind      = injected faults detected by a compatible finding on the same device/field,
                               overlapping the fault window (+-TOL samples)
* precision per finding kind = findings that overlap a compatible injected fault / all findings of that kind
* false alarms               = findings per device-day on CLEAN fleets (all kinds), plus per kind
* detection delay            = median (first matching finding start - fault start), seconds
Thresholds are tuned per detector on TRAIN seeds only (grid search on F1 with false alarms counted as FP);
numbers reported for HOLDOUT seeds (same generator, unseen seeds) and a SHIFTED holdout (noise x1.3-1.8).

Honest limit: simulator and detectors were written by the same team; holdout seeds protect against
over-fitting thresholds to specific seeds, not against the simulator being unrealistic.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

from .iotp_analytics import DetectorConfig, analyze, default_config, parse_rows
from .iotp_registry import load_types, synthetic_types
from .iotp_sim import FAULT_KINDS, simulate_fleet, supported_faults

TOL = 5
DETECTS = {  # fault kind -> finding kinds that count as detecting it
    "spike": {"spike"}, "stuck": {"stuck"}, "drift": {"drift", "range_violation"}, "noise": {"noise"},
    "dropout": {"gap"}, "overrange": {"range_violation"}, "actuator_failure": {"actuator_mismatch"},
}
COMPAT = {  # finding kind -> fault kinds that make it a true positive
    "range_violation": {"overrange", "drift", "spike"}, "gap": {"dropout"}, "stuck": {"stuck"},
    "spike": {"spike", "overrange"}, "noise": {"noise"}, "drift": {"drift", "overrange"},
    "actuator_mismatch": {"actuator_failure"}, "counter_decrease": set(),
}
GRID = {
    "spike": ("spike_z", [6.0, 8.0, 10.0, 12.0]),
    "noise": ("noise_ratio", [2.5, 3.0, 4.0, 5.0]),
    "drift": ("drift_k", [3.0, 4.0, 5.0, 6.0]),
    "stuck": ("stuck_min", [6, 10, 15, 20]),
    "gap": ("gap_factor", [2.0, 3.0, 5.0]),
    "range_violation": ("range_min", [1, 2, 3]),
}
TRAIN_SEEDS = (0, 1, 2)
HOLDOUT_SEEDS = (1000, 1001, 1002)


def scenarios(dtype: str, seed: int, hours: float, n_devices: int, noise_mult=(1.0, 1.0)):
    import json as _j
    dt = load_types()[dtype]
    out = []
    for k in [None, *supported_faults(dt)]:
        rows, truth = simulate_fleet(dtype, n_devices, hours, seed=seed * 31 + (0 if k is None else 1 + FAULT_KINDS.index(k)),
                                     faults=[{"device": 0, "kind": k}] if k else [], noise_mult=noise_mult)
        rows = parse_rows("\n".join(_j.dumps(r) for r in rows))
        idx = {}
        for r in sorted(rows, key=lambda r: r["_t"]):
            idx.setdefault(r["device_id"], []).append(r["_t"])
        out.append((k, rows, truth, n_devices * hours / 24.0, idx))
    return out


def _fault_window_t(ft, step):
    from .iotp_sim import T0
    t0 = T0.timestamp()
    return t0 + (ft.start_idx - TOL) * step, t0 + (ft.end_idx + TOL) * step


def _ftime(f, idx):
    ts = idx[f["device_id"]]
    return ts[f["start_idx"]], ts[min(f["end_idx"], len(ts)) - 1]


def score(findings, truth, idx, step):
    """Return per-finding TP flags and per-fault (detected, delay_s)."""
    fl = []
    for f in findings:
        fa, fb = _ftime(f, idx)
        ok = False
        for ft in truth:
            wa, wb = _fault_window_t(ft, step)
            if ft.device == f["device_id"] and ft.kind in COMPAT.get(f["kind"], ()) \
                    and (ft.field == f["field"] or "*" in (ft.field, f["field"])) and fa <= wb and wa <= fb:
                ok = True
        fl.append(ok)
    det = []
    for ft in truth:
        wa, wb = _fault_window_t(ft, step)
        hits = []
        for f in findings:
            fa, fb = _ftime(f, idx)
            if f["device_id"] == ft.device and f["kind"] in DETECTS[ft.kind] \
                    and (ft.field == f["field"] or "*" in (ft.field, f["field"])) and fa <= wb and wa <= fb:
                hits.append(max(0.0, fa - (wa + TOL * step)))
        det.append((ft.kind, bool(hits), min(hits) if hits else None))
    return fl, det


def _pct(xs, q):
    """Nearest-rank-with-interpolation percentile of detection delays (None when nothing was detected)."""
    if not xs:
        return None
    s = sorted(xs)
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 1)


def _empty():
    return {"tp": 0, "fp": 0, "faults": 0, "detected": 0, "delays": [], "clean_alarms": 0}


def evaluate(configs: dict[str, DetectorConfig] | None = None, seeds=HOLDOUT_SEEDS, types=None,
             hours: float = 24, n_devices: int = 5, noise_mult=(1.0, 1.0)) -> dict:
    types = list(types or synthetic_types())
    configs = configs or {}
    by_find: dict[str, dict] = {}
    by_fault: dict[str, dict] = {}
    clean_dev_days, clean_alarms = 0.0, 0
    per_type = {}
    for t in types:
        step = load_types()[t].sample_interval_s
        cfg = configs.get(t) or default_config(t)
        t_alarm, t_days, t_det, t_faults = 0, 0.0, 0, 0
        for seed in seeds:
            for k, rows, truth, devdays, idx in scenarios(t, seed, hours, n_devices, noise_mult):
                fs = analyze(rows, t, cfg)["findings"]
                fl, det = score(fs, truth, idx, step)
                for f, ok in zip(fs, fl):
                    b = by_find.setdefault(f["kind"], _empty())
                    b["tp" if ok else "fp"] += 1
                    if k is None:
                        b["clean_alarms"] += 1
                for kind, hit, delay in det:
                    b = by_fault.setdefault(kind, _empty())
                    b["faults"] += 1
                    b["detected"] += hit
                    t_faults += 1
                    t_det += hit
                    if delay is not None:
                        b["delays"].append(delay)
                if k is None:
                    clean_dev_days += devdays
                    clean_alarms += len(fs)
                    t_alarm += len(fs)
                    t_days += devdays
        per_type[t] = {"recall": round(t_det / t_faults, 3) if t_faults else None,
                       "clean_false_alarms_per_device_day": round(t_alarm / t_days, 3) if t_days else None}
    res = {"seeds": list(seeds), "hours": hours, "n_devices": n_devices, "noise_mult": list(noise_mult),
           "fault_recall": {}, "finding_precision": {}, "per_type": per_type}
    for kind, b in sorted(by_fault.items()):
        res["fault_recall"][kind] = {"faults": b["faults"], "detected": b["detected"],
                                     "recall": round(b["detected"] / b["faults"], 3),
                                     "median_delay_s": round(median(b["delays"]), 1) if b["delays"] else None,
                                     "delay_p75_s": _pct(b["delays"], 0.75), "delay_p90_s": _pct(b["delays"], 0.90)}
    for kind, b in sorted(by_find.items()):
        n = b["tp"] + b["fp"]
        res["finding_precision"][kind] = {"findings": n, "tp": b["tp"], "precision": round(b["tp"] / n, 3),
                                          "clean_false_alarms_per_device_day":
                                              round(b["clean_alarms"] / clean_dev_days, 3) if clean_dev_days else None}
    res["clean_false_alarms_per_device_day"] = round(clean_alarms / clean_dev_days, 3) if clean_dev_days else None
    tot_f = sum(b["faults"] for b in by_fault.values())
    res["macro_recall"] = round(sum(v["recall"] for v in res["fault_recall"].values()) / max(1, len(by_fault)), 3)
    res["micro_recall"] = round(sum(b["detected"] for b in by_fault.values()) / tot_f, 3) if tot_f else None
    tp = sum(b["tp"] for b in by_find.values())
    nf = sum(b["tp"] + b["fp"] for b in by_find.values())
    res["micro_precision"] = round(tp / nf, 3) if nf else None
    return res


def tune(types=None, seeds=TRAIN_SEEDS, hours: float = 24, n_devices: int = 5) -> dict[str, DetectorConfig]:
    """Per device type, per detector: pick the grid value maximising F1 on TRAIN seeds."""
    types = list(types or synthetic_types())
    out = {}
    for t in types:
        step = load_types()[t].sample_interval_s
        scen = [s for seed in seeds for s in scenarios(t, seed, hours, n_devices)]
        cfg = DetectorConfig()  # tune from the untuned base, never from shipped defaults
        for fkind, (param, values) in GRID.items():
            best = (-1.0, getattr(cfg, param))
            for v in values:
                c = replace(cfg, **{param: v})
                tp = fp = det = nfault = 0
                for k, rows, truth, _, idx in scen:
                    fs = analyze(rows, t, c, only={fkind})["findings"]
                    fl, d = score(fs, truth, idx, step)
                    tp += sum(fl)
                    fp += len(fl) - sum(fl)
                    rel = [x for x in d if fkind in DETECTS[x[0]]]
                    nfault += len(rel)
                    det += sum(1 for x in rel if x[1])
                if nfault == 0 and tp + fp == 0:
                    continue
                p = tp / (tp + fp) if tp + fp else 1.0
                r = det / nfault if nfault else 1.0
                f1 = 2 * p * r / (p + r) if p + r else 0.0
                if f1 > best[0] + 1e-9:
                    best = (f1, v)
            cfg = replace(cfg, **{param: best[1]})
        out[t] = cfg
    return out


def run(out_path: str | Path | None = None, hours: float = 24, n_devices: int = 5, quick: bool = False) -> dict:
    t0 = time.time()
    train = TRAIN_SEEDS[:1] if quick else TRAIN_SEEDS
    hold = HOLDOUT_SEEDS[:1] if quick else HOLDOUT_SEEDS
    types = list(synthetic_types())  # real-device profiles (synthetic_eval: false) are not simulated
    default = evaluate({t: DetectorConfig() for t in types}, hold, hours=hours, n_devices=n_devices)
    tuned_cfg = tune(seeds=train, hours=hours, n_devices=n_devices)
    tuned = evaluate(tuned_cfg, hold, hours=hours, n_devices=n_devices)
    shifted = evaluate(tuned_cfg, hold, hours=hours, n_devices=n_devices, noise_mult=(1.3, 1.8))
    train_eval = evaluate(tuned_cfg, train, hours=hours, n_devices=n_devices)
    res = {"generated": time.strftime("%Y-%m-%d %H:%M"), "synthetic": True,
           "train_seeds": list(train), "holdout_seeds": list(hold),
           "tuned_configs": {k: asdict(v) for k, v in tuned_cfg.items()},
           "holdout_default_config": default, "holdout_tuned": tuned,
           "holdout_tuned_shifted_noise": shifted, "train_tuned": train_eval,
           "runtime_s": round(time.time() - t0, 1)}
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Eval bộ dò IoT chung trên simulator nhiễu (train/holdout tách seed)")
    ap.add_argument("--out", default="docs/iotp_results/iotp_eval.json")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--devices", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.out, a.hours, a.devices, a.quick)
    h = res["holdout_tuned"]
    print(json.dumps({"holdout_tuned": {"fault_recall": h["fault_recall"], "finding_precision": h["finding_precision"],
                                        "clean_false_alarms_per_device_day": h["clean_false_alarms_per_device_day"]},
                      "shifted_micro": {k: res["holdout_tuned_shifted_noise"][k] for k in
                                        ("micro_recall", "micro_precision", "clean_false_alarms_per_device_day")},
                      "default_micro": {k: res["holdout_default_config"][k] for k in
                                        ("micro_recall", "micro_precision", "clean_false_alarms_per_device_day")},
                      "runtime_s": res["runtime_s"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
