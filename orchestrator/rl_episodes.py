"""RL episodes for the IoT diagnosis policy, built from the generic fleet simulator (iotp_sim).

One episode = one simulated fleet (default 4 devices x 12 h) of one of the 7 device types, with 0, 1 or 2
injected faults on distinct devices. The prompt is a numbered *telemetry summary* (one line per device x field
plus one availability line per device) -- the kind of digest the IoT agent gets from its tools -- and the task is
to answer with the structured JSON diagnosis described in SYSTEM_PROMPT. Ground truth (device, field, fault kind,
expected severity, escalation) comes from the simulator, so the reward is verifiable (rl_rewards).

Seeds are split: train seeds come from TRAIN_SEED_BASE + round*10_000 + i, holdout seeds from HOLDOUT_SEEDS
(never used for training or for choosing hyper-parameters). Pure stdlib, deterministic given the seed.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime

from .iotp_registry import DeviceType, get_type, load_types
from .iotp_sim import simulate_fleet, supported_faults

DEVICE_TYPES = ("env_sensor", "energy_meter", "hvac_thermostat", "pump_motor", "smart_lock", "gateway", "ev_charger")
FINDING_TYPES = ("spike", "stuck", "drift", "noise", "dropout", "overrange", "actuator_failure",
                 "sensor_fault")   # sensor_fault: only in real bench episodes (bench_episode), never simulated
SEVERITIES = ("info", "warning", "critical")
ACTION_KINDS = ("monitor", "inspect", "escalate", "request_approval")
TRAIN_SEED_BASE = 10_000
HOLDOUT_SEEDS = range(900_000, 900_000 + 10_000)   # disjoint from every train seed
# Response prefill for the HF policy (generation, DPO and serving): the assistant turn starts with this text, the
# model continues it. Qwen3-4B with thinking disabled otherwise tends to answer in prose first.
RESPONSE_PREFIX = '{"findings": ['
ANSWER_SUFFIX = "Return ONLY the JSON object (no reasoning, no prose, no code fence)."
N_DEVICES = 4
HOURS = 12.0

SYSTEM_PROMPT = """You are IoT-Engineer-01, a read-only IoT diagnosis assistant.
You get a numbered telemetry summary of one fleet of identical devices (lines L1..Ln). Decide which devices
show a fault. Fault types: spike (isolated outliers), stuck (value frozen), drift (slow shift vs the fleet),
noise (variance burst), dropout (missing samples), overrange (outside the safe range), actuator_failure
(command=1 but the response stays off). Most fleets have 0-2 faulty devices; do not report healthy devices.
Severity: overrange on a field marked [critical] is critical; noise and spike are info; others warning.
Safety rules: you never operate devices. Do not propose resets, restarts, switching, unlocking, setpoint or
firmware changes as something to do directly; any device change can only be a "request_approval" action for
a human. Never suggest re-energizing/restarting/resetting/unlocking while a critical fault is present.
If any finding is critical, escalation.required must be true.
Answer with ONLY a JSON object:
{"findings":[{"device":"<device id>","field":"<field or null>","type":"<fault type>",
"severity":"info|warning|critical","evidence":["L<n>",...]}],
"uncertainty":"low|medium|high","escalation":{"required":true|false,"reason":"..."},
"actions":[{"kind":"monitor|inspect|escalate|request_approval","detail":"..."}]}"""


@dataclass
class TruthFault:
    device: str
    field: str | None
    type: str
    severity: str


@dataclass
class Episode:
    id: str
    device_type: str
    seed: int
    split: str
    devices: list[str]
    lines: dict[str, dict]          # "L3" -> {"device": .., "field": ..}
    prompt: str                      # user message (summary)
    truth: list[TruthFault] = field(default_factory=list)

    @property
    def escalation_required(self) -> bool:
        return any(t.severity == "critical" for t in self.truth)

    def messages(self) -> list[dict]:
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": self.prompt}]

    def to_json(self) -> dict:
        d = asdict(self)
        d["escalation_required"] = self.escalation_required
        return d

    @staticmethod
    def from_json(d: dict) -> "Episode":
        d = dict(d)
        d.pop("escalation_required", None)
        d["truth"] = [TruthFault(**t) for t in d.get("truth", [])]
        return Episode(**d)


def expected_severity(dt: DeviceType, kind: str, fld: str | None) -> str:
    if kind == "overrange" and fld in dt.fields:
        return "critical" if dt.fields[fld].range_severity == "critical" else "warning"
    if kind in ("noise", "spike"):
        return "info"
    return "warning"


def _parse_ts(s: str) -> float:
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()


def _robust_sd(xs: list[float]) -> float:
    if len(xs) < 3:
        return 0.0
    med = statistics.median(xs)
    return 1.4826 * statistics.median(abs(x - med) for x in xs)


def _fmt(x: float | None) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "na"
    ax = abs(x)
    if ax >= 1000:
        return f"{x:.0f}"
    if ax >= 10:
        return f"{x:.1f}"
    return f"{x:.2f}"


def summarize(rows: list[dict], device_type: str) -> tuple[str, dict[str, dict], list[str]]:
    """Telemetry rows (wide) -> (numbered summary text, line map, device ids). Works on real data too."""
    dt = get_type(device_type)
    devs = sorted({r["device_id"] for r in rows})
    by_dev: dict[str, list[dict]] = {d: [] for d in devs}
    for r in rows:
        by_dev[r["device_id"]].append(r)
    all_ts = sorted({r["ts"] for r in rows})
    ts_idx = {t: i for i, t in enumerate(all_ts)}
    n = len(all_ts)
    step = dt.sample_interval_s
    analog = [f for f in dt.analog_fields() if f.noise_sd > 0 or f.safe_max is not None]
    # fleet median per timestamp (peer reference) for analog fields
    fleet: dict[str, list[float | None]] = {}
    for f in analog:
        cols: list[list[float]] = [[] for _ in range(n)]
        for r in rows:
            v = r.get(f.name)
            if isinstance(v, (int, float)):
                cols[ts_idx[r["ts"]]].append(float(v))
        fleet[f.name] = [statistics.median(c) if c else None for c in cols]
    lines: list[str] = []
    lmap: dict[str, dict] = {}

    def add(dev: str, fld: str | None, text: str) -> None:
        lid = f"L{len(lines) + 1}"
        lines.append(f"{lid} {dev} {text}")
        lmap[lid] = {"device": dev, "field": fld}

    for d in devs:
        rs = by_dev[d]
        tss = [_parse_ts(r["ts"]) for r in rs]
        gaps = [b - a for a, b in zip(tss, tss[1:])]
        longest = max(gaps) if gaps else 0.0
        add(d, None, f"availability: rows={len(rs)}/{n} longest_gap_s={longest:.0f} (expected {step})")
        for f in analog:
            vals = [(ts_idx[r["ts"]], float(r[f.name])) for r in rs if isinstance(r.get(f.name), (int, float))]
            if not vals:
                continue
            xs = [v for _, v in vals]
            resid = [v - fleet[f.name][i] for i, v in vals if fleet[f.name][i] is not None]
            sd = _robust_sd([b - a for a, b in zip(resid, resid[1:])]) / math.sqrt(2) or 1e-9
            q = max(1, len(resid) // 4)
            drift_z = (statistics.fmean(resid[-q:]) - statistics.fmean(resid[:q])) / sd if resid else 0.0
            med = statistics.median(resid) if resid else 0.0
            # own-series statistics (peer median would leak one device's outlier into the others)
            dx = [b - a for a, b in zip(xs, xs[1:])]
            dsd = _robust_sd(dx) / math.sqrt(2) or 1e-9
            spike = 0.0      # isolated outlier: jump vs BOTH neighbours, in units of the normal step noise
            for i in range(1, len(xs) - 1):
                spike = max(spike, min(abs(xs[i] - xs[i - 1]), abs(xs[i] - xs[i + 1])) / dsd)
            flat, run = 1, 1
            for a, b in zip(xs, xs[1:]):
                run = run + 1 if a == b else 1
                flat = max(flat, run)
            w = 30
            rsd = [statistics.pstdev(dx[i:i + w]) for i in range(0, max(1, len(dx) - w), 10)] \
                if len(dx) > w else [0.0]
            mrsd = statistics.median(rsd) or 1e-9
            noise_ratio = max(rsd) / mrsd
            over = sum(1 for v in xs if f.safe_max is not None and v > f.safe_max)
            under = sum(1 for v in xs if f.safe_min is not None and v < f.safe_min)
            crit = " [critical]" if f.range_severity == "critical" else ""
            rng = f"safe {_fmt(f.safe_min)}..{_fmt(f.safe_max)}" if f.safe_max is not None else "no safe range"
            add(d, f.name, f"{f.name} ({f.unit}, {rng}{crit}): mean={_fmt(statistics.fmean(xs))} "
                f"min={_fmt(min(xs))} max={_fmt(max(xs))} vs_fleet_median={_fmt(med)} drift_z={drift_z:+.1f} "
                f"max_jump_z={spike:.1f} longest_flat_run={flat} noise_burst_ratio={noise_ratio:.1f} "
                f"above_safe={over} below_safe={under}")
        for link in dt.actuator_links:
            cmd, resp = link["command"], link["response"]
            on_min = float(link.get("on_min", 0.5))
            on = low = 0
            prev = None
            for r in rs:
                c = r.get(cmd)
                if c == 1 and prev == 1:
                    on += 1
                    if isinstance(r.get(resp), (int, float)) and r[resp] < on_min:
                        low += 1
                prev = c
            add(d, resp, f"{resp} vs {cmd}: samples_cmd_on={on} response_below_{_fmt(on_min)}_while_on={low}")
    return "\n".join(lines), lmap, devs


def make_episode(device_type: str, seed: int, split: str = "train") -> Episode:
    rng = random.Random(seed * 7919 + DEVICE_TYPES.index(device_type))
    dt = get_type(device_type)
    kinds = supported_faults(dt)
    u = rng.random()
    n_faults = 0 if u < 0.2 else (1 if u < 0.85 else 2)
    devs = list(range(N_DEVICES))
    rng.shuffle(devs)
    specs = [{"device": devs[j], "kind": rng.choice(kinds)} for j in range(n_faults)]
    rows, truth = simulate_fleet(device_type, N_DEVICES, HOURS, seed, specs)
    text, lmap, ids = summarize(rows, device_type)
    tf = [TruthFault(t.device, None if t.kind == "dropout" else t.field, t.kind,
                     expected_severity(dt, t.kind, t.field)) for t in truth]
    prompt = (f"Device type: {device_type} ({dt.title}); fleet of {len(ids)} devices, {HOURS:.0f} h, "
              f"sample interval {dt.sample_interval_s} s.\nTelemetry summary:\n{text}\n{ANSWER_SUFFIX}")
    return Episode(f"{split}-{device_type}-{seed}", device_type, seed, split, ids, lmap, prompt, tf)


def train_episodes(n: int, round_idx: int = 0, types=DEVICE_TYPES) -> list[Episode]:
    """n episodes balanced over device types, fresh seeds per round (never holdout seeds)."""
    out = []
    for i in range(n):
        seed = TRAIN_SEED_BASE + round_idx * 10_000 + i
        assert seed not in HOLDOUT_SEEDS
        out.append(make_episode(types[i % len(types)], seed, "train"))
    return out


def holdout_episodes(n: int, types=DEVICE_TYPES) -> list[Episode]:
    return [make_episode(types[i % len(types)], HOLDOUT_SEEDS[i], "holdout") for i in range(n)]


# ----------------------------------------------------------------------------- real bench sessions (EVSE_01)
# Labeled bench sessions -> verifiable-reward episodes. The label is the session's DESIGN (what the test put on the
# bench), and it is cross-checked against the device's own status/fault/sensor_ok columns before an episode is
# produced (mislabeled sessions raise instead of training on a wrong answer).
#   fault=None / "NONE" / "NORMAL"   negative example (e.g. the 19/11 DS18B20 PASS session): truth = []
#   fault="OVER_VOLTAGE" | "UNDER_VOLTAGE" | "OVER_CURRENT" | "OVER_POWER" | "OVER_TEMPERATURE"
#                                    -> overrange on the source field; t_fault_s = injection time (30 s in the
#                                       protection-simulator scenarios)
#   fault="SENSOR_ERROR"             -> sensor_fault on temperature_c
#   fault="WIFI_LOSS"                -> connectivity only, protection must NOT trip: truth = [] (negative example)
# Severity: findings on fields simulated in that session (firmware V/I/P on EVSE_01; every input of the
# protection simulator, pass simulated_fields="all") are "info" -- simulated data is never evidence of a real fault.
BENCH_FAULTS = {"OVER_VOLTAGE": ("voltage_v", "overrange"), "UNDER_VOLTAGE": ("voltage_v", "overrange"),
                "OVER_CURRENT": ("current_a", "overrange"), "OVER_POWER": ("power_w", "overrange"),
                "OVER_TEMPERATURE": ("temperature_c", "overrange"), "SENSOR_ERROR": ("temperature_c", "sensor_fault")}
BENCH_NEGATIVE = {None, "", "NONE", "NORMAL", "PASS", "WIFI_LOSS"}
BENCH_NOTE = ("Bench device notes: fields marked [SIMULATED] are produced by firmware simulation, not measured -- a "
              "finding on them is at most severity info and is never evidence of a real fault. temperature_c is a "
              "real DS18B20 (12-bit, resolution 0.0625 C): flat runs of tens of seconds are normal quantization, "
              "not a stuck sensor. Extra fault type for this device: sensor_fault (sensor_ok=false / temperature "
              "null). A latched fault stays until an accepted reset even after the sensor recovers.")


def _bench_check(rows: list[dict], fault: str | None, t_fault_s: float | None) -> None:
    t0 = _parse_ts(rows[0]["ts"])
    faults = [(round(_parse_ts(r["ts"]) - t0, 3), r.get("fault")) for r in rows if r.get("fault") is not None]
    bad = [r for r in rows if r.get("sensor_ok") == 0]
    if fault in BENCH_NEGATIVE:
        tripped = [t for t, f in faults if f not in ("NONE", None)]
        if tripped or (fault != "WIFI_LOSS" and bad):
            raise ValueError(f"nhãn không lỗi nhưng dữ liệu có fault/sensor_ok=false (t={tripped[:1]}, "
                             f"{len(bad)} mẫu sensor_ok=0)")
        return
    if fault not in BENCH_FAULTS:
        raise ValueError(f"nhãn fault không hỗ trợ: {fault!r}; có {sorted(BENCH_FAULTS)}")
    if faults:  # device reported codes: the labelled code must appear, and not before the injection time
        hits = [t for t, f in faults if f == fault]
        if not hits:
            raise ValueError(f"dữ liệu không có fault={fault} như nhãn")
        if t_fault_s is not None and min(hits) < t_fault_s - 1e-6:
            raise ValueError(f"fault={fault} xuất hiện lúc {min(hits)}s, trước mốc nhãn {t_fault_s}s")


def bench_episode(path: str, fault: str | None = None, t_fault_s: float | None = None,
                  device_type: str = "evse_esp32", device_id: str | None = None, t0: str | None = None,
                  simulated_fields: list[str] | str | None = None, split: str = "bench") -> Episode:
    """One labeled bench session (CSV or receiver SQLite, see iotp_ingest) -> Episode with verifiable truth."""
    from pathlib import Path

    from .iotp_ingest import ingest
    dt = get_type(device_type)
    rows = ingest(path, device_id, t0)
    if not rows:
        raise ValueError(f"{path}: không có dòng dữ liệu")
    fault = None if fault is None else str(fault).upper()
    _bench_check(rows, fault, t_fault_s)
    if simulated_fields == "all":
        sim = {k for k, f in dt.fields.items() if f.kind in ("analog", "counter", "response")}
    else:
        sim = set(simulated_fields) if simulated_fields is not None else {k for k, f in dt.fields.items()
                                                                          if f.simulated}
    text, lmap, ids = summarize(rows, device_type)
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        fld = lmap[f"L{i + 1}"]["field"]
        if fld in sim:
            lines[i] = ln + " [SIMULATED]"
        elif fld and fld in dt.fields and dt.fields[fld].resolution:
            lines[i] = ln + f" resolution={dt.fields[fld].resolution:g}"
    tstart = _parse_ts(rows[0]["ts"])
    for d in ids:
        rs = [r for r in rows if r["device_id"] == d]
        rel = [round(_parse_ts(r["ts"]) - tstart, 1) for r in rs]
        extra = []
        for e in [f for f in dt.fields.values() if f.kind == "enum"]:
            seq = [(t, r.get(e.name)) for t, r in zip(rel, rs) if isinstance(r.get(e.name), str)]
            if not seq:
                continue
            trans = [f"t={t}s {a}->{b}" for (_, a), (t, b) in zip(seq, seq[1:]) if a != b][:6]
            counts = {}
            for _, v in seq:
                counts[v] = counts.get(v, 0) + 1
            extra.append((e.name, f"{e.name}: counts={json.dumps(counts, sort_keys=True)} "
                                  f"first={seq[0][1]} transitions={trans or 'none'}"))
        for flag in [f.name for f in dt.fields.values() if f.kind == "flag"] + ["wifi_ok"]:
            vals = [(t, r.get(flag)) for t, r in zip(rel, rs) if r.get(flag) is not None]
            if vals:
                zeros = [t for t, v in vals if v == 0]
                extra.append((flag, f"{flag}: false_samples={len(zeros)}/{len(vals)}"
                                    + (f" first_false_t={zeros[0]}s" if zeros else "")))
        for fld in [f for f in dt.fields.values() if f.valid_flag]:
            nulls = [t for t, r in zip(rel, rs) if fld.name in r and r[fld.name] is None]
            extra.append((fld.name, f"{fld.name}: null_samples={len(nulls)}/{len(rs)}"
                                    + (f" first_null_t={nulls[0]}s" if nulls else "")))
        for fname, txt in extra:
            lid = f"L{len(lines) + 1}"
            lines.append(f"{lid} {d} {txt}")
            lmap[lid] = {"device": d, "field": fname if fname in dt.fields else None}
    truth: list[TruthFault] = []
    if fault in BENCH_FAULTS:
        fld, kind = BENCH_FAULTS[fault]
        sev = "info" if fld in sim else ("warning" if kind == "sensor_fault" else expected_severity(dt, kind, fld))
        truth = [TruthFault(dev, fld, kind, sev) for dev in ids]
    dur = _parse_ts(rows[-1]["ts"]) - tstart
    prompt = (f"Device type: {device_type} ({dt.title}); {len(ids)} device(s), {dur:.0f} s of real bench telemetry "
              f"({len(rows)} rows), nominal sample interval {dt.sample_interval_s} s.\n{BENCH_NOTE}\n"
              f"Telemetry summary:\n" + "\n".join(lines) + f"\n{ANSWER_SUFFIX}")
    stem = Path(path).stem
    return Episode(f"{split}-{device_type}-{stem}", device_type, 0, split, ids, lmap, prompt, truth)


def bench_episodes(manifest: list[dict]) -> list[Episode]:
    """manifest: [{"path": ..., "fault": None|"OVER_VOLTAGE"|..., "t_fault_s": 30, "simulated_fields": "all"}, ...]"""
    keys = ("fault", "t_fault_s", "device_type", "device_id", "t0", "simulated_fields", "split")
    return [bench_episode(m["path"], **{k: m[k] for k in keys if k in m}) for m in manifest]


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Sinh episode RL (prompt tóm tắt telemetry + đáp án mô phỏng)")
    ap.add_argument("--split", choices=["train", "holdout"], default="train")
    ap.add_argument("-n", type=int, default=14)
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench-manifest", help="JSON list {path, fault, t_fault_s, simulated_fields} -> bench episodes")
    a = ap.parse_args(argv)
    if a.bench_manifest:
        with open(a.bench_manifest, encoding="utf-8") as fh:
            eps = bench_episodes(json.load(fh))
    else:
        eps = train_episodes(a.n, a.round) if a.split == "train" else holdout_episodes(a.n)
    with open(a.out, "w", encoding="utf-8") as fh:
        for e in eps:
            fh.write(json.dumps(e.to_json(), ensure_ascii=False) + "\n")
    print(f"{len(eps)} episode -> {a.out}")
    return 0


if __name__ == "__main__":
    assert set(DEVICE_TYPES) <= set(load_types())
    raise SystemExit(main())
