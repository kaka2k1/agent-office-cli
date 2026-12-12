"""Generic fleet simulator / digital twin for any device type in iot/devices, with fault injection.

Rows are "wide" telemetry: {"ts": ISO-8601 UTC, "device_id", "device_type", <field>: value, ...}.
A fleet shares one environment curve (daily seasonality) plus per-device offset and AR(1) noise, so
peer comparison is possible. Faults (ground truth returned separately):

  spike             a few 1-2 sample outliers of 12-20 x noise scale
  stuck             value frozen for 60-180 samples
  drift             additive ramp to 8-12 x noise scale, persisting until the end of the series
  noise             noise sd x 6-10 for 60-120 samples
  dropout           device sends nothing for 20-60 samples
  overrange         excursion beyond safe_max for 10-30 samples
  actuator_failure  command=1 but the response stays at off_level for 20-60 samples

Pure stdlib; deterministic given the seed. Small by default (1 fleet x 5 devices x 24 h).
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .iotp_registry import DeviceType, FieldSpec, get_type

FAULT_KINDS = ("spike", "stuck", "drift", "noise", "dropout", "overrange", "actuator_failure")
T0 = datetime(2026, 1, 5, tzinfo=timezone.utc)


@dataclass
class Fault:
    device: str
    kind: str
    field: str | None
    start_idx: int
    end_idx: int          # exclusive
    start_ts: str = ""
    end_ts: str = ""
    magnitude: float = 0.0


def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def fault_fields(dt: DeviceType, kind: str) -> list[str]:
    if kind == "actuator_failure":
        return [l["response"] for l in dt.actuator_links]
    if kind == "dropout":
        return ["*"]
    if kind == "overrange":
        return [f.name for f in dt.analog_fields() if f.safe_max is not None
                and (f.phys_max is None or f.safe_max < f.phys_max)]
    return [f.name for f in dt.analog_fields() if f.noise_sd > 0]


def supported_faults(dt: DeviceType) -> list[str]:
    return [k for k in FAULT_KINDS if fault_fields(dt, k)]


def _scale(f: FieldSpec) -> float:
    return max(f.noise_sd, 1e-6)


def simulate_fleet(device_type: str, n_devices: int = 5, hours: float = 24, seed: int = 0,
                   faults: list[dict] | None = None, noise_mult: tuple[float, float] = (1.0, 1.0),
                   random_faults: int = 0) -> tuple[list[dict], list[Fault]]:
    """faults: [{"device": 0|"dev-id", "kind": "stuck", "field": None|"x", "start": frac, "dur": samples}].
    random_faults: add N random faults (one per distinct device) instead of / in addition to `faults`."""
    dt = get_type(device_type)
    rng = random.Random(seed)
    step = dt.sample_interval_s
    n = max(10, int(hours * 3600 / step))
    ids = [f"{device_type}-{seed:04d}-{i:02d}" for i in range(n_devices)]
    phase = rng.uniform(0, 2 * math.pi)
    env = [math.sin(2 * math.pi * (i * step) / 86400 + phase) for i in range(n)]
    specs = list(faults or [])
    kinds = supported_faults(dt)
    pool = list(range(n_devices))
    rng.shuffle(pool)
    for j in range(min(random_faults, n_devices)):
        specs.append({"device": pool[j], "kind": rng.choice(kinds)})
    truth: list[Fault] = []
    per_dev: dict[str, list[Fault]] = {d: [] for d in ids}
    for s in specs:
        dev = ids[s["device"]] if isinstance(s["device"], int) else s["device"]
        kind = s["kind"]
        cands = fault_fields(dt, kind)
        if not cands:
            raise ValueError(f"{device_type} không hỗ trợ lỗi {kind}")
        fld = s.get("field") or rng.choice(cands)
        dur = int(s.get("dur") or {"spike": 30, "stuck": rng.randint(60, 180), "drift": rng.randint(240, 480),
                                   "noise": rng.randint(60, 120), "dropout": rng.randint(20, 60),
                                   "overrange": rng.randint(10, 30),
                                   "actuator_failure": rng.randint(20, 60)}[kind])
        dur = min(dur, n // 3)
        start = int(s["start"] * n) if "start" in s else rng.randint(n // 6, n - dur - n // 10)
        end = n if kind == "drift" else start + dur
        mag = {"spike": rng.uniform(12, 20), "drift": rng.uniform(8, 12), "noise": rng.uniform(6, 10),
               "overrange": rng.uniform(0.05, 0.15)}.get(kind, 0.0)
        ft = Fault(dev, kind, fld, start, end, _iso(T0 + timedelta(seconds=start * step)),
                   _iso(T0 + timedelta(seconds=(end - 1) * step)), round(mag, 3))
        truth.append(ft)
        per_dev[dev].append(ft)

    rows: list[dict] = []
    for d in ids:
        nm = rng.uniform(*noise_mult)
        offs = {f.name: rng.gauss(0, f.offset_sd) for f in dt.fields.values()}
        ar = {f.name: 0.0 for f in dt.fields.values()}
        cmd_state = {f.name: rng.random() < 0.5 for f in dt.fields.values() if f.kind == "command"}
        cmd_left = {k: rng.randint(30, 120) for k in cmd_state}
        counters = {f.name: rng.uniform(100, 5000) for f in dt.fields.values() if f.kind == "counter"}
        frozen: dict[str, float] = {}
        spikes = {}
        for ft in per_dev[d]:
            if ft.kind == "spike":
                k = max(1, min(3, (ft.end_idx - ft.start_idx) // 8))
                for _ in range(k):
                    at = rng.randint(ft.start_idx, ft.end_idx - 2)
                    sign = rng.choice((-1, 1))
                    for w in range(rng.randint(1, 2)):
                        spikes[(ft.field, at + w)] = sign * ft.magnitude
        series: list[dict] = []
        for i in range(n):
            row: dict = {"ts": _iso(T0 + timedelta(seconds=i * step)), "device_id": d, "device_type": device_type}
            active = [ft for ft in per_dev[d] if ft.start_idx <= i < ft.end_idx]
            for cname in cmd_state:
                cmd_left[cname] -= 1
                if cmd_left[cname] <= 0:
                    cmd_state[cname] = not cmd_state[cname]
                    cmd_left[cname] = rng.randint(30, 120) if cmd_state[cname] else rng.randint(30, 90)
                # actuator-failure windows force the command on so the failure is observable
                if any(ft.kind == "actuator_failure" and dt.fields[ft.field].follows == cname for ft in active):
                    cmd_state[cname] = True
                row[cname] = 1 if cmd_state[cname] else 0
            for f in dt.fields.values():
                if f.kind != "analog":
                    continue
                sd = f.noise_sd * nm
                ar[f.name] = 0.7 * ar[f.name] + rng.gauss(0, sd * math.sqrt(1 - 0.49))
                v = f.nominal + offs[f.name] + f.daily_amp * env[i] + ar[f.name]
                for ft in active:
                    if ft.field != f.name:
                        continue
                    if ft.kind == "drift":
                        v += ft.magnitude * _scale(f) * (i - ft.start_idx) / max(1, min(480, n - ft.start_idx))
                    elif ft.kind == "noise":
                        v += rng.gauss(0, sd * ft.magnitude)
                    elif ft.kind == "overrange" and f.safe_max is not None:
                        v = f.safe_max + ft.magnitude * f.span + abs(rng.gauss(0, sd))
                v += spikes.get((f.name, i), 0.0) * _scale(f)
                if f.phys_min is not None:
                    v = max(f.phys_min, v)
                if f.phys_max is not None:
                    v = min(f.phys_max, v)
                if any(ft.kind == "stuck" and ft.field == f.name for ft in active):
                    v = frozen.setdefault(f.name, v)
                else:
                    frozen.pop(f.name, None)
                row[f.name] = round(v, 4)
            for f in dt.fields.values():
                if f.kind == "setpoint":
                    row[f.name] = f.nominal
                elif f.kind == "response":
                    on = row.get(f.follows, 0) == 1 and series and series[-1].get(f.follows, 0) == 1
                    if any(ft.kind == "actuator_failure" and ft.field == f.name for ft in active):
                        on = False
                    level = f.on_level if on else f.off_level
                    v = level + (rng.gauss(0, f.noise_sd) if f.noise_sd else 0.0)
                    if f.safe_min is not None:
                        v = max(f.safe_min, v)
                    if f.safe_max is not None and f.kind == "response" and f.noise_sd == 0:
                        v = min(f.safe_max, v)
                    row[f.name] = round(v, 4)
            for f in dt.fields.values():
                if f.kind == "counter":
                    src = row.get(f.integrates, 0.0) or 0.0
                    counters[f.name] += max(0.0, src) * f.factor * step / 3600
                    row[f.name] = round(counters[f.name], 4)
            if any(ft.kind == "dropout" for ft in active):
                series.append({"_dropped": True, **row})
                continue
            series.append(row)
        rows.extend(r for r in series if not r.get("_dropped"))
    rows.sort(key=lambda r: (r["ts"], r["device_id"]))
    return rows, truth


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Sinh telemetry giả lập cho 1 đội thiết bị (có tiêm lỗi)")
    ap.add_argument("device_type")
    ap.add_argument("--devices", type=int, default=5)
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fault", action="append", default=[],
                    help="kind[:device_idx[:field]] ví dụ stuck:0:temperature_c")
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth")
    a = ap.parse_args(argv)
    if a.devices > 200 or a.hours > 24 * 31:
        raise SystemExit("giới hạn: ≤200 thiết bị, ≤31 ngày")
    faults = []
    for spec in a.fault:
        parts = spec.split(":")
        faults.append({"kind": parts[0], "device": int(parts[1]) if len(parts) > 1 else 0,
                       "field": parts[2] if len(parts) > 2 else None})
    rows, truth = simulate_fleet(a.device_type, a.devices, a.hours, a.seed, faults)
    write_jsonl(rows, a.out)
    if a.truth:
        Path(a.truth).write_text(json.dumps([asdict(t) for t in truth], ensure_ascii=False, indent=1), "utf-8")
    print(f"{len(rows)} dòng -> {a.out}; {len(truth)} lỗi tiêm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
