"""General IoT platform — device-type registry (iot/devices/*.yaml).

A device type declares telemetry fields (kind, unit, safe range, simulator parameters), capabilities
(read vs actuate), actuator links (command -> expected response), interlocks and protocol bindings.
EV chargers are just one type (`ev_charger`) whose `plugin` points at the existing iot_* modules.

Field kinds:
  analog    continuous measurement (stuck/spike/noise/drift/range detectors apply)
  counter   monotonic accumulator (decrease check)
  command   0/1 command issued to the device
  response  measurement that should follow a command (actuator-failure detector)
  setpoint  configured target value (range check only)
  enum      device-reported state/fault code (string; `values`, optional `normal_value`, `energized_values`,
            `latched`, `source_fields` {code: field})
  flag      boolean validity/status flag (e.g. sensor_ok); referenced by an analog field's `valid_flag`

Real-device profiles (e.g. evse_esp32) may also declare per-field `resolution` (sensor quantization step),
`simulated: true` (value produced by firmware simulation, never evidence of a real fault), `valid_flag`,
`invalid_fault`, `stuck_min_s`, `skip_detectors`, and top-level `threshold_profiles` (one named threshold set
per program) + `active_thresholds`; `synthetic_eval: false` keeps such a profile out of the simulator eval.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEVICES_DIR = ROOT / "iot" / "devices"
FIELD_KINDS = {"analog", "counter", "command", "response", "setpoint", "enum", "flag"}


@dataclass
class FieldSpec:
    name: str
    kind: str = "analog"
    unit: str = ""
    safe_min: float | None = None
    safe_max: float | None = None
    range_severity: str = "warning"
    nominal: float = 0.0
    noise_sd: float = 0.0
    daily_amp: float = 0.0
    offset_sd: float = 0.0
    follows: str | None = None
    on_level: float = 1.0
    off_level: float = 0.0
    integrates: str | None = None
    factor: float = 1.0
    phys_min: float | None = None   # physical limits used by the simulator to clip
    phys_max: float | None = None
    # real-device metadata (all optional; synthetic profiles leave them unset -> legacy behaviour)
    resolution: float | None = None       # quantization step (e.g. DS18B20 12-bit = 0.0625 degC)
    simulated: bool = False               # firmware-simulated value: findings are info + "simulated" label
    valid_flag: str | None = None         # flag field; falsy -> this field's sample is invalid
    invalid_fault: str | None = None      # fault code the device latches when this field is invalid
    stuck_min_s: float | None = None      # stuck needs a flat run (range <= resolution) at least this long
    skip_detectors: list = field(default_factory=list)
    values: list | None = None            # enum: allowed codes
    normal_value: str | None = None       # enum: "no fault" code
    energized_values: list = field(default_factory=list)  # enum: states in which the output may be energized
    latched: bool = False                 # enum: fault stays until an accepted reset
    source_fields: dict = field(default_factory=dict)     # enum: fault code -> telemetry field it is about
    note: str = ""

    @property
    def span(self) -> float:
        if self.safe_min is not None and self.safe_max is not None:
            return float(self.safe_max - self.safe_min)
        return max(abs(self.nominal), 1.0)


@dataclass
class DeviceType:
    type: str
    title: str
    fields: dict[str, FieldSpec]
    read: list[str]
    actuate: dict[str, dict]
    actuator_links: list[dict] = field(default_factory=list)
    interlocks: list[dict] = field(default_factory=list)
    protocols: list[str] = field(default_factory=list)
    sample_interval_s: int = 60
    plugin: dict | None = None
    binding_example: dict = field(default_factory=dict)
    threshold_profiles: dict = field(default_factory=dict)   # program -> {field: [min, max]}
    active_thresholds: str | None = None
    synthetic_eval: bool = True
    meta: dict = field(default_factory=dict)

    def analog_fields(self) -> list[FieldSpec]:
        return [f for f in self.fields.values() if f.kind == "analog"]

    def is_actuation(self, capability: str) -> bool:
        return capability in self.actuate


def _parse(d: dict, src: str) -> DeviceType:
    for key in ("type", "telemetry", "capabilities"):
        if key not in d:
            raise ValueError(f"{src}: thiếu khoá {key}")
    fields = {}
    for name, spec in (d["telemetry"] or {}).items():
        spec = dict(spec or {})
        kind = spec.get("kind", "analog")
        if kind not in FIELD_KINDS:
            raise ValueError(f"{src}: field {name} kind {kind!r} không hợp lệ")
        allowed = set(FieldSpec.__dataclass_fields__) - {"name"}
        fields[name] = FieldSpec(name=name, **{k: v for k, v in spec.items() if k in allowed})
    caps = d["capabilities"] or {}
    read = list(caps.get("read") or [])
    unknown = [r for r in read if r not in fields]
    if unknown:
        raise ValueError(f"{src}: capability read trỏ tới field không có: {unknown}")
    actuate = dict(caps.get("actuate") or {})
    for cap, spec in actuate.items():
        f = (spec or {}).get("field")
        if f and f not in fields:
            raise ValueError(f"{src}: actuate {cap} trỏ tới field không có: {f}")
    for link in d.get("actuator_links") or []:
        if link.get("command") not in fields or link.get("response") not in fields:
            raise ValueError(f"{src}: actuator_link không hợp lệ: {link}")
    for name, fs in fields.items():
        if fs.valid_flag and fs.valid_flag not in fields:
            raise ValueError(f"{src}: {name}.valid_flag trỏ tới field không có: {fs.valid_flag}")
        for code, tgt in (fs.source_fields or {}).items():
            if tgt not in fields:
                raise ValueError(f"{src}: {name}.source_fields[{code}] trỏ tới field không có: {tgt}")
    profiles = dict(d.get("threshold_profiles") or {})
    active = d.get("active_thresholds")
    if active is not None and active not in profiles:
        raise ValueError(f"{src}: active_thresholds {active!r} không có trong threshold_profiles")
    for pname, prof in profiles.items():
        for fname, lim in (prof or {}).items():
            if lim is None and fname in fields:
                continue  # this program does not check the field
            if fname not in fields or not isinstance(lim, (list, tuple)) or len(lim) != 2:
                raise ValueError(f"{src}: threshold_profiles.{pname}.{fname} phải là [min, max] của field có thật")
    if active:  # the active program's thresholds ARE the safe range used by the detectors (single source)
        for fname, lim in (profiles[active] or {}).items():
            if lim is not None:
                fields[fname].safe_min, fields[fname].safe_max = lim[0], lim[1]
    return DeviceType(type=d["type"], title=d.get("title", d["type"]), fields=fields, read=read,
                      actuate=actuate, actuator_links=list(d.get("actuator_links") or []),
                      interlocks=list(d.get("interlocks") or []), protocols=list(d.get("protocols") or []),
                      sample_interval_s=int(d.get("sample_interval_s", 60)), plugin=d.get("plugin"),
                      binding_example=d.get("binding_example") or {}, threshold_profiles=profiles,
                      active_thresholds=active, synthetic_eval=bool(d.get("synthetic_eval", True)),
                      meta=dict(d.get("meta") or {}))


@lru_cache(maxsize=4)
def _load_dir(path: str) -> dict[str, DeviceType]:
    out: dict[str, DeviceType] = {}
    for p in sorted(Path(path).glob("*.yaml")):
        dt = _parse(yaml.safe_load(p.read_text(encoding="utf-8")) or {}, p.name)
        if dt.type in out:
            raise ValueError(f"trùng device type {dt.type}")
        out[dt.type] = dt
    return out


def load_types(path: str | Path | None = None) -> dict[str, DeviceType]:
    return _load_dir(str(path or DEVICES_DIR))


def synthetic_types() -> dict[str, DeviceType]:
    """Device types the simulator eval / tuning / RL simulator episodes may use (excludes real-device profiles)."""
    return {k: v for k, v in load_types().items() if v.synthetic_eval}


def _fmt_lim(v) -> str:
    if not v:
        return "không kiểm"
    lo, hi = v
    return f"{lo}..{hi}" if lo is not None and hi is not None else (f"≤{hi}" if hi is not None else f"≥{lo}")


def config_consistency(dt: DeviceType) -> list[dict]:
    """Compare the named threshold profiles of one device type (one per program/firmware).
    Returns one finding per field whose limits differ between programs (the device is only as safe as the
    program actually flashed; results of one program do not prove the others behave the same)."""
    out = []
    names = sorted(dt.threshold_profiles)
    if len(names) < 2:
        return out
    fnames = sorted({f for p in dt.threshold_profiles.values() for f in (p or {})})
    for fname in fnames:
        lims = {p: (dt.threshold_profiles[p] or {}).get(fname) for p in names}
        uniq = {tuple(v) if v else None for v in lims.values()}
        if len(uniq) > 1:
            fs = dt.fields.get(fname)
            out.append({"kind": "config_inconsistency", "severity": "warning", "field": fname,
                        "profiles": {p: (list(v) if v else None) for p, v in lims.items()},
                        "active": dt.active_thresholds, "simulated_field": bool(fs and fs.simulated),
                        "claim": f"Ngưỡng {fname} khác nhau giữa các chương trình: "
                                 + "; ".join(f"{p}={_fmt_lim(v)}" for p, v in lims.items())
                                 + f" (đang dùng {dt.active_thresholds}). Cần thống nhất trước khi nghiệm thu."})
    return out


def get_type(name: str) -> DeviceType:
    types = load_types()
    if name not in types:
        raise KeyError(f"không có device type {name!r}; có: {sorted(types)}")
    return types[name]


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Liệt kê device types trong iot/devices")
    ap.add_argument("type", nargs="?")
    a = ap.parse_args(argv)
    if a.type:
        t = get_type(a.type)
        print(json.dumps({"type": t.type, "title": t.title, "protocols": t.protocols,
                          "fields": {k: vars(v) for k, v in t.fields.items()}, "read": t.read,
                          "actuate": t.actuate, "actuator_links": t.actuator_links,
                          "interlocks": t.interlocks, "plugin": t.plugin}, ensure_ascii=False, indent=1))
    else:
        for t in load_types().values():
            print(f"{t.type:16s} {t.title}  (read={len(t.read)}, actuate={list(t.actuate)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
