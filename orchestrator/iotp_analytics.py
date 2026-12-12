"""Device-agnostic telemetry analytics for any device type in iot/devices (read-only).

Input: "wide" rows {"ts", "device_id", <field>: value, ...} from JSONL or CSV; every row keeps its source
line number (`_line`) so findings cite evidence lines. Detectors:

  range_violation    >= range_min consecutive samples outside [safe_min, safe_max]; a limit that the field's normal
                     baseline sits on (idle ~ 0 W/A) gets a tolerance band of range_tol_k x noise_sd (see _limit_slack)
  gap                timestamp gap > gap_factor x sample interval (offline / dropout)
  stuck              >= stuck_min identical consecutive values on a field that normally varies, lasting at least
                     (stuck_min - 1) x sample_interval_s seconds (time-based: faster-than-declared sampling does not
                     shorten the window). Fields with a `resolution` (quantized sensors, e.g. DS18B20 0.0625 degC):
                     flat = range <= 1.25 x resolution (one LSB flicker + display rounding) for >= stuck_min_s
                     seconds; warning only if >= 2 peers varied in the same window, else info (a physically stable
                     temperature is indistinguishable from a frozen sensor without a reference).
  sensor_fault       runs where a field is invalid: its `valid_flag` (e.g. sensor_ok) is false or the value is null;
                     critical if the device reports an energized state meanwhile (protection did not trip); stats
                     include recovery and how long the latched fault (`invalid_fault`) stayed after recovery.
  device_fault       device-reported fault code != normal (enum fields), except codes already explained by a
                     sensor_fault run; severity from the fault's source field.
  unknown_state      enum value not declared in the device profile.
  spike              Hampel filter on the peer residual, runs of <= 3 samples
  noise              rolling residual sd / robust baseline sd > noise_ratio for >= 10 samples
  drift              two-window median shift of the peer residual > drift_k x robust sd (drift or level shift)
                     series 60..249 samples: BIC step-vs-trend discriminator (shape_verdict); drift only if the
                     trend beats the step, the ramp is still moving at the end and its slope is consistent
  actuator_mismatch  command = 1 for > within_samples but response < on_min (actuator / feedback failure), and the
                     reverse: command = 0 for > within_samples but response still >= on_min (stuck on: welded
                     contactor, unlock not followed). Severity of the stuck-on case comes from the link's
                     `stuck_on_severity` (critical for energising actuators: the device cannot be de-energised).
  counter_decrease   monotonic counter went backwards
  duplicate_timestamp / out_of_order_timestamp
                     data integrity, judged on the FILE order per device: a (device, ts) seen before; a ts older than the
                     newest one already seen. Exact duplicate rows are dropped from the series before the other
                     detectors run (a retransmission must not look like a stuck sensor).
  stuck (generic)    a run of identical values is only reported if it is longer than chance under the field's own repeat
                     rate (a field that legitimately moves in steps of its resolution repeats values often).
  drift on `response` fields (e.g. compressor current) is evaluated on the samples where the command is on, against
                     the peers' on-samples; a drift overlapping an actuator_mismatch on the same field is dropped.

Fields marked `simulated: true` (firmware-simulated, e.g. EVSE_01 voltage/current/power) never yield warning or
critical findings: they are downgraded to info, labelled "MÔ PHỎNG — không phải bằng chứng lỗi thật" and do not
lower the health score. Profile-level `config_findings` (threshold profiles that differ between programs) are
reported separately from telemetry findings.

"Peer residual" = value minus the median of the other devices of the same type at the same timestamp
(needs >= 3 devices); with fewer devices the raw value is used and drift/spike precision is lower.
All thresholds live in DetectorConfig; iotp_eval tunes them on train seeds and reports holdout numbers.
"""
from __future__ import annotations

import csv
import io
import json
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median

from .iotp_evidence import sha256_file
from .iotp_registry import DeviceType, config_consistency, get_type

SEV_WEIGHT = {"critical": 30, "warning": 10, "info": 3}
FINDING_KINDS = ("range_violation", "gap", "stuck", "spike", "noise", "drift", "actuator_mismatch",
                 "counter_decrease", "sensor_fault", "device_fault", "unknown_state",
                 "duplicate_timestamp", "out_of_order_timestamp")
SIM_LABEL = "[MÔ PHỎNG — không phải bằng chứng lỗi thật] "


@dataclass
class DetectorConfig:
    range_min: int = 2
    gap_factor: float = 3.0
    stuck_min: int = 10
    spike_z: float = 8.0
    noise_ratio: float = 3.0
    noise_window: int = 30
    drift_k: float = 4.0
    drift_window: int = 120
    min_peers: int = 3
    range_tol_k: float = 3.0   # tolerance band (x noise_sd) on a limit that the normal baseline sits on; 0 disables
    drift_mode: str = "union"  # "window" (median-window test only) | "cusum" (CUSUM only) | "union" (either fires)
    cusum_k: float = 0.25      # CUSUM reference value, in sd of the residual (shift of ~2k sd is detected fastest)
    cusum_h: float = 100.0     # CUSUM decision threshold, in sd; <= 0 disables the CUSUM path

    @classmethod
    def from_dict(cls, d: dict | None) -> "DetectorConfig":
        d = d or {}
        return cls(**{k: type(getattr(cls(), k))(v) for k, v in d.items() if k in cls.__dataclass_fields__})


def default_config(device_type: str) -> DetectorConfig:
    """Train-seed-tuned thresholds shipped in iot/devices/detector_defaults.json (falls back to DetectorConfig())."""
    from .iotp_registry import DEVICES_DIR
    try:
        data = json.loads((DEVICES_DIR / "detector_defaults.json").read_text(encoding="utf-8"))
        return DetectorConfig.from_dict((data.get("configs") or {}).get(device_type))
    except (OSError, ValueError):
        return DetectorConfig()


def config_with(device_type: str, overrides: dict | None) -> DetectorConfig:
    base = asdict(default_config(device_type))
    base.update({k: v for k, v in (overrides or {}).items() if k in base})
    return DetectorConfig.from_dict(base)


@dataclass
class Finding:
    device_id: str
    kind: str
    field: str
    severity: str
    start_ts: str
    end_ts: str
    start_idx: int
    end_idx: int
    lines: list[int]
    claim: str
    stats: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- loading
def _num(v):
    if isinstance(v, (int, float)):
        x = float(v)
    else:
        try:
            x = float(v)
        except (TypeError, ValueError):
            return v
    return x if math.isfinite(x) else None  # NaN/inf (sensor error encodings) count as missing values


def parse_rows(text: str, fmt: str = "auto") -> list[dict]:
    rows: list[dict] = []
    if fmt == "auto":
        fmt = "jsonl" if text.lstrip().startswith("{") else "csv"
    if fmt == "jsonl":
        for i, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            if not isinstance(r, dict):
                raise ValueError(f"dòng {i}: không phải object")
            r = {k: (_num(v) if k not in ("ts", "device_id", "device_type") else v) for k, v in r.items()}
            r["_line"] = i
            rows.append(r)
    else:
        reader = csv.DictReader(io.StringIO(text))
        for i, r in enumerate(reader, 2):
            r = {k: (_num(v) if k not in ("ts", "device_id", "device_type") else v) for k, v in r.items()
                 if v not in ("", None)}
            r["_line"] = i
            rows.append(r)
    for r in rows:
        if "ts" not in r or "device_id" not in r:
            raise ValueError(f"dòng {r['_line']}: cần ts và device_id")
        r["_t"] = _epoch(r["ts"])
    return rows


def load_file(path: str | Path) -> tuple[list[dict], str]:
    p = Path(path)
    if p.stat().st_size > 50 * 1024 * 1024:
        raise ValueError("file > 50 MiB; chia nhỏ trước khi phân tích")
    return parse_rows(p.read_text(encoding="utf-8")), sha256_file(p)


def _epoch(ts) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    s = str(ts).replace("Z", "+00:00")
    d = datetime.fromisoformat(s)
    if d.tzinfo is None:
        raise ValueError(f"timestamp thiếu múi giờ: {ts}")
    return d.timestamp()


# ----------------------------------------------------------------------------- helpers
def _mad_sd(xs: list[float]) -> float:
    if not xs:
        return 0.0
    m = median(xs)
    return 1.4826 * median([abs(x - m) for x in xs])


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(flags)))
    return out


def _cite(series: list[dict], a: int, b: int, peak: int | None = None) -> list[int]:
    idx = sorted({a, b - 1, *( [peak] if peak is not None else [])} | set(range(a, min(b, a + 5))))
    return [series[i]["_line"] for i in idx if 0 <= i < len(series)][:10]


def _mk(series, dev, kind, fld, sev, a, b, claim, peak=None, **stats) -> Finding:
    return Finding(dev, kind, fld, sev, series[a]["ts"], series[b - 1]["ts"], a, b, _cite(series, a, b, peak),
                   claim, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()})


def _rolling_median(xs: list[float], half: int) -> list[float]:
    n = len(xs)
    return [median(xs[max(0, i - half): min(n, i + half + 1)]) for i in range(n)]


# ----------------------------------------------------------------------------- detectors
def _limit_slack(f, vals: list, limit: float, side: str, k: float) -> float:
    """Tolerance band (same unit as the field) for a datasheet limit that the field's NORMAL baseline sits on, e.g.
    an idle current/power ~ 0 A/W with noise against a 0 lower limit: half of the noise would otherwise be an
    "excursion". Applies only when (a) a declared baseline level (nominal / on_level / off_level) is within the band
    of the limit, or (b) >= 20 % of the device's own samples lie inside the compliant side of the band. Width =
    k x noise_sd (>= one resolution step). A limit the baseline is far from gets no band, so true violations there
    are detected exactly as before; beyond the band a violation is still reported.
    """
    tol = k * (f.noise_sd or 0.0)
    if f.resolution:
        tol = max(tol, float(f.resolution))
    if tol <= 0:
        return 0.0
    levels = [f.nominal] if f.kind in ("analog", "setpoint") else [f.on_level, f.off_level]
    if any(abs(lv - limit) <= tol for lv in levels):
        return tol
    nums = [v for v in vals if isinstance(v, float)]
    if len(nums) >= 20:
        inside = sum(1 for v in nums if (limit <= v <= limit + tol if side == "min" else limit - tol <= v <= limit))
        if inside / len(nums) >= 0.2:
            return tol
    return 0.0


def detect_range(series, dev, dt: DeviceType, cfg: DetectorConfig) -> list[Finding]:
    """range_violation = >= range_min consecutive samples beyond the limit (+ tolerance band where the baseline sits
    on that limit, see _limit_slack). Raw excursions that never leave the band are NOT dropped: they come back as
    `info` findings flagged stats.noise_band (evidence only: not a hypothesis, no escalation, no health penalty)."""
    out = []
    for f in dt.fields.values():
        if f.kind in ("command", "counter") or (f.safe_min is None and f.safe_max is None):
            continue
        vals = [r.get(f.name) for r in series]
        lo = None if f.safe_min is None else f.safe_min - _limit_slack(f, vals, f.safe_min, "min", cfg.range_tol_k)
        hi = None if f.safe_max is None else f.safe_max + _limit_slack(f, vals, f.safe_max, "max", cfg.range_tol_k)
        raw = [isinstance(v, float) and ((f.safe_min is not None and v < f.safe_min) or
                                         (f.safe_max is not None and v > f.safe_max)) for v in vals]
        banded = [isinstance(v, float) and ((lo is not None and v < lo) or (hi is not None and v > hi)) for v in vals]
        confirmed = [(a, b) for a, b in _runs(banded) if b - a >= cfg.range_min]
        for a, b in confirmed:
            seg = [vals[i] for i in range(a, b)]
            peak = a + max(range(b - a), key=lambda k: abs(seg[k] - (f.safe_max if seg[k] > (f.safe_max or 0) else f.safe_min or 0)))
            out.append(_mk(series, dev, "range_violation", f.name, f.range_severity, a, b,
                           f"{f.name} ngoài ngưỡng an toàn [{f.safe_min}, {f.safe_max}] {f.unit} trong {b - a} mẫu "
                           f"(min {min(seg):g}, max {max(seg):g})", peak, min=min(seg), max=max(seg), samples=b - a))
        for a, b in _runs(raw):
            if b - a < cfg.range_min or any(ca < b and a < cb for ca, cb in confirmed):
                continue
            seg = [vals[i] for i in range(a, b)]
            out.append(_mk(series, dev, "range_violation", f.name, "info", a, b,
                           f"{f.name} chỉ vượt giới hạn trong dải nhiễu của giới hạn mà mức bình thường nằm sát "
                           f"([{f.safe_min}, {f.safe_max}] {f.unit}; dải nới {lo if lo is not None else '-'}.."
                           f"{hi if hi is not None else '-'}) trong {b - a} mẫu (min {min(seg):g}, max {max(seg):g}): "
                           f"nhiễu đo, không xác nhận là vi phạm", min=min(seg), max=max(seg), samples=b - a,
                           noise_band=True))
    return out


def detect_gaps(series, dev, dt: DeviceType, cfg: DetectorConfig) -> list[Finding]:
    out = []
    step = dt.sample_interval_s
    for i in range(1, len(series)):
        dtt = series[i]["_t"] - series[i - 1]["_t"]
        if dtt > cfg.gap_factor * step:
            sev = "warning" if dtt > 10 * step else "info"
            out.append(_mk(series, dev, "gap", "*", sev, i - 1, i + 1,
                           f"Mất dữ liệu {dtt:.0f}s (≈{dtt / step - 1:.0f} mẫu) giữa {series[i - 1]['ts']} và {series[i]['ts']}",
                           gap_s=dtt))
    return out


def _skip(f, det: str) -> bool:
    return det in (f.skip_detectors or ())


def _flat_windows(vals: list, ts: list[float], tol: float, min_s: float) -> list[tuple[int, int]]:
    """Maximal index runs [a, b) covered by windows whose max-min <= tol and duration >= min_s (O(n))."""
    out: list[list[int]] = []
    mx: deque = deque()
    mn: deque = deque()
    left = 0
    for j, v in enumerate(vals):
        if not isinstance(v, float):
            mx.clear()
            mn.clear()
            left = j + 1
            continue
        while mx and vals[mx[-1]] <= v:
            mx.pop()
        mx.append(j)
        while mn and vals[mn[-1]] >= v:
            mn.pop()
        mn.append(j)
        while vals[mx[0]] - vals[mn[0]] > tol + 1e-9:
            left += 1
            while mx[0] < left:
                mx.popleft()
            while mn[0] < left:
                mn.popleft()
        if ts[j] - ts[left] >= min_s:
            if out and left <= out[-1][1]:
                out[-1][1] = j + 1
            else:
                out.append([left, j + 1])
    return [(a, b) for a, b in out]


def _peers_varied(peers: dict | None, dev: str, fld: str, t0: float, t1: float, tol: float) -> int:
    n = 0
    for pid, ps in (peers or {}).items():
        if pid == dev:
            continue
        xs = [r.get(fld) for r in ps if t0 <= r["_t"] <= t1 and isinstance(r.get(fld), float)]
        if len(xs) >= 3 and max(xs) - min(xs) > 3 * tol:
            n += 1
    return n


def detect_stuck(series, dev, dt: DeviceType, cfg: DetectorConfig, peers: dict | None = None) -> list[Finding]:
    out = []
    step = dt.sample_interval_s
    for f in dt.analog_fields():
        if f.noise_sd <= 0 or _skip(f, "stuck"):
            continue
        vals = [r.get(f.name) for r in series]
        if f.resolution:
            tol = 1.25 * f.resolution
            min_s = f.stuck_min_s or max(600.0, cfg.stuck_min * step)
            ts = [r["_t"] for r in series]
            for a, b in _flat_windows(vals, ts, tol, min_s):
                seg = [v for v in vals[a:b] if isinstance(v, float)]
                if min(seg) in (f.phys_min, f.phys_max) and max(seg) == min(seg):
                    continue
                dur = ts[b - 1] - ts[a]
                varied = _peers_varied(peers, dev, f.name, ts[a], ts[b - 1], tol)
                sev = "warning" if varied >= 2 else "info"
                why = (f"{varied} thiết bị cùng loại vẫn biến thiên trong cùng cửa sổ" if varied >= 2 else
                       "không có thiết bị đối chứng biến thiên — có thể nhiệt độ ổn định thật, cần đối chứng tại chỗ")
                out.append(_mk(series, dev, "stuck", f.name, sev, a, b,
                               f"{f.name} phẳng trong {dur:.0f}s ({b - a} mẫu, dao động {max(seg) - min(seg):.3g} {f.unit} "
                               f"≤ 1,25×độ phân giải {f.resolution:g}); {why}",
                               value=seg[0], samples=b - a, duration_s=dur, range=max(seg) - min(seg),
                               resolution=f.resolution, peers_varied=varied))
            continue
        flags = [False] + [isinstance(vals[i], float) and vals[i] == vals[i - 1] for i in range(1, len(vals))]
        p_eq, n_pairs = _repeat_rate(vals, flags, cfg.stuck_min)
        for a, b in _runs(flags):
            a -= 1
            if n_pairs * p_eq ** (b - a - 1) >= STUCK_CHANCE:
                continue  # as many repeats as this field produces by itself (quantised steps), not a frozen sensor
            if vals[a] in (f.phys_min, f.phys_max):
                continue  # pinned at a physical limit (e.g. battery 100 %) is not a stuck sensor
            dur = series[b - 1]["_t"] - series[a]["_t"]
            # sample count AND wall-clock time: data sampled faster than the profile's interval (e.g. 1 s real
            # telemetry on a 30 s profile) must stay flat as long as stuck_min declared samples would last
            if b - a >= cfg.stuck_min and dur >= (cfg.stuck_min - 1) * step - 1e-6:
                out.append(_mk(series, dev, "stuck", f.name, "warning", a, b,
                               f"{f.name} đứng yên ở {vals[a]:g} {f.unit} trong {b - a} mẫu liên tiếp ({dur:.0f}s) "
                               f"(cảm biến kẹt?)", value=vals[a], samples=b - a, duration_s=dur))
    return out


STUCK_CHANCE = 0.05  # expected number of such runs by chance in the series; below it the run is reported


def _repeat_rate(vals, flags, stuck_min: int) -> tuple[float, int]:
    """Share of consecutive pairs with equal values, measured outside the candidate runs (runs of >= stuck_min samples)."""
    skip = set()
    for a, b in _runs(flags):
        if b - a + 1 >= stuck_min:
            skip.update(range(a, b))
    pairs = [i for i in range(1, len(vals)) if isinstance(vals[i], float) and isinstance(vals[i - 1], float)
             and i not in skip]
    if not pairs:
        return 0.0, 0
    return sum(1 for i in pairs if flags[i]) / len(pairs), len([i for i in range(1, len(vals)) if isinstance(vals[i], float)
                                                                 and isinstance(vals[i - 1], float)])


_FALSY = (0, 0.0, False, "false", "False", "FALSE", "0", "no", "off")


def _invalid_flags(series, f, flag_present: bool) -> list[bool]:
    out = []
    for r in series:
        bad = f.name in r and r[f.name] is None  # explicit null
        if flag_present and f.valid_flag:
            fv = r.get(f.valid_flag)
            bad = bad or fv is None or fv in _FALSY or f.name not in r
        out.append(bad)
    return out


def detect_sensor_faults(series, dev, dt: DeviceType, cfg: DetectorConfig) -> list[Finding]:
    """sensor_ok=false / null-value runs, with energized-state and latched-fault awareness."""
    out = []
    enums = [e for e in dt.fields.values() if e.kind == "enum"]
    energized = {v for e in enums for v in e.energized_values}
    fault_fields = [e for e in enums if e.normal_value is not None]
    cmd_fields = [c.name for c in dt.fields.values() if c.kind == "command"]
    for f in dt.fields.values():
        if f.kind not in ("analog", "response"):
            continue
        flag_present = bool(f.valid_flag) and any(f.valid_flag in r for r in series)
        bad = _invalid_flags(series, f, flag_present)
        for a, b in _runs(bad):
            seg = series[a:b]
            dur = seg[-1]["_t"] - seg[0]["_t"]
            states = sorted({str(r.get(e.name)) for r in seg for e in enums if isinstance(r.get(e.name), str)})
            live = [r for r in seg if any(r.get(e.name) in energized for e in enums)
                    or any(r.get(c) == 1.0 for c in cmd_fields)]
            sev = "critical" if live else "warning"
            stats = {"samples": b - a, "duration_s": dur,
                     "null_samples": sum(1 for r in seg if r.get(f.name) is None),
                     "flag_false_samples": sum(1 for r in seg if f.valid_flag and r.get(f.valid_flag) in _FALSY),
                     "energized_samples": len(live), "states": states, "recovered": b < len(series)}
            txt = [f"{f.name} không hợp lệ ({f.valid_flag or 'giá trị'}=false/null) trong {b - a} mẫu ({dur:.0f}s)"]
            if states:
                txt.append("thiết bị báo " + ", ".join(states))
            if live:
                txt.append(f"{len(live)} mẫu vẫn ở trạng thái cấp điện/lệnh đóng — bảo vệ không ngắt")
            if b >= len(series):
                txt.append("CHƯA phục hồi đến hết dữ liệu")
            else:
                latched = 0
                code = f.invalid_fault
                for r in series[b:]:
                    if code and any(r.get(e.name) == code for e in fault_fields):
                        latched += 1
                    else:
                        break
                stats["latched_after_recovery"] = latched
                stats["latched_end_idx"] = b + latched
                cleared = b + latched < len(series)
                stats["latch_cleared"] = cleared if code else None
                if code and latched:
                    txt.append(f"đã hợp lệ lại nhưng lỗi chốt {code} còn {latched} mẫu sau phục hồi "
                               + ("rồi được xoá (reset được chấp nhận)" if cleared else "đến hết dữ liệu (chờ reset)"))
                else:
                    txt.append("đã hợp lệ lại")
            out.append(_mk(series, dev, "sensor_fault", f.name, sev, a, b, "; ".join(txt), **stats))
    return out


def detect_device_faults(series, dev, dt: DeviceType, cfg: DetectorConfig,
                         sensor_fs: list[Finding]) -> list[Finding]:
    out = []
    explained = {f.invalid_fault: f.name for f in dt.fields.values() if f.invalid_fault}
    for e in dt.fields.values():
        if e.kind != "enum":
            continue
        vals = [r.get(e.name) for r in series]
        if e.values:
            unknown = sorted({v for v in vals if isinstance(v, str) and v not in e.values})
            for u in unknown:
                i = vals.index(u)
                out.append(_mk(series, dev, "unknown_state", e.name, "info", i, i + 1,
                               f"{e.name}={u} không có trong hồ sơ thiết bị (cập nhật hồ sơ hoặc kiểm tra firmware)",
                               value=u, samples=sum(v == u for v in vals)))
        if e.normal_value is None:
            continue
        i = 0
        while i < len(vals):
            v = vals[i]
            if not isinstance(v, str) or v == e.normal_value:
                i += 1
                continue
            j = i
            while j < len(vals) and vals[j] == v:
                j += 1
            src = e.source_fields.get(v)
            if v in explained and any(sf.field == explained[v] and sf.start_idx <= j and
                                      sf.stats.get("latched_end_idx", sf.end_idx) >= i for sf in sensor_fs):
                i = j
                continue
            spec = dt.fields.get(src) if src else None
            sev = (spec.range_severity if spec and spec.range_severity in SEV_WEIGHT else "warning")
            if v in explained and spec is not None and not spec.simulated:
                sev = "warning"  # latched sensor error seen without the invalid samples (window starts mid-latch)
            seg_status = sorted({str(r.get(s.name)) for r in series[i:j] for s in dt.fields.values()
                                 if s.kind == "enum" and s.name != e.name and isinstance(r.get(s.name), str)})
            txt = (f"Thiết bị báo {e.name}={v} trong {j - i} mẫu ({series[j - 1]['_t'] - series[i]['_t']:.0f}s)"
                   + (f", trạng thái {', '.join(seg_status)}" if seg_status else "")
                   + ("; lỗi chốt — chỉ xoá khi reset được chấp nhận" if e.latched else "")
                   + (f"; liên quan {src}" if src else ""))
            out.append(_mk(series, dev, "device_fault", src or e.name, sev, i, j, txt, code=v, samples=j - i,
                           still_active=j >= len(vals)))
            i = j
    return out


def _residuals(series, f, peer_median: dict | None) -> list[float | None]:
    out = []
    for r in series:
        v = r.get(f.name)
        if not isinstance(v, float):
            out.append(None)
            continue
        if peer_median is not None:
            pm = peer_median.get(r["ts"])
            out.append(None if pm is None else v - pm)
        else:
            out.append(v)
    return out


def _clean(res):
    idx = [i for i, v in enumerate(res) if v is not None]
    return idx, [res[i] for i in idx]


def detect_spikes(series, dev, f, res, cfg: DetectorConfig) -> list[Finding]:
    idx, xs = _clean(res)
    if len(xs) < 15:
        return []
    med = _rolling_median(xs, 3)
    dev_ = [x - m for x, m in zip(xs, med)]
    sd = max(_mad_sd(dev_), f.noise_sd * 0.5, (f.resolution or 0.0), 1e-9)
    flags = [abs(d) > cfg.spike_z * sd for d in dev_]
    out = []
    for a, b in _runs(flags):
        if b - a > 3:
            continue
        pk = max(range(a, b), key=lambda k: abs(dev_[k]))
        ia, ib = idx[a], idx[b - 1] + 1
        out.append(_mk(series, dev, "spike", f.name, "info", ia, ib,
                       f"{f.name} nhảy đột biến {dev_[pk]:+.3g} {f.unit} so với lân cận ({abs(dev_[pk]) / sd:.1f} sd)",
                       idx[pk], z=abs(dev_[pk]) / sd))
    return out


def detect_noise(series, dev, f, res, cfg: DetectorConfig) -> list[Finding]:
    idx, xs = _clean(res)
    w = cfg.noise_window
    if len(xs) < 3 * w:
        return []
    med = _rolling_median(xs, 2)
    hf = [x - m for x, m in zip(xs, med)]
    base = max(_mad_sd(hf), f.noise_sd * 0.2, (f.resolution or 0.0) / 2, 1e-9)
    flags = []
    for i in range(len(hf)):
        seg = hf[max(0, i - w // 2): i + w // 2]
        flags.append(_mad_sd(seg) > cfg.noise_ratio * base)
    out = []
    for a, b in _runs(flags):
        if b - a < 10:
            continue
        ia, ib = idx[a], idx[b - 1] + 1
        out.append(_mk(series, dev, "noise", f.name, "info", ia, ib,
                       f"{f.name} nhiễu tăng bất thường trong {ib - ia} mẫu (> {cfg.noise_ratio:g}x mức nền)",
                       samples=ib - ia))
    return out


# ----------------------------------------------------------------------------- step vs trend (short series)
SHORT_DRIFT_MIN = 60     # shortest series the discriminator runs on; >= 2*drift_window+10 keeps the window test
BIC_MARGIN = 10.0        # trend must beat the step model by this much BIC (about a Bayes factor of e^5)


def _solve(A: list[list[float]], b: list[float]) -> list[float] | None:
    k = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(M[r][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for r in range(k):
            if r != c and M[r][c] != 0.0:
                fac = M[r][c] / M[c][c]
                for j in range(c, k + 1):
                    M[r][j] -= fac * M[c][j]
    return [M[i][k] / M[i][i] for i in range(k)]


def _ols(X: list[list[float]], y: list[float]) -> tuple[list[float] | None, float]:
    k = len(X[0])
    A = [[0.0] * k for _ in range(k)]
    bv = [0.0] * k
    for row, yy in zip(X, y):
        for i in range(k):
            bv[i] += row[i] * yy
            for j in range(k):
                A[i][j] += row[i] * row[j]
    beta = _solve(A, bv)
    if beta is None:
        return None, float("inf")
    rss = sum((yy - sum(bi * xi for bi, xi in zip(beta, row))) ** 2 for row, yy in zip(X, y))
    return beta, rss


def _slope(seg: list[float]) -> float:
    n = len(seg)
    if n < 2:
        return 0.0
    tbar, ybar = (n - 1) / 2.0, sum(seg) / n
    num = sum((i - tbar) * (y - ybar) for i, y in enumerate(seg))
    den = sum((i - tbar) ** 2 for i in range(n))
    return num / den


def shape_verdict(ys: list[float], floor_var: float, min_change: float) -> dict:
    """Step (one level change) vs trend (one-knot continuous piecewise-linear: a ramp, a flat-then-ramp or a
    ramp-then-flat) on one residual series, by BIC with a variance floor (quantisation). The trend is accepted only
    if it beats the step by BIC_MARGIN, its ramp piece moves at least `min_change`, is at least n/4 samples long,
    and the slope is consistent across three sub-windows of that piece (no up-then-down pulses)."""
    n = len(ys)
    t = [i / (n - 1) for i in range(n)]
    m = max(5, n // 8)
    grid = list(range(m, n - m + 1, max(1, (n - 2 * m) // 80) or 1))
    best_step = (float("inf"), None)
    for tau in grid:
        _, rss = _ols([[1.0, 1.0 if i >= tau else 0.0] for i in range(n)], ys)
        if rss < best_step[0]:
            best_step = (rss, tau)
    best_tr = (float("inf"), None, None)
    for tau in grid:
        tn = t[tau]
        X = [[1.0, t[i], max(0.0, t[i] - tn)] for i in range(n)]
        beta, rss = _ols(X, ys)
        if beta is not None and rss < best_tr[0]:
            best_tr = (rss, tau, beta)
    if best_step[1] is None or best_tr[1] is None:
        return {"verdict": "none", "reason": "fit failed"}
    ln_n = math.log(n)
    bic_step = n * math.log(max(best_step[0] / n, floor_var)) + 3 * ln_n
    bic_tr = n * math.log(max(best_tr[0] / n, floor_var)) + 4 * ln_n
    delta = bic_step - bic_tr
    info = {"bic_delta_trend_vs_step": round(delta, 2), "knot": best_tr[1], "step_at": best_step[1]}
    if delta < BIC_MARGIN:
        return {"verdict": "step_or_flat", **info}
    tau = best_tr[1]
    s1 = best_tr[2][1]
    s2 = s1 + best_tr[2][2]
    pieces = [(0, tau, s1), (tau, n, s2)]
    a, b, slope_n = max(pieces, key=lambda p: abs(p[2]) * (p[1] - p[0]))
    change = slope_n * (b - a - 1) / (n - 1)  # value change along the ramp piece (normalised time -> samples)
    if b != n:  # a ramp that has levelled off is a level change (range event), not an ongoing drift
        return {"verdict": "trend_settled", "span": [a, b], "change": round(change, 4), **info}
    if b - a < max(15, n // 4) or abs(change) < min_change:
        return {"verdict": "trend_too_small", "span": [a, b], "change": round(change, 4), **info}
    seg = ys[a:b]
    slope_raw = _slope(seg)
    third = len(seg) // 3
    subs = [_slope(seg[k * third:(k + 1) * third]) for k in range(3)]
    consistent = all(s * slope_raw > 0 and abs(s) >= 0.5 * abs(slope_raw) for s in subs)
    if not consistent:
        return {"verdict": "trend_inconsistent", "span": [a, b], "subslopes": [round(s, 5) for s in subs], **info}
    return {"verdict": "trend", "span": [a, b], "change": change, "slope": slope_raw, "subslopes": subs, **info}


def _detect_drift_short(series, dev, f, idx, xs, cfg: DetectorConfig) -> list[Finding]:
    if len(xs) < SHORT_DRIFT_MIN:
        return []
    sd = max(_mad_sd([xs[i] - xs[i - 1] for i in range(1, len(xs))]) / math.sqrt(2) * 2.0,
             f.noise_sd * 0.5, (f.resolution or 0.0), 1e-9)
    floor_var = max((f.resolution or 0.0) ** 2 / 12.0, (0.25 * sd) ** 2, 1e-12)
    ys = _rolling_median(xs, 1)  # damp single spikes before fitting
    v = shape_verdict(ys, floor_var, cfg.drift_k * sd)
    if v["verdict"] != "trend":
        return []
    a, b = v["span"]
    ia, ib = idx[a], idx[b - 1] + 1
    shift = v["change"]
    return [_mk(series, dev, "drift", f.name, "warning", ia, ib,
                f"{f.name} lệch dần {shift:+.3g} {f.unit} trên {b - a} mẫu (xu hướng thắng bước mức, ≈{abs(shift) / sd:.1f} sd)",
                shift=shift, sd=sd, model="trend_short", bic_delta=v["bic_delta_trend_vs_step"])]


CUSUM_PHI_MAX = 0.9
CUSUM_CONFIRM = 1.0  # sd; see _cusum_flags
CUSUM_CLIP = 3.0  # standardised residuals are clipped to +-this before accumulating (a spike adds at most CLIP-k)


def cusum_runs(zs: list[float], k: float, h: float) -> list[dict]:
    """Two-sided tabular CUSUM on standardised residuals `zs`. A run starts at the last sample where the statistic was
    0 (the change-point estimate), alarms when it exceeds h, and ends when it falls back to 0 (or the series ends).
    Returns [{"sign", "onset", "alarm", "end"}] with half-open [onset, end)."""
    out = []
    for sign in (1.0, -1.0):
        s, onset, alarm = 0.0, 0, None
        for i, z in enumerate(zs):
            prev = s
            s = max(0.0, s + sign * z - k)
            if prev == 0.0 and s > 0.0:
                onset = i
            if alarm is None and s > h:
                alarm = i
            if s == 0.0 and prev > 0.0:
                if alarm is not None:
                    out.append({"sign": sign, "onset": onset, "alarm": alarm, "end": i})
                alarm = None
        if alarm is not None:
            out.append({"sign": sign, "onset": onset, "alarm": alarm, "end": len(zs)})
    return sorted(out, key=lambda r: r["onset"])


def _window_flags(xs: list[float], base: float, sd: float, cfg: DetectorConfig) -> list[bool]:
    w = cfg.drift_window
    flags = [False] * len(xs)
    step = max(1, w // 4)
    for i in range(2 * w, len(xs) + 1, step):
        left = median(xs[i - 2 * w: i - w])
        right = median(xs[i - w: i])
        if abs(right - left) > cfg.drift_k * sd or abs(right - base) > 1.5 * cfg.drift_k * sd:
            for k in range(i - w, i):
                flags[k] = True
    return flags


def _whiten(ys: list[float], w: int) -> tuple[list[float], float]:
    """AR(1) pre-whitening of the centred residual: telemetry noise is autocorrelated (a sensor does not forget its
    last reading), which inflates the run length of a CUSUM several-fold at a fixed threshold. phi is the lag-1
    autocorrelation over the initial window (assumed in control), clipped to [0, CUSUM_PHI_MAX]."""
    seg = ys[:w]
    m = median(seg)
    den = sum((v - m) ** 2 for v in seg)
    phi = sum((seg[i] - m) * (seg[i - 1] - m) for i in range(1, len(seg))) / den if den > 0 else 0.0
    phi = max(0.0, min(CUSUM_PHI_MAX, phi))
    return [ys[0] * (1.0 - phi)] + [ys[i] - phi * ys[i - 1] for i in range(1, len(ys))], phi


def _cusum_flags(xs: list[float], base: float, sd: float, f, cfg: DetectorConfig) -> tuple[list[bool], list[dict]]:
    """CUSUM on the residual `xs` (peer residual when peers exist, else the raw series) against the initial-window
    median `base`: pre-whitened, standardised by the robust (MAD) sd of the innovations, clipped. Spikes are damped by
    a 3-point median and the clip. Alarms in BOTH directions on one series mean an oscillation (daily cycle against
    a self baseline), not a drift: nothing is flagged then."""
    flags = [False] * len(xs)
    if cfg.cusum_h <= 0 or len(xs) < 3:
        return flags, []
    ys = [y - base for y in _rolling_median(xs, 1)]
    es, phi = _whiten(ys, cfg.drift_window)
    # scale floor like the window detector's (declared noise, quantisation) so a near-deterministic series (battery %,
    # a counter-like trend) cannot be standardised by ~0
    sd_e = max(_mad_sd(es), 0.5 * f.noise_sd * math.sqrt(1.0 - phi * phi), (f.resolution or 0.0), 1e-9)
    zs = [max(-CUSUM_CLIP, min(CUSUM_CLIP, e / sd_e)) for e in es]
    runs = cusum_runs(zs, cfg.cusum_k, cfg.cusum_h)
    if len({r["sign"] for r in runs}) > 1:   # alarms both ways: an oscillation around the baseline, not a drift
        return flags, []
    w = cfg.drift_window

    def persistent(r) -> bool:
        """The shift must still be there in EVERY drift_window block from the alarm to the end of the run (median of
        the block >= CUSUM_CONFIRM sd on the alarm side). Drops a transient level pulse (a peer dropping out of the
        fleet median for 45 samples), which the statistic would otherwise remember for hundreds of samples, and a
        slow cycle that only crosses the baseline's far side once."""
        a, e = r["alarm"], r["end"]
        cuts = sorted({c for c in [*range(a, e - w // 2, w), max(r["onset"], e - w)] if c < e})
        return all(r["sign"] * median(ys[c: min(e, c + w)]) >= CUSUM_CONFIRM * sd for c in cuts)

    runs = [r for r in runs if persistent(r)]
    for r in runs:
        for k in range(r["onset"], r["end"]):
            flags[k] = True
    return flags, runs


def detect_drift(series, dev, f, res, cfg: DetectorConfig, res_cusum: list | None = None) -> list[Finding]:
    idx, xs = _clean(res)
    w = cfg.drift_window
    if len(xs) < 2 * w + 10:
        return _detect_drift_short(series, dev, f, idx, xs, cfg)
    sd = max(_mad_sd([xs[i] - xs[i - 1] for i in range(1, len(xs))]) / math.sqrt(2) * 2.0,
             f.noise_sd * 0.5, (f.resolution or 0.0), 1e-9)
    base = median(xs[:w])
    mode = cfg.drift_mode
    flags = _window_flags(xs, base, sd, cfg) if mode in ("window", "union") else [False] * len(xs)
    runs: list[dict] = []
    if mode in ("cusum", "union"):
        cxs = xs
        if res_cusum is not None:  # centred peer residual; same sample set as `res` by construction
            cidx, cvals = _clean(res_cusum)
            if cidx == idx:
                cxs = cvals
        cflags, runs = _cusum_flags(cxs, median(cxs[:w]), sd, f, cfg)
        flags = [a or b for a, b in zip(flags, cflags)]
    out = []
    for a, b in _runs(flags):
        ia, ib = idx[a], idx[b - 1] + 1
        shift = median(xs[a:b]) - base
        stats = {}
        hit = [r for r in runs if r["onset"] < b and a < r["end"]]
        if hit:  # change-point estimate and first alarm sample of the CUSUM run(s) inside this finding
            stats = {"cusum_onset": idx[min(r["onset"] for r in hit)], "cusum_alarm": idx[min(r["alarm"] for r in hit)]}
        out.append(_mk(series, dev, "drift", f.name, "warning", ia, ib,
                       f"{f.name} lệch dần/đổi mức {shift:+.3g} {f.unit} so với đội cùng loại (≈{abs(shift) / sd:.1f} sd)",
                       shift=shift, sd=sd, **stats))
    return out


def detect_actuator(series, dev, dt: DeviceType, cfg: DetectorConfig) -> list[Finding]:
    out = []
    for link in dt.actuator_links:
        c, rsp, on_min, within = link["command"], link["response"], float(link["on_min"]), int(link["within_samples"])
        on_run, flags = 0, []
        for r in series:
            on_run = on_run + 1 if r.get(c) == 1.0 else 0
            v = r.get(rsp)
            flags.append(on_run > within and isinstance(v, float) and v < on_min)
        for a, b in _runs(flags):
            if b - a < 2:
                continue
            out.append(_mk(series, dev, "actuator_mismatch", rsp, "warning", a, b,
                           f"Lệnh {c}=1 nhưng {rsp} < {on_min:g} trong {b - a} mẫu (cơ cấu chấp hành/phản hồi hỏng?)",
                           samples=b - a))
        # reverse direction: commanded off but the response stays on (stuck on / not de-energised)
        off_run, rflags = 0, []
        for r in series:
            off_run = off_run + 1 if r.get(c) == 0.0 else 0
            v = r.get(rsp)
            rflags.append(off_run > within and isinstance(v, float) and v >= on_min)
        for a, b in _runs(rflags):
            if b - a < 2:
                continue
            sev = link.get("stuck_on_severity", "warning")
            out.append(_mk(series, dev, "actuator_mismatch", rsp, sev, a, b,
                           f"Lệnh {c}=0 nhưng {rsp} vẫn ≥ {on_min:g} trong {b - a} mẫu (cơ cấu kẹt ở trạng thái bật, "
                           f"tiếp điểm dính hoặc lệnh không được thực hiện?)", samples=b - a, direction="stuck_on"))
    return out


def detect_counter(series, dev, dt: DeviceType, cfg: DetectorConfig) -> list[Finding]:
    out = []
    for f in dt.fields.values():
        if f.kind != "counter":
            continue
        for i in range(1, len(series)):
            a, b = series[i - 1].get(f.name), series[i].get(f.name)
            if isinstance(a, float) and isinstance(b, float) and b < a - 1e-6:
                out.append(_mk(series, dev, "counter_decrease", f.name, "warning", i - 1, i + 1,
                               f"Bộ đếm {f.name} giảm từ {a:g} xuống {b:g} (reset/thay đồng hồ/lỗi ghi?)"))
    return out


def detect_timestamps(file_rows: list[dict], dev: str) -> list[Finding]:
    """Data integrity on the FILE order of one device: duplicated (device, ts) rows and rows older than the newest seen."""
    first_line: dict[float, dict] = {}
    dup, ooo = [], []
    newest = None
    for r in file_rows:
        t = r["_t"]
        if t in first_line:
            dup.append((r, first_line[t]))
        else:
            first_line[t] = r
            if newest is not None and t < newest:
                ooo.append(r)
        newest = t if newest is None else max(newest, t)

    def runs(items, key, max_hole=1):
        """Group flagged rows of one device whose file positions are at most max_hole unflagged rows apart
        (a retransmitted block alternates original/duplicate rows)."""
        pos = {id(r): k for k, r in enumerate(file_rows)}
        out, cur = [], []
        for it in items:
            if cur and pos[id(key(it))] - pos[id(key(cur[-1]))] > max_hole + 1:
                out.append(cur)
                cur = []
            cur.append(it)
        return out + ([cur] if cur else [])

    out = []
    for grp in runs(dup, lambda x: x[0]):
        rows = [g[0] for g in grp]
        same = all({k: v for k, v in g[0].items() if k != "_line"} == {k: v for k, v in g[1].items() if k != "_line"}
                   for g in grp)
        lines = sorted({grp[0][1]["_line"], rows[0]["_line"], rows[-1]["_line"]})
        out.append(Finding(dev, "duplicate_timestamp", "*", "warning", rows[0]["ts"], rows[-1]["ts"], 0, 0, lines,
                           f"{len(rows)} dòng trùng (thiết bị, timestamp) với dòng đã có, "
                           f"{'giá trị giống hệt' if same else 'giá trị KHÁC nhau'} (gửi lại/ghi hai lần?)",
                           {"rows": len(rows), "identical": same}))
    for grp in runs(ooo, lambda x: x):
        out.append(Finding(dev, "out_of_order_timestamp", "*", "warning", grp[0]["ts"], grp[-1]["ts"], 0, 0,
                           sorted({grp[0]["_line"], grp[-1]["_line"]}),
                           f"{len(grp)} dòng có timestamp cũ hơn dòng đã nhận trước đó (gửi muộn/đảo thứ tự trong file)",
                           {"rows": len(grp)}))
    return out


def _overlap(a: Finding, b: Finding) -> bool:
    return a.device_id == b.device_id and a.field == b.field and a.start_idx < b.end_idx and b.start_idx < a.end_idx


# ----------------------------------------------------------------------------- main entry
def peer_medians(by_dev: dict[str, list[dict]], fld: str, min_peers: int) -> dict | None:
    if len(by_dev) < min_peers:
        return None
    acc: dict[str, list[float]] = {}
    for series in by_dev.values():
        # smooth each device first so one noisy/spiky device does not leak into its peers' reference
        pts = [(r["ts"], r.get(fld)) for r in series if isinstance(r.get(fld), float)]
        sm = _rolling_median([v for _, v in pts], 2)
        for (ts, _), v in zip(pts, sm):
            acc.setdefault(ts, []).append(v)
    return {ts: median(v) for ts, v in acc.items() if len(v) >= min_peers}


def peer_medians_centered(by_dev: dict[str, list[dict]], fld: str, min_peers: int, w: int):
    """Like peer_medians, but every device is first centred on its own initial-window median (first `w` samples).
    The plain peer median jumps by the spacing of the devices' static offsets when one device leaves the middle of the
    ranking (a drifting peer, a peer that drops out for a while), which a CUSUM would read as a shift of the healthy
    devices. Returns (peer median by ts, own offset by device) or None."""
    if len(by_dev) < min_peers:
        return None
    acc: dict[str, list[float]] = {}
    offs: dict[str, float] = {}
    for dev, series in by_dev.items():
        pts = [(r["ts"], r.get(fld)) for r in series if isinstance(r.get(fld), float)]
        if not pts:
            continue
        sm = _rolling_median([v for _, v in pts], 2)
        offs[dev] = median(sm[:w])
        for (ts, _), v in zip(pts, sm):
            acc.setdefault(ts, []).append(v - offs[dev])
    pm = {ts: median(v) for ts, v in acc.items() if len(v) >= min_peers}
    return (pm, offs) if pm else None


def _residuals_centered(series, f, pmc, dev: str) -> list[float | None] | None:
    if pmc is None or dev not in pmc[1]:
        return None
    pm, offs = pmc
    out = []
    for r in series:
        v, m = r.get(f.name), pm.get(r["ts"])
        out.append(v - offs[dev] - m if isinstance(v, float) and m is not None else None)
    return out


def analyze(rows: list[dict], device_type: str | DeviceType, cfg: DetectorConfig | None = None,
            only: set[str] | None = None) -> dict:
    dt = get_type(device_type) if isinstance(device_type, str) else device_type
    cfg = cfg or default_config(dt.type)
    want = (lambda k: only is None or k in only)
    by_dev: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("device_type", dt.type) != dt.type:
            continue
        by_dev.setdefault(str(r["device_id"]), []).append(r)
    file_order = {dev: list(s) for dev, s in by_dev.items()}
    for s in by_dev.values():
        s.sort(key=lambda r: r["_t"])
        s[:] = [r for k, r in enumerate(s) if k == 0 or r["_t"] != s[k - 1]["_t"]]  # keep the first of identical ts
    gates = {f.name: (lambda r, c=f.follows: r.get(c) == 1.0) for f in dt.fields.values()
             if f.kind == "response" and f.follows and f.noise_sd > 0}
    pm = {f.name: peer_medians(by_dev, f.name, cfg.min_peers) for f in dt.analog_fields()}
    for name, gate in gates.items():
        pm[name] = peer_medians({d: [r for r in s if gate(r)] for d, s in by_dev.items()}, name, cfg.min_peers)
    pmc: dict = {}
    if want("drift") and cfg.drift_mode != "window" and cfg.cusum_h > 0:  # centred peer reference for the CUSUM path
        for f in dt.analog_fields():
            pmc[f.name] = peer_medians_centered(by_dev, f.name, cfg.min_peers, cfg.drift_window)
        for name, gate in gates.items():
            pmc[name] = peer_medians_centered({d: [r for r in s if gate(r)] for d, s in by_dev.items()},
                                              name, cfg.min_peers, cfg.drift_window)
    findings: list[Finding] = []
    for dev, series in by_dev.items():
        fs: list[Finding] = []
        if want("duplicate_timestamp") or want("out_of_order_timestamp"):
            fs += [x for x in detect_timestamps(file_order[dev], dev) if want(x.kind)]
        if want("range_violation"):
            fs += detect_range(series, dev, dt, cfg)
        sensor_fs = detect_sensor_faults(series, dev, dt, cfg)
        if want("gap"):
            gaps = detect_gaps(series, dev, dt, cfg)
            # slower publishing while the sensor is invalid (bus re-scan) is explained by the sensor_fault run
            fs += [g for g in gaps if not any(sf.start_idx <= g.start_idx and g.end_idx <= sf.end_idx + 1
                                               for sf in sensor_fs)]
        if want("stuck"):
            fs += detect_stuck(series, dev, dt, cfg, by_dev)
        if want("actuator_mismatch"):
            fs += detect_actuator(series, dev, dt, cfg)
        if want("counter_decrease"):
            fs += detect_counter(series, dev, dt, cfg)
        if want("sensor_fault"):
            fs += sensor_fs
        if want("device_fault") or want("unknown_state"):
            fs += [x for x in detect_device_faults(series, dev, dt, cfg, sensor_fs) if want(x.kind)]
        for f in dt.analog_fields():
            if f.noise_sd <= 0:
                continue
            res = _residuals(series, f, pm[f.name])
            if want("noise") and not _skip(f, "noise"):
                fs += detect_noise(series, dev, f, res, cfg)
            if want("spike") and not _skip(f, "spike"):
                fs += detect_spikes(series, dev, f, res, cfg)
            if want("drift") and not _skip(f, "drift"):
                fs += detect_drift(series, dev, f, res, cfg, _residuals_centered(series, f, pmc.get(f.name), dev))
        if want("drift"):  # response fields (compressor/motor current...): drift on the command-on samples only
            for name, gate in gates.items():
                f = dt.fields[name]
                if _skip(f, "drift"):
                    continue
                res = _residuals([r if gate(r) else {**r, name: None} for r in series], f, pm[name])
                resg = [r if gate(r) else {**r, name: None} for r in series]
                fs += detect_drift(series, dev, f, res, cfg, _residuals_centered(resg, f, pmc.get(name), dev))
        mism = [x for x in fs if x.kind == "actuator_mismatch"]
        fs = [x for x in fs if not (x.kind == "drift" and x.field in gates and any(_overlap(x, m) for m in mism))]
        # de-duplicate explanations: stuck explains drift; noise explains spikes
        stuck = [x for x in fs if x.kind == "stuck"]
        noisy = [x for x in fs if x.kind == "noise"]
        def _near(x, s, m):
            return x.field == s.field and x.start_idx < s.end_idx + m and s.start_idx - m < x.end_idx
        fs = [x for x in fs if not (x.kind == "drift" and any(_overlap(x, s) for s in stuck))
              and not (x.kind == "spike" and any(_near(x, s, cfg.noise_window) for s in noisy))]
        for x in fs:  # simulated fields: never evidence of a real fault
            spec = dt.fields.get(x.field)
            if spec is not None and spec.simulated:
                x.severity = "info"
                x.claim = SIM_LABEL + x.claim
                x.stats["simulated"] = True
        findings += fs
    devices = {}
    for dev in by_dev:
        mine = [f for f in findings if f.device_id == dev]
        real = [f for f in mine if not f.stats.get("simulated") and not f.stats.get("noise_band")]
        score = max(0, 100 - sum(SEV_WEIGHT.get(f.severity, 0) for f in real))
        devices[dev] = {"health_score": score, "samples": len(by_dev[dev]),
                        "findings": len(mine), "simulated_findings": sum(1 for f in mine if f.stats.get("simulated")),
                        "worst": max((f.severity for f in real), key=lambda s: SEV_WEIGHT[s], default=None)}
    return {"device_type": dt.type, "config": asdict(cfg), "devices": devices,
            "findings": [asdict(f) for f in findings],
            "config_findings": config_consistency(dt),
            "simulated_fields": sorted(f.name for f in dt.fields.values() if f.simulated),
            "peer_comparison": any(v is not None for v in pm.values())}


def to_evidence(report: dict, input_name: str, sha: str, task_type: str = "diagnose_device") -> dict:
    """Convert an analyze() report into ao.iot.evidence/v1 (see iotp_evidence)."""
    fnd = []
    for i, f in enumerate(report["findings"], 1):
        fnd.append({"id": f"F{i}", "kind": f["kind"], "severity": f["severity"], "device_id": f["device_id"],
                    "field": f["field"], "claim": f["claim"], "window": [f["start_ts"], f["end_ts"]],
                    "evidence": [{"input": input_name, "lines": f["lines"]}], "stats": f["stats"]})
    crit = [f for f in fnd if f["severity"] == "critical"]
    ev = {"schema": "ao.iot.evidence/v1", "task_type": task_type,
          "inputs": [{"path": input_name, "sha256": sha}],
          "method": "orchestrator.iotp_analytics (range/gap/stuck/spike/noise/drift/actuator/counter/"
                    "sensor_fault/device_fault; "
                    f"peer_comparison={report['peer_comparison']}; config={report['config']})",
          "findings": fnd,
          "uncertainty": {"notes": "Bộ dò dựa trên ngưỡng thống kê, được chỉnh và đo trên simulator (iotp_eval), "
                                   "chưa kiểm định trên dữ liệu lỗi thật có nhãn. Finding là nghi vấn cần xác minh tại chỗ.",
                          "peer_comparison": report["peer_comparison"]},
          "device_health": report["devices"]}
    if report.get("config_findings"):
        ev["config_findings"] = report["config_findings"]
    if report.get("simulated_fields"):
        ev["uncertainty"]["simulated_fields"] = report["simulated_fields"]
        ev["uncertainty"]["notes"] += (" Các trường " + ", ".join(report["simulated_fields"]) + " do firmware mô phỏng: "
                                       "finding trên chúng chỉ là info, không phải bằng chứng lỗi thật.")
    if crit:
        ev["escalation"] = ("Có finding critical: dừng mọi đề xuất điều khiển, báo người trực vận hành; "
                            "không đề xuất đóng điện/khởi động lại từ xa.")
    if not fnd:
        ev["no_findings_reason"] = "Không detector nào vượt ngưỡng trên dữ liệu đã cung cấp."
    return ev


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Phân tích telemetry chung cho mọi loại thiết bị (chỉ đọc)")
    ap.add_argument("input")
    ap.add_argument("--device-type", required=True)
    ap.add_argument("--config", help="JSON DetectorConfig override")
    ap.add_argument("--evidence", help="ghi evidence.json (schema ao.iot.evidence/v1)")
    a = ap.parse_args(argv)
    rows, sha = load_file(a.input)
    cfg = DetectorConfig.from_dict(json.loads(a.config)) if a.config else None
    rep = analyze(rows, a.device_type, cfg)
    if a.evidence:
        ev = to_evidence(rep, Path(a.input).name if Path(a.input).parent == Path(a.evidence).parent
                         else a.input, sha)
        Path(a.evidence).write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"devices": rep["devices"], "findings": len(rep["findings"]),
                      "config_findings": [c["claim"] for c in rep["config_findings"]],
                      "by_kind": {k: sum(f["kind"] == k for f in rep["findings"]) for k in FINDING_KINDS}},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
