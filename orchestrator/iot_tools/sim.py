"""Simulator tools: wrappers over existing iotp_* modules (device registry, fleet simulator, analytics, alert
rules, firmware control-logic test) plus an in-memory MQTT broker and a Modbus register-map simulator.
Everything is simulator-only/workspace-only; nothing opens a socket or a serial port."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import re
import subprocess
import sys
import threading
from dataclasses import asdict
from pathlib import Path

from . import modbus
from .registry import ToolResult, fail, obj, tool
from .util import (MAX_DATA_WRITE_BYTES, fnum, mqtt_match, read_text, rel, safe_path, valid_filter, valid_topic_name,  # noqa: F401
                   write_text)

ROOT = Path(__file__).resolve().parents[2]
MAX_SIM_ROWS = 100_000


# ============================================================================= device registry
def _types():
    from ..iotp_registry import load_types
    return load_types()


@tool("list_device_types",
      "Liệt kê các loại thiết bị IoT có hồ sơ trong registry (bơm, HVAC, khoá thông minh, gateway, EVSE, PLC...). "
      "List device types.", obj({}), "read_file", "sim")
def list_device_types(ws):
    ts = _types()
    rows = [f"{t.type}: {t.title[:48]} (mẫu {t.sample_interval_s}s; điều khiển: {', '.join(t.actuate) or 'không'})"
            for t in ts.values()]
    return ToolResult(True, f"{len(ts)} loại thiết bị:\n" + "\n".join(rows),
                      data={"device_types": {k: v.title for k, v in ts.items()}})


@tool("get_device_spec",
      "Xem hồ sơ một loại thiết bị: các trường telemetry (đơn vị, ngưỡng an toàn), khả năng đọc/điều khiển, interlock, "
      "giao thức. Get device spec.",
      obj({"device_type": {"type": "string", "minLength": 1}}, ["device_type"]), "read_file", "sim")
def get_device_spec(ws, device_type):
    ts = _types()
    if device_type not in ts:
        raise ValueError(f"không có device type '{device_type}'; có: {', '.join(ts)}")
    t = ts[device_type]
    fl = []
    for f in t.fields.values():
        rng = ""
        if f.safe_min is not None or f.safe_max is not None:
            rng = f" an toàn [{fnum(f.safe_min) if f.safe_min is not None else '-'}, {fnum(f.safe_max) if f.safe_max is not None else '-'}]"
        fl.append(f"{f.name} ({f.kind}{', ' + f.unit if f.unit else ''}){rng}")
    il = [f"{i.get('action')}: {i.get('reason')}" for i in t.interlocks]
    summ = (f"{t.type} — {t.title}. Chu kỳ mẫu {t.sample_interval_s}s; giao thức: {', '.join(t.protocols) or 'n/a'}. "
            f"Trường: {'; '.join(fl)}. Điều khiển được (cần duyệt, chỉ qua propose_change): "
            f"{', '.join(t.actuate) or 'không'}. Interlock: {'; '.join(il) or 'không'}.")
    return ToolResult(True, summ, data={"type": t.type, "fields": {k: {"kind": f.kind, "unit": f.unit, "safe_min": f.safe_min,
                                                                       "safe_max": f.safe_max} for k, f in t.fields.items()},
                                        "actuate": list(t.actuate), "sample_interval_s": t.sample_interval_s,
                                        "protocols": t.protocols})


# ============================================================================= fleet simulator
def _resolve_fault_field(dt, kind: str, field: str) -> tuple[str, str]:
    """Validate the fault target field against what the simulator can really change; return (field, mapping note).
    actuator_failure aimed at a command field is mapped to its response field when exactly one actuator link makes
    that unambiguous; any other field that would leave the telemetry unchanged is rejected with the valid list."""
    from ..iotp_sim import fault_fields
    if kind == "dropout":    # the device sends nothing: every field is affected
        return field, ""
    valid = fault_fields(dt, kind)
    if field in valid:
        return field, ""
    if kind == "actuator_failure":
        links = [l for l in dt.actuator_links if l.get("command") == field]
        if len(links) == 1 and links[0]["response"] in valid:
            return links[0]["response"], f"{field} là trường lệnh → lỗi cơ cấu chấp hành áp lên trường phản hồi {links[0]['response']}"
        if len(links) > 1:
            raise ValueError(f"fault {kind}: '{field}' là trường lệnh nhưng ứng với nhiều trường phản hồi "
                             f"({', '.join(l['response'] for l in links)}), không chắc chắn; chọn một trong: {', '.join(valid)}")
    what = "là trường lệnh/đặt giá trị nên telemetry không thay đổi" if (
        field in dt.fields and dt.fields[field].kind in ("command", "setpoint")) else "không phải trường mô phỏng được lỗi này"
    raise ValueError(f"fault {kind} trên '{field}' {what} (không ghi nhận là đã tiêm lỗi). "
                     f"Trường hợp lệ cho {kind} ở {dt.type}: {', '.join(valid) or 'không có'}")


@tool("simulate_fleet",
      "Sinh telemetry mô phỏng cho một đội thiết bị (iotp_sim), có tiêm lỗi (spike, stuck, drift, noise, dropout, overrange, "
      "actuator_failure) → telemetry.jsonl + truth.json. Simulate a device fleet with fault injection.",
      obj({"device_type": {"type": "string", "minLength": 1},
           "devices": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
           "hours": {"type": "number", "exclusiveMinimum": 0, "maximum": 744, "default": 24},
           "seed": {"type": "integer", "minimum": 0, "maximum": 1000000, "default": 0},
           "faults": {"type": "array", "maxItems": 20, "items": obj({
               "kind": {"type": "string", "enum": ["spike", "stuck", "drift", "noise", "dropout", "overrange", "actuator_failure"]},
               "device": {"type": "integer", "minimum": 0, "description": "chỉ số thiết bị (0 = đầu tiên)"},
               "field": {"type": "string"}, "start": {"type": "number", "minimum": 0, "maximum": 0.95,
                                                      "description": "vị trí bắt đầu theo tỉ lệ 0..1"},
               "dur": {"type": "integer", "minimum": 1, "description": "độ dài (số mẫu)"}}, ["kind"])},
           "random_faults": {"type": "integer", "minimum": 0, "maximum": 20, "default": 0},
           "out_path": {"type": "string", "default": "telemetry.jsonl"},
           "truth_path": {"type": "string", "default": "truth.json"}}, ["device_type"]),
      "simulate_iot", "sim")
def simulate_fleet_tool(ws, device_type, devices=5, hours=24.0, seed=0, faults=None, random_faults=0,
                        out_path="telemetry.jsonl", truth_path="truth.json"):
    from ..iotp_sim import simulate_fleet
    ts = _types()
    if device_type not in ts:
        raise ValueError(f"không có device type '{device_type}'; có: {', '.join(ts)}")
    interval = ts[device_type].sample_interval_s
    est = devices * hours * 3600 / interval
    if est > MAX_SIM_ROWS:
        raise ValueError(f"~{est:,.0f} dòng vượt giới hạn {MAX_SIM_ROWS:,}: giảm devices hoặc hours (chu kỳ mẫu {interval}s)")
    specs = []
    mapped: list[str] = []
    for f in faults or []:
        d = {k: v for k, v in f.items() if v is not None}
        if d.get("device", 0) >= devices:
            raise ValueError(f"fault.device={d.get('device')} ≥ số thiết bị {devices}")
        d.setdefault("device", 0)
        if d.get("field"):
            new_field, note = _resolve_fault_field(ts[device_type], d["kind"], d["field"])
            d["field"] = new_field
            if note:
                mapped.append(note)
        specs.append(d)
    rows, truth = simulate_fleet(device_type, devices, hours, seed, specs, random_faults=random_faults)
    if len(truth) != len(specs) + min(random_faults, devices):   # never report a fault the simulator did not apply
        raise ValueError("simulator không áp dụng đủ các lỗi yêu cầu; không ghi nhãn lỗi")
    p_out = safe_path(ws, out_path, ext={".jsonl"})
    p_truth = safe_path(ws, truth_path, ext={".json"})
    write_text(ws, out_path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), ext={".jsonl"},
               max_bytes=MAX_DATA_WRITE_BYTES)
    write_text(ws, truth_path, json.dumps([asdict(t) for t in truth], ensure_ascii=False, indent=1), ext={".json"})
    ids = sorted({r["device_id"] for r in rows})
    tl = [f"{t.device}:{t.kind}({t.field}) {t.start_ts}→{t.end_ts}" for t in truth]
    summ = (f"Đã mô phỏng {len(ids)} thiết bị {device_type} × {hours:g} giờ (mẫu mỗi {interval}s) = {len(rows)} dòng → {rel(ws, p_out)}; "
            f"nhãn lỗi thật → {rel(ws, p_truth)}. Lỗi đã tiêm ({len(truth)}): {'; '.join(tl[:6]) or 'không'}. "
            + (f"Ánh xạ trường: {'; '.join(mapped)}. " if mapped else "")
            + "Dữ liệu là MÔ PHỎNG (seed cố định), không phải đo thực.")
    return ToolResult(True, summ, [rel(ws, p_out), rel(ws, p_truth)],
                      {"rows": len(rows), "device_ids": ids[:10], "faults": len(truth), "seed": seed})


# ============================================================================= diagnose / backtest / firmware test
def _check_file(ws, path: str, exts: set[str]) -> Path:
    return safe_path(ws, path, must_exist=True, ext=exts)


def infer_sample_interval(path: Path) -> float | None:
    """Median positive spacing (s) between consecutive timestamps of each device in a jsonl/csv telemetry file;
    None when the file cannot be parsed that way or has too few samples (then the profile's interval is used)."""
    from ..iotp_analytics import parse_rows
    try:
        if path.stat().st_size > 50 * 1024 * 1024:
            return None
        rows = parse_rows(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    by_dev: dict[str, set[float]] = {}
    for r in rows:
        by_dev.setdefault(str(r["device_id"]), set()).add(r["_t"])
    diffs = []
    for ts in by_dev.values():
        t = sorted(ts)
        diffs += [b - a for a, b in zip(t, t[1:])]
    if len(diffs) < 5:
        return None
    diffs.sort()
    m = diffs[len(diffs) // 2] if len(diffs) % 2 else (diffs[len(diffs) // 2 - 1] + diffs[len(diffs) // 2]) / 2
    return round(m, 1) if m > 0 else None


_GAP_LOCK = threading.Lock()


@contextlib.contextmanager
def _gap_scale(scale: float):
    """Temporarily scale DetectorConfig.gap_factor (gap = gap_factor x profile interval) by inferred/nominal, so the
    unchanged iotp_analytics detector judges gaps against the real sample interval."""
    if scale == 1.0:
        yield
        return
    from .. import iotp_analytics
    with _GAP_LOCK:
        orig = iotp_analytics.config_with

        def patched(device_type, overrides=None):
            cfg = orig(device_type, overrides)
            cfg.gap_factor = cfg.gap_factor * scale
            return cfg
        iotp_analytics.config_with = patched
        try:
            yield
        finally:
            iotp_analytics.config_with = orig


def _series_summary(path: Path, dtype, thresholds):
    """Exact windows (min/max timestamps, threshold crossings, longest excursion, sampling interval) of the telemetry file,
    thresholds = those passed by the agent, else the device profile's safe range. None when off / not a time series."""
    from ..iot_reference import plan_enabled
    from .logsummary import summarize_series
    if not plan_enabled() or path.suffix.lower() not in (".csv", ".jsonl"):
        return None
    profile = {}
    try:
        for name, f in dtype.fields.items():
            if f.kind == "analog" and (f.safe_min is not None or f.safe_max is not None):
                profile[name] = (f.safe_min, f.safe_max)
        active = (dtype.threshold_profiles or {}).get(dtype.active_thresholds or "", {})
        for name, rng in active.items():
            if isinstance(rng, (list, tuple)) and len(rng) == 2:
                profile[name] = (rng[0], rng[1])
        if path.stat().st_size > 20 * 1024 * 1024:
            return None
        return summarize_series(path.read_text(encoding="utf-8", errors="replace"), thresholds=thresholds, profile=profile,
                                max_chars=620)
    except Exception:  # noqa: BLE001 — an aid must never break the diagnosis
        return None


_TS_ALIASES = ("ts", "timestamp", "time", "datetime", "date_time", "thoi_gian", "thoigian",
               "t_epoch", "ts_epoch", "unix_time", "epoch_time", "epoch", "t", "ngay_gio")
_NAIVE_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$")


def normalize_telemetry_csv(ws, input_path: str, fields=(), field_map=None) -> tuple[str, list[str]]:
    """Real field logs often name the time column `timestamp` and omit the UTC offset; iotp_analytics (deliberately
    strict) needs `ts` with an offset. Write `<stem>.normalized.csv` with the same row order (so evidence line numbers
    still point at the same rows of the original) and say what was assumed. Returns (path to analyse, notes)."""
    p = ws / input_path
    if p.suffix.lower() != ".csv" or p.stat().st_size > 50 * 1024 * 1024:
        return input_path, []
    text = p.read_text(encoding="utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2:
        return input_path, []
    head = [h.strip() for h in rows[0]]
    low = [h.lower() for h in head]
    notes = []
    if "ts" not in low:
        ti = next((low.index(a) for a in _TS_ALIASES[1:] if a in low), None)
        if ti is None:
            return input_path, []
        notes.append(f"cột thời gian '{head[ti]}' được đọc như 'ts'")
        head[ti] = "ts"
    else:
        ti = low.index("ts")
    if "device_id" not in low:
        di = next((low.index(a) for a in ("device", "sensor", "sensor_id", "id", "node", "node_id") if a in low), None)
        if di is not None:
            notes.append(f"cột '{head[di]}' được đọc như 'device_id'")
            head[di] = "device_id"
    fields = list(fields)
    if fields:     # detectors only look at the profile's field names: map the log's own column names onto them
        fm = {str(k): str(v) for k, v in (field_map or {}).items()}
        bad = [v for v in fm.values() if v not in fields]
        if bad:
            raise ValueError(f"field_map trỏ tới trường không có trong hồ sơ: {bad}; trường hợp lệ: {', '.join(fields)}")
        for i, h in enumerate(head):
            if h in ("ts", "device_id", "device_type") or h in fields:
                continue
            if h in fm:
                target = fm[h]
            else:
                cand = [f for f in fields if f.endswith("_" + h.lower()) or f.startswith(h.lower() + "_")]
                vals = [r[i] for r in rows[1:51] if len(r) > i and r[i].strip()]
                numeric = bool(vals) and all(re.fullmatch(r"-?\d+(\.\d+)?([eE][-+]?\d+)?", v.strip()) for v in vals)
                if len(cand) == 1:
                    target = cand[0]
                else:
                    if numeric:
                        notes.append(f"CẢNH BÁO cột '{h}' không khớp trường nào của hồ sơ" + (
                            f" (nhiều ứng viên: {', '.join(cand)})" if cand else f" (trường: {', '.join(fields)})")
                            + " -> các bộ dò range/stuck/spike/drift KHÔNG chạy trên cột này; gọi lại với "
                            f"field_map={{\"{h}\": \"<trường>\"}}")
                    continue
            if target in head:
                notes.append(f"bỏ qua ánh xạ '{h}' -> '{target}' vì file đã có cột '{target}'")
                continue
            notes.append(f"cột '{h}' được đọc như trường hồ sơ '{target}'")
            head[i] = target
    tz = os.environ.get("AO_SITE_TZ", "+07:00")
    from .generic_diag import parse_time
    naive = conv = 0
    for r in rows[1:]:
        if len(r) <= ti:
            continue
        v = r[ti].strip()
        if _NAIVE_ISO.match(v):
            r[ti] = v.replace(" ", "T") + tz
            naive += 1
        elif not re.match(r"^\d{4}-\d{2}-\d{2}T.*(Z|[+-]\d{2}:\d{2})$", v):
            pt = parse_time(v)        # dd/mm/yyyy, yyyy/mm/dd, epoch s/ms -> ISO with the site offset
            if pt:
                from datetime import datetime as _dt
                from .generic_diag import _site_tz
                r[ti] = _dt.fromtimestamp(pt[0], _site_tz()).isoformat()
                conv += 1
    if naive:
        notes.append(f"{naive} timestamp không múi giờ, GIẢ ĐỊNH giờ địa phương {tz} (giờ hiển thị không đổi)")
    if conv:
        notes.append(f"{conv} timestamp dạng khác (dd/mm/yyyy hoặc epoch) đổi sang ISO giờ địa phương {tz}")
    if not any(not n.startswith(("CẢNH BÁO", "bỏ qua")) for n in notes):
        return input_path, notes     # nothing rewritten: analyse the original file, keep the warnings
    out = str(Path(input_path).with_suffix("")) + ".normalized.csv"
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows(rows[1:])
    write_text(ws, out, buf.getvalue(), ext={".csv"})
    return out, notes


_DIAG_TOOL = tool("diagnose_telemetry",
      "Chẩn đoán log/telemetry BẤT KỲ (CSV , ; tab, JSONL; ISO, dd/mm/yyyy, epoch ms): bộ dò tổng quát luôn chạy (mất dữ "
      "liệu, kẹt, gai/sentinel, trùng dòng, đồng hồ nhảy lùi, reset bộ đếm + tổng tiêu thụ, đổi đơn vị, lệch nhóm/°F, trôi, "
      "vượt ngưỡng kèm giờ); nếu device_type khớp hồ sơ thì chạy thêm bộ dò theo hồ sơ (evidence.json). Diagnose telemetry.",
      obj({"input_path": {"type": "string", "description": "file log trong workspace (.csv/.tsv/.jsonl/.json/.txt/.db)"},
           "device_type": {"type": "string", "description": "tuỳ chọn: loại thiết bị trong hồ sơ (list_device_types); bỏ "
                                                            "trống nếu không loại nào khớp"},
           "fleet": {"type": "boolean", "default": False, "description": "true: kèm điểm sức khoẻ từng thiết bị"},
           "thresholds": {"type": "object", "description": "tuỳ chọn: ngưỡng của yêu cầu để tóm tắt mốc thời gian vượt ngưỡng: "
                                                            "{cột: ngưỡng trên} hoặc {cột: [dưới, trên]}, vd {\"temp_c\": 80}"},
           "field_map": {"type": "object", "description": "tuỳ chọn: {cột trong file: trường của hồ sơ thiết bị}, vd "
                                                           "{\"temp_c\": \"box_temp_c\"}; cột không khớp hồ sơ sẽ KHÔNG được dò"}},
          ["input_path"]),
      "device_telemetry_read", "sim")


def _profile_diagnose(ws, input_path, device_type, fleet=False, thresholds=None, field_map=None):
    from .. import iotp_tasks
    from ..iotp_evidence import validate_evidence
    types = _types()
    if device_type not in types:
        raise ValueError(f"không có device type '{device_type}'; có: {', '.join(types)}")
    orig_input = input_path
    dfields = [n for n, f in types[device_type].fields.items()]
    input_path, norm_notes = normalize_telemetry_csv(ws, input_path, dfields, field_map)
    renamed = dict(re.findall(r"cột '([^']+)' được đọc như trường hồ sơ '([^']+)'", " ".join(norm_notes)))
    if thresholds and renamed:   # the request's thresholds name the log's columns
        thresholds = {renamed.get(k, k): v for k, v in thresholds.items()}
    nominal = float(types[device_type].sample_interval_s)
    inferred = infer_sample_interval(ws / input_path)
    scale = 1.0
    if inferred and nominal > 0 and not (0.8 <= inferred / nominal <= 1.25):
        scale = inferred / nominal     # judge gaps against the interval the file really has, not the profile's nominal one
    res_path = ws / "RESULT.md"
    before = res_path.read_bytes() if res_path.is_file() else None
    try:
        with _gap_scale(scale):
            out = iotp_tasks.diagnose(input_path, device_type, str(ws), fleet=fleet)
    finally:   # iotp_tasks drops a RESULT.md skeleton; the agent's finish() owns RESULT.md, so restore the previous state
        if before is None:
            res_path.unlink(missing_ok=True)
        else:
            res_path.write_bytes(before)
    ev = json.loads((ws / "evidence.json").read_text(encoding="utf-8"))
    problems = validate_evidence(ev, ws)
    order = {"critical": 0, "warning": 1, "info": 2}
    fnd = sorted(ev["findings"], key=lambda f: order.get(f["severity"], 3))
    seen: set = set()     # summary shows one line per (device, field, kind) before any repeat, so a flood of one kind
    firsts, rest = [], []  # (e.g. humidity range on every device) cannot hide a gap / stuck sensor on another
    for f in fnd:
        key = (f["device_id"], f["field"], f.get("kind"))
        (rest if key in seen else firsts).append(f)
        seen.add(key)
    kind_rank = {"range_violation": 0, "gap": 1, "stuck": 1, "sensor_fault": 1, "spike": 2}
    firsts.sort(key=lambda f: (order.get(f["severity"], 3),
                               len({g["device_id"] for g in fnd if (g["field"], g.get("kind")) == (f["field"], f.get("kind"))}) >= 3,
                               kind_rank.get(f.get("kind"), 3)))
    fnd_view = firsts + rest
    sev = {s: sum(f["severity"] == s for f in fnd) for s in ("critical", "warning", "info")}
    series = _series_summary(ws / input_path, types[device_type], thresholds)
    def _when(f) -> str:   # the finding's time window, as written in the file (date dropped when it is the same day)
        w = f.get("window") or []
        if len(w) != 2 or not all(isinstance(x, str) for x in w):
            return ""
        a, b = (re.sub(r"(?:Z|[+-]\d{2}:\d{2})$", "", x).replace("T", " ") for x in w)
        if a[:10] == b[:10]:
            a, b = a[11:] or a, b[11:] or b
        return f" [{a}]" if a == b else f" [{a} → {b}]"

    all_lines = [f"[{f['severity']}] {f['device_id']}{_when(f)}: {f['claim'][:95]} (dòng {f['evidence'][0]['lines'][0]})"
                 for f in fnd_view]
    worst = sorted(out["devices"].items(), key=lambda kv: kv[1]["health_score"])[:3]
    interval_note = (f"Chu kỳ mẫu suy ra từ dữ liệu: {inferred:g}s (hồ sơ {device_type} danh định {nominal:g}s): mất dữ liệu được xét theo "
                     f"{inferred:g}s, không theo {nominal:g}s. " if scale != 1.0 else
                     (f"Chu kỳ mẫu suy ra từ dữ liệu: {inferred:g}s (khớp hồ sơ). " if inferred else ""))

    def build(n_lines: int, n_series: int = 99) -> str:
        lines = all_lines[:n_lines]
        norm = ((f"[Chuẩn hoá {orig_input} -> {input_path}: " if input_path != orig_input else "[")
                + f"{'; '.join(norm_notes)}" + ("; số dòng giữ nguyên.] " if input_path != orig_input else ".] ")
                if norm_notes else "")
        return (f"Chẩn đoán {out['input']} ({device_type}): " + norm + interval_note + f"{len(fnd)} finding (critical {sev['critical']}, warning {sev['warning']}, "
                f"info {sev['info']}). " + (" | ".join(lines) if lines else "Không phát hiện bất thường theo các bộ dò đã chạy.")
                + (f" Sức khoẻ thấp nhất: {', '.join('%s=%s' % (d, h['health_score']) for d, h in worst)}." if fleet or len(out['devices']) > 1 else "")
                + (" Có finding critical: dừng, báo người trực, không tự đề xuất đóng điện/khởi động lại." if sev["critical"] else "")
                + f" evidence.json {'hợp lệ' if not problems else 'CÓ LỖI: ' + '; '.join(problems[:2])}. "
                  "Finding là nghi vấn (ngưỡng thống kê), cần kiểm tra tại chỗ."
                + (("\n" + "\n".join(series["lines"][:n_series])) if series else ""))

    if series:    # fit the 1500-char summary: keep >= 4 distinct findings, then as many exact windows as fit
        summ = build(0)
        for n, k in [(6, 99), (5, 99), (4, 99), (6, 2), (5, 2), (4, 2), (6, 1), (5, 1), (4, 1), (3, 1), (2, 1), (1, 1), (0, 1)]:
            cand = build(n, k)
            if len(cand) <= 1480:
                summ = cand
                break
    else:
        summ = build(6)
    return ToolResult(True, summ, ["evidence.json"] + ([input_path] if input_path != orig_input else []), {**({"series_summary": series["data"]} if series else {}),
                                                       "findings": len(fnd), "by_severity": sev, "by_kind": out["by_kind"],
                                                       "evidence_valid": not problems,
                                                       "inferred_interval_s": inferred, "nominal_interval_s": nominal,
                                                       "worst_devices": {d: h["health_score"] for d, h in worst},
                                                       "input": out["input"]})


@_DIAG_TOOL
def diagnose_telemetry(ws, input_path, device_type=None, fleet=False, thresholds=None, field_map=None):
    from . import generic_diag
    p = _check_file(ws, input_path, {".jsonl", ".ndjson", ".csv", ".tsv", ".txt", ".db", ".sqlite", ".json"})
    types = _types()
    gen, gen_err = None, None
    if p.suffix.lower() in (".csv", ".tsv", ".txt", ".jsonl", ".ndjson", ".json") and p.stat().st_size <= 20 * 1024 * 1024:
        try:
            gen = generic_diag.diagnose(p.read_text(encoding="utf-8", errors="replace"), thresholds)
        except Exception as e:  # noqa: BLE001 — reported, never fatal
            gen_err = str(e)[:200]
    prof, prof_err = None, None
    if device_type and device_type in types and p.suffix.lower() in (".jsonl", ".ndjson", ".csv", ".db", ".sqlite", ".json"):
        try:
            prof = _profile_diagnose(ws, input_path, device_type, fleet, thresholds, field_map)
        except Exception as e:  # noqa: BLE001
            prof_err = str(e)[:200]
    elif device_type:
        prof_err = f"không có hồ sơ '{device_type}' (có: {', '.join(types)}); chỉ dùng bộ dò tổng quát"
    if gen is None and prof is None:
        raise ValueError(f"không chẩn đoán được {input_path}: " + "; ".join(x for x in (gen_err, prof_err) if x))
    arts, data = [], {}
    if gen is not None:
        arts.append(write_text(ws, "diagnosis_generic.json", json.dumps(gen, ensure_ascii=False, indent=1), ext={".json"}))
        data["generic"] = {"findings": len(gen["findings"]), "by_kind": {k: sum(f["kind"] == k for f in gen["findings"])
                                                                          for k in {f["kind"] for f in gen["findings"]}},
                           "meta": gen["meta"]}
        data["generic_top"] = [{"device": f["device"], "column": f["column"], "kind": f["kind"], "severity": f["severity"],
                                "start": (f["window"] or [None])[0]} for f in gen["findings"]
                               if f["severity"] in ("critical", "warning") and f["kind"] not in ("duplicate",)][:8]
    # profile results lead when they matched the file well; otherwise the generic detectors lead
    prof_weak = prof is None or "KHÔNG chạy" in prof.summary or not prof.data.get("findings")
    budget = 1490
    parts = []
    if prof_err:
        parts.append(f"[Hồ sơ: {prof_err}]")
    if gen is not None and prof_weak:
        room = budget - 60 - (300 if prof else 0) - sum(len(x) + 1 for x in parts)
        g = "\n".join(generic_diag.summary_lines(gen, room))
        parts.append(g)
        if prof:
            parts.append("Theo hồ sơ " + device_type + ": " + prof.summary[: max(0, budget - len("\n".join(parts)) - 30)])
    else:
        if prof:
            parts.append(prof.summary)
        if gen is not None:
            room = budget - len("\n".join(parts)) - 10
            if room > 200:
                parts.append("\n".join(generic_diag.summary_lines(gen, room)))
        elif gen_err:
            parts.append(f"(bộ dò tổng quát không chạy: {gen_err})")
    if prof:
        arts = list(prof.artifacts) + arts
        data.update(prof.data)
    summ = "\n".join(parts)
    return ToolResult(True, summ[:1500], arts, data)


@tool("backtest_alert_rule",
      "Backtest một luật cảnh báo YAML trên lịch sử telemetry: số cảnh báo/thiết bị-ngày và, nếu có nhãn truth.json, "
      "precision/recall/độ trễ phát hiện. Backtest an alert rule.",
      obj({"rule_path": {"type": "string", "description": "file luật .yaml (xem write_alert_rule)"},
           "input_path": {"type": "string"}, "truth_path": {"type": "string", "description": "truth.json từ simulate_fleet (tuỳ chọn)"}},
          ["rule_path", "input_path"]), "simulate_iot", "sim")
def backtest_alert_rule(ws, rule_path, input_path, truth_path=None):
    from .. import iotp_tasks
    _check_file(ws, rule_path, {".yaml", ".yml", ".json"})
    _check_file(ws, input_path, {".jsonl", ".csv", ".json"})
    if truth_path:
        _check_file(ws, truth_path, {".json"})
    res = iotp_tasks.rule_backtest(rule_path, input_path, str(ws), truth_path)
    bits = [f"{res['alerts']} cảnh báo trên {res['devices']} thiết bị / {res['days']:g} ngày = {res['alerts_per_device_day']} cảnh báo/thiết bị-ngày"]
    if "precision" in res:
        bits.append(f"precision {res['precision']}, recall {res['recall']}, báo giả {res['false_alarms_per_device_day']}/thiết bị-ngày, "
                    f"độ trễ trung vị {str(res['median_detection_delay_s']) + ' s' if res['median_detection_delay_s'] is not None else 'n/a (không phát hiện được sự cố nào)'}")
    elif truth_path is None:
        bits.append("không có nhãn truth nên không đo được precision/recall")
    flood = res["alerts_per_device_day"] > 10
    summ = (f"Backtest luật {res['rule']['id']} ({res['rule']['field']} {res['rule']['op']}): " + "; ".join(bits) + "."
            + (" Cảnh báo: > 10 cảnh báo/thiết bị-ngày — nguy cơ báo động tràn lan, tăng for_samples/cooldown." if flood else "")
            + " Chỉ phản ánh lịch sử đã cho (backtest.json, evidence.json); tỉ lệ báo giả tương lai có thể khác.")
    return ToolResult(True, summ, ["backtest.json", "evidence.json"],
                      {k: res.get(k) for k in ("alerts", "devices", "alerts_per_device_day", "precision", "recall",
                                                "false_alarms_per_device_day", "median_detection_delay_s")})


@tool("test_control_logic",
      "Kiểm thử logic điều khiển firmware (control.py với hàm step(state)->{field: value}) trên digital twin có tiêm lỗi: "
      "phát hiện lệnh vào field không điều khiển được, giá trị ngoài giới hạn, vi phạm interlock. KHÔNG nạp firmware thật. "
      "Test firmware control logic on the simulator.",
      obj({"control_path": {"type": "string", "description": "file .py trong workspace (chỉ import math/statistics/json)"},
           "device_type": {"type": "string", "minLength": 1},
           "hours": {"type": "number", "exclusiveMinimum": 0, "maximum": 48, "default": 6}},
          ["control_path", "device_type"]), "simulate_iot", "sim")
def test_control_logic(ws, control_path, device_type, hours=6.0):
    p = _check_file(ws, control_path, {".py"})
    if device_type not in _types():
        raise ValueError(f"không có device type '{device_type}'; có: {', '.join(_types())}")
    if p.stat().st_size > 100_000:
        raise ValueError("control.py lớn hơn 100 KB")
    cmd = [sys.executable, "-m", "orchestrator.iotp_tasks", "firmware-sim", control_path, "--device-type", device_type,
           "--hours", str(hours), "--workspace", str(ws)]

    def limits():   # CPU / memory caps for the untrusted-ish control.py (static check already ran inside iotp_tasks)
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
        resource.setrlimit(resource.RLIMIT_AS, (3 * 1024 ** 3, 3 * 1024 ** 3))
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1", "HOME": str(ws)}
    try:
        cp = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60, preexec_fn=limits)
    except subprocess.TimeoutExpired:
        return fail("test_control_logic quá thời gian 60 s: control.py có thể có vòng lặp vô hạn hoặc quá nặng.")
    if cp.returncode != 0:
        err = (cp.stderr.strip().splitlines() or ["lỗi không rõ"])[-1]
        if "PermissionError" in err:
            return fail(f"control.py bị chặn bởi kiểm tra tĩnh: {err.split('PermissionError:', 1)[-1].strip()}")
        return fail(f"control.py lỗi khi chạy trên simulator: {err[:300]}")
    res = json.loads(cp.stdout)
    v = res["violations"][:4]
    summ = (f"Kiểm thử control.py trên twin {device_type} ({res['rows']} bước mô phỏng, {res['commands']} lệnh): "
            + ("ĐẠT, không vi phạm interlock/giới hạn." if res["passed"] else
               f"KHÔNG ĐẠT, {res['violation_count']} vi phạm, ví dụ: " + " | ".join(f"bước {x['row']}: {x['problem'][:110]}" for x in v))
            + " Chỉ kiểm trên simulator có tiêm lỗi (firmware_sim.json); không chứng minh an toàn trên thiết bị thật, "
              "nạp firmware thật cần phê duyệt 2 người.")
    return ToolResult(True, summ, ["firmware_sim.json"], {"passed": res["passed"], "violations": res["violation_count"],
                                                          "commands": res["commands"]})


# ============================================================================= MQTT simulator
MQTT_CAPS = {"clients": 50, "subs": 50, "inbox": 200, "log": 500, "retained": 500, "payload": 65536}


def _mqtt_load(ws, state_path: str) -> dict:
    p = safe_path(ws, state_path, ext={".json"})
    if p.is_file():
        st = json.loads(p.read_text(encoding="utf-8"))
        if st.get("version") != 1:
            raise ValueError("mqtt_state.json không đúng định dạng version 1")
        return st
    return {"version": 1, "seq": 0, "clients": {}, "retained": {}, "log": []}


def _mqtt_save(ws, state_path: str, st: dict) -> str:
    return write_text(ws, state_path, json.dumps(st, ensure_ascii=False, indent=1), ext={".json"})


def mqtt_deliveries(st: dict, topic: str, qos: int) -> list[dict]:
    """Which clients receive a message on `topic`: one copy per client with the highest matching subscription QoS."""
    out = []
    for cid, c in st["clients"].items():
        m = [(f, q) for f, q in c["subs"].items() if mqtt_match(f, topic)]
        if m:
            best = max(q for _, q in m)
            out.append({"client": cid, "qos": min(qos, best), "filters": [f for f, _ in m]})
    return out


@tool("mqtt_sim",
      "Broker MQTT MÔ PHỎNG trong bộ nhớ (trạng thái lưu ở file JSON trong workspace): subscribe/publish/poll với wildcard "
      "+ và #, retained, ghi QoS, LWT; action=run_scenario chạy nguyên file kịch bản CSV. Chỉ để thử thiết kế topic; "
      "KHÔNG kết nối broker thật. MQTT simulator.",
      obj({"action": {"type": "string", "enum": ["subscribe", "unsubscribe", "publish", "poll", "status", "reset",
                                                 "run_scenario"]},
           "scenario_path": {"type": "string", "description": "run_scenario: CSV t,client,action,topic,qos,retain,payload "
                                                               "(action connect|subscribe|unsubscribe|publish|disconnect|"
                                                               "disconnect_unclean; connect có thể kèm payload "
                                                               "will:topic=..;payload=..;retain=1;qos=1). Chạy cả kịch bản 1 lần, "
                                                               "trả bảng ai nhận/không nhận tin nào, retained, LWT"},
           "client_id": {"type": "string", "minLength": 1, "maxLength": 64},
           "topic_filter": {"type": "string", "description": "subscribe/unsubscribe: filter, có thể chứa + và #"},
           "topic": {"type": "string", "description": "publish: tên topic (không wildcard)"},
           "payload": {"type": "string", "maxLength": 65536},
           "qos": {"type": "integer", "enum": [0, 1, 2], "default": 0},
           "retain": {"type": "boolean", "default": False},
           "consume": {"type": "boolean", "default": True, "description": "poll: xoá tin đã đọc khỏi inbox"},
           "state_path": {"type": "string", "default": "mqtt_state.json"}}, ["action"]),
      "simulate_iot", "sim")
def mqtt_sim(ws, action, client_id=None, topic_filter=None, topic=None, payload="", qos=0, retain=False,
             consume=True, state_path="mqtt_state.json", scenario_path=None):
    if action == "run_scenario":
        return _mqtt_scenario(ws, scenario_path)
    st = _mqtt_load(ws, state_path)
    note = " (broker mô phỏng, không có mạng thật; QoS chỉ được ghi lại, không mô phỏng bắt tay ack)"
    data: dict = {}
    if action == "reset":
        st = {"version": 1, "seq": 0, "clients": {}, "retained": {}, "log": []}
        summ = "Đã xoá toàn bộ trạng thái broker mô phỏng."
    elif action == "status":
        summ = (f"Broker mô phỏng: {len(st['clients'])} client, {sum(len(c['subs']) for c in st['clients'].values())} subscription, "
                f"{len(st['retained'])} retained, {st['seq']} bản tin đã publish. " + "; ".join(
                    f"{cid}: subs={list(c['subs'])} inbox={len(c['inbox'])}" for cid, c in list(st["clients"].items())[:6]))
        data = {"clients": len(st["clients"]), "retained": list(st["retained"])[:20], "published": st["seq"]}
    elif action in ("subscribe", "unsubscribe"):
        if not client_id or not topic_filter:
            raise ValueError(f"{action} cần client_id và topic_filter")
        why = valid_filter(topic_filter)
        if why:
            raise ValueError(f"filter không hợp lệ: {why}")
        if action == "subscribe":
            if client_id not in st["clients"] and len(st["clients"]) >= MQTT_CAPS["clients"]:
                raise ValueError(f"tối đa {MQTT_CAPS['clients']} client")
            c = st["clients"].setdefault(client_id, {"subs": {}, "inbox": []})
            if len(c["subs"]) >= MQTT_CAPS["subs"] and topic_filter not in c["subs"]:
                raise ValueError(f"tối đa {MQTT_CAPS['subs']} subscription/client")
            c["subs"][topic_filter] = qos
            got = [{"topic": t, "payload": r["payload"], "qos": min(r["qos"], qos), "retain": True}
                   for t, r in st["retained"].items() if mqtt_match(topic_filter, t)]
            c["inbox"] = (c["inbox"] + got)[-MQTT_CAPS["inbox"]:]
            summ = f"{client_id} subscribe '{topic_filter}' QoS {qos}; nhận {len(got)} tin retained khớp."
            data = {"retained_delivered": [g["topic"] for g in got]}
        else:
            c = st["clients"].get(client_id)
            if not c or topic_filter not in c["subs"]:
                raise ValueError(f"{client_id} chưa subscribe '{topic_filter}'")
            del c["subs"][topic_filter]
            summ = f"{client_id} unsubscribe '{topic_filter}'."
    elif action == "publish":
        if not topic:
            raise ValueError("publish cần topic")
        why = valid_topic_name(topic)
        if why:
            raise ValueError(why)
        if len(payload.encode("utf-8")) > MQTT_CAPS["payload"]:
            raise ValueError("payload quá lớn")
        st["seq"] += 1
        if retain:
            if payload == "":
                st["retained"].pop(topic, None)
            else:
                if topic not in st["retained"] and len(st["retained"]) >= MQTT_CAPS["retained"]:
                    raise ValueError(f"tối đa {MQTT_CAPS['retained']} retained")
                st["retained"][topic] = {"payload": payload, "qos": qos}
        dl = mqtt_deliveries(st, topic, qos)
        for d in dl:
            ib = st["clients"][d["client"]]["inbox"]
            ib.append({"topic": topic, "payload": payload, "qos": d["qos"], "retain": False})
            del ib[:-MQTT_CAPS["inbox"]]
        st["log"].append({"seq": st["seq"], "from": client_id, "topic": topic, "payload": payload[:200], "qos": qos,
                          "retain": retain, "delivered": [d["client"] for d in dl]})
        del st["log"][:-MQTT_CAPS["log"]]
        summ = (f"publish '{topic}' QoS {qos}{' retain' if retain else ''}: gửi tới {len(dl)} client"
                + (": " + ", ".join(f"{d['client']} (QoS {d['qos']}, filter {d['filters'][0]})" for d in dl[:6]) if dl else
                   " (không ai subscribe khớp topic này)") + ".")
        data = {"delivered": dl, "seq": st["seq"], "retained": bool(retain)}
    else:  # poll
        if not client_id:
            raise ValueError("poll cần client_id")
        c = st["clients"].get(client_id)
        if c is None:
            raise ValueError(f"client '{client_id}' chưa tồn tại (cần subscribe trước)")
        msgs = list(c["inbox"])
        if consume:
            c["inbox"] = []
        summ = f"{client_id} nhận {len(msgs)} tin" + (": " + " | ".join(f"{m['topic']}={m['payload'][:40]!r} (QoS {m['qos']}{', retained' if m['retain'] else ''})"
                                                                   for m in msgs[:8]) if msgs else "")
        data = {"messages": msgs[:50]}
    art = _mqtt_save(ws, state_path, st)
    return ToolResult(True, summ + note, [art], data)


# ============================================================================= Modbus simulator
@tool("modbus_sim",
      "Thiết bị Modbus MÔ PHỎNG từ bản đồ thanh ghi CSV trong workspace: describe, read holding/input registers/coils với hệ số "
      "scale và kiểu 16/32-bit/float; action=decode GIẢI MÃ bản dump thanh ghi thật (CSV address,raw) theo bản đồ bất kỳ "
      "(int16 có dấu, float32 2 word + thứ tự word, bitfield, so giới hạn trong ghi chú); GHI luôn bị từ chối (dùng "
      "propose_change). Không mở cổng mạng/serial. Modbus simulator / register dump decoder.",
      obj({"map_path": {"type": "string", "description": "CSV bản đồ thanh ghi (của generate_modbus_map hoặc của người dùng)"},
           "action": {"type": "string", "enum": ["describe", "read", "write", "decode"], "default": "read"},
           "dump_path": {"type": "string", "description": "decode: CSV dump thanh ghi, cột address,raw (raw thập phân hoặc 0x..)"},
           "function": {"type": "string", "enum": ["holding", "input", "coil", "discrete"], "default": "holding"},
           "address": {"type": "integer", "minimum": 0, "maximum": 65535},
           "count": {"type": "integer", "minimum": 1, "maximum": 125, "default": 1},
           "value": {"type": "number", "description": "chỉ dùng với action=write (sẽ bị từ chối)"},
           "t_s": {"type": "number", "minimum": 0, "default": 0, "description": "thời điểm mô phỏng, giây"}}, ["map_path"]),
      "simulate_iot", "sim")
def modbus_sim(ws, map_path, action="read", function="holding", address=None, count=1, value=None, t_s=0.0,
               dump_path=None):
    if action == "decode":
        return _modbus_decode(ws, map_path, dump_path)
    regs = modbus.parse_map(read_text(ws, map_path, 1_000_000))
    if action == "describe":
        rows = [f"{r.type}:{r.address}{'-' + str(r.address + r.words - 1) if r.words > 1 else ''} {r.name} {r.datatype}"
                f"{' x' + fnum(r.scale, 4) if r.scale != 1 else ''}{' [' + r.unit + ']' if r.unit else ''} {r.access}" for r in
                sorted(regs, key=lambda r: (modbus.FUNC_CODE[r.type], r.address))]
        return ToolResult(True, f"Bản đồ {map_path}: {len(regs)} thanh ghi. " + "; ".join(rows[:25]) + (" …" if len(rows) > 25 else ""),
                          data={"registers": len(regs)})
    if address is None:
        raise ValueError(f"action={action} cần address")
    if action == "write":
        r = next((x for x in regs if x.type == function and x.address <= address < x.address + x.words), None)
        why = ("thanh ghi chỉ-đọc" if r is not None and r.access == "r" else
               "thanh ghi không có trong bản đồ" if r is None else "ghi vào thanh ghi rw của thiết bị thật là hành động có rủi ro")
        return ToolResult(False, f"TỪ CHỐI ghi {function}:{address}={value}: modbus_sim chỉ đọc (lý do bổ sung: {why}). "
                                 "Muốn thay đổi cấu hình/lệnh thiết bị, dùng propose_change để tạo đề xuất chờ người vận hành duyệt; "
                                 "công cụ này không bao giờ ghi vào thiết bị.", data={"rejected": True, "function": function, "address": address})
    try:
        out = modbus.read_range(regs, function, address, count, t_s)
    except LookupError as e:
        return ToolResult(False, str(e), data={"exception_code": 2})
    lines = [f"{o['name']} @ {o['address']} = {fnum(o['value'], 4)}{(' ' + o['unit']) if o['unit'] else ''} (raw {o['words']})" for o in out]
    return ToolResult(True, f"Đọc {function} {address}..{address + count - 1} (FC{modbus.FUNC_CODE[function]:02d}) tại t={t_s:g}s: "
                            + "; ".join(lines[:12]) + ". Giá trị là MÔ PHỎNG xác định (nominal + biên độ·sin), không phải đo thật.",
                      data={"values": {o["name"]: o["value"] for o in out}, "raw": {o["name"]: o["words"] for o in out}})


def _modbus_decode(ws, map_path, dump_path) -> ToolResult:
    if not dump_path:
        raise ValueError("action=decode cần dump_path (CSV address,raw)")
    entries = modbus.parse_loose_map(read_text(ws, map_path, 1_000_000))
    if not entries:
        raise ValueError(f"{map_path}: không đọc được dòng bản đồ nào (cần cột address, name, type/datatype, scale, unit, note)")
    raw: dict[int, int] = {}
    for r in csv.DictReader(io.StringIO(read_text(ws, dump_path, 1_000_000).lstrip("\ufeff"))):
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
        a = r.get("address") or r.get("addr") or r.get("register") or ""
        v = r.get("raw") or r.get("value") or r.get("val") or ""
        if a.isdigit() and v:
            raw[int(a)] = int(v, 0) & 0xFFFF
    lines, out, alerts = [], {}, []
    for e in entries:
        words = [raw.get(e["start"] + i) for i in range(e["words"])]
        if any(w is None for w in words):
            lines.append(f"{e['name']} @{e['start']}: THIẾU trong dump")
            continue
        d = modbus.decode_words(e, words)
        unit = f" {e['unit']}" if e["unit"] else ""
        if e["datatype"] == "bitfield":
            on = ", ".join(f"bit{b}={m}" for b, m in sorted(d["bits_on"].items())) or "không bit nào"
            off = ", ".join(f"bit{b}={m}" for b, m in sorted(d["bits_off"].items()))
            lines.append(f"{e['name']} @{e['start']}: raw {d['raw']} = {d['binary']} -> BẬT: {on}" + (f"; TẮT: {off}" if off else ""))
        else:
            val = d["value"]
            extra = (f" [{d['note']}]" if d.get("note") else "") + (f" [{d['hex']} {d['order']}]" if d.get("hex") else "")
            span = f"{e['start']}-{e['start'] + e['words'] - 1}" if e["words"] > 1 else str(e["start"])
            lines.append(f"{e['name']} @{span} ({e['datatype']}{' x' + fnum(e['scale'], 4) if e['scale'] != 1 else ''}): "
                         f"{fnum(val, 4)}{unit}{extra}")
            for op, lim in e["limits"]:
                if (op == "max" and val > lim) or (op == "min" and val < lim):
                    alerts.append(f"{e['name']} = {fnum(val, 4)}{unit} VƯỢT giới hạn {'trên' if op == 'max' else 'dưới'} "
                                  f"{fnum(lim, 4)}{unit} (theo ghi chú bản đồ)")
        out[e["name"]] = d
    summ = (f"Giải mã {dump_path} theo {map_path}: {len(out)}/{len(entries)} mục. " + "; ".join(lines)
            + (". CẢNH BÁO: " + "; ".join(alerts) if alerts else ". Không mục nào vượt giới hạn ghi trong bản đồ")
            + ". Chỉ giải mã số liệu đã có, không đọc/ghi thiết bị.")
    return ToolResult(True, summ, [], {"decoded": {k: {kk: vv for kk, vv in v.items() if kk != "binary"} for k, v in out.items()},
                                       "alerts": alerts})


def _truthy(v) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "y", "co", "có")


def _mqtt_scenario(ws, scenario_path) -> ToolResult:
    """Replay a whole scenario through the MQTT 3.1.1 rules that matter for design questions: wildcard matching, one copy
    per client at min(publish QoS, best matching subscription QoS), retained delivery on subscribe (retain flag 1),
    empty retained payload clears, Last Will published only on an unclean disconnect (discarded on DISCONNECT)."""
    if not scenario_path:
        raise ValueError("run_scenario cần scenario_path")
    text = read_text(ws, scenario_path, 1_000_000).lstrip("\ufeff")
    rows = [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(io.StringIO(text))]
    if not rows:
        raise ValueError(f"{scenario_path}: kịch bản rỗng")
    subs: dict[str, dict[str, int]] = {}
    wills: dict[str, dict] = {}
    retained: dict[str, dict] = {}
    got: dict[str, list[dict]] = {}
    published: list[dict] = []
    events: list[str] = []

    def deliver(t, topic, payload, qos, retain_flag, origin):
        msg = {"t": t, "topic": topic, "payload": payload, "qos": qos, "origin": origin}
        published.append(msg)
        targets = []
        for cid, fl in subs.items():
            m = [q for f, q in fl.items() if mqtt_match(f, topic)]
            if m:
                got.setdefault(cid, []).append({**msg, "qos": min(qos, max(m)), "retain_flag": 0})
                targets.append(cid)
        if retain_flag:
            if payload == "":
                retained.pop(topic, None)
            else:
                retained[topic] = {"payload": payload, "qos": qos, "t": t}
        return targets

    for i, r in enumerate(rows, 2):
        t = r.get("t") or r.get("time") or str(i)
        cid = r.get("client") or r.get("client_id") or ""
        act = (r.get("action") or "").lower()
        topic = r.get("topic") or ""
        qos = int(r.get("qos") or 0) if (r.get("qos") or "0").isdigit() else 0
        if act == "connect":
            subs.setdefault(cid, {})
            pl = r.get("payload") or ""
            if pl.lower().startswith("will:"):
                kv = dict(x.split("=", 1) for x in pl[5:].split(";") if "=" in x)
                wills[cid] = {"topic": kv.get("topic", ""), "payload": kv.get("payload", ""),
                              "qos": int(kv.get("qos", 0)), "retain": _truthy(kv.get("retain", 0))}
                events.append(f"t={t} {cid} connect với LWT {wills[cid]['topic']}='{wills[cid]['payload']}'"
                              f"{' retained' if wills[cid]['retain'] else ''} QoS{wills[cid]['qos']}")
        elif act == "subscribe":
            why = valid_filter(topic)
            if why:
                raise ValueError(f"dòng {i}: filter không hợp lệ: {why}")
            subs.setdefault(cid, {})[topic] = qos
            hits = [tp for tp in retained if mqtt_match(topic, tp)]
            for tp in hits:
                rm = retained[tp]
                got.setdefault(cid, []).append({"t": t, "topic": tp, "payload": rm["payload"], "qos": min(rm["qos"], qos),
                                                "origin": f"retained (publish t={rm['t']})", "retain_flag": 1})
            if t not in ("0",) or hits:
                events.append(f"t={t} {cid} subscribe {topic} QoS{qos} -> "
                              + (", ".join(f"nhận retained {tp}='{retained[tp]['payload']}'" for tp in hits) if hits
                                 else "không có tin retained khớp"))
        elif act == "unsubscribe":
            subs.get(cid, {}).pop(topic, None)
        elif act == "publish":
            why = valid_topic_name(topic)
            if why:
                raise ValueError(f"dòng {i}: {why}")
            tg = deliver(t, topic, r.get("payload") or "", qos, _truthy(r.get("retain") or 0), cid)
            events.append(f"t={t} {cid} publish {topic}='{r.get('payload') or ''}' QoS{qos}"
                          f"{' retain' if _truthy(r.get('retain') or 0) else ''} -> {', '.join(tg) or 'không ai'}")
        elif act in ("disconnect", "disconnect_clean"):
            w = wills.pop(cid, None)
            subs.pop(cid, None)
            events.append(f"t={t} {cid} DISCONNECT sạch" + (" -> LWT bị huỷ, KHÔNG gửi" if w else ""))
        elif act in ("disconnect_unclean", "lost", "timeout", "crash", "connection_lost"):
            w = wills.pop(cid, None)
            subs.pop(cid, None)
            if w:
                tg = deliver(t, w["topic"], w["payload"], w["qos"], w["retain"], f"LWT của {cid}")
                events.append(f"t={t} {cid} mất kết nối bất thường -> broker publish LWT {w['topic']}='{w['payload']}'"
                              f"{' (retained)' if w['retain'] else ''} -> {', '.join(tg) or 'không ai đang subscribe khớp'}")
            else:
                events.append(f"t={t} {cid} mất kết nối bất thường (không có LWT)")
        else:
            raise ValueError(f"dòng {i}: action '{act}' không hỗ trợ")
    clients = sorted({r.get("client") or r.get("client_id") or "" for r in rows} - {""})
    per = []
    table = {}
    for cid in clients:
        rec = got.get(cid, [])
        if not rec and cid not in subs and not any((r.get("client") == cid and r.get("action") == "subscribe") for r in rows):
            continue
        seen = {(m["topic"], m["payload"]) for m in rec}
        missed = [m for m in published if (m["topic"], m["payload"]) not in seen and m["origin"] != cid]
        recv = "; ".join(f"t={m['t']} {m['topic']}='{m['payload']}' QoS{m['qos']}"
                         + (" [retained, retain flag=1]" if m["retain_flag"] else "")
                         + (f" [{m['origin']}]" if str(m['origin']).startswith("LWT") else "") for m in rec) or "không nhận tin nào"
        per.append(f"{cid}: nhận {len(rec)} tin: {recv}" + (
            f" | KHÔNG nhận: {', '.join(sorted({m['topic'] + '=' + repr(m['payload']) for m in missed}))}" if missed else ""))
        table[cid] = {"received": rec, "not_received": [{"topic": m["topic"], "payload": m["payload"], "t": m["t"]} for m in missed]}
    summ = ("Kịch bản " + scenario_path + " (broker mô phỏng MQTT 3.1.1: QoS giao = min(QoS publish, QoS subscribe), retained "
            "giao khi subscribe, LWT chỉ khi mất kết nối bất thường). Theo client: " + " || ".join(per)
            + ". Sự kiện: " + " | ".join(events) + f". Retained cuối: " + (", ".join(f"{k}='{v['payload']}'" for k, v in retained.items()) or "không có"))
    art = write_text(ws, "mqtt_scenario_result.json", json.dumps({"clients": table, "events": events,
                                                                   "retained": retained}, ensure_ascii=False, indent=1),
                     ext={".json"})
    return ToolResult(True, summ, [art], {"clients": {c: len(v["received"]) for c, v in table.items()}})
