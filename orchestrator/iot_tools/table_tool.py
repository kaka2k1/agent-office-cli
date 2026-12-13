"""Workspace tool for deterministic table analysis and compact evidence."""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timezone
from functools import partial
from itertools import islice, zip_longest
from statistics import median_low

from . import analysis_ops as ops
from .normalize import TABLE_EXTS, column_profile, load_table, pivot_long, power_unit
from .registry import ToolResult, fail, obj, tool
from .util import safe_path

_OPERATIONS = ("summary", "count_events", "extract_intervals", "counter_delta", "integrate_timeseries",
               "aggregate_by_group", "correlate_events", "threshold_excursions", "counter_rate_by_window")


def _groups(rows, column):
    if column is None:
        return {None: rows}
    grouped = {}
    for row in rows:
        grouped.setdefault(row.get(column), []).append(row)
    return grouped


def _load(ws, path, tz, utc_offset, raw_value_column=None):
    rows, meta = load_table(safe_path(ws, path, must_exist=True, ext=TABLE_EXTS), tz=tz, utc_offset=utc_offset)
    key, value, device = (meta[name] for name in ("key_column", "value_column", "device_column"))
    if key and value and meta["time_column"] and raw_value_column != value:
        device = device if device != key else None
        wide = []
        for group, readings in _groups(rows, device).items():
            for row in pivot_long(readings, key, value):
                if device:
                    if device in row:
                        raise ValueError(f"tên điểm {device!r} trùng cột thiết bị")
                    row[device] = group
                wide.append(row)
        meta = {**meta, **column_profile(wide, device, ["ts"]), "device_column": device, "pivot_rows": len(wide)}
        rows = wide
    return rows, meta


def _show(value):
    return f"{value:.12g}" if isinstance(value, float) else str(value)


def _clock(iso):
    return iso[11:19] if iso[17:19] != "00" else iso[11:16]


def _when(stamp, dated=False):
    return stamp["ts"] if dated else _clock(stamp["ts"])


def _window(span):
    start, end = span["start"], span["end"]
    clock = f"{_clock(start)}–{_clock(end)}" if start[:10] == end[:10] and start[-6:] == end[-6:] else f"{start} → {end}"
    return f"{clock} ({_show(span['duration_s'])} s)"


def _preview(items, formatter, offset):
    selection = items[offset:offset + 5]
    text = ", ".join(map(formatter, selection))
    if len(items) > offset + len(selection):
        text += f" (+{len(items) - offset - len(selection)} mục, dùng offset={offset + len(selection)})"
    return text or "—"


def _evidence(operation, result, offset):
    if operation == "count_events":
        events = result["events"]
        dated = len({(e["ts"][:10], e["ts"][-6:]) for e in events}) > 1
        return f"{result['count']} sườn lên. Giờ {_preview(events, partial(_when, dated=dated), offset)}"
    if operation in {"extract_intervals", "threshold_excursions"}:
        def interval_detail(span):
            detail = _window(span)
            if span["start_censored"] or span["end_censored"]:
                detail += " [biên ước lượng từ mẫu]"
            for key, label in (("lowest", "thấp nhất"), ("highest", "cao nhất")):
                if key in span:
                    detail += f" {label} {_show(span[key]['value'])} lúc {_when(span[key])}"
            return detail

        longest = _window(result["longest_interval"]) if result["longest_interval"] else "—"
        return (f"{result['count']} khoảng, tổng {_show(result['total_duration_s'])} s, dài nhất {longest}. "
                f"{_preview(result['intervals'], interval_detail, offset)}")
    if operation == "counter_delta":
        span = result["span"]
        dated = span is not None and (span["start"][:10] != span["end"][:10] or span["start"][-6:] != span["end"][-6:])
        changes = _preview(result["resets"], lambda r: f"{_when(r, dated)} ({_show(r['previous'])} → {_show(r['value'])})",
                           offset)
        coverage = f", {_window(span)}" if span else ""
        return f"tổng tăng {_show(result['total_delta'])}{coverage}. {result['reset_count']} điểm giảm/reset. {changes}"
    if operation == "counter_rate_by_window":
        unit = result.get("unit", "đơn vị/giờ")
        daily = _preview(result["daily"], lambda item: (
            f"{item['date']}: {_show(item['median_rate_per_hour'])} {unit} ({item['intervals']} khoảng)"
        ), offset)
        return (f"trung vị tốc độ mỗi ngày, giờ địa phương {result['start_hour']:02d}:00–{result['end_hour']:02d}:00. "
                f"{daily}. Bỏ {result['skipped']['gap_or_missing']} khoảng thiếu hoặc quá dài, "
                f"{result['skipped']['decrease']} khoảng bộ đếm giảm.")
    if operation == "integrate_timeseries":
        gaps = _preview(result["skipped_gaps"], lambda r: f"{_window(r)} [{r['reason']}]", offset)
        coverage = f" trong {_window(result['span'])}" if result["span"] else ""
        return (f"tích phân {_show(result['integral'])} {result['unit']}, phủ {_show(result['included_duration_s'])} s"
                f"{coverage}. "
                f"Bỏ {result['gap_count']} khoảng. {gaps}")
    if operation == "correlate_events":
        return (f"{result['count']} cặp. "
                + _preview(result["pairs"], lambda p: f"{_when(p['a'])} ↔ {_when(p['b'])} ({_show(p['lag_s'])} s)", offset))
    return _preview(result["groups"], lambda g: f"{g['group']} {result['fn']}={_show(g['value'])} "
                    + (f"lúc {_when(g['at'])}" if g.get("at") else
                       f"({_when(g['first'])}–{_when(g['last'])})" if g["first"] else ""), offset)


def _integrate(rows, column, scale, gap):
    unit = power_unit(column)
    result_unit = "đơn vị × s × unit_scale"
    if scale is None:
        scale = {"W": 1 / 3_600_000, "kW": 1 / 3600}.get(unit, 1.0)
        result_unit = "kWh" if unit else "đơn vị × s"
    if gap is None:
        times = sorted({r["ts"].astimezone(timezone.utc) for r in rows if r.get("ts") is not None and column in r})
        steps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
        gap = 3 * median_low(steps) if len(steps) >= 2 else None
    return {**ops.integrate_timeseries(rows, column, scale, gap), "unit": result_unit, "unit_scale": scale}


def _auto_details(groups, operation, columns, calculate):
    for col in columns:
        for group, samples in groups.items():
            if not any(row.get(col) is not None for row in samples):
                continue
            prefix = f"{group}/{col}" if group is not None else col
            try:
                evidence = _evidence(operation, calculate(samples, col), 0)
            except (ArithmeticError, TypeError, ValueError) as exc:
                evidence = f"gặp lỗi ({exc})"
            yield f"{prefix} {operation} {evidence}"


def _auto_summary(rows, meta):
    zone = meta["tz"]
    zone = ", ".join(zone) if isinstance(zone, list) else zone or "không có timestamp"
    columns = ", ".join(meta["columns"][:8]) + ("…" if len(meta["columns"]) > 8 else "")
    lines = [f"{meta['rows']} dòng, bỏ {meta['skipped_rows']} lỗi, {meta['duplicate_rows']} trùng, giờ {zone}. Cột {columns}."
             + (f" {meta['assumed_tz_rows']} timestamp dùng múi giờ mặc định." if meta["assumed_tz_rows"] else "")]
    if not meta["time_column"]:
        return lines
    groups = _groups(rows, meta["device_column"])
    kinds = [("counter_delta", meta["counter_columns"], ops.counter_delta),
             ("extract_intervals", meta["binary_columns"], partial(ops.extract_intervals, condition="== 1")),
             ("integrate_timeseries", [col for col in meta["columns"] if power_unit(col)
                                       and meta["column_types"][col] in {"integer", "number"}],
              partial(_integrate, scale=None, gap=None))]
    # Keep each operation represented before adding detail for further columns or devices.
    per_kind = [_auto_details(groups, *kind) for kind in kinds]
    details = (line for batch in zip_longest(*per_kind) for line in batch if line is not None)
    lines.extend(islice(details, 4))
    if next(details, None) is not None:
        lines.append("Gọi analyze_table cho cột/nhóm cần xem thêm.")
    return lines


def _event_rows(rows, column, condition, group_by):
    if column is None:
        return rows
    return [{"ts": datetime.fromisoformat(event["ts"])} for samples in _groups(rows, group_by).values()
            for event in ops.count_events(samples, column, condition)["events"]]


def _require_column(meta, col, param):
    if col not in meta["columns"]:
        raise ValueError(f"{param}={col!r} không hợp lệ")


def _resolve_derived_column(rows: list[dict], meta: dict, column: str | None) -> bool:
    """Resolve safe linear +/- expressions (plus optional abs(...)) over existing numeric columns & constants."""
    if not column or column in meta["columns"]:
        return False
    expr = str(column).strip()
    is_abs = False
    if expr.startswith("abs(") and expr.endswith(")"):
        is_abs = True
        expr = expr[4:-1].strip()
    if "+" not in expr and "-" not in expr:
        return False
    num_cols = sorted(
        (c for c, tp in meta.get("column_types", {}).items() if tp in {"integer", "number"}),
        key=len, reverse=True,
    )
    if not num_cols:
        return False
    pos, n, terms = 0, len(expr), []
    sign = 1.0
    while pos < n:
        while pos < n and expr[pos].isspace():
            pos += 1
        if pos >= n:
            return False
        if not terms and expr[pos] in "+-":
            sign = -1.0 if expr[pos] == "-" else 1.0
            pos += 1
            while pos < n and expr[pos].isspace():
                pos += 1
        matched = None
        for col_name in num_cols:
            if expr.startswith(col_name, pos):
                end = pos + len(col_name)
                if end == n or expr[end].isspace() or expr[end] in "+-":
                    matched = ("col", col_name)
                    pos = end
                    break
        if matched is None:
            m_num = re.match(r"(\d+(?:[.,]\d+)?)(?=\s*(?:[+-]|$))", expr[pos:])
            if not m_num:
                return False
            matched = ("const", float(m_num.group(1).replace(",", ".")))
            pos += m_num.end()
        terms.append((sign, matched[0], matched[1]))
        while pos < n and expr[pos].isspace():
            pos += 1
        if pos == n:
            break
        if expr[pos] not in "+-":
            return False
        sign = -1.0 if expr[pos] == "-" else 1.0
        pos += 1
        if pos >= n:
            return False
    if len(terms) < 2 and not is_abs:
        return False
    for row in rows:
        total = 0.0
        valid = True
        for sgn, kind, val in terms:
            if kind == "const":
                total += sgn * val
            else:
                v = row.get(val)
                if type(v) not in (int, float):
                    valid = False
                    break
                total += sgn * float(v)
        if valid:
            row[column] = round(abs(total) if is_abs else total, 9)
    meta["columns"].append(column)
    meta["column_types"][column] = "number"
    return True


def _row_iso(ts_val) -> str:
    if isinstance(ts_val, str):
        return ts_val
    if hasattr(ts_val, "isoformat"):
        return ts_val.isoformat()
    return ""


def _excursion_context(samples: list[dict], column: str, item: dict, meta: dict) -> str:
    """Summarize excursion sample count, mean level during main excursion, sibling values at peak, and pre/during shifts."""
    iv = item.get("longest_interval")
    if not iv:
        return ""
    start_ts, end_ts = iv["start"], iv["end"]
    during = [r for r in samples if (rts := _row_iso(r.get("ts"))) and start_ts <= rts <= end_ts]
    before = [r for r in samples if (rts := _row_iso(r.get("ts"))) and rts < start_ts]
    target_vals = [r[column] for r in during if type(r.get(column)) in (int, float)]
    parts = [f"trong khoảng {iv['start_time']}–{iv['end_time']}: {len(during)} mẫu"]
    if target_vals:
        mean_val = sum(target_vals) / len(target_vals)
        item["mean_during"] = round(mean_val, 4)
        item["samples_during"] = len(during)
        parts.append(f"trung bình={_show(mean_val)}")
    bins = set(meta.get("binary_columns", []))
    siblings = [c for c, tp in meta.get("column_types", {}).items()
                if tp in {"integer", "number"} and c != column and c not in bins]
    pk = iv.get("highest") or iv.get("lowest")
    if pk and siblings:
        pk_row = next((r for r in during if _row_iso(r.get("ts")) == pk["ts"]), None)
        if pk_row:
            vals = [(c, pk_row[c]) for c in siblings if type(pk_row.get(c)) in (int, float)]
            if vals:
                top_c, top_v = max(vals, key=lambda kv: kv[1])
                item["at_peak"] = {c: v for c, v in vals}
                parts.append(f"lúc {pk['time']} cao nhất={top_c} ({_show(top_v)}: "
                             + ", ".join(f"{c}={_show(v)}" for c, v in vals[:6]) + ")")
    if before and during and siblings:
        shift_strs = []
        shifts = {}
        for c in siblings[:6]:
            pre_v = [r[c] for r in before if type(r.get(c)) in (int, float)]
            dur_v = [r[c] for r in during if type(r.get(c)) in (int, float)]
            if pre_v and dur_v:
                m_pre, m_dur = sum(pre_v) / len(pre_v), sum(dur_v) / len(dur_v)
                delta = m_dur - m_pre
                if abs(delta) >= 1e-3:
                    shifts[c] = {"before": round(m_pre, 4), "during": round(m_dur, 4), "delta": round(delta, 4)}
                    shift_strs.append(f"{c}: trước {_show(m_pre)}→trong {_show(m_dur)} (chênh {delta:+.4g})")
        if shifts:
            item["before_vs_during"] = shifts
            parts.append("; ".join(shift_strs))
    return " | ".join(parts)


@tool("analyze_table",
      "Phân tích bảng CSV/TSV/NDJSON. summary xem cột và tổng tự động. count_events đếm sườn lên, "
      "extract_intervals đo khoảng, counter_delta tính số tăng, integrate_timeseries tích phân, "
      "aggregate_by_group thống kê nhóm, correlate_events ghép mốc, threshold_excursions đo vượt ngưỡng. "
      "counter_rate_by_window tính trung vị tốc độ bộ đếm theo khung giờ từng ngày, cần start_hour, end_hour, max_gap_s.",
      obj({"path": {"type": "string", "description": "File trong workspace"},
           "operation": {"type": "string", "enum": list(_OPERATIONS)},
           "column": {"type": "string", "description": "Tên cột, tên điểm sau pivot, hoặc biểu thức +/- (vd 'P1+P2+6' hoặc 'abs(PT2-PT3)')"},
           "condition": {"description": 'Ví dụ "== 1", "> 12" hoặc {"op":"==","value":"RUN"} (mặc định == 1)'},
           "group_by": {"type": "string", "description": "Cột nhóm, mặc định theo thiết bị cho chuỗi thời gian"},
           "group_value": {"type": "string", "description": "Chỉ lấy nhóm có giá trị này"},
           "fn": {"type": "string", "enum": list(ops.AGGREGATIONS), "default": "mean"},
           "tz": {"type": "string", "description": "Múi giờ địa phương, ví dụ Asia/Ho_Chi_Minh"},
           "utc_offset": {"type": "string", "description": "Ví dụ +07:00"},
           "min_duration_s": {"type": "number", "minimum": 0, "default": 0},
           "unit_scale": {"type": "number", "description": "Nhân giá trị × giây. Mặc định W/kW → kWh"},
           "max_gap_s": {"type": "number", "minimum": 0, "description": "Khoảng thời gian tối đa giữa hai mẫu (giây)"},
           "start_hour": {"type": "integer", "minimum": 0, "maximum": 23},
           "end_hour": {"type": "integer", "minimum": 1, "maximum": 24},
           "rollover": {"type": "number", "exclusiveMinimum": 0, "description": "Modulus đã biết, ví dụ 65536"},
           "lower": {"type": "number", "description": "Ngưỡng dưới cho threshold_excursions"},
           "upper": {"type": "number", "description": "Ngưỡng trên cho threshold_excursions"},
           "other_path": {"type": "string", "description": "File thứ hai cho correlate_events. Bỏ trống để dùng cùng file"},
           "other_column": {"type": "string", "description": "Cột sự kiện thứ hai. Bỏ trống để dùng mọi timestamp"},
           "other_condition": {"description": 'Điều kiện cột thứ hai, mặc định "== 1"'},
           "window_s": {"type": "number", "minimum": 0, "description": "Cửa sổ ± giây cho correlate_events"},
           "offset": {"type": "integer", "minimum": 0, "default": 0,
                      "description": "Bỏ qua số mục này trong phần tóm tắt chi tiết"}},
          ["path", "operation"]), "read_file", "sim")
def analyze_table(ws, path, operation, column=None, condition="== 1", group_by=None, group_value=None,
                  fn="mean", tz=None, utc_offset=None, min_duration_s=0, unit_scale=None, max_gap_s=None,
                  rollover=None, lower=None, upper=None, other_path=None, other_column=None,
                  other_condition="== 1", window_s=None, offset=0, start_hour=None, end_hour=None):
    rows, meta = _load(ws, path, tz, utc_offset, raw_value_column=column if operation == "aggregate_by_group" else None)
    _resolve_derived_column(rows, meta, column)
    if operation == "summary":
        if group_value is not None:
            return fail("Dùng aggregate_by_group với group_value để thống kê một nhóm cụ thể.")
        if fn not in ops.AGGREGATIONS:
            return fail(f"fn cần thuộc {', '.join(ops.AGGREGATIONS)}")
        if group_by is not None and group_by not in meta["columns"]:
            return fail(f"group_by={group_by!r} không có trong bảng.")
        if group_by is not None and column is None:
            return fail("Thống kê theo nhóm cần column.")
        lines = _auto_summary(rows, meta)
        extra_data: dict = {"meta": meta}
        if column is not None:
            if column not in meta["columns"]:
                return fail(f"Không có cột {column!r} trong bảng (cột hiện có: {', '.join(meta['columns'])}).")
            if fn != "count" and meta["column_types"].get(column) not in {"integer", "number"}:
                return fail(f"Cột {column!r} không phải kiểu số ({meta['column_types'].get(column)}).")
            if group_by:
                st = ops.aggregate_by_group(rows, group_by, column, fn)
                lines.append(f"{column} ({fn} theo {group_by}): " + _evidence("aggregate_by_group", st, offset))
                extra_data["column_stats"] = st
            else:
                vals = ([r[column] for r in rows if r.get(column) is not None]
                        if fn == "count" else [r[column] for r in rows if type(r.get(column)) in (int, float)])
                value = ops.AGGREGATIONS[fn](vals) if vals or fn == "count" else None
                bounds = f"min={_show(min(vals))}, max={_show(max(vals))}, " if vals and fn == "mean" else ""
                lines.append(f"{column}: {bounds}{fn}={_show(value)}, n={len(vals)}")
                extra_data["column_stats"] = {"fn": fn, "value": value, "count": len(vals)}
        return ToolResult(True, "\n".join(lines), data=extra_data)
    available = meta["columns"]
    try:
        if not rows:
            raise ValueError("không có dòng dữ liệu hợp lệ")
        if operation != "correlate_events" or column is not None:
            _require_column(meta, column, "column")
        if operation != "aggregate_by_group" and not meta["time_column"]:
            raise ValueError("cần cột timestamp, ví dụ ts hoặc timestamp")
        if group_by is not None:
            _require_column(meta, group_by, "group_by")
        group = group_by or meta["device_column"]
        if group_value is not None:
            if group is None:
                raise ValueError("group_value cần group_by hoặc cột thiết bị")
            rows = [row for row in rows if group in row and str(row[group]) == group_value]
            if not rows:
                raise ValueError(f"{group} không có giá trị {group_value!r}")
        if operation == "aggregate_by_group":
            _require_column(meta, group_by, "group_by")
            result = ops.aggregate_by_group(rows, group_by, column, fn)
        elif operation == "correlate_events":
            if window_s is None:
                raise ValueError("correlate_events cần window_s")
            other_rows, other_meta = _load(ws, other_path, tz, utc_offset) if other_path else (rows, meta)
            available = other_meta["columns"]
            if not other_rows or not other_meta["time_column"]:
                raise ValueError("bảng thứ hai cần timestamp hợp lệ")
            if other_column is not None:
                _require_column(other_meta, other_column, "other_column")
            result = ops.correlate_events(_event_rows(rows, column, condition, group),
                                          _event_rows(other_rows, other_column, other_condition,
                                                      other_meta["device_column"] if other_path else group), window_s)
        elif operation == "counter_rate_by_window" and (start_hour is None or end_hour is None or max_gap_s is None):
            raise ValueError("counter_rate_by_window cần đủ start_hour, end_hour (giờ nguyên 0–24) và max_gap_s > 0")
        else:
            calculate = {"count_events": partial(ops.count_events, condition=condition),
                         "extract_intervals": partial(ops.extract_intervals, condition=condition,
                                                      min_duration_s=min_duration_s),
                         "counter_delta": partial(ops.counter_delta, rollover=rollover),
                         "counter_rate_by_window": partial(ops.counter_rate_by_window, start_hour=start_hour,
                                                           end_hour=end_hour, max_gap_s=max_gap_s),
                         "integrate_timeseries": partial(_integrate, scale=unit_scale, gap=max_gap_s),
                         "threshold_excursions": partial(ops.threshold_excursions, lower=lower, upper=upper,
                                                         min_duration_s=min_duration_s)}[operation]
            grouped = [{"group": value, **calculate(samples, column)}
                       for value, samples in _groups(rows, group).items() if any(column in row for row in samples)]
            if not grouped:
                raise ValueError(f"không có mẫu cho cột {column!r} trong nhóm đã chọn")
            if operation == "threshold_excursions":
                for (value, samples), item in zip(
                    [(v, s) for v, s in _groups(rows, group).items() if any(column in row for row in s)],
                    grouped,
                ):
                    ctx_line = _excursion_context(samples, column, item, meta)
                    if ctx_line:
                        item["_context"] = ctx_line
            normalized_column = unicodedata.normalize("NFKC", column).strip().lower()
            if operation in {"counter_delta", "counter_rate_by_window"} and re.search(
                    r"(?:^|[_\s(\[])m3[)\]]?$", normalized_column):
                for item in grouped:
                    item["unit"] = "m³/h" if operation == "counter_rate_by_window" else "m³"
            group_offset = offset if len(grouped) > 5 else 0
            item_offset = offset if len(grouped) <= 5 else 0
            summary = "\n".join(
                (f"{group}={item['group']} " if group else "")
                + _evidence(operation, item, item_offset)
                + (f" ({item['_context']})" if item.get("_context") else "")
                for item in grouped[group_offset:group_offset + 5]
            )
            if len(grouped) > group_offset + 5:
                summary += f"\nCòn {len(grouped) - group_offset - 5} nhóm, dùng offset={group_offset + 5}."
            result = grouped[0] if len(grouped) == 1 else {"groups": grouped}
            return ToolResult(True, f"{path} {column} {operation}\n{summary}", data={"meta": meta, **result})
    except (ArithmeticError, TypeError, ValueError) as exc:
        return fail(f"{exc}. Cột hợp lệ: {', '.join(available) or 'không có'}.", columns=available)
    return ToolResult(True, f"{path} {operation}\n{_evidence(operation, result, offset)}", data={"meta": meta, **result})
