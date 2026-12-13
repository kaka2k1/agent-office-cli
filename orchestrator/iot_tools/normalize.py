"""Load field tables into typed rows with timezone-aware timestamps."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .generic_diag import COUNTER_HINTS, DEVICE_HINTS, MAX_ROWS, TIME_HINTS, _norm_name, _site_tz, parse_time

MAX_TABLE_BYTES = 20_000_000
TABLE_EXTS = {".csv", ".tsv", ".txt", ".log", ".jsonl", ".ndjson", ".json"}
_TIME_NAMES = (*TIME_HINTS, "timestamp_ms", "timestamp_s", "epoch_ms", "epoch_s", "unix_ms", "unix_s",
               "timestamp_utc", "utc_timestamp", "timestamp_local", "local_timestamp", "event_time", "sample_time",
               "recorded_at", "ngay_gio", "ngaygio", "t", "t_epoch", "ts_epoch", "unix_time", "epoch_time")
_TZ_NAMES = ("tz", "timezone", "utc_offset")
_KEY_NAMES = ("point", "object", "point_id", "object_id", "device", "device_id")
_MISSING = {"", "--", "n/a", "null", "nan"}
_NUMBER = re.compile(r"[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?")
_FORMATS = {",": "csv", ";": "csv(;)", "\t": "tsv", "|": "psv"}


def _named_column(columns, names):
    by_name = {_norm_name(col): col for col in columns}
    return next((by_name[name] for name in names if name in by_name), None)


def _time_column(columns):
    return _named_column(columns, _TIME_NAMES)


def _ignored(line):
    return not line.strip() or line.lstrip().startswith(("#", "//", "-- "))


def _cells(line, delimiter):
    try:
        return next(csv.reader([line], delimiter=delimiter, strict=True))
    except (csv.Error, StopIteration):
        return []


def _header(lines):
    """A named time heading takes precedence over a free-text preamble."""
    fallback = None
    for index, line in enumerate(lines):
        if _ignored(line):
            continue
        if _time_column([line.strip().strip('"')]):
            return index, ",", [line.strip().strip('"')]
        for delimiter in _FORMATS:
            if delimiter not in line:
                continue
            fields = [cell.strip() for cell in _cells(line, delimiter)]
            if not fields or not all(fields) or len(set(fields)) != len(fields):
                continue
            timed = _time_column(fields)
            if timed:
                return index, delimiter, fields
            if fallback or len(fields) < 2 or not all(any(c.isalpha() for c in field) for field in fields):
                continue
            following = (row for row in lines[index + 1:index + 5] if not _ignored(row))
            if any(len(_cells(row, delimiter)) == len(fields) for row in following):
                fallback = index, delimiter, fields
    return fallback


def looks_like_table(head, suffix):
    lines = head.lstrip("\ufeff").splitlines(keepends=True)
    if suffix in {".ndjson", ".jsonl"}:
        return bool(lines)
    first = next((line.lstrip() for line in lines if not _ignored(line)), "")
    if first.startswith("[") and suffix == ".json":
        return _time_column(re.findall(r'"([^"\n]+)"\s*:', head)) is not None
    if _has_json_timestamp(lines):
        return True
    return suffix != ".json" and _header(lines[:100]) is not None


def _has_json_timestamp(lines):
    for line in lines[:100]:
        if line.lstrip().startswith("{"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and _time_column(row):
                return True
    return False


def _json_records(lines):
    for line in lines:
        if not _ignored(line):
            try:
                raw = json.loads(line)
            except ValueError:
                raw = None
            yield raw if isinstance(raw, dict) and raw else None


def _delimited_records(lines, header_index, delimiter, columns):
    data = lines[header_index + 1:]
    reader = csv.reader(data, delimiter=delimiter, strict=True)
    while True:
        start = reader.line_num
        try:
            values = next(reader)
        except StopIteration:
            break
        except csv.Error:
            yield None
            continue
        if not _ignored(data[start]):
            yield dict(zip(columns, values)) if len(values) == len(columns) else None


def _scalar(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if not isinstance(value, str):
        return value
    value = value.strip()
    if value.lower() in _MISSING:
        return None
    if _NUMBER.fullmatch(value):
        if re.fullmatch(r"[+-]?\d+", value):
            # Retain identifiers with significant leading zeroes.
            if not re.match(r"[+-]?0\d", value):
                try:
                    return int(value)
                except ValueError:
                    return value
        else:
            number = float(value.replace(",", "."))
            return number if math.isfinite(number) else None
    return value


def _zone(value):
    if isinstance(value, tzinfo):
        return value
    label = str(value).strip()
    if label.upper() in {"Z", "UTC", "GMT"}:
        return timezone.utc
    offset = re.fullmatch(r"(?:UTC|GMT)?([+-])(\d{1,2})(?::?(\d{2}))?", label, flags=re.I)
    if offset:
        sign, hours, minutes = offset.groups()
        if int(hours) < 24 and int(minutes or 0) < 60:
            duration = timedelta(hours=int(hours), minutes=int(minutes or 0))
            return timezone(duration if sign == "+" else -duration)
    try:
        return ZoneInfo(label)
    except (ValueError, ZoneInfoNotFoundError):
        raise ValueError(f"múi giờ không hợp lệ {value!r}; dùng +07:00, UTC hoặc tên IANA") from None


def _zone_label(zone):
    return str(zone).removeprefix("UTC") or "UTC"


def _timestamp(raw, time_col, preferred, default):
    zone = preferred or default
    if raw is None or isinstance(raw, (bool, list, dict)):
        raise ValueError("thiếu timestamp hợp lệ")
    raw = str(raw).strip()
    name = _norm_name(time_col)
    if _NUMBER.fullmatch(raw):
        epoch = float(raw.replace(",", "."))
        if name.endswith("_ms") or (not name.endswith("_s") and abs(epoch) >= 1e11):
            epoch /= 1000
        return datetime.fromtimestamp(epoch, zone), None
    try:
        value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        legacy = parse_time(raw, zone)
        if legacy is None:
            raise ValueError(f"timestamp không hợp lệ {raw!r}") from None
        return datetime.fromtimestamp(legacy[0], zone), None
    if value.tzinfo is None:
        return value.replace(tzinfo=zone), None
    return (value.astimezone(preferred) if preferred else value), _zone_label(value.tzinfo)


def power_unit(column):
    """Recognize a watt/kilowatt heading, including units in parentheses or brackets."""
    name = _norm_name(column)
    match = re.search(r"(?:^|_)(kw|w|kilowatts?|watts?)$", name)
    if match:
        return "kW" if match[1].startswith("k") else "W"
    return None


def column_profile(rows, device_col=None, columns=()):
    """Profile only observed values, including in sparse pivoted data."""
    kinds = {col: set() for col in columns}
    binary = {}
    steps = defaultdict(dict)
    skip = {"ts", device_col}
    normalized = {}
    power = {}
    negative = set()
    for row in sorted(rows, key=lambda row: row["ts"].timestamp() if "ts" in row else 0):
        device = str(row.get(device_col))
        for col, value in row.items():
            types = kinds.setdefault(col, set())
            if value is None:
                continue
            types.add(type(value))
            if col not in normalized:
                normalized[col] = _norm_name(col)
                power[col] = power_unit(col)
            if col in skip or normalized[col] in (*_TZ_NAMES, "id"):
                continue
            numeric = type(value) in (int, float)
            binary[col] = binary.get(col, True) and (numeric or isinstance(value, bool)) and value in (0, 1)
            if numeric and value < 0:
                negative.add(col)
            if numeric and not power[col]:
                last, up, down, count = steps[col].get(device, (value, 0, 0, 0))
                steps[col][device] = value, up + (value > last), down + (value < last), count + 1
    types = {bool: "boolean", int: "integer", float: "number", str: "string", datetime: "datetime",
             dict: "object", list: "array"}
    column_types = {}
    counters = []
    for col, observed in kinds.items():
        if len(observed) == 1:
            column_types[col] = types[next(iter(observed))]
        elif observed == {int, float}:
            column_types[col] = "number"
        else:
            column_types[col] = "mixed" if observed else "null"
        if column_types[col] not in {"integer", "number"} or binary.get(col) or col in negative or not steps[col]:
            continue
        per_device = steps[col].values()
        named = bool(set(normalized[col].split("_")).intersection(COUNTER_HINTS))
        rising = any(up and count >= (2 if named else 3) for _, up, _, count in per_device)
        if rising and all(down <= up if named else down == 0 for _, up, down, _ in per_device):
            counters.append(col)
    return {"columns": list(kinds), "column_types": column_types,
            "binary_columns": [col for col, is_binary in binary.items() if is_binary], "counter_columns": counters}


def load_table(path, *, tz=None, utc_offset=None):
    """Return (rows, meta). Keep file order and use the canonical column 'ts' for time."""
    if tz is not None and utc_offset is not None:
        raise ValueError("chỉ dùng một tham số tz hoặc utc_offset")
    preferred = _zone(tz if tz is not None else utc_offset) if tz is not None or utc_offset is not None else None
    default = _site_tz()
    path = Path(path)
    with path.open("rb") as stream:
        content = stream.read(MAX_TABLE_BYTES + 1)
    if len(content) > MAX_TABLE_BYTES:
        raise ValueError(f"file lớn hơn {MAX_TABLE_BYTES} byte; chia nhỏ bảng")
    lines = content.decode("utf-8-sig", errors="replace").splitlines(keepends=True)
    first = next((line.lstrip() for line in lines if not _ignored(line)), "")
    suffix = path.suffix.lower()
    if suffix in {".ndjson", ".jsonl"} or first.startswith("{"):
        records, fmt, columns = _json_records(lines), "ndjson", []
    elif suffix == ".json" and first.startswith("["):
        records, fmt, columns = json.loads("".join(lines)), "json", []
    elif _has_json_timestamp(lines):
        records, fmt, columns = _json_records(lines), "ndjson", []
    else:
        header = _header(lines)
        if header is None:
            raise ValueError("không nhận ra header CSV/TSV; kiểm tra tên cột và dấu phân cách")
        index, delimiter, columns = header
        records, fmt = _delimited_records(lines, index, delimiter, columns), _FORMATS[delimiter]

    source_rows, seen = [], set()
    skipped = duplicates = 0
    columns = dict.fromkeys(columns)
    for count, record in enumerate(records, 1):
        if count > MAX_ROWS:
            raise ValueError(f"quá {MAX_ROWS} dòng; chia nhỏ bảng")
        if not isinstance(record, dict) or not record:
            skipped += 1
            continue
        raw = {key.strip(): value for key, value in record.items()}
        identity = json.dumps(raw, sort_keys=True, ensure_ascii=False)
        if identity in seen:
            duplicates += 1
            continue
        seen.add(identity)
        columns.update(dict.fromkeys(raw))
        source_rows.append(raw)
    del seen

    normalized_names = {_norm_name(col): col for col in columns}
    time_cols = [normalized_names[name] for name in _TIME_NAMES if name in normalized_names]
    time_col = time_cols[0] if time_cols else None
    zone_cols = [normalized_names[name] for name in _TZ_NAMES if name in normalized_names]
    display_zones, source_zones = set(), set()
    assumed = 0
    rows = []
    for raw in source_rows:
        row = {}
        if time_col:
            try:
                zone_value = next((raw[col] for col in zone_cols
                                   if col in raw and str(raw[col]).strip().lower() not in _MISSING
                                   and raw[col] is not None), None)
                declared = _zone(zone_value) if zone_value is not None else None
                stamp_col = next((col for col in time_cols if raw.get(col) is not None
                                  and str(raw[col]).strip().lower() not in _MISSING), time_col)
                row["ts"], embedded = _timestamp(raw.get(stamp_col), stamp_col, declared or preferred, default)
            except (ValueError, OSError, OverflowError):
                skipped += 1
                continue
            display_zones.add(_zone_label(row["ts"].tzinfo))
            if declared:
                source_zones.add(_zone_label(declared))
            if embedded:
                source_zones.add(embedded)
            if not (declared or embedded or preferred):
                assumed += 1
        row.update({col: _scalar(value) for col, value in raw.items() if col not in time_cols})
        rows.append(row)
    time_names = ["ts"] if time_col else []
    normalized_columns = time_names + [col for col in columns if col not in time_cols]
    device_col = _named_column(normalized_columns, (name for name in DEVICE_HINTS if name != "id"))
    key_col = _named_column(normalized_columns, _KEY_NAMES)
    value_col = _named_column(normalized_columns, ("value",))
    return rows, {**column_profile(rows, device_col, normalized_columns), "rows": len(rows), "format": fmt,
                  "skipped_rows": skipped, "duplicate_rows": duplicates, "time_column": time_col,
                  "device_column": device_col, "key_column": key_col, "value_column": value_col,
                  "tz": next(iter(display_zones)) if len(display_zones) == 1 else sorted(display_zones) or None,
                  "source_timezones": sorted(source_zones), "assumed_tz_rows": assumed}


def pivot_long(rows, key_col, value_col):
    """Pivot by instant, keeping sparse readings and refusing conflicting values."""
    wide = {}
    for row in rows:
        ts, point = row.get("ts"), row.get(key_col)
        if ts is None or point is None:
            continue
        column = str(point)
        if column == "ts":
            raise ValueError("tên điểm 'ts' trùng cột thời gian")
        target = wide.setdefault(ts.timestamp(), {"ts": ts})
        value = row.get(value_col)
        if column in target and target[column] is not None and value is not None and target[column] != value:
            raise ValueError(f"hai giá trị khác nhau cho {column!r} tại {ts.isoformat()}")
        if column not in target or value is not None:
            target[column] = value
    return [wide[instant] for instant in sorted(wide)]
