"""Deterministic operations on rows from normalize.load_table."""
from __future__ import annotations

import operator
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from math import fsum, isfinite
from statistics import mean, median

from .generic_diag import MAX_ROWS, matching_runs, outside_bounds
from .normalize import _scalar

_COMPARISONS = {"==": operator.eq, "!=": operator.ne, ">": operator.gt, ">=": operator.ge,
                "<": operator.lt, "<=": operator.le}
AGGREGATIONS = {"min": min, "max": max, "mean": mean, "median": median, "sum": sum, "count": len}


def _numeric(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def _number(value):
    if not _numeric(value):
        raise ValueError(f"cần giá trị số hữu hạn, nhận {value!r}")
    return value


def _nonnegative(value, param):
    if _number(value) < 0:
        raise ValueError(f"{param} cần ≥ 0")
    return value


def _predicate(condition):
    if callable(condition):
        return condition
    if isinstance(condition, str):
        match = re.fullmatch(r"\s*(>=|<=|==|!=|>|<)\s*(.+?)\s*", condition)
        if match:
            condition = {"op": match[1], "value": _scalar(match[2])}
    if not isinstance(condition, dict) or condition.keys() != {"op", "value"}:
        raise ValueError('condition cần dạng ">= 10", "== RUN" hoặc {"op":"==","value":1}')
    op, target = condition["op"], condition["value"]
    if not isinstance(op, str) or op not in _COMPARISONS or type(target) not in (int, float, str, bool):
        raise ValueError("condition cần toán tử ==, !=, >, >=, <, <= và một giá trị")
    compare = _COMPARISONS[op]
    if op in ("==", "!="):
        return lambda value: compare(value, target)
    _number(target)
    return lambda value: compare(_number(value), target)


def _timed(rows):
    for row in rows:
        ts = row.get("ts")
        if not isinstance(ts, datetime) or ts.utcoffset() is None:
            raise ValueError("cần cột timestamp hợp lệ với múi giờ (ts)")
    return sorted(rows, key=lambda row: row["ts"].timestamp())


def _samples(rows, col):
    return [(row["ts"], row[col]) for row in _timed(rows) if col in row]


def _stamp(ts):
    return {"ts": ts.isoformat(), "time": ts.strftime("%H:%M")}


def _seconds(start, end):
    return (end.astimezone(timezone.utc) - start.astimezone(timezone.utc)).total_seconds()


def _span(start, end):
    return {"start": start.isoformat(), "end": end.isoformat(), "start_time": start.strftime("%H:%M"),
            "end_time": end.strftime("%H:%M"), "duration_s": _seconds(start, end)}


def count_events(rows, col, condition):
    """Count observed false-to-true edges. An unknown sample breaks continuity."""
    test = _predicate(condition)
    previous = None
    events = []
    for ts, value in _samples(rows, col):
        active = None if value is None else bool(test(value))
        if previous is False and active:
            events.append(_stamp(ts))
        previous = active
    return {"count": len(events), "events": events}


def _intervals(samples, test, minimum):
    values = (value for _, value in samples)
    for start, stop in matching_runs(values, lambda value: value is not None and test(value)):
        # A known false sample ends a sample-and-hold interval. A missing sample or
        # end of file leaves only the duration through the last observed on sample.
        left_open = start == 0 or samples[start - 1][1] is None
        right_open = stop == len(samples) or samples[stop][1] is None
        end = samples[stop - 1 if right_open else stop][0]
        interval = _span(samples[start][0], end)
        if interval["duration_s"] >= minimum:
            yield start, stop, {**interval, "samples": stop - start, "start_censored": left_open,
                                "end_censored": right_open}


def _interval_totals(intervals):
    return {"count": len(intervals), "intervals": intervals, "total_duration_s": fsum(
        item["duration_s"] for item in intervals), "longest_interval": max(
        intervals, key=operator.itemgetter("duration_s"), default=None)}


def extract_intervals(rows, col, condition, min_duration_s=0):
    minimum = _nonnegative(min_duration_s, "min_duration_s")
    spans = _intervals(_samples(rows, col), _predicate(condition), minimum)
    return _interval_totals([interval for _, _, interval in spans])


def counter_delta(rows, col, rollover=None):
    """Sum increases. On a decrease, add the new segment's value or apply a known modulus."""
    if rollover is not None and _nonnegative(rollover, "rollover") == 0:
        raise ValueError("rollover cần > 0")
    total, previous = 0, None
    resets = []
    first = last = None
    for ts, value in _samples(rows, col):
        if value is None:
            continue
        _nonnegative(value, col)
        if rollover is not None and value >= rollover:
            raise ValueError(f"{col} cần nhỏ hơn modulus rollover {rollover}")
        if previous is not None:
            if value < previous:
                total += value if rollover is None else rollover - previous + value
                resets.append({**_stamp(ts), "previous": previous, "value": value,
                               "kind": "reset_or_replacement" if rollover is None else "rollover"})
            else:
                total += value - previous
        else:
            first = ts
        previous, last = value, ts
    return {"total_delta": total, "resets": resets, "reset_count": len(resets),
            "span": _span(first, last) if first is not None else None}


def counter_rate_by_window(rows, col, start_hour, end_hour, max_gap_s):
    """Daily median hourly rates from complete intervals inside a local-time window."""
    if type(start_hour) is not int or type(end_hour) is not int or not 0 <= start_hour < end_hour <= 24:
        raise ValueError("cần 0 ≤ start_hour < end_hour ≤ 24, dùng giờ nguyên")
    if _nonnegative(max_gap_s, "max_gap_s") == 0:
        raise ValueError("max_gap_s cần > 0")
    samples = _samples(rows, col)
    for _, value in samples:
        if value is not None:
            _nonnegative(value, col)
    rates = defaultdict(list)
    skipped = {"gap_or_missing": 0, "decrease": 0}
    for (start, left), (end, right) in zip(samples, samples[1:]):
        local_end = end.astimezone(start.tzinfo)
        midnight = start.replace(hour=0, minute=0, second=0, microsecond=0)
        if start < midnight + timedelta(hours=start_hour) or local_end > midnight + timedelta(hours=end_hour):
            continue
        seconds = _seconds(start, end)
        if seconds <= 0 or seconds > max_gap_s or left is None or right is None:
            skipped["gap_or_missing"] += 1
        elif right < left:
            skipped["decrease"] += 1
        else:
            rates[start.date().isoformat()].append((right - left) * 3600 / seconds)
    daily = [{"date": date, "median_rate_per_hour": median(values), "intervals": len(values)}
             for date, values in sorted(rates.items())]
    return {"daily": daily, "start_hour": start_hour, "end_hour": end_hour,
            "max_gap_s": max_gap_s, "skipped": skipped}


def integrate_timeseries(rows, col, unit_scale=1.0, max_gap_s=None):
    """Trapezoidal integral. unit_scale scales value × elapsed seconds."""
    _number(unit_scale)
    if max_gap_s is not None:
        _nonnegative(max_gap_s, "max_gap_s")
    samples = _samples(rows, col)
    for _, value in samples:
        if value is not None:
            _number(value)
    skipped, areas, included_s = [], [], 0.0
    for (start, left), (end, right) in zip(samples, samples[1:]):
        seconds = _seconds(start, end)
        if seconds == 0:
            continue
        if max_gap_s is not None and seconds > max_gap_s:
            skipped.append({**_span(start, end), "reason": "long_gap"})
        elif left is None or right is None:
            skipped.append({**_span(start, end), "reason": "missing_sample"})
        else:
            areas.append((left / 2 + right / 2) * seconds * unit_scale)
            included_s += seconds
    return {"integral": fsum(areas), "included_duration_s": included_s, "skipped_gaps": skipped,
            "gap_count": len(skipped), "max_gap_s": max_gap_s,
            "span": _span(samples[0][0], samples[-1][0]) if samples else None}


def aggregate_by_group(rows, group_col, value_col, fn):
    if fn not in AGGREGATIONS:
        raise ValueError(f"fn cần thuộc {', '.join(AGGREGATIONS)}")
    groups = defaultdict(list)
    for row in rows:
        group = row.get(group_col)
        if group is not None:
            values = groups[group]
            if row.get(value_col) is not None:
                values.append(row)
    results = []
    for group, members in groups.items():
        values = [row[value_col] for row in members]
        if fn != "count":
            for value in values:
                _number(value)
        dated = _timed([row for row in members if row.get("ts") is not None])
        first = last = None
        if dated:
            first, last = _stamp(dated[0]["ts"]), _stamp(dated[-1]["ts"])
        value = AGGREGATIONS[fn](values) if values or fn == "count" else None
        result = {"group": group, "value": value, "count": len(values), "first": first, "last": last}
        if fn in {"min", "max"} and dated:
            member = next((row for row in dated if row[value_col] == value), None)
            result["at"] = _stamp(member["ts"]) if member is not None else None
        results.append(result)
    return {"fn": fn, "count": len(results), "groups": results}


def correlate_events(rows_a, rows_b, window_s):
    """Return all pairs whose absolute lag is at most window_s, including simultaneous events."""
    _nonnegative(window_s, "window_s")
    left, right = _timed(rows_a), _timed(rows_b)
    right_times = [row["ts"].timestamp() for row in right]
    pairs = []
    for row in left:
        ts = row["ts"]
        instant = ts.timestamp()
        start = bisect_left(right_times, instant - window_s)
        stop = bisect_right(right_times, instant + window_s)
        if len(pairs) + stop - start > MAX_ROWS:
            raise ValueError(f"quá {MAX_ROWS} cặp sự kiện; giảm window_s hoặc chọn ít sự kiện hơn")
        for index in range(start, stop):
            end = right[index]["ts"]
            pairs.append({"a": _stamp(ts), "b": _stamp(end), "lag_s": _seconds(ts, end)})
    return {"count": len(pairs), "pairs": pairs, "window_s": window_s}


def threshold_excursions(rows, col, lower=None, upper=None, min_duration_s=0):
    if lower is None and upper is None:
        raise ValueError("cần lower hoặc upper")
    for bound in (lower, upper):
        if bound is not None:
            _number(bound)
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("lower phải ≤ upper")
    minimum = _nonnegative(min_duration_s, "min_duration_s")
    samples = _samples(rows, col)
    excursions = []
    for start, stop, interval in _intervals(samples, lambda v: outside_bounds(_number(v), lower, upper), minimum):
        segment = samples[start:stop]
        if lower is not None and any(value < lower for _, value in segment):
            ts, value = min(segment, key=operator.itemgetter(1))
            interval["lowest"] = {**_stamp(ts), "value": value}
        if upper is not None and any(value > upper for _, value in segment):
            ts, value = max(segment, key=operator.itemgetter(1))
            interval["highest"] = {**_stamp(ts), "value": value}
        excursions.append(interval)
    return _interval_totals(excursions)
