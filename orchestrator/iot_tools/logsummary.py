"""Deterministic summary of a CSV / JSONL time series, so the model can QUOTE exact windows instead of guessing.

`summarize_series(text, thresholds, profile)` returns None when `text` is not a time series (no timestamp column, too few
rows) and otherwise {"lines": [Vietnamese lines], "data": {...}} with, per numeric column (per device when several):
min / max with their timestamps, first and last sample beyond each threshold, number of excursions, the longest
excursion (start -> end, duration, samples) and the sampling interval (median step, largest gap).

Thresholds: the ones the agent passes (`{col: 80}` = upper bound, `{col: [lo, hi]}`, `{col: {"min":..,"max":..}}`) win over
`profile` ({col: (lo, hi)} from the device profile). Pure and read-only: no I/O, no model, no network.
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
from datetime import datetime, timezone
from statistics import median

MAX_ROWS = 300_000
MAX_ENTRIES = 6
TIME_KEYS = ("ts", "timestamp", "time", "datetime", "date", "t", "epoch")
DEVICE_KEYS = ("device_id", "device", "node", "node_id", "sensor", "sensor_id", "id")
SKIP_COLUMNS = {"_line", "line", "seq", "index", "idx", "no", "stt", "id"}


def _num(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        f = float(v)
    elif isinstance(v, str):
        try:
            f = float(v.strip())
        except ValueError:
            return None
    else:
        return None
    return f if math.isfinite(f) else None


def _epoch(raw):
    """(epoch seconds, display string) or None."""
    n = None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        n = float(raw)
    elif isinstance(raw, str) and re.fullmatch(r"\s*-?\d+(?:\.\d+)?\s*", raw):
        n = float(raw)
    if n is not None:
        sec = n / 1000.0 if n > 1e11 else n
        try:
            return sec, datetime.fromtimestamp(sec, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.timestamp(), s


def _dur(s: float) -> str:
    if s < 120:
        return f"{s:g} s"
    if s < 7200:
        return f"{s / 60:.1f} phút"
    return f"{s / 3600:.2f} h"


def _fmt(x: float) -> str:
    return f"{x:.6g}"


def _rows(text: str):
    t = (text or "").lstrip("﻿")
    if not t.strip():
        return []
    out = []
    if t.lstrip().startswith("{"):
        for line in t.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict):
                out.append(r)
            if len(out) >= MAX_ROWS:
                break
    else:
        try:
            for r in csv.DictReader(io.StringIO(t)):
                out.append({k: v for k, v in r.items() if k is not None})
                if len(out) >= MAX_ROWS:
                    break
        except csv.Error:
            return []
    return out


def _pick(keys: list[str], wanted: tuple[str, ...]) -> str | None:
    low = {k.lower(): k for k in keys}
    for w in wanted:
        if w in low:
            return low[w]
    return None


def norm_thresholds(spec) -> dict[str, tuple[float | None, float | None]]:
    """{col: number | [lo, hi] | {"min":..,"max":..}} -> {col: (lo, hi)}; anything unusable is dropped."""
    out: dict[str, tuple[float | None, float | None]] = {}
    if not isinstance(spec, dict):
        return out
    for col, v in spec.items():
        lo = hi = None
        if isinstance(v, dict):
            lo = _num(v.get("min", v.get("lo", v.get("low", v.get("below")))))
            hi = _num(v.get("max", v.get("hi", v.get("high", v.get("above")))))
        elif isinstance(v, (list, tuple)) and len(v) == 2:
            lo, hi = _num(v[0]), _num(v[1])
        else:
            hi = _num(v)
        if lo is not None or hi is not None:
            out[str(col)] = (lo, hi)
    return out


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags) - 1))
    return out


def _excursion(series: list[tuple[float, float, str]], bound: float, upper: bool) -> dict:
    flags = [(v > bound) if upper else (v < bound) for _, v, _ in series]
    runs = _runs(flags)
    if not runs:
        return {"op": ">" if upper else "<", "bound": bound, "count": 0}
    a, b = max(runs, key=lambda r: (series[r[1]][0] - series[r[0]][0], r[1] - r[0]))
    hit = [i for i, f in enumerate(flags) if f]
    return {"op": ">" if upper else "<", "bound": bound, "count": len(runs), "samples": len(hit),
            "first": series[hit[0]][2], "last": series[hit[-1]][2],
            "longest": {"start": series[a][2], "end": series[b][2], "samples": b - a + 1,
                        "duration_s": round(series[b][0] - series[a][0], 3)}}


def summarize_series(text: str, thresholds=None, profile=None, max_entries: int = MAX_ENTRIES, max_chars: int = 760) -> dict | None:
    rows = _rows(text)
    if len(rows) < 3:
        return None
    keys: list[str] = []
    for r in rows[:50]:
        keys += [k for k in r if k not in keys]
    tcol = _pick(keys, TIME_KEYS)
    if tcol is None:
        return None
    dcol = _pick([k for k in keys if k != tcol], DEVICE_KEYS)
    parsed = []
    for r in rows:
        e = _epoch(r.get(tcol))
        if e is not None:
            parsed.append((e, r))
    if len(parsed) < 3 or len(parsed) < 0.8 * len(rows):
        return None
    parsed.sort(key=lambda x: x[0][0])
    cols = [k for k in keys if k != tcol and k != dcol and k.lower() not in SKIP_COLUMNS
            and not k.lower().endswith("_id") and k.lower() not in ("device_type", "unit", "status")]
    numeric = []
    for c in cols:
        vals = [r.get(c) for _, r in parsed if r.get(c) not in (None, "")]
        good = [v for v in vals if _num(v) is not None]
        if len(good) >= 3 and len(good) >= 0.8 * len(vals):
            numeric.append(c)
    if not numeric:
        return None
    thr = {k.lower(): v for k, v in norm_thresholds(thresholds).items()}
    prof = {k.lower(): v for k, v in norm_thresholds(profile).items()}
    user_keys = set(thr)
    series: dict[tuple[str, str], list[tuple[float, float, str]]] = {}
    times: dict[str, list[float]] = {}
    for (t, disp), r in parsed:
        dev = str(r.get(dcol)) if dcol and r.get(dcol) not in (None, "") else ""
        times.setdefault(dev, []).append(t)
        for c in numeric:
            v = _num(r.get(c))
            if v is not None:
                series.setdefault((dev, c), []).append((t, v, disp))
    # sampling interval: median positive step per device, largest gap overall
    steps: list[float] = []
    biggest = (0.0, "", "")
    for dev, ts in times.items():
        dts = sorted(set(ts))
        for a, b in zip(dts, dts[1:]):
            steps.append(b - a)
    first_disp, last_disp = parsed[0][0][1], parsed[-1][0][1]
    step = round(median(steps), 3) if steps else None
    for (dev, c), s in series.items():
        for i in range(1, len(s)):
            g = s[i][0] - s[i - 1][0]
            if g > biggest[0]:
                biggest = (g, s[i - 1][2], s[i][2])
    devices = sorted(d for d in times if d)
    head = (f"Tóm tắt chuỗi thời gian (tính tự động từ file; trích đúng mốc dưới đây, không đoán): {len(parsed)} mẫu"
            + (f", {len(devices)} thiết bị ({', '.join(devices[:3])}{'…' if len(devices) > 3 else ''})" if devices else "")
            + f", từ {first_disp} đến {last_disp}")
    if step:
        head += f", chu kỳ mẫu trung vị {_dur(step)}"
        if biggest[0] > 2.5 * step:
            head += f", khoảng trống lớn nhất {_dur(biggest[0])} ({biggest[1]} -> {biggest[2]})"
    head += "."
    entries = []
    unused = [k for k in thr if k not in {c.lower() for c in numeric}]
    for (dev, c), s in series.items():
        if len(s) < 2:
            continue
        spec = thr.get(c.lower()) or prof.get(c.lower())
        src = "" if c.lower() in user_keys else " (ngưỡng hồ sơ thiết bị)"
        vmin = min(s, key=lambda x: x[1])
        vmax = max(s, key=lambda x: x[1])
        info = {"n": len(s), "min": vmin[1], "min_ts": vmin[2], "max": vmax[1], "max_ts": vmax[2]}
        exc = []
        if spec:
            if spec[1] is not None:
                exc.append(_excursion(s, spec[1], True))
            if spec[0] is not None:
                exc.append(_excursion(s, spec[0], False))
        if exc:
            info["excursions"] = exc
        score = (2 if any(e["count"] for e in exc) else 1 if exc else 0,
                 (vmax[1] - vmin[1]) / (abs(sum(x[1] for x in s) / len(s)) + 1.0))
        text_parts = [f"- {c}{(' [' + dev + ']') if dev and len(devices) > 1 else ''}: min {_fmt(vmin[1])} @ {vmin[2]}, max {_fmt(vmax[1])} @ {vmax[2]}"]
        if exc and src and not any(e["count"] for e in exc):      # profile range respected: one short clause
            lo_b = next((e["bound"] for e in exc if e["op"] == "<"), None)
            hi_b = next((e["bound"] for e in exc if e["op"] == ">"), None)
            text_parts.append(f"trong dải hồ sơ [{'-' if lo_b is None else _fmt(lo_b)}, {'-' if hi_b is None else _fmt(hi_b)}]")
            exc_lines = []
        else:
            exc_lines = exc
        for e in exc_lines:
            b = f"{e['op']} {_fmt(e['bound'])}{src}"
            if not e["count"]:
                text_parts.append(f"không có mẫu {b}")
                continue
            lg = e["longest"]
            span = (f"{lg['start']} -> {lg['end']} ({_dur(lg['duration_s'])}, {lg['samples']} mẫu)" if lg["samples"] > 1
                    else f"1 mẫu tại {lg['start']}")
            text_parts.append(f"{b}: lần đầu {e['first']}, lần cuối {e['last']}, {e['count']} đợt, đợt dài nhất {span}")
        entries.append((score, "; ".join(text_parts), {"device": dev, "column": c, **info}))
    entries.sort(key=lambda x: (-x[0][0], -x[0][1]))
    lines = [head]
    shown = 0
    for _score, line, _info in entries[:max_entries]:
        if sum(len(x) + 1 for x in lines) + len(line) > max_chars and shown:
            break
        lines.append(line)
        shown += 1
    if len(entries) > shown:
        lines.append(f"(+{len(entries) - shown} cột/thiết bị khác không hiển thị; truyền thresholds hoặc đọc evidence.json)")
    if unused:
        lines.append("Ngưỡng cho cột không có trong dữ liệu: " + ", ".join(unused[:3]) + ".")
    data = {"samples": len(parsed), "first_ts": first_disp, "last_ts": last_disp, "interval_s": step,
            "largest_gap_s": round(biggest[0], 3), "devices": devices[:20],
            "columns": [info for _s, _l, info in entries[:20]]}
    return {"lines": lines, "data": data}
