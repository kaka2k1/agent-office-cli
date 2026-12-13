"""Profile-free telemetry diagnosis for real field logs (any device, any column names, common timestamp formats).

The profile-based detectors (iotp_analytics) only see fields declared in a device profile; field logs rarely match one.
This module parses CSV (`,` `;` tab, decimal comma) / JSONL / TSV with ISO (with or without offset), `dd/mm/yyyy HH:MM[:SS]`,
`yyyy/mm/dd ...` or epoch s/ms timestamps, finds the device column, and runs generic, explainable detectors per device
and numeric column:

  duplicate rows, clock jumps (time going backwards), gaps (vs. the median sample interval; "all devices" when shared),
  stuck values (identical run while the device/peers vary), spikes and sentinel values (999.9, -999, 65535...),
  counter resets and unit changes on cumulative counters (energy totals) with the corrected consumption,
  level change by a ~x1000 factor (unit switch), peer offset (a device far from its peers; flags a °F/°C mix-up),
  drift against the peer median, threshold excursions (when thresholds are given).

Every finding carries the device, column, a time window written as in the file (or local time for epoch input) and the
row numbers. Pure: no network, no model. Findings are hypotheses for an engineer to verify, not verdicts.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
from datetime import datetime, timedelta, timezone
from statistics import median

MAX_ROWS = 200_000
TIME_HINTS = ("ts", "timestamp", "time", "datetime", "date_time", "date", "thoi_gian", "thoigian", "ts_ms", "epoch",
              "time_utc", "utc", "local_time", "t", "t_epoch", "ts_epoch", "unix_time", "epoch_time")
DEVICE_HINTS = ("device_id", "device", "deviceid", "node", "node_id", "nodeid", "sensor", "sensor_id", "sensorid", "meter",
                "vi_tri", "vitri", "location", "position", "tag_id", "station_name", "khu_vuc",
                "meter_id", "meterid", "zone", "station", "station_id", "lock", "lock_id", "charger", "charger_id", "evse",
                "pump", "pump_id", "unit", "unit_id", "tag", "client", "client_id", "id", "dev", "site", "room", "kho")
SENTINELS = (999.9, 9999.0, 99999.0, -999.0, -9999.0, -999.9, 65535.0, 32767.0, -32768.0, 6553.5, -127.0, 85.0)
COUNTER_HINTS = ("kwh", "wh", "energy", "total", "counter", "count", "odometer", "volume_total", "nang_luong", "chi_so")
_NUM_RE = re.compile(r"^\s*[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?\s*$")


def _site_tz() -> timezone:
    m = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", os.environ.get("AO_SITE_TZ", "+07:00").strip())
    if not m:
        return timezone(timedelta(hours=7))
    sign = 1 if m.group(1) == "+" else -1
    return timezone(sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3))))


def _num(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        f = float(v)
    else:
        s = str(v).strip()
        if not _NUM_RE.match(s):
            return None
        f = float(s.replace(",", "."))
    return f if math.isfinite(f) else None


def parse_time(raw, tz=None):
    """(epoch seconds, display 'YYYY-MM-DD HH:MM:SS' in the file's own wall clock) or None."""
    tz = tz or _site_tz()
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if re.fullmatch(r"\d{9,13}(\.\d+)?", s):
        n = float(s)
        sec = n / 1000.0 if n > 1e11 else n
        d = datetime.fromtimestamp(sec, tz)
        return sec, d.strftime("%Y-%m-%d %H:%M:%S")
    m = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?)?", s)
    if m:     # dd/mm/yyyy (Vietnamese / European order)
        dd, mm, yy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if mm > 12 and dd <= 12:
            dd, mm = mm, dd
        d = datetime(yy, mm, dd, int(m.group(4) or 0), int(m.group(5) or 0), int(m.group(6) or 0))
        return d.replace(tzinfo=tz).timestamp(), d.strftime("%Y-%m-%d %H:%M:%S")
    m = re.fullmatch(r"(\d{4})/(\d{1,2})/(\d{1,2})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?", s)
    if m:
        d = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4) or 0), int(m.group(5) or 0),
                     int(m.group(6) or 0))
        return d.replace(tzinfo=tz).timestamp(), d.strftime("%Y-%m-%d %H:%M:%S")
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00").replace(" ", "T", 1) if "T" not in s else s.replace("Z", "+00:00"))
    except ValueError:
        return None
    disp = d.strftime("%Y-%m-%d %H:%M:%S")
    if d.tzinfo is None:
        d = d.replace(tzinfo=tz)
    return d.timestamp(), disp


# ----------------------------------------------------------------------------- parsing
def _records(text: str) -> tuple[list[dict], str]:
    t = text.lstrip("﻿")
    if t.lstrip().startswith("{"):
        recs = []
        for line in t.splitlines():
            line = line.strip()
            if line:
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(o, dict):
                    recs.append({str(k): v for k, v in o.items()})
        return recs, "jsonl"
    if t.lstrip().startswith("["):
        try:
            arr = json.loads(t)
            return [{str(k): v for k, v in o.items()} for o in arr if isinstance(o, dict)], "json"
        except json.JSONDecodeError:
            pass
    head = t.splitlines()[0] if t.splitlines() else ""
    delim = max((",", ";", "\t", "|"), key=head.count)
    rows = list(csv.DictReader(io.StringIO(t), delimiter=delim))
    return [{(k or "").strip(): (v.strip() if isinstance(v, str) else v) for k, v in r.items()} for r in rows], \
        {",": "csv", ";": "csv(;)", "\t": "tsv", "|": "psv"}[delim]


def _pick_time(cols, recs):
    low = {c.lower(): c for c in cols}
    for h in TIME_HINTS:
        if h in low:
            return low[h]
    for c in cols:
        if re.search(r"time|date|ts\b|^t$", c.lower()):
            return c
    for c in cols:   # any column whose values parse as times
        vals = [r.get(c) for r in recs[:20] if r.get(c) not in (None, "")]
        if vals and all(parse_time(v) for v in vals) and not all(_num(v) is not None and abs(_num(v)) < 1e9 for v in vals):
            return c
    return None


def _norm_name(c: str) -> str:
    import unicodedata
    c = unicodedata.normalize("NFD", c.replace("đ", "d").replace("Đ", "D"))
    c = "".join(ch for ch in c if unicodedata.category(ch) != "Mn").lower().strip()
    return re.sub(r"[^a-z0-9]+", "_", c).strip("_")


def _pick_device(cols, recs, tcol):
    low = {_norm_name(c): c for c in cols if c != tcol}
    for h in DEVICE_HINTS:
        if h in low:
            c = low[h]
            vals = {str(r.get(c)) for r in recs[:2000]}
            if 1 <= len(vals) <= max(50, len(recs) // 3) and not all(_num(v) is not None for v in vals if v != "None"):
                return c
    best = None
    for c in cols:     # any repeated, low-cardinality TEXT column (location / position / tag) identifies the series
        if c == tcol:
            continue
        vals = [r.get(c) for r in recs[:5000] if r.get(c) not in (None, "")]
        distinct = set(map(str, vals))
        if not vals or any(_num(v) is not None for v in vals) or not (2 <= len(distinct) <= 50):
            continue
        if len(vals) < 3 * len(distinct):        # values must repeat (a free-text note column does not)
            continue
        score = (bool(re.search(r"id$|name$|^vi_?tri|location|position|khu|area|tram|site", _norm_name(c))), -len(distinct))
        if best is None or score > best[0]:
            best = (score, c)
    return best[1] if best else None


def parse(text: str) -> dict:
    recs, fmt = _records(text)
    if not recs:
        raise ValueError("không đọc được dòng dữ liệu nào")
    if len(recs) > MAX_ROWS:
        raise ValueError(f"quá {MAX_ROWS} dòng; chia nhỏ file")
    cols = list(dict.fromkeys(k for r in recs[:50] for k in r))
    tcol = _pick_time(cols, recs)
    if tcol is None:
        raise ValueError(f"không nhận ra cột thời gian; cột có: {cols}")
    dcol = _pick_device(cols, recs, tcol)
    num_cols = []
    for c in cols:
        if c in (tcol, dcol):
            continue
        vals = [r.get(c) for r in recs if r.get(c) not in (None, "")]
        if vals and sum(_num(v) is not None for v in vals) >= 0.9 * len(vals):
            num_cols.append(c)
    rows, bad_t = [], 0
    line0 = 1 if fmt == "jsonl" else 2
    for i, r in enumerate(recs):
        pt = parse_time(r.get(tcol))
        if pt is None:
            bad_t += 1
            continue
        rows.append({"line": i + line0, "t": pt[0], "disp": pt[1], "dev": str(r.get(dcol)) if dcol else "(tất cả)",
                     "v": {c: _num(r.get(c)) for c in num_cols}, "raw_t": str(r.get(tcol))})
    epoch_input = bool(rows) and bool(re.fullmatch(r"\d{9,13}(\.\d+)?", rows[0]["raw_t"].strip()))
    return {"rows": rows, "format": fmt, "time_col": tcol, "device_col": dcol, "num_cols": num_cols,
            "bad_time_rows": bad_t, "epoch_input": epoch_input}


# ----------------------------------------------------------------------------- detectors
def _hm(disp: str, same_day: bool) -> str:
    return disp[11:] if same_day else disp


def _mad(xs):
    if len(xs) < 3:
        return 0.0
    m = median(xs)
    return median(abs(x - m) for x in xs)


def _f(x) -> str:
    return f"{x:.4g}" if abs(x) < 1e5 else f"{x:.6g}"


def _knee(diffs):
    """Onset of a drift: best 'flat, then linear ramp' least-squares fit over candidate knees."""
    n = len(diffs)
    ys = [d[1] for d in diffs]
    best, best_k = None, n // 4
    step = max(1, n // 60)
    for k in range(3, n - 5, step):
        b = sum(ys[:k]) / k
        xs = list(range(n - k))
        r = [y - b for y in ys[k:]]
        sxx = sum(x * x for x in xs) or 1.0
        slope = sum(x * y for x, y in zip(xs, r)) / sxx
        sse = sum((y - b) ** 2 for y in ys[:k]) + sum((y - slope * x) ** 2 for x, y in zip(xs, r))
        if best is None or sse < best:
            best, best_k = sse, k
    return diffs[best_k]


def _context(rows: list[dict], t0: float, t1: float, col: str, binary_cols: list[str]) -> str:
    """State of the on/off (0/1) columns of the same device during [t0, t1], e.g. door open 100 % / compressor 0 %."""
    if not binary_cols:
        return ""
    win = [r for r in rows if t0 <= r["t"] <= t1]
    parts = []
    for c in binary_cols[:4]:
        vals = [r["v"].get(c) for r in win if r["v"].get(c) is not None]
        if vals:
            parts.append(f"{c}=1 ở {100 * sum(vals) / len(vals):.0f}% mẫu")
    return ("; trong lúc vượt: " + ", ".join(parts)) if parts else ""


def outside_bounds(value, lower, upper):
    return value is not None and ((lower is not None and value < lower) or (upper is not None and value > upper))


def matching_runs(values, matches):
    """Yield half-open index ranges for contiguous runs that match a predicate."""
    start = None
    end = 0
    for end, value in enumerate(values, 1):
        if matches(value):
            if start is None:
                start = end - 1
        elif start is not None:
            yield start, end - 1
            start = None
    if start is not None:
        yield start, end


def diagnose(text: str, thresholds: dict | None = None) -> dict:
    P = parse(text)
    rows = P["rows"]
    if len(rows) < 5:
        raise ValueError("quá ít dòng có thời gian hợp lệ")
    same_day = len({r["disp"][:10] for r in rows}) == 1
    W = lambda d: _hm(d, same_day)   # noqa: E731
    by_dev: dict[str, list[dict]] = {}
    for r in rows:                      # keep file order (needed for clock-jump detection)
        by_dev.setdefault(r["dev"], []).append(r)
    F: list[dict] = []

    def add(kind, sev, dev, col, a, b, detail, lines):
        F.append({"kind": kind, "severity": sev, "device": dev, "column": col,
                  "window": [W(a), W(b)] if a is not None else None, "detail": detail, "lines": lines[:6]})

    # sampling interval (per device median of positive steps after sorting)
    steps_all = []
    sorted_dev = {}
    for dev, s in by_dev.items():
        ss = sorted(s, key=lambda r: (r["t"], r["line"]))
        sorted_dev[dev] = ss
        steps_all += [b["t"] - a["t"] for a, b in zip(ss, ss[1:]) if b["t"] > a["t"]]
    interval = median(steps_all) if steps_all else 0.0

    # duplicates
    for dev, s in by_dev.items():
        seen: dict = {}
        for r in s:
            key = (r["t"], tuple(sorted((k, v) for k, v in r["v"].items())))
            if key in seen:
                add("duplicate", "info", dev, "*", r["disp"], r["disp"], f"dòng trùng lặp (giống dòng {seen[key]})",
                    [r["line"], seen[key]])
            else:
                seen[key] = r["line"]
    dups = [f for f in F if f["kind"] == "duplicate"]
    if len(dups) > 3:    # collapse
        F = [f for f in F if f["kind"] != "duplicate"]
        add("duplicate", "info", ", ".join(sorted({d["device"] for d in dups})), "*", None, None,
            f"{len(dups)} dòng trùng lặp hoàn toàn (vd dòng {', '.join(str(d['lines'][0]) for d in dups[:4])})",
            [d["lines"][0] for d in dups])

    # clock jumps (time going backwards in file order) and big forward jumps without missing rows
    for dev, s in by_dev.items():
        for a, b in zip(s, s[1:]):
            if b["t"] < a["t"] - 1 and not (b["t"] == a["t"]):
                add("clock_jump", "warning", dev, "*", a["disp"], b["disp"],
                    f"đồng hồ NHẢY LÙI: sau {W(a['disp'])} là {W(b['disp'])} (lùi {(a['t'] - b['t']) / 60:.0f} phút)",
                    [a["line"], b["line"]])
    cj = [f for f in F if f["kind"] == "clock_jump"]
    if len(cj) > 3:
        F = [f for f in F if f["kind"] != "clock_jump"]
        for dev in sorted({c["device"] for c in cj}):
            mine = [c for c in cj if c["device"] == dev]
            add("clock_jump", "warning", dev, "*", None, None,
                f"{len(mine)} lần đồng hồ nhảy lùi, lần đầu: {mine[0]['detail'].split(': ', 1)[-1]}", mine[0]["lines"])

    # gaps (shared by all devices -> one finding)
    gaps: dict[tuple, list[str]] = {}
    if interval > 0:
        for dev, ss in sorted_dev.items():
            for a, b in zip(ss, ss[1:]):
                d = b["t"] - a["t"]
                if d > 3 * interval and d >= 2 * 60 or (d > 3 * interval and interval < 40):
                    gaps.setdefault((a["disp"], b["disp"], round(d)), []).append(dev)
                    gaps[(a["disp"], b["disp"], round(d))].append(f"#{a['line']},{b['line']}")
    n_dev = len(sorted_dev)
    for (a, b, d), devs_lines in gaps.items():
        devs = [x for x in devs_lines if not x.startswith("#")]
        lines = [int(y) for x in devs_lines if x.startswith("#") for y in x[1:].split(",")]
        who = "TẤT CẢ thiết bị" if n_dev > 1 and len(devs) == n_dev else ", ".join(devs)
        add("gap", "warning", who, "*", a, b,
            f"mất dữ liệu {d / 60:.0f} phút (≈{max(1, round(d / interval) - 1)} mẫu) từ sau {W(a)} đến {W(b)}", lines)

    # per numeric column
    for col in P["num_cols"]:
        series = {dev: [(r["t"], r["v"].get(col), r["disp"], r["line"]) for r in ss if r["v"].get(col) is not None]
                  for dev, ss in sorted_dev.items()}
        file_series = {dev: [(r["t"], r["v"].get(col), r["disp"], r["line"]) for r in ss if r["v"].get(col) is not None]
                       for dev, ss in by_dev.items()}   # counters are judged in file order (a clock jump is not a reset)
        series = {d: s for d, s in series.items() if len(s) >= 5}
        if not series:
            continue
        allv = [x[1] for s in series.values() for x in s]
        is_counter = any(h in col.lower() for h in COUNTER_HINTS) and all(
            sum(b[1] >= a[1] for a, b in zip(s, s[1:])) >= 0.8 * (len(s) - 1) for s in series.values())
        dev_med = {d: median([x[1] for x in s]) for d, s in series.items()}
        spread = max(_mad([x[1] for s in series.values() for x in s]), 1e-9)

        for dev, s in series.items():
            if is_counter:
                s = file_series[dev]
            vals = [x[1] for x in s]
            # sentinel values
            for t, v, disp, ln in s:
                if any(abs(v - z) < 1e-9 for z in SENTINELS) and abs(v - dev_med[dev]) > 10 * max(_mad(vals), 1e-6):
                    add("sentinel", "warning", dev, col, disp, disp, f"{col}={_f(v)} là giá trị lỗi/sentinel điển hình "
                        f"(mức thường ~{_f(dev_med[dev])})", [ln])
            if is_counter:
                for (t0, a, d0, l0), (t1, b, d1, l1) in zip(s, s[1:]):
                    if b < a - max(1e-6, 0.001 * abs(a)):
                        add("counter_reset", "warning", dev, col, d0, d1,
                            f"bộ đếm {col} RESET/giảm {_f(a)} -> {_f(b)} lúc {W(d1)}", [l0, l1])
                incs = [(s[i + 1][1] - s[i][1], i) for i in range(len(s) - 1)]
                pos = [d for d, _ in incs if d >= 0]
                if len(pos) >= 10:   # unit change: increments jump by ~x1000 and stay
                    med_inc = median(pos[: max(5, len(pos) // 3)])
                    for k in range(5, len(incs) - 3):
                        before = median([d for d, _ in incs[max(0, k - 8):k] if d >= 0] or [0])
                        after = median([d for d, _ in incs[k:k + 4] if d >= 0] or [0])
                        if before > 0 and after / before > 300 and med_inc > 0:
                            add("unit_change", "warning", dev, col, s[k + 1][2], s[k + 1][2],
                                f"{col} đổi đơn vị/hệ số từ {W(s[k + 1][2])} (bước tăng ×{after / before:.0f}, ví dụ kWh->Wh)",
                                [s[k + 1][3]])
                            break
                # consumption with resets handled
                total, scale_from = 0.0, None
                for f in F:
                    if f["kind"] == "unit_change" and f["device"] == dev and f["column"] == col:
                        scale_from = f["lines"][0]
                for (_, a, _, la), (_, b, _, lb) in zip(s, s[1:]):
                    if scale_from is not None and lb >= scale_from:
                        break
                    total += (b - a) if b >= a else max(b, 0.0)
                add("counter_total", "info", dev, col, s[0][2], s[-1][2],
                    f"tiêu thụ {col} = {_f(total)} (cộng dồn các bước tăng, sau reset tính từ giá trị mới"
                    + (", dừng ở lúc đổi đơn vị" if scale_from else "") + f"); hiệu cuối-đầu thô = {_f(s[-1][1] - s[0][1])}",
                    [s[0][3], s[-1][3]])
                continue
            # stuck runs
            i = 0
            mad_dev = _mad(vals)
            while i < len(s):
                j = i
                while j + 1 < len(s) and abs(s[j + 1][1] - s[i][1]) < 1e-9:
                    j += 1
                n = j - i + 1
                dur = s[j][0] - s[i][0]
                others_vary = any(_mad([x[1] for x in o]) > 0 for d2, o in series.items() if d2 != dev) or mad_dev > 0
                if n >= 8 and (interval == 0 or dur >= 6 * interval) and others_vary and n < len(s):
                    add("stuck", "warning", dev, col, s[i][2], s[j][2],
                        f"{col} ĐỨNG YÊN ở {_f(s[i][1])} trong {n} mẫu ({dur / 60:.0f} phút) từ {W(s[i][2])} đến {W(s[j][2])}",
                        [s[i][3], s[j][3]])
                i = j + 1
            # spikes (isolated jumps that come back)
            res = []
            for k in range(len(s)):
                nb = [s[q][1] for q in range(max(0, k - 5), min(len(s), k + 6)) if q != k]
                res.append(s[k][1] - median(nb))
            rmad = max(_mad(res), 1e-6)
            for k, r in enumerate(res):
                prv = s[k - 1][1] if k > 0 else None
                nxt = s[k + 1][1] if k + 1 < len(s) else None
                isolated = all(abs(s[k][1] - x) > 0.5 * abs(r) for x in (prv, nxt) if x is not None)
                if isolated and abs(r) > 12 * rmad and abs(r) > 4 * max(spread, 0.05 * abs(dev_med[dev]) + 1e-6) and \
                        not any(f["kind"] == "sentinel" and f["lines"][0] == s[k][3] for f in F):
                    add("spike", "warning", dev, col, s[k][2], s[k][2],
                        f"{col} gai nhọn {_f(s[k][1])} lúc {W(s[k][2])} (lân cận ~{_f(s[k][1] - r)}): nghi nhiễu/đọc lỗi", [s[k][3]])
        # peer offset / unit mismatch
        if len(series) >= 3 and not is_counter:
            for dev, m in dev_med.items():
                peers = [v for d, v in dev_med.items() if d != dev]
                pm = median(peers)
                pspread = max(_mad(peers), 0.02 * abs(pm), 0.5)
                if abs(m - pm) > 6 * pspread:
                    f_to_c = (m - 32) / 1.8
                    hint = (f"; (giá trị-32)/1.8 = {_f(f_to_c)} ≈ nhóm -> có vẻ ghi °F thay vì °C"
                            if abs(f_to_c - pm) < 3 * pspread else "")
                    add("peer_offset", "warning", dev, col, series[dev][0][2], series[dev][-1][2],
                        f"{col} của {dev} lệch hẳn nhóm: trung vị {_f(m)} vs các thiết bị khác ~{_f(pm)} "
                        f"(sai đơn vị/hiệu chuẩn/vị trí?){hint}", [series[dev][0][3]])
        # drift vs peer median (difference trend)
        if len(series) >= 2 and not is_counter:
            grid: dict[float, dict] = {}
            off = {f["device"] for f in F if f["kind"] == "peer_offset" and f["column"] == col}
            for dev, s in series.items():
                if dev in off:
                    continue
                for t, v, disp, ln in s:
                    grid.setdefault(t, {})[dev] = (v, disp, ln)
            cands = []
            for dev, s in series.items():
                if dev in off:
                    continue
                diffs = []
                for t, v, disp, ln in s:
                    others = [x[0] for d2, x in grid.get(t, {}).items() if d2 != dev]
                    if others:
                        diffs.append((t, v - median(others), disp, ln))
                if len(diffs) < 30:
                    continue
                q = len(diffs) // 4
                base = [d[1] for d in diffs[:q]]
                end = [d[1] for d in diffs[-q:]]
                b0, e0 = median(base), median(end)
                noise = max(_mad(base), 1e-6)
                if abs(e0 - b0) > max(5 * noise, 0.03 * abs(dev_med[dev])):
                    # monotone-ish? count sign of successive window medians
                    w = max(5, len(diffs) // 12)
                    meds = [median([d[1] for d in diffs[k:k + w]]) for k in range(0, len(diffs) - w + 1, w)]
                    sign = 1 if e0 > b0 else -1
                    mono = sum((b - a) * sign > -2 * noise for a, b in zip(meds, meds[1:])) >= 0.75 * (len(meds) - 1)
                    jumps = max(abs(b - a) for a, b in zip(meds, meds[1:])) if len(meds) > 1 else 0
                    if mono and jumps < 0.6 * abs(e0 - b0):
                        onset = _knee(diffs)
                        if not any(f["kind"] in ("peer_offset", "stuck") and f["device"] == dev and f["column"] == col for f in F):
                            cands.append((abs(e0 - b0), dev, onset, diffs[-1], b0, e0))
            top = max((c[0] for c in cands), default=0)
            for mag, dev, onset, last, b0, e0 in cands:   # a drifting device also shifts its peers' reference: keep the main one(s)
                if mag >= 0.75 * top:
                    add("drift", "warning", dev, col, onset[2], last[2],
                        f"{col} TRÔI dần so với các thiết bị khác, bắt đầu ước lượng ~{W(onset[2])}: chênh {_f(b0)} -> {_f(e0)} (cuối file)",
                        [onset[3], last[3]])
        # thresholds (excursions: duration + state of the on/off columns during the excursion)
        binary_cols = [c for c in P["num_cols"] if c != col and {r["v"].get(c) for r in rows} - {None} <= {0.0, 1.0}]
        th = (thresholds or {}).get(col)
        if th is not None:
            lo, hi = (None, float(th)) if isinstance(th, (int, float)) else (
                (th[0], th[1]) if isinstance(th, (list, tuple)) and len(th) == 2 else (th.get("min"), th.get("max")))
            for dev, s in series.items():
                for k, stop in matching_runs((sample[1] for sample in s), lambda v: outside_bounds(v, lo, hi)):
                    j = stop - 1
                    v = s[k][1]
                    seg = s[k:stop]
                    peak = max(seg, key=lambda x: abs(x[1] - (hi if hi is not None else lo)))
                    single = len(seg) == 1
                    minutes = (s[j][0] - s[k][0] + (interval or 0)) / 60
                    add("threshold", "info" if single else "critical", dev, col, s[k][2], s[j][2],
                        f"{col} vượt ngưỡng {'>' + _f(hi) if hi is not None and v > hi else '<' + _f(lo)} "
                        f"{len(seg)} mẫu từ {W(s[k][2])} đến {W(s[j][2])} (~{minutes:.0f} phút), "
                        f"đỉnh {_f(peak[1])} lúc {W(peak[2])}"
                        + _context(by_dev.get(dev, []), s[k][0], s[j][0], col, binary_cols)
                        + (" (1 mẫu đơn lẻ: có thể là gai nhiễu, chưa chắc vượt thật)" if single else ""),
                        [s[k][3], s[j][3]])
    order = {"critical": 0, "warning": 1, "info": 2}
    F.sort(key=lambda f: (order[f["severity"]], f["kind"] in ("counter_total",), f["device"]))
    meta = {"rows": len(rows), "devices": sorted(by_dev), "columns": P["num_cols"], "time_col": P["time_col"],
            "device_col": P["device_col"], "format": P["format"], "interval_s": round(interval, 1),
            "first": rows[0]["disp"], "last": max(rows, key=lambda r: r["t"])["disp"], "bad_time_rows": P["bad_time_rows"],
            "time_note": ("timestamp epoch -> giờ địa phương " + os.environ.get("AO_SITE_TZ", "+07:00")) if P["epoch_input"]
            else "giờ hiển thị đúng như ghi trong file"}
    return {"findings": F, "meta": meta}


def summary_lines(res: dict, max_chars: int = 1300) -> list[str]:
    m = res["meta"]
    head = (f"Bộ dò tổng quát (không cần hồ sơ): {m['rows']} dòng {m['format']}, thiết bị [{m['device_col'] or '-'}]: "
            f"{', '.join(m['devices'][:8])}; cột số: {', '.join(m['columns'][:8])}; thời gian [{m['time_col']}] "
            f"{m['first']} → {m['last']} ({m['time_note']}), chu kỳ ~{m['interval_s']:g} s"
            + (f"; {m['bad_time_rows']} dòng không đọc được thời gian" if m["bad_time_rows"] else "") + ".")
    out = [head]
    used = len(head)
    shown = 0
    for f in res["findings"]:
        ln = f"- [{f['severity']}] {f['device']}/{f['column']}: {f['detail']} (dòng {f['lines'][0] if f['lines'] else '-'})"
        if used + len(ln) > max_chars:
            break
        out.append(ln)
        used += len(ln) + 1
        shown += 1
    if shown < len(res["findings"]):
        out.append(f"(+{len(res['findings']) - shown} finding khác trong diagnosis_generic.json)")
    if not res["findings"]:
        out.append("- Không thấy bất thường theo các bộ dò tổng quát.")
    return out
