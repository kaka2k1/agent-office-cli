"""Ingest real bench telemetry (EVSE_01 / ESP32-S3) into the platform's wide rows (read-only).

Sources:
  * session CSV exported by the bench tool, e.g. temperature_phase1_<date>.csv:
      sample_index,database_id,timestamp,elapsed_seconds,temperature_C,sensor_ok,status,fault,
      voltage_V,current_A,power_W,scenario,received_at
  * protection-simulator CSVs (results/{NORMAL,OVER_*,SENSOR_ERROR,WIFI_LOSS}.csv): time column in seconds
    (0.1 s steps) instead of an ISO timestamp -> ts = --t0 + time; column names matched through ALIASES
  * the receiver's SQLite DB (table `telemetry`, one row per MQTT message; payload fields device_id, session_id,
    timestamp, voltage, current, power, energy, temperature, status, sensor_ok (0/1), contactor_command (0/1),
    fault, scenario + received_at, see BAO_CAO_PHASE_01 ch. 6). Opened read-only; only known telemetry columns
    are selected.

Output rows: {"ts": UTC ISO "Z", "device_id", "temperature_c", "sensor_ok", "voltage_v", "current_a", "power_w",
"energy_kwh", "contactor_cmd", "status", "fault", "scenario", "session_id", "db_id", "src_line"} (missing source
columns are left out). Semantics enforced: sensor_ok false -> temperature_c null (the firmware never keeps a
stale reading); NaN / empty -> null. `src_line` is the line number in the source CSV (or the SQLite row id) so
findings on the JSONL can be traced back to the original evidence.

CLI:
  python -m orchestrator.iotp_ingest session.csv --out telemetry.jsonl [--device-id EVSE_01] [--t0 ISO]
  python -m orchestrator.iotp_ingest receiver.db --out telemetry.jsonl --device-id EVSE_01 --since ... --until ...
"""
from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

# canonical field -> accepted source column names (compared case-insensitively)
ALIASES = {
    "ts": ["timestamp", "ts", "time_iso", "datetime"],
    "elapsed_s": ["elapsed_seconds", "elapsed_s", "time_s", "t_s", "time", "t", "elapsed"],
    "device_id": ["device_id", "device", "evse_id"],
    "temperature_c": ["temperature_c", "temperature", "temp_c", "temp", "temperature_degc"],
    "sensor_ok": ["sensor_ok", "sensor_valid"],
    "voltage_v": ["voltage_v", "voltage", "u_v"],
    "current_a": ["current_a", "current", "i_a"],
    "power_w": ["power_w", "power", "p_w"],
    "energy_kwh": ["energy_kwh", "energy"],
    "contactor_cmd": ["contactor_command", "contactor_cmd", "contactor", "relay_cmd"],
    "wifi_ok": ["wifi_ok"],
    "status": ["status", "state"],
    "fault": ["fault", "fault_code", "fault_reason"],
    "scenario": ["scenario", "case"],
    "session_id": ["session_id"],
    "db_id": ["database_id", "db_id", "id"],
    "received_at": ["received_at"],
}
NUMERIC = ("temperature_c", "voltage_v", "current_a", "power_w", "energy_kwh")
FLAGS = ("sensor_ok", "contactor_cmd", "wifi_ok")
TEXT = ("status", "fault", "scenario", "session_id")
DEFAULT_T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _colmap(header: list[str]) -> dict[str, str]:
    low = {h.strip().lower(): h for h in header if h is not None}
    out = {}
    for canon, names in ALIASES.items():
        for n in names:
            if n in low:
                out[canon] = low[n]
                break
    return out


def _float(v):
    if v is None:
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        x = float(v)
    else:
        s = str(v).strip()
        if s == "" or s.lower() in ("null", "none", "nan", "na"):
            return None
        try:
            x = float(s)
        except ValueError:
            return None
    return x if math.isfinite(x) else None


def _flag(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return 1 if v else 0
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on", "1.0"):
        return 1
    if s in ("0", "false", "no", "off", "0.0"):
        return 0
    return None


def _iso_utc(t: datetime) -> str:
    t = t.astimezone(timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%S") + (f".{t.microsecond // 1000:03d}" if t.microsecond else "") + "Z"


def _ts(v) -> datetime:
    d = datetime.fromisoformat(str(v).strip().replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError(f"timestamp thiếu múi giờ: {v} (firmware EVSE_01 gửi +07:00)")
    return d


def normalize(rec: dict, cm: dict[str, str], device_id: str | None, t0: datetime, src_line: int) -> dict:
    get = (lambda k: rec.get(cm[k]) if k in cm else None)
    if "ts" in cm and get("ts") not in (None, ""):
        ts = _ts(get("ts"))
    elif "elapsed_s" in cm and _float(get("elapsed_s")) is not None:
        ts = t0 + timedelta(seconds=_float(get("elapsed_s")))
    else:
        raise ValueError(f"dòng {src_line}: không có timestamp hoặc cột thời gian (s)")
    out: dict = {"ts": _iso_utc(ts), "device_id": str(get("device_id") or device_id or "EVSE_01")}
    for k in NUMERIC:
        if k in cm:
            out[k] = _float(get(k))
    for k in FLAGS:
        if k in cm:
            out[k] = _flag(get(k))
    for k in TEXT:
        if k in cm and get(k) not in (None, ""):
            out[k] = str(get(k)).strip()
    if "db_id" in cm and _float(get("db_id")) is not None:
        out["db_id"] = int(_float(get("db_id")))
    if "received_at" in cm and get("received_at"):
        out["received_at"] = str(get("received_at"))
    if out.get("sensor_ok") == 0 and "temperature_c" in out:
        out["temperature_c"] = None  # firmware semantics: invalid reading is null, never a stale value
    out["src_line"] = src_line
    return out


def ingest_csv(path: str | Path, device_id: str | None = None, t0: datetime | None = None) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8-sig")  # the bench tool writes a UTF-8 BOM
    reader = csv.DictReader(io.StringIO(text))
    cm = _colmap(reader.fieldnames or [])
    if "ts" not in cm and "elapsed_s" not in cm:
        raise ValueError(f"{path}: không nhận ra cột thời gian; cột có: {reader.fieldnames}")
    return [normalize(r, cm, device_id, t0 or DEFAULT_T0, i) for i, r in enumerate(reader, 2)]


SQLITE_COLUMNS = ("id", "device_id", "session_id", "timestamp", "voltage", "current", "power", "energy",
                  "temperature", "status", "sensor_ok", "contactor_command", "fault", "scenario", "received_at")


def _refuse_platform_db(p: Path) -> None:
    """Never read the orchestrator's own database (approvals, audit, operator data) through this helper."""
    from .iotp_registry import ROOT
    data_dir = (ROOT / "data").resolve()
    if p.name.startswith("agent_office") or data_dir in p.parents:
        raise PermissionError(f"{p}: không đọc DB của Agent Office qua iotp_ingest")


def ingest_sqlite(path: str | Path, device_id: str | None = "EVSE_01", since: str | None = None,
                  until: str | None = None, table: str = "telemetry", limit: int = 500_000) -> list[dict]:
    p = Path(path).resolve()
    _refuse_platform_db(p)
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({json.dumps(table)})")]
        if not cols:
            raise ValueError(f"{path}: không có bảng {table!r}")
        use = [c for c in cols if c.lower() in SQLITE_COLUMNS]
        if not any(c.lower() == "timestamp" for c in use):
            raise ValueError(f"{path}: bảng {table} không có cột timestamp; cột: {cols}")
        where, args = [], []
        dcol = next((c for c in use if c.lower() == "device_id"), None)
        if device_id and dcol:
            where.append(f'"{dcol}" = ?')
            args.append(device_id)
        tcol = next(c for c in use if c.lower() == "timestamp")
        order = next((c for c in use if c.lower() == "id"), tcol)
        q = (f'SELECT {", ".join(chr(34) + c + chr(34) for c in use)} FROM "{table}"'
             + (" WHERE " + " AND ".join(where) if where else "") + f' ORDER BY "{order}" LIMIT {int(limit)}')
        rows = con.execute(q, args).fetchall()
    finally:
        con.close()
    cm = _colmap(use)
    out = []
    lo = _ts(since) if since else None
    hi = _ts(until) if until else None
    for r in rows:
        rec = dict(zip(use, r))
        line = int(rec.get(cm.get("db_id", ""), 0) or 0)
        row = normalize(rec, cm, device_id, DEFAULT_T0, line)
        t = _ts(row["ts"].replace("Z", "+00:00"))
        if (lo and t < lo) or (hi and t > hi):
            continue
        out.append(row)
    return out


def ingest(path: str | Path, device_id: str | None = None, t0: str | None = None, since: str | None = None,
           until: str | None = None) -> list[dict]:
    p = Path(path)
    if p.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        return ingest_sqlite(p, device_id or "EVSE_01", since, until)
    return ingest_csv(p, device_id, _ts(t0) if t0 else None)


def looks_like_bench(path: str | Path) -> bool:
    """True if `path` is a SQLite DB or a CSV without the platform's ts/device_id columns."""
    p = Path(path)
    if p.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        return True
    if p.suffix.lower() != ".csv":
        return False
    with open(p, encoding="utf-8-sig") as fh:
        header = [h.strip().lower() for h in (fh.readline().split(","))]
    return not ("ts" in header and "device_id" in header)


def write_jsonl(rows: list[dict], out: str | Path) -> None:
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Chuyển CSV/SQLite của bàn thử EVSE_01 sang dòng telemetry chuẩn (chỉ đọc)")
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device-id")
    ap.add_argument("--t0", help="mốc ISO cho CSV chỉ có cột thời gian (s), vd 2026-11-08T12:00:00+07:00")
    ap.add_argument("--since")
    ap.add_argument("--until")
    a = ap.parse_args(argv)
    rows = ingest(a.input, a.device_id, a.t0, a.since, a.until)
    write_jsonl(rows, a.out)
    inv = sum(1 for r in rows if r.get("sensor_ok") == 0 or ("temperature_c" in r and r["temperature_c"] is None))
    faults = sorted({r.get("fault") for r in rows if r.get("fault") not in (None, "NONE")})
    print(json.dumps({"rows": len(rows), "out": a.out, "invalid_temperature_samples": inv, "fault_codes": faults,
                      "first_ts": rows[0]["ts"] if rows else None, "last_ts": rows[-1]["ts"] if rows else None},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
