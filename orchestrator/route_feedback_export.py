"""Anonymous JSONL exporter for task routing feedback (NRF natural-noise testbed).

Reads the Agent Office SQLite database in read-only mode (never runs migrations or task recovery) and outputs one
JSON line per task with hashed task/source identifiers and no real user IDs, emails, chat logs, or attachments.

Required env:
  AO_ROUTE_FEEDBACK_SALT   Secret salt used to hash ``task_id`` and ``source_id``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

from .core import ROOT

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.-]?\d){8,10}(?!\d)")


def _require_salt(salt: str | None = None) -> str:
    val = os.environ.get("AO_ROUTE_FEEDBACK_SALT", "") if salt is None else salt
    if not val:
        raise ValueError("Thiếu biến môi trường AO_ROUTE_FEEDBACK_SALT khi export ẩn danh")
    return val


def _hash_source(salt: str, user_id: str) -> str:
    return hashlib.sha256((salt + user_id).encode("utf-8")).hexdigest()[:12]


def _hash_task(salt: str, task_id: int) -> str:
    return hashlib.sha256(f"{salt}:task:{task_id}".encode("utf-8")).hexdigest()[:12]


def _scrub_text(text: str) -> str:
    return _PHONE_RE.sub("[phone]", _EMAIL_RE.sub("[email]", text))


def _format_task_text(title: str | None, done_criteria: str | None) -> str:
    t = (title or "").strip()
    c = (done_criteria or "").strip()
    raw = f"{t}\nTiêu chí hoàn thành: {c}" if c else t
    return _scrub_text(raw)


def _open_readonly(db_path: str | Path) -> sqlite3.Connection:
    raw = str(db_path)
    if raw == ":memory:":
        conn = sqlite3.connect(":memory:")
    else:
        p = Path(raw).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Không tìm thấy cơ sở dữ liệu: {p}")
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_json(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw:
        try:
            val = json.loads(raw)
            return val if isinstance(val, dict) else {}
        except ValueError:
            return {}
    return {}


def _rows_from_source(source: Any, query: str, args: tuple = ()) -> list[dict]:
    if hasattr(source, "db"):
        source = source.db
    if hasattr(source, "q"):
        return source.q(query, args)
    return [dict(r) for r in source.execute(query, args).fetchall()]


def export_records(source: Any, *, salt: str | None = None, min_ts: float | None = None) -> list[dict]:
    """Build anonymized per-task routing feedback records from a DB, Office, or sqlite3.Connection."""
    eff_salt = _require_salt(salt)
    tasks = _rows_from_source(
        source,
        "SELECT id, title, done_criteria, domain, agent_id, created_at FROM tasks ORDER BY id ASC",
    )
    routing_events = _rows_from_source(
        source,
        "SELECT task_id, agent_id, data FROM events WHERE kind='routing' ORDER BY id ASC",
    )
    route_by_task: dict[int, tuple[str | None, str | None]] = {}
    for ev in routing_events:
        tid = ev.get("task_id")
        if tid is None or tid in route_by_task:
            continue
        parsed = _parse_json(ev.get("data"))
        if "router" in parsed or "via" in parsed or "agent" in parsed:
            route_by_task[int(tid)] = (parsed.get("agent") or ev.get("agent_id"), parsed.get("via"))

    has_fb = bool(_rows_from_source(
        source,
        "SELECT 1 AS ok FROM sqlite_master WHERE type='table' AND name='learn_feedback'",
    ))
    latest_fb: dict[int, dict] = {}
    latest_ver: dict[int, dict] = {}
    if has_fb:
        cols = {r["name"] for r in _rows_from_source(source, "PRAGMA table_info(learn_feedback)")}
        sel_meta = ", meta_json" if "meta_json" in cols else ""
        where_active = " AND superseded_by IS NULL" if "superseded_by" in cols else ""
        fb_rows = _rows_from_source(
            source,
            f"SELECT id, ts, task_id, signal, corrected_output, source_id, verified"
            f"{sel_meta} FROM learn_feedback "
            f"WHERE target_kind='route'{where_active} ORDER BY id ASC",
        )
        for row in fb_rows:
            tid = row.get("task_id")
            if tid is None:
                continue
            tid = int(tid)
            sig = row.get("signal")
            if sig in ("approve", "correction"):
                latest_fb[tid] = row
            elif sig == "outcome" and row.get("verified"):
                latest_ver[tid] = row

    records: list[dict] = []
    for task in tasks:
        tid = int(task["id"])
        routed_agent, router_via = route_by_task.get(tid, (task.get("agent_id"), None))
        if not routed_agent:
            routed_agent = task.get("agent_id")
        fb = latest_fb.get(tid)
        ver = latest_ver.get(tid)
        if router_via is None:
            for src_row in (fb, ver):
                if src_row and "meta_json" in src_row:
                    meta = _parse_json(src_row.get("meta_json"))
                    if meta.get("via"):
                        router_via = meta.get("via")
                        break
        ts = fb["ts"] if fb else (ver["ts"] if ver else task["created_at"])
        if min_ts is not None and (ts is None or float(ts) < float(min_ts)):
            continue
        records.append({
            "task_id_hash": _hash_task(eff_salt, tid),
            "text": _format_task_text(task.get("title"), task.get("done_criteria")),
            "domain": task.get("domain"),
            "routed_agent": routed_agent,
            "router_via": router_via,
            "fb_agent": fb.get("corrected_output") if fb else None,
            "fb_signal": fb.get("signal") if fb else None,
            "source_hash": _hash_source(eff_salt, fb["source_id"]) if fb else None,
            "verified_agent": ver.get("corrected_output") if ver else None,
            "ts": ts,
        })
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Xuất JSONL ẩn danh feedback định tuyến cho testbed NRF")
    ap.add_argument("--db", help="Đường dẫn file SQLite Agent Office (mặc định AO_DB hoặc data/agent_office.db)")
    ap.add_argument("--min-ts", type=float, default=None, help="Chỉ xuất bản ghi có ts >= min-ts")
    ap.add_argument("--out", help="File JSONL đầu ra (mặc định stdout)")
    args = ap.parse_args(argv)

    db_path = args.db or os.environ.get("AO_DB") or str(ROOT / "data" / "agent_office.db")
    try:
        salt = _require_salt()
        conn = _open_readonly(db_path)
    except (ValueError, FileNotFoundError, sqlite3.Error) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 2
    try:
        rows = export_records(conn, salt=salt, min_ts=args.min_ts)
    finally:
        conn.close()

    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    payload = ("\n".join(lines) + "\n") if lines else ""
    if args.out and args.out != "-":
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
