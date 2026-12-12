"""Lưu trữ SQLite (sqlite3 thuần, 1 khoá toàn cục, WAL).

Bảng: agents, tasks, events (log), approvals.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  domain TEXT NOT NULL,
  role TEXT,
  model TEXT,
  profile_path TEXT,
  profile_json TEXT
);
CREATE TABLE IF NOT EXISTS tasks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT NOT NULL,
  domain TEXT NOT NULL DEFAULT 'ai',
  done_criteria TEXT DEFAULT '',
  budget_usd REAL DEFAULT 1.0,
  agent_id TEXT,
  status TEXT NOT NULL,
  runner TEXT NOT NULL DEFAULT 'mock',
  session_id TEXT,
  cost_usd REAL DEFAULT 0,
  workspace TEXT,
  result TEXT,
  error TEXT,
  created_at REAL NOT NULL,
  started_at REAL,
  finished_at REAL
);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER,
  agent_id TEXT,
  ts REAL NOT NULL,
  kind TEXT NOT NULL,
  message TEXT NOT NULL,
  data TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_task ON events(task_id, id);
CREATE TABLE IF NOT EXISTS approvals (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  task_id INTEGER NOT NULL,
  agent_id TEXT,
  ts REAL NOT NULL,
  action TEXT NOT NULL,
  tool_name TEXT,
  tool_input TEXT,
  edit_field TEXT,
  title TEXT NOT NULL,
  why TEXT,
  body TEXT,
  status TEXT NOT NULL DEFAULT 'pending',
  decided_at REAL,
  note TEXT,
  edited_body TEXT
);
CREATE TABLE IF NOT EXISTS iot_review_files (
  task_id INTEGER NOT NULL,
  name TEXT NOT NULL,
  content BLOB NOT NULL,
  PRIMARY KEY (task_id, name)
);
CREATE TABLE IF NOT EXISTS owners (
  id TEXT PRIMARY KEY,
  owner_type TEXT NOT NULL DEFAULT 'visitor',
  label TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS auth_sessions (
  token_hash TEXT PRIMARY KEY,
  owner_id TEXT NOT NULL REFERENCES owners(id) ON DELETE CASCADE,
  owner_type TEXT NOT NULL DEFAULT 'visitor',
  created_at REAL NOT NULL,
  expires_at REAL NOT NULL,
  revoked_at REAL
);
CREATE INDEX IF NOT EXISTS ix_auth_sessions_owner ON auth_sessions(owner_id);
CREATE TABLE IF NOT EXISTS chat_sessions (
  id TEXT PRIMARY KEY,
  owner_id TEXT NOT NULL REFERENCES owners(id) ON DELETE CASCADE,
  title TEXT NOT NULL DEFAULT 'Cuộc trò chuyện mới',
  summary TEXT NOT NULL DEFAULT '',
  active_task_id INTEGER,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_chat_sessions_owner_upd ON chat_sessions(owner_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS chat_messages (
  id TEXT PRIMARY KEY,
  chat_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
  owner_id TEXT NOT NULL REFERENCES owners(id) ON DELETE CASCADE,
  sequence INTEGER NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  client_message_id TEXT,
  tier INTEGER NOT NULL DEFAULT 0,
  used_agent INTEGER NOT NULL DEFAULT 0,
  blocked INTEGER NOT NULL DEFAULT 0,
  disposition TEXT NOT NULL DEFAULT '',
  reason TEXT NOT NULL DEFAULT '',
  task_id INTEGER,
  meta_json TEXT,
  created_at REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_chat_msg_seq ON chat_messages(chat_id, sequence);
CREATE UNIQUE INDEX IF NOT EXISTS ux_chat_client_msg ON chat_messages(chat_id, client_message_id) WHERE client_message_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS chat_sources (
  id TEXT PRIMARY KEY,
  chat_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
  owner_id TEXT NOT NULL REFERENCES owners(id) ON DELETE CASCADE,
  message_id TEXT REFERENCES chat_messages(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  kind TEXT NOT NULL,
  extension TEXT NOT NULL DEFAULT '',
  sha256 TEXT NOT NULL,
  size_bytes INTEGER NOT NULL DEFAULT 0,
  lines INTEGER NOT NULL DEFAULT 0,
  extracted_text TEXT NOT NULL DEFAULT '',
  vision_description TEXT NOT NULL DEFAULT '',
  image_b64 TEXT,
  summary TEXT NOT NULL DEFAULT '',
  provenance_json TEXT,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_chat_sources_chat ON chat_sources(chat_id, owner_id, created_at DESC);
CREATE TABLE IF NOT EXISTS chat_candidates (
  id TEXT PRIMARY KEY,
  chat_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
  owner_id TEXT NOT NULL REFERENCES owners(id) ON DELETE CASCADE,
  message_id TEXT NOT NULL REFERENCES chat_messages(id) ON DELETE CASCADE,
  label TEXT NOT NULL,
  style TEXT NOT NULL DEFAULT 'balanced',
  content TEXT NOT NULL,
  model TEXT NOT NULL DEFAULT '',
  latency_ms REAL NOT NULL DEFAULT 0,
  chosen INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_chat_candidates_msg ON chat_candidates(message_id, label);
CREATE TABLE IF NOT EXISTS chat_feedback (
  id TEXT PRIMARY KEY,
  chat_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
  owner_id TEXT NOT NULL REFERENCES owners(id) ON DELETE CASCADE,
  message_id TEXT NOT NULL REFERENCES chat_messages(id) ON DELETE CASCADE,
  candidate_id TEXT,
  vote_kind TEXT NOT NULL,
  vote TEXT NOT NULL,
  tag TEXT CHECK (tag IS NULL OR tag IN ('wrong_route', 'inaccurate', 'incomplete', 'too_slow', 'bad_format', 'helpful')),
  reason TEXT NOT NULL DEFAULT '',
  trace_id TEXT,
  tier INTEGER,
  routing_tier TEXT,
  mode TEXT,
  model_id TEXT,
  rl_synced INTEGER NOT NULL DEFAULT 0,
  learn_feedback_id INTEGER,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_chat_fb_owner_msg_kind ON chat_feedback(owner_id, message_id, vote_kind);
"""


def _ensure_migrations(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(tasks)").fetchall()}
    for col, col_def in (
        ("owner_id", "TEXT"),
        ("chat_id", "TEXT"),
        ("origin_message_id", "TEXT"),
    ):
        if col not in cols:
            conn.execute(f"ALTER TABLE tasks ADD COLUMN {col} {col_def}")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_tasks_owner ON tasks(owner_id, id DESC)")
    fb_cols = {row[1] for row in conn.execute("PRAGMA table_info(chat_feedback)").fetchall()}
    for col, col_def in (
        ("tag", "TEXT"),
        ("trace_id", "TEXT"),
        ("tier", "INTEGER"),
        ("routing_tier", "TEXT"),
        ("mode", "TEXT"),
        ("model_id", "TEXT"),
    ):
        if col not in fb_cols:
            conn.execute(f"ALTER TABLE chat_feedback ADD COLUMN {col} {col_def}")
    conn.execute("CREATE INDEX IF NOT EXISTS ix_chat_fb_trace ON chat_feedback(trace_id)")


class DB:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=5000")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        _ensure_migrations(self._conn)

    @contextmanager
    def write_transaction(self):
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            with self._conn:
                yield

    # ---- tiện ích chung ----
    def q(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, args).fetchall()]

    def one(self, sql: str, args: tuple = ()) -> dict[str, Any] | None:
        rows = self.q(sql, args)
        return rows[0] if rows else None

    def x(self, sql: str, args: tuple = ()) -> int:
        with self._lock:
            cur = self._conn.execute(sql, args)
            return cur.lastrowid

    def update(self, table: str, row_id: Any, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self.x(f"UPDATE {table} SET {cols} WHERE id=?", (*fields.values(), row_id))

    # ---- events ----
    def add_event(self, task_id: int | None, agent_id: str | None, kind: str, message: str,
                  data: Any = None) -> int:
        return self.x(
            "INSERT INTO events(task_id, agent_id, ts, kind, message, data) VALUES (?,?,?,?,?,?)",
            (task_id, agent_id, time.time(), kind, message,
             json.dumps(data, ensure_ascii=False) if data is not None else None),
        )

    def close(self) -> None:
        """Close the underlying SQLite connection idempotently."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            if not getattr(self, "_closed", False):
                self._closed = True
                conn = getattr(self, "_conn", None)
                if conn is not None:
                    conn.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
