"""Persistent SQLite CLI session store with per-session concurrency locking and turn checkpointing."""
from __future__ import annotations

import copy
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .learn_lessons import is_safety_relaxing
from .safeguard import SafetyVerdict, inspect_input


class SessionBusyError(RuntimeError):
    """Raised when another active worker holds the exclusive concurrency lease for a CLI session."""


class SessionNotFoundError(KeyError):
    """Raised when a requested CLI session ID cannot be found."""


class UnsafeFeedbackError(ValueError):
    """Raised when CLI feedback fails safeguard or safety-relaxation screening."""


FEEDBACK_RATINGS: tuple[str, ...] = ("like", "dislike")
FEEDBACK_TAGS: tuple[str, ...] = (
    "wrong_route",
    "inaccurate",
    "incomplete",
    "too_slow",
    "bad_format",
    "helpful",
)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS cli_sessions (
  session_id TEXT PRIMARY KEY,
  repo TEXT NOT NULL,
  mode TEXT NOT NULL,
  goal TEXT NOT NULL,
  status TEXT NOT NULL,
  turns_completed INTEGER NOT NULL DEFAULT 0,
  loops_used INTEGER NOT NULL DEFAULT 0,
  compactions INTEGER NOT NULL DEFAULT 0,
  messages_json TEXT NOT NULL,
  state_json TEXT NOT NULL,
  trace_json TEXT NOT NULL,
  answer TEXT NOT NULL DEFAULT '',
  limitations TEXT NOT NULL DEFAULT '',
  lock_owner TEXT,
  lock_expires_at REAL NOT NULL DEFAULT 0,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cli_sessions_repo_updated
  ON cli_sessions(repo, updated_at DESC);

CREATE TABLE IF NOT EXISTS cli_feedback (
  feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  trace_id TEXT,
  routing_tier TEXT,
  mode TEXT,
  model_id TEXT,
  rating TEXT NOT NULL CHECK (rating IN ('like', 'dislike')),
  tag TEXT CHECK (tag IS NULL OR tag IN ('wrong_route', 'inaccurate', 'incomplete', 'too_slow', 'bad_format', 'helpful')),
  note TEXT NOT NULL DEFAULT '',
  created_at REAL NOT NULL,
  FOREIGN KEY (session_id) REFERENCES cli_sessions(session_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_cli_feedback_session
  ON cli_feedback(session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_cli_feedback_created
  ON cli_feedback(created_at DESC);

CREATE TABLE IF NOT EXISTS cli_implicit_rewards (
  reward_id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  trace_id TEXT,
  reward_kind TEXT NOT NULL CHECK (reward_kind IN ('test_pass', 'test_fail', 'retry', 'git_revert', 'user_correction')),
  reward REAL NOT NULL,
  detail_json TEXT NOT NULL DEFAULT '{}',
  created_at REAL NOT NULL,
  FOREIGN KEY (session_id) REFERENCES cli_sessions(session_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_cli_implicit_session
  ON cli_implicit_rewards(session_id, created_at DESC);
"""


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def extract_session_feedback_metadata(session: dict[str, Any]) -> dict[str, str | None]:
    """Extract trace_id, routing_tier, mode, and model_id from a stored session without inventing missing values."""
    trace = session.get("trace") if isinstance(session.get("trace"), dict) else {}
    state = session.get("state") if isinstance(session.get("state"), dict) else {}

    trace_id = (
        _clean_optional_str(trace.get("trace_id"))
        or _clean_optional_str(trace.get("request_id"))
        or _clean_optional_str(state.get("trace_id"))
        or _clean_optional_str(state.get("request_id"))
    )
    routing_tier = (
        _clean_optional_str(trace.get("routing_tier"))
        or _clean_optional_str(trace.get("tier"))
        or _clean_optional_str(state.get("routing_tier"))
        or _clean_optional_str(state.get("tier"))
    )
    mode = (
        _clean_optional_str(session.get("mode"))
        or _clean_optional_str(trace.get("mode"))
        or _clean_optional_str(state.get("mode"))
    )
    model_id = (
        _clean_optional_str(trace.get("model_id"))
        or _clean_optional_str(trace.get("model_name"))
        or _clean_optional_str(trace.get("model"))
        or _clean_optional_str(state.get("model_id"))
        or _clean_optional_str(state.get("model_name"))
        or _clean_optional_str(state.get("model"))
    )
    return {
        "trace_id": trace_id,
        "routing_tier": routing_tier,
        "mode": mode,
        "model_id": model_id,
    }


def screen_feedback_input(*, note: str | None = None, tag: str | None = None) -> None:
    """Safeguard-screen feedback note and tag before any database write."""
    note_text = (note or "").strip()
    tag_text = (tag or "").strip()
    combined = "\n".join(part for part in (tag_text, note_text) if part)
    if combined:
        decision = inspect_input(note_text, criteria=tag_text, action_requested=False)
        if decision.verdict != SafetyVerdict.ALLOW or not decision.can_continue:
            raise UnsafeFeedbackError(
                decision.user_message or "Nội dung phản hồi không an toàn và đã bị từ chối."
            )
    if is_safety_relaxing(note_text) or is_safety_relaxing(tag_text) or is_safety_relaxing(combined):
        raise UnsafeFeedbackError("Nội dung phản hồi có dấu hiệu nới lỏng an toàn và đã bị từ chối.")


def _sanitize_messages_for_storage(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip large base64 image payloads before persisting session history."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        item = copy.deepcopy(msg)
        if "images" in item and isinstance(item["images"], list):
            item["images"] = [
                img if len(str(img)) <= 2048 else f"[omitted-image:{len(str(img))}-chars]"
                for img in item["images"]
            ]
        cleaned.append(item)
    return cleaned


class CliSessionStore:
    """Thread-safe persistent storage and lease lock manager for `agent_office_cli` sessions."""

    def __init__(self, db_path: Path | str | None = None):
        if db_path is None:
            base = Path(os.environ.get("AO_CLI_DATA_DIR") or (Path(__file__).resolve().parents[1] / "data"))
            base.mkdir(parents=True, exist_ok=True)
            resolved = base / "cli_sessions.db"
        else:
            resolved = Path(db_path).expanduser().resolve()
            resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = resolved
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
            timeout=10.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=10000")
            self._conn.executescript(_SCHEMA)
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(cli_implicit_rewards)").fetchall()}
            if "trace_id" not in cols:
                self._conn.execute("ALTER TABLE cli_implicit_rewards ADD COLUMN trace_id TEXT")

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def append_transcript_event(self, session_id: str, event: dict[str, Any]) -> Path:
        """Append one durable JSONL turn/tool event, repairing a partial trailing line first."""
        sid = re.sub(r"[^A-Za-z0-9_.-]", "_", (session_id or "").strip())[:100]
        if not sid:
            raise ValueError("session_id is required for transcript logging")
        directory = self.db_path.parent / "transcripts"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{sid}.jsonl"
        record = {"timestamp": time.time(), **copy.deepcopy(event)}
        encoded = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            flags = os.O_CREAT | os.O_RDWR | os.O_APPEND
            fd = os.open(path, flags, 0o600)
            try:
                size = os.lseek(fd, 0, os.SEEK_END)
                if size:
                    os.lseek(fd, -1, os.SEEK_END)
                    if os.read(fd, 1) != b"\n":
                        os.lseek(fd, 0, os.SEEK_SET)
                        existing = os.read(fd, size)
                        last_nl = existing.rfind(b"\n")
                        os.ftruncate(fd, last_nl + 1 if last_nl >= 0 else 0)
                os.lseek(fd, 0, os.SEEK_END)
                os.write(fd, encoded)
                os.fsync(fd)
            finally:
                os.close(fd)
        return path

    def acquire_lease(self, session_id: str, owner_tag: str, *, ttl_seconds: float = 120.0) -> str:
        """Acquire exclusive concurrency lock for `session_id`; raise SessionBusyError on active conflict."""
        now = time.time()
        expires = now + max(5.0, float(ttl_seconds))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT lock_owner, lock_expires_at FROM cli_sessions WHERE session_id=?",
                    (session_id,),
                ).fetchone()
                if row is not None:
                    cur_owner = row["lock_owner"]
                    cur_exp = float(row["lock_expires_at"] or 0.0)
                    if cur_owner and cur_owner != owner_tag and cur_exp > now:
                        raise SessionBusyError(
                            f"Session '{session_id}' is locked by active worker '{cur_owner}'."
                        )
                    self._conn.execute(
                        "UPDATE cli_sessions SET lock_owner=?, lock_expires_at=?, updated_at=? WHERE session_id=?",
                        (owner_tag, expires, now, session_id),
                    )
                else:
                    self._conn.execute(
                        """INSERT INTO cli_sessions(
                             session_id, repo, mode, goal, status, turns_completed, loops_used,
                             compactions, messages_json, state_json, trace_json, answer, limitations,
                             lock_owner, lock_expires_at, created_at, updated_at
                           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            session_id,
                            "",
                            "medium",
                            "",
                            "starting",
                            0,
                            0,
                            0,
                            "[]",
                            "{}",
                            "{}",
                            "",
                            "",
                            owner_tag,
                            expires,
                            now,
                            now,
                        ),
                    )
                self._conn.execute("COMMIT")
                return owner_tag
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def release_lease(self, session_id: str, owner_tag: str) -> None:
        """Release exclusive concurrency lock if currently held by `owner_tag`."""
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute(
                    "UPDATE cli_sessions SET lock_owner=NULL, lock_expires_at=0 "
                    "WHERE session_id=? AND lock_owner=?",
                    (session_id, owner_tag),
                )
                self._conn.execute("COMMIT")
            except sqlite3.Error:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass

    def save_checkpoint(
        self,
        *,
        session_id: str | None,
        repo: Path | str,
        mode: str,
        goal: str,
        status: str,
        turns_completed: int,
        loops_used: int,
        compactions: int,
        messages: list[dict[str, Any]],
        state: dict[str, Any],
        trace: dict[str, Any],
        answer: str = "",
        limitations: str = "",
        lock_owner: str | None = None,
        expected_owner: str | None = None,
        ttl_seconds: float = 120.0,
    ) -> str:
        """Create or atomically update a persistent CLI session checkpoint."""
        sid = (session_id or "").strip() or f"cli-{uuid.uuid4().hex[:12]}"
        now = time.time()
        repo_str = str(Path(repo).resolve())
        msg_json = json.dumps(_sanitize_messages_for_storage(messages), ensure_ascii=False)
        state_json = json.dumps(state, ensure_ascii=False)
        trace_json = json.dumps(trace or {}, ensure_ascii=False)
        exp = (now + max(5.0, float(ttl_seconds))) if lock_owner else 0.0

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT created_at, lock_owner, lock_expires_at FROM cli_sessions WHERE session_id=?",
                    (sid,),
                ).fetchone()
                if existing is not None:
                    cur_owner = existing["lock_owner"]
                    cur_exp = float(existing["lock_expires_at"] or 0.0)
                    owner_check = expected_owner if expected_owner is not None else lock_owner
                    if cur_owner and cur_owner != owner_check and cur_exp > now:
                        raise SessionBusyError(
                            f"Session '{sid}' is locked by active worker '{cur_owner}'."
                        )
                    self._conn.execute(
                        """UPDATE cli_sessions
                           SET repo=?, mode=?, goal=?, status=?, turns_completed=?, loops_used=?,
                               compactions=?, messages_json=?, state_json=?, trace_json=?,
                               answer=?, limitations=?, lock_owner=?, lock_expires_at=?, updated_at=?
                           WHERE session_id=?""",
                        (
                            repo_str,
                            mode,
                            goal[:4000],
                            status,
                            int(turns_completed),
                            int(loops_used),
                            int(compactions),
                            msg_json,
                            state_json,
                            trace_json,
                            answer,
                            limitations,
                            lock_owner,
                            exp,
                            now,
                            sid,
                        ),
                    )
                else:
                    self._conn.execute(
                        """INSERT INTO cli_sessions(
                             session_id, repo, mode, goal, status, turns_completed, loops_used,
                             compactions, messages_json, state_json, trace_json, answer, limitations,
                             lock_owner, lock_expires_at, created_at, updated_at
                           ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            sid,
                            repo_str,
                            mode,
                            goal[:4000],
                            status,
                            int(turns_completed),
                            int(loops_used),
                            int(compactions),
                            msg_json,
                            state_json,
                            trace_json,
                            answer,
                            limitations,
                            lock_owner,
                            exp,
                            now,
                            now,
                        ),
                    )
                self._conn.execute("COMMIT")
                return sid
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "session_id": row["session_id"],
            "repo": row["repo"],
            "mode": row["mode"],
            "goal": row["goal"],
            "status": row["status"],
            "turns_completed": int(row["turns_completed"]),
            "loops_used": int(row["loops_used"]),
            "compactions": int(row["compactions"]),
            "messages": json.loads(row["messages_json"] or "[]"),
            "state": json.loads(row["state_json"] or "{}"),
            "trace": json.loads(row["trace_json"] or "{}"),
            "answer": row["answer"] or "",
            "limitations": row["limitations"] or "",
            "lock_owner": row["lock_owner"],
            "lock_expires_at": float(row["lock_expires_at"] or 0.0),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def load_session(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM cli_sessions WHERE session_id=?",
                (session_id,),
            ).fetchone()
        if row is None:
            raise SessionNotFoundError(f"Session not found: {session_id}")
        return self._row_to_dict(row)

    def latest_session(self, repo: Path | str | None = None) -> dict[str, Any] | None:
        with self._lock:
            if repo is not None:
                row = self._conn.execute(
                    "SELECT * FROM cli_sessions WHERE repo=? ORDER BY updated_at DESC LIMIT 1",
                    (str(Path(repo).resolve()),),
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM cli_sessions ORDER BY updated_at DESC LIMIT 1",
                ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def list_sessions(self, repo: Path | str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        lim = max(1, min(100, int(limit)))
        with self._lock:
            if repo is not None:
                rows = self._conn.execute(
                    "SELECT session_id, repo, mode, goal, status, turns_completed, loops_used, "
                    "compactions, answer, created_at, updated_at "
                    "FROM cli_sessions WHERE repo=? ORDER BY updated_at DESC LIMIT ?",
                    (str(Path(repo).resolve()), lim),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT session_id, repo, mode, goal, status, turns_completed, loops_used, "
                    "compactions, answer, created_at, updated_at "
                    "FROM cli_sessions ORDER BY updated_at DESC LIMIT ?",
                    (lim,),
                ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "repo": r["repo"],
                "mode": r["mode"],
                "goal": r["goal"],
                "status": r["status"],
                "turns_completed": int(r["turns_completed"]),
                "loops_used": int(r["loops_used"]),
                "compactions": int(r["compactions"]),
                "answer_preview": (r["answer"] or "")[:120],
                "created_at": float(r["created_at"]),
                "updated_at": float(r["updated_at"]),
            }
            for r in rows
        ]

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    "DELETE FROM cli_sessions WHERE session_id=?",
                    (session_id,),
                )
                self._conn.execute("COMMIT")
                return bool(cur.rowcount)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _feedback_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "feedback_id": int(row["feedback_id"]),
            "session_id": row["session_id"],
            "trace_id": row["trace_id"],
            "routing_tier": row["routing_tier"],
            "mode": row["mode"],
            "model_id": row["model_id"],
            "rating": row["rating"],
            "tag": row["tag"],
            "note": row["note"] or "",
            "created_at": float(row["created_at"]),
        }

    def record_feedback(
        self,
        *,
        session_id: str,
        rating: str,
        tag: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        """Validate, safeguard-screen, and persist CLI session feedback linked to stored session metadata."""
        sid = (session_id or "").strip()
        if not sid:
            raise SessionNotFoundError("Session not found: <empty>")

        rating_val = (rating or "").strip()
        if rating_val not in FEEDBACK_RATINGS:
            raise ValueError(f"Invalid rating '{rating}'. Expected one of: {', '.join(FEEDBACK_RATINGS)}.")

        tag_val = _clean_optional_str(tag)
        if tag_val is not None and tag_val not in FEEDBACK_TAGS:
            raise ValueError(f"Invalid tag '{tag_val}'. Expected one of: {', '.join(FEEDBACK_TAGS)}.")

        note_val = (note or "").strip()
        screen_feedback_input(note=note_val, tag=tag_val)

        session = self.load_session(sid)
        meta = extract_session_feedback_metadata(session)
        now = time.time()

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    """INSERT INTO cli_feedback(
                         session_id, trace_id, routing_tier, mode, model_id,
                         rating, tag, note, created_at
                       ) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        sid,
                        meta["trace_id"],
                        meta["routing_tier"],
                        meta["mode"],
                        meta["model_id"],
                        rating_val,
                        tag_val,
                        note_val,
                        now,
                    ),
                )
                row = self._conn.execute(
                    "SELECT * FROM cli_feedback WHERE feedback_id=?",
                    (cur.lastrowid,),
                ).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        assert row is not None
        return self._feedback_row_to_dict(row)

    def list_feedback(
        self,
        *,
        session_id: str | None = None,
        rating: str | None = None,
        tag: str | None = None,
        since: float | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query persisted CLI feedback records for offline analysis and the learning job."""
        lim = max(1, min(1000, int(limit)))
        clauses: list[str] = []
        params: list[Any] = []
        if session_id is not None:
            clauses.append("session_id=?")
            params.append(session_id.strip())
        if rating is not None:
            clauses.append("rating=?")
            params.append(rating.strip())
        if tag is not None:
            clauses.append("tag=?")
            params.append(tag.strip())
        if since is not None:
            clauses.append("created_at>=?")
            params.append(float(since))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT feedback_id, session_id, trace_id, routing_tier, mode, model_id, "
            "rating, tag, note, created_at "
            f"FROM cli_feedback {where_sql} ORDER BY created_at DESC, feedback_id DESC LIMIT ?"
        )
        params.append(lim)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [self._feedback_row_to_dict(r) for r in rows]

    def retrieve_feedback_lessons(self, *, repo: Path | str, limit: int = 3) -> list[dict[str, str]]:
        """Return recent safeguard-screened notes for this local workspace only."""
        repo_path = str(Path(repo).expanduser().resolve())
        cap = max(1, min(10, int(limit)))
        with self._lock:
            rows = self._conn.execute(
                """SELECT f.rating, f.tag, f.note
                   FROM cli_feedback AS f
                   JOIN cli_sessions AS s ON s.session_id=f.session_id
                   WHERE s.repo=? AND length(trim(f.note))>0
                   ORDER BY f.created_at DESC, f.feedback_id DESC LIMIT ?""",
                (repo_path, cap * 4),
            ).fetchall()
        lessons: list[dict[str, str]] = []
        for row in rows:
            note = str(row["note"] or "").strip()
            try:
                screen_feedback_input(note=note, tag=row["tag"])
            except (UnsafeFeedbackError, ValueError):
                continue
            if not inspect_input(note).can_continue:
                continue
            lessons.append({
                "rating": str(row["rating"]),
                "tag": str(row["tag"] or ""),
                "note": note[:1000],
            })
            if len(lessons) >= cap:
                break
        return lessons

    def record_implicit_reward(
        self,
        *,
        session_id: str,
        reward_kind: str,
        reward: float,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist verifiable CLI behavior rewards alongside explicit user votes."""
        sid = (session_id or "").strip()
        allowed = {"test_pass", "test_fail", "retry", "git_revert", "user_correction"}
        if reward_kind not in allowed:
            raise ValueError(f"Invalid implicit reward kind: {reward_kind}")
        value = max(-1.0, min(1.0, float(reward)))
        # Require a real session row; do not fabricate feedback attribution.
        session = self.load_session(sid)
        trace_id = extract_session_feedback_metadata(session)["trace_id"]
        now = time.time()
        payload = json.dumps(details or {}, ensure_ascii=False, sort_keys=True)
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO cli_implicit_rewards(session_id,trace_id,reward_kind,reward,detail_json,created_at) VALUES(?,?,?,?,?,?)",
                (sid, trace_id, reward_kind, value, payload, now),
            )
            return {
                "reward_id": int(cur.lastrowid), "session_id": sid,
                "trace_id": trace_id, "reward_kind": reward_kind, "reward": value,
                "details": details or {}, "created_at": now,
            }

    def list_implicit_rewards(self, *, session_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id is not None:
            clauses.append("session_id=?")
            params.append(session_id.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(1000, int(limit))))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM cli_implicit_rewards {where} ORDER BY created_at DESC,reward_id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [{
            "reward_id": int(r["reward_id"]), "session_id": r["session_id"],
            "trace_id": r["trace_id"],
            "reward_kind": r["reward_kind"], "reward": float(r["reward"]),
            "details": json.loads(r["detail_json"] or "{}"), "created_at": float(r["created_at"]),
        } for r in rows]
