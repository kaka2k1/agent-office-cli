"""Persistent owner-scoped chat sessions, messages, source memory, and session tokens.

Enforces Phase 0-2 multi-user isolation and conversation memory:
- Separates owner_id, auth session tokens (stored hashed), chat_id, message_id, source_id, and task_id.
- Never holds SQLite write locks during model inference.
- Binds every query to owner_id so visitors cannot inspect each other's chats, sources, or tasks.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

from .attachments import ExtractedAttachment
from .db import DB

DEFAULT_OPERATOR_ID = "operator_default"
LEGACY_OPERATOR_ID = "operator_legacy"
DEFAULT_CHAT_TITLE = "Cuộc trò chuyện mới"
_SESSION_TTL_SECONDS = 7 * 86400
CHAT_FEEDBACK_TAGS: tuple[str, ...] = (
    "wrong_route",
    "inaccurate",
    "incomplete",
    "too_slow",
    "bad_format",
    "helpful",
)


def _clean_optional_str(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def normalize_feedback_tag(tag: Any) -> str | None:
    """Validate and normalize an optional structured feedback tag."""
    clean = _clean_optional_str(tag)
    if clean is not None and clean not in CHAT_FEEDBACK_TAGS:
        raise ValueError(
            f"Nhãn phản hồi không hợp lệ '{clean}'. Chỉ chấp nhận: {', '.join(CHAT_FEEDBACK_TAGS)}."
        )
    return clean


def extract_message_attribution(
    msg: dict[str, Any],
    *,
    chosen_cand: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive trace_id, tier, routing_tier, mode, and actual model_id from a stored assistant message."""
    raw_meta = msg.get("meta_json")
    meta: dict[str, Any] = {}
    if isinstance(raw_meta, dict):
        meta = raw_meta
    elif isinstance(raw_meta, str) and raw_meta:
        try:
            parsed = json.loads(raw_meta)
            if isinstance(parsed, dict):
                meta = parsed
        except ValueError:
            meta = {}

    trace = meta.get("trace") if isinstance(meta.get("trace"), dict) else {}
    trace_id = (
        _clean_optional_str(trace.get("trace_id"))
        or _clean_optional_str(trace.get("request_id"))
        or _clean_optional_str(meta.get("trace_id"))
        or _clean_optional_str(meta.get("request_id"))
    )
    tier = int(msg["tier"]) if msg.get("tier") is not None else None
    routing_tier = _clean_optional_str(meta.get("routing_tier")) or _clean_optional_str(trace.get("routing_tier"))
    mode = _clean_optional_str(meta.get("mode")) or _clean_optional_str(trace.get("mode"))

    model_id = _clean_optional_str((chosen_cand or {}).get("model"))
    if model_id is None:
        model_id = (
            _clean_optional_str(meta.get("model_id"))
            or _clean_optional_str(meta.get("model"))
            or _clean_optional_str(trace.get("model_id"))
            or _clean_optional_str(trace.get("model"))
        )
    if model_id is None:
        steps = trace.get("steps")
        if isinstance(steps, list):
            for step in reversed(steps):
                if isinstance(step, dict) and step.get("layer") != "ml_classifier":
                    model_id = _clean_optional_str(step.get("model_id")) or _clean_optional_str(step.get("model"))
                    if model_id is not None:
                        break

    return {
        "chat_id": _clean_optional_str(msg.get("chat_id")),
        "message_id": _clean_optional_str(msg.get("id")),
        "trace_id": trace_id,
        "tier": tier,
        "routing_tier": routing_tier,
        "mode": mode,
        "model_id": model_id,
    }


class MessageNotFoundError(KeyError):
    """Raised cleanly when an owned chat message cannot be found."""

_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_CHATS: set[str] = set()


@dataclass(frozen=True)
class Principal:
    """Resolved request caller identity."""

    owner_id: str
    owner_type: str  # "operator" | "visitor"
    token_hash: str | None = None
    is_admin: bool = False

    @property
    def is_operator(self) -> bool:
        return self.owner_type == "operator"


def hash_token(raw_token: str) -> str:
    """Return hex SHA-256 of an opaque bearer/cookie session token."""
    return hashlib.sha256((raw_token or "").encode("utf-8")).hexdigest()


def ensure_owner(db: DB, owner_id: str, owner_type: str = "visitor", label: str = "") -> None:
    """Ensure the owner row exists cleanly without overwriting existing records."""
    db.x(
        "INSERT OR IGNORE INTO owners(id, owner_type, label, created_at) VALUES (?,?,?,?)",
        (owner_id, owner_type, label[:120], time.time()),
    )


def migrate_legacy_tasks(db: DB) -> int:
    """Assign unowned pre-migration tasks strictly to LEGACY_OPERATOR_ID."""
    with db.write_transaction():
        ensure_owner(db, DEFAULT_OPERATOR_ID, "operator", "Default Operator")
        ensure_owner(db, LEGACY_OPERATOR_ID, "operator", "Legacy Tasks")
        cur = db._conn.execute(  # noqa: SLF001 - short migration inside write_transaction
            "UPDATE tasks SET owner_id=? WHERE owner_id IS NULL OR owner_id=''",
            (LEGACY_OPERATOR_ID,),
        )
        return cur.rowcount or 0


def visible_owner_ids(principal: Principal) -> tuple[str, ...]:
    """Return owner_ids readable by principal; visitors only ever see themselves."""
    if principal.is_operator:
        return tuple(dict.fromkeys((principal.owner_id, DEFAULT_OPERATOR_ID, LEGACY_OPERATOR_ID)))
    return (principal.owner_id,)


def mint_auth_session(
    db: DB,
    *,
    owner_type: str = "visitor",
    owner_id: str | None = None,
    ttl_seconds: int = _SESSION_TTL_SECONDS,
    label: str = "",
) -> tuple[str, Principal]:
    """Create a fresh opaque session token stored hashed in SQLite; returns (raw_token, Principal)."""
    raw_token = secrets.token_urlsafe(32)
    token_digest = hash_token(raw_token)
    eff_owner = owner_id or (
        f"op_{secrets.token_hex(8)}" if owner_type == "operator" else f"vis_{secrets.token_hex(12)}"
    )
    now = time.time()
    with db.write_transaction():
        ensure_owner(db, eff_owner, owner_type, label or eff_owner)
        db.x(
            "INSERT INTO auth_sessions(token_hash, owner_id, owner_type, created_at, expires_at) VALUES (?,?,?,?,?)",
            (token_digest, eff_owner, owner_type, now, now + max(60, int(ttl_seconds))),
        )
    return raw_token, Principal(owner_id=eff_owner, owner_type=owner_type, token_hash=token_digest)


def resolve_auth_session(db: DB, raw_token: str | None) -> Principal | None:
    """Resolve an opaque session token to an active, non-revoked Principal."""
    if not raw_token or len(raw_token) < 16 or len(raw_token) > 256:
        return None
    digest = hash_token(raw_token)
    now = time.time()
    row = db.one(
        """SELECT a.owner_id, a.owner_type, a.token_hash
           FROM auth_sessions a
           JOIN owners o ON o.id = a.owner_id
           WHERE a.token_hash=? AND a.revoked_at IS NULL AND a.expires_at>?""",
        (digest, now),
    )
    if not row:
        return None
    return Principal(owner_id=row["owner_id"], owner_type=row["owner_type"], token_hash=row["token_hash"])


def revoke_auth_session(db: DB, raw_token: str | None) -> None:
    """Revoke a browser session token immediately."""
    if not raw_token:
        return
    db.x("UPDATE auth_sessions SET revoked_at=? WHERE token_hash=?", (time.time(), hash_token(raw_token)))


def acquire_chat_inflight(chat_id: str) -> bool:
    """Reserve single-flight inference execution for chat_id; returns False if busy."""
    with _INFLIGHT_LOCK:
        if chat_id in _INFLIGHT_CHATS:
            return False
        _INFLIGHT_CHATS.add(chat_id)
        return True


def release_chat_inflight(chat_id: str) -> None:
    """Release single-flight lock for chat_id."""
    with _INFLIGHT_LOCK:
        _INFLIGHT_CHATS.discard(chat_id)


_TITLE_SECRET_RE = re.compile(
    r"(?:sk-(?:proj-|ant-|or-v1-)?[A-Za-z0-9_-]{8,}|-----BEGIN[^-]*PRIVATE KEY-----|"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"(?:token|api[_-]?key|secret|password|mat[_ ]?khau)\s*[:=]\s*\S+|"
    r"(?<!\d)(?:\+?\d[\d\s.-]{8,}\d)(?!\d))",
    re.IGNORECASE,
)


def _derive_chat_title(message: str, attachments: list[ExtractedAttachment]) -> str:
    clean = _TITLE_SECRET_RE.sub("[đã ẩn]", " ".join((message or "").strip().split()))
    if clean:
        return clean[:60] + ("…" if len(clean) > 60 else "")
    if attachments:
        name = _TITLE_SECRET_RE.sub("[đã ẩn]", str(attachments[0].name or "tệp"))
        return f"Tệp: {name}"[:64]
    return DEFAULT_CHAT_TITLE


def create_chat(
    db: DB,
    owner_id: str,
    title: str = DEFAULT_CHAT_TITLE,
    *,
    owner_type: str | None = None,
) -> dict[str, Any]:
    """Create a clean, empty conversation scoped to owner_id."""
    eff_type = owner_type or ("operator" if owner_id.startswith("operator") or owner_id.startswith("op_") else "visitor")
    chat_id = uuid.uuid4().hex
    now = time.time()
    clean_title = (" ".join((title or "").split())[:80]) or DEFAULT_CHAT_TITLE
    with db.write_transaction():
        ensure_owner(db, owner_id, eff_type)
        db.x(
            "INSERT INTO chat_sessions(id, owner_id, title, summary, created_at, updated_at) VALUES (?,?,?,?,?,?)",
            (chat_id, owner_id, clean_title, "", now, now),
        )
    return {
        "id": chat_id,
        "owner_id": owner_id,
        "title": clean_title,
        "summary": "",
        "active_task_id": None,
        "created_at": now,
        "updated_at": now,
        "message_count": 0,
        "source_count": 0,
    }


def list_chats(db: DB, owner_id: str, limit: int = 40) -> list[dict[str, Any]]:
    """Return conversations belonging strictly to owner_id ordered newest first."""
    return db.q(
        """SELECT c.id, c.title, c.active_task_id, c.created_at, c.updated_at,
                  (SELECT COUNT(*) FROM chat_messages m WHERE m.chat_id=c.id) AS message_count,
                  (SELECT COUNT(*) FROM chat_sources s WHERE s.chat_id=c.id) AS source_count,
                  (SELECT content FROM chat_messages m WHERE m.chat_id=c.id ORDER BY m.sequence DESC LIMIT 1) AS last_message
           FROM chat_sessions c
           WHERE c.owner_id=?
           ORDER BY c.updated_at DESC, c.created_at DESC
           LIMIT ?""",
        (owner_id, max(1, min(limit, 100))),
    )


def get_chat(db: DB, owner_id: str, chat_id: str) -> dict[str, Any] | None:
    """Return full owned chat details (messages + source metadata) or None."""
    row = db.one("SELECT * FROM chat_sessions WHERE id=? AND owner_id=?", (chat_id, owner_id))
    if not row:
        return None
    messages = db.q(
        """SELECT id, sequence, role, content, tier, used_agent, blocked, disposition, reason, task_id, meta_json, created_at
           FROM chat_messages
           WHERE chat_id=? AND owner_id=?
           ORDER BY sequence ASC""",
        (chat_id, owner_id),
    )
    for msg in messages:
        raw_meta = msg.pop("meta_json", None)
        msg["used_agent"] = bool(msg["used_agent"])
        msg["blocked"] = bool(msg["blocked"])
        if raw_meta:
            try:
                msg["meta"] = json.loads(raw_meta)
            except ValueError:
                msg["meta"] = {}
        else:
            msg["meta"] = {}
        msg["candidates"] = []
        msg["feedback"] = {"thumb": None, "ab_choice": None, "tag": None, "reason": ""}

    cand_rows = db.q(
        """SELECT id, message_id, label, style, content, model, latency_ms, chosen
           FROM chat_candidates
           WHERE chat_id=? AND owner_id=?
           ORDER BY label ASC""",
        (chat_id, owner_id),
    )
    cand_by_msg: dict[str, list[dict[str, Any]]] = {}
    for c in cand_rows:
        c["chosen"] = bool(c["chosen"])
        cand_by_msg.setdefault(c["message_id"], []).append(c)

    fb_rows = db.q(
        """SELECT message_id, vote_kind, vote, tag, reason
           FROM chat_feedback
           WHERE chat_id=? AND owner_id=?""",
        (chat_id, owner_id),
    )
    fb_by_msg: dict[str, dict[str, Any]] = {}
    for fb in fb_rows:
        slot = fb_by_msg.setdefault(fb["message_id"], {"thumb": None, "ab_choice": None, "tag": None, "reason": ""})
        if fb["vote_kind"] == "thumb":
            slot["thumb"] = fb["vote"]
            if fb.get("tag"):
                slot["tag"] = fb["tag"]
            if fb["reason"]:
                slot["reason"] = fb["reason"]
        elif fb["vote_kind"] == "ab_choice":
            slot["ab_choice"] = fb["vote"]
            if fb.get("tag") and not slot["tag"]:
                slot["tag"] = fb["tag"]

    for msg in messages:
        mid = msg["id"]
        if mid in cand_by_msg:
            msg["candidates"] = cand_by_msg[mid]
        if mid in fb_by_msg:
            msg["feedback"] = fb_by_msg[mid]
    sources = db.q(
        """SELECT s.id, s.message_id, s.name, s.kind, s.extension, s.size_bytes, s.lines, s.summary,
                  (CASE WHEN s.image_b64 IS NOT NULL AND s.image_b64 != '' THEN 1 ELSE 0 END) AS has_image,
                  s.created_at
           FROM chat_sources s
           LEFT JOIN chat_messages m ON m.id = s.message_id
           WHERE s.chat_id=? AND s.owner_id=? AND COALESCE(m.blocked, 0)=0
           ORDER BY s.created_at ASC""",
        (chat_id, owner_id),
    )
    for src in sources:
        src["has_image"] = bool(src["has_image"])
    return {
        "id": row["id"],
        "title": row["title"],
        "summary": row["summary"],
        "active_task_id": row["active_task_id"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "messages": messages,
        "sources": sources,
    }


def rename_chat(db: DB, owner_id: str, chat_id: str, title: str) -> dict[str, Any] | None:
    """Rename an owned chat; returns updated summary or None."""
    clean = " ".join((title or "").split())[:80]
    if not clean:
        raise ValueError("Tiêu đề cuộc trò chuyện không được rỗng.")
    with db.write_transaction():
        cur = db._conn.execute(  # noqa: SLF001
            "UPDATE chat_sessions SET title=?, updated_at=? WHERE id=? AND owner_id=?",
            (clean, time.time(), chat_id, owner_id),
        )
        if not cur.rowcount:
            return None
    return get_chat(db, owner_id, chat_id)


def delete_chat(db: DB, owner_id: str, chat_id: str) -> bool:
    """Delete an owned chat and cascade-delete its messages and extracted sources."""
    with db.write_transaction():
        cur = db._conn.execute(  # noqa: SLF001
            "DELETE FROM chat_sessions WHERE id=? AND owner_id=?",
            (chat_id, owner_id),
        )
        return bool(cur.rowcount)


def prune_expired_chats(db: DB, max_age_seconds: int = _SESSION_TTL_SECONDS) -> int:
    """Enforce TTL retention policy on visitor chats and expired auth sessions."""
    cutoff = time.time() - max(60, int(max_age_seconds))
    with db.write_transaction():
        db._conn.execute("DELETE FROM auth_sessions WHERE expires_at < ?", (time.time() - 3600,))  # noqa: SLF001
        cur = db._conn.execute(  # noqa: SLF001
            """DELETE FROM chat_sessions
               WHERE updated_at < ?
                 AND owner_id IN (SELECT id FROM owners WHERE owner_type='visitor')""",
            (cutoff,),
        )
        return cur.rowcount or 0


def _source_summary(att: ExtractedAttachment) -> str:
    if att.kind == "image":
        if att.extracted_text:
            snippet = " ".join(att.extracted_text.split())[:160]
            return f"Ảnh {att.name} (OCR: {snippet})"
        return f"Ảnh {att.name} ({att.size_bytes} bytes)"
    snippet = " ".join(att.extracted_text.split())[:180]
    return f"{att.name} ({att.kind}, {att.lines} dòng): {snippet}"


def begin_chat_turn(
    db: DB,
    owner_id: str,
    chat_id: str,
    *,
    message: str,
    attachments: list[ExtractedAttachment],
    client_message_id: str | None = None,
) -> dict[str, Any]:
    """Commit the user turn and new source records in a short transaction BEFORE model work."""
    now = time.time()
    clean_cid = (client_message_id or "").strip()[:120] or None
    with db.write_transaction():
        chat = db.one("SELECT * FROM chat_sessions WHERE id=? AND owner_id=?", (chat_id, owner_id))
        if not chat:
            raise KeyError("chat_not_found")
        if clean_cid:
            existing_user = db.one(
                "SELECT id, sequence FROM chat_messages WHERE chat_id=? AND owner_id=? AND client_message_id=?",
                (chat_id, owner_id, clean_cid),
            )
            if existing_user:
                reply_row = db.one(
                    "SELECT * FROM chat_messages WHERE chat_id=? AND owner_id=? AND role='assistant' AND sequence>? ORDER BY sequence ASC LIMIT 1",
                    (chat_id, owner_id, existing_user["sequence"]),
                )
                if reply_row:
                    meta = {}
                    if reply_row.get("meta_json"):
                        try:
                            meta = json.loads(reply_row["meta_json"])
                        except ValueError:
                            meta = {}
                    return {
                        "duplicate": True,
                        "response": {
                            "ok": not bool(reply_row["blocked"]),
                            "blocked": bool(reply_row["blocked"]),
                            "tier": int(reply_row["tier"] or 0),
                            "used_agent": bool(reply_row["used_agent"]),
                            "disposition": reply_row["disposition"] or "answer",
                            "reply": reply_row["content"],
                            "reason": reply_row["reason"] or "",
                            "chat_id": chat_id,
                            "message_id": reply_row["id"],
                            "task_id": reply_row["task_id"],
                            "duplicate": True,
                            **meta,
                        },
                    }
        max_row = db.one("SELECT COALESCE(MAX(sequence), 0) AS s FROM chat_messages WHERE chat_id=?", (chat_id,))
        next_seq = int((max_row or {}).get("s") or 0) + 1
        user_msg_id = uuid.uuid4().hex
        user_label = (message or "").strip() or (
            ", ".join(f"[Đính kèm: {a.name}]" for a in attachments) if attachments else ""
        )
        db.x(
            """INSERT INTO chat_messages(id, chat_id, owner_id, sequence, role, content, client_message_id,
                                         tier, used_agent, blocked, disposition, reason, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (user_msg_id, chat_id, owner_id, next_seq, "user", user_label, clean_cid, 0, 0, 0, "user_input", "", now),
        )
        new_source_ids: list[str] = []
        for idx, att in enumerate(attachments):
            src_id = uuid.uuid4().hex
            new_source_ids.append(src_id)
            digest = hashlib.sha256(
                (att.extracted_text or att.image_b64 or att.name).encode("utf-8", errors="replace")
            ).hexdigest()
            prov = json.dumps({"name": att.name, "kind": att.kind, "lines": att.lines, "size_bytes": att.size_bytes},
                              ensure_ascii=False)
            img_b64 = att.image_b64 if (att.image_b64 and len(att.image_b64) <= 900_000) else None
            db.x(
                """INSERT INTO chat_sources(id, chat_id, owner_id, message_id, name, kind, extension, sha256,
                                            size_bytes, lines, extracted_text, vision_description, image_b64,
                                            summary, provenance_json, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    src_id, chat_id, owner_id, user_msg_id, att.name, att.kind, att.extension, digest,
                    att.size_bytes, att.lines, (att.extracted_text or "")[:20000], "", img_b64,
                    _source_summary(att), prov, now + idx * 0.001,
                ),
            )
        # Keep at most the 2 newest stored image blobs per chat to bound SQLite growth.
        db._conn.execute(  # noqa: SLF001
            """UPDATE chat_sources SET image_b64=NULL
               WHERE chat_id=? AND owner_id=? AND kind='image' AND image_b64 IS NOT NULL
                 AND id NOT IN (
                   SELECT id FROM chat_sources WHERE chat_id=? AND owner_id=? AND kind='image' AND image_b64 IS NOT NULL
                   ORDER BY created_at DESC LIMIT 2
                 )""",
            (chat_id, owner_id, chat_id, owner_id),
        )
        # Defer auto-titling until finish_chat_turn after Safeguard approves the turn.
        db.x("UPDATE chat_sessions SET updated_at=? WHERE id=? AND owner_id=?",
             (now, chat_id, owner_id))
    return {"duplicate": False, "user_message_id": user_msg_id, "sequence": next_seq, "new_source_ids": new_source_ids}


def _compact_summary(existing: str, dropped_turns: list[dict[str, Any]]) -> str:
    user_goals = []
    for t in dropped_turns:
        if t["role"] == "user" and not t.get("blocked"):
            txt = " ".join((t["content"] or "").split())[:140]
            if txt:
                user_goals.append(txt)
    if not user_goals:
        return existing
    merged = (existing + " | " if existing else "") + " ; ".join(user_goals)
    return merged[-800:]


def build_conversation_context(
    db: DB,
    owner_id: str,
    chat_id: str,
    *,
    exclude_message_id: str | None = None,
    exclude_source_ids: tuple[str, ...] = (),
    turn_limit: int = 10,
) -> dict[str, Any]:
    """Assemble persisted short-term history, summary, and source memory BEFORE Safeguard/Dispatch."""
    chat = db.one("SELECT id, title, summary FROM chat_sessions WHERE id=? AND owner_id=?", (chat_id, owner_id))
    if not chat:
        raise KeyError("chat_not_found")
    rows = db.q(
        """SELECT id, sequence, role, content, blocked, disposition
           FROM chat_messages
           WHERE chat_id=? AND owner_id=?
           ORDER BY sequence ASC""",
        (chat_id, owner_id),
    )
    clean_turns: list[dict[str, Any]] = []
    skip_next_assistant = False
    for row in rows:
        if row["id"] == exclude_message_id:
            continue
        if row["blocked"]:
            if row["role"] == "user":
                skip_next_assistant = True
            continue
        if row["role"] == "assistant" and row["disposition"] == "model_error":
            continue
        if skip_next_assistant and row["role"] == "assistant":
            skip_next_assistant = False
            continue
        skip_next_assistant = False
        clean_turns.append(row)

    summary = chat["summary"] or ""
    if len(clean_turns) > turn_limit:
        dropped = clean_turns[:-turn_limit]
        clean_turns = clean_turns[-turn_limit:]
        summary = _compact_summary(summary, dropped)

    history: list[dict[str, str]] = []
    if summary:
        history.append({"role": "assistant", "content": f"[Tóm tắt ngữ cảnh trước đó trong đoạn chat này]: {summary}"})
    char_budget = 8000
    kept_history: list[dict[str, str]] = []
    for row in reversed(clean_turns):
        txt = (row["content"] or "")[:2000]
        if char_budget - len(txt) < 0 and kept_history:
            break
        char_budget -= len(txt)
        kept_history.append({"role": row["role"], "content": txt})
    kept_history.reverse()
    history.extend(kept_history)

    recent_user_turns = [r["content"] for r in clean_turns if r["role"] == "user"][-4:]

    all_sources = db.q(
        """SELECT s.id, s.name, s.kind, s.extension, s.size_bytes, s.lines,
                  s.extracted_text, s.vision_description, s.image_b64, s.summary
           FROM chat_sources s
           LEFT JOIN chat_messages m ON m.id = s.message_id
           WHERE s.chat_id=? AND s.owner_id=? AND COALESCE(m.blocked, 0)=0
           ORDER BY s.created_at DESC
           LIMIT 6""",
        (chat_id, owner_id),
    )
    excluded = set(exclude_source_ids)
    remembered: list[dict[str, Any]] = []
    text_budget = 12000
    for src in all_sources:
        if src["id"] in excluded:
            continue
        txt = src["extracted_text"] or ""
        if len(txt) > text_budget:
            txt = txt[:max(0, text_budget)]
        text_budget -= len(txt)
        remembered.append({
            "id": src["id"],
            "name": src["name"],
            "kind": src["kind"],
            "extension": src["extension"],
            "size_bytes": src["size_bytes"],
            "lines": src["lines"],
            "extracted_text": txt,
            "vision_description": src["vision_description"] or "",
            "image_b64": src["image_b64"],
            "summary": src["summary"] or "",
        })

    return {
        "chat_id": chat_id,
        "summary": summary,
        "history": history,
        "recent_user_turns": recent_user_turns,
        "remembered_sources": remembered,
    }


def finish_chat_turn(
    db: DB,
    owner_id: str,
    chat_id: str,
    *,
    content: str,
    tier: int,
    used_agent: bool,
    blocked: bool,
    disposition: str,
    reason: str,
    task_id: int | None = None,
    meta: dict[str, Any] | None = None,
    user_message_id: str | None = None,
    summary_update: str | None = None,
    image_source_ids: tuple[str, ...] = (),
    candidates: list[dict[str, Any]] | None = None,
) -> str:
    """Persist assistant reply, optional A/B candidates, and vision descriptions after model work finishes."""
    now = time.time()
    asst_id = uuid.uuid4().hex
    meta_str = json.dumps(meta or {}, ensure_ascii=False)
    with db.write_transaction():
        session_row = db.one("SELECT title FROM chat_sessions WHERE id=? AND owner_id=?", (chat_id, owner_id))
        if not session_row:
            return ""
        if blocked and user_message_id:
            db.x(
                "UPDATE chat_messages SET blocked=1 WHERE id=? AND chat_id=? AND owner_id=?",
                (user_message_id, chat_id, owner_id),
            )
            db.x(
                "DELETE FROM chat_sources WHERE message_id=? AND chat_id=? AND owner_id=?",
                (user_message_id, chat_id, owner_id),
            )
        max_row = db.one("SELECT COALESCE(MAX(sequence), 0) AS s FROM chat_messages WHERE chat_id=?", (chat_id,))
        next_seq = int((max_row or {}).get("s") or 0) + 1
        db.x(
            """INSERT INTO chat_messages(id, chat_id, owner_id, sequence, role, content, tier, used_agent,
                                         blocked, disposition, reason, task_id, meta_json, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                asst_id, chat_id, owner_id, next_seq, "assistant", content, int(tier),
                int(bool(used_agent)), int(bool(blocked)), disposition, reason, task_id, meta_str, now,
            ),
        )
        if candidates and not blocked:
            for idx, cand in enumerate(candidates[:2]):
                cid = str(cand.get("id") or uuid.uuid4().hex)
                cand["id"] = cid
                db.x(
                    """INSERT INTO chat_candidates(id, chat_id, owner_id, message_id, label, style, content,
                                                   model, latency_ms, chosen, created_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        cid,
                        chat_id,
                        owner_id,
                        asst_id,
                        str(cand.get("label") or ("A" if idx == 0 else "B"))[:4],
                        str(cand.get("style") or "balanced")[:32],
                        str(cand.get("content") or ""),
                        str(cand.get("model") or "")[:64],
                        float(cand.get("latency_ms") or 0.0),
                        int(bool(cand.get("chosen", False))),
                        now + idx * 0.001,
                    ),
                )
        if not blocked and image_source_ids and content:
            desc = " ".join(content.split())[:1500]
            for sid in image_source_ids:
                db.x(
                    "UPDATE chat_sources SET vision_description=? WHERE id=? AND chat_id=? AND owner_id=?",
                    (desc, sid, chat_id, owner_id),
                )
        updated_title = session_row["title"] or DEFAULT_CHAT_TITLE
        if not blocked and disposition != "model_error" and updated_title == DEFAULT_CHAT_TITLE and user_message_id:
            u_row = db.one("SELECT content FROM chat_messages WHERE id=? AND chat_id=? AND owner_id=?",
                           (user_message_id, chat_id, owner_id))
            derived = _derive_chat_title(str((u_row or {}).get("content") or ""), [])
            if derived and derived != DEFAULT_CHAT_TITLE:
                updated_title = derived
        if summary_update is not None:
            db.x(
                "UPDATE chat_sessions SET title=?, summary=?, updated_at=?, active_task_id=COALESCE(?, active_task_id) WHERE id=? AND owner_id=?",
                (updated_title, summary_update[-800:], now, task_id, chat_id, owner_id),
            )
        else:
            db.x(
                "UPDATE chat_sessions SET title=?, updated_at=?, active_task_id=COALESCE(?, active_task_id) WHERE id=? AND owner_id=?",
                (updated_title, now, task_id, chat_id, owner_id),
            )
    return asst_id


def record_message_feedback(
    db: DB,
    owner_id: str,
    chat_id: str,
    message_id: str,
    *,
    vote: str,
    reason: str = "",
    tag: str | None = None,
) -> dict[str, Any]:
    """Persist Like/Dislike or A/B preference on an owned assistant message with server-derived attribution."""
    clean_vote = str(vote or "").strip().lower()
    if clean_vote not in ("like", "dislike", "choose_a", "choose_b"):
        raise ValueError("Phiếu đánh giá phải là like, dislike, choose_a hoặc choose_b.")
    clean_tag = normalize_feedback_tag(tag)
    clean_reason = " ".join((reason or "").split())[:400]
    vote_kind = "thumb" if clean_vote in ("like", "dislike") else "ab_choice"
    now = time.time()

    with db.write_transaction():
        msg = db.one(
            """SELECT id, chat_id, sequence, role, content, tier, blocked, meta_json
               FROM chat_messages
               WHERE id=? AND chat_id=? AND owner_id=?""",
            (message_id, chat_id, owner_id),
        )
        if not msg:
            raise MessageNotFoundError("message_not_found")
        if msg["role"] != "assistant" or msg["blocked"]:
            raise ValueError("Chỉ có thể đánh giá câu trả lời hợp lệ của trợ lý.")
        u_row = db.one(
            """SELECT content FROM chat_messages
               WHERE chat_id=? AND owner_id=? AND role='user' AND sequence<? AND blocked=0
               ORDER BY sequence DESC LIMIT 1""",
            (chat_id, owner_id, msg["sequence"]),
        )
        user_prompt = str((u_row or {}).get("content") or "")
        meta = {}
        if msg.get("meta_json"):
            try:
                meta = json.loads(msg["meta_json"])
            except ValueError:
                meta = {}

        cands = db.q(
            "SELECT id, label, style, content, model, chosen FROM chat_candidates WHERE message_id=? AND chat_id=? AND owner_id=? ORDER BY label ASC",
            (message_id, chat_id, owner_id),
        )
        chosen_cand: dict[str, Any] | None = None
        rejected_cand: dict[str, Any] | None = None
        if vote_kind == "ab_choice":
            target_label = "A" if clean_vote == "choose_a" else "B"
            for c in cands:
                if c["label"] == target_label:
                    chosen_cand = c
                else:
                    rejected_cand = c
            if not chosen_cand:
                raise ValueError("Tin nhắn này không có 2 phương án A/B để lựa chọn.")
            for c in cands:
                db.x("UPDATE chat_candidates SET chosen=? WHERE id=?", (1 if c["id"] == chosen_cand["id"] else 0, c["id"]))
            db.x(
                "UPDATE chat_messages SET content=? WHERE id=? AND chat_id=? AND owner_id=?",
                (chosen_cand["content"], message_id, chat_id, owner_id),
            )
            db.x("UPDATE chat_sessions SET updated_at=? WHERE id=? AND owner_id=?", (now, chat_id, owner_id))
        else:
            chosen_cand = next((c for c in cands if c["chosen"]), cands[0] if cands else None)

        attr = extract_message_attribution(msg, chosen_cand=chosen_cand)
        cand_id = chosen_cand["id"] if chosen_cand else None
        fb_id = uuid.uuid4().hex
        db.x(
            """INSERT INTO chat_feedback(id, chat_id, owner_id, message_id, candidate_id, vote_kind, vote,
                                         tag, reason, trace_id, tier, routing_tier, mode, model_id,
                                         rl_synced, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(owner_id, message_id, vote_kind) DO UPDATE SET
                 candidate_id=excluded.candidate_id,
                 vote=excluded.vote,
                 tag=CASE
                   WHEN excluded.tag IS NOT NULL THEN excluded.tag
                   WHEN excluded.vote != chat_feedback.vote THEN NULL
                   ELSE chat_feedback.tag
                 END,
                 reason=CASE WHEN excluded.reason!='' THEN excluded.reason ELSE chat_feedback.reason END,
                 trace_id=excluded.trace_id,
                 tier=excluded.tier,
                 routing_tier=excluded.routing_tier,
                 mode=excluded.mode,
                 model_id=excluded.model_id,
                 updated_at=excluded.updated_at""",
            (
                fb_id,
                chat_id,
                owner_id,
                message_id,
                cand_id,
                vote_kind,
                clean_vote,
                clean_tag,
                clean_reason,
                attr["trace_id"],
                attr["tier"],
                attr["routing_tier"],
                attr["mode"],
                attr["model_id"],
                0,
                now,
                now,
            ),
        )

    thumb_row = db.one(
        "SELECT vote, tag, reason FROM chat_feedback WHERE owner_id=? AND message_id=? AND vote_kind='thumb'",
        (owner_id, message_id),
    )
    ab_row = db.one(
        "SELECT vote, tag FROM chat_feedback WHERE owner_id=? AND message_id=? AND vote_kind='ab_choice'",
        (owner_id, message_id),
    )
    chosen_reply = (chosen_cand or {}).get("content") or msg["content"]
    rejected_reply = (rejected_cand or {}).get("content")
    chosen_arm = (chosen_cand or {}).get("style") or str(meta.get("arm") or "concise")
    rejected_arm = (rejected_cand or {}).get("style")
    effective_tag = (thumb_row or {}).get("tag") or (ab_row or {}).get("tag")
    return {
        "ok": True,
        "chat_id": chat_id,
        "message_id": message_id,
        "vote": clean_vote,
        "vote_kind": vote_kind,
        "tag": effective_tag,
        "reason": clean_reason,
        "trace_id": attr["trace_id"],
        "tier": attr["tier"],
        "routing_tier": attr["routing_tier"],
        "mode": attr["mode"],
        "model_id": attr["model_id"],
        "feedback": {
            "thumb": (thumb_row or {}).get("vote"),
            "ab_choice": (ab_row or {}).get("vote"),
            "tag": effective_tag,
            "reason": (thumb_row or {}).get("reason") or "",
        },
        "chosen_reply": chosen_reply,
        "rejected_reply": rejected_reply,
        "chosen_arm": chosen_arm,
        "rejected_arm": rejected_arm,
        "user_prompt": user_prompt,
        "domain": str(meta.get("domain") or "general"),
    }


def link_feedback_rl_id(db: DB, owner_id: str, message_id: str, vote_kind: str, learn_feedback_id: int | None) -> None:
    db.x(
        "UPDATE chat_feedback SET rl_synced=1, learn_feedback_id=? WHERE owner_id=? AND message_id=? AND vote_kind=?",
        (learn_feedback_id, owner_id, message_id, vote_kind),
    )
