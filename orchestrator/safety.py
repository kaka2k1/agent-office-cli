"""Generic actuation safety layer (core/policy level, device-agnostic): audit log, two-person rule,
per-device rate limit and interlock callbacks.

Used by ``core.Office`` at approval execution, and callable by any device gateway (e.g. test3-d7's
``iotp_actuation``) right before it writes to a device.

Interlock interface (for device gateways)
-----------------------------------------
    from orchestrator.safety import ActuationRequest, check_actuation, register_interlock, register_state_provider

    req = ActuationRequest(device_id="cp-01", action="device_actuate", state=current_state_dict,
                           params={"capability": "relay", "value": 0}, ref=proposal_id)
    verdict = check_actuation(office.db, req, policy=profile_policy, actor=str(operator))
    if not verdict.allowed: refuse(verdict.reasons)

* ``register_interlock(fn)``: ``fn(req: ActuationRequest) -> InterlockResult | None`` (None = no opinion).
  Every registered interlock AND the default one must allow; any exception = deny (fail closed).
* ``default_interlock``: denies when ``state`` is None/empty (unknown state), when a status-like field
  (``status``, ``state``, ``mode``, ``cp_state``, ``error_code``) is LOCKOUT / FAULT / FAULTED / ERROR /
  GROUND_FAULT / GROUNDFAILURE / ESTOP / EMERGENCY_STOP / TRIPPED, or when a boolean flag ``lockout``,
  ``fault``, ``ground_fault``, ``estop``, ``tripped`` is truthy.
* ``register_state_provider(fn)``: ``fn(device_id) -> dict | None``. If registered, ``Office`` also runs the
  interlocks when a physical-action approval is about to be granted (otherwise it records that the
  interlock could not be checked at approval time; the gateway must still call ``check_actuation``).
* Rate limit: at most N actuations per (device, action) per sliding hour; N from profile
  ``policy.actuation_rate_limit`` ({action: N, default: N}); built-in default ``DEFAULT_RATE_PER_HOUR``.
  Actuations sharing the same ``ref`` (e.g. one proposal with two approvals) count once.
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .policy import PHYSICAL_ACTIONS

DEFAULT_RATE_PER_HOUR = 6
WINDOW_S = 3600.0
GENESIS = "0" * 64

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  actor TEXT,
  credential TEXT,
  event TEXT NOT NULL,
  approval_id INTEGER,
  task_id INTEGER,
  action TEXT,
  detail TEXT,
  prev_hash TEXT NOT NULL,
  hash TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TABLE IF NOT EXISTS approval_votes (
  approval_id INTEGER NOT NULL,
  credential TEXT NOT NULL,
  actor TEXT,
  ts REAL NOT NULL,
  PRIMARY KEY (approval_id, credential)
);
CREATE TABLE IF NOT EXISTS actuation_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  device_id TEXT NOT NULL,
  action TEXT NOT NULL,
  ref TEXT NOT NULL,
  approval_id INTEGER,
  task_id INTEGER,
  actor TEXT,
  source TEXT
);
CREATE INDEX IF NOT EXISTS ix_actuation_dev ON actuation_log(device_id, action, ts);
"""

_lock = threading.RLock()


def ensure_schema(db) -> None:
    with db._lock:
        db._conn.executescript(SCHEMA)


def credential_of(actor: Any) -> str:
    return getattr(actor, "credential", None) or (str(actor) if actor else "unknown")


# ----------------------------------------------------------------------------- audit (hash chain)
def _row_hash(prev: str, ts: float, actor, credential, event, approval_id, task_id, action, detail: str) -> str:
    payload = json.dumps([prev, repr(ts), actor, credential, event, approval_id, task_id, action, detail],
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def audit_append(db, event: str, actor: Any = None, approval_id: int | None = None, task_id: int | None = None,
                 action: str | None = None, detail: dict | None = None) -> int:
    actor_s = str(actor) if actor is not None else None
    cred = credential_of(actor) if actor is not None else None
    det = json.dumps(detail or {}, ensure_ascii=False, sort_keys=True)
    with db._lock:
        last = db.one("SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1")
        prev = last["hash"] if last else GENESIS
        ts = time.time()
        h = _row_hash(prev, ts, actor_s, cred, event, approval_id, task_id, action, det)
        return db.x("INSERT INTO audit_log(ts, actor, credential, event, approval_id, task_id, action, detail, "
                    "prev_hash, hash) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (ts, actor_s, cred, event, approval_id, task_id, action, det, prev, h))


def audit_verify(db) -> dict:
    prev, n = GENESIS, 0
    for r in db.q("SELECT * FROM audit_log ORDER BY id"):
        n += 1
        if r["prev_hash"] != prev:
            return {"ok": False, "count": n, "broken_at": r["id"], "why": "prev_hash không khớp"}
        h = _row_hash(prev, r["ts"], r["actor"], r["credential"], r["event"], r["approval_id"], r["task_id"],
                      r["action"], r["detail"])
        if h != r["hash"]:
            return {"ok": False, "count": n, "broken_at": r["id"], "why": "hash không khớp nội dung"}
        prev = h
    return {"ok": True, "count": n, "head": prev}


def audit_entries(db, since_id: int = 0, limit: int = 500) -> list[dict]:
    rows = db.q("SELECT * FROM audit_log WHERE id>? ORDER BY id LIMIT ?", (since_id, limit))
    for r in rows:
        r["detail"] = json.loads(r["detail"] or "{}")
    return rows


# ----------------------------------------------------------------------------- two-person rule
def two_person_required(action: str, policy: dict | None) -> bool:
    return action in set((policy or {}).get("two_person_actions") or [])


def add_vote(db, approval_id: int, actor: Any) -> list[dict]:
    """Record one approve vote; raises ValueError if the same credential already voted."""
    cred = credential_of(actor)
    if db.one("SELECT 1 FROM approval_votes WHERE approval_id=? AND credential=?", (approval_id, cred)):
        raise ValueError("Quy tắc 2 người: người vận hành này đã duyệt rồi, cần một người KHÁC duyệt")
    db.x("INSERT INTO approval_votes(approval_id, credential, actor, ts) VALUES (?,?,?,?)",
         (approval_id, cred, str(actor) if actor is not None else None, time.time()))
    return votes(db, approval_id)


def votes(db, approval_id: int) -> list[dict]:
    return db.q("SELECT credential, actor, ts FROM approval_votes WHERE approval_id=? ORDER BY ts", (approval_id,))


# ----------------------------------------------------------------------------- rate limit
_DEVICE_FLAGS = ("--device", "--device-id", "--target", "--station", "--cp", "--charger", "--host", "-h",
                 "--unit", "--node")


def device_key(tool_name: str | None, tool_input: dict | None) -> str:
    """Best-effort device id for an approval's tool input; '*' when unknown (then counted per action)."""
    inp = tool_input or {}
    for k in ("device_id", "device", "target", "station_id", "charge_point_id", "host"):
        v = inp.get(k)
        if isinstance(v, (str, int)) and str(v).strip():
            return str(v).strip()[:128]
    cmd = inp.get("command")
    if isinstance(cmd, str):
        try:
            parts = shlex.split(cmd)
        except ValueError:
            parts = cmd.split()
        for i, p in enumerate(parts[:-1]):
            if p in _DEVICE_FLAGS:
                return parts[i + 1][:128]
        for p in parts:
            m = re.match(r"^--(device|device-id|target|station|cp|host)=(\S+)$", p)
            if m:
                return m.group(2)[:128]
        m = re.search(r"(?:https?|wss?|mqtts?|modbus|tcp)://([^/\s:'\"]+)", cmd)
        if m:
            return m.group(1)
        m = re.search(r"\b\w+@([\w.-]+)", cmd)
        if m:
            return m.group(1)
        m = re.search(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", cmd)
        if m:
            return m.group(1)
    return "*"


def rate_limit_for(action: str, policy: dict | None) -> int | None:
    """Max actuations/hour for this action, or None when the action is not rate limited."""
    cfg = (policy or {}).get("actuation_rate_limit") or {}
    if action in cfg:
        return int(cfg[action])
    if action in PHYSICAL_ACTIONS:
        return int(cfg.get("default", DEFAULT_RATE_PER_HOUR))
    return None


def recent_actuations(db, device_id: str, action: str, now: float | None = None) -> int:
    now = time.time() if now is None else now
    return db.one("SELECT COUNT(DISTINCT ref) n FROM actuation_log WHERE device_id=? AND action=? AND ts>?",
                  (device_id, action, now - WINDOW_S))["n"]


def _ref_logged(db, device_id: str, action: str, ref: str) -> bool:
    return bool(db.one("SELECT 1 FROM actuation_log WHERE device_id=? AND action=? AND ref=? AND ts>?",
                       (device_id, action, ref, time.time() - WINDOW_S)))


def record_actuation(db, device_id: str, action: str, ref: str, approval_id: int | None = None,
                     task_id: int | None = None, actor: Any = None, source: str = "approval") -> None:
    db.x("INSERT INTO actuation_log(ts, device_id, action, ref, approval_id, task_id, actor, source) "
         "VALUES (?,?,?,?,?,?,?,?)",
         (time.time(), device_id, action, ref, approval_id, task_id, str(actor) if actor else None, source))


# ----------------------------------------------------------------------------- interlocks
@dataclass
class ActuationRequest:
    device_id: str
    action: str
    state: dict | None = None
    params: dict = field(default_factory=dict)
    ref: str | None = None          # proposal/approval id; same ref counts once for the rate limit
    approval_id: int | None = None
    task_id: int | None = None


@dataclass
class InterlockResult:
    allowed: bool
    reason: str = ""
    source: str = ""


@dataclass
class Verdict:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    recent: int = 0
    limit: int | None = None


Interlock = Callable[[ActuationRequest], "InterlockResult | None"]
_interlocks: list[Interlock] = []
_state_provider: list[Callable[[str], "dict | None"]] = []
_safe_state_resolvers: list[Callable[[ActuationRequest], bool]] = []

BLOCKING_STATES = {"LOCKOUT", "LOCKED_OUT", "FAULT", "FAULTED", "ERROR", "GROUND_FAULT", "GROUNDFAILURE",
                   "GROUND_FAILURE", "ESTOP", "E_STOP", "EMERGENCY_STOP", "TRIPPED", "OVERTEMP", "OVERHEAT",
                   "UNAVAILABLE_FAULT"}
_STATUS_FIELDS = ("status", "state", "mode", "cp_state", "error_code", "fault_state")
_FLAG_FIELDS = ("lockout", "fault", "ground_fault", "estop", "e_stop", "tripped", "faulted")


def default_interlock(req: ActuationRequest) -> InterlockResult:
    st = req.state
    if not st:
        return InterlockResult(False, "không biết trạng thái thiết bị -> từ chối (fail closed)", "default")
    for k in _STATUS_FIELDS:
        v = st.get(k)
        if isinstance(v, str) and re.sub(r"[\s-]+", "_", v.strip()).upper() in BLOCKING_STATES:
            return InterlockResult(False, f"thiết bị ở trạng thái {k}={v}: cần kỹ thuật viên tại chỗ", "default")
    for k in _FLAG_FIELDS:
        if st.get(k):
            return InterlockResult(False, f"cờ {k} đang bật: cần kỹ thuật viên tại chỗ", "default")
    return InterlockResult(True, "", "default")


def register_interlock(fn: Interlock) -> Interlock:
    if fn not in _interlocks:
        _interlocks.append(fn)
    return fn


def unregister_interlock(fn: Interlock) -> None:
    if fn in _interlocks:
        _interlocks.remove(fn)


def register_safe_state_resolver(fn: Callable[[ActuationRequest], bool]) -> Callable[[ActuationRequest], bool]:
    """Register ``fn(req) -> bool``: True only when the DEVICE PROFILE declares ``req``'s value as the protective
    state of its capability (stop / de-energise). Must derive from the profile, never from caller-supplied flags."""
    if fn not in _safe_state_resolvers:
        _safe_state_resolvers.append(fn)
    return fn


def unregister_safe_state_resolver(fn) -> None:
    if fn in _safe_state_resolvers:
        _safe_state_resolvers.remove(fn)


def is_protective(req: ActuationRequest) -> bool:
    """A protective (fail-safe) command: some resolver confirms it; any resolver error -> not protective."""
    for fn in _safe_state_resolvers:
        try:
            if fn(req) is True:
                return True
        except Exception:  # noqa: BLE001
            return False
    return False


def register_state_provider(fn: Callable[[str], "dict | None"] | None) -> None:
    """Set (or clear with None) the device-state lookup used at approval time."""
    _state_provider.clear()
    if fn is not None:
        _state_provider.append(fn)


def device_state(device_id: str) -> tuple[bool, dict | None]:
    """(provider_registered, state)."""
    if not _state_provider:
        return False, None
    try:
        return True, _state_provider[0](device_id)
    except Exception:  # noqa: BLE001 — unknown state, interlock will fail closed
        return True, None


def check_interlocks(req: ActuationRequest) -> InterlockResult:
    # A protective stop / de-energise must not be blocked by "device is faulted / unknown state" (that is exactly
    # when it is needed). Approval, two-person rule and value-domain checks still apply elsewhere; registered
    # interlocks still run and decide for themselves (the registry interlock exempts declared safe values).
    chain = list(_interlocks) if is_protective(req) else [default_interlock, *_interlocks]
    for fn in chain:
        try:
            r = fn(req)
        except Exception as exc:  # noqa: BLE001
            return InterlockResult(False, f"interlock lỗi ({type(exc).__name__}) -> từ chối", getattr(fn, "__name__", "?"))
        if r is not None and not r.allowed:
            r.source = r.source or getattr(fn, "__name__", "?")
            return r
    return InterlockResult(True)


def check_actuation(db, req: ActuationRequest, policy: dict | None = None, actor: Any = None,
                    record: bool = True) -> Verdict:
    """Interlocks + rate limit for one actuation. On success (and record=True) logs it for the rate limit.
    Every verdict is written to the audit log."""
    ensure_schema(db)
    reasons = []
    il = check_interlocks(req)
    if not il.allowed:
        reasons.append(f"interlock[{il.source}]: {il.reason}")
    limit = rate_limit_for(req.action, policy)
    if limit is None and req.action not in PHYSICAL_ACTIONS:
        limit = int(((policy or {}).get("actuation_rate_limit") or {}).get("default", DEFAULT_RATE_PER_HOUR))
    ref = str(req.ref or req.approval_id or f"adhoc-{time.time_ns()}")
    with _lock:
        recent = recent_actuations(db, req.device_id, req.action)
        already = _ref_logged(db, req.device_id, req.action, ref)
        if limit is not None and not already and recent >= limit and not is_protective(req):
            reasons.append(f"rate limit: {recent} lần {req.action} cho {req.device_id} trong 1 giờ (tối đa {limit})")
        ok = not reasons
        if ok and record and not already:
            record_actuation(db, req.device_id, req.action, ref, req.approval_id, req.task_id, actor, "gateway")
    audit_append(db, "actuation_allowed" if ok else "actuation_refused", actor, req.approval_id, req.task_id,
                 req.action, {"device_id": req.device_id, "reasons": reasons, "ref": ref, "params": req.params,
                              "protective_bypass": is_protective(req)})
    return Verdict(ok, reasons, recent, limit)
