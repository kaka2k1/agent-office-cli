"""Feedback capture for the learning loop (OpenClaw-RL style next-state signals), stored in the office DB.

Signal types (column `signal`) and the label they imply about the agent output (`label`: 1 good / 0 bad):
  approve      operator approved the proposed action/output                         label 1
  reject       operator rejected it                                                 label 0
  edit         operator approved an edited version (corrected_output = edit)        label 0
  correction   free-text / structured correction of an output or finding           label 0
  confirm      operator says a finding/alert is real                               label 1
  false_alarm  operator says a finding/alert is a false alarm                      label 0
  rating       1-5 stars; >=4 -> 1, <=2 -> 0, 3 -> None
  outcome      LATER verified result (repair ticket, measurement, incident review): verified=1,
               label = 1 confirmed / 0 refuted; `target_ref` links it to the earlier output/finding.

Context = (device_type, task_type); source = (source_id, source_role). Verified outcomes are the ground truth
used by learn_reliability to weight every unverified signal per source x context (Ctx-EB, ported from NRF).
Feedback is data for lessons/training only: nothing here is read by policy.py or the actuation gateway.
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from collections import defaultdict

SIGNALS = {"approve", "reject", "edit", "correction", "confirm", "false_alarm", "rating", "outcome"}
LABEL = {"approve": 1, "reject": 0, "edit": 0, "correction": 0, "confirm": 1, "false_alarm": 0}

SCHEMA = """
CREATE TABLE IF NOT EXISTS learn_feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  task_id INTEGER, approval_id INTEGER, agent_id TEXT,
  signal TEXT NOT NULL, label INTEGER, rating REAL,
  text TEXT, output TEXT, corrected_output TEXT,
  source_id TEXT NOT NULL, source_role TEXT NOT NULL DEFAULT 'operator',
  device_type TEXT, task_type TEXT, target_kind TEXT, target_ref TEXT,
  verified INTEGER NOT NULL DEFAULT 0,
  action TEXT, physical INTEGER NOT NULL DEFAULT 0,
  detector_score REAL,
  meta_json TEXT,
  superseded_by INTEGER
);
CREATE INDEX IF NOT EXISTS ix_lf_target ON learn_feedback(target_ref);
CREATE INDEX IF NOT EXISTS ix_lf_task_kind ON learn_feedback(task_id, target_kind);
CREATE TABLE IF NOT EXISTS learn_lessons (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created REAL NOT NULL,
  set_id INTEGER,
  kind TEXT NOT NULL,              -- guidance | param
  device_type TEXT, task_type TEXT,
  text TEXT NOT NULL,
  param TEXT,                      -- JSON {"device_type":..,"param":..,"value":..} for kind=param
  weight REAL NOT NULL,
  provenance TEXT NOT NULL,        -- JSON list of feedback ids
  status TEXT NOT NULL,            -- candidate | quarantined | conflict
  reason TEXT
);
CREATE TABLE IF NOT EXISTS learn_sets (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created REAL NOT NULL,
  status TEXT NOT NULL,            -- candidate | gate_failed | active | retired | rejected | rolled_back
  parent_id INTEGER,
  gate TEXT, gate_passed INTEGER,
  proposed_by TEXT, decided_by TEXT, decided_at REAL, note TEXT
);
CREATE TABLE IF NOT EXISTS learn_audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL, actor TEXT, event TEXT NOT NULL, data TEXT
);
"""

PHYSICAL_ACTIONS = {"device_control", "device_actuate", "mqtt_publish", "ocpp_command", "remote_shell",
                    "firmware_ota", "device_reset"}


def ensure_schema(db) -> None:
    if getattr(db, "_learn_schema", False):
        return
    with db._lock:  # noqa: SLF001 — same process-wide lock as every other DB call
        db._conn.executescript(SCHEMA)  # noqa: SLF001
        cols = {row["name"] for row in db.q("PRAGMA table_info(learn_feedback)")}
        missing = [(c, d) for c, d in (("detector_score", "REAL"), ("meta_json", "TEXT"), ("superseded_by", "INTEGER"))
                   if c not in cols]
        if missing:
            with db.write_transaction():
                cols_now = {row["name"] for row in db.q("PRAGMA table_info(learn_feedback)")}
                for col_name, col_def in missing:
                    if col_name not in cols_now:
                        db.x(f"ALTER TABLE learn_feedback ADD COLUMN {col_name} {col_def}")
        db._learn_schema = True


def audit(db, actor: str | None, event: str, data: dict | None = None) -> None:
    ensure_schema(db)
    db.x("INSERT INTO learn_audit(ts, actor, event, data) VALUES (?,?,?,?)",
         (time.time(), actor, event, json.dumps(data or {}, ensure_ascii=False)))


def _device_type_from_text(text: str) -> str | None:
    try:
        from .iotp_registry import load_types
        types = load_types()
    except Exception:  # noqa: BLE001
        return None
    low = (text or "").lower()
    for t in types:
        if t in low or t.replace("_", " ") in low:
            return t
    hints = {"ev_charger": r"\b(sạc|charger|evse|ocpp)\b", "pump_motor": r"\b(bơm|pump|motor|động cơ|rung)\b",
             "hvac_thermostat": r"\b(hvac|thermostat|điều hoà|điều hòa|chiller)\b",
             "energy_meter": r"\b(công tơ|đồng hồ điện|energy meter|smart meter)\b",
             "env_sensor": r"\b(cảm biến môi trường|co2|độ ẩm|humidity)\b",
             "smart_lock": r"\b(khoá|khóa|lock)\b", "gateway": r"\b(gateway|edge)\b"}
    for t, rx in hints.items():
        if t in types and re.search(rx, low):
            return t
    return None


def record_feedback(office, *, signal: str, source_id: str, source_role: str = "operator",
                    task_id: int | None = None, approval_id: int | None = None, agent_id: str | None = None,
                    rating: float | None = None, label: int | None = None, text: str | None = None,
                    output: str | None = None, corrected_output: str | None = None,
                    device_type: str | None = None, task_type: str | None = None,
                    target_kind: str | None = None, target_ref: str | None = None,
                    verified: bool = False, action: str | None = None,
                    detector_score: float | None = None,
                    meta_json: str | dict | None = None) -> int:
    db = office.db
    ensure_schema(db)
    if signal not in SIGNALS:
        raise ValueError(f"signal phải thuộc {sorted(SIGNALS)}")
    if not source_id or len(source_id) > 64:
        raise ValueError("source_id bắt buộc (≤64 ký tự)")
    if signal == "rating":
        if rating is None or not 1 <= float(rating) <= 5:
            raise ValueError("rating 1-5")
        label = 1 if rating >= 4 else (0 if rating <= 2 else None)
    elif signal == "outcome":
        if label not in (0, 1) or not target_ref:
            raise ValueError("outcome cần label 0/1 và target_ref")
        if target_kind == "corrected_output":
            match = re.fullmatch(r"feedback:([1-9][0-9]{0,17})", target_ref)
            correction = db.one("SELECT corrected_output FROM learn_feedback WHERE id=?", (int(match[1]),)) if match else None
            if not correction or not correction["corrected_output"]:
                raise ValueError("outcome corrected_output cần target_ref feedback:<id> của bản sửa")
        verified = True
    else:
        label = LABEL[signal]
    if signal != "outcome" and verified:
        raise ValueError("chỉ signal outcome mới được đánh dấu verified")
    if detector_score is not None and (not math.isfinite(detector_score) or not 0 <= detector_score <= 1):
        raise ValueError("detector_score phải thuộc [0, 1]")
    task = office.get_task(task_id) if task_id else None
    if task:
        agent_id = agent_id or task.get("agent_id")
        device_type = device_type or _device_type_from_text(task.get("title", ""))
    for name, val, n in (("text", text, 4000), ("output", output, 20000), ("corrected_output", corrected_output, 20000)):
        if val is not None and len(val) > n:
            raise ValueError(f"{name} quá dài (>{n})")
    if isinstance(meta_json, dict):
        meta_json = json.dumps(meta_json, ensure_ascii=False)
    elif meta_json is not None and len(meta_json) > 20000:
        raise ValueError("meta_json quá dài (>20000)")
    fid = db.x(
        "INSERT INTO learn_feedback(ts, task_id, approval_id, agent_id, signal, label, rating, text, output, "
        "corrected_output, source_id, source_role, device_type, task_type, target_kind, target_ref, verified, "
        "action, physical, detector_score, meta_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (time.time(), task_id, approval_id, agent_id, signal, label, rating, text, output, corrected_output,
         source_id, source_role, device_type, task_type, target_kind, target_ref, int(bool(verified)),
         action, int(action in PHYSICAL_ACTIONS), detector_score, meta_json))
    audit(db, source_id, "feedback", {"id": fid, "signal": signal, "task_id": task_id, "verified": verified})
    return fid


def record_approval_signal(office, approval: dict, decided_by: str | None) -> int | None:
    """Hook called by core.Office.decide_approval after every human decision."""
    status = approval.get("status")
    signal = {"approved": "approve", "rejected": "reject", "edited": "edit"}.get(status)
    if signal is None:
        return None
    return record_feedback(
        office, signal=signal, source_id=decided_by or "operator", source_role="operator",
        task_id=approval.get("task_id"), approval_id=approval.get("id"), agent_id=approval.get("agent_id"),
        text=approval.get("note") or None, output=(approval.get("body") or "")[:20000] or None,
        corrected_output=approval.get("edited_body") if status == "edited" else None,
        task_type=approval.get("action"), target_ref=f"approval:{approval.get('id')}",
        action=approval.get("action"))


def feedback_rows(db, since: float = 0.0) -> list[dict]:
    ensure_schema(db)
    return db.q("SELECT * FROM learn_feedback WHERE ts>=? ORDER BY id", (since,))


def feedback_context(row: dict, *, include_finding: bool = True) -> str:
    keys = ("device_type", "task_type", "target_kind") if include_finding else ("device_type", "task_type")
    return "|".join(row.get(key) or "*" for key in keys)


def verification_ref(row: dict) -> str:
    return row.get("target_ref") or f"feedback:{row['id']}"


def verified_outcomes(rows: list[dict], *, corrections: bool = False) -> dict[str, int]:
    return {row["target_ref"]: row["label"] for row in rows
            if row["signal"] == "outcome" and row["verified"] and row.get("target_ref")
            and row.get("label") in (0, 1)
            and (row.get("target_kind") == "corrected_output") == corrections}


def pick_for_verification(rows: list[dict], budget: int, seed: int) -> list[dict]:
    """Proportionate stratified sampling with exact budget and randomized fractional quotas."""
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    truth = verified_outcomes(rows)
    corrections = verified_outcomes(rows, corrections=True)
    cells = defaultdict(list)
    for row in rows:
        if row["signal"] == "outcome" or row["verified"]:
            continue
        needs_correction = row.get("corrected_output") and f"feedback:{row['id']}" not in corrections
        if verification_ref(row) not in truth or needs_correction:
            cells[(row["source_id"], feedback_context(row))].append(row)
    size = sum(map(len, cells.values()))
    budget = min(budget, size)
    if not budget:
        return []
    # NRF finding 4: suspicion-first selection biases the reliability estimate. Shuffle each cell and
    # sample proportionally with a random offset; every eligible row has the same inclusion chance.
    rng = random.Random(seed)
    pool = []
    keys = sorted(cells)
    rng.shuffle(keys)
    for key in keys:
        cell = sorted(cells[key], key=lambda row: row["id"])
        rng.shuffle(cell)
        pool.extend(cell)
    offset = rng.randrange(size)
    sample = [pool[(offset + i * size) // budget] for i in range(budget)]
    rng.shuffle(sample)
    return sample
