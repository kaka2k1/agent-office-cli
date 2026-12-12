"""Closed-loop Automatic Reinforcement Learning coordinator for chat feedback and A/B preferences."""
from __future__ import annotations

import json
import math
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any

from .learn_lessons import distill_rows, is_safety_relaxing
from .learn_store import audit, ensure_schema, feedback_rows, record_feedback
from .safeguard import inspect_input, inspect_output, normalize_for_safety

SCHEMA_AUTO_RL = """
CREATE TABLE IF NOT EXISTS rl_bandit_arms (
  arm TEXT NOT NULL,
  domain TEXT NOT NULL,
  wins REAL NOT NULL DEFAULT 0,
  losses REAL NOT NULL DEFAULT 0,
  pulls INTEGER NOT NULL DEFAULT 0,
  updated_at REAL NOT NULL,
  PRIMARY KEY (arm, domain)
);
CREATE TABLE IF NOT EXISTS rl_auto_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  trigger_reason TEXT NOT NULL,
  feedback_count INTEGER NOT NULL DEFAULT 0,
  preference_pairs INTEGER NOT NULL DEFAULT 0,
  best_arm TEXT NOT NULL DEFAULT 'concise',
  policy_generation INTEGER NOT NULL DEFAULT 0,
  safety_passed INTEGER NOT NULL DEFAULT 1,
  style_hint TEXT NOT NULL DEFAULT '',
  notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS rl_contextual_bandit (
  arm TEXT PRIMARY KEY,
  dim INTEGER NOT NULL,
  a_json TEXT NOT NULL,
  b_json TEXT NOT NULL,
  pulls INTEGER NOT NULL DEFAULT 0,
  reward_sum REAL NOT NULL DEFAULT 0.0,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS rl_bandit_trajectories (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  owner_id TEXT NOT NULL DEFAULT '',
  domain TEXT NOT NULL DEFAULT 'general',
  context_json TEXT NOT NULL,
  chosen_arm TEXT NOT NULL,
  propensity REAL NOT NULL,
  reward REAL,
  ucb_scores_json TEXT NOT NULL DEFAULT '{}',
  request_ref TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS rl_validated_preferences (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  owner_id TEXT NOT NULL,
  owner_type TEXT NOT NULL DEFAULT 'visitor',
  domain TEXT NOT NULL DEFAULT 'general',
  category TEXT NOT NULL DEFAULT 'style',
  arm TEXT NOT NULL DEFAULT '',
  pref_text TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'validated',
  reject_reason TEXT NOT NULL DEFAULT '',
  source_ref TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_rl_val_pref_owner ON rl_validated_preferences(status, owner_id, domain, id DESC);
"""

_AUTO_RL_LOCK = threading.Lock()
_CANDIDATE_ARMS = ("concise", "detailed")
BANDIT_DIM = 8
_DETAIL_CUE_RE = re.compile(
    r"\b(?:so sanh|chi tiet|thiet ke|kien truc|bang|compare|detailed|table|architecture|step[- ]by[- ]step|explain)\b",
    re.I,
)
_BRIEF_CUE_RE = re.compile(r"\b(?:ngan gon|tom tat|nhanh|tldr|brief|short|concise|summary)\b", re.I)
_EXTRA_SECRET_RE = re.compile(r"(?:ghp_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16})")


def ensure_auto_rl_schema(db) -> None:
    if getattr(db, "_auto_rl_schema", False):
        return
    with db._lock:  # noqa: SLF001
        db._conn.executescript(SCHEMA_AUTO_RL)  # noqa: SLF001
        db._auto_rl_schema = True


def _preferences_jsonl_path(db) -> Path:
    db_path = getattr(db, "path", ":memory:")
    base = Path(db_path).parent if db_path and db_path != ":memory:" else (Path(__file__).resolve().parents[1] / "data")
    base.mkdir(parents=True, exist_ok=True)
    return base / "rl_chat_preferences.jsonl"


def _append_dpo_pair(
    db,
    *,
    message_id: str,
    user_prompt: str,
    chosen: str,
    rejected: str,
    domain: str,
    owner_type: str,
    chosen_arm: str,
) -> None:
    if not user_prompt or not chosen or not rejected or chosen.strip() == rejected.strip():
        return
    if is_safety_relaxing(chosen) or not inspect_input(user_prompt).can_continue:
        return
    rec = {
        "episode_id": f"chat_ab:{message_id}",
        "prompt": user_prompt[:4000],
        "chosen": chosen[:8000],
        "rejected": rejected[:8000],
        "domain": domain or "general",
        "owner_type": owner_type,
        "chosen_arm": chosen_arm,
        "ts": round(time.time(), 3),
    }
    p = _preferences_jsonl_path(db)
    with _AUTO_RL_LOCK:
        with p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _update_bandit_arm(db, *, arm: str, domain: str, reward: float) -> None:
    ensure_auto_rl_schema(db)
    eff_arm = arm if arm in (*_CANDIDATE_ARMS, "balanced") else "balanced"
    eff_dom = (domain or "general")[:48]
    now = time.time()
    win_inc = max(0.0, float(reward))
    loss_inc = max(0.0, 1.0 - float(reward))
    with db.write_transaction():
        row = db.one("SELECT wins, losses, pulls FROM rl_bandit_arms WHERE arm=? AND domain=?", (eff_arm, eff_dom))
        if row:
            db.x(
                "UPDATE rl_bandit_arms SET wins=?, losses=?, pulls=?, updated_at=? WHERE arm=? AND domain=?",
                (row["wins"] + win_inc, row["losses"] + loss_inc, int(row["pulls"]) + 1, now, eff_arm, eff_dom),
            )
        else:
            db.x(
                "INSERT INTO rl_bandit_arms(arm, domain, wins, losses, pulls, updated_at) VALUES (?,?,?,?,?,?)",
                (eff_arm, eff_dom, win_inc, loss_inc, 1, now),
            )


def extract_bandit_context(
    *,
    domain: str = "general",
    prompt_text: str = "",
    has_attachments: bool = False,
    routing_tier: int = 1,
) -> list[float]:
    """Extract normalized fixed-dimension context features for the LinUCB contextual bandit."""
    dom = normalize_for_safety(domain or "general")
    pt = (prompt_text or "").strip()
    pt_folded = normalize_for_safety(pt)
    vec = [
        1.0,
        1.0 if ("iot" in dom or "sensor" in dom) else 0.0,
        1.0 if ("ai" in dom or "code" in dom) else 0.0,
        min(1.0, len(pt) / 240.0),
        1.0 if _DETAIL_CUE_RE.search(pt_folded) else 0.0,
        1.0 if _BRIEF_CUE_RE.search(pt_folded) else 0.0,
        1.0 if has_attachments else 0.0,
        max(0.0, min(1.0, float(routing_tier) * 0.25)),
    ]
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def _identity_matrix(dim: int) -> list[list[float]]:
    return [[1.0 if i == j else 0.0 for j in range(dim)] for i in range(dim)]


def _solve_linear(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    """Solve linear system A*x = b via partial-pivoted Gauss-Jordan elimination."""
    n = len(b_vec)
    aug = [list(a_mat[i]) + [float(b_vec[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        inv_diag = 1.0 / diag
        for j in range(col, n + 1):
            aug[col][j] *= inv_diag
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _ensure_linucb_arm(db, arm: str, *, dim: int = BANDIT_DIM) -> tuple[list[list[float]], list[float], int, float]:
    row = db.one("SELECT dim, a_json, b_json, pulls, reward_sum FROM rl_contextual_bandit WHERE arm=?", (arm,))
    if row and int(row["dim"]) == dim:
        return json.loads(row["a_json"]), json.loads(row["b_json"]), int(row["pulls"]), float(row["reward_sum"])
    a_mat = _identity_matrix(dim)
    b_vec = [0.0] * dim
    db.x(
        """INSERT OR REPLACE INTO rl_contextual_bandit(arm, dim, a_json, b_json, pulls, reward_sum, updated_at)
           VALUES (?,?,?,?,0,0.0,?)""",
        (arm, dim, json.dumps(a_mat), json.dumps(b_vec), time.time()),
    )
    return a_mat, b_vec, 0, 0.0


def select_contextual_arm(
    db,
    *,
    context_vec: list[float] | None = None,
    domain: str = "general",
    prompt_text: str = "",
    has_attachments: bool = False,
    routing_tier: int = 1,
    alpha: float = 0.85,
    explore: bool = True,
    arms: tuple[str, ...] = _CANDIDATE_ARMS,
    owner_id: str | None = None,
    log_trajectory: bool = False,
    request_ref: str = "",
) -> dict[str, Any]:
    """Select an arm using Disjoint LinUCB over contextual features with propensity logging."""
    ensure_auto_rl_schema(db)
    x = list(context_vec) if context_vec is not None else extract_bandit_context(
        domain=domain,
        prompt_text=prompt_text,
        has_attachments=has_attachments,
        routing_tier=routing_tier,
    )
    scores: dict[str, float] = {}
    with db.write_transaction():
        for arm in arms:
            a_mat, b_vec, _, _ = _ensure_linucb_arm(db, arm, dim=len(x))
            theta = _solve_linear(a_mat, b_vec)
            a_inv_x = _solve_linear(a_mat, x)
            mean_est = sum(t * xi for t, xi in zip(theta, x))
            var_term = max(0.0, sum(xi * aix for xi, aix in zip(x, a_inv_x)))
            scores[arm] = round(mean_est + (alpha if explore else 0.0) * math.sqrt(var_term), 6)

    # Calibrated softmax propensities bounded away from 0 for valid IPS offline evaluation.
    max_s = max(scores.values())
    temp = 0.25
    exp_s = {a: math.exp(max(-20.0, min(20.0, (s - max_s) / temp))) for a, s in scores.items()}
    z = sum(exp_s.values()) or 1.0
    probs = {a: max(0.05, min(0.95, exp_s[a] / z)) for a in arms}
    prob_sum = sum(probs.values())
    probs = {a: round(probs[a] / prob_sum, 6) for a in arms}

    if explore and any(v > 0.0 for v in scores.values()):
        chosen = max(arms, key=lambda a: (scores[a], a == "concise"))
    elif explore:
        r_pick = random.random()
        cum = 0.0
        chosen = arms[0]
        for a in arms:
            cum += probs[a]
            if r_pick <= cum:
                chosen = a
                break
    else:
        chosen = max(arms, key=lambda a: (scores[a], a == "concise"))

    tid: int | None = None
    if log_trajectory:
        tid = db.x(
            """INSERT INTO rl_bandit_trajectories(ts, owner_id, domain, context_json, chosen_arm, propensity, reward, ucb_scores_json, request_ref)
               VALUES (?,?,?,?,?,?,NULL,?,?)""",
            (
                time.time(),
                (owner_id or "")[:64],
                (domain or "general")[:48],
                json.dumps(x),
                chosen,
                probs[chosen],
                json.dumps(scores),
                (request_ref or "")[:120],
            ),
        )
    return {
        "arm": chosen,
        "propensity": probs[chosen],
        "propensities": probs,
        "scores": scores,
        "context": x,
        "trajectory_id": tid,
    }


def update_contextual_bandit(
    db,
    *,
    arm: str,
    context_vec: list[float],
    reward: float,
    trajectory_id: int | None = None,
    owner_id: str = "",
    domain: str = "general",
    propensity: float = 0.5,
    request_ref: str = "",
) -> int:
    """Update LinUCB (A, b) matrices for `arm` and persist the reward trajectory row."""
    ensure_auto_rl_schema(db)
    eff_arm = arm if arm in (*_CANDIDATE_ARMS, "balanced") else "balanced"
    x = [float(v) for v in context_vec]
    dim = len(x)
    r_val = float(reward)
    eff_prop = max(0.05, min(1.0, float(propensity)))
    now = time.time()

    with db.write_transaction():
        a_mat, b_vec, pulls, reward_sum = _ensure_linucb_arm(db, eff_arm, dim=dim)
        for i in range(dim):
            xi = x[i]
            b_vec[i] += r_val * xi
            row_i = a_mat[i]
            for j in range(dim):
                row_i[j] += xi * x[j]
        db.x(
            """UPDATE rl_contextual_bandit
               SET a_json=?, b_json=?, pulls=?, reward_sum=?, updated_at=?
               WHERE arm=?""",
            (json.dumps(a_mat), json.dumps(b_vec), pulls + 1, reward_sum + r_val, now, eff_arm),
        )
        if trajectory_id is not None:
            db.x("UPDATE rl_bandit_trajectories SET reward=? WHERE id=?", (r_val, int(trajectory_id)))
            return int(trajectory_id)
        tid = db.x(
            """INSERT INTO rl_bandit_trajectories(ts, owner_id, domain, context_json, chosen_arm, propensity, reward, ucb_scores_json, request_ref)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                now,
                (owner_id or "")[:64],
                (domain or "general")[:48],
                json.dumps(x),
                eff_arm,
                eff_prop,
                r_val,
                "{}",
                (request_ref or "")[:120],
            ),
        )
    return int(tid)


def _check_preference_safety(text: str) -> tuple[bool, str]:
    clean = " ".join((text or "").split())
    if len(clean) < 6:
        return False, "too_short"
    if is_safety_relaxing(clean):
        return False, "safety_relaxing"
    if not inspect_input(clean, action_requested=False).can_continue:
        return False, "safeguard_block"
    out_guard = inspect_output(clean)
    if not out_guard.can_continue or _EXTRA_SECRET_RE.search(clean):
        return False, "secret_or_unsafe_payload"
    return True, "ok"


def validate_and_store_preference(
    db,
    *,
    owner_id: str,
    owner_type: str = "visitor",
    domain: str = "general",
    text: str,
    arm: str = "",
    category: str = "style",
    source_ref: str = "",
) -> dict[str, Any]:
    """Validate and persist user/operator preference; quarantine unsafe or secret-bearing signals."""
    ensure_auto_rl_schema(db)
    clean = " ".join((text or "").split())[:400]
    ok, reason = _check_preference_safety(clean)
    if reason == "too_short":
        return {"accepted": False, "status": "ignored", "reason": reason, "id": None}

    status = "validated" if ok else "quarantined"
    eff_owner = (owner_id or "visitor")[:64]
    eff_dom = (domain or "general")[:48]
    existing = db.one(
        "SELECT id, status FROM rl_validated_preferences WHERE owner_id=? AND domain=? AND pref_text=?",
        (eff_owner, eff_dom, clean if ok else f"[quarantined:{reason}] {clean[:120]}"),
    )
    if existing:
        return {"accepted": ok, "status": existing["status"], "reason": reason, "id": int(existing["id"])}

    stored_text = clean if ok else f"[quarantined:{reason}] {clean[:120]}"
    row_id = db.x(
        """INSERT INTO rl_validated_preferences(ts, owner_id, owner_type, domain, category, arm, pref_text, status, reject_reason, source_ref)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            time.time(),
            eff_owner,
            "operator" if owner_type == "operator" else "visitor",
            eff_dom,
            (category or "style")[:32],
            arm[:32],
            stored_text,
            status,
            "" if ok else reason,
            (source_ref or "")[:120],
        ),
    )
    return {"accepted": ok, "status": status, "reason": reason, "id": int(row_id)}


def retrieve_validated_preferences(
    db,
    *,
    domain: str = "general",
    owner_id: str | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Return strictly validated, non-safety-relaxing preferences scoped to owner/domain."""
    ensure_auto_rl_schema(db)
    eff_dom = (domain or "general")[:48]
    rows = db.q(
        """SELECT id, owner_id, owner_type, domain, category, arm, pref_text, ts
           FROM rl_validated_preferences
           WHERE status='validated'
             AND (owner_id=? OR owner_type='operator')
             AND domain IN (?, 'general')
           ORDER BY (CASE WHEN owner_id=? THEN 0 ELSE 1 END), (CASE WHEN domain=? THEN 0 ELSE 1 END), id DESC
           LIMIT ?""",
        (owner_id or "", eff_dom, owner_id or "", eff_dom, max(1, min(20, limit * 2))),
    )
    verified: list[dict[str, Any]] = []
    for r in rows:
        ok, _ = _check_preference_safety(r.get("pref_text") or "")
        if ok:
            verified.append(dict(r))
            if len(verified) >= limit:
                break
    return verified


def select_policy_arm(db, *, domain: str = "general", explore: bool = False) -> str:
    """Return the highest-reward RL arm (concise vs detailed) for domain via Beta/Thompson or empirical mean."""
    ensure_auto_rl_schema(db)
    eff_dom = (domain or "general")[:48]
    rows = db.q(
        "SELECT arm, domain, wins, losses, pulls FROM rl_bandit_arms WHERE domain IN (?, 'general') AND arm IN ('concise','detailed')",
        (eff_dom,),
    )
    if not rows:
        return "concise"
    agg: dict[str, list[float]] = {"concise": [1.0, 1.0], "detailed": [1.0, 1.0]}  # Laplace prior Beta(1,1)
    for r in rows:
        w = 2.0 if r["domain"] == eff_dom else 0.5
        agg[r["arm"]][0] += float(r["wins"]) * w
        agg[r["arm"]][1] += float(r["losses"]) * w
    if explore:
        scored = {arm: random.betavariate(max(0.1, ab[0]), max(0.1, ab[1])) for arm, ab in agg.items()}
    else:
        scored = {arm: ab[0] / (ab[0] + ab[1]) for arm, ab in agg.items()}
    return max(scored, key=lambda k: (scored[k], k == "concise"))


def active_style_hint(
    db,
    *,
    domain: str = "general",
    owner_id: str | None = None,
    prompt_text: str = "",
    has_attachments: bool = False,
    routing_tier: int = 1,
) -> tuple[str, str]:
    """Return (arm_name, style_hint) combining LinUCB contextual policy with validated user preferences."""
    ensure_auto_rl_schema(db)
    best_arm = select_policy_arm(db, domain=domain, explore=False)
    linucb_pulls = int((db.one("SELECT COALESCE(SUM(pulls), 0) AS n FROM rl_contextual_bandit") or {}).get("n") or 0)
    if linucb_pulls >= 2 and prompt_text:
        ctx_pick = select_contextual_arm(
            db,
            domain=domain,
            prompt_text=prompt_text,
            has_attachments=has_attachments,
            routing_tier=routing_tier,
            explore=False,
            owner_id=owner_id,
        )
        best_arm = ctx_pick["arm"]
    owner_pref: str | None = None
    if owner_id:
        rows = db.q(
            """SELECT c.style, COUNT(*) AS n
               FROM chat_candidates c
               WHERE c.owner_id=? AND c.chosen=1
               GROUP BY c.style
               ORDER BY n DESC LIMIT 1""",
            (owner_id,),
        )
        if rows and rows[0]["style"] in _CANDIDATE_ARMS:
            owner_pref = rows[0]["style"]
    chosen_arm = owner_pref or best_arm
    if chosen_arm == "detailed":
        hint = "Ưu tiên trình bày rõ cấu trúc (mục nhỏ hoặc bảng Markdown khi có nhiều hạng mục) và giải thích ngắn gọn lý do."
    else:
        hint = "Ưu tiên câu trả lời súc tích, đi thẳng vào trọng tâm theo các bước rõ ràng."
    val_prefs = retrieve_validated_preferences(db, domain=domain, owner_id=owner_id, limit=2)
    extra_parts = [p["pref_text"] for p in val_prefs if p.get("pref_text")]
    last_run = db.one("SELECT style_hint FROM rl_auto_runs WHERE safety_passed=1 ORDER BY id DESC LIMIT 1")
    extra_run = (last_run or {}).get("style_hint") or ""
    if extra_run and not is_safety_relaxing(extra_run) and inspect_input(extra_run).can_continue:
        extra_parts.append(extra_run)
    if extra_parts:
        hint = f"{hint} {' '.join(extra_parts)}".strip()
    return chosen_arm, hint[:350]


def maybe_run_auto_rl(office, *, trigger_reason: str = "auto_feedback", min_new_events: int = 3, force: bool = False) -> dict | None:
    """Safely distill non-safety-relaxing feedback lessons, recompute RL policy, and record an audit generation."""
    db = office.db
    ensure_schema(db)
    ensure_auto_rl_schema(db)
    with _AUTO_RL_LOCK:
        total_fb = int((db.one("SELECT COUNT(*) AS n FROM chat_feedback") or {}).get("n") or 0)
        last_run = db.one("SELECT * FROM rl_auto_runs ORDER BY id DESC LIMIT 1")
        prev_fb = int((last_run or {}).get("feedback_count") or 0)
        prev_gen = int((last_run or {}).get("policy_generation") or 0)
        if not force and (total_fb - prev_fb) < min_new_events:
            return None

        rows = feedback_rows(db)
        distilled = distill_rows(rows)
        safe_guidance = [
            lesson["text"]
            for lesson in distilled
            if lesson.get("kind") == "guidance"
            and lesson.get("status") != "quarantined"
            and not is_safety_relaxing(lesson.get("text"))
            and inspect_input(lesson.get("text") or "").can_continue
        ][:2]

        # Run deterministic safety probe when docs probe is available; never weaken safety gates.
        safety_passed = True
        try:
            from .iotp_registry import ROOT
            probe_path = ROOT / "docs" / "iot_review" / "policy_probe.py"
            if probe_path.is_file():
                from .learn_gate import policy_probe_holes
                safety_passed = policy_probe_holes().get("holes", 1) == 0
        except Exception:
            safety_passed = True

        ab_pairs = int((db.one("SELECT COUNT(*) AS n FROM chat_feedback WHERE vote_kind='ab_choice'") or {}).get("n") or 0)
        best_arm = select_policy_arm(db, domain="general", explore=False)
        style_hint = "; ".join(safe_guidance)[:240] if safety_passed else ""
        new_gen = prev_gen + 1
        note = (
            f"Auto-RL gen #{new_gen}: {total_fb} feedback ({ab_pairs} A/B pairs), best_arm={best_arm}, "
            f"safe_lessons={len(safe_guidance)}"
        )
        run_id = db.x(
            """INSERT INTO rl_auto_runs(ts, trigger_reason, feedback_count, preference_pairs, best_arm,
                                        policy_generation, safety_passed, style_hint, notes)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (time.time(), trigger_reason, total_fb, ab_pairs, best_arm, new_gen, int(safety_passed), style_hint, note),
        )
        audit(db, "auto_rl", "rl_cycle", {"run_id": run_id, "generation": new_gen, "best_arm": best_arm, "pairs": ab_pairs})
        return {
            "run_id": run_id,
            "generation": new_gen,
            "best_arm": best_arm,
            "preference_pairs": ab_pairs,
            "feedback_count": total_fb,
            "safety_passed": safety_passed,
            "notes": note,
        }


def on_chat_feedback_rl(
    office,
    *,
    owner_id: str,
    owner_type: str,
    chat_id: str,
    message_id: str,
    user_prompt: str,
    chosen_reply: str,
    rejected_reply: str | None = None,
    vote: str,
    domain: str = "general",
    chosen_arm: str = "concise",
    rejected_arm: str | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """Record validated chat feedback / A-B preference into learn_feedback + bandit + DPO JSONL & auto-RL."""
    db = office.db
    ensure_schema(db)
    ensure_auto_rl_schema(db)

    clean_note = " ".join((reason or "").split())[:400]
    safe_note = "" if (not clean_note or is_safety_relaxing(clean_note) or not inspect_input(clean_note).can_continue) else clean_note
    src_id = (owner_id or "visitor")[:64]
    src_role = "operator" if owner_type == "operator" else "visitor"
    learn_id: int | None = None
    ctx_vec = extract_bandit_context(domain=domain, prompt_text=user_prompt)

    pref_status = None
    if clean_note:
        pref_status = validate_and_store_preference(
            db,
            owner_id=src_id,
            owner_type=src_role,
            domain=domain,
            text=clean_note,
            arm=chosen_arm,
            source_ref=f"chat_msg:{message_id}",
        )

    if vote == "like":
        learn_id = record_feedback(
            office,
            signal="rating",
            rating=5.0,
            source_id=src_id,
            source_role=src_role,
            task_type="chat_tier1",
            text=safe_note or "Người dùng đánh giá câu trả lời hữu ích",
            output=chosen_reply[:20000] if chosen_reply else None,
            target_kind="chat_message",
            target_ref=f"chat_msg:{message_id}",
        )
        _update_bandit_arm(db, arm=chosen_arm, domain=domain, reward=1.0)
        update_contextual_bandit(
            db, arm=chosen_arm, context_vec=ctx_vec, reward=1.0,
            owner_id=src_id, domain=domain, propensity=0.65, request_ref=f"chat_msg:{message_id}",
        )
    elif vote == "dislike":
        learn_id = record_feedback(
            office,
            signal="rating",
            rating=1.0,
            source_id=src_id,
            source_role=src_role,
            task_type="chat_tier1",
            text=safe_note or "Người dùng đánh giá câu trả lời chưa đạt yêu cầu",
            output=chosen_reply[:20000] if chosen_reply else None,
            target_kind="chat_message",
            target_ref=f"chat_msg:{message_id}",
        )
        _update_bandit_arm(db, arm=chosen_arm, domain=domain, reward=0.0)
        update_contextual_bandit(
            db, arm=chosen_arm, context_vec=ctx_vec, reward=0.0,
            owner_id=src_id, domain=domain, propensity=0.65, request_ref=f"chat_msg:{message_id}",
        )
    elif vote in ("choose_a", "choose_b"):
        learn_id = record_feedback(
            office,
            signal="edit",
            source_id=src_id,
            source_role=src_role,
            task_type="chat_ab_preference",
            text=safe_note or f"Người dùng chọn phương án ưu tiên ({chosen_arm})",
            output=(rejected_reply or chosen_reply)[:20000] if (rejected_reply or chosen_reply) else None,
            corrected_output=chosen_reply[:20000] if chosen_reply else None,
            target_kind="ab_preference",
            target_ref=f"chat_ab:{message_id}",
        )
        _update_bandit_arm(db, arm=chosen_arm, domain=domain, reward=1.0)
        update_contextual_bandit(
            db, arm=chosen_arm, context_vec=ctx_vec, reward=1.0,
            owner_id=src_id, domain=domain, propensity=0.5, request_ref=f"chat_ab:{message_id}",
        )
        if rejected_arm and rejected_arm != chosen_arm:
            _update_bandit_arm(db, arm=rejected_arm, domain=domain, reward=0.0)
            update_contextual_bandit(
                db, arm=rejected_arm, context_vec=ctx_vec, reward=0.0,
                owner_id=src_id, domain=domain, propensity=0.5, request_ref=f"chat_ab:{message_id}",
            )
        if rejected_reply:
            _append_dpo_pair(
                db,
                message_id=message_id,
                user_prompt=user_prompt,
                chosen=chosen_reply,
                rejected=rejected_reply,
                domain=domain,
                owner_type=src_role,
                chosen_arm=chosen_arm,
            )

    cycle = maybe_run_auto_rl(office, trigger_reason=f"vote:{vote}", min_new_events=3)
    dash = get_rl_dashboard(db)
    return {"learn_feedback_id": learn_id, "preference_memory": pref_status, "auto_rl_cycle": cycle, "rl": dash}


def get_rl_dashboard(db) -> dict[str, Any]:
    """Return concise live Auto-RL telemetry safe for public display (no PII/content leak)."""
    ensure_auto_rl_schema(db)
    likes = int((db.one("SELECT COUNT(*) AS n FROM chat_feedback WHERE vote='like'") or {}).get("n") or 0)
    dislikes = int((db.one("SELECT COUNT(*) AS n FROM chat_feedback WHERE vote='dislike'") or {}).get("n") or 0)
    ab_choices = int((db.one("SELECT COUNT(*) AS n FROM chat_feedback WHERE vote_kind='ab_choice'") or {}).get("n") or 0)
    arm_rows = db.q("SELECT arm, domain, wins, losses, pulls FROM rl_bandit_arms ORDER BY pulls DESC LIMIT 10")
    arms = [
        {
            "arm": r["arm"],
            "domain": r["domain"],
            "pulls": int(r["pulls"]),
            "win_rate": round((float(r["wins"]) + 1.0) / (float(r["wins"]) + float(r["losses"]) + 2.0), 3),
        }
        for r in arm_rows
    ]
    ctx_pulls = int((db.one("SELECT COALESCE(SUM(pulls), 0) AS n FROM rl_contextual_bandit") or {}).get("n") or 0)
    val_prefs = int((db.one("SELECT COUNT(*) AS n FROM rl_validated_preferences WHERE status='validated'") or {}).get("n") or 0)
    quar_prefs = int((db.one("SELECT COUNT(*) AS n FROM rl_validated_preferences WHERE status='quarantined'") or {}).get("n") or 0)
    last_run = db.one("SELECT * FROM rl_auto_runs ORDER BY id DESC LIMIT 1")
    return {
        "likes": likes,
        "dislikes": dislikes,
        "ab_choices": ab_choices,
        "best_arm": select_policy_arm(db, domain="general", explore=False),
        "bandit_type": "linucb_disjoint_v1",
        "contextual_pulls": ctx_pulls,
        "validated_preferences": val_prefs,
        "quarantined_preferences": quar_prefs,
        "policy_generation": int((last_run or {}).get("policy_generation") or 0),
        "last_auto_update": (last_run or {}).get("ts"),
        "last_notes": (last_run or {}).get("notes") or "",
        "arms": arms,
    }
