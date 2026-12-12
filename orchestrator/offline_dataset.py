"""Offline SFT / DPO / Contextual-Bandit Dataset Pipeline & IPS Policy Evaluator."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .auto_rl import (
    _EXTRA_SECRET_RE,
    _preferences_jsonl_path,
    ensure_auto_rl_schema,
    select_contextual_arm,
)
from .cli_sessions import FEEDBACK_TAGS
from .learn_export import export as export_iot_learn
from .learn_lessons import is_safety_relaxing
from .safeguard import inspect_input, inspect_output

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\-\s]{7,14}\d)(?!\d)")


def _redact_pii(text: str) -> str:
    masked = _EMAIL_RE.sub("[REDACTED_EMAIL]", text or "")
    masked = _PHONE_RE.sub("[REDACTED_PHONE]", masked)
    return masked


def sanitize_record_text(text: str) -> tuple[str, bool, str]:
    """Validate and PII-redact text before admitting into offline RL/SFT datasets."""
    raw = (text or "").strip()
    if not raw:
        return "", False, "empty"
    if is_safety_relaxing(raw):
        return "", False, "safety_relaxing"
    if not inspect_input(raw, action_requested=False).can_continue:
        return "", False, "safeguard_block"
    if not inspect_output(raw).can_continue or _EXTRA_SECRET_RE.search(raw):
        return "", False, "secret_leak"
    return _redact_pii(raw), True, "ok"


def _sanitize_optional_text(value: Any, *, default: str = "") -> tuple[str, bool, str]:
    """Sanitize optional metadata text, returning default when empty."""
    raw = str(value or "").strip()
    if not raw:
        return default, True, "ok"
    return sanitize_record_text(raw)


def _make_dpo_record(
    *,
    prompt: str,
    chosen: str,
    rejected: str,
    domain: str,
    source: str,
    fingerprint: str,
    weight: float = 1.0,
    trajectory: dict[str, Any] | None = None,
    reward_breakdown: dict[str, Any] | None = None,
    trace_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical DPO JSONL row with consistent core fields across all sources."""
    row: dict[str, Any] = {
        "prompt": prompt,
        "trajectory": trajectory if trajectory is not None else {"messages": [], "trace": {"source_ref": source}},
        "chosen": chosen,
        "rejected": rejected,
        "reward_breakdown": reward_breakdown
        if reward_breakdown is not None
        else {
            "chosen_reward": 1.0,
            "rejected_reward": 0.0,
            "margin": 1.0,
            "components": {"preference_signal": 1.0, "safeguard_passed": 1.0},
            "feedback_rating": None,
            "feedback_tag": None,
        },
        "weight": float(weight),
        "domain": domain,
        "source": source,
        "trace_id": trace_id,
        "fingerprint": fingerprint,
    }
    if extra:
        row.update(extra)
    return row


def _fingerprint(*parts: str) -> str:
    joined = "\x1f".join(" ".join((p or "").split()).lower() for p in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _stratified_split(
    records: list[dict[str, Any]],
    *,
    eval_ratio: float = 0.2,
    key_fn=lambda r: str(r.get("domain") or "general"),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[key_fn(rec)].append(rec)

    train: list[dict[str, Any]] = []
    eval_set: list[dict[str, Any]] = []
    eff_ratio = max(0.0, min(0.5, float(eval_ratio)))
    for bname in sorted(buckets.keys()):
        items = sorted(buckets[bname], key=lambda r: str(r.get("fingerprint") or ""))
        n = len(items)
        if n <= 1 or eff_ratio == 0.0:
            train.extend(items)
            continue
        n_eval = max(1, int(round(n * eff_ratio)))
        if n_eval >= n:
            n_eval = n - 1
        eval_set.extend(items[:n_eval])
        train.extend(items[n_eval:])
    return train, eval_set


def _write_jsonl_hashed(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(payload, encoding="utf-8")
    tmp_path.replace(path)
    raw = path.read_bytes()
    return {
        "path": str(path),
        "rows": len(rows),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def evaluate_bandit_offline(
    db,
    *,
    trajectories: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute IPS and SNIPS offline policy evaluation estimates over logged bandit trajectories."""
    ensure_auto_rl_schema(db)
    if trajectories is None:
        rows = db.q(
            """SELECT id, ts, owner_id, domain, context_json, chosen_arm, propensity, reward, request_ref
               FROM rl_bandit_trajectories
               WHERE reward IS NOT NULL AND propensity > 0
               ORDER BY id ASC"""
        )
        trajectories = [
            {
                "id": int(r["id"]),
                "domain": r["domain"],
                "context": json.loads(r["context_json"]),
                "chosen_arm": r["chosen_arm"],
                "propensity": float(r["propensity"]),
                "reward": float(r["reward"]),
                "request_ref": r["request_ref"],
            }
            for r in rows
        ]

    n = len(trajectories)
    if n == 0:
        return {
            "total_trajectories": 0,
            "matched_count": 0,
            "coverage": 0.0,
            "behavior_avg_reward": 0.0,
            "ips_reward": 0.0,
            "snips_reward": 0.0,
        }

    total_beh = 0.0
    ips_sum = 0.0
    weight_sum = 0.0
    matched = 0

    for tr in trajectories:
        r_val = float(tr["reward"])
        prop = max(0.05, float(tr["propensity"]))
        total_beh += r_val
        pred = select_contextual_arm(
            db,
            context_vec=tr["context"],
            domain=str(tr.get("domain") or "general"),
            explore=False,
        )
        if pred["arm"] == tr["chosen_arm"]:
            matched += 1
            w = 1.0 / prop
            ips_sum += w * r_val
            weight_sum += w

    return {
        "total_trajectories": n,
        "matched_count": matched,
        "coverage": round(matched / n, 4),
        "behavior_avg_reward": round(total_beh / n, 4),
        "ips_reward": round(ips_sum / n, 4),
        "snips_reward": round(ips_sum / weight_sum, 4) if weight_sum > 0 else 0.0,
    }


def _sanitize_trajectory(messages: Any, trace: Any) -> tuple[dict[str, Any] | None, bool, str]:
    """Validate and sanitize CLI session messages and trace metadata for offline dataset export."""
    if not isinstance(messages, list) or not isinstance(trace, dict):
        return None, False, "malformed_session"

    clean_messages: list[dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            return None, False, "malformed_session"
        role_raw = str(msg.get("role") or "unknown").strip() or "unknown"
        role, ok_role, r_role = sanitize_record_text(role_raw)
        if not ok_role:
            return None, False, r_role
        raw_content = str(msg.get("content") or "").strip()
        if not raw_content:
            continue
        clean_content, ok_c, r_c = sanitize_record_text(raw_content)
        if not ok_c:
            return None, False, r_c
        clean_messages.append({"role": role, "content": clean_content})

    clean_trace: dict[str, Any] = {}
    for key in ("trace_id", "request_id", "routing_tier", "tier", "mode", "model_id", "model_name", "model"):
        val = trace.get(key)
        if isinstance(val, str) and val.strip():
            clean_val, ok_v, r_v = sanitize_record_text(val)
            if not ok_v:
                return None, False, r_v
            clean_trace[key] = clean_val

    for list_key in ("steps", "events", "tool_calls"):
        items = trace.get(list_key)
        if items is None:
            continue
        if not isinstance(items, list):
            return None, False, "malformed_session"
        clean_items: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                return None, False, "malformed_session"
            clean_item: dict[str, Any] = {}
            for ikey, ival in item.items():
                if isinstance(ival, str) and ival.strip():
                    c_ival, ok_iv, r_iv = sanitize_record_text(ival)
                    if not ok_iv:
                        return None, False, r_iv
                    clean_item[str(ikey)] = c_ival
                elif isinstance(ival, (int, float, bool)) or ival is None:
                    clean_item[str(ikey)] = ival
            if clean_item:
                clean_items.append(clean_item)
        clean_trace[list_key] = clean_items

    return {"messages": clean_messages, "trace": clean_trace}, True, "ok"


def _build_grpo_rows(dpo_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive grouped GRPO response/reward rows exclusively from vetted DPO preference pairs."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in dpo_rows:
        domain = str(row.get("domain") or "general")
        prompt = str(row.get("prompt") or "")
        groups[(domain, prompt)].append(row)

    grpo_rows: list[dict[str, Any]] = []
    for (domain, prompt), pairs in groups.items():
        by_response: dict[str, dict[str, Any]] = {}
        trace_ids: list[str] = []
        sources: list[str] = []
        for pair in pairs:
            tid = pair.get("trace_id")
            if isinstance(tid, str) and tid.strip() and tid not in trace_ids:
                trace_ids.append(tid.strip())
            src = str(pair.get("source") or "").strip()
            if src and src not in sources:
                sources.append(src)

            rb = pair.get("reward_breakdown") if isinstance(pair.get("reward_breakdown"), dict) else {}
            chosen_reward = float(rb.get("chosen_reward", 1.0))
            rejected_reward = float(rb.get("rejected_reward", 0.0))
            components = rb.get("components") if isinstance(rb.get("components"), dict) else {}

            for role, text, reward_val in (
                ("chosen", str(pair.get("chosen") or ""), chosen_reward),
                ("rejected", str(pair.get("rejected") or ""), rejected_reward),
            ):
                if not text:
                    continue
                existing = by_response.get(text)
                if existing is None or reward_val > float(existing["reward"]):
                    by_response[text] = {
                        "role": role,
                        "reward": reward_val,
                        "components": dict(components),
                    }

        if len(by_response) < 2:
            continue

        responses = list(by_response.keys())
        rewards = [float(by_response[resp]["reward"]) for resp in responses]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        advantages = [round((r - mean_r) / std_r, 6) if std_r > 0.0 else 0.0 for r in rewards]
        breakdowns = [
            {
                "response_index": idx,
                "role": by_response[resp]["role"],
                "reward": float(by_response[resp]["reward"]),
                "components": by_response[resp]["components"],
            }
            for idx, resp in enumerate(responses)
        ]

        grpo_rows.append({
            "prompt": prompt,
            "responses": responses,
            "rewards": rewards,
            "advantages": advantages,
            "group_size": len(responses),
            "domain": domain,
            "source": sources[0] if len(sources) == 1 else sources,
            "trace_id": trace_ids[0] if len(trace_ids) == 1 else (trace_ids or None),
            "reward_breakdown": breakdowns,
            "fingerprint": _fingerprint(domain, prompt, *responses),
        })
    return grpo_rows


def build_offline_dataset(
    office,
    *,
    out_dir: Path | str,
    eval_ratio: float = 0.2,
    now: float | None = None,
    session_db: Path | str | None = None,
) -> dict[str, Any]:
    """Ingest, sanitize, deduplicate, split, and verify offline SFT/DPO/GRPO/Bandit training artifacts."""
    db = office.db
    ensure_auto_rl_schema(db)
    target_dir = Path(out_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    now_ts = now or time.time()

    sft_raw: list[dict[str, Any]] = []
    dpo_raw: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []
    rejected_counts: dict[str, int] = defaultdict(int)
    seen_sft: set[str] = set()
    seen_dpo: set[str] = set()
    cli_implicit_rewards: list[dict[str, Any]] = []
    cli_metrics: dict[str, Any] = {
        "routing_accuracy": None,
        "routing_accuracy_labeled_feedback": 0,
        "first_pass_test_rate": None,
        "first_pass_test_sessions": 0,
        "avg_turns_to_pass": None,
        "passed_sessions": 0,
        "implicit_reward_events": 0,
    }

    def _quarantine(source: str, reason: str, raw_hint: str = "") -> None:
        rejected_counts[reason] += 1
        quarantine.append({
            "source": source,
            "reason": reason,
            "digest": hashlib.sha256((raw_hint or "").encode("utf-8")).hexdigest()[:16],
        })

    # 1. Existing IoT verified/corrected export
    iot_exp = export_iot_learn(office, now=now_ts)
    for k, v in (iot_exp.get("skipped") or {}).items():
        if int(v) > 0:
            rejected_counts[f"iot_{k}"] += int(v)

    for rec in iot_exp.get("sft") or []:
        p_clean, ok_p, r_p = sanitize_record_text(str(rec.get("prompt") or ""))
        c_clean, ok_c, r_c = sanitize_record_text(str(rec.get("completion") or ""))
        source_raw = f"learn_feedback:{rec.get('feedback_id', '')}"
        source_clean, ok_src, r_src = sanitize_record_text(source_raw)
        if not (ok_p and ok_c and ok_src):
            _quarantine("iot_sft", next(r for ok, r in ((ok_p, r_p), (ok_c, r_c), (ok_src, r_src)) if not ok), str(rec.get("prompt") or ""))
            continue
        fp = _fingerprint(p_clean, c_clean)
        if fp in seen_sft:
            rejected_counts["duplicate"] += 1
            continue
        seen_sft.add(fp)
        sft_raw.append({
            "prompt": p_clean,
            "completion": c_clean,
            "weight": float(rec.get("weight") or 1.0),
            "domain": "iot",
            "source": source_clean,
            "fingerprint": fp,
        })

    for rec in iot_exp.get("pairs") or []:
        p_clean, ok_p, r_p = sanitize_record_text(str(rec.get("prompt") or ""))
        ch_clean, ok_ch, r_ch = sanitize_record_text(str(rec.get("chosen") or ""))
        rj_clean, ok_rj, r_rj = sanitize_record_text(str(rec.get("rejected") or ""))
        source_raw = f"learn_feedback:{rec.get('feedback_id', '')}"
        source_clean, ok_src, r_src = sanitize_record_text(source_raw)
        sig_clean, ok_sig, r_sig = _sanitize_optional_text(rec.get("signal"), default="correction")
        if not (ok_p and ok_ch and ok_rj and ok_src and ok_sig):
            _quarantine(
                "iot_dpo",
                next(r for ok, r in ((ok_p, r_p), (ok_ch, r_ch), (ok_rj, r_rj), (ok_src, r_src), (ok_sig, r_sig)) if not ok),
                str(rec.get("prompt") or ""),
            )
            continue
        fp = _fingerprint(p_clean, ch_clean, rj_clean)
        if fp in seen_dpo:
            rejected_counts["duplicate"] += 1
            continue
        seen_dpo.add(fp)
        dpo_raw.append(
            _make_dpo_record(
                prompt=p_clean,
                chosen=ch_clean,
                rejected=rj_clean,
                domain="iot",
                source=source_clean,
                fingerprint=fp,
                weight=float(rec.get("weight") or 1.0),
                reward_breakdown={
                    "chosen_reward": 1.0,
                    "rejected_reward": 0.0,
                    "margin": 1.0,
                    "components": {
                        "operator_correction": 1.0,
                        "safeguard_passed": 1.0,
                    },
                    "feedback_rating": None,
                    "feedback_tag": None,
                    "source_signal": sig_clean,
                },
            )
        )

    # 2. Chat DPO JSONL preference pairs
    pref_jsonl = _preferences_jsonl_path(db)
    if pref_jsonl.is_file():
        for line in pref_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                _quarantine("chat_dpo_jsonl", "invalid_json", line)
                continue
            if not isinstance(rec, dict):
                _quarantine("chat_dpo_jsonl", "invalid_json", line)
                continue
            p_clean, ok_p, r_p = sanitize_record_text(str(rec.get("prompt") or ""))
            ch_clean, ok_ch, r_ch = sanitize_record_text(str(rec.get("chosen") or ""))
            rj_clean, ok_rj, r_rj = sanitize_record_text(str(rec.get("rejected") or ""))
            domain_clean, ok_dom, r_dom = _sanitize_optional_text(rec.get("domain"), default="general")
            arm_clean, ok_arm, r_arm = _sanitize_optional_text(rec.get("chosen_arm"), default="")
            source_clean, ok_src, r_src = _sanitize_optional_text(rec.get("episode_id"), default="chat_dpo")
            if not (ok_p and ok_ch and ok_rj and ok_dom and ok_arm and ok_src):
                _quarantine(
                    "chat_dpo_jsonl",
                    next(
                        r
                        for ok, r in (
                            (ok_p, r_p),
                            (ok_ch, r_ch),
                            (ok_rj, r_rj),
                            (ok_dom, r_dom),
                            (ok_arm, r_arm),
                            (ok_src, r_src),
                        )
                        if not ok
                    ),
                    line,
                )
                continue
            fp = _fingerprint(p_clean, ch_clean, rj_clean)
            if fp in seen_dpo:
                rejected_counts["duplicate"] += 1
                continue
            seen_dpo.add(fp)
            dpo_raw.append(
                _make_dpo_record(
                    prompt=p_clean,
                    chosen=ch_clean,
                    rejected=rj_clean,
                    domain=domain_clean,
                    source=source_clean,
                    fingerprint=fp,
                    weight=1.0,
                    reward_breakdown={
                        "chosen_reward": 1.0,
                        "rejected_reward": 0.0,
                        "margin": 1.0,
                        "components": {
                            "chat_preference": 1.0,
                            "safeguard_passed": 1.0,
                        },
                        "feedback_rating": None,
                        "feedback_tag": None,
                    },
                    extra={"chosen_arm": arm_clean},
                )
            )

    # 3. Liked chat messages from SQLite (for SFT reinforcement)
    liked_rows = db.q(
        """SELECT cf.message_id, cf.vote, cm.content AS reply, cs.title AS session_title
           FROM chat_feedback cf
           JOIN chat_messages cm ON cm.id = cf.message_id
           JOIN chat_sessions cs ON cs.id = cf.chat_id
           WHERE cf.vote IN ('like', 'choose_a', 'choose_b')
           ORDER BY cf.created_at ASC"""
    )
    for row in liked_rows:
        # Look up the immediately preceding user turn for that message
        prev_u = db.one(
            """SELECT content FROM chat_messages
               WHERE chat_id=(SELECT chat_id FROM chat_messages WHERE id=?)
                 AND role='user' AND created_at <= (SELECT created_at FROM chat_messages WHERE id=?)
               ORDER BY created_at DESC LIMIT 1""",
            (row["message_id"], row["message_id"]),
        )
        p_raw = (prev_u or {}).get("content") or row.get("session_title") or ""
        p_clean, ok_p, r_p = sanitize_record_text(p_raw)
        c_clean, ok_c, r_c = sanitize_record_text(str(row.get("reply") or ""))
        source_clean, ok_src, r_src = sanitize_record_text(f"chat_msg:{row['message_id']}")
        if not (ok_p and ok_c and ok_src):
            _quarantine("chat_sft", next(r for ok, r in ((ok_p, r_p), (ok_c, r_c), (ok_src, r_src)) if not ok), p_raw)
            continue
        fp = _fingerprint(p_clean, c_clean)
        if fp in seen_sft:
            rejected_counts["duplicate"] += 1
            continue
        seen_sft.add(fp)
        sft_raw.append({
            "prompt": p_clean,
            "completion": c_clean,
            "weight": 1.0,
            "domain": "general",
            "source": source_clean,
            "fingerprint": fp,
        })

    # 3b. Persisted CLI session feedback (read-only)
    if session_db is not None:
        sdb_path = Path(session_db).expanduser()
        if sdb_path.is_file():
            conn: sqlite3.Connection | None = None
            try:
                uri = sdb_path.resolve().as_uri() + "?mode=ro"
                conn = sqlite3.connect(uri, uri=True)
                conn.row_factory = sqlite3.Row
                tables = {
                    r["name"]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('cli_feedback', 'cli_sessions', 'cli_implicit_rewards')"
                    ).fetchall()
                }
                cli_rows = (
                    conn.execute(
                        """SELECT
                               cf.feedback_id,
                               cf.session_id,
                               cf.trace_id AS fb_trace_id,
                               cf.routing_tier AS fb_routing_tier,
                               cf.mode AS fb_mode,
                               cf.model_id AS fb_model_id,
                               cf.rating,
                               cf.tag,
                               cf.note,
                               cf.created_at AS fb_created_at,
                               cs.repo,
                               cs.mode AS session_mode,
                               cs.goal,
                               cs.status AS session_status,
                               cs.messages_json,
                               cs.state_json,
                               cs.trace_json,
                               cs.answer AS session_answer,
                               cs.limitations
                           FROM cli_feedback cf
                           JOIN cli_sessions cs ON cs.session_id = cf.session_id
                           ORDER BY cf.created_at ASC, cf.feedback_id ASC"""
                    ).fetchall()
                    if {"cli_feedback", "cli_sessions"}.issubset(tables)
                    else []
                )
                implicit_rows = (
                    conn.execute(
                        """SELECT r.reward_id, r.session_id, r.trace_id, r.reward_kind, r.reward,
                                  r.detail_json, r.created_at
                           FROM cli_implicit_rewards AS r
                           JOIN cli_sessions AS s ON s.session_id=r.session_id
                           ORDER BY r.created_at ASC, r.reward_id ASC"""
                    ).fetchall()
                    if {"cli_implicit_rewards", "cli_sessions"}.issubset(tables)
                    else []
                )
                session_metric_rows = (
                    conn.execute("SELECT status, turns_completed, state_json FROM cli_sessions").fetchall()
                    if "cli_sessions" in tables else []
                )
            except sqlite3.DatabaseError as exc:
                _quarantine("cli_feedback", "malformed_session_db", str(exc))
                cli_rows = []
                implicit_rows = []
                session_metric_rows = []
            finally:
                if conn is not None:
                    conn.close()

            first_pass: list[bool] = []
            turns_to_pass: list[int] = []
            for session_row in session_metric_rows:
                try:
                    session_state = json.loads(session_row["state_json"] or "{}")
                    checks = session_state.get("checks_run") or []
                except (ValueError, TypeError, AttributeError):
                    continue
                if not checks:
                    continue
                first_ok = bool(checks[0].get("passed")) if isinstance(checks[0], dict) else False
                first_pass.append(first_ok)
                if first_ok and session_row["status"] == "completed":
                    turns_to_pass.append(int(session_row["turns_completed"] or 0))
            cli_metrics["first_pass_test_sessions"] = len(first_pass)
            cli_metrics["passed_sessions"] = len(turns_to_pass)
            if first_pass:
                cli_metrics["first_pass_test_rate"] = round(sum(first_pass) / len(first_pass), 4)
            if turns_to_pass:
                cli_metrics["avg_turns_to_pass"] = round(sum(turns_to_pass) / len(turns_to_pass), 4)

            for reward_row in implicit_rows:
                sid_clean, ok_sid, r_sid = _sanitize_optional_text(reward_row["session_id"], default="")
                trace_clean, ok_trace, r_trace = _sanitize_optional_text(reward_row["trace_id"], default="")
                kind = str(reward_row["reward_kind"] or "")
                try:
                    details_raw = str(reward_row["detail_json"] or "{}")
                    details_clean, ok_details, r_details = sanitize_record_text(details_raw)
                    details = json.loads(details_clean) if ok_details else {}
                    reward_value = float(reward_row["reward"])
                except (ValueError, TypeError, json.JSONDecodeError):
                    ok_details, r_details, details, reward_value = False, "invalid_json", {}, 0.0
                if not (ok_sid and ok_trace and ok_details and kind in {"test_pass", "test_fail", "retry", "git_revert", "user_correction"} and -1.0 <= reward_value <= 1.0):
                    reason = next((reason for ok, reason in ((ok_sid, r_sid), (ok_trace, r_trace), (ok_details, r_details)) if not ok), "invalid_reward")
                    _quarantine("cli_implicit_reward", reason, str(reward_row["detail_json"] or ""))
                    continue
                cli_implicit_rewards.append({
                    "reward_id": int(reward_row["reward_id"]),
                    "session_id": sid_clean,
                    "trace_id": trace_clean or None,
                    "reward_kind": kind,
                    "reward": reward_value,
                    "details": details,
                    "created_at": float(reward_row["created_at"]),
                })
            cli_metrics["implicit_reward_events"] = len(cli_implicit_rewards)

            routing_labeled = [crow for crow in cli_rows if str(crow["tag"] or "") == "wrong_route"]
            # There is no positive route-correct label in the current UI/CLI tag vocabulary.
            # Keep the metric unavailable instead of treating unrelated likes as route accuracy.
            cli_metrics["routing_accuracy_labeled_feedback"] = len(routing_labeled)

            for crow in cli_rows:
                fb_id = crow["feedback_id"]
                try:
                    messages = json.loads(crow["messages_json"])
                    state = json.loads(crow["state_json"])
                    trace = json.loads(crow["trace_json"])
                except (ValueError, TypeError):
                    _quarantine("cli_feedback", "invalid_json", f"fb:{fb_id}")
                    continue
                if not isinstance(messages, list) or not isinstance(state, dict) or not isinstance(trace, dict):
                    _quarantine("cli_feedback", "malformed_session", f"fb:{fb_id}")
                    continue

                rating = str(crow["rating"] or "").strip()
                if rating not in ("like", "dislike"):
                    _quarantine("cli_feedback", "invalid_rating", rating)
                    continue

                prompt_raw = str(crow["goal"] or "").strip()
                if not prompt_raw:
                    for msg in reversed(messages):
                        if isinstance(msg, dict) and msg.get("role") == "user" and str(msg.get("content") or "").strip():
                            prompt_raw = str(msg["content"]).strip()
                            break

                answer_raw = str(crow["session_answer"] or "").strip()
                if not answer_raw:
                    for msg in reversed(messages):
                        if isinstance(msg, dict) and msg.get("role") == "assistant" and str(msg.get("content") or "").strip():
                            answer_raw = str(msg["content"]).strip()
                            break

                p_clean, ok_p, r_p = sanitize_record_text(prompt_raw)
                a_clean, ok_a, r_a = sanitize_record_text(answer_raw)
                if not ok_p or not ok_a:
                    _quarantine("cli_feedback", r_p if not ok_p else r_a, prompt_raw or answer_raw)
                    continue

                traj_clean, ok_t, r_t = _sanitize_trajectory(messages, trace)
                if not ok_t:
                    _quarantine("cli_feedback", r_t, prompt_raw)
                    continue

                tag_raw = str(crow["tag"] or "").strip()
                tag_clean = ""
                if tag_raw:
                    if tag_raw not in FEEDBACK_TAGS:
                        _quarantine("cli_feedback", "invalid_tag", tag_raw)
                        continue
                    tag_clean, ok_tag, r_tag = sanitize_record_text(tag_raw)
                    if not ok_tag:
                        _quarantine("cli_feedback", r_tag, tag_raw)
                        continue

                clean_trace = traj_clean["trace"]
                trace_id_raw = (
                    crow["fb_trace_id"]
                    or clean_trace.get("trace_id")
                    or clean_trace.get("request_id")
                    or state.get("trace_id")
                    or state.get("request_id")
                )
                trace_id: str | None = None
                if trace_id_raw is not None and str(trace_id_raw).strip():
                    trace_id_clean, ok_tid, r_tid = sanitize_record_text(str(trace_id_raw))
                    if not ok_tid:
                        _quarantine("cli_feedback", r_tid, str(trace_id_raw))
                        continue
                    trace_id = trace_id_clean

                session_id_clean, ok_sid, r_sid = _sanitize_optional_text(crow["session_id"], default="unknown")
                if not ok_sid:
                    _quarantine("cli_feedback", r_sid, str(crow["session_id"] or ""))
                    continue
                source_clean, ok_src, r_src = sanitize_record_text(f"cli_feedback:{fb_id}")
                if not ok_src:
                    _quarantine("cli_feedback", r_src, f"cli_feedback:{fb_id}")
                    continue

                if rating == "like":
                    note_raw = str(crow["note"] or "").strip()
                    if note_raw:
                        _, ok_n, r_n = sanitize_record_text(note_raw)
                        if not ok_n:
                            _quarantine("cli_sft", r_n, note_raw)
                            continue
                    fp = _fingerprint(p_clean, a_clean)
                    if fp in seen_sft:
                        rejected_counts["duplicate"] += 1
                        continue
                    seen_sft.add(fp)
                    sft_raw.append({
                        "prompt": p_clean,
                        "completion": a_clean,
                        "weight": 1.0,
                        "domain": "cli",
                        "source": source_clean,
                        "session_id": session_id_clean,
                        "trace_id": trace_id,
                        "trajectory": traj_clean,
                        "fingerprint": fp,
                    })
                else:
                    note_raw = str(crow["note"] or "").strip()
                    if not note_raw:
                        rejected_counts["cli_dislike_no_correction"] += 1
                        continue
                    ch_clean, ok_ch, r_ch = sanitize_record_text(note_raw)
                    if not ok_ch:
                        _quarantine("cli_dpo", r_ch, note_raw)
                        continue
                    if ch_clean == a_clean:
                        rejected_counts["cli_dislike_no_change"] += 1
                        continue
                    fp = _fingerprint(p_clean, ch_clean, a_clean)
                    if fp in seen_dpo:
                        rejected_counts["duplicate"] += 1
                        continue
                    seen_dpo.add(fp)
                    reward_breakdown = {
                        "chosen_reward": 1.0,
                        "rejected_reward": 0.0,
                        "margin": 1.0,
                        "components": {
                            "user_correction": 1.0,
                            "safeguard_passed": 1.0,
                        },
                        "feedback_rating": "dislike",
                        "feedback_tag": tag_clean or None,
                    }
                    dpo_raw.append(
                        _make_dpo_record(
                            prompt=p_clean,
                            chosen=ch_clean,
                            rejected=a_clean,
                            domain="cli",
                            source=source_clean,
                            fingerprint=fp,
                            weight=1.0,
                            trajectory=traj_clean,
                            reward_breakdown=reward_breakdown,
                            trace_id=trace_id,
                            extra={"session_id": session_id_clean},
                        )
                    )

    # 4. Validated vs quarantined preference memory audit + export
    pref_rows = db.q("SELECT * FROM rl_validated_preferences ORDER BY id ASC")
    val_prefs: list[dict[str, Any]] = []
    for pr in pref_rows:
        if pr["status"] != "validated":
            _quarantine("preference_memory", str(pr.get("reject_reason") or "quarantined"), str(pr.get("pref_text") or ""))
            continue
        clean_pref, ok_pr, r_pr = sanitize_record_text(str(pr.get("pref_text") or ""))
        owner_type_clean, ok_ot, r_ot = _sanitize_optional_text(pr.get("owner_type"), default="unknown")
        domain_clean, ok_dom, r_dom = _sanitize_optional_text(pr.get("domain"), default="general")
        arm_clean, ok_arm, r_arm = _sanitize_optional_text(pr.get("arm"), default="")
        if not (ok_pr and ok_ot and ok_dom and ok_arm):
            _quarantine(
                "preference_memory",
                next(r for ok, r in ((ok_pr, r_pr), (ok_ot, r_ot), (ok_dom, r_dom), (ok_arm, r_arm)) if not ok),
                str(pr.get("pref_text") or ""),
            )
            continue
        val_prefs.append({
            "id": int(pr["id"]),
            "owner_type": owner_type_clean,
            "domain": domain_clean,
            "arm": arm_clean,
            "pref_text": clean_pref,
            "ts": pr["ts"],
        })

    # 5. Bandit trajectories + offline IPS evaluation
    traj_rows = db.q(
        """SELECT id, ts, owner_id, domain, context_json, chosen_arm, propensity, reward, request_ref
           FROM rl_bandit_trajectories
           WHERE reward IS NOT NULL AND propensity > 0
           ORDER BY id ASC"""
    )
    trajectories: list[dict[str, Any]] = []
    for r in traj_rows:
        domain_clean, ok_dom, r_dom = _sanitize_optional_text(r.get("domain"), default="general")
        arm_clean, ok_arm, r_arm = _sanitize_optional_text(r.get("chosen_arm"), default="")
        req_ref_raw = r.get("request_ref")
        req_ref_clean, ok_ref, r_ref = _sanitize_optional_text(req_ref_raw, default="")
        if not (ok_dom and ok_arm and ok_ref):
            _quarantine(
                "bandit_trajectory",
                next(rsn for ok, rsn in ((ok_dom, r_dom), (ok_arm, r_arm), (ok_ref, r_ref)) if not ok),
                str(req_ref_raw or r.get("domain") or ""),
            )
            continue
        trajectories.append({
            "id": int(r["id"]),
            "ts": r["ts"],
            "domain": domain_clean,
            "context": json.loads(r["context_json"]),
            "chosen_arm": arm_clean,
            "propensity": float(r["propensity"]),
            "reward": float(r["reward"]),
            "request_ref": None if req_ref_raw is None else req_ref_clean,
        })
    ips_eval = evaluate_bandit_offline(db, trajectories=trajectories)

    # 6. Deterministic stratified splits + atomic hashed JSONL outputs
    sft_train, sft_eval = _stratified_split(sft_raw, eval_ratio=eval_ratio)
    dpo_train, dpo_eval = _stratified_split(dpo_raw, eval_ratio=eval_ratio)
    grpo_train = _build_grpo_rows(dpo_train)
    grpo_eval = _build_grpo_rows(dpo_eval)

    artifacts = {
        "sft_train.jsonl": _write_jsonl_hashed(target_dir / "sft_train.jsonl", sft_train),
        "sft_eval.jsonl": _write_jsonl_hashed(target_dir / "sft_eval.jsonl", sft_eval),
        "dpo_train.jsonl": _write_jsonl_hashed(target_dir / "dpo_train.jsonl", dpo_train),
        "dpo_eval.jsonl": _write_jsonl_hashed(target_dir / "dpo_eval.jsonl", dpo_eval),
        "grpo_train.jsonl": _write_jsonl_hashed(target_dir / "grpo_train.jsonl", grpo_train),
        "grpo_eval.jsonl": _write_jsonl_hashed(target_dir / "grpo_eval.jsonl", grpo_eval),
        "bandit_trajectories.jsonl": _write_jsonl_hashed(target_dir / "bandit_trajectories.jsonl", trajectories),
        "cli_implicit_rewards.jsonl": _write_jsonl_hashed(target_dir / "cli_implicit_rewards.jsonl", cli_implicit_rewards),
        "validated_preferences.jsonl": _write_jsonl_hashed(target_dir / "validated_preferences.jsonl", val_prefs),
        "quarantine_summary.jsonl": _write_jsonl_hashed(target_dir / "quarantine_summary.jsonl", quarantine),
    }

    manifest = {
        "schema_version": 1,
        "created_at": now_ts,
        "eval_ratio": float(eval_ratio),
        "counts": {
            "sft_train": len(sft_train),
            "sft_eval": len(sft_eval),
            "dpo_train": len(dpo_train),
            "dpo_eval": len(dpo_eval),
            "grpo_train": len(grpo_train),
            "grpo_eval": len(grpo_eval),
            "bandit_trajectories": len(trajectories),
            "cli_implicit_rewards": len(cli_implicit_rewards),
            "validated_preferences": len(val_prefs),
            "quarantined": len(quarantine),
        },
        "rejected_reasons": dict(sorted(rejected_counts.items())),
        "metrics": cli_metrics,
        "ips_evaluation": ips_eval,
        "grpo_schema": {
            "format": "grouped_response_reward_v1",
            "source_constraint": "vetted_dpo_pairs_only",
            "fields": {
                "prompt": "Sanitized, PII-redacted prompt string",
                "responses": "List of >=2 sanitized candidate responses in the group",
                "rewards": "List of scalar rewards aligned with responses",
                "advantages": "Group-relative normalized advantages: (r_i - mean(rewards)) / std(rewards) (0.0 if std == 0)",
                "group_size": "Integer count of responses in the group",
                "reward_breakdown": "Per-response reward component breakdown",
                "domain": "Task/feedback domain (e.g. cli, iot, general)",
                "source": "Originating vetted feedback source reference(s)",
                "trace_id": "Linked session/execution trace_id when available",
                "fingerprint": "Deterministic SHA-256 content fingerprint",
            },
            "reward_semantics": {
                "chosen_reward": 1.0,
                "rejected_reward": 0.0,
                "advantage_formula": "(r_i - mean(rewards)) / std(rewards)",
                "safeguard_invariant": "Derived exclusively from Safeguard-vetted, PII-redacted preference pairs; quarantined or uncorrected feedback is excluded.",
            },
        },
        "artifacts": artifacts,
    }
    manifest_path = target_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def main(argv: list[str] | None = None) -> int:
    from .core import Office

    ap = argparse.ArgumentParser(description="Build verified offline SFT/DPO/GRPO/Bandit dataset artifacts")
    ap.add_argument("--db", default=None, help="Path to SQLite database")
    ap.add_argument("--session-db", default=None, help="Optional path to CLI sessions SQLite database")
    ap.add_argument("--out", default="data/offline_dataset", help="Output directory for dataset splits & manifest")
    ap.add_argument("--eval-ratio", type=float, default=0.2, help="Stratified eval split fraction")
    args = ap.parse_args(argv)

    office = Office(db_path=args.db) if args.db else Office()
    manifest = build_offline_dataset(
        office,
        out_dir=args.out,
        eval_ratio=args.eval_ratio,
        session_db=args.session_db,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
