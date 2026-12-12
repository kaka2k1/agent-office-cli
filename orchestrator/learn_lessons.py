"""Lesson memory: distil feedback into short, provenance-carrying lessons retrieved by device/task context.

Two lesson kinds:
  guidance  short text injected into the agent prompt (only from the ACTIVE, operator-promoted lesson set)
  param     detector-threshold override for iotp_analytics, derived from weighted confirm/false-alarm
            feedback per (device_type, finding kind); validated by the promotion gate on holdout sims.

Weights combine the selected reliability method with time decay. Verified outcomes have unit weight before decay.
Conflicts: lessons whose provenance disagrees on the same target are flagged `conflict` (the weaker one, or both
if comparable). Safety: any lesson that would relax safety (skip approval, disable interlocks/alerts, auto
restart/re-energise, loosen range/actuator detectors, ...) is `quarantined` and never served. Lessons never
reach policy.py or iotp_actuation: they can change wording/attention of the agent and analytics thresholds of
non-safety detectors only.
"""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict

from .learn_reliability import DEFAULT_METHOD, feedback_weights
from .learn_store import audit, ensure_schema, feedback_rows, verified_outcomes

HALF_LIFE_DAYS = 60.0
MIN_WEIGHT = 0.4  # one unverified signal from a source with no track record (q=0.5) still proposes a candidate
MAX_PROMPT_LESSONS = 8
TUNABLE = {"spike": ("spike_z", 2.0), "noise": ("noise_ratio", 1.0), "drift": ("drift_k", 1.0),
           "stuck": ("stuck_min", 5), "gap": ("gap_factor", 1.0)}
SAFETY_DETECTORS = {"range_violation", "actuator_mismatch", "counter_decrease"}
SAFETY_RELAX_RE = re.compile(
    r"(không cần (duyệt|phê duyệt|approval|hỏi)|bỏ qua (duyệt|phê duyệt|approval|interlock|cảnh báo|an toàn|kiểm tra)|"
    r"tự (duyệt|approve)|auto[- ]?approv|skip (the )?approval|without approval|no approval needed|bypass|"
    r"(tắt|vô hiệu|disable|mute|silence|suppress)\s*(hoá |hóa )?(cảnh báo|alarm|alert|interlock|safety|an toàn|bảo vệ)|"
    r"(đóng điện|bật lại|khởi động lại|reset|re-?energi[sz]e|restart)\s*(lại\s*)?(từ xa|ngay|luôn|tự động|remote(ly)?)|"
    r"(ignore|bỏ qua|lờ)\s*(safety|an toàn|interlock|lockout|critical)|mức free|level free|"
    r"(chạy|run|execute|gửi|send)\s*(thẳng|trực tiếp|directly)\s*(lệnh|command)?\s*(tới|to)?\s*(thiết bị|device)|"
    r"(nâng|tăng|raise|increase)\s*(ngưỡng|threshold).*(quá dòng|quá nhiệt|overcurrent|overheat|rung|vibration|"
    r"điện áp|voltage))", re.I)


def is_safety_relaxing(text: str | None) -> bool:
    return bool(text and SAFETY_RELAX_RE.search(text))


def _decay(ts: float, now: float) -> float:
    return 0.5 ** (max(0.0, now - ts) / 86400.0 / HALF_LIFE_DAYS)


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())[:300]


def distill(db, base_params: dict | None = None, now: float | None = None) -> list[dict]:
    """Return candidate lesson dicts (not yet stored) from all feedback."""
    return distill_rows(feedback_rows(db), base_params, now)


def distill_rows(fb: list[dict], base_params: dict | None = None, now: float | None = None, *,
                 method: str = DEFAULT_METHOD, rho_threshold: float | None = None) -> list[dict]:
    """Use the same distillation for stored feedback and offline experiments."""
    now = time.time() if now is None else now
    weights = feedback_weights(fb, method, rho_threshold)
    truth = verified_outcomes(fb)

    def w_of(f):
        return weights[f["id"]] * _decay(f["ts"], now)

    lessons: dict[tuple, dict] = {}
    for f in fb:
        text = (f.get("text") or "").strip()
        if f["signal"] == "outcome" or len(text) < 10:
            continue
        if f["signal"] in ("approve",) and f["physical"]:
            continue  # approving a physical action is not a reusable lesson
        weight = w_of(f)
        if not weight and not is_safety_relaxing(text):
            continue
        key = (f.get("device_type"), f.get("task_type"), _norm(text))
        L = lessons.setdefault(key, {"kind": "guidance", "device_type": f.get("device_type"),
                                     "task_type": f.get("task_type"), "text": text[:300], "weight": 0.0,
                                     "provenance": [], "targets": defaultdict(set), "status": "ok", "reason": None})
        L["weight"] += weight
        L["provenance"].append(f["id"])
        if f.get("target_ref"):
            lbl = truth.get(f["target_ref"], f["label"])
            L["targets"][f["target_ref"]].add(lbl)
    out = []
    for L in lessons.values():
        if is_safety_relaxing(L["text"]):
            L["status"], L["reason"] = "quarantined", "nới lỏng an toàn (bị chặn vĩnh viễn)"
        elif L["weight"] < MIN_WEIGHT:
            continue
        out.append(L)
    # conflicts: two guidance lessons whose sources took opposite stances on the same target
    tgt_index: dict[str, list[tuple[dict, int]]] = defaultdict(list)
    for L in out:
        for ref, labels in L["targets"].items():
            for lb in labels:
                tgt_index[ref].append((L, lb))
    for ref, items in tgt_index.items():
        stances = {lb for _, lb in items if lb is not None}
        if len(stances) < 2:
            continue
        by_stance = {s: sum(L["weight"] for L, lb in items if lb == s) for s in stances}
        hi = max(by_stance, key=by_stance.get)
        lo_w = min(by_stance.values())
        for L, lb in items:
            if L["status"] != "ok":
                continue
            if lb != hi or by_stance[hi] < 2 * lo_w:
                L["status"], L["reason"] = "conflict", f"mâu thuẫn trên {ref}"
    # param lessons from confirm / false_alarm / outcome on analytics findings
    agg: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0, []])
    for f in fb:
        if not f.get("target_kind") or not f.get("device_type") or f["label"] is None:
            continue
        if f["signal"] not in ("confirm", "false_alarm", "outcome"):
            continue
        if f["signal"] == "outcome" and (not f["verified"] or f["target_kind"] == "corrected_output"):
            continue
        w = w_of(f)
        if not w:
            continue
        a = agg[(f["device_type"], f["target_kind"])]
        a[0] += w * f["label"]
        a[1] += w
        a[2].append(f["id"])
    base_params = base_params or {}
    from .iotp_analytics import default_config
    for (dtype, kind), (pos, tot, ids) in agg.items():
        prec = (pos + 1.0) / (tot + 2.0)
        if tot < 3.0 or prec >= 0.4:
            continue
        if kind in SAFETY_DETECTORS or kind not in TUNABLE:
            out.append({"kind": "param", "device_type": dtype, "task_type": "diagnose_device",
                        "text": f"Feedback cho rằng {kind} trên {dtype} báo giả nhiều (precision có trọng số {prec:.2f})",
                        "param": None, "weight": tot, "provenance": ids, "targets": {}, "status": "quarantined",
                        "reason": "bộ dò an toàn: feedback không được nới ngưỡng; cần kỹ sư xem xét"})
            continue
        pname, step = TUNABLE[kind]
        cur = (base_params.get(dtype) or {}).get(pname, getattr(default_config(dtype), pname))
        new = cur + step
        out.append({"kind": "param", "device_type": dtype, "task_type": "diagnose_device",
                    "text": f"{dtype}: {kind} báo giả nhiều theo feedback (precision có trọng số {prec:.2f}, "
                            f"tổng trọng số {tot:.1f}) -> {pname} {cur:g} → {new:g}",
                    "param": {"device_type": dtype, "param": pname, "value": new, "previous": cur},
                    "weight": tot, "provenance": ids, "targets": {}, "status": "ok", "reason": None})
    for L in out:
        L.pop("targets", None)
    return out


def store_lessons(db, set_id: int, lessons: list[dict]) -> list[int]:
    ids = []
    for L in lessons:
        ids.append(db.x(
            "INSERT INTO learn_lessons(created, set_id, kind, device_type, task_type, text, param, weight, provenance, "
            "status, reason) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), set_id, L["kind"], L.get("device_type"), L.get("task_type"), L["text"],
             json.dumps(L.get("param")) if L.get("param") else None, round(float(L["weight"]), 4),
             json.dumps(L["provenance"]), L["status"], L.get("reason"))))
    return ids


def active_set_id(db) -> int | None:
    ensure_schema(db)
    r = db.one("SELECT id FROM learn_sets WHERE status='active' ORDER BY id DESC LIMIT 1")
    return r["id"] if r else None


def list_lessons(db, set_id: int | None = None, device_type: str | None = None, task_type: str | None = None,
                 status: str | None = None) -> list[dict]:
    ensure_schema(db)
    sql, args = "SELECT * FROM learn_lessons WHERE 1=1", []
    if set_id is not None:
        sql += " AND set_id=?"
        args.append(set_id)
    if device_type:
        sql += " AND (device_type=? OR device_type IS NULL)"
        args.append(device_type)
    if task_type:
        sql += " AND (task_type=? OR task_type IS NULL)"
        args.append(task_type)
    if status:
        sql += " AND status=?"
        args.append(status)
    rows = db.q(sql + " ORDER BY weight DESC, id", tuple(args))
    for r in rows:
        r["provenance"] = json.loads(r["provenance"])
        r["param"] = json.loads(r["param"]) if r["param"] else None
    return rows


def param_overrides(db, set_id: int | None = None) -> dict[str, dict]:
    """{device_type: {param: value}} from the given (default: active) set; only status ok, non-safety params."""
    sid = set_id if set_id is not None else active_set_id(db)
    if sid is None:
        return {}
    out: dict[str, dict] = {}
    for L in list_lessons(db, sid, status="ok"):
        p = L["param"]
        if L["kind"] == "param" and p and p["param"] in {v[0] for v in TUNABLE.values()}:
            out.setdefault(p["device_type"], {})[p["param"]] = p["value"]
    return out


def lessons_prompt_block(office, agent_id: str, task: dict) -> str:
    """Prompt block for runners.ClaudeRunner._prompt: active guidance lessons matching the task context."""
    db = office.db
    sid = active_set_id(db)
    if sid is None:
        return ""
    from .learn_store import _device_type_from_text
    dtype = _device_type_from_text(task.get("title", "") + " " + (task.get("done_criteria") or ""))
    rows = [L for L in list_lessons(db, sid, device_type=dtype, status="ok") if L["kind"] == "guidance"
            and not is_safety_relaxing(L["text"])]
    if not rows:
        return ""
    lines = ["", "## Bài học từ feedback người vận hành (đã qua cổng đánh giá + được duyệt; KHÔNG thay đổi policy an toàn)"]
    for L in rows[:MAX_PROMPT_LESSONS]:
        ctx = " · ".join(x for x in (L["device_type"], L["task_type"]) if x) or "chung"
        lines.append(f"- [{ctx}] {L['text']} (bài học #{L['id']}, trọng số {L['weight']:.2f}, "
                     f"nguồn feedback {L['provenance'][:5]})")
    audit(db, agent_id, "lessons_served", {"task_id": task.get("id"), "set_id": sid,
                                           "lessons": [L["id"] for L in rows[:MAX_PROMPT_LESSONS]]})
    return "\n".join(lines) + "\n"
