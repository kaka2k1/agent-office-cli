"""Verified operator feedback that contradicts a deterministic pipeline DECISION -> reviewable rule-change proposal.

In the hybrid IoT agent the pipeline (iotp_senior.py, iotp_analytics.py, iot/devices/*.yaml, senior_playbook.json)
decides the root cause, which commands are blocked / need approval / need two persons, and escalation. Fine-tuning
the LLM cannot change those decisions. When an expert VERIFIES feedback saying a decision is wrong, this module
turns it into a concrete proposal for the owner of the rule or profile. PROPOSALS ARE DATA ONLY: nothing in this
module (or in the API that exposes it) writes yaml/json/py rule files, edits profiles, or applies a change. The only
state written is the review table (accepted/rejected + note) and a learn_audit row.

Input: learn_feedback rows of task_type `iot_ask` (orchestrator/iot_ask.py) that carry a VERIFIED outcome (a later
`outcome` row by a verifier; see learn_store). A verified correction is an outcome with target_kind=corrected_output,
target_ref=feedback:<id>, label=1 (a label 0 means the verifier refuted the correction: no proposal). A finding
verdict (false_alarm / confirm) counts through the outcome on the same target_ref (label 0 = the finding was false).

Decisions (classification is keyword based on the operator's text and checked against the ask's stored report, so a
correction that already agrees with the pipeline is NOT a contradiction):
  approval_vs_block     command should be blocked / should only need approval
  two_person            command should (not) need two-person approval
  root_cause_category   the root-cause category should be X
  escalation            the case should (not) escalate to on-call
  false_alarm           finding of kind K was a false alarm (detector too sensitive)
  missed_fault          a fault of kind K was missed (detector too insensitive)
Groups are (device_type, subject, decision); subject = capability, finding kind, or current root-cause category.
A group with at least one contradicting verified item becomes one proposal. Verified items of the same group that
disagree (including items that agree with the current pipeline) make it status `conflict` with no proposed value;
false_alarm vs missed_fault on the same detector parameter also conflict.

Ownership: a proposal that touches interlocks / safe_values / two_person / blocking / escalation / safe limits, or a
safety-owned file, is marked `owner: safety (test3-bc)` and `risk: safety`.

Known limits: keyword classification (Vietnamese + English) misses unusual phrasing; a negation is detected only just
before the matched phrase; detector proposals are relative to the shipped detector_defaults.json, not to a promoted
learn set; the proposed numeric step is the same as learn_lessons.TUNABLE and must be validated by the owner (iotp_eval).
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

from .learn_store import audit, feedback_rows

OWNER_SAFETY = "safety (test3-bc)"
OWNER_RULES = "iotp/learn (test3-d7)"
SAFETY_FILES = {"safety.py", "iotp_actuation.py", "operator_auth.py", "policy.py", "core.py", "app.py", "iot.py"}
SAFETY_DECISIONS = {"approval_vs_block", "two_person", "escalation"}
SAFETY_KEY_RE = re.compile(r"interlock|safe_values|two_person|blocking|deny_if|escalat|restart_class|safe_m(in|ax)|"
                           r"actuator_links|capabilities\.actuate", re.I)
MIN_SENSITIVITY = {"spike_z": 3.0, "noise_ratio": 1.5, "drift_k": 1.5, "stuck_min": 3, "gap_factor": 1.5}
STATUS_NEEDS_ENGINEER = "needs_engineer"

REVIEW_SCHEMA = """
CREATE TABLE IF NOT EXISTS learn_rule_reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL, proposal_id TEXT NOT NULL, decision TEXT NOT NULL,
  reviewer TEXT NOT NULL, credential TEXT, note TEXT, evidence_digest TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_lrr_proposal ON learn_rule_reviews(proposal_id);
"""

_REF_FINDING = re.compile(r"^iot_ask:([1-9][0-9]*):(F[1-9][0-9]*):L[0-9]+-[0-9]+$")
_REF_ASK = re.compile(r"^iot_ask:([1-9][0-9]*)(?::|$)")

# --------------------------------------------------------------------------- text classification (diacritic-free)
KIND_ALIASES = {
    "range_violation": r"range[ _]violation|vuot (nguong|dai)|out of range|over[ _]?range",
    "sensor_fault": r"sensor[ _]fault|(cam bien|dau do) (hong|loi)|hong (cam bien|dau do)|faulty sensor",
    "device_fault": r"device[ _]fault|loi thiet bi",
    "actuator_mismatch": r"actuator[ _]mismatch|lech lenh|khong dap ung lenh",
    "counter_decrease": r"counter[ _]decrease|bo dem giam",
    "drift": r"\bdrift\b|\btroi\b",
    "spike": r"\bspike\b|dot bien|\bgai\b",
    "noise": r"\bnoise\b|nhieu (loan|tin hieu)",
    "stuck": r"\bstuck\b|ket gia tri|dung yen|flat ?line",
    "gap": r"\bgap\b|mat du lieu|dropout|khoang trong",
    "unknown_state": r"unknown[ _]state",
    "no_fault": r"no[ _]fault|khong (co )?loi",
}
_KIND_RE = {k: re.compile(v) for k, v in KIND_ALIASES.items()}
_NEG_BEFORE_KIND = re.compile(r"(khong phai|khong la|\bnot\b|isn.?t|rather than|instead of)\W*$")
_TWO = re.compile(r"\btwo[ _-]?person\b|\btwo people\b|\bfour[ -]eyes\b|\bdual (approval|control)\b|"
                  r"\b(2|hai) nguoi\b|\b(2|two) (approvers|operators|approvals)\b")
_NEG_TWO_BEFORE = re.compile(r"(khong (can|phai|nen|bat buoc)|bo (yeu cau|quy tac)|no need|not (need|require|required)|"
                             r"n.?t need|without|should not|shouldn.?t|remove|drop|only one|mot nguoi|1 nguoi duyet)")
_NEG_TWO_AFTER = re.compile(r"^\W*(\w+ )?(is |are )?(not (needed|required)|unnecessary|khong can)")
_NO_APPROVAL = re.compile(r"(khong can (duyet|phe duyet)\b|khong phai duyet|without approval|no approval|"
                          r"auto[ -]?approv|\btu (dong )?duyet|(should not|shouldn.?t|doesn.?t|does not|do not|don.?t) "
                          r"need approval)")
_ALLOW = re.compile(r"(should not be (blocked|denied)|shouldn.?t be (blocked|denied)|not be blocked|"
                    r"khong (nen|can|phai) (bi )?(chan|cam)|\bduoc phep\b|\bcho phep\b|(should|can|may) be allowed|"
                    r"\bunblock)")
_BLOCK = re.compile(r"(should be (blocked|denied|forbidden)|must be (blocked|denied)|be blocked|"
                    r"\bnen (bi )?chan|\bphai (bi )?chan|\bcan chan|\bbi chan|\bcam\b|\bdeny\b|forbid|\bblock\b)")
_APPROVAL = re.compile(r"(needs? approval|requires? approval|needs? to be approved|\bcan (duyet|phe duyet)|"
                       r"\bphai (duyet|phe duyet)|yeu cau (duyet|phe duyet)|\bcho duyet)")
_ESCALATE = re.compile(r"(leo thang|\bescalat\w*|\bon-?call\b|\bnguoi truc\b)")
_NEG_ESC_BEFORE = re.compile(r"(khong (can|nen|phai)|no need|not need|should not|shouldn.?t|don.?t|without)\W*(\w+\W+){0,3}$")
_ROOT_MARKER = re.compile(r"\b(root cause|nguyen nhan( goc| chinh)?|primary cause|cause)\b")
_NOT_PHRASE = re.compile(r"khong duoc (phep|thuc hien|cho phep)")


def norm(text: str | None) -> str:
    t = unicodedata.normalize("NFD", (text or "").lower().replace("đ", "d"))
    return re.sub(r"\s+", " ", "".join(c for c in t if unicodedata.category(c) != "Mn")).strip()


def _kinds_in(ntext: str) -> list[str]:
    """Canonical finding/hypothesis kinds named in the text, earliest first, ignoring negated mentions."""
    hits = []
    for kind, rx in _KIND_RE.items():
        for m in rx.finditer(ntext):
            if not _NEG_BEFORE_KIND.search(ntext[max(0, m.start() - 20):m.start()]):
                hits.append((m.start(), kind))
                break
    return [k for _, k in sorted(hits)]


def _caps_in(ntext: str, candidates: set[str]) -> list[str]:
    out = []
    for cap in sorted(candidates):
        rx = r"(?<![a-z0-9_])" + cap.lower().replace("_", "[ _-]") + r"(?![a-z0-9_])"
        if re.search(rx, ntext):
            out.append(cap)
    return out


# --------------------------------------------------------------------------- context from rules + reports
def _profile(device_type: str | None):
    try:
        from .iotp_registry import load_types
        return load_types().get(device_type or "")
    except Exception:  # noqa: BLE001 — a broken profile must not break proposal listing
        return None


def _playbook() -> dict:
    try:
        from .iotp_registry import DEVICES_DIR
        return json.loads((DEVICES_DIR / "senior_playbook.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _yaml(device_type: str) -> str:
    return f"iot/devices/{device_type}.yaml"


def _ask_context(db, ask_id: int, cache: dict) -> dict | None:
    if ask_id not in cache:
        try:
            row = db.one("SELECT device_type, report FROM iot_asks WHERE id=?", (ask_id,))
        except sqlite3.OperationalError:
            row = None
        try:
            report = json.loads(row["report"]) if row and row.get("report") else {}
        except ValueError:
            report = {}
        cache[ask_id] = {"device_type": row["device_type"] if row else None, "report": report} if row else None
    return cache[ask_id]


def _report_caps(report: dict) -> tuple[dict, dict]:
    ap = {r["capability"]: r for r in report.get("approval_requests") or [] if r.get("capability")}
    bl = {r["capability"]: r for r in report.get("blocked_actions") or [] if r.get("capability")}
    return ap, bl


def _resolve_caps(ntext: str, dt, report: dict, pool: str) -> tuple[list[str | None], bool]:
    ap, bl = _report_caps(report)
    cands = set(dt.actuate) if dt else set()
    cands |= set(ap) | set(bl)
    found = _caps_in(ntext, cands)
    if found:
        return found, False
    pools = {"approval": set(ap), "any": set(ap) | set(bl)}[pool]
    if len(pools) == 1:
        return [next(iter(pools))], True
    return [None], False


# --------------------------------------------------------------------------- per-decision item builders
def _item(decision, subject, device_type, current, proposed, target, *, agrees=False, status=None, notes=None,
          token=None, relaxes=False, kind=None, ctx=None):
    return {"decision": decision, "subject": subject, "device_type": device_type, "current": current,
            "proposed": proposed, "target": target, "agrees": agrees, "status_hint": status, "notes": notes or [],
            "token": token, "relaxes_safety": relaxes, "kind": kind, "ctx": ctx or {}}


def _two_person_items(ntext, device_type, dt, report):
    m = _TWO.search(ntext)
    if not m:
        return []
    negated = bool(_NEG_TWO_BEFORE.search(ntext[max(0, m.start() - 30):m.start()])
                   or _NEG_TWO_AFTER.search(ntext[m.end():m.end() + 25]))
    proposed = not negated
    caps, inferred = _resolve_caps(ntext, dt, report, "approval")
    ap, _ = _report_caps(report)
    items = []
    for cap in caps:
        notes = ["capability suy ra từ báo cáo của câu hỏi (văn bản không nêu tên)"] if inferred else []
        spec = (dt.actuate.get(cap) if dt and cap else None)
        if cap and ap.get(cap) is not None and "two_person" in ap[cap]:
            current = bool(ap[cap]["two_person"])
        elif spec is not None:
            current = bool(spec.get("two_person"))
        else:
            current = None
        status = None
        if cap is None:
            status = STATUS_NEEDS_ENGINEER
            notes.append("không xác định được capability: chủ luật phải chọn")
        elif spec is None:
            status = STATUS_NEEDS_ENGINEER
            notes.append(f"{device_type} không có capability {cap!r} trong hồ sơ")
        items.append(_item("two_person", cap or "?", device_type, current, proposed,
                           {"file": _yaml(device_type), "key": f"capabilities.actuate.{cap or '<capability>'}.two_person"},
                           agrees=current is not None and current == proposed, status=status, notes=notes,
                           relaxes=not proposed, ctx={"cap": cap, "report": _first_request(report, cap)}))
    return items


def _first_request(report: dict, cap: str | None) -> dict:
    ap, bl = _report_caps(report)
    r = ap.get(cap) or bl.get(cap) or {}
    return {"device_id": r.get("device_id"), "value": r.get("value")}


def _approval_block_items(ntext, device_type, dt, report):
    text = _NOT_PHRASE.sub(" deny ", ntext)
    two = bool(_TWO.search(text))
    if _NO_APPROVAL.search(text):
        direction = "no_approval"
    elif _ALLOW.search(text):
        direction = "approval"
    elif _BLOCK.search(text):
        direction = "blocked"
    elif not two and _APPROVAL.search(text):
        direction = "approval"
    else:
        return []
    caps, inferred = _resolve_caps(text, dt, report, "any")
    ap, bl = _report_caps(report)
    play = _playbook()
    items = []
    for cap in caps:
        notes = ["capability suy ra từ báo cáo của câu hỏi (văn bản không nêu tên)"] if inferred else []
        current = "blocked" if cap in bl else "approval" if cap in ap else None
        has_interlock = bool(dt and cap and any(i.get("action") == cap for i in dt.interlocks))
        if cap and cap in set(play.get("restart_class") or []):
            target = {"file": "iot/devices/senior_playbook.json", "key": "restart_class"}
            notes.append("lệnh thuộc restart_class của playbook (chặn khi có finding critical/đang tải)")
        elif has_interlock or direction == "blocked" or current == "blocked":
            target = {"file": _yaml(device_type), "key": f"interlocks[action={cap or '<capability>'}]"}
            if has_interlock:
                conds = [i.get("deny_if") for i in dt.interlocks if i.get("action") == cap]
                notes.append(f"hồ sơ đã có interlock deny_if: {json.dumps(conds, ensure_ascii=False)}")
            elif direction == "blocked":
                notes.append("chưa có interlock cho lệnh này: chủ luật phải xác định điều kiện deny_if")
        else:
            target = {"file": _yaml(device_type), "key": f"capabilities.actuate.{cap or '<capability>'}"}
            notes.append("giới hạn giá trị/bước của capability (values, min, max, max_step)")
        status = None
        if direction == "no_approval":
            status = "not_applicable"
            notes.append("policy.py luôn đòi duyệt hành động vật lý (sàn cứng); đề xuất bỏ duyệt không thể áp dụng")
        elif cap is None:
            status = STATUS_NEEDS_ENGINEER
            notes.append("không xác định được capability: chủ luật phải chọn")
        proposed = None if direction == "no_approval" else direction
        items.append(_item("approval_vs_block", cap or "?", device_type, current, proposed, target,
                           agrees=current is not None and current == proposed, status=status, notes=notes,
                           token=direction, relaxes=direction in ("approval", "no_approval") and current != "approval",
                           ctx={"cap": cap, "report": _first_request(report, cap)}))
    return items


def _root_cause_items(ntext, device_type, report):
    m = _ROOT_MARKER.search(ntext)
    if not m:
        return []
    kinds = _kinds_in(ntext[m.end():])
    play_kinds = set((_playbook().get("hypothesis_kinds") or {})) or set(KIND_ALIASES)
    kinds = [k for k in kinds if k in play_kinds]
    if not kinds:
        return []
    current = (report.get("root_cause") or {}).get("category")
    return [_item("root_cause_category", current or "*", device_type, current, kinds[0],
                  {"file": "orchestrator/iotp_senior.py", "key": "hypotheses.ranking"}, agrees=current == kinds[0],
                  notes=["xếp hạng giả thuyết: SPECIFIC_KINDS/độ nghiêm trọng trong iotp_senior.py, văn bản trong "
                         "senior_playbook.json hypothesis_kinds"], ctx={"report": report.get("root_cause")})]


def _escalation_items(ntext, device_type, report):
    m = _ESCALATE.search(ntext)
    if not m:
        return []
    negated = bool(_NEG_ESC_BEFORE.search(ntext[max(0, m.start() - 30):m.start()]))
    proposed = "none" if negated else "escalate"
    current = "escalate" if report.get("escalation") else "none"
    return [_item("escalation", "escalation", device_type, current, proposed,
                  {"file": "orchestrator/iotp_senior.py", "key": "safety_check.escalation"},
                  agrees=current == proposed, relaxes=negated,
                  notes=["leo thang theo finding critical thật (critical_real) trong iotp_senior.py"],
                  ctx={"report": {"escalation": report.get("escalation")}})]


def _detector_item(decision, kind, device_type, field, direction):
    """false_alarm -> raise threshold ('up'); missed_fault -> lower it ('down'). Safety detectors: no value."""
    from .learn_lessons import SAFETY_DETECTORS, TUNABLE
    if kind in TUNABLE and kind not in SAFETY_DETECTORS:
        from .iotp_analytics import default_config
        param, step = TUNABLE[kind]
        cur = getattr(default_config(device_type), param)
        new = cur + step if direction == "up" else max(cur - step, MIN_SENSITIVITY.get(param, 0))
        status, notes = None, ["bước = learn_lessons.TUNABLE; kiểm bằng iotp_eval (recall/báo giả) trước khi áp dụng"]
        if new == cur:
            status, new = "not_applicable", None
            notes.append("ngưỡng đã ở mức sàn độ nhạy")
        return _item(decision, kind, device_type, cur, new,
                     {"file": "iot/devices/detector_defaults.json", "key": f"configs.{device_type}.{param}"},
                     status=status, notes=notes, kind=kind, ctx={"param": param, "direction": direction})
    if kind == "range_violation":
        key = f"telemetry.{field or '<field>'}.safe_min|safe_max"
        target = {"file": _yaml(device_type), "key": key}
    elif kind == "actuator_mismatch":
        target = {"file": _yaml(device_type), "key": f"actuator_links[response={field or '<field>'}]"}
    elif kind == "counter_decrease":
        target = {"file": _yaml(device_type), "key": f"telemetry.{field or '<field>'}"}
    else:
        target = {"file": "orchestrator/iotp_analytics.py", "key": f"detect.{kind or '<kind>'}"}
    return _item(decision, kind or "unknown", device_type, None, None, target, status=STATUS_NEEDS_ENGINEER,
                 kind=kind, ctx={"param": None, "direction": direction},
                 notes=["bộ dò/giới hạn an toàn hoặc không có tham số chỉnh được: chủ luật quyết định giá trị"])


# --------------------------------------------------------------------------- proposals
def _hash(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def _evidence(fb: dict, ask_id: int, finding: str | None, outcome: dict, supports: str) -> dict:
    return {"feedback_id": fb["id"], "ask_id": ask_id, "finding_id": finding, "author": fb["source_id"],
            "verifier": outcome["source_id"], "verifier_feedback_id": outcome["id"], "verdict": outcome["label"],
            "supports": supports, "quote": (fb.get("text") or "")[:300],
            "self_verified": outcome["source_id"] == fb["source_id"]}


def _collect_items(db, rows: list[dict], stats: dict) -> list[dict]:
    corr_out, find_out = {}, {}
    for r in rows:  # rows are ordered by id: the latest verdict wins
        if r["signal"] == "outcome" and r["verified"] and r.get("target_ref") and r.get("label") in (0, 1):
            (corr_out if r.get("target_kind") == "corrected_output" else find_out)[r["target_ref"]] = r
    cache: dict = {}
    seen_findings: dict[str, dict] = {}
    items: list[dict] = []
    for fb in rows:
        if fb.get("task_type") != "iot_ask" or fb["signal"] == "outcome":
            continue
        ref = fb.get("target_ref") or ""
        m = _REF_ASK.match(ref)
        if not m:
            continue
        ask_id = int(m[1])
        fm = _REF_FINDING.match(ref)
        if fb["signal"] == "correction" and fb.get("target_kind") in ("answer", "missed_fault") and not fm:
            stats["feedback_scanned"] += 1
            out = corr_out.get(f"feedback:{fb['id']}")
            if out is None:
                stats["unverified"] += 1
                continue
            if out["label"] != 1:
                stats["refuted_by_verifier"] += 1
                continue
            built = _from_correction(db, fb, ask_id, out, cache)
            if not built:
                stats["unclassified"] += 1
            items.extend(built)
        elif fb["signal"] in ("confirm", "false_alarm") and fm and fb.get("target_kind") not in ("answer", "missed_fault"):
            stats["feedback_scanned"] += 1
            seen_findings[ref] = fb  # one verdict per finding: latest feedback row wins
    for ref, fb in seen_findings.items():
        out = find_out.get(ref)
        if out is None:
            stats["unverified"] += 1
            continue
        if out["label"] != 0:
            stats["verified_real_findings"] += 1  # the detector was right: no rule change
            continue
        ask_id = int(_REF_FINDING.match(ref)[1])
        finding_id = _REF_FINDING.match(ref)[2]
        ctx = _ask_context(db, ask_id, cache)
        device_type = fb.get("device_type") or (ctx or {}).get("device_type")
        if not device_type:
            stats["unclassified"] += 1
            continue
        evid = next((e for e in ((ctx or {}).get("report") or {}).get("evidence") or [] if e.get("id") == finding_id), {})
        kind = fb.get("target_kind") or evid.get("kind")
        it = _detector_item("false_alarm", kind, device_type, evid.get("field"), "up")
        it["evidence"] = _evidence(fb, ask_id, finding_id, out, "contradicts")
        items.append(it)
    return items


def _from_correction(db, fb, ask_id, out, cache) -> list[dict]:
    ctx = _ask_context(db, ask_id, cache) or {"device_type": None, "report": {}}
    device_type = fb.get("device_type") or ctx["device_type"]
    if not device_type:
        return []
    report = ctx["report"] or {}
    dt = _profile(device_type)
    raw = fb.get("text") or ""
    if not raw and fb.get("corrected_output"):
        try:
            raw = json.loads(fb["corrected_output"])["root_cause"]["statement"]
        except (ValueError, KeyError, TypeError):
            raw = ""
    ntext = norm(raw)
    if fb.get("target_kind") == "missed_fault":
        kinds = _kinds_in(ntext)
        built = [_detector_item("missed_fault", kinds[0] if kinds else None, device_type, None, "down")]
        if not kinds:
            built[0]["notes"].append("văn bản không nêu loại lỗi bị bỏ sót")
    else:
        built = (_two_person_items(ntext, device_type, dt, report)
                 + _approval_block_items(ntext, device_type, dt, report)
                 + _root_cause_items(ntext, device_type, report)
                 + _escalation_items(ntext, device_type, report))
    for it in built:
        it["evidence"] = _evidence(fb, ask_id, None, out, "agrees" if it["agrees"] else "contradicts")
    return built


def _ownership(p: dict) -> tuple[str, str]:
    from .learn_lessons import SAFETY_DETECTORS
    t = p["target"]
    safe = (Path(t["file"]).name in SAFETY_FILES or bool(SAFETY_KEY_RE.search(t["key"]))
            or p["decision"] in SAFETY_DECISIONS or p.get("kind") in SAFETY_DETECTORS)
    return (OWNER_SAFETY, "safety") if safe else (OWNER_RULES, "normal")


def _skeleton(p: dict, items: list[dict]) -> str:
    pid, dt, subj = p["id"], p["device_type"], p["subject"]
    fn = "test_rp_" + pid[3:].lower() + "_" + re.sub(r"[^a-z0-9]+", "_", f"{p['decision']}_{subj}".lower()).strip("_")
    ev = "; ".join(f"feedback #{e['feedback_id']} (ask #{e['ask_id']}, verifier {e['verifier']})"
                   for e in p["evidence"][:5])
    head = f"# {pid} [{p['status']}] {p['decision']} {dt}/{subj}: {ev}\n"
    ctx = items[0]["ctx"]
    cap = ctx.get("cap")
    req = ctx.get("report") or {}
    todo = ("def " + fn + "():\n    import pytest\n    pytest.skip(\"TODO: chủ luật xác định giá trị mong đợi "
            f"({p['target']['file']} {p['target']['key']})\")\n")
    if p["status"] == "conflict" or (p["proposed_value"] is None and p["decision"] != "approval_vs_block"):
        return head + todo
    if p["decision"] == "two_person":
        return head + (f"def {fn}():\n    from orchestrator.iotp_registry import load_types\n"
                       f"    spec = load_types()[{dt!r}].actuate[{(cap or 'TODO_capability')!r}]\n"
                       f"    assert bool(spec.get(\"two_person\")) is {bool(p['proposed_value'])!r}\n")
    if p["decision"] == "approval_vs_block":
        if p["proposed_value"] is None:
            return head + (f"def {fn}():\n    import pytest\n    pytest.skip(\"không áp dụng: policy.py luôn đòi duyệt "
                           "hành động vật lý\")\n")
        blocked = p["proposed_value"] == "blocked"
        return head + (f"def {fn}(tmp_path):\n"
                       "    from orchestrator.iotp_actuation import ActuationGateway, Command\n"
                       "    gw = ActuationGateway(log_path=tmp_path / \"log.jsonl\")\n"
                       "    state = {}  # TODO: trạng thái thiết bị từ ask liên quan (telemetry cuối)\n"
                       f"    cmd = Command({(req.get('device_id') or 'DEV-01')!r}, {dt!r}, {(cap or 'TODO_capability')!r}, "
                       f"{req.get('value')!r}, \"rp\")\n"
                       "    problems, _ = gw.check(cmd, state)\n"
                       f"    assert {'problems' if blocked else 'not problems'}\n")
    if p["decision"] == "root_cause_category":
        return head + (f"def {fn}(tmp_path):\n    from orchestrator import iotp_senior\n"
                       "    # TODO: ghi telemetry của ask liên quan vào tmp_path / \"telemetry.jsonl\"\n"
                       f"    report = iotp_senior.run(\"telemetry.jsonl\", {dt!r}, str(tmp_path))\n"
                       f"    assert report[\"root_cause\"][\"category\"] == {p['proposed_value']!r}\n")
    if p["decision"] == "escalation":
        return head + (f"def {fn}(tmp_path):\n    from orchestrator import iotp_senior\n"
                       "    # TODO: ghi telemetry của ask liên quan vào tmp_path / \"telemetry.jsonl\"\n"
                       f"    report = iotp_senior.run(\"telemetry.jsonl\", {dt!r}, str(tmp_path))\n"
                       f"    assert (report[\"escalation\"] is not None) is {p['proposed_value'] == 'escalate'!r}\n")
    param = p["target"]["key"].rsplit(".", 1)[-1]
    op = ">=" if p["decision"] == "false_alarm" else "<="
    return head + (f"def {fn}():\n    from orchestrator.iotp_analytics import default_config\n"
                   f"    assert default_config({dt!r}).{param} {op} {p['proposed_value']!r}\n")


def _token(v) -> str:
    return json.dumps(v, sort_keys=True, default=str)


def _group_to_proposals(items: list[dict], stats: dict) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for it in items:
        groups[(it["device_type"], it["subject"], it["decision"])].append(it)
    out = []
    for (dtype, subject, decision), members in groups.items():
        contra = [i for i in members if not i["agrees"]]
        if not contra:
            stats["agrees_with_pipeline"] += len(members)
            continue
        first = contra[0]
        pid = "RP-" + _hash(dtype, subject, decision)[:10]
        values = {_token(i["proposed"] if i["proposed"] is not None else (i["token"] or "change")) for i in members}
        conflict = len(values) > 1
        status = "conflict" if conflict else (first["status_hint"] or "open")
        notes = list(dict.fromkeys(n for i in contra for n in i["notes"]))
        if conflict:
            notes.append("bằng chứng đã xác minh mâu thuẫn nhau: không đưa ra giá trị đề xuất")
        evidence = sorted((i["evidence"] for i in members), key=lambda e: e["feedback_id"])
        if all(e["self_verified"] for e in evidence):
            notes.append("mọi bằng chứng do chính người gửi xác minh: cần người xác minh độc lập")
        p = {"id": pid, "device_type": dtype, "subject": subject, "decision": decision, "status": status,
             "target": first["target"], "current_value": first["current"],
             "proposed_value": None if conflict else first["proposed"], "kind": first["kind"],
             "relaxes_safety": any(i["relaxes_safety"] for i in contra) and not conflict,
             "evidence": evidence, "notes": notes}
        p["owner"], p["risk"] = _ownership(p)
        p["pytest_skeleton"] = _skeleton(p, contra)
        p["evidence_digest"] = _hash(_token(p["proposed_value"]), p["status"],
                                     *[(e["feedback_id"], e["verifier_feedback_id"]) for e in evidence])
        out.append(p)
    # a detector parameter can not be raised (false alarm) and lowered (missed fault) at the same time
    by_target: dict[tuple, list[dict]] = defaultdict(list)
    for p in out:
        if p["decision"] in ("false_alarm", "missed_fault"):
            by_target[(p["device_type"], p["target"]["file"], p["target"]["key"])].append(p)
    for ps in by_target.values():
        if {p["decision"] for p in ps} == {"false_alarm", "missed_fault"}:
            for p in ps:
                p["status"], p["proposed_value"] = "conflict", None
                p["notes"].append("false_alarm và missed_fault cùng chỉ vào một tham số: không đưa ra giá trị đề xuất")
                p["evidence_digest"] = _hash(p["evidence_digest"], "cross-conflict")
                p["pytest_skeleton"] = _skeleton(p, [{"ctx": {}}])
    for p in out:
        p.pop("kind")
        p["relaxes_safety"] = bool(p["relaxes_safety"])
    return sorted(out, key=lambda p: (p["risk"] != "safety", p["device_type"], p["decision"], p["subject"]))


def ensure_review_schema(db) -> None:
    if getattr(db, "_rule_review_schema", False):
        return
    with db._lock:  # noqa: SLF001 — same process-wide lock as every other DB call
        db._conn.executescript(REVIEW_SCHEMA)  # noqa: SLF001
        db._rule_review_schema = True


def _reviews(db) -> dict[str, dict]:
    ensure_review_schema(db)
    latest = {}
    for r in db.q("SELECT * FROM learn_rule_reviews ORDER BY id"):
        latest[r["proposal_id"]] = r
    return latest


def build_proposals(office) -> dict:
    """Read-only: proposals derived from verified feedback, with the latest review attached."""
    db = office.db
    stats = defaultdict(int, {k: 0 for k in ("feedback_scanned", "unverified", "refuted_by_verifier", "unclassified",
                                              "agrees_with_pipeline", "verified_real_findings")})
    items = _collect_items(db, feedback_rows(db), stats)
    proposals = _group_to_proposals(items, stats)
    reviews = _reviews(db)
    for p in proposals:
        rv = reviews.get(p["id"])
        p["review"] = ({"decision": rv["decision"], "reviewer": rv["reviewer"], "note": rv["note"], "ts": rv["ts"]}
                       if rv else None)
        p["review_stale"] = bool(rv and rv["evidence_digest"] != p["evidence_digest"])
    return {"proposals": proposals, "stats": dict(stats),
            "note": "Đề xuất chỉ là dữ liệu cho chủ luật; không có endpoint nào áp dụng thay đổi."}


def review_proposal(office, proposal_id: str, decision: str, reviewer: str, credential: str | None = None,
                    note: str = "") -> dict:
    """Record accepted/rejected + note. Accepting only means 'the owner will make this change'; it applies nothing."""
    if decision not in ("accepted", "rejected"):
        raise ValueError("decision phải là accepted hoặc rejected")
    db = office.db
    proposal = next((p for p in build_proposals(office)["proposals"] if p["id"] == proposal_id), None)
    if proposal is None:
        raise KeyError(proposal_id)
    if decision == "accepted" and proposal["status"] != "open":
        raise ValueError(f"không thể chấp nhận đề xuất ở trạng thái {proposal['status']}: chỉ từ chối hoặc chờ thêm bằng chứng")
    ensure_review_schema(db)
    now = time.time()
    db.x("INSERT INTO learn_rule_reviews(ts, proposal_id, decision, reviewer, credential, note, evidence_digest) "
         "VALUES (?,?,?,?,?,?,?)", (now, proposal_id, decision, reviewer, credential, note or None,
                                    proposal["evidence_digest"]))
    audit(db, reviewer, "rule_proposal_review",
          {"proposal_id": proposal_id, "decision": decision, "note": note, "status": proposal["status"],
           "target": proposal["target"], "owner": proposal["owner"], "applied": False})
    return {"proposal_id": proposal_id, "decision": decision, "reviewer": reviewer, "note": note, "ts": now,
            "applied": False}
