"""Router for the general IoT platform + learning loop (mounted by app.py with one include_router line).

Learning (feedback is operator-authenticated: an agent must not be able to poison its own training signal):
  POST /api/learn/feedback            operator    record a signal (approve/reject/edit/correction/confirm/
                                                  false_alarm/rating/outcome)
  GET  /api/learn/lessons             public      lessons (default: active set)
  POST /api/learn/sets                operator    distil feedback -> candidate set + run the promotion gate
  GET  /api/learn/sets/{id}           public
  POST /api/learn/promote             operator    activate a gate-passed candidate set
  POST /api/learn/reject              operator
  POST /api/learn/rollback            operator    back to the previous active set
  GET  /api/learn/report              public
  GET  /api/learn/export              operator    SFT + preference pairs (JSON)
  GET  /api/learn/policies            public      RL model policies (rl_loop rounds) + gate results
  POST /api/learn/policies            operator    {run_dir, round} -> candidate policy + no-regression gate
  POST /api/learn/promote/policy      operator    activate a gate-passed policy (rl_serve serves it)
  POST /api/learn/reject/policy       operator
  POST /api/learn/rollback/policy     operator    back to the parent policy / base model
  GET  /api/learn/rule-proposals      operator    rule-change proposals from VERIFIED corrections that contradict a
                                                  pipeline decision (learn_rule_proposals.py); data only
  POST /api/learn/rule-proposals/{pid}/review  operator  {decision: accepted|rejected, note} (audited); applies nothing
IoT platform:
  GET  /api/iotp/device-types         public
  POST /api/iotp/analyze              public      {device_type, content (JSONL/CSV text <= 5 MiB)} -> findings
  POST /api/iotp/proposals            public      typed actuation proposal -> checks + dry-run + approval(s)
  POST /api/iot/ask                   operator    hỏi kỹ sư IoT (iot_ask.py): question + telemetry or dev sample
  GET  /api/iot/ask[/{id}]            operator    history / result of an ask
  POST /api/iot/ask/{id}/feedback     operator    reaction -> learn_store signal
  GET  /learning                      UI page (ui/learning.html)
"""
from __future__ import annotations

from dataclasses import asdict
from secrets import randbits
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .iotp_registry import ROOT
from .operator_auth import require_operator

MAX_ANALYZE_BYTES = 5 * 1024 * 1024


class FeedbackIn(BaseModel):
    signal: str
    task_id: int | None = None
    approval_id: int | None = None
    rating: float | None = Field(default=None, ge=1, le=5)
    label: int | None = Field(default=None, ge=0, le=1)
    text: str | None = Field(default=None, max_length=4000)
    output: str | None = Field(default=None, max_length=20000)
    corrected_output: str | None = Field(default=None, max_length=20000)
    source_role: str = Field(default="operator", max_length=32)
    device_type: str | None = Field(default=None, max_length=64)
    task_type: str | None = Field(default=None, max_length=64)
    target_kind: str | None = Field(default=None, max_length=64)
    target_ref: str | None = Field(default=None, max_length=200)
    detector_score: float | None = Field(default=None, ge=0, le=1)


class SetIn(BaseModel):
    hours: float = Field(default=12, gt=0, le=48)
    run_twin: bool = True


class PromoteIn(BaseModel):
    set_id: int
    note: str = Field(default="", max_length=1000)


class NoteIn(BaseModel):
    note: str = Field(default="", max_length=1000)


class PolicyIn(BaseModel):
    run_dir: str = Field(max_length=200)
    round: str = Field(pattern=r"^round_[0-9]{1,3}$")


class PolicyDecisionIn(BaseModel):
    policy_id: int
    note: str = Field(default="", max_length=1000)


class PolicyRollbackIn(NoteIn):
    kind: Literal["diagnosis", "senior_hybrid"] = "diagnosis"


class RuleReviewIn(BaseModel):
    decision: Literal["accepted", "rejected"]
    note: str = Field(default="", max_length=1000)


class AnalyzeIn(BaseModel):
    device_type: str = Field(max_length=64)
    content: str = Field(max_length=MAX_ANALYZE_BYTES)


class ProposalIn(BaseModel):
    task_id: int
    device_type: str = Field(max_length=64)
    device_id: str = Field(max_length=128)
    capability: str = Field(max_length=64)
    value: float | int | None = None
    state: dict = {}
    reason: str = Field(default="", max_length=1000)


def build_router(office) -> APIRouter:
    r = APIRouter()

    # ------------------------------------------------------------ learning
    @r.post("/api/learn/feedback", status_code=201)
    def post_feedback(body: FeedbackIn, operator: str = Depends(require_operator)):
        from .learn_store import record_feedback
        if body.task_id is not None and not office.get_task(body.task_id):
            raise HTTPException(404, "không có task")
        try:
            fid = record_feedback(office, source_id=str(operator), **body.model_dump())
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return {"id": fid}

    @r.get("/api/learn/feedback/review")
    def get_feedback_review(budget: int = Query(20, ge=1, le=100), seed: int | None = None,
                            operator: str = Depends(require_operator)):  # noqa: ARG001
        from .learn_store import feedback_rows, pick_for_verification, verification_ref, verified_outcomes

        rows = feedback_rows(office.db)
        reference_outcomes = verified_outcomes(rows)
        corrections = verified_outcomes(rows, corrections=True)
        seed = randbits(53) if seed is None else seed
        items = []
        for row in pick_for_verification(rows, budget, seed):
            ref = verification_ref(row)
            correction_ref = f"feedback:{row['id']}"
            items.append({**row, "verification_ref": ref if ref not in reference_outcomes else None,
                          "correction_verification_ref": correction_ref
                          if row.get("corrected_output") and correction_ref not in corrections else None})
        return {"seed": seed, "items": items}

    @r.get("/api/learn/lessons")
    def get_lessons(set_id: int | None = None, device_type: str | None = None, task_type: str | None = None,
                    status: str | None = None):
        from .learn_lessons import active_set_id, list_lessons
        sid = set_id if set_id is not None else active_set_id(office.db)
        if sid is None:
            return {"set_id": None, "lessons": []}
        return {"set_id": sid, "lessons": list_lessons(office.db, sid, device_type, task_type, status)}

    @r.post("/api/learn/sets", status_code=201)
    async def post_set(body: SetIn, operator: str = Depends(require_operator)):
        from .learn_gate import propose_set
        return await run_in_threadpool(propose_set, office, str(operator), (1000,), body.hours, body.run_twin)

    @r.get("/api/learn/sets/{sid}")
    def get_set_ep(sid: int):
        from .learn_gate import get_set
        s = get_set(office.db, sid)
        if not s:
            raise HTTPException(404, "không có set")
        return s

    @r.post("/api/learn/promote")
    def post_promote(body: PromoteIn, operator: str = Depends(require_operator)):
        from .learn_gate import promote
        try:
            return promote(office, body.set_id, str(operator), body.note)
        except KeyError as e:
            raise HTTPException(404, "không có set") from e
        except (ValueError, PermissionError) as e:
            raise HTTPException(409, str(e)) from e

    @r.post("/api/learn/reject")
    def post_reject(body: PromoteIn, operator: str = Depends(require_operator)):
        from .learn_gate import reject
        try:
            return reject(office, body.set_id, str(operator), body.note)
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @r.post("/api/learn/rollback")
    def post_rollback(body: NoteIn, operator: str = Depends(require_operator)):
        from .learn_gate import rollback
        try:
            return rollback(office, str(operator), body.note)
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @r.get("/api/learn/report")
    def get_report():
        from .learn_report import report
        return report(office)

    @r.get("/api/learn/export")
    def get_export(operator: str = Depends(require_operator)):  # noqa: ARG001
        from .learn_export import export
        return export(office)

    @r.post("/api/learn/offline-dataset")
    def post_offline_dataset(
        eval_ratio: float = Query(0.2, ge=0.0, le=0.5),
        operator: str = Depends(require_operator),  # noqa: ARG001
    ):
        from pathlib import Path
        from .offline_dataset import build_offline_dataset
        db_p = office.db.path
        base = Path(db_p).parent if db_p and db_p != ":memory:" else ROOT / "data"
        return build_offline_dataset(office, out_dir=base / "offline_dataset", eval_ratio=eval_ratio)

    # ------------------------------------------------------------ RL model policies (learn_gate)
    @r.get("/api/learn/policies")
    def get_policies():
        from .learn_gate import HYBRID_POLICY, active_policy, list_policies
        a = active_policy(office.db)
        h = active_policy(office.db, HYBRID_POLICY)
        return {"active": a["id"] if a else None, "active_hybrid": h["id"] if h else None,
                "policies": list_policies(office.db)}

    @r.get("/api/learn/policies/{pid}")
    def get_policy_ep(pid: int):
        from .learn_gate import get_policy
        p = get_policy(office.db, pid)
        if not p:
            raise HTTPException(404, "không có policy")
        return p

    @r.post("/api/learn/policies", status_code=201)
    async def post_policy(body: PolicyIn, operator: str = Depends(require_operator)):
        from .learn_gate import propose_policy
        try:
            return await run_in_threadpool(propose_policy, office, str(operator), body.run_dir, body.round)
        except (ValueError, OSError) as e:
            raise HTTPException(422, str(e)) from e

    @r.post("/api/learn/promote/policy")
    def post_promote_policy(body: PolicyDecisionIn, operator: str = Depends(require_operator)):
        from .learn_gate import promote_policy
        try:
            return promote_policy(office, body.policy_id, str(operator),
                                  getattr(operator, "credential", None), body.note)
        except KeyError as e:
            raise HTTPException(404, "không có policy") from e
        except (ValueError, PermissionError) as e:
            raise HTTPException(409, str(e)) from e

    @r.post("/api/learn/reject/policy")
    def post_reject_policy(body: PolicyDecisionIn, operator: str = Depends(require_operator)):
        from .learn_gate import reject_policy
        try:
            return reject_policy(office, body.policy_id, str(operator), body.note)
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    @r.post("/api/learn/rollback/policy")
    def post_rollback_policy(body: PolicyRollbackIn, operator: str = Depends(require_operator)):
        from .learn_gate import rollback_policy
        try:
            return rollback_policy(office, str(operator), body.note, body.kind)
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    # ------------------------------------------------------------ rule-change proposals (data only, never applied)
    @r.get("/api/learn/rule-proposals")
    def get_rule_proposals(operator: str = Depends(require_operator)):  # noqa: ARG001
        from .learn_rule_proposals import build_proposals
        return build_proposals(office)

    @r.post("/api/learn/rule-proposals/{pid}/review")
    def post_rule_review(pid: str, body: RuleReviewIn, operator: str = Depends(require_operator)):
        from .learn_rule_proposals import review_proposal
        try:
            return review_proposal(office, pid, body.decision, str(operator), getattr(operator, "credential", None),
                                   body.note)
        except KeyError as e:
            raise HTTPException(404, "không có đề xuất") from e
        except ValueError as e:
            raise HTTPException(409, str(e)) from e

    # ------------------------------------------------------------ IoT platform
    @r.get("/api/iotp/device-types")
    def device_types():
        from .iotp_registry import load_types
        return {t: {"title": d.title, "protocols": d.protocols, "read": d.read, "actuate": d.actuate,
                    "plugin": d.plugin} for t, d in load_types().items()}

    @r.post("/api/iotp/analyze")
    async def analyze_ep(body: AnalyzeIn):
        from .iotp_analytics import analyze, config_with, parse_rows
        from .iotp_registry import load_types
        from .learn_gate import load_active_params
        from .learn_reliability import detector_score
        device_type = load_types().get(body.device_type)
        if device_type is None:
            raise HTTPException(422, "device_type không hợp lệ")
        try:
            rows = parse_rows(body.content)
        except (ValueError, KeyError) as e:
            raise HTTPException(422, f"dữ liệu không hợp lệ: {str(e)[:200]}") from e
        if len(rows) > 200_000:
            raise HTTPException(413, "quá 200 000 dòng")
        cfg = config_with(body.device_type, load_active_params(office.db.path).get(body.device_type))
        result = await run_in_threadpool(analyze, rows, device_type, cfg)
        for finding in result["findings"]:
            finding["detector_score"] = detector_score(finding, device_type.sample_interval_s)
        return result

    @r.post("/api/iotp/proposals", status_code=201)
    def proposal(body: ProposalIn):
        from .iotp_actuation import ActuationGateway, Command
        from .iotp_registry import load_types
        if body.device_type not in load_types():
            raise HTTPException(422, "device_type không hợp lệ")
        if not office.get_task(body.task_id):
            raise HTTPException(404, "không có task")
        gw = ActuationGateway(log_path=_actuation_log(office))
        p = gw.propose(Command(body.device_id, body.device_type, body.capability, body.value, body.reason),
                       body.state, office=office, task_id=body.task_id)
        return asdict(p)

    # ------------------------------------------------------------ IoT ask (hỏi kỹ sư IoT, orchestrator/iot_ask.py)
    from .iot_ask import build_router as _ask_router
    r.include_router(_ask_router(office))

    @r.get("/learning")
    def learning_page():
        return FileResponse(ROOT / "ui" / "learning.html")

    return r


def _actuation_log(office):
    from pathlib import Path
    p = office.db.path
    base = Path(p).parent if p != ":memory:" else ROOT / "data"
    return base / "iotp_actuation_log.jsonl"
