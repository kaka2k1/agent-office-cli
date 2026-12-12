"""Structured user & expert feedback on task routing decisions (NRF natural-noise testbed).

Feature-flagged by ``AO_ROUTE_FEEDBACK`` (default ``0`` = disabled: endpoints return 404, UI hides controls).
Feedback rows are stored in ``learn_feedback`` via :func:`orchestrator.learn_store.record_feedback` with
``target_kind="route"`` and ``target_ref=str(task_id)``, plus router strategy/via/scores in ``meta_json``.
"""
from __future__ import annotations

import json
import os
from typing import Callable, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from . import accounts, learn_store
from .operator_auth import COOKIE, HEADER, OperatorId, operator_from_request, require_operator
from .routing import ROUTE_HINTS

_TRUE_VALS = {"1", "true", "on", "yes"}


def is_enabled() -> bool:
    return os.environ.get("AO_ROUTE_FEEDBACK", "0").strip().lower() in _TRUE_VALS


def _require_enabled() -> None:
    if not is_enabled():
        raise HTTPException(404, "Tính năng phản hồi định tuyến đang tắt (AO_ROUTE_FEEDBACK=0)")


def route_experts() -> set[str]:
    raw = os.environ.get("AO_ROUTE_EXPERTS", "")
    return {item.strip() for item in raw.split(",") if item.strip()}


def _in_env_experts(operator: OperatorId | str | None) -> bool:
    if not operator:
        return False
    experts = route_experts()
    if not experts:
        return False
    label = str(operator).strip()
    cred = getattr(operator, "credential", None)
    if getattr(operator, "verified", False):
        return label in experts or (bool(cred) and cred in experts)
    return label in experts


def expert_scope(operator: OperatorId | str | None) -> tuple[bool, set[str] | None]:
    """Return ``(is_expert, allowed_agents_or_None)``. ``None`` means full access across all agents."""
    if not operator:
        return False, None
    if _in_env_experts(operator) or accounts.is_admin(operator):
        return True, None
    agents = accounts.expert_agents(operator)
    if agents:
        return True, set(agents)
    return False, None


def is_route_expert(operator: OperatorId | str | None) -> bool:
    return expert_scope(operator)[0]


def can_verify_task(office, task: dict, operator: OperatorId | str | None) -> bool:
    is_exp, scope = expert_scope(operator)
    if not is_exp:
        return False
    if scope is None:
        return True
    routed_agent, _ = task_routing_info(office, task)
    if routed_agent in scope:
        return True
    learn_store.ensure_schema(office.db)
    rows = office.db.q(
        "SELECT corrected_output FROM learn_feedback "
        "WHERE task_id=? AND target_kind='route' AND signal IN ('approve', 'correction') "
        "AND superseded_by IS NULL",
        (task["id"],),
    )
    return any((row.get("corrected_output") or "") in scope for row in rows)


def optional_operator(request: Request) -> OperatorId | None:
    cand = request.headers.get(HEADER) or request.cookies.get(COOKIE)
    if not cand:
        return None
    try:
        return operator_from_request(request)
    except HTTPException:
        return None


def agent_choices(office) -> list[dict]:
    items = []
    for aid in sorted(office.profiles):
        prof = office.profiles[aid] or {}
        desc = prof.get("role") or ROUTE_HINTS.get(aid) or prof.get("name") or aid
        items.append({
            "id": aid,
            "name": str(prof.get("name") or aid),
            "domain": str(prof.get("domain") or "ai"),
            "role": str(prof.get("role") or ""),
            "description": str(desc),
            "explicit_only": bool(prof.get("explicit_only", False)),
        })
    return items


def task_routing_info(office, task: dict) -> tuple[str | None, dict]:
    tid = task["id"]
    rows = office.db.q(
        "SELECT agent_id, data FROM events WHERE task_id=? AND kind='routing' ORDER BY id ASC",
        (tid,),
    )
    chosen_data: dict | None = None
    chosen_agent: str | None = None
    for row in rows:
        raw = row.get("data")
        parsed: dict = {}
        if isinstance(raw, str) and raw:
            try:
                val = json.loads(raw)
                if isinstance(val, dict):
                    parsed = val
            except ValueError:
                parsed = {}
        elif isinstance(raw, dict):
            parsed = raw
        if "router" in parsed or "via" in parsed or "agent" in parsed:
            chosen_data = parsed
            chosen_agent = parsed.get("agent") or row.get("agent_id")
            break
    if chosen_data is None:
        chosen_agent = task.get("agent_id")
        chosen_data = {}
    meta: dict = {
        "router": chosen_data.get("router"),
        "via": chosen_data.get("via"),
        "scores": chosen_data.get("scores") or {},
    }
    if isinstance(chosen_data.get("llm"), dict):
        meta["llm"] = chosen_data["llm"]
    return chosen_agent, meta


def _supersede_previous(db, *, task_id: int, source_id: str, signals: tuple[str, ...], new_id: int) -> None:
    marks = ",".join("?" for _ in signals)
    with db.write_transaction():
        db.x(
            f"UPDATE learn_feedback SET superseded_by=? "
            f"WHERE task_id=? AND target_kind='route' AND source_id=? AND signal IN ({marks}) "
            f"AND id<? AND superseded_by IS NULL",
            (new_id, task_id, source_id, *signals, new_id),
        )


def submit_route_feedback(office, task: dict, operator: OperatorId | str, *, action: str,
                          agent: str | None = None) -> dict:
    if action not in ("accept", "correct"):
        raise ValueError("action phải là 'accept' hoặc 'correct'")
    routed_agent, meta = task_routing_info(office, task)
    if action == "accept":
        if agent is not None and str(agent).strip():
            cand = str(agent).strip()
            if cand not in office.profiles:
                raise ValueError(f"agent không hợp lệ: {agent!r}")
            if routed_agent and cand != routed_agent:
                raise ValueError("action='accept' phải khớp agent đã được định tuyến")
        chosen = routed_agent
        if not chosen or chosen not in office.profiles:
            raise ValueError("task chưa có agent định tuyến hợp lệ")
        signal = "approve"
    else:
        chosen = (agent or "").strip() if isinstance(agent, str) else ""
        if not chosen or chosen not in office.profiles:
            raise ValueError(f"agent không hợp lệ: {agent!r}")
        signal = "correction"

    fid = learn_store.record_feedback(
        office,
        signal=signal,
        source_id=str(operator),
        source_role="operator",
        task_id=task["id"],
        agent_id=routed_agent,
        output=routed_agent,
        corrected_output=chosen,
        task_type="route",
        target_kind="route",
        target_ref=str(task["id"]),
        meta_json=meta,
    )
    _supersede_previous(
        office.db,
        task_id=task["id"],
        source_id=str(operator),
        signals=("approve", "correction"),
        new_id=fid,
    )
    return {
        "id": fid,
        "task_id": task["id"],
        "signal": signal,
        "routed_agent": routed_agent,
        "agent": chosen,
        "source_id": str(operator),
        "router": meta.get("router"),
        "via": meta.get("via"),
        "scores": meta.get("scores"),
    }


def submit_route_verify(office, task: dict, operator: OperatorId | str, *, agent: str | None) -> dict:
    if not is_route_expert(operator):
        raise PermissionError("Chỉ chuyên gia (AO_ROUTE_EXPERTS hoặc tài khoản chuyên gia) mới được xác nhận nhãn định tuyến")
    if not can_verify_task(office, task, operator):
        raise PermissionError("Task này ngoài phạm vi mảng phụ trách của bạn")
    chosen = (agent or "").strip() if isinstance(agent, str) else ""
    if not chosen or chosen not in office.profiles:
        raise ValueError(f"agent không hợp lệ: {agent!r}")
    routed_agent, meta = task_routing_info(office, task)
    label = 1 if chosen == routed_agent else 0
    fid = learn_store.record_feedback(
        office,
        signal="outcome",
        label=label,
        source_id=str(operator),
        source_role="expert",
        task_id=task["id"],
        agent_id=routed_agent,
        output=routed_agent,
        corrected_output=chosen,
        task_type="route",
        target_kind="route",
        target_ref=str(task["id"]),
        verified=True,
        meta_json=meta,
    )
    _supersede_previous(
        office.db,
        task_id=task["id"],
        source_id=str(operator),
        signals=("outcome",),
        new_id=fid,
    )
    return {
        "id": fid,
        "task_id": task["id"],
        "signal": "outcome",
        "verified": True,
        "label": label,
        "routed_agent": routed_agent,
        "agent": chosen,
        "source_id": str(operator),
        "router": meta.get("router"),
        "via": meta.get("via"),
        "scores": meta.get("scores"),
    }


def get_task_route_feedback(office, task: dict, operator: OperatorId | str | None = None) -> dict:
    learn_store.ensure_schema(office.db)
    routed_agent, meta = task_routing_info(office, task)
    user_fb = None
    if operator is not None:
        row = office.db.one(
            "SELECT id, ts, signal, output, corrected_output FROM learn_feedback "
            "WHERE task_id=? AND target_kind='route' AND source_id=? "
            "AND signal IN ('approve', 'correction') AND superseded_by IS NULL "
            "ORDER BY id DESC LIMIT 1",
            (task["id"], str(operator)),
        )
        if row:
            user_fb = {
                "id": row["id"],
                "ts": row["ts"],
                "signal": row["signal"],
                "routed_agent": row["output"],
                "agent": row["corrected_output"],
            }
    ver_row = office.db.one(
        "SELECT id, ts, label, output, corrected_output FROM learn_feedback "
        "WHERE task_id=? AND target_kind='route' AND signal='outcome' AND verified=1 "
        "AND superseded_by IS NULL ORDER BY id DESC LIMIT 1",
        (task["id"],),
    )
    verified = None
    if ver_row:
        verified = {
            "id": ver_row["id"],
            "ts": ver_row["ts"],
            "label": ver_row["label"],
            "routed_agent": ver_row["output"],
            "agent": ver_row["corrected_output"],
        }
    return {
        "task_id": task["id"],
        "routed_agent": routed_agent,
        "router": meta.get("router"),
        "via": meta.get("via"),
        "scores": meta.get("scores") or {},
        "is_expert": can_verify_task(office, task, operator),
        "user_feedback": user_fb,
        "verified": verified,
    }


def list_route_queue(
    office,
    operator: OperatorId | str,
    *,
    status: str = "pending",
    limit: int = 50,
) -> dict:
    is_exp, scope = expert_scope(operator)
    if not is_exp:
        raise PermissionError("Chỉ chuyên gia mới được xem hàng chờ xác nhận nhãn")
    if status not in ("pending", "all"):
        raise ValueError("status phải là 'pending' hoặc 'all'")
    limit = max(1, min(int(limit), 200))

    learn_store.ensure_schema(office.db)
    tasks = office.db.q("SELECT id, title, done_criteria, created_at, agent_id FROM tasks ORDER BY id DESC")
    ev_rows = office.db.q("SELECT task_id, agent_id, data FROM events WHERE kind='routing' ORDER BY id ASC")
    routing_by_tid: dict[int, tuple[str | None, str | None]] = {}
    for row in ev_rows:
        tid = row["task_id"]
        if tid in routing_by_tid:
            continue
        raw = row.get("data")
        parsed: dict = {}
        if isinstance(raw, str) and raw:
            try:
                val = json.loads(raw)
                if isinstance(val, dict):
                    parsed = val
            except ValueError:
                parsed = {}
        elif isinstance(raw, dict):
            parsed = raw
        if "router" in parsed or "via" in parsed or "agent" in parsed:
            routing_by_tid[tid] = (parsed.get("agent") or row.get("agent_id"), parsed.get("via"))

    fb_rows = office.db.q(
        "SELECT task_id, signal, corrected_output, verified FROM learn_feedback "
        "WHERE target_kind='route' AND superseded_by IS NULL ORDER BY id DESC"
    )
    user_fb_by_tid: dict[int, dict] = {}
    fb_agents_by_tid: dict[int, set[str]] = {}
    verified_by_tid: dict[int, dict] = {}
    for row in fb_rows:
        tid = row["task_id"]
        if tid is None:
            continue
        sig = row["signal"]
        agent = row["corrected_output"]
        if sig in ("approve", "correction"):
            if agent:
                fb_agents_by_tid.setdefault(tid, set()).add(agent)
            if tid not in user_fb_by_tid:
                user_fb_by_tid[tid] = {"signal": sig, "agent": agent}
        elif sig == "outcome" and row["verified"] == 1 and tid not in verified_by_tid:
            verified_by_tid[tid] = {"agent": agent}

    items: list[dict] = []
    pending_count = 0
    for task in tasks:
        tid = task["id"]
        if tid in routing_by_tid:
            routed_agent, router_via = routing_by_tid[tid]
        else:
            routed_agent, router_via = task.get("agent_id"), None
        fb_agents = fb_agents_by_tid.get(tid, set())
        if scope is not None and routed_agent not in scope and not (fb_agents & scope):
            continue
        verified = verified_by_tid.get(tid)
        if verified is None:
            pending_count += 1
        if status == "pending" and verified is not None:
            continue
        if len(items) < limit:
            items.append({
                "task_id": tid,
                "title": task["title"],
                "done_criteria": task.get("done_criteria") or "",
                "created_at": task.get("created_at"),
                "routed_agent": routed_agent,
                "router_via": router_via,
                "user_feedback": user_fb_by_tid.get(tid),
                "verified": verified,
            })

    return {
        "items": items,
        "pending_count": pending_count,
        "status": status,
    }


class RouteFeedbackIn(BaseModel):
    action: str = ""
    agent: str | None = None


class RouteVerifyIn(BaseModel):
    agent: str | None = None


def build_router(office, task_or_404: Callable[[int, Request | None], dict]) -> APIRouter:
    r = APIRouter()

    @r.get("/api/route-feedback/agents")
    def get_agents(request: Request):
        _require_enabled()
        op = optional_operator(request)
        return {
            "enabled": True,
            "is_expert": is_route_expert(op),
            "agents": agent_choices(office),
        }

    @r.get("/api/route-feedback/queue")
    def get_route_queue(
        status: Literal["pending", "all"] = "pending",
        limit: int = Query(default=50, ge=1, le=200),
        operator: OperatorId = Depends(require_operator),
    ):
        _require_enabled()
        try:
            return list_route_queue(office, operator, status=status, limit=limit)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @r.get("/api/tasks/{tid}/route-feedback")
    def get_route_feedback(tid: int, request: Request):
        _require_enabled()
        task = task_or_404(tid, request)
        op = optional_operator(request)
        return get_task_route_feedback(office, task, op)

    @r.post("/api/tasks/{tid}/route-feedback")
    def post_route_feedback(tid: int, body: RouteFeedbackIn, request: Request,
                            operator: OperatorId = Depends(require_operator)):
        _require_enabled()
        task = task_or_404(tid, request)
        try:
            return submit_route_feedback(office, task, operator, action=body.action, agent=body.agent)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @r.post("/api/tasks/{tid}/route-verify")
    def post_route_verify(tid: int, body: RouteVerifyIn, request: Request,
                          operator: OperatorId = Depends(require_operator)):
        _require_enabled()
        if not is_route_expert(operator):
            raise HTTPException(403, "Chỉ chuyên gia (AO_ROUTE_EXPERTS) mới được xác nhận nhãn định tuyến")
        # Experts label tasks of every user, so the owner scope of task_or_404 does not apply here.
        task = office.get_task(tid)
        if not task:
            raise HTTPException(404, "không có task")
        try:
            return submit_route_verify(office, task, operator, agent=body.agent)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    return r
