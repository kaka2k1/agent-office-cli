"""FastAPI app: API + phục vụ UI tĩnh.

Chạy: ./run.sh   (hoặc .venv/bin/uvicorn orchestrator.app:create_app --factory --port 8765)
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import time
import sqlite3
import httpx
from typing import Literal
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from dataclasses import asdict
from . import accounts, safety
from .attachments import (
    extract_docx_text as _docx_source_text,
    extract_image_ocr as _image_source_text,
    extract_pdf_text as _pdf_source_text,
    extract_xlsx_text as _xlsx_source_text,
    parse_chat_attachments,
)
from .auto_rl import active_style_hint, get_rl_dashboard
from .chat_runtime import (
    FeedbackSafeguardError,
    apply_chat_feedback_and_rl,
    rl_status_summary,
    stream_ab_pooled,
    stream_single_pooled,
)
from .chat_store import (
    DEFAULT_OPERATOR_ID,
    MessageNotFoundError,
    Principal,
    acquire_chat_inflight,
    begin_chat_turn,
    build_conversation_context,
    create_chat,
    delete_chat,
    finish_chat_turn,
    get_chat,
    list_chats,
    mint_auth_session,
    release_chat_inflight,
    rename_chat,
    resolve_auth_session,
    visible_owner_ids,
)
from .core import ROOT, Office
from .ollama_client import ollama_url
from .ollama_pool import OllamaPool
from .safeguard import SafetyVerdict, format_untrusted_attachments, inspect_input
from .tiered_dispatch import classify_tier, compute_tier1_token_budget, emit_trace_log, execute_tier2_ml, record_trace_layer
from .research_sources import crossref_search, crossref_source
from .operator_auth import HEADER as OP_HEADER, COOKIE as OP_COOKIE, identify as _identify_operator, require_operator  # [claude] safety: operator-only approval decisions
from .worker import Worker
from .iot import ARTIFACTS, IoTRequest, load_corpus
from .iot_acn import MEDIA_TYPE as ACN_MEDIA_TYPE, replay_session as replay_acn_session
from .iot_digital_twin import SimulationConfig, simulate_digital_twin
from .iot_ev_charger import demo_scenario
from .iot_ev_scenario import EVSimulationRequest, RecordedOutput, run_scenario, scenario_windows
from .iot_ev_telemetry import (
    Telemetry, TelemetryStore, annotate_history, latest_status, list_captures, read_capture_window,
    read_recorded_samples, session_energy_check,
)
from .iot_ocpp import MEDIA_TYPE as OCPP_MEDIA_TYPE, check_freshness, connector_arg, replay_ocpp_content
from .iot_rca import diagnose_rca, is_ocpp_export
from .iot_replay import DEMO_TRACE, MAX_UPLOAD_BYTES, Sample, parse_policy, replay_content
from .iot_replay_eval import evaluate_packet
from .iot_reverify import bundle_bytes
from .iot_smart_charging import EVSession, optimize_charging_depot
from .iot_trace_csv import MAX_TRACE_CSV_BYTES, parse_trace_csv
from .iot_triage import TriageQuestion, build_triage, select_topics
from .iot_vision import create_sample_burnt_pin_image, create_sample_thermal_image, inspect_image


IOT_AGENT_MEDIA = {".svg": "image/svg+xml", ".png": "image/png", ".json": "application/json",
                   ".yaml": "text/plain; charset=utf-8", ".yml": "text/plain; charset=utf-8",
                   ".csv": "text/plain; charset=utf-8", ".md": "text/plain; charset=utf-8",
                   ".jsonl": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8"}


class SourceSearchIn(BaseModel):
    query: str = Field(min_length=3, max_length=220)


class SourceDoiIn(BaseModel):
    doi: str = Field(min_length=1, max_length=350)


class TaskIn(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    domain: str = "ai"
    done_criteria: str = ""
    budget_usd: float = Field(default=1.0, gt=0, le=50)
    agent_id: str | None = None
    runner: str | None = None
    uav_run_id: str | None = Field(default=None, max_length=64)
    uav_plan: dict | None = None
    source_answer: str = Field(default="", max_length=20000)
    iot_request: IoTRequest | None = None
    image_base64: str | None = None
    image_filename: str | None = None


class EVVerificationIn(BaseModel):
    scenario: EVSimulationRequest
    remote: RecordedOutput | None = None
    capture_id: int | None = Field(default=None, gt=0)
    local: RecordedOutput | None = None
    strict: bool = True
    time_tolerance_ms: int = Field(default=0, ge=0)


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class DecisionIn(BaseModel):
    approve: bool
    note: str = ""
    edited_body: str | None = None


class PolicyIn(BaseModel):
    task_id: int
    tool_name: str
    tool_input: dict = {}


class ChatAttachmentIn(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    data: str = Field(min_length=1)


class ChatTurnIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatIn(BaseModel):
    message: str = Field(default="", max_length=8000)
    chat_id: str | None = Field(default=None, max_length=64)
    client_message_id: str | None = Field(default=None, max_length=120)
    domain: str = "auto"
    agent_id: str | None = None
    attachments: list[ChatAttachmentIn] = Field(default_factory=list)
    history: list[ChatTurnIn] = Field(default_factory=list)
    promote_if_needed: bool = True
    mode: str = "medium"
    explicit_tier2: bool = False
    explicit_tier3: bool = False
    ab_mode: bool = False


class ChatFeedbackIn(BaseModel):
    chat_id: str = Field(min_length=1, max_length=64)
    message_id: str = Field(min_length=1, max_length=64)
    vote: Literal["like", "dislike", "choose_a", "choose_b"]
    tag: Literal["wrong_route", "inaccurate", "incomplete", "too_slow", "bad_format", "helpful"] | None = None
    reason: str = Field(default="", max_length=400)

    @field_validator("tag", mode="before")
    @classmethod
    def _normalize_tag(cls, v):
        if v is None or isinstance(v, bool):
            return None
        text = str(v).strip()
        return text or None


class ChatCreateIn(BaseModel):
    title: str = Field(default="Cuộc trò chuyện mới", max_length=100)


class ChatRenameIn(BaseModel):
    title: str = Field(min_length=1, max_length=100)


def create_app(office: Office | None = None, start_worker: bool = True,
               mock_delay: float | None = None) -> FastAPI:
    office = office or Office()
    port = os.environ.get("AO_PORT", "8765")
    worker = Worker(office, api_url=os.environ.get("AO_API_URL", f"http://127.0.0.1:{port}"),
                    mock_delay=mock_delay)

    @asynccontextmanager
    async def lifespan(_app):
        if start_worker:
            worker.start()
        yield
        worker.stop()

    app = FastAPI(title="Agent Office", lifespan=lifespan)
    app.state.office, app.state.worker = office, worker
    default_direct_model = os.environ.get("AO_DIRECT_MODEL") or os.environ.get("AO_SPECIALIST_MODEL") or "qwen4-unsloth:35b-a3b-iq4xs"
    pool = OllamaPool.from_env(ollama_url(), default_direct_model)
    app.state.ollama_pool = pool

    SESSION_COOKIE = "ao_session"

    def _is_https(request: Request) -> bool:
        return request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https"

    def _set_session_cookie(response: Response, request: Request, raw_token: str) -> None:
        response.set_cookie(
            SESSION_COOKIE,
            raw_token,
            max_age=7 * 86400,
            httponly=True,
            samesite="lax",
            secure=_is_https(request),
            path="/",
        )

    def _resolve_principal(
        request: Request | None,
        response: Response | None = None,
        *,
        mint_if_missing: bool = False,
    ) -> Principal:
        if request is not None:
            op_tok = request.headers.get(OP_HEADER) or request.cookies.get(OP_COOKIE)
            who = _identify_operator(op_tok)
            if who and who[1]:
                cred, _ = who
                return Principal(
                    owner_id=f"op_{cred}",
                    owner_type="operator",
                    is_admin=accounts.is_admin(cred),
                )
            raw_tok = request.cookies.get(SESSION_COOKIE)
            found = resolve_auth_session(office.db, raw_tok)
            if found is not None:
                return found
        if mint_if_missing and request is not None and response is not None:
            raw_tok, principal = mint_auth_session(office.db, owner_type="visitor")
            _set_session_cookie(response, request, raw_tok)
            return principal
        return Principal(owner_id=DEFAULT_OPERATOR_ID, owner_type="operator")

    def _owner_scope(principal: Principal) -> tuple[str, ...] | None:
        if principal.is_operator and (principal.owner_id == DEFAULT_OPERATOR_ID or principal.is_admin):
            return None
        return visible_owner_ids(principal)

    def _task_or_404(tid: int, request: Request | None = None) -> dict:
        scope = _owner_scope(_resolve_principal(request)) if request is not None else None
        t = office.get_task(tid, owner_ids=scope)
        if not t:
            raise HTTPException(404, "không có task")
        return t

    def review_snapshot(tid, name):
        row = office.iot_review_file(tid, name)
        if row is None:
            return None
        content = row["content"]
        expected = json.loads(row["tool_input"]).get("files", {}).get(name)
        digest = hashlib.sha256(content).hexdigest()
        if digest != expected:
            raise HTTPException(409, "Bản chụp kết quả không khớp mã băm đã trình")
        return content, digest

    # ---------------- tổng hợp / task
    @app.get("/api/summary")
    def summary(request: Request):
        scope = _owner_scope(_resolve_principal(request))
        s = office.summary(owner_ids=scope)
        s["worker"] = {"current_task": worker.current,
                       "queue": s["counts"]["queued"], "alive": worker.is_alive()}
        return s

    @app.get("/api/tasks")
    def list_tasks(request: Request):
        scope = _owner_scope(_resolve_principal(request))
        return office.list_tasks(owner_ids=scope)

    @app.get("/api/chats")
    def api_list_chats(request: Request, response: Response):
        p = _resolve_principal(request, response, mint_if_missing=True)
        return {"owner_id": p.owner_id, "chats": list_chats(office.db, p.owner_id)}

    @app.post("/api/chats", status_code=201)
    def api_create_chat(request: Request, response: Response, body: ChatCreateIn | None = None):
        p = _resolve_principal(request, response, mint_if_missing=True)
        title = body.title if body else "Cuộc trò chuyện mới"
        return create_chat(office.db, p.owner_id, title=title, owner_type=p.owner_type)

    @app.get("/api/chats/{chat_id}")
    def api_get_chat(chat_id: str, request: Request):
        p = _resolve_principal(request)
        chat = get_chat(office.db, p.owner_id, chat_id)
        if not chat:
            raise HTTPException(404, "Không tìm thấy cuộc trò chuyện")
        return chat

    @app.patch("/api/chats/{chat_id}")
    def api_rename_chat(chat_id: str, body: ChatRenameIn, request: Request):
        p = _resolve_principal(request)
        try:
            chat = rename_chat(office.db, p.owner_id, chat_id, body.title)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not chat:
            raise HTTPException(404, "Không tìm thấy cuộc trò chuyện")
        return chat

    @app.delete("/api/chats/{chat_id}")
    def api_delete_chat(chat_id: str, request: Request):
        p = _resolve_principal(request)
        if not delete_chat(office.db, p.owner_id, chat_id):
            raise HTTPException(404, "Không tìm thấy cuộc trò chuyện")
        return {"ok": True, "deleted": chat_id}

    @app.post("/api/source/doi")
    async def import_doi_source(body: SourceDoiIn):
        return {"text": await crossref_source(body.doi)}

    @app.post("/api/source/search")
    async def search_research_sources(body: SourceSearchIn):
        return {"items": await crossref_search(body.query)}

    @app.post("/api/source/{format}")
    async def extract_source(request: Request, format: Literal["pdf", "docx", "xlsx", "image"]):
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > 5 * 1024 * 1024:
                raise HTTPException(413, "Tệp vượt giới hạn 5 MiB.")
            data.extend(chunk)
        if format == "docx":
            return {"text": await run_in_threadpool(_docx_source_text, data)}
        if format == "xlsx":
            return {"text": await run_in_threadpool(_xlsx_source_text, data)}
        if format == "image":
            return {"text": await run_in_threadpool(_image_source_text, data)}
        if not data.startswith(b"%PDF-"):
            raise HTTPException(422, "Tệp không có định dạng PDF hợp lệ.")
        return {"text": await run_in_threadpool(_pdf_source_text, data)}

    def _audit_chat_block(channel: str, verdict_val: str, category: str, text_val: str) -> None:
        digest = hashlib.sha256((text_val or "").encode("utf-8", errors="replace")).hexdigest()[:12]
        safety.audit_append(
            office.db,
            "safeguard_blocked",
            detail={"channel": channel, "category": category, "verdict": verdict_val,
                    "prompt_sha256_12": digest, "prompt_chars": len(text_val or "")},
        )

    async def _handle_chat_request(body: ChatIn, request: Request, *, stream: bool = False):
        principal = _resolve_principal(request)
        atts = await run_in_threadpool(parse_chat_attachments, [a.model_dump() for a in body.attachments])
        summaries = [a.public_summary() for a in atts]
        chat_id = (body.chat_id or "").strip() or None
        turn_meta: dict | None = None
        ctx = {
            "history": [h.model_dump() for h in body.history],
            "recent_user_turns": [h.content for h in body.history if h.role == "user"][-4:],
            "remembered_sources": [],
            "summary": "",
        }
        if chat_id is not None:
            if not acquire_chat_inflight(chat_id):
                raise HTTPException(409, "Cuộc trò chuyện này đang xử lý yêu cầu trước đó.")
            try:
                turn_meta = begin_chat_turn(
                    office.db,
                    principal.owner_id,
                    chat_id,
                    message=body.message,
                    attachments=atts,
                    client_message_id=body.client_message_id,
                )
            except KeyError:
                release_chat_inflight(chat_id)
                raise HTTPException(404, "Không tìm thấy cuộc trò chuyện")
            except Exception:
                release_chat_inflight(chat_id)
                raise
            if turn_meta.get("duplicate"):
                release_chat_inflight(chat_id)
                dup = turn_meta["response"]
                if stream:
                    async def _dup_stream():
                        yield f"data: {json.dumps({'type': 'meta', 'tier': dup.get('tier', 0), 'used_agent': bool(dup.get('used_agent')), 'blocked': bool(dup.get('blocked')), 'chat_id': chat_id}, ensure_ascii=False)}\n\n"
                        if dup.get("reply"):
                            yield f"data: {json.dumps({'type': 'delta', 'delta': dup['reply']}, ensure_ascii=False)}\n\n"
                        yield f"data: {json.dumps({'type': 'done', **dup}, ensure_ascii=False)}\n\n"
                    return StreamingResponse(_dup_stream(), media_type="text/event-stream",
                                             headers={"Cache-Control": "no-store, no-cache", "X-Accel-Buffering": "no"})
                return dup

        def _persist_and_return(resp_payload: dict, *, task_id: int | None = None, img_ids: tuple[str, ...] = ()) -> dict:
            chat_title: str | None = None
            asst_id: str | None = None
            cand_copies = [dict(c) for c in (resp_payload.get("candidates") or [])]
            if chat_id is not None and turn_meta is not None:
                asst_id = finish_chat_turn(
                    office.db,
                    principal.owner_id,
                    chat_id,
                    content=str(resp_payload.get("reply") or resp_payload.get("reason") or ""),
                    tier=int(resp_payload.get("tier") or 0),
                    used_agent=bool(resp_payload.get("used_agent")),
                    blocked=bool(resp_payload.get("blocked")),
                    disposition=str(resp_payload.get("disposition") or ""),
                    reason=str(resp_payload.get("reason") or ""),
                    task_id=task_id,
                    meta={
                        "attachments": summaries,
                        "vision_used": bool(resp_payload.get("vision_used")),
                        "latency_ms": resp_payload.get("latency_ms"),
                        "status": resp_payload.get("status"),
                        "finish_reason": resp_payload.get("finish_reason"),
                        "can_continue": bool(resp_payload.get("can_continue", False)),
                        "domain": resp_payload.get("domain") or "general",
                        "routing_tier": resp_payload.get("routing_tier") or "direct",
                        "execution_source": resp_payload.get("execution_source") or "fallback",
                        "mode": resp_payload.get("mode") or "medium",
                        "tools_invoked": list(resp_payload.get("tools_invoked") or []),
                        "ml_engine_used": bool(resp_payload.get("ml_engine_used", False)),
                        "ml_engine": resp_payload.get("ml_engine"),
                        "arm": resp_payload.get("arm") or "balanced",
                        "ab_mode": bool(resp_payload.get("ab_mode", False)),
                        "model_id": (str(resp_payload.get("model_id") or resp_payload.get("model") or "").strip() or None),
                        "ml_classifier": resp_payload.get("ml_classifier"),
                        "trace": resp_payload.get("trace"),
                    },
                    user_message_id=turn_meta["user_message_id"],
                    summary_update=ctx.get("summary") or None,
                    image_source_ids=img_ids,
                    candidates=cand_copies or None,
                )
                row_t = office.db.one("SELECT title FROM chat_sessions WHERE id=? AND owner_id=?", (chat_id, principal.owner_id))
                if row_t:
                    chat_title = row_t["title"]
            request.state.usage_finalized = True
            from .web_usage import record_web_usage
            record_web_usage(principal.owner_id, resp_payload, getattr(office.db, "path", ""),
                             named_operator=principal.is_operator)
            return {
                "status": "blocked" if resp_payload.get("blocked") else "completed",
                "finish_reason": "safeguard" if resp_payload.get("blocked") else "stop",
                "can_continue": False,
                **resp_payload,
                "candidates": cand_copies,
                "feedback": {"thumb": None, "ab_choice": None, "tag": None, "reason": ""},
                "rl": get_rl_dashboard(office.db),
                **({"message_id": asst_id} if asst_id else {}),
                "chat_id": chat_id,
                **({"chat_title": chat_title} if chat_title is not None else {}),
                "remembered_sources": [
                    {"id": s["id"], "name": s["name"], "kind": s["kind"], "lines": s["lines"]}
                    for s in ctx["remembered_sources"]
                ],
            }

        def _non_stream_decision_payload(decision) -> tuple[dict, int | None] | None:
            if not decision.safety.can_continue:
                _audit_chat_block("chat", decision.safety.verdict.value, decision.safety.category, body.message)
                return ({
                    "ok": False, "blocked": True, "tier": 0, "routing_tier": "safeguard",
                    "used_agent": False, "ml_engine_used": False,
                    "execution_source": decision.execution_source, "mode": decision.mode,
                    "tools_invoked": list((decision.trace or {}).get("tools_invoked") or []),
                    "verdict": decision.safety.verdict.value, "disposition": decision.disposition,
                    "reply": decision.tier0_reply, "reason": decision.reason,
                    "attachments": summaries, "task": None,
                    "ml_classifier": decision.ml_result, "trace": decision.trace,
                }, None)
            if decision.tier == 0:
                return ({
                    "ok": True, "blocked": False, "tier": 0, "routing_tier": "direct",
                    "used_agent": False, "ml_engine_used": False,
                    "execution_source": decision.execution_source, "mode": decision.mode,
                    "tools_invoked": list((decision.trace or {}).get("tools_invoked") or []),
                    "verdict": decision.safety.verdict.value, "disposition": decision.disposition,
                    "reply": decision.tier0_reply, "reason": decision.reason,
                    "attachments": summaries, "task": None,
                    "ml_classifier": decision.ml_result, "trace": decision.trace,
                }, None)
            if decision.tier == 1:
                return None
            if decision.tier == 2:
                ml_res = execute_tier2_ml(
                    body.message,
                    decision=decision,
                    attachments=atts,
                    remembered_sources=ctx["remembered_sources"],
                    explain_with_llm=False,
                    mode=body.mode,
                )
                return ({
                    **ml_res,
                    "verdict": decision.safety.verdict.value,
                    "disposition": "ml_engine",
                    "domain": "ml",
                    "reason": decision.reason,
                    "attachments": summaries,
                    "task": None,
                    "ml_classifier": decision.ml_result,
                }, None)
            if not body.promote_if_needed:
                emit_trace_log(decision.trace, channel="chat")
                return ({
                    "ok": True, "blocked": False, "tier": 3, "routing_tier": "agent",
                    "used_agent": False, "ml_engine_used": False, "promoted": False,
                    "execution_source": decision.execution_source, "mode": decision.mode,
                    "tools_invoked": list((decision.trace or {}).get("tools_invoked") or []),
                    "verdict": decision.safety.verdict.value, "disposition": decision.disposition,
                    "suggested_domain": decision.domain, "suggested_agent": decision.agent_id,
                    "reason": decision.reason,
                    "reply": f"Đề xuất chuyển sang xử lý chuyên sâu (**Tier 3 · {decision.agent_id or decision.domain}**): {decision.reason}",
                    "attachments": summaries, "task": None,
                    "ml_classifier": decision.ml_result, "trace": decision.trace,
                }, None)
            att_source = format_untrusted_attachments(
                [{"name": a.name, "kind": a.kind, "extracted_text": a.extracted_text} for a in atts]
                or [{"name": s["name"], "kind": s["kind"], "extracted_text": s["extracted_text"]}
                    for s in ctx["remembered_sources"][:2] if s.get("extracted_text")]
            )
            title = (body.message or "").strip() or (f"Xử lý tệp {atts[0].name}" if atts else "Tác vụ mới")
            first_image = next((a for a in atts if a.image_b64), None)
            img_b64 = first_image.image_b64 if (first_image and decision.domain != "medical") else None
            img_name = first_image.name if img_b64 else None
            runner = "specialist_local"
            if decision.agent_id == "iot" and decision.domain == "iot":
                runner = "iot_agent"
            elif decision.agent_id == "uav":
                runner = "uav_plan"
            elif decision.agent_id == "coder":
                runner = "code_agent"
            elif decision.agent_id == "dynamic":
                runner = "dynamic_agent"
            task = office.create_task(
                title=title[:500],
                domain=decision.domain if decision.domain != "general" else "ai",
                agent_id=decision.agent_id,
                runner=runner,
                source_answer=att_source[:20000] if runner in ("claude", "specialist_local", "code_agent", "dynamic_agent") else "",
                image_base64=img_b64,
                image_filename=img_name,
                owner_id=principal.owner_id,
                chat_id=chat_id,
                origin_message_id=turn_meta["user_message_id"] if turn_meta else None,
            )
            if runner in ("iot_agent", "uav_plan") and atts and task.get("workspace"):
                ws = Path(task["workspace"])
                for att in atts:
                    if att.extracted_text and not (ws / att.name).exists() and att.kind != "image":
                        (ws / att.name).write_text(att.extracted_text, encoding="utf-8")
            agent_trace = record_trace_layer(
                decision.trace,
                "agent",
                status="queued",
                routing_tier="agent",
                detail={"agent_id": task.get("agent_id"), "runner": runner, "task_id": task["id"]},
            )
            emit_trace_log(agent_trace, channel="chat")
            office.db.add_event(
                task["id"],
                task.get("agent_id"),
                "trace",
                f"Trace: {' -> '.join(agent_trace.get('layers', []))}",
                agent_trace,
            )
            worker.wake()
            return ({
                "ok": True, "blocked": False, "tier": 3, "routing_tier": "agent",
                "used_agent": True, "ml_engine_used": False, "promoted": True,
                "execution_source": agent_trace["execution_source"], "mode": agent_trace["mode"],
                "tools_invoked": list(agent_trace.get("tools_invoked") or []),
                "verdict": decision.safety.verdict.value, "disposition": "agent_task",
                "reason": decision.reason,
                "reply": f"Đã chuyển sang xử lý chuyên sâu (**Tier 3 · {task.get('agent_id') or decision.domain}**, Task #{task['id']}).",
                "attachments": summaries, "task": task,
                "ml_classifier": decision.ml_result, "trace": agent_trace,
            }, task["id"])

        handed_off = False
        try:
            if chat_id is not None and turn_meta is not None:
                ctx = build_conversation_context(
                    office.db,
                    principal.owner_id,
                    chat_id,
                    exclude_message_id=turn_meta["user_message_id"],
                    exclude_source_ids=tuple(turn_meta["new_source_ids"]),
                )
            decision = classify_tier(
                body.message,
                attachments=atts,
                remembered_sources=ctx["remembered_sources"],
                history_user_turns=ctx["recent_user_turns"],
                domain=body.domain,
                agent_id=body.agent_id,
                explicit_tier2=body.explicit_tier2,
                explicit_tier3=body.explicit_tier3,
                mode=body.mode,
            )
            try:
                immediate = _non_stream_decision_payload(decision)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc

            if immediate is not None:
                payload_dict, tid = immediate
                saved = _persist_and_return(payload_dict, task_id=tid)
                if stream:
                    async def _immediate_sse():
                        yield f"data: {json.dumps({'type': 'meta', 'tier': saved.get('tier', 0), 'routing_tier': saved.get('routing_tier', 'direct'), 'execution_source': saved.get('execution_source', 'fallback'), 'mode': saved.get('mode', 'medium'), 'tools_invoked': saved.get('tools_invoked', []), 'ml_engine_used': bool(saved.get('ml_engine_used')), 'used_agent': bool(saved.get('used_agent')), 'blocked': bool(saved.get('blocked')), 'chat_id': chat_id, 'reason': saved.get('reason', ''), 'trace': saved.get('trace')}, ensure_ascii=False)}\n\n"
                        if saved.get("reply"):
                            yield f"data: {json.dumps({'type': 'delta', 'delta': saved['reply']}, ensure_ascii=False)}\n\n"
                        yield f"data: {json.dumps({'type': 'done', **saved}, ensure_ascii=False)}\n\n"
                    return StreamingResponse(_immediate_sse(), media_type="text/event-stream",
                                             headers={"Cache-Control": "no-store, no-cache", "X-Accel-Buffering": "no"})
                return saved

            token_budget = compute_tier1_token_budget(body.message, decision)
            chosen_arm, style_hint = active_style_hint(
                office.db,
                domain=decision.domain,
                owner_id=principal.owner_id,
                prompt_text=body.message,
                has_attachments=bool(atts),
                routing_tier=decision.tier,
            )

            def _iter_pooled():
                if body.ab_mode:
                    return stream_ab_pooled(
                        pool,
                        body.message,
                        attachments=atts,
                        remembered_sources=ctx["remembered_sources"],
                        history=ctx["history"],
                        decision=decision,
                        best_arm=chosen_arm,
                        style_hint=style_hint,
                        timeout=120,
                        max_output_tokens=token_budget,
                    )
                return stream_single_pooled(
                    pool,
                    body.message,
                    attachments=atts,
                    remembered_sources=ctx["remembered_sources"],
                    history=ctx["history"],
                    decision=decision,
                    timeout=120,
                    max_output_tokens=token_budget,
                    style_instruction=style_hint,
                    arm=chosen_arm,
                )

            if stream:
                handed_off = True

                async def _tier1_sse():
                    try:
                        yield f"data: {json.dumps({'type': 'meta', 'tier': 1, 'routing_tier': 'direct', 'execution_source': decision.execution_source, 'mode': decision.mode, 'tools_invoked': [], 'ml_engine_used': False, 'used_agent': False, 'blocked': False, 'chat_id': chat_id, 'reason': decision.reason, 'ab_mode': body.ab_mode, 'pool': pool.status(), 'trace': decision.trace}, ensure_ascii=False)}\n\n"
                        final_res: dict | None = None
                        async for ev in _iter_pooled():
                            etype = ev["type"]
                            if etype in ("delta", "queue", "ab_start", "ab_delta", "ab_candidate_done", "ab_done"):
                                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                            elif etype == "heartbeat":
                                yield ": heartbeat\n\n"
                            elif etype == "done":
                                final_res = {k: v for k, v in ev.items() if k != "type"}
                        res = final_res or {"ok": False, "blocked": False, "tier": 1, "used_agent": False, "reply": "Không nhận được phản hồi."}
                        img_ids: tuple[str, ...] = ()
                        if chat_id is not None and turn_meta is not None and res.get("vision_used"):
                            img_ids = tuple(
                                sid for att, sid in zip(atts, turn_meta["new_source_ids"]) if att.kind == "image"
                            )
                        disp = "refuse" if res.get("blocked") else ("model_error" if not res.get("ok") else decision.disposition)
                        saved = _persist_and_return({
                            **res,
                            "domain": decision.domain,
                            "routing_tier": res.get("routing_tier") or "direct",
                            "execution_source": res.get("execution_source") or decision.execution_source,
                            "mode": res.get("mode") or decision.mode,
                            "tools_invoked": list(res.get("tools_invoked") or []),
                            "ml_engine_used": False,
                            "blocked": bool(res.get("blocked", False)),
                            "verdict": SafetyVerdict.REFUSE.value if res.get("blocked") else decision.safety.verdict.value,
                            "disposition": disp,
                            "reason": decision.reason,
                            "attachments": summaries,
                            "task": None,
                            "ml_classifier": decision.ml_result,
                            "trace": res.get("trace") or decision.trace,
                        }, img_ids=img_ids)
                        yield f"data: {json.dumps({'type': 'done', **saved}, ensure_ascii=False)}\n\n"
                    finally:
                        if chat_id is not None:
                            release_chat_inflight(chat_id)

                return StreamingResponse(_tier1_sse(), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-store, no-cache", "X-Accel-Buffering": "no"})

            final_sync: dict | None = None
            async for ev in _iter_pooled():
                if ev["type"] == "done":
                    final_sync = {k: v for k, v in ev.items() if k != "type"}
            res = final_sync or {"ok": False, "blocked": False, "tier": 1, "used_agent": False, "reply": "Không nhận được phản hồi."}
            img_ids: tuple[str, ...] = ()
            if chat_id is not None and turn_meta is not None and res.get("vision_used"):
                img_ids = tuple(
                    sid for att, sid in zip(atts, turn_meta["new_source_ids"]) if att.kind == "image"
                )
            disp = "refuse" if res.get("blocked") else ("model_error" if not res.get("ok") else decision.disposition)
            return _persist_and_return({
                **res,
                "domain": decision.domain,
                "routing_tier": res.get("routing_tier") or "direct",
                "execution_source": res.get("execution_source") or decision.execution_source,
                "mode": res.get("mode") or decision.mode,
                "tools_invoked": list(res.get("tools_invoked") or []),
                "ml_engine_used": False,
                "blocked": bool(res.get("blocked", False)),
                "verdict": SafetyVerdict.REFUSE.value if res.get("blocked") else decision.safety.verdict.value,
                "disposition": disp,
                "reason": decision.reason,
                "attachments": summaries,
                "task": None,
                "ml_classifier": decision.ml_result,
                "trace": res.get("trace") or decision.trace,
            }, img_ids=img_ids)
        finally:
            if chat_id is not None and not handed_off:
                release_chat_inflight(chat_id)

    from .cli_users_admin import CliUserStore, build_cli_users_router
    _cli_users_db = Path(os.environ.get("AO_CLI_USERS_DB") or (Path.home() / ".agent-office" / "cli_users.db"))
    _cli_user_store = CliUserStore(_cli_users_db)

    def _record_ui_usage(request: Request, body: ChatIn, resp: Any, elapsed_ms: float) -> None:
        # Streaming counts arrive at persistence, after the HTTP response opens.
        # Provider-reported counts already passed through record_web_usage.
        if getattr(request.state, "usage_finalized", False):
            return
        if request.url.path.endswith("/stream") or isinstance(resp, dict) and (
            resp.get("usage") or any(c.get("usage") for c in resp.get("candidates") or [])
        ):
            return
        try:
            principal = _resolve_principal(request)
            uname = getattr(principal, "username", None) or getattr(principal, "user_id", None) or str(principal or "ui_user")
            data = resp if isinstance(resp, dict) else {}
            pt = int(data.get("prompt_tokens") or ((len(str(getattr(body, "message", "") or "")) + 3) // 4))
            ct = int(data.get("completion_tokens") or ((len(str(data.get("reply") or data.get("answer") or "")) + 3) // 4))
            model = str(data.get("model") or os.environ.get("AO_CLI_LOCKED_MODEL") or "agent-office-ui")
            ok = bool(data.get("ok", True))
            preview = " ".join(str(getattr(body, "message", "") or "").split())[:120]
            _cli_user_store.record_usage(
                str(uname),
                source="ui",
                model=model,
                prompt_tokens=pt,
                completion_tokens=ct,
                latency_ms=elapsed_ms,
                ok=ok,
                task_preview=preview,
            )
            remote_auth = os.environ.get("AO_CLI_AUTH_URL", "").strip().rstrip("/")
            internal_key = os.environ.get("AO_USAGE_INTERNAL_KEY", "").strip()
            if remote_auth and internal_key:
                import httpx
                with httpx.Client(timeout=1.5) as c:
                    c.post(
                        f"{remote_auth}/v1/cli-auth/usage",
                        headers={"x-ao-internal-key": internal_key},
                        json={
                            "username": str(uname),
                            "source": "ui",
                            "model": model,
                            "prompt_tokens": pt,
                            "completion_tokens": ct,
                            "latency_ms": elapsed_ms,
                            "ok": ok,
                            "task_preview": preview,
                        },
                    )
        except Exception:
            pass

    @app.post("/api/chat")
    async def tiered_chat(body: ChatIn, request: Request):
        t0 = time.monotonic()
        resp = await _handle_chat_request(body, request, stream=False)
        _record_ui_usage(request, body, resp, round((time.monotonic() - t0) * 1000.0, 1))
        return resp

    @app.post("/api/chat/stream")
    async def tiered_chat_stream(body: ChatIn, request: Request):
        t0 = time.monotonic()
        resp = await _handle_chat_request(body, request, stream=True)
        _record_ui_usage(request, body, {}, round((time.monotonic() - t0) * 1000.0, 1))
        return resp

    @app.post("/api/chat/feedback")
    def tiered_chat_feedback(body: ChatFeedbackIn, request: Request):
        principal = _resolve_principal(request)
        try:
            return apply_chat_feedback_and_rl(
                office,
                principal,
                chat_id=body.chat_id,
                message_id=body.message_id,
                vote=body.vote,
                reason=body.reason,
                tag=body.tag,
            )
        except FeedbackSafeguardError as exc:
            _audit_chat_block("chat_feedback", exc.decision.verdict.value, exc.decision.category, body.reason)
            raise HTTPException(
                403,
                {"detail": exc.decision.user_message, "safety": exc.decision.to_dict()},
            ) from None
        except MessageNotFoundError:
            raise HTTPException(404, "Không tìm thấy câu trả lời trong phiên của bạn.") from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/rl/auto-status")
    def rl_auto_status():
        return rl_status_summary(office.db, pool)

    @app.post("/api/tasks", status_code=201)
    def create_task(body: TaskIn, request: Request):
        principal = _resolve_principal(request)
        guard = inspect_input(
            body.title,
            criteria=body.done_criteria,
            attachment_texts=[body.source_answer] if body.source_answer else (),
            action_requested=True,
        )
        if not guard.can_continue:
            digest = hashlib.sha256((body.title or "").encode("utf-8", errors="replace")).hexdigest()[:12]
            safety.audit_append(
                office.db,
                "safeguard_blocked",
                detail={"channel": "tasks", "category": guard.category, "verdict": guard.verdict.value,
                        "prompt_sha256_12": digest, "prompt_chars": len(body.title or "")},
            )
            raise HTTPException(403, {"detail": guard.user_message, "safety": guard.to_dict()})
        try:
            t = office.create_task(**body.model_dump(), owner_id=principal.owner_id)
        except ValueError as e:
            raise HTTPException(400, str(e))
        worker.wake()
        return t

    @app.get("/api/tasks/{tid}/metrics")
    def task_metrics(tid: int, request: Request):   # 02/12 audit G9: turns, tokens, latency, tool failures, repeats, bounces
        from .task_metrics import task_metrics as _m
        _task_or_404(tid, request)
        return _m(office, tid)

    @app.get("/api/metrics/runners")
    def runner_metrics():
        from .task_metrics import summary
        return summary(office)

    @app.get("/api/tasks/{tid}")
    def task_detail(tid: int, request: Request):
        t = _task_or_404(tid, request)
        files = []
        ws = Path(t["workspace"]) if t["workspace"] else None
        result_md = None
        snapshots = {}
        if t["runner"] == "iot_local":
            for name in sorted(ARTIFACTS):
                snapshot = review_snapshot(tid, name)
                if snapshot is not None:
                    snapshots[name] = snapshot[0]
        if ws and ws.exists():
            for p in sorted(ws.rglob("*")):
                if p.is_file() and ".claude" not in p.parts:
                    files.append({"path": str(p.relative_to(ws)), "size": p.stat().st_size})
            if "RESULT.md" not in snapshots and (ws / "RESULT.md").exists():
                result_md = (ws / "RESULT.md").read_text(encoding="utf-8", errors="replace")[:5000]
        if snapshots:
            files_by_name = {item["path"]: item for item in files}
            for name, content in snapshots.items():
                files_by_name[name] = {"path": name, "size": len(content)}
                if name == "RESULT.md":
                    result_md = content.decode("utf-8", errors="replace")[:5000]
            files = sorted(files_by_name.values(), key=lambda item: item["path"])
        models = office.db.q(
            """SELECT json_extract(data, '$.model') AS model FROM events
               WHERE task_id=? AND kind='model' AND json_type(data, '$.model')='text'
               AND json_extract(data, '$.model') != ''
               GROUP BY model ORDER BY MIN(id)""", (tid,),
        )
        return {"task": t, "events": office.events(task_id=tid), "response_models": [item["model"] for item in models],
                "approvals": [a for a in office.list_approvals(None) if a["task_id"] == tid],
                "files": files[:200], "result_md": result_md}

    @app.get("/api/iot/charger-demo")
    def charger_demo():
        report = replay_content(DEMO_TRACE.read_bytes())
        return {**report, "triage": build_triage(report), "source": "built_in_demo", "synthetic": True}

    def ev_db_path():
        return Path(os.environ.get("AO_EV_DB", ROOT / "data" / "ev_charger.db"))

    def ev_store():
        return TelemetryStore(ev_db_path())

    @app.get("/iot/ev-charger")
    def ev_dashboard():
        return FileResponse(ROOT / "ui" / "ev_charger.html", media_type="text/html")

    @app.get("/api/iot/ev-charger/demo")
    def ev_demo():
        return ev_simulate(EVSimulationRequest.model_validate(demo_scenario()))

    @app.get("/api/iot/ev-charger/demo/input")
    def ev_demo_input():
        return demo_scenario()

    @app.post("/api/iot/ev-charger/simulate")
    def ev_simulate(body: EVSimulationRequest, strict: bool = False):
        try:
            return run_scenario(body, require_expectations=strict)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/iot/ev-charger/verify")
    def ev_verify(body: EVVerificationIn):
        if (body.remote is None) == (body.capture_id is None):
            raise HTTPException(422, "Chọn một nguồn bản tin MQTT: tệp JSON hoặc mã lần thu")
        remote = body.remote
        capture_window = None
        try:
            if body.capture_id is not None:
                path = ev_db_path()
                capture_window = read_capture_window(path, body.capture_id)
                windows = [(lower, upper) for _, lower, upper in scenario_windows(
                    body.scenario, body.time_tolerance_ms)]
                rows = read_recorded_samples(path, body.scenario.device_id, windows, capture_id=body.capture_id)
                remote = RecordedOutput.model_validate({"samples": rows})
            report = run_scenario(body.scenario, require_expectations=body.strict, recorded=remote,
                                  local_recorded=body.local, tolerance_ms=body.time_tolerance_ms,
                                  capture_window=capture_window)
        except (ValueError, OverflowError, sqlite3.Error) as exc:
            raise HTTPException(422, str(exc)) from exc
        report["evidence_sources"] = {
            name: {"format": "json", "scope": "validated_input",
                   "sha256": hashlib.sha256(source.model_dump_json(exclude_unset=True).encode()).hexdigest()}
            for name, source in (("remote", remote), ("local", body.local)) if source is not None
        }
        if body.capture_id is not None:
            report["capture_id"] = body.capture_id
            encoded = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
            report["evidence_sources"]["remote"] = {
                "format": "sqlite", "scope": "candidate_rows", "rows": len(rows),
                "sha256": hashlib.sha256(encoded).hexdigest(),
            }
        return report

    @app.get("/api/iot/ev-charger/captures")
    def ev_captures():
        path = ev_db_path()
        if not path.is_file():
            return {"captures": []}
        try:
            return {"captures": list_captures(path)}
        except sqlite3.Error as exc:
            raise HTTPException(422, "Không đọc được danh sách lần thu EV") from exc

    @app.get("/api/iot/ev-charger/{device_id}/latest")
    def ev_latest(device_id: str, max_age_seconds: int = Query(default=90, gt=0, le=86400)):
        samples = ev_store().history(device_id, limit=2)
        annotate_history(samples)
        sample = samples[-1] if samples else None
        return latest_status(sample, datetime.now(timezone.utc), max_age_seconds)

    @app.get("/api/iot/ev-charger/{device_id}/history")
    def ev_history(device_id: str, session_id: str | None = Query(default=None, max_length=100),
                   limit: int = Query(default=500, ge=1, le=2000),
                   before: str | None = Query(default=None, max_length=64),
                   max_gap_seconds: int = Query(default=90, gt=0, le=86400)):
        try:
            cursor = Telemetry.normalize_timestamp(before) if before is not None else None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        samples = ev_store().history(device_id, session_id, limit + 1, before=cursor)
        has_older = len(samples) > limit
        annotate_history(samples, max_gap_seconds=max_gap_seconds)
        samples = samples[-limit:]
        return {"samples": samples, "older_cursor": samples[0]["timestamp"] if has_older else None}

    @app.get("/api/iot/ev-charger/{device_id}/sessions")
    def ev_sessions(device_id: str, limit: int = Query(default=100, ge=1, le=500)):
        sessions = ev_store().sessions(device_id, limit + 1)
        return {"sessions": sessions[:limit], "has_older": len(sessions) > limit}

    @app.get("/api/iot/ev-charger/{device_id}/session-energy")
    def ev_session_energy(device_id: str, session_id: str = Query(min_length=1, max_length=100),
                          max_gap_seconds: int = Query(default=90, gt=0, le=86400),
                          tolerance_kwh: float = Query(ge=0, allow_inf_nan=False)):
        try:
            report = session_energy_check(ev_store().session_samples(device_id, session_id),
                                          max_gap_seconds=max_gap_seconds, tolerance_kwh=tolerance_kwh)
        except OverflowError as exc:
            raise HTTPException(422, "Điện năng tính được vượt dải biểu diễn của báo cáo") from exc
        if not report["samples"]:
            raise HTTPException(404, "Phiên chưa có bản tin")
        return {"device_id": device_id, "session_id": session_id, **report}

    @app.get("/api/iot/corpora/{name}")
    def iot_corpus_preview(name: str):
        try:
            return load_corpus(name)
        except OSError as exc:
            raise HTTPException(404, "Không đọc được bộ tài liệu đã chọn") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc).splitlines()[0]) from exc

    @app.post("/api/iot/plc-trace")
    async def iot_plc_trace(request: Request, name: str):
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > MAX_TRACE_CSV_BYTES:
                raise HTTPException(413, "CSV trace vượt 32 KiB")
            content.extend(chunk)
        try:
            return await run_in_threadpool(parse_trace_csv, bytes(content), name)
        except ValueError as exc:
            raise HTTPException(422, str(exc).splitlines()[0]) from exc

    @app.get("/api/iot/charger-demo/source")
    def charger_demo_source():
        return FileResponse(DEMO_TRACE, media_type="application/x-ndjson")

    @app.post("/api/iot/charger-replay")
    async def charger_replay(
        request: Request,
        as_of: str | None = Query(default=None, max_length=64),
        max_age_seconds: int | None = Query(default=None, gt=0),
        expect_connector: list[str] | None = Query(default=None, max_length=255),
    ):
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        formats = {"application/x-ndjson": "jsonl", "text/csv": "csv"}
        if content_type not in formats and content_type not in (OCPP_MEDIA_TYPE, ACN_MEDIA_TYPE):
            raise HTTPException(415, "Cần gửi tệp JSONL, CSV, ACN-Data hoặc bản xuất OCPP 1.6J")
        if as_of is not None or max_age_seconds is not None or expect_connector:
            if content_type != OCPP_MEDIA_TYPE or as_of is None or max_age_seconds is None:
                raise HTTPException(422, "Kiểm tra độ mới mẫu OCPP cần cả as_of và max_age_seconds")
            try:
                reference_time = Sample.require_timestamp_with_offset(as_of)
                expected = [connector_arg(item) for item in (expect_connector or [])]
            except (ValueError, argparse.ArgumentTypeError) as exc:
                raise HTTPException(422, str(exc)) from exc
        else:
            reference_time = None
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Tệp dữ liệu vượt quá 1 MiB")
            content.extend(chunk)
        try:
            raw_policy = request.headers.get("x-replay-policy")
            policy = parse_policy(raw_policy) if raw_policy is not None else None
            if content_type == OCPP_MEDIA_TYPE:
                report = await run_in_threadpool(replay_ocpp_content, content, policy)
            elif content_type == ACN_MEDIA_TYPE:
                report = await run_in_threadpool(replay_acn_session, content, policy)
            else:
                report = await run_in_threadpool(replay_content, content, policy, formats[content_type])
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if reference_time is not None:
            report["freshness"] = check_freshness(report, reference_time, max_age_seconds, expected)
        triage = await run_in_threadpool(build_triage, report)
        return {**report, "triage": triage, "source": "uploaded_file"}

    @app.post("/api/iot/charger-query")
    def charger_query(query: TriageQuestion):
        try:
            return {"topics": select_topics(query)}
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise HTTPException(503, "Chưa phân loại được câu hỏi. Có thể xem mục Ưu tiên kiểm tra.") from exc

    @app.post("/api/iot/charger-review")
    async def charger_review(request: Request):
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 3 * MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Gói đối chiếu vượt quá 3 MiB")
            body.extend(chunk)
        try:
            return await run_in_threadpool(evaluate_packet, body)
        except ValueError as exc:
            raise HTTPException(422, str(exc).splitlines()[0]) from exc

    @app.get("/api/iot/status")
    def iot_status():
        return {
            "status": "ready",
            "tier": "world_class",
            "version": "2.0.0",
            "protocols": [
                "IEC 61131-3 Structured Text",
                "OCPP 1.6J",
                "OCPP 2.0.1",
                "Modbus-TCP / RTU",
                "ACN-Data Time-Series",
            ],
            "capabilities": [
                "matiec_docker_simulation",
                "telemetry_replay",
                "root_cause_analysis_rca",
                "smart_charging_dynamic_load_balancing",
                "digital_twin_fault_injection",
                "cryptographic_artifact_verification",
                "computer_vision_thermal_inspection",
                "multimodal_image_correlation",
            ],
            "agents": [a for a in office.list_agents() if a.get("domain") == "iot"],
        }

    @app.post("/api/iot/rca")
    async def iot_rca_endpoint(request: Request):
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Tệp dữ liệu vượt quá 1 MiB")
            content.extend(chunk)
        if not content:
            raise HTTPException(400, "Nội dung telemetry rỗng")
        raw = bytes(content)
        input_format = {ACN_MEDIA_TYPE: "acn_csv", "text/csv": "csv"}.get(content_type, "jsonl")
        is_ocpp = content_type == OCPP_MEDIA_TYPE or (input_format == "jsonl" and is_ocpp_export(raw))
        img_hdr = request.headers.get("x-image-base64")
        image_bytes = None
        if img_hdr:
            import base64
            try:
                image_bytes = base64.b64decode(img_hdr.split("base64,", 1)[-1])
            except Exception:
                pass
        try:
            raw_policy = request.headers.get("x-replay-policy")
            policy = parse_policy(raw_policy) if raw_policy is not None else None
            report = await run_in_threadpool(diagnose_rca, raw, is_ocpp, policy, image_bytes,
                                             input_format=input_format)
            return asdict(report)
        except Exception as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/iot/vision-inspect")
    async def iot_vision_inspect(request: Request):
        content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        max_image_bytes = 5 * 1024 * 1024
        is_json = content_type == "application/json"
        max_body_bytes = 4 * ((max_image_bytes + 2) // 3) + 64 * 1024 if is_json else max_image_bytes
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > max_body_bytes:
                raise HTTPException(413, "Dữ liệu ảnh vượt giới hạn tải lên")
            content.extend(chunk)
        if not content:
            raise HTTPException(400, "Nội dung ảnh rỗng")
        mode = request.headers.get("x-inspection-mode", "auto")
        ctx = None
        raw_img = bytes(content)
        if is_json:
            try:
                body = json.loads(content)
            except (ValueError, RecursionError) as exc:
                raise HTTPException(400, "JSON không hợp lệ") from exc
            if not isinstance(body, dict):
                raise HTTPException(400, "Cần một đối tượng JSON")
            sample = body.get("sample")
            if sample == "thermal":
                raw_img = create_sample_thermal_image()
            elif sample == "burnt_pin":
                raw_img = create_sample_burnt_pin_image()
            else:
                encoded = body.get("image_base64") or body.get("image")
                if not isinstance(encoded, str) or not encoded:
                    raise HTTPException(400, "Thiếu trường image_base64 hoặc sample hợp lệ")
                if encoded.startswith("data:image/") and ";base64," in encoded:
                    encoded = encoded.split(";base64,", 1)[1]
                try:
                    raw_img = base64.b64decode(encoded, validate=True)
                except ValueError as exc:
                    raise HTTPException(400, "Dữ liệu ảnh base64 không hợp lệ") from exc
                if len(raw_img) > max_image_bytes:
                    raise HTTPException(413, "Ảnh vượt 5 MiB")
            mode = body.get("mode") or body.get("inspection_type") or "auto"
            ctx = body.get("telemetry_context")
        try:
            report = await run_in_threadpool(inspect_image, raw_img, mode, ctx)
            return asdict(report)
        except Exception as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/iot/smart-charging")
    async def iot_smart_charging_endpoint(request: Request):
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(400, "Cần gửi payload JSON hợp lệ")
        try:
            if not isinstance(body, dict) or not isinstance(body.get("sessions", []), list):
                raise ValueError("Cần đối tượng JSON với danh sách phiên sạc")
            sessions = [EVSession(**session) for session in body.get("sessions", [])]
            site_amps = float(body.get("site_limit_amps_per_phase", 100.0))
            solar_kw = float(body.get("solar_generation_kw", 0.0))
            building_kw = float(body.get("building_load_kw", 0.0))
            grid_kw = body.get("grid_power_limit_kw")
            mode = body.get("mode", "priority_deadline")
            plan = await run_in_threadpool(
                optimize_charging_depot,
                sessions=sessions,
                site_limit_amps_per_phase=site_amps,
                grid_power_limit_kw=float(grid_kw) if grid_kw is not None else None,
                solar_generation_kw=solar_kw,
                building_load_kw=building_kw,
                mode=mode,
                voltage_v=float(body.get("voltage_v", 230.0)),
            )
            return asdict(plan)
        except Exception as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/iot/digital-twin")
    async def iot_digital_twin_endpoint(request: Request):
        try:
            body = await request.json()
            cfg = SimulationConfig(**body)
            out = await run_in_threadpool(simulate_digital_twin, cfg)
            return {
                "config": asdict(out.config),
                "total_records": out.total_records,
                "raw_content": out.raw_content,
                "ground_truth_faults": out.ground_truth_faults,
            }
        except Exception as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/tasks/{tid}/iot-review.zip")
    def iot_review_bundle(tid: int, request: Request):
        task = _task_or_404(tid, request)
        if task["runner"] != "iot_local":
            raise HTTPException(404, "Task không dùng IoT Local")
        try:
            content = bundle_bytes(office.db.path, tid)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        return Response(content, media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="iot-review-{tid}.zip"',
        })

    @app.get("/api/tasks/{tid}/crossref-sources")
    def download_crossref_sources(tid: int, request: Request, operator: str = Depends(require_operator)):
        task = _task_or_404(tid, request)
        if task["agent_id"] != "researcher" or task["runner"] != "specialist_local" or not task["workspace"]:
            raise HTTPException(404)
        source = Path(task["workspace"]) / "CROSSREF_SOURCES.json"
        if source.is_symlink() or not source.is_file():
            raise HTTPException(404)
        return FileResponse(source, media_type="application/json", filename=f"crossref-sources-{tid}.json",
                            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @app.get("/api/tasks/{tid}/iot-artifacts/{name}")
    def iot_artifact(tid: int, name: str, request: Request):
        task = _task_or_404(tid, request)
        if task["runner"] != "iot_local" or name not in ARTIFACTS or not task["workspace"]:
            raise HTTPException(404)
        snapshot = review_snapshot(tid, name)
        if snapshot is not None:
            content, digest = snapshot
            return Response(content, media_type="application/octet-stream", headers={
                "Content-Disposition": f'attachment; filename="{name}"',
                "ETag": f'"{digest}"',
            })
        root = Path(task["workspace"]).resolve()
        file = root / name
        if file.is_symlink() or not file.is_file():
            raise HTTPException(404)
        return FileResponse(file, filename=name, media_type="application/octet-stream")

    @app.get("/api/tasks/{tid}/iot-agent-files/{name:path}")
    def iot_agent_file(tid: int, name: str, request: Request):
        """Read-only view of an artifact written by the `iot_agent` runner (svg/png/json/yaml/csv/md/txt only)."""
        task = _task_or_404(tid, request)
        suffix = Path(name).suffix.lower()
        media = IOT_AGENT_MEDIA.get(suffix)
        if task["runner"] != "iot_agent" or not task["workspace"] or media is None:
            raise HTTPException(404)
        root = Path(task["workspace"]).resolve()
        parts = Path(name).parts
        if not parts or Path(name).is_absolute() or ".." in parts or any(p.startswith(".") for p in parts):
            raise HTTPException(404)
        file = root.joinpath(*parts)
        try:
            if any(root.joinpath(*parts[: i + 1]).is_symlink() for i in range(len(parts))):
                raise HTTPException(404)
            if not file.resolve().is_relative_to(root) or not file.is_file() or file.stat().st_size > 5_000_000:
                raise HTTPException(404)
        except OSError:
            raise HTTPException(404)
        # sandbox SVG: no scripts, no network, only inline style/data images
        return FileResponse(file, media_type=media, headers={
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src data:; sandbox",
            "X-Content-Type-Options": "nosniff", "Content-Disposition": "inline"})

    @app.post("/api/tasks/{tid}/messages")
    def send_message(tid: int, body: MessageIn, request: Request):
        _task_or_404(tid, request)
        guard = inspect_input(body.text, action_requested=True)
        if not guard.can_continue:
            digest = hashlib.sha256((body.text or "").encode("utf-8", errors="replace")).hexdigest()[:12]
            safety.audit_append(
                office.db,
                "safeguard_blocked",
                task_id=tid,
                detail={"channel": "task_message", "category": guard.category, "verdict": guard.verdict.value,
                        "prompt_sha256_12": digest, "prompt_chars": len(body.text or "")},
            )
            raise HTTPException(403, {"detail": guard.user_message, "safety": guard.to_dict()})
        r = office.add_instruction(tid, body.text)
        worker.wake()
        return r

    @app.post("/api/tasks/{tid}/cancel")
    def cancel(tid: int, request: Request):
        _task_or_404(tid, request)
        office.cancel(tid)
        return {"ok": True}

    @app.get("/api/ui/features")
    def ui_features():
        from .route_feedback import is_enabled
        return {"route_feedback": is_enabled()}

    @app.get("/api/agents")
    def agents(request: Request):
        scope = _owner_scope(_resolve_principal(request))
        return office.list_agents(owner_ids=scope)

    # ---------------- duyệt
    @app.get("/api/approvals")
    def approvals(request: Request, status: str | None = "pending"):
        scope = _owner_scope(_resolve_principal(request))
        return office.list_approvals(status or None, owner_ids=scope)

    @app.get("/api/approvals/{aid}")
    def approval(aid: int, request: Request):
        a = office.get_approval(aid)
        if not a:
            raise HTTPException(404, "không có approval")
        scope = _owner_scope(_resolve_principal(request))
        if scope is not None and office.get_task(a["task_id"], owner_ids=scope) is None:
            raise HTTPException(404, "không có approval")
        a["resolved_input"] = office.resolved_input(a)
        return a

    @app.post("/api/approvals/{aid}/decide")
    def decide(aid: int, body: DecisionIn, operator: str = Depends(require_operator)):
        try:
            a = office.decide_approval(aid, body.approve, body.note, body.edited_body, decided_by=operator)
        except KeyError:
            raise HTTPException(404, "không có approval")
        except ValueError as e:
            raise HTTPException(409, str(e))
        return a

    # ---------------- log: polling + SSE
    @app.get("/api/events")
    def events(request: Request, since_id: int = 0, task_id: int | None = None, limit: int = 500):
        scope = _owner_scope(_resolve_principal(request))
        return office.events(task_id=task_id, since_id=since_id, limit=min(limit, 2000), owner_ids=scope)

    @app.get("/api/events/stream")
    async def stream(request: Request, since_id: int = 0, task_id: int | None = None):
        scope = _owner_scope(_resolve_principal(request))
        async def gen():
            last = since_id
            while not await request.is_disconnected():
                rows = office.events(task_id=task_id, since_id=last, owner_ids=scope)
                for r in rows:
                    last = r["id"]
                    yield f"id: {r['id']}\ndata: {json.dumps(r, ensure_ascii=False)}\n\n"
                await asyncio.sleep(1.0)
        return StreamingResponse(gen(), media_type="text/event-stream")

    # ---------------- nội bộ: hook PreToolUse của Claude Code gọi vào
    @app.post("/api/internal/policy")
    def internal_policy(body: PolicyIn, x_ao_token: str = Header(default="")):
        tok = worker.tokens.get(body.task_id)
        if not tok or tok != x_ao_token:
            raise HTTPException(403, "token sai")
        g = office.policy_gate(body.task_id, body.tool_name, body.tool_input)
        return {"allow": g.allow, "level": g.level, "action": g.action, "reason": g.reason,
                "approval_id": g.approval_id}

    from .operator_api import install as _operator_install; _operator_install(app)  # [claude] operator login/audit + auth on every write route
    from .learn_api import build_router as _learn_router; app.include_router(_learn_router(office))  # [claude test3-d7] IoT platform + learning loop
    from .route_feedback import build_router as _route_fb_router; app.include_router(_route_fb_router(office, _task_or_404))
    from .accounts_admin import build_router as _accounts_admin_router; app.include_router(_accounts_admin_router(office))
    app.include_router(build_cli_users_router(_cli_user_store))

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/favicon.ico", status_code=204)
    def favicon():
        return Response(status_code=204)

    # ---------------- UI
    ui = ROOT / "ui"

    @app.get("/")
    def index():
        return FileResponse(ui / "index.html")

    app.mount("/ui", StaticFiles(directory=ui), name="ui")
    return app
