"""Shared concurrent OllamaPool streaming, parallel A/B generation, and RL feedback helpers."""
from __future__ import annotations

import asyncio
import contextlib
import copy
import time
from typing import Any, AsyncIterator, Callable

from .auto_rl import get_rl_dashboard, on_chat_feedback_rl
from .chat_store import Principal, link_feedback_rl_id, normalize_feedback_tag, record_message_feedback
from .db import DB
from .learn_lessons import is_safety_relaxing
from .ollama_pool import OllamaPool, PoolSlotBackend
from .safeguard import SafetyDecision, SafetyVerdict, _refusal_message, inspect_input
from .tiered_dispatch import (
    astream_tier1_direct,
    build_ab_candidate_specs,
    compute_tier1_token_budget,
    emit_trace_log,
    record_trace_layer,
)


def _needs_vision(attachments: list, remembered_sources: list[dict] | None) -> bool:
    if any(getattr(a, "image_b64", None) for a in attachments):
        return True
    return bool(remembered_sources and any(s.get("image_b64") for s in remembered_sources))


async def _acquire_with_waiter(
    pool: OllamaPool,
    *,
    need_vision: bool,
    exclude_names: tuple[str, ...] = (),
    timeout: float = 45.0,
) -> tuple[PoolSlotBackend | None, bool, int]:
    """Reserve a queue spot, acquire a GPU backend asynchronously, and release queue spot immediately."""
    accepted, pos = pool.reserve_waiter()
    if not accepted:
        return None, False, pos
    try:
        slot = await pool.acquire_async(
            need_vision=need_vision,
            exclude_names=exclude_names,
            timeout=timeout,
        )
        return slot, True, pos
    finally:
        pool.release_waiter()


async def stream_single_pooled(
    pool: OllamaPool,
    message: str,
    *,
    attachments: list = (),
    remembered_sources: list[dict] | None = None,
    history: list[dict] | None = None,
    decision=None,
    readonly_sandbox: bool = False,
    timeout: int = 120,
    max_output_tokens: int | None = None,
    style_instruction: str | None = None,
    arm: str = "balanced",
    temperature: float = 0.3,
    queue_timeout: float = 45.0,
    cancel_check: Callable[[], str | None] | None = None,
) -> AsyncIterator[dict]:
    """Acquire least-loaded Ollama slot without blocking threads, then stream safe Tier 1 output."""
    need_vision = _needs_vision(attachments, remembered_sources)
    immediate = pool.try_acquire_now(need_vision=need_vision)
    backend: PoolSlotBackend | None = immediate
    if backend is None:
        accepted, pos = pool.reserve_waiter()
        if not accepted:
            yield {
                "type": "done",
                "ok": False,
                "blocked": False,
                "tier": 1,
                "routing_tier": "direct",
                "ml_engine_used": False,
                "used_agent": False,
                "execution_source": getattr(decision, "execution_source", "fallback") if decision else "fallback",
                "mode": getattr(decision, "mode", "medium") if decision else "medium",
                "tools_invoked": [],
                "reply": "Hàng đợi xử lý AI công khai đang đầy. Vui lòng thử lại sau ít giây.",
                "error": "queue_full",
                "status": "error",
                "finish_reason": "queue_full",
                "can_continue": False,
            }
            return
        yield {"type": "queue", "position": pos, "pool": pool.status()}
        try:
            backend = await pool.acquire_async(need_vision=need_vision, timeout=queue_timeout)
        finally:
            pool.release_waiter()

    if backend is None:
        yield {
            "type": "done",
            "ok": False,
            "blocked": False,
            "tier": 1,
            "routing_tier": "direct",
            "ml_engine_used": False,
            "used_agent": False,
            "execution_source": getattr(decision, "execution_source", "fallback") if decision else "fallback",
            "mode": getattr(decision, "mode", "medium") if decision else "medium",
            "tools_invoked": [],
            "reply": "Hệ thống GPU đang quá tải tạm thời. Vui lòng thử lại sau ít giây.",
            "error": "queue_timeout",
            "status": "error",
            "finish_reason": "queue_timeout",
            "can_continue": False,
        }
        return

    failed = False
    t0 = time.monotonic()
    try:
        cancel_reason = cancel_check() if cancel_check else None
        if cancel_reason:
            yield {
                "type": "done",
                "ok": False,
                "blocked": False,
                "tier": 1,
                "routing_tier": "direct",
                "ml_engine_used": False,
                "used_agent": False,
                "execution_source": getattr(decision, "execution_source", "fallback") if decision else "fallback",
                "mode": getattr(decision, "mode", "medium") if decision else "medium",
                "tools_invoked": [],
                "reply": cancel_reason,
                "error": "cancelled_or_disabled",
                "status": "error",
                "finish_reason": "ai_disabled",
                "can_continue": False,
            }
            return

        budget = max_output_tokens or compute_tier1_token_budget(message, decision)
        final_res: dict | None = None
        async for ev in astream_tier1_direct(
            message,
            attachments=attachments,
            remembered_sources=remembered_sources,
            history=history,
            decision=decision,
            model_name=backend.model,
            readonly_sandbox=readonly_sandbox,
            timeout=timeout,
            max_output_tokens=budget,
            ollama_base_url=backend.url,
            temperature=temperature,
            style_instruction=style_instruction,
            arm=arm,
        ):
            if ev["type"] == "done":
                final_res = ev
                failed = (not ev.get("ok")) and (not ev.get("blocked"))
            yield ev
        if final_res is None:
            failed = True
    except Exception:
        failed = True
        raise
    finally:
        pool.release(backend, latency_ms=(time.monotonic() - t0) * 1000.0, failed=failed)


async def stream_ab_pooled(
    pool: OllamaPool,
    message: str,
    *,
    attachments: list = (),
    remembered_sources: list[dict] | None = None,
    history: list[dict] | None = None,
    decision=None,
    best_arm: str = "concise",
    style_hint: str = "",
    readonly_sandbox: bool = False,
    timeout: int = 120,
    max_output_tokens: int | None = None,
    queue_timeout: float = 45.0,
    cancel_check: Callable[[], str | None] | None = None,
) -> AsyncIterator[dict]:
    """Generate two distinct candidate replies (A & B) concurrently across available GPU slots."""
    specs = build_ab_candidate_specs(best_arm)
    need_vision = _needs_vision(attachments, remembered_sources)
    ev_queue: asyncio.Queue[dict] = asyncio.Queue()
    results: dict[str, dict] = {}
    first_backend_name: list[str] = []

    async def _run_candidate(idx: int, spec: dict) -> None:
        exclude: tuple[str, ...] = ()
        if idx == 1 and len(pool.backends) > 1 and first_backend_name:
            exclude = (first_backend_name[0],)
        backend = pool.try_acquire_now(need_vision=need_vision, exclude_names=exclude)
        if backend is None:
            backend, accepted, pos = await _acquire_with_waiter(
                pool,
                need_vision=need_vision,
                exclude_names=exclude,
                timeout=queue_timeout,
            )
            if not accepted or backend is None:
                results[spec["label"]] = {
                    "label": spec["label"],
                    "style": spec["style"],
                    "title": spec["title"],
                    "ok": False,
                    "blocked": False,
                    "reply": f"Không đủ slot GPU trống cho phương án {spec['label']}.",
                    "model": "",
                    "latency_ms": 0.0,
                }
                await ev_queue.put({"type": "ab_done", "candidate": spec["label"]})
                return
        if idx == 0:
            first_backend_name.append(backend.name)

        failed = False
        t0 = time.monotonic()
        try:
            cancel_reason = cancel_check() if cancel_check else None
            if cancel_reason:
                results[spec["label"]] = {
                    "label": spec["label"],
                    "style": spec["style"],
                    "title": spec["title"],
                    "ok": False,
                    "blocked": False,
                    "reply": cancel_reason,
                    "model": backend.model,
                    "latency_ms": 0.0,
                }
                await ev_queue.put({"type": "ab_done", "candidate": spec["label"]})
                return

            combined_style = spec["style_instruction"]
            if style_hint:
                combined_style = f"{combined_style} {style_hint}".strip()
            budget = max_output_tokens or compute_tier1_token_budget(message, decision)
            final_ev: dict | None = None
            async for ev in astream_tier1_direct(
                message,
                attachments=attachments,
                remembered_sources=remembered_sources,
                history=history,
                decision=decision,
                model_name=backend.model,
                readonly_sandbox=readonly_sandbox,
                timeout=timeout,
                max_output_tokens=budget,
                ollama_base_url=backend.url,
                temperature=spec["temperature"],
                style_instruction=combined_style,
                arm=spec["style"],
            ):
                if ev["type"] == "delta":
                    await ev_queue.put({
                        "type": "ab_delta",
                        "candidate": spec["label"],
                        "style": spec["style"],
                        "delta": ev["delta"],
                    })
                elif ev["type"] == "heartbeat":
                    await ev_queue.put({"type": "heartbeat"})
                elif ev["type"] == "done":
                    final_ev = ev
            res = final_ev or {"ok": False, "blocked": False, "reply": "Không nhận được phản hồi.", "model": backend.model}
            failed = (not res.get("ok")) and (not res.get("blocked"))
            results[spec["label"]] = {
                "usage": res.get("usage"),
                "label": spec["label"],
                "style": spec["style"],
                "title": spec["title"],
                "ok": bool(res.get("ok")),
                "blocked": bool(res.get("blocked")),
                "reply": str(res.get("reply") or ""),
                "model": str(res.get("model") or backend.model),
                "latency_ms": float(res.get("latency_ms") or 0.0),
                "vision_used": bool(res.get("vision_used")),
                "status": res.get("status", "completed"),
                "finish_reason": res.get("finish_reason", "stop"),
                "can_continue": bool(res.get("can_continue", False)),
            }
            await ev_queue.put({
                "type": "ab_candidate_done",
                "candidate": spec["label"],
                "style": spec["style"],
                "title": spec["title"],
                **results[spec["label"]],
            })
        except Exception as exc:
            failed = True
            results[spec["label"]] = {
                "label": spec["label"],
                "style": spec["style"],
                "title": spec["title"],
                "ok": False,
                "blocked": False,
                "reply": f"Lỗi khi tạo phương án {spec['label']}: {type(exc).__name__}",
                "model": backend.model,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }
            await ev_queue.put({"type": "ab_done", "candidate": spec["label"]})
        finally:
            pool.release(backend, latency_ms=(time.monotonic() - t0) * 1000.0, failed=failed)

    yield {"type": "ab_start", "candidates": [{"label": s["label"], "style": s["style"], "title": s["title"]} for s in specs]}
    tasks = [asyncio.create_task(_run_candidate(idx, spec)) for idx, spec in enumerate(specs)]
    try:
        finished = 0
        while finished < len(tasks):
            if all(t.done() for t in tasks) and ev_queue.empty():
                break
            try:
                ev = await asyncio.wait_for(ev_queue.get(), timeout=0.5)
                yield ev
                if ev["type"] in ("ab_done", "ab_candidate_done"):
                    finished += 1
            except asyncio.TimeoutError:
                continue
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await t

    ordered = [results.get(s["label"], {"label": s["label"], "style": s["style"], "ok": False, "blocked": False, "reply": ""}) for s in specs]
    any_blocked = any(c.get("blocked") for c in ordered)
    base_trace = copy.deepcopy(decision.trace) if (decision and getattr(decision, "trace", None)) else None
    if any_blocked:
        blocked_cand = next(c for c in ordered if c.get("blocked"))
        blocked_trace = record_trace_layer(
            base_trace,
            "direct",
            status="blocked_output",
            routing_tier="safeguard",
            detail={"ab_mode": True, "model": str(blocked_cand.get("model") or "")},
        )
        emit_trace_log(blocked_trace, channel="tier1_ab")
        yield {
            "type": "done",
            "ok": False,
            "blocked": True,
            "tier": 1,
            "routing_tier": "safeguard",
            "ml_engine_used": False,
            "used_agent": False,
            "execution_source": blocked_trace["execution_source"],
            "mode": blocked_trace["mode"],
            "tools_invoked": list(blocked_trace.get("tools_invoked") or []),
            "reply": blocked_cand.get("reply") or "Phản hồi bị chặn bởi Safeguard.",
            "ab_mode": True,
            "candidates": [],
            "status": "blocked",
            "finish_reason": "safeguard",
            "can_continue": False,
            "trace": blocked_trace,
        }
        return

    cand_rows = [
        {
            "label": c["label"],
            "usage": c.get("usage"),
            "ok": c.get("ok"),
            "style": c["style"],
            "title": c.get("title", f"Phương án {c['label']}"),
            "content": c["reply"],
            "model": c.get("model", ""),
            "latency_ms": float(c.get("latency_ms") or 0.0),
            "chosen": False,
        }
        for idx, c in enumerate(ordered)
    ]
    primary = next((c for c in ordered if c.get("ok") and c.get("reply")), ordered[0])
    total_ms = round(max((float(c.get("latency_ms") or 0.0) for c in ordered), default=0.0), 1)
    ab_trace = record_trace_layer(
        base_trace,
        "direct",
        status=primary.get("status", "completed"),
        routing_tier="direct",
        detail={
            "ab_mode": True,
            "model": str(primary.get("model") or ""),
            "vision_used": any(c.get("vision_used") for c in ordered),
            "latency_ms": total_ms,
        },
    )
    emit_trace_log(ab_trace, channel="tier1_ab")
    yield {
        "type": "done",
        "ok": any(c.get("ok") for c in ordered),
        "blocked": False,
        "tier": 1,
        "routing_tier": "direct",
        "ml_engine_used": False,
        "used_agent": False,
        "execution_source": ab_trace["execution_source"],
        "mode": ab_trace["mode"],
        "tools_invoked": list(ab_trace.get("tools_invoked") or []),
        "reply": str(primary.get("reply") or ""),
        "model": str(primary.get("model") or ""),
        "vision_used": any(c.get("vision_used") for c in ordered),
        "latency_ms": total_ms,
        "ab_mode": True,
        "candidates": cand_rows,
        "arm": str(primary.get("style") or "concise"),
        "status": primary.get("status", "completed"),
        "finish_reason": primary.get("finish_reason", "stop"),
        "can_continue": bool(primary.get("can_continue", False)),
        "trace": ab_trace,
    }


class FeedbackSafeguardError(PermissionError):
    """Raised when chat feedback correction text is blocked by pre-ingestion Safeguard."""

    def __init__(self, decision: SafetyDecision) -> None:
        self.decision = decision
        super().__init__(decision.user_message or decision.reason or "Feedback blocked by Safeguard.")


def apply_chat_feedback_and_rl(
    office,
    principal: Principal,
    *,
    chat_id: str,
    message_id: str,
    vote: str,
    reason: str = "",
    tag: str | None = None,
    drop_unsafe_reason: bool = False,
) -> dict[str, Any]:
    """Validate feedback, screen notes, persist the vote, and update Closed-Loop Auto-RL.

    By default an unsafe note rejects the whole feedback operation before any writes.
    The public demo may opt to keep the vote while dropping only the unsafe note.
    """
    clean_tag = normalize_feedback_tag(tag)
    raw_reason = str(reason or "")
    screened_reason = raw_reason
    if raw_reason.strip():
        guard = inspect_input(raw_reason, action_requested=False)
        if not guard.can_continue:
            if drop_unsafe_reason:
                screened_reason = ""
            else:
                raise FeedbackSafeguardError(guard)
        elif is_safety_relaxing(raw_reason):
            decision = SafetyDecision(
                verdict=SafetyVerdict.REFUSE,
                can_continue=False,
                category="security_bypass",
                reason="phát hiện phản hồi có nội dung nới lỏng quy tắc an toàn/phê duyệt",
                user_message=_refusal_message("security_bypass"),
            )
            if drop_unsafe_reason:
                screened_reason = ""
            else:
                raise FeedbackSafeguardError(decision)
    fb_res = record_message_feedback(
        office.db,
        principal.owner_id,
        chat_id,
        message_id,
        vote=vote,
        reason=screened_reason,
        tag=clean_tag,
    )
    rl_res = on_chat_feedback_rl(
        office,
        owner_id=principal.owner_id,
        owner_type=principal.owner_type,
        chat_id=chat_id,
        message_id=message_id,
        user_prompt=fb_res["user_prompt"],
        chosen_reply=fb_res["chosen_reply"],
        rejected_reply=fb_res["rejected_reply"],
        vote=fb_res["vote"],
        domain=fb_res["domain"],
        chosen_arm=fb_res["chosen_arm"],
        rejected_arm=fb_res["rejected_arm"],
        reason=fb_res["reason"],
    )
    link_feedback_rl_id(
        office.db,
        principal.owner_id,
        message_id,
        fb_res["vote_kind"],
        rl_res.get("learn_feedback_id"),
    )
    return {
        "ok": True,
        "chat_id": chat_id,
        "message_id": message_id,
        "vote": fb_res["vote"],
        "tag": fb_res["tag"],
        "trace_id": fb_res["trace_id"],
        "tier": fb_res["tier"],
        "routing_tier": fb_res["routing_tier"],
        "mode": fb_res["mode"],
        "model_id": fb_res["model_id"],
        "feedback": fb_res["feedback"],
        "chosen_reply": fb_res["chosen_reply"],
        **rl_res,
    }


def rl_status_summary(db: DB, pool: OllamaPool) -> dict[str, Any]:
    return {"pool": pool.status(), "rl": get_rl_dashboard(db)}
