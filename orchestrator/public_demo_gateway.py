"""Isolated public demo FastAPI app factory with visitor sessions, persistent memory, and bounded Tier 0/1 Ollama gateway."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import secrets
import shutil
import sys
import threading
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic, time
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from .attachments import parse_chat_attachments
from .auto_rl import active_style_hint, get_rl_dashboard
from .chat_runtime import apply_chat_feedback_and_rl, rl_status_summary, stream_ab_pooled, stream_single_pooled
from .chat_store import (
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
    prune_expired_chats,
    release_chat_inflight,
    rename_chat,
    resolve_auth_session,
    revoke_auth_session,
)
from .core import ROOT as CORE_ROOT, Office
from .iot_replay import DEMO_TRACE, replay_content
from .ollama_client import ollama_url
from .ollama_pool import OllamaPool
from .safeguard import SafetyVerdict
from .tiered_dispatch import classify_tier, compute_tier1_token_budget, emit_trace_log, execute_tier2_ml, record_trace_layer
from .worker import Worker

DEFAULT_TEMPLATES = {
    "research": ("So sánh hai tài liệu mẫu", "researcher"),
    "software": ("Rà soát checklist phần mềm mẫu", "software"),
    "learning": ("Lập dàn ý học từ tài liệu mẫu", "learning"),
    "failure": ("[fail] Thử luồng báo lỗi", "software"),
}

_SAMPLE_INTENT_PATTERNS = {
    "charger": ("phat lai du lieu tram sac mau", "phan tich du lieu tram sac mau", "du lieu tram sac mau"),
    "research": ("so sanh hai tai lieu mau", "nghien cuu tai lieu mau"),
    "software": ("ra soat checklist phan mem mau", "ra soat phan mem mau"),
    "learning": ("lap dan y hoc tu tai lieu mau", "lap dan y hoc tap"),
    "failure": ("thu luong bao loi", "thu loi"),
}


_FALLBACK_LOGIN_HTML = """<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Agent Office · Đăng nhập demo</title><link rel="stylesheet" href="/demo.css"><script src="/login.js" defer></script></head><body><main class="login-layout"><section class="login-art"><div class="brand"><span class="brand-mark" aria-hidden="true">AO</span> Agent Office</div><h1>Demo công khai</h1><p>Phiên riêng biệt với Safeguard, Tier 0/1/2 và hỗ trợ tệp/ảnh.</p></section><section class="login-form"><h2>Nhập mã truy cập</h2><form id="login-form"><label for="access-key">Mã truy cập</label><input id="access-key" type="password" autocomplete="off" required><button class="primary" type="submit">Vào demo</button></form><p id="login-error" role="alert"></p></section></main></body></html>"""
_FALLBACK_LOGIN_JS = """document.getElementById("login-form").addEventListener("submit", async e => {
  e.preventDefault();
  const key = document.getElementById("access-key").value;
  const err = document.getElementById("login-error");
  err.textContent = "";
  const resp = await fetch("/login", {method: "POST", headers: {"X-Demo-Action": "login"}, body: key});
  if (resp.ok) { location.replace("/"); return; }
  const data = await resp.json().catch(() => ({}));
  err.textContent = data.detail || "Đăng nhập thất bại.";
});"""


class _SlidingQuota:
    """Thread-safe dual-window (minute + day) limiter keyed by visitor owner_id and client IP."""

    def __init__(self, per_min: int, per_day: int):
        self.per_min = max(1, int(per_min))
        self.per_day = max(1, int(per_day))
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = {}

    def allow(self, key: str, now: float | None = None) -> tuple[bool, str | None]:
        ts = monotonic() if now is None else now
        with self._lock:
            dq = self._events.setdefault(key, deque())
            while dq and dq[0] <= ts - 86400:
                dq.popleft()
            day_count = len(dq)
            min_count = sum(1 for t in dq if t > ts - 60)
            if min_count >= self.per_min:
                return False, f"Vượt giới hạn {self.per_min} lượt AI/phút. Vui lòng thử lại sau một phút."
            if day_count >= self.per_day:
                return False, f"Đã đạt giới hạn {self.per_day} lượt AI/ngày cho phiên thử nghiệm."
            dq.append(ts)
            return True, None


def create_public_demo_app(
    *,
    demo_root: Path,
    access_digest: bytes,
    office: Office | None = None,
    session_cookie: str = "__Host-ao_demo",
    secure_cookie: bool = True,
    session_age: int = 8 * 3600,
    retention_seconds: int = 7 * 86400,
    max_visitor_min: int = 5,
    max_visitor_day: int = 50,
    max_ip_min: int = 15,
    max_ip_day: int = 150,
    max_queue_waiters: int = 16,
    demo_model: str | None = None,
    ollama_pool: OllamaPool | None = None,
    control_flags: dict[str, bool] | None = None,
    start_worker: bool = True,
) -> FastAPI:
    """Create the Cloudflare-facing sandboxed demo app with strict visitor isolation and real Tier 0/1 intelligence."""
    if len(access_digest) != 32:
        raise ValueError("Invalid demo access digest")
    if not secure_cookie and session_cookie.startswith("__Host-"):
        session_cookie = session_cookie.removeprefix("__Host-") or "ao_demo"
    root = Path(demo_root)
    office = office or Office(root=root, default_runner="mock")
    if not office.profiles and (CORE_ROOT / "agents").is_dir():
        office.load_agents(CORE_ROOT)
    for profile in office.profiles.values():
        profile["policy"] = {"free": ["write_workspace"], "deny": ["git_push", "read_secrets"]}
    worker = Worker(office, mock_delay=0.25)

    login_failures: deque[float] = deque()
    task_recent: deque[float] = deque()
    visitor_quota = _SlidingQuota(max_visitor_min, max_visitor_day)
    ip_quota = _SlidingQuota(max_ip_min, max_ip_day)
    chosen_demo_model = demo_model or os.environ.get("AO_DEMO_MODEL") or os.environ.get("AO_DIRECT_MODEL") or "qwen4-unsloth:35b-a3b-iq4xs"
    pool = ollama_pool or OllamaPool.from_env(
        ollama_url(),
        chosen_demo_model,
        max_queue_waiters=max(1, int(max_queue_waiters)),
    )

    @asynccontextmanager
    async def lifespan(_app):
        if start_worker:
            worker.start()
        try:
            yield
        finally:
            if start_worker:
                worker.stop()
                worker.join(timeout=5)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.office = office
    app.state.worker = worker
    app.state.ollama_pool = pool
    app.state.demo_flags = dict(control_flags or {})

    def _flag_enabled(env_name: str, state_key: str) -> bool:
        if bool(app.state.demo_flags.get(state_key)):
            return True
        return os.environ.get(env_name, "0").strip().lower() in ("1", "true", "yes", "on")

    def _parse_ip(raw: str) -> str | None:
        candidate = (raw or "").strip()
        if not candidate:
            return None
        try:
            return str(ipaddress.ip_address(candidate))
        except ValueError:
            return None

    def _client_ip(request: Request) -> str:
        peer = (request.client.host if request.client and request.client.host else "").strip()
        # Only trust forwarding headers from local tunnel/reverse-proxy loopback peers.
        if peer in ("127.0.0.1", "::1"):
            cf_ip = _parse_ip(request.headers.get("cf-connecting-ip") or "")
            if cf_ip:
                return cf_ip[:64]
            xff_first = (request.headers.get("x-forwarded-for") or "").split(",", 1)[0]
            xff_ip = _parse_ip(xff_first)
            if xff_ip:
                return xff_ip[:64]
        parsed_peer = _parse_ip(peer)
        return (parsed_peer or peer or "unknown")[:64]

    def _check_csrf(request: Request, expected_action: str | None = None) -> None:
        if expected_action and request.headers.get("x-demo-action") != expected_action:
            raise HTTPException(403, "Thiếu header xác nhận thao tác hợp lệ.")
        site = request.headers.get("sec-fetch-site")
        origin = request.headers.get("origin") or request.headers.get("referer")
        host = request.headers.get("host", "")
        if site == "cross-site" or (origin and host and urlparse(origin).netloc not in ("", host)):
            raise HTTPException(403, "Yêu cầu từ origin khác bị chặn (CSRF).")

    def _principal_from_cookie(request: Request) -> Principal | None:
        raw_token = request.cookies.get(session_cookie)
        p = resolve_auth_session(office.db, raw_token)
        if p and p.owner_type != "visitor":
            return None
        return p

    @app.middleware("http")
    async def auth_and_security_headers(request: Request, call_next):
        path = request.url.path
        public_paths = {"/login", "/login.js", "/demo.css", "/favicon.ico"}
        principal: Principal | None = None
        if path not in public_paths:
            principal = _principal_from_cookie(request)
            if principal is None:
                response = (
                    RedirectResponse("/login", status_code=303)
                    if path == "/"
                    else JSONResponse({"detail": "Vui lòng nhập key để vào demo."}, status_code=401)
                )
            elif path.startswith("/api/") and _flag_enabled("AO_DEMO_MAINTENANCE_MODE", "maintenance_mode"):
                response = JSONResponse(
                    {"detail": "Hệ thống demo đang tạm bảo trì bởi người vận hành. Vui lòng thử lại sau."},
                    status_code=503,
                )
            else:
                request.state.demo_principal = principal
                response = await call_next(request)
        else:
            response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; img-src 'self' blob:"
        )
        return response

    def _current_principal(request: Request) -> Principal:
        p = getattr(request.state, "demo_principal", None)
        if p is None:
            raise HTTPException(401, "Vui lòng nhập key để vào demo.")
        return p

    def _task_view(row: dict) -> dict:
        return {key: row[key] for key in ("id", "title", "status", "agent_id")}

    def _create_sample_task(template: str, owner_id: str, chat_id: str | None = None, msg_id: str | None = None) -> dict:
        now = monotonic()
        while task_recent and task_recent[0] <= now - 60:
            task_recent.popleft()
        if len(task_recent) >= 12:
            raise HTTPException(429, "Demo đang bận, thử lại sau một phút.")
        owner_rows = office.list_tasks(owner_ids=(owner_id,))
        if len(owner_rows) >= 30:
            raise HTTPException(429, "Phiên demo của bạn đã đạt giới hạn 30 tác vụ mẫu.")
        total_rows = office.db.one("SELECT COUNT(*) AS n FROM tasks")["n"]
        if total_rows >= 400:
            # Prune oldest visitor sample tasks beyond cap cleanly while leaving operator legacy untouched.
            stale = office.db.q(
                """SELECT id, workspace FROM tasks
                   WHERE owner_id IN (SELECT id FROM owners WHERE owner_type='visitor')
                   ORDER BY id ASC LIMIT 50"""
            )
            for s in stale:
                office.db.x("DELETE FROM events WHERE task_id=?", (s["id"],))
                office.db.x("DELETE FROM approvals WHERE task_id=?", (s["id"],))
                office.db.x("DELETE FROM tasks WHERE id=?", (s["id"],))
                if s.get("workspace"):
                    shutil.rmtree(s["workspace"], ignore_errors=True)
        title, agent = DEFAULT_TEMPLATES[template]
        chosen_agent = agent if agent in office.profiles else next(iter(office.profiles), "")
        if not chosen_agent:
            raise HTTPException(503, "Hệ thống demo chưa có hồ sơ agent khả dụng.")
        row = office.create_task(
            title=title,
            agent_id=chosen_agent,
            runner="mock",
            budget_usd=0,
            owner_id=owner_id,
            chat_id=chat_id,
            origin_message_id=msg_id,
        )
        task_recent.append(now)
        worker.wake()
        return _task_view(row)

    @app.get("/login")
    def login_page(request: Request):
        if _principal_from_cookie(request):
            return RedirectResponse("/", status_code=303)
        path = root / "public_login.html"
        return FileResponse(path) if path.is_file() else HTMLResponse(_FALLBACK_LOGIN_HTML)

    @app.get("/login.js")
    def login_script():
        path = root / "public_login.js"
        return FileResponse(path, media_type="text/javascript") if path.is_file() else Response(_FALLBACK_LOGIN_JS, media_type="text/javascript")

    @app.post("/login")
    async def login(request: Request):
        _check_csrf(request, "login")
        now = monotonic()
        while login_failures and login_failures[0] <= now - 60:
            login_failures.popleft()
        if len(login_failures) >= 30:
            raise HTTPException(429, "Đã thử quá nhiều lần. Vui lòng thử lại sau một phút.")
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 256:
                raise HTTPException(413)
            body.extend(chunk)
        import hmac as _hmac
        if not _hmac.compare_digest(hashlib.sha256(body).digest(), access_digest):
            login_failures.append(now)
            raise HTTPException(401, "Key chưa đúng. Vui lòng kiểm tra và nhập lại.")
        prune_expired_chats(office.db, max_age_seconds=retention_seconds)
        raw_token, _principal = mint_auth_session(office.db, owner_type="visitor", ttl_seconds=session_age)
        response = JSONResponse({"ok": True})
        response.set_cookie(
            session_cookie,
            raw_token,
            max_age=session_age,
            secure=secure_cookie,
            httponly=True,
            samesite="strict",
            path="/",
        )
        return response

    @app.post("/logout")
    def logout(request: Request):
        _check_csrf(request, "logout")
        revoke_auth_session(office.db, request.cookies.get(session_cookie))
        response = JSONResponse({"ok": True})
        response.delete_cookie(session_cookie, secure=secure_cookie, httponly=True, samesite="strict", path="/")
        return response

    @app.get("/")
    def page():
        return FileResponse(root / "public_demo.html")

    @app.get("/demo.js")
    def script():
        return FileResponse(root / "public_demo.js", media_type="text/javascript")

    @app.get("/demo.css")
    def styles():
        return FileResponse(root / "public_demo.css", media_type="text/css")

    @app.get("/favicon.ico", status_code=204)
    def favicon():
        return None

    @app.get("/api/demo/chats")
    def demo_list_chats(request: Request):
        p = _current_principal(request)
        prune_expired_chats(office.db, max_age_seconds=retention_seconds)
        return {"chats": list_chats(office.db, p.owner_id)}

    @app.post("/api/demo/chats", status_code=201)
    async def demo_create_chat(request: Request):
        _check_csrf(request, "chats")
        p = _current_principal(request)
        title = "Cuộc trò chuyện mới"
        raw = await request.body()
        if raw:
            try:
                data = json.loads(raw)
                if isinstance(data, dict) and isinstance(data.get("title"), str) and data["title"].strip():
                    title = data["title"].strip()[:80]
            except ValueError:
                raise HTTPException(400, "Dữ liệu không hợp lệ.") from None
        return create_chat(office.db, p.owner_id, title=title, owner_type="visitor")

    @app.get("/api/demo/chats/{chat_id}")
    def demo_get_chat(chat_id: str, request: Request):
        p = _current_principal(request)
        chat = get_chat(office.db, p.owner_id, chat_id)
        if not chat:
            raise HTTPException(404, "Không tìm thấy cuộc trò chuyện.")
        return chat

    @app.patch("/api/demo/chats/{chat_id}")
    async def demo_rename_chat(chat_id: str, request: Request):
        _check_csrf(request, "chats")
        p = _current_principal(request)
        try:
            data = json.loads(await request.body())
            title = data["title"] if isinstance(data, dict) else ""
        except (ValueError, KeyError):
            raise HTTPException(400, "Tên mới không hợp lệ.") from None
        try:
            chat = rename_chat(office.db, p.owner_id, chat_id, str(title))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not chat:
            raise HTTPException(404, "Không tìm thấy cuộc trò chuyện.")
        return chat

    @app.delete("/api/demo/chats/{chat_id}")
    def demo_delete_chat(chat_id: str, request: Request):
        _check_csrf(request, "chats")
        p = _current_principal(request)
        if not delete_chat(office.db, p.owner_id, chat_id):
            raise HTTPException(404, "Không tìm thấy cuộc trò chuyện.")
        return {"ok": True, "deleted": chat_id}

    @app.get("/api/demo/tasks")
    def demo_tasks(request: Request):
        p = _current_principal(request)
        return [_task_view(row) for row in office.list_tasks(owner_ids=(p.owner_id,))[:15]]

    @app.get("/api/demo/tasks/{task_id}")
    def demo_task_detail(task_id: int, request: Request):
        p = _current_principal(request)
        row = office.get_task(task_id, owner_ids=(p.owner_id,))
        if row is None:
            raise HTTPException(404)
        result = office.workspaces / f"task-{task_id}" / "RESULT.md"
        return {
            **_task_view(row),
            "events": [
                event["message"].replace(str(root), "[demo]").replace(sys.executable, "python")
                for event in office.events(task_id=task_id, owner_ids=(p.owner_id,))
            ],
            "result": result.read_text(encoding="utf-8") if row["status"] == "done" and result.is_file() else None,
        }

    @app.post("/api/demo/run/{template}", status_code=201)
    async def demo_run(template: str, request: Request):
        _check_csrf(request, "run")
        if template not in DEFAULT_TEMPLATES:
            raise HTTPException(404)
        p = _current_principal(request)
        return _create_sample_task(template, p.owner_id)

    @app.get("/api/demo/charger-replay")
    def demo_charger_replay():
        report = replay_content(DEMO_TRACE.read_bytes())
        return {"synthetic": True, **report}

    @app.get("/api/demo/rl-status")
    def demo_rl_status(request: Request):
        _current_principal(request)
        return rl_status_summary(office.db, pool)

    @app.post("/api/demo/chat/feedback")
    async def demo_chat_feedback(request: Request):
        _check_csrf(request, "chat")
        p = _current_principal(request)
        try:
            data = json.loads(await request.body())
        except (ValueError, UnicodeError):
            raise HTTPException(400, "Dữ liệu đánh giá không hợp lệ.") from None
        if not isinstance(data, dict):
            raise HTTPException(400, "Dữ liệu đánh giá không hợp lệ.")
        chat_id = str(data.get("chat_id") or "").strip()
        message_id = str(data.get("message_id") or "").strip()
        vote = str(data.get("vote") or "").strip()
        reason = str(data.get("reason") or "")
        if not chat_id or not message_id or not vote:
            raise HTTPException(400, "Thiếu chat_id, message_id hoặc vote.")
        try:
            return apply_chat_feedback_and_rl(
                office,
                p,
                chat_id=chat_id,
                message_id=message_id,
                vote=vote,
                reason=reason,
                drop_unsafe_reason=True,
            )
        except MessageNotFoundError:
            raise HTTPException(404, "Không tìm thấy câu trả lời trong phiên của bạn.") from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    async def _handle_demo_chat(request: Request, *, stream: bool = False):
        _check_csrf(request, "chat")
        p = _current_principal(request)
        max_body = 10 * 1024 * 1024  # 10 MB HTTP envelope for up to 3 encoded attachments
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > max_body:
                raise HTTPException(413, "Tệp đính kèm vượt quá giới hạn 10 MB.")
            body.extend(chunk)
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeError, RecursionError):
            raise HTTPException(400, "Tin nhắn không hợp lệ.") from None
        if not isinstance(payload, dict) or not isinstance(payload.get("message"), str):
            raise HTTPException(400, "Tin nhắn không hợp lệ.")
        message = payload["message"].strip()
        if len(message) > 2000:
            raise HTTPException(400, "Tin nhắn tối đa 2.000 ký tự.")
        chat_id = (str(payload.get("chat_id") or "")).strip() or None
        client_msg_id = (str(payload.get("client_message_id") or "")).strip()[:120] or None
        ab_mode = bool(payload.get("ab_mode", False))
        mode = str(payload.get("mode") or "medium")
        raw_attachments = payload.get("attachments", [])
        if raw_attachments and _flag_enabled("AO_DEMO_DISABLE_UPLOADS", "disable_uploads"):
            raise HTTPException(503, "Tính năng nhận tệp/ảnh mới đang tạm tắt trên demo công khai.")

        atts = await run_in_threadpool(
            parse_chat_attachments,
            raw_attachments,
            max_files=3,
            max_upload_bytes=3 * 1024 * 1024,
            max_pdf_pages=20,
            max_images=3,
        )
        summaries = [a.public_summary() for a in atts]
        if not message and not atts:
            raise HTTPException(400, "Vui lòng nhập tin nhắn hoặc đính kèm tệp/ảnh.")

        created_chat = False
        if chat_id is None:
            chat_id = create_chat(office.db, p.owner_id, owner_type="visitor")["id"]
            created_chat = True

        if not acquire_chat_inflight(chat_id):
            raise HTTPException(409, "Cuộc trò chuyện này đang xử lý yêu cầu trước đó.")
        handed_off = False
        try:
            try:
                turn_meta = begin_chat_turn(
                    office.db,
                    p.owner_id,
                    chat_id,
                    message=message,
                    attachments=atts,
                    client_message_id=client_msg_id,
                )
            except KeyError:
                raise HTTPException(404, "Không tìm thấy cuộc trò chuyện.") from None
            if turn_meta.get("duplicate"):
                dup = {**turn_meta["response"], "chat_created": created_chat}
                if stream:
                    async def _dup_sse():
                        yield f"data: {json.dumps({'type': 'meta', 'tier': dup.get('tier', 0), 'blocked': bool(dup.get('blocked')), 'chat_id': chat_id}, ensure_ascii=False)}\n\n"
                        if dup.get("reply"):
                            yield f"data: {json.dumps({'type': 'delta', 'delta': dup['reply']}, ensure_ascii=False)}\n\n"
                        yield f"data: {json.dumps({'type': 'done', **dup}, ensure_ascii=False)}\n\n"
                    return StreamingResponse(_dup_sse(), media_type="text/event-stream",
                                             headers={"Cache-Control": "no-store, no-cache", "X-Accel-Buffering": "no"})
                return dup

            ctx = build_conversation_context(
                office.db,
                p.owner_id,
                chat_id,
                exclude_message_id=turn_meta["user_message_id"],
                exclude_source_ids=tuple(turn_meta["new_source_ids"]),
            )
            decision = classify_tier(
                message,
                attachments=atts,
                remembered_sources=ctx["remembered_sources"],
                history_user_turns=ctx["recent_user_turns"],
                allow_tier3=False,
                mode=mode,
            )

            def _save_and_build(reply_text: str, *, kind: str, tier: int, blocked: bool,
                                task_row: dict | None = None, reason: str = "",
                                extra: dict | None = None, img_ids: tuple[str, ...] = (),
                                candidates: list[dict] | None = None) -> dict:
                tid = task_row["id"] if task_row else None
                cand_copies = [dict(c) for c in (candidates or [])]
                extra_fields = dict(extra or {})
                trace_obj = extra_fields.get("trace") or decision.trace or {}
                routing_tier = str(
                    extra_fields.get("routing_tier")
                    or trace_obj.get("routing_tier")
                    or ("safeguard" if blocked else ("agent" if task_row else ("ml_engine" if tier == 2 else "direct")))
                )
                exec_source = str(extra_fields.get("execution_source") or trace_obj.get("execution_source") or decision.execution_source)
                eff_mode = str(extra_fields.get("mode") or trace_obj.get("mode") or decision.mode)
                tools_invoked = list(extra_fields.get("tools_invoked") or trace_obj.get("tools_invoked") or [])
                ml_engine_used = bool(extra_fields.get("ml_engine_used", tier == 2 and routing_tier == "ml_engine"))
                asst_id = finish_chat_turn(
                    office.db,
                    p.owner_id,
                    chat_id,
                    content=reply_text,
                    tier=tier,
                    used_agent=bool(task_row),
                    blocked=blocked,
                    disposition=kind,
                    reason=reason,
                    task_id=tid,
                    meta={
                        "attachments": summaries,
                        "domain": decision.domain,
                        "routing_tier": routing_tier,
                        "execution_source": exec_source,
                        "mode": eff_mode,
                        "tools_invoked": tools_invoked,
                        "ml_engine_used": ml_engine_used,
                        **extra_fields,
                    },
                    user_message_id=turn_meta["user_message_id"],
                    summary_update=ctx.get("summary") or None,
                    image_source_ids=img_ids,
                    candidates=cand_copies or None,
                )
                title_row = office.db.one("SELECT title FROM chat_sessions WHERE id=? AND owner_id=?", (chat_id, p.owner_id))
                return {
                    "ok": extra_fields.get("ok", not blocked),
                    "kind": kind,
                    "blocked": blocked,
                    "tier": tier,
                    "routing_tier": routing_tier,
                    "execution_source": exec_source,
                    "mode": eff_mode,
                    "tools_invoked": tools_invoked,
                    "ml_engine_used": ml_engine_used,
                    "used_agent": bool(task_row),
                    "message_id": asst_id,
                    "reply": reply_text,
                    "reason": reason,
                    "chat_id": chat_id,
                    "chat_title": (title_row or {}).get("title") or "Cuộc trò chuyện mới",
                    "chat_created": created_chat,
                    "status": extra_fields.get("status", "blocked" if blocked else "completed"),
                    "finish_reason": extra_fields.get("finish_reason", "safeguard" if blocked else "stop"),
                    "can_continue": bool(extra_fields.get("can_continue", False)),
                    "candidates": cand_copies,
                    "feedback": {"thumb": None, "ab_choice": None, "reason": ""},
                    "rl": get_rl_dashboard(office.db),
                    "attachments": summaries,
                    "remembered_sources": [
                        {"id": s["id"], "name": s["name"], "kind": s["kind"], "lines": s["lines"]}
                        for s in ctx["remembered_sources"]
                    ],
                    **({"task": task_row} if task_row else {}),
                    **extra_fields,
                }

            immediate: dict | None = None
            if not decision.safety.can_continue:
                immediate = _save_and_build(
                    decision.tier0_reply, kind="blocked", tier=0, blocked=True, reason=decision.reason,
                    extra={"ml_classifier": decision.ml_result, "trace": decision.trace},
                )
            else:
                from .safeguard import normalize_for_safety
                folded = normalize_for_safety(message)
                if not atts and decision.safety.verdict == SafetyVerdict.ALLOW:
                    for tmpl_key, phrases in _SAMPLE_INTENT_PATTERNS.items():
                        if any(ph in folded for ph in phrases):
                            if tmpl_key == "charger":
                                immediate = _save_and_build(
                                    "Đã phân tích dữ liệu telemetry trạm sạc mẫu.",
                                    kind="charger", tier=0, blocked=False, reason="Phát lại telemetry mẫu",
                                    extra={"ml_classifier": decision.ml_result, "trace": decision.trace},
                                )
                            else:
                                task_row = _create_sample_task(tmpl_key, p.owner_id, chat_id, turn_meta["user_message_id"])
                                agent_trace = record_trace_layer(
                                    decision.trace, "agent", status="queued", routing_tier="agent",
                                    detail={"agent_id": task_row.get("agent_id"), "runner": "mock", "task_id": task_row["id"]},
                                )
                                emit_trace_log(agent_trace, channel="demo_chat")
                                immediate = _save_and_build(
                                    f"Đã tạo tác vụ mô phỏng #{task_row['id']} ({DEFAULT_TEMPLATES[tmpl_key][0]}).",
                                    kind=tmpl_key, tier=3, blocked=False, task_row=task_row,
                                    reason="Chạy tác vụ mô phỏng mẫu cô lập",
                                    extra={"routing_tier": "agent", "ml_classifier": decision.ml_result, "trace": agent_trace},
                                )
                            break
                if immediate is None and decision.tier == 0:
                    immediate = _save_and_build(
                        decision.tier0_reply, kind="reply", tier=0, blocked=False, reason=decision.reason,
                        extra={"routing_tier": "direct", "ml_classifier": decision.ml_result, "trace": decision.trace},
                    )
                if immediate is None and decision.tier == 2:
                    ml_res = execute_tier2_ml(
                        message,
                        decision=decision,
                        attachments=atts,
                        remembered_sources=ctx["remembered_sources"],
                        explain_with_llm=False,
                        mode=mode,
                    )
                    immediate = _save_and_build(
                        str(ml_res.get("reply") or ""),
                        kind="ml_engine",
                        tier=2,
                        blocked=False,
                        reason=decision.reason,
                        extra={
                            "ok": bool(ml_res.get("ok")),
                            "routing_tier": "ml_engine",
                            "ml_engine_used": True,
                            "ml_engine": ml_res.get("ml_engine"),
                            "tools_invoked": list(ml_res.get("tools_invoked") or []),
                            "latency_ms": ml_res.get("latency_ms"),
                            "ml_classifier": decision.ml_result,
                            "trace": ml_res.get("trace") or decision.trace,
                        },
                    )

            if immediate is not None:
                if stream:
                    async def _imm_sse():
                        yield f"data: {json.dumps({'type': 'meta', 'tier': immediate['tier'], 'routing_tier': immediate.get('routing_tier', 'direct'), 'execution_source': immediate.get('execution_source', 'fallback'), 'mode': immediate.get('mode', 'medium'), 'tools_invoked': immediate.get('tools_invoked', []), 'ml_engine_used': bool(immediate.get('ml_engine_used')), 'used_agent': bool(immediate.get('used_agent')), 'blocked': immediate['blocked'], 'chat_id': chat_id, 'kind': immediate['kind'], 'trace': immediate.get('trace')}, ensure_ascii=False)}\n\n"
                        if immediate.get("reply"):
                            yield f"data: {json.dumps({'type': 'delta', 'delta': immediate['reply']}, ensure_ascii=False)}\n\n"
                        yield f"data: {json.dumps({'type': 'done', **immediate}, ensure_ascii=False)}\n\n"
                    return StreamingResponse(_imm_sse(), media_type="text/event-stream",
                                             headers={"Cache-Control": "no-store, no-cache", "X-Accel-Buffering": "no"})
                return immediate

            # Enforce AI kill-switch AND dual visitor + IP quota right before invoking Tier 1 local LLM.
            if _flag_enabled("AO_DEMO_DISABLE_AI", "disable_ai"):
                raise HTTPException(
                    503,
                    "Chức năng suy luận AI (Tier 1) đang tạm tắt bởi người vận hành; Tier 0 và lịch sử hội thoại vẫn hoạt động.",
                )
            ok_v, err_v = visitor_quota.allow(p.owner_id)
            if not ok_v:
                raise HTTPException(429, err_v)
            ok_ip, err_ip = ip_quota.allow(_client_ip(request))
            if not ok_ip:
                raise HTTPException(429, err_ip)

            token_budget = compute_tier1_token_budget(message, decision)
            chosen_arm, style_hint = active_style_hint(
                office.db,
                domain=decision.domain,
                owner_id=p.owner_id,
                prompt_text=message,
                has_attachments=bool(atts),
                routing_tier=decision.tier,
            )

            def _kill_reason() -> str | None:
                if _flag_enabled("AO_DEMO_DISABLE_AI", "disable_ai") or _flag_enabled("AO_DEMO_MAINTENANCE_MODE", "maintenance_mode"):
                    return "Chức năng suy luận AI (Tier 1) vừa được người vận hành tạm tắt."
                return None

            def _iter_pooled():
                if ab_mode:
                    return stream_ab_pooled(
                        pool,
                        message,
                        attachments=atts,
                        remembered_sources=ctx["remembered_sources"],
                        history=ctx["history"],
                        decision=decision,
                        best_arm=chosen_arm,
                        style_hint=style_hint,
                        readonly_sandbox=True,
                        timeout=120,
                        max_output_tokens=token_budget,
                        queue_timeout=45.0,
                        cancel_check=_kill_reason,
                    )
                return stream_single_pooled(
                    pool,
                    message,
                    attachments=atts,
                    remembered_sources=ctx["remembered_sources"],
                    history=ctx["history"],
                    decision=decision,
                    readonly_sandbox=True,
                    timeout=120,
                    max_output_tokens=token_budget,
                    style_instruction=style_hint,
                    arm=chosen_arm,
                    queue_timeout=45.0,
                    cancel_check=_kill_reason,
                )

            if stream:
                handed_off = True

                async def _demo_tier1_sse():
                    try:
                        yield f"data: {json.dumps({'type': 'meta', 'tier': 1, 'routing_tier': 'direct', 'execution_source': decision.execution_source, 'mode': decision.mode, 'tools_invoked': [], 'ml_engine_used': False, 'used_agent': False, 'blocked': False, 'chat_id': chat_id, 'ab_mode': ab_mode, 'pool': pool.status(), 'trace': decision.trace}, ensure_ascii=False)}\n\n"
                        final_res: dict | None = None
                        async for ev in _iter_pooled():
                            etype = ev["type"]
                            if etype in ("delta", "queue", "ab_start", "ab_delta", "ab_candidate_done", "ab_done"):
                                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                            elif etype == "heartbeat":
                                yield ": heartbeat\n\n"
                            elif etype == "done":
                                final_res = {k: v for k, v in ev.items() if k != "type"}
                        res = final_res or {"ok": False, "blocked": False, "reply": "Không nhận được phản hồi.", "status": "error", "finish_reason": "empty", "can_continue": False}
                        img_ids: tuple[str, ...] = ()
                        if res.get("vision_used"):
                            img_ids = tuple(sid for a, sid in zip(atts, turn_meta["new_source_ids"]) if a.kind == "image")
                        kind = "blocked" if res.get("blocked") else ("model_error" if not res.get("ok") else "reply")
                        saved = _save_and_build(
                            str(res.get("reply") or ""),
                            kind=kind,
                            tier=1,
                            blocked=bool(res.get("blocked")),
                            reason=decision.reason,
                            extra={
                                "model": res.get("model"),
                                "vision_used": bool(res.get("vision_used")),
                                "latency_ms": res.get("latency_ms"),
                                "model_ok": bool(res.get("ok")),
                                "ab_mode": bool(res.get("ab_mode", False)),
                                "arm": res.get("arm", chosen_arm),
                                "status": res.get("status", "completed"),
                                "finish_reason": res.get("finish_reason", "stop"),
                                "can_continue": bool(res.get("can_continue", False)),
                                "ml_classifier": decision.ml_result,
                                "trace": res.get("trace") or decision.trace,
                            },
                            img_ids=img_ids,
                            candidates=res.get("candidates") or None,
                        )
                        yield f"data: {json.dumps({'type': 'done', **saved}, ensure_ascii=False)}\n\n"
                    finally:
                        release_chat_inflight(chat_id)

                return StreamingResponse(_demo_tier1_sse(), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-store, no-cache", "X-Accel-Buffering": "no"})

            final_sync: dict | None = None
            async for ev in _iter_pooled():
                if ev["type"] == "done":
                    final_sync = {k: v for k, v in ev.items() if k != "type"}
            res = final_sync or {"ok": False, "blocked": False, "reply": "Không nhận được phản hồi.", "status": "error", "finish_reason": "empty"}
            if res.get("finish_reason") == "queue_full":
                raise HTTPException(429, res.get("reply") or "Hàng đợi xử lý AI công khai đang đầy.")
            if res.get("finish_reason") == "queue_timeout":
                raise HTTPException(429, res.get("reply") or "Model đang bận xử lý yêu cầu khác.")
            if res.get("finish_reason") == "ai_disabled":
                raise HTTPException(503, res.get("reply") or "Chức năng AI đang tạm tắt.")
            img_ids: tuple[str, ...] = ()
            if res.get("vision_used"):
                img_ids = tuple(sid for a, sid in zip(atts, turn_meta["new_source_ids"]) if a.kind == "image")
            kind = "blocked" if res.get("blocked") else ("model_error" if not res.get("ok") else "reply")
            return _save_and_build(
                str(res.get("reply") or ""),
                kind=kind,
                tier=1,
                blocked=bool(res.get("blocked")),
                reason=decision.reason,
                extra={
                    "model": res.get("model"),
                    "vision_used": bool(res.get("vision_used")),
                    "latency_ms": res.get("latency_ms"),
                    "model_ok": bool(res.get("ok")),
                    "ab_mode": bool(res.get("ab_mode", False)),
                    "arm": res.get("arm", chosen_arm),
                    "status": res.get("status", "completed"),
                    "finish_reason": res.get("finish_reason", "stop"),
                    "can_continue": bool(res.get("can_continue", False)),
                    "ml_classifier": decision.ml_result,
                    "trace": res.get("trace") or decision.trace,
                },
                img_ids=img_ids,
                candidates=res.get("candidates") or None,
            )
        finally:
            if not handed_off:
                release_chat_inflight(chat_id)

    @app.post("/api/demo/chat")
    async def demo_chat(request: Request):
        return await _handle_demo_chat(request, stream=False)

    @app.post("/api/demo/chat/stream")
    async def demo_chat_stream(request: Request):
        return await _handle_demo_chat(request, stream=True)

    return app
