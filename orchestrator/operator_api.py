"""Operator login router, Cloudflare public gate, account info endpoint, and write guard.

GET  /operator/login        Vietnamese mobile-friendly login form (username + password/token)
POST /api/operator/login    {"username","password"} or legacy {"token"} -> sets `ao_operator` cookie
POST /api/operator/logout   clears operator & session cookies
GET  /api/operator/me       current operator identity + display_name/niche/is_admin/expert_agents (never tokens/hashes)
GET  /api/audit             append-only approval audit log + hash-chain verification (operator only)

When ``AO_PUBLIC_GATE=1`` and a request arrives with Cloudflare headers (``cf-ray`` or ``cf-connecting-ip``),
:class:`PublicGateMiddleware` requires a valid operator credential on every route except the login/logout/health
allowlist, redirecting HTML requests to ``/operator/login?next=<path>`` and returning 401 JSON for API requests.
Requests without Cloudflare headers keep the exact local/internal behavior.

``install(app)`` includes this router, ``OperatorWriteGuard``, and ``PublicGateMiddleware``.
"""
from __future__ import annotations

import hmac
import json
import os
import threading
from collections import deque
from time import monotonic
from urllib.parse import urlencode, urlparse

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from . import accounts, safety
from .operator_auth import COOKIE, HEADER, OperatorId, identify, operator_from_request, require_operator

WRITE_EXEMPT = {"/api/internal/policy", "/api/operator/login", "/api/operator/logout"}
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
_TRUE_VALS = {"1", "true", "on", "yes"}
_LOGIN_WINDOW_S = 300.0
_LOGIN_MAX_FAILS = 10
_PUBLIC_ALLOWLIST: dict[str, set[str]] = {
    "/operator/login": {"GET", "HEAD"},
    "/api/operator/login": {"POST"},
    "/api/operator/logout": {"POST"},
    "/favicon.ico": {"GET", "HEAD"},
    "/healthz": {"GET", "HEAD"},
}

_LOGIN_HTML_TEMPLATE = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Đăng nhập · Agent Office</title>
<style>
:root{--ink:#1B2A41;--paper:#F6F7F4;--sheet:#FFFFFF;--text:#18202B;--muted:#5B6573;--rule:#E2E5E0;--rule-strong:#C9CEC6;--run:#1F8A7A;--fail:#B8473A;--fail-soft:#F6E2DE}
@media (prefers-color-scheme:dark){:root{--ink:#0F1826;--paper:#141A22;--sheet:#1B222C;--text:#E6EAEF;--muted:#9AA6B4;--rule:#2A333F;--rule-strong:#3A4553;--run:#3FB8A4;--fail:#E07A6D;--fail-soft:#3A221F}}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:grid;place-items:center;padding:20px;background:var(--paper);color:var(--text);font:15px/1.5 system-ui,-apple-system,sans-serif}
.card{width:100%;max-width:26rem;background:var(--sheet);border:1px solid var(--rule);border-radius:14px;padding:26px 24px;box-shadow:0 8px 28px rgba(15,24,38,.06)}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:17px;margin-bottom:6px}
h1{font-size:21px;margin:0 0 6px;line-height:1.25}
.sub{color:var(--muted);font-size:13.5px;margin:0 0 18px}
label{display:block;font-size:13.5px;font-weight:600;margin:12px 0 5px}
input{width:100%;font:inherit;padding:10px 12px;border:1px solid var(--rule-strong);border-radius:8px;background:var(--paper);color:var(--text)}
input:focus{outline:2px solid var(--run);outline-offset:1px}
button{width:100%;margin-top:16px;padding:11px 14px;border:0;border-radius:8px;background:var(--ink);color:#fff;font:inherit;font-weight:600;cursor:pointer}
@media (prefers-color-scheme:dark){button{background:var(--run);color:#06201b}}
button:disabled{opacity:.6;cursor:wait}
.msg{margin:12px 0 0;font-size:13.5px;min-height:1.2em}
.msg.err{color:var(--fail);background:var(--fail-soft);padding:8px 10px;border-radius:8px}
.msg.ok{color:var(--run);font-weight:600}
.hint{margin:14px 0 0;font-size:12.5px;color:var(--muted);line-height:1.45}
</style></head>
<body>
<main class="card">
  <div class="brand">
    <svg width="24" height="24" viewBox="0 0 26 26" aria-hidden="true"><rect x="1" y="5" width="24" height="4" rx="2" fill="#3FB8A4"/><rect x="1" y="11" width="15" height="4" rx="2" fill="#C8D1DE"/><rect x="6" y="17" width="19" height="4" rx="2" fill="#C8D1DE"/><rect x="17" y="10" width="6" height="6" rx="1" transform="rotate(45 20 13)" fill="#D9930D"/></svg>
    Agent Office
  </div>
  <h1>Đăng nhập người vận hành</h1>
  <p class="sub">Dùng tài khoản và mật khẩu (key người vận hành) được cấp để truy cập hệ thống.</p>
  <form id="loginForm">
    <label for="u">Tài khoản</label>
    <input id="u" name="username" type="text" autocomplete="username" placeholder="Ví dụ: iot, uav, code, research" autofocus>
    <label for="p">Mật khẩu</label>
    <input id="p" name="password" type="password" autocomplete="current-password" placeholder="Nhập mật khẩu / key" required>
    <button id="b" type="submit">Đăng nhập</button>
    <p id="m" class="msg" role="alert"></p>
  </form>
  <p class="hint">Phiên đăng nhập được lưu bằng cookie HttpOnly. Nếu dùng token dùng chung nội bộ, có thể để trống ô Tài khoản.</p>
</main>
<script>
const NEXT_PATH = __NEXT_JSON__;
function safeNext(p){
  if(typeof p!=="string"||!p.startsWith("/")||p.startsWith("//")||p.includes("\\\\"))return "/";
  return p;
}
document.getElementById("loginForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("b");
  const msg = document.getElementById("m");
  const u = document.getElementById("u").value.trim();
  const p = document.getElementById("p").value;
  msg.className = "msg";
  msg.textContent = "";
  btn.disabled = true;
  try {
    const payload = u ? {username: u, password: p, next: NEXT_PATH} : {token: p, next: NEXT_PATH};
    const r = await fetch("/api/operator/login", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)
    });
    const data = await r.json().catch(() => ({}));
    if (r.ok) {
      msg.className = "msg ok";
      msg.textContent = "Đăng nhập thành công. Đang chuyển hướng...";
      location.assign(safeNext(data.next || NEXT_PATH));
      return;
    }
    msg.className = "msg err";
    msg.textContent = data.detail || "Tài khoản hoặc mật khẩu không đúng.";
  } catch (_) {
    msg.className = "msg err";
    msg.textContent = "Không kết nối được tới máy chủ.";
  } finally {
    btn.disabled = false;
  }
});
</script></body></html>"""


def public_gate_enabled() -> bool:
    return os.environ.get("AO_PUBLIC_GATE", "0").strip().lower() in _TRUE_VALS


def _has_cloudflare_headers(headers) -> bool:
    return bool((headers.get("cf-ray") or "").strip() or (headers.get("cf-connecting-ip") or "").strip())


def _is_secure_request(request: Request) -> bool:
    return (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").strip().lower() == "https"
        or _has_cloudflare_headers(request.headers)
    )


def sanitize_next_path(raw: str | None) -> str:
    """Allow only internal relative paths starting with a single ``/`` (blocks open redirects)."""
    cand = (raw or "").strip()
    if not cand or not cand.startswith("/") or cand.startswith("//") or "\\" in cand:
        return "/"
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cand):
        return "/"
    parsed = urlparse(cand)
    if parsed.scheme or parsed.netloc:
        return "/"
    return cand


def _client_ip(request: Request) -> str:
    cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
    if cf_ip:
        return cf_ip[:64]
    if request.client and request.client.host:
        return request.client.host.strip()[:64] or "unknown"
    return "unknown"


class LoginIn(BaseModel):
    username: str | None = Field(default=None, max_length=64)
    password: str | None = Field(default=None, min_length=1, max_length=256)
    token: str | None = Field(default=None, min_length=1, max_length=256)
    next: str | None = Field(default=None, max_length=512)


def build_router() -> APIRouter:
    r = APIRouter()
    fail_lock = threading.Lock()
    fail_history: dict[str, deque[float]] = {}

    def _prune_ip(ip: str, now: float) -> deque[float]:
        dq = fail_history.get(ip)
        if dq is None:
            dq = deque()
            fail_history[ip] = dq
        cutoff = now - _LOGIN_WINDOW_S
        while dq and dq[0] <= cutoff:
            dq.popleft()
        return dq

    def _is_rate_limited(ip: str) -> bool:
        now = monotonic()
        with fail_lock:
            dq = _prune_ip(ip, now)
            return len(dq) >= _LOGIN_MAX_FAILS

    def _record_failure(ip: str) -> None:
        now = monotonic()
        with fail_lock:
            if len(fail_history) > 1024:
                cutoff = now - _LOGIN_WINDOW_S
                stale = [k for k, v in fail_history.items() if not v or v[-1] <= cutoff]
                for k in stale:
                    del fail_history[k]
            dq = _prune_ip(ip, now)
            dq.append(now)

    @r.get("/operator/login", response_class=HTMLResponse)
    def login_page(next: str = "/"):  # noqa: A002 — standard query parameter name
        safe_next = sanitize_next_path(next)
        return _LOGIN_HTML_TEMPLATE.replace("__NEXT_JSON__", json.dumps(safe_next))

    @r.post("/api/operator/login")
    def login(body: LoginIn, request: Request):
        ip = _client_ip(request)
        if _is_rate_limited(ip):
            raise HTTPException(429, "Thử sai quá 10 lần trong 5 phút. Vui lòng thử lại sau.")

        secret = body.password if body.password is not None else body.token
        if secret is None or not secret.strip():
            raise HTTPException(422, "Cần nhập mật khẩu hoặc token")

        who = identify(secret)
        if who is None:
            _record_failure(ip)
            raise HTTPException(403, "Tài khoản hoặc mật khẩu không đúng")

        if body.username is not None:
            uname = body.username.strip()
            if not uname or not hmac.compare_digest(who[0].encode("utf-8"), uname.encode("utf-8")):
                _record_failure(ip)
                raise HTTPException(403, "Tài khoản hoặc mật khẩu không đúng")

        safe_next = sanitize_next_path(body.next if body.next is not None else request.query_params.get("next"))
        resp = JSONResponse({"ok": True, "next": safe_next})
        resp.set_cookie(
            COOKIE,
            secret.strip(),
            httponly=True,
            samesite="strict",
            secure=_is_secure_request(request),
            path="/",
            max_age=12 * 3600,
        )
        resp.delete_cookie("ao_session", path="/")
        return resp

    @r.post("/api/operator/logout")
    def logout(request: Request):
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(
            COOKIE,
            path="/",
            httponly=True,
            samesite="strict",
            secure=_is_secure_request(request),
        )
        resp.delete_cookie("ao_session", path="/")
        return resp

    @r.get("/api/operator/me")
    def me(operator: OperatorId = Depends(require_operator)):
        info = accounts.account_info(operator)
        return {
            "operator": str(operator),
            "credential": getattr(operator, "credential", None),
            "verified": getattr(operator, "verified", False),
            "display_name": info["display"] if info else str(operator),
            "niche": info["niche"] if info else None,
            "is_admin": bool(info and info["admin"]),
            "expert_agents": list(info["agents"]) if info else [],
        }

    @r.get("/api/audit")
    def audit(request: Request, since_id: int = Query(default=0, ge=0), limit: int = Query(default=500, ge=1, le=5000),
              operator: str = Depends(require_operator)):
        db = request.app.state.office.db
        return {"entries": safety.audit_entries(db, since_id, limit), "chain": safety.audit_verify(db)}

    return r


def _deny(status: int, detail: str):
    return JSONResponse({"detail": detail}, status_code=status)


class PublicGateMiddleware:
    """Enforce operator authentication on Cloudflare-proxied requests when ``AO_PUBLIC_GATE=1``."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not public_gate_enabled():
            return await self.app(scope, receive, send)
        request = Request(scope)
        if not _has_cloudflare_headers(request.headers):
            return await self.app(scope, receive, send)

        method = scope.get("method", "GET").upper()
        path = scope.get("path", "/")
        allowed_methods = _PUBLIC_ALLOWLIST.get(path)
        if allowed_methods and method in allowed_methods:
            return await self.app(scope, receive, send)

        cand = request.headers.get(HEADER) or request.cookies.get(COOKIE)
        if cand and identify(cand) is not None:
            return await self.app(scope, receive, send)

        accept = (request.headers.get("accept") or "").lower()
        is_html = "text/html" in accept or (method in ("GET", "HEAD") and not path.startswith("/api/"))
        if is_html:
            query = (scope.get("query_string") or b"").decode("latin-1")
            raw_next = path + (f"?{query}" if query else "")
            loc = "/operator/login?" + urlencode({"next": sanitize_next_path(raw_next)})
            resp = RedirectResponse(loc, status_code=302)
        else:
            resp = _deny(401, "Cần đăng nhập người vận hành (/operator/login)")
        await resp(scope, receive, send)


class OperatorWriteGuard:
    """Pure ASGI middleware: operator credential required for every state-changing request."""

    def __init__(self, app, office=None):
        self.app = app
        self.office = office

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] in SAFE_METHODS or scope["path"] in WRITE_EXEMPT:
            return await self.app(scope, receive, send)
        request = Request(scope)
        try:
            op = operator_from_request(request)
        except HTTPException as exc:
            resp = _deny(exc.status_code, exc.detail)
            await resp(scope, receive, send)
            return
        if not request.headers.get(HEADER):  # cookie auth -> same-origin only
            site = request.headers.get("sec-fetch-site")
            origin = request.headers.get("origin") or request.headers.get("referer")
            host = request.headers.get("host", "")
            if site == "cross-site" or (origin and urlparse(origin).netloc not in ("", host)):
                resp = _deny(403, "Yêu cầu ghi từ origin khác bị chặn (CSRF)")
                await resp(scope, receive, send)
                return
        scope.setdefault("state", {})["ao_operator"] = op
        if self.office is not None:
            try:
                safety.audit_append(self.office.db, "operator_request", op,
                                    detail={"method": scope["method"], "path": scope["path"]})
            except Exception:  # noqa: BLE001 — auditing must not break the request
                pass
        return await self.app(scope, receive, send)


def install(app) -> None:
    """Attach operator login/audit routes, the write guard, and the Cloudflare public gate."""
    app.include_router(build_router())
    app.add_middleware(OperatorWriteGuard, office=getattr(app.state, "office", None))
    app.add_middleware(PublicGateMiddleware)
