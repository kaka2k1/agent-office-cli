"""Admin Web UI & Auth API for managing Agent Office CLI users (username + password).

Provides:
- SQLite-backed user store with scrypt password hashing (random 16-byte salt, constant-time verify).
- Token-based CLI authentication API:
    POST /v1/cli-auth/login   (username + password -> bearer token, logged to audit table)
    GET  /v1/cli-auth/verify  (verify active unrevoked token)
- Admin Web UI at GET /admin/cli-users (protected by Admin username/password session cookie):
    Create user, enable/disable user, reset password, revoke tokens, delete user, view install/login audit logs.

Run standalone:
    AO_ADMIN_USER=admin AO_ADMIN_PASS='StrongPass!' python -m orchestrator.cli_users_admin --port 8787
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_ADMIN_COOKIE = "ao_cli_admin_sid"
_ADMIN_SESSIONS: dict[str, tuple[str, float]] = {}
_ADMIN_TTL_S = 12 * 3600


def hash_password(password: str, salt_hex: str | None = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=32)
    return f"scrypt${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_hex, expected_hex = stored.split("$", 2)
        if scheme != "scrypt":
            return False
        cand = hash_password(password, salt_hex=salt_hex)
        return hmac.compare_digest(cand, stored)
    except ValueError:
        return False


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class CliUserStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=10.0)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with self._conn() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS cli_users (
                    username TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL DEFAULT '',
                    password_hash TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_login_at REAL
                );
                CREATE TABLE IF NOT EXISTS cli_tokens (
                    token_hash TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    platform TEXT NOT NULL DEFAULT '',
                    cli_version TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    revoked INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY(username) REFERENCES cli_users(username) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS cli_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    username TEXT NOT NULL,
                    action TEXT NOT NULL,
                    ok INTEGER NOT NULL,
                    ip TEXT NOT NULL DEFAULT '',
                    detail TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS cli_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def log_audit(self, username: str, action: str, ok: bool, ip: str = "", detail: str = "") -> None:
        with self._conn() as con:
            con.execute(
                "INSERT INTO cli_audit(ts, username, action, ok, ip, detail) VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), username[:80], action[:40], 1 if ok else 0, ip[:64], detail[:240]),
            )

    def create_user(self, username: str, password: str, display_name: str = "", role: str = "user") -> dict[str, Any]:
        uname = username.strip().lower()
        if not uname or len(uname) < 2 or not all(c.isalnum() or c in "._-@" for c in uname):
            raise ValueError("Username không hợp lệ (chỉ gồm chữ, số, . _ - @, tối thiểu 2 ký tự).")
        if len(password) < 6:
            raise ValueError("Mật khẩu phải có ít nhất 6 ký tự.")
        now = time.time()
        pwh = hash_password(password)
        with self._conn() as con:
            exists = con.execute("SELECT 1 FROM cli_users WHERE username=?", (uname,)).fetchone()
            if exists:
                raise ValueError(f"Tài khoản '{uname}' đã tồn tại.")
            con.execute(
                "INSERT INTO cli_users(username, display_name, password_hash, active, role, created_at, updated_at) "
                "VALUES (?, ?, ?, 1, ?, ?, ?)",
                (uname, display_name.strip() or uname, pwh, role, now, now),
            )
        return {"username": uname, "display_name": display_name.strip() or uname, "active": True, "role": role}

    def list_users(self) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute(
                """
                SELECT u.username, u.display_name, u.active, u.role, u.created_at, u.updated_at, u.last_login_at,
                       (SELECT COUNT(*) FROM cli_tokens t WHERE t.username = u.username AND t.revoked = 0) AS active_tokens
                FROM cli_users u
                ORDER BY u.created_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def set_active(self, username: str, active: bool) -> bool:
        uname = username.strip().lower()
        with self._conn() as con:
            cur = con.execute(
                "UPDATE cli_users SET active=?, updated_at=? WHERE username=?",
                (1 if active else 0, time.time(), uname),
            )
            if not active:
                con.execute("UPDATE cli_tokens SET revoked=1 WHERE username=?", (uname,))
            return cur.rowcount > 0

    def reset_password(self, username: str, new_password: str) -> bool:
        if len(new_password) < 6:
            raise ValueError("Mật khẩu mới phải có ít nhất 6 ký tự.")
        uname = username.strip().lower()
        with self._conn() as con:
            cur = con.execute(
                "UPDATE cli_users SET password_hash=?, updated_at=? WHERE username=?",
                (hash_password(new_password), time.time(), uname),
            )
            con.execute("UPDATE cli_tokens SET revoked=1 WHERE username=?", (uname,))
            return cur.rowcount > 0

    def revoke_tokens(self, username: str) -> int:
        uname = username.strip().lower()
        with self._conn() as con:
            cur = con.execute("UPDATE cli_tokens SET revoked=1 WHERE username=? AND revoked=0", (uname,))
            return cur.rowcount

    def delete_user(self, username: str) -> bool:
        uname = username.strip().lower()
        with self._conn() as con:
            con.execute("DELETE FROM cli_tokens WHERE username=?", (uname,))
            cur = con.execute("DELETE FROM cli_users WHERE username=?", (uname,))
            return cur.rowcount > 0

    def authenticate(
        self, username: str, password: str, *, platform_info: str = "", cli_version: str = "", ip: str = ""
    ) -> dict[str, Any] | None:
        uname = username.strip().lower()
        with self._conn() as con:
            row = con.execute("SELECT * FROM cli_users WHERE username=?", (uname,)).fetchone()
            if not row or not row["active"] or not verify_password(password, row["password_hash"]):
                reason = "disabled" if (row and not row["active"]) else "bad_credentials"
                self.log_audit(uname or "(empty)", "cli_login", False, ip=ip, detail=f"{reason} {platform_info}")
                return None
            raw_token = f"aok_{secrets.token_hex(4)}_{secrets.token_urlsafe(28)}"
            now = time.time()
            con.execute(
                "INSERT INTO cli_tokens(token_hash, username, platform, cli_version, created_at, revoked) "
                "VALUES (?, ?, ?, ?, ?, 0)",
                (hash_token(raw_token), uname, platform_info[:64], cli_version[:32], now),
            )
            con.execute("UPDATE cli_users SET last_login_at=? WHERE username=?", (now, uname))
        self.log_audit(uname, "cli_login", True, ip=ip, detail=f"v={cli_version} os={platform_info}")
        return {
            "ok": True,
            "username": uname,
            "display_name": row["display_name"],
            "role": row["role"],
            "token": raw_token,
        }

    def verify_token(self, token: str) -> dict[str, Any] | None:
        if not token:
            return None
        with self._conn() as con:
            row = con.execute(
                """
                SELECT u.username, u.display_name, u.role, u.active, t.revoked, t.created_at
                FROM cli_tokens t JOIN cli_users u ON u.username = t.username
                WHERE t.token_hash = ?
                """,
                (hash_token(token),),
            ).fetchone()
        if not row or not row["active"] or row["revoked"]:
            return None
        return {"ok": True, "username": row["username"], "display_name": row["display_name"], "role": row["role"]}

    def list_audit(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT id, ts, username, action, ok, ip, detail FROM cli_audit ORDER BY id DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_maintenance(self) -> dict[str, Any]:
        with self._conn() as con:
            rows = dict(con.execute("SELECT key, value FROM cli_settings WHERE key IN ('maintenance_enabled','maintenance_message')").fetchall())
        enabled = rows.get("maintenance_enabled", "0") == "1"
        msg = rows.get("maintenance_message") or "Model đang bảo trì (GPU đang fine-tune / xử lý tác vụ khác), vui lòng chờ và thử lại sau."
        return {"maintenance": enabled, "message": msg}

    def set_maintenance(self, enabled: bool, message: str = "") -> dict[str, Any]:
        msg = (message or "").strip() or "Model đang bảo trì (GPU đang fine-tune / xử lý tác vụ khác), vui lòng chờ và thử lại sau."
        with self._conn() as con:
            con.execute("INSERT OR REPLACE INTO cli_settings(key, value) VALUES ('maintenance_enabled', ?)", ("1" if enabled else "0",))
            con.execute("INSERT OR REPLACE INTO cli_settings(key, value) VALUES ('maintenance_message', ?)", (msg[:300],))
        return {"maintenance": enabled, "message": msg[:300]}


class MaintenanceReq(BaseModel):
    enabled: bool
    message: str = ""


class LoginReq(BaseModel):
    username: str = Field(..., min_length=1, max_length=80)
    password: str = Field(..., min_length=1, max_length=256)
    platform: str = ""
    cli_version: str = ""


class CreateUserReq(BaseModel):
    username: str = Field(..., min_length=2, max_length=80)
    password: str = Field(..., min_length=6, max_length=256)
    display_name: str = ""


class ResetPassReq(BaseModel):
    password: str = Field(..., min_length=6, max_length=256)


class ToggleActiveReq(BaseModel):
    active: bool


def _admin_creds() -> tuple[str, str]:
    user = os.environ.get("AO_ADMIN_USER", "admin").strip() or "admin"
    pwd = os.environ.get("AO_ADMIN_PASS", "").strip()
    if not pwd:
        raise HTTPException(503, "Chưa cấu hình biến môi trường AO_ADMIN_PASS trên server.")
    return user, pwd


def _require_admin(request: Request) -> str:
    sid = request.cookies.get(_ADMIN_COOKIE, "")
    rec = _ADMIN_SESSIONS.get(sid)
    if not rec or rec[1] < time.time():
        _ADMIN_SESSIONS.pop(sid, None)
        raise HTTPException(401, "Yêu cầu đăng nhập Admin.")
    return rec[0]


_ADMIN_HTML = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agent Office CLI — Quản lý Tài khoản Cài đặt</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --line:#334155; --txt:#f1f5f9; --muted:#94a3b8; --teal:#14b8a6; --red:#ef4444; --amber:#f59e0b; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--txt); padding:24px; }
  .wrap { max-width:1080px; margin:0 auto; }
  h1 { margin:0 0 6px; font-size:24px; }
  .sub { color:var(--muted); margin-bottom:20px; font-size:14px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; margin-bottom:18px; }
  .row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  input { background:#0f172a; color:var(--txt); border:1px solid var(--line); border-radius:8px; padding:9px 12px; font-size:14px; }
  button { background:var(--teal); color:#042f2e; font-weight:600; border:0; border-radius:8px; padding:9px 14px; cursor:pointer; font-size:13px; }
  button.sec { background:#334155; color:var(--txt); }
  button.warn { background:var(--amber); color:#1c1917; }
  button.danger { background:var(--red); color:#fff; }
  table { width:100%; border-collapse:collapse; margin-top:10px; font-size:13.5px; }
  th, td { text-align:left; padding:10px 8px; border-bottom:1px solid var(--line); }
  th { color:var(--muted); font-weight:600; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600; }
  .ok { background:#064e3b; color:#6ee7b7; }
  .off { background:#7f1d1d; color:#fca5a5; }
  code { background:#0f172a; padding:2px 6px; border-radius:5px; font-size:12.5px; }
  .hidden { display:none; }
  #msg { margin-top:10px; font-size:13px; color:#5eead4; }
</style>
</head>
<body>
<div class="wrap">
  <div class="row" style="justify-content:space-between">
    <div>
      <h1>Agent Office CLI — Quản lý User &amp; Password</h1>
      <div class="sub">Quản trị tài khoản được phép cài đặt &amp; sử dụng <code>agent_office_cli</code> qua npx/CLI</div>
    </div>
    <button id="btnLogout" class="sec hidden" onclick="adminLogout()">Đăng xuất Admin</button>
  </div>

  <div id="loginBox" class="card">
    <h3 style="margin-top:0">Đăng nhập Quản trị viên (Admin)</h3>
    <div class="row">
      <input id="aUser" placeholder="Admin username" value="admin">
      <input id="aPass" type="password" placeholder="Admin password">
      <button onclick="adminLogin()">Đăng nhập</button>
    </div>
    <div id="loginErr" style="color:#fca5a5;margin-top:8px;font-size:13px"></div>
  </div>

  <div id="appBox" class="hidden">
    <div class="card">
      <div class="row" style="justify-content:space-between">
        <div>
          <h3 style="margin:0 0 4px">Trạng thái Model GPU (Bảo trì / Fine-tune)</h3>
          <div style="font-size:13px;color:var(--muted)">Khi bật bảo trì (ví dụ đang fine-tune trên 2x GPU), mọi CLI sẽ thông báo <i>"Model đang bảo trì, vui lòng chờ"</i>.</div>
        </div>
        <span id="maintBadge" class="pill ok">Hoạt động</span>
      </div>
      <div class="row" style="margin-top:10px">
        <input id="maintMsg" style="flex:1;min-width:260px" placeholder="Thông báo bảo trì gửi tới CLI...">
        <button id="btnMaintOn" class="warn" onclick="setMaint(true)">Bật Bảo trì</button>
        <button id="btnMaintOff" class="sec" onclick="setMaint(false)">Tắt Bảo trì</button>
      </div>
    </div>

    <div class="card">
      <h3 style="margin-top:0">Tạo tài khoản mới cho người dùng CLI</h3>
      <div class="row">
        <input id="uName" placeholder="username (vd: dev01)">
        <input id="uDisp" placeholder="Họ tên (tùy chọn)">
        <input id="uPass" type="text" placeholder="Mật khẩu (>=6 ký tự)">
        <button class="sec" onclick="genPass()">Sinh mật khẩu</button>
        <button onclick="createUser()">+ Tạo tài khoản</button>
      </div>
      <div id="msg"></div>
      <div style="margin-top:12px;font-size:13px;color:var(--muted)">
        Lệnh cài đặt gửi cho user:
        <code id="installCmd"></code>
      </div>
    </div>

    <div class="card">
      <div class="row" style="justify-content:space-between">
        <h3 style="margin:0">Danh sách tài khoản</h3>
        <button class="sec" onclick="loadAll()">Làm mới</button>
      </div>
      <table>
        <thead><tr><th>Username</th><th>Tên</th><th>Trạng thái</th><th>Token hoạt động</th><th>Đăng nhập cuối</th><th>Thao tác</th></tr></thead>
        <tbody id="usersTb"></tbody>
      </table>
    </div>

    <div class="card">
      <h3 style="margin-top:0">Nhật ký Cài đặt &amp; Đăng nhập (Audit Log)</h3>
      <table>
        <thead><tr><th>Thời gian</th><th>Username</th><th>Hành động</th><th>Kết quả</th><th>IP</th><th>Chi tiết</th></tr></thead>
        <tbody id="auditTb"></tbody>
      </table>
    </div>
  </div>
</div>
<script>
const originUrl = location.origin;
document.getElementById('installCmd').textContent =
  `AO_CLI_AUTH_URL=${originUrl} npx --yes --ignore-scripts github:kaka2k1/agent-office-cli#v0.1.4 doctor`;

function fmtTs(t) { return t ? new Date(t * 1000).toLocaleString('vi-VN') : '—'; }
function genPass() {
  const c = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789!@#$';
  let s = ''; for (let i = 0; i < 14; i++) s += c[Math.floor(Math.random() * c.length)];
  document.getElementById('uPass').value = s;
}
async function api(path, opts = {}) {
  const r = await fetch(path, Object.assign({ headers: { 'Content-Type': 'application/json' } }, opts));
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || `HTTP ${r.status}`);
  return j;
}
async function adminLogin() {
  document.getElementById('loginErr').textContent = '';
  try {
    await api('/api/cli-admin/login', { method: 'POST', body: JSON.stringify({
      username: document.getElementById('aUser').value,
      password: document.getElementById('aPass').value,
    }) });
    showApp(true);
    await loadAll();
  } catch (e) { document.getElementById('loginErr').textContent = e.message; }
}
async function adminLogout() {
  await api('/api/cli-admin/logout', { method: 'POST' }).catch(() => {});
  showApp(false);
}
function showApp(ok) {
  document.getElementById('loginBox').classList.toggle('hidden', ok);
  document.getElementById('appBox').classList.toggle('hidden', !ok);
  document.getElementById('btnLogout').classList.toggle('hidden', !ok);
}
async function createUser() {
  const msg = document.getElementById('msg');
  msg.textContent = '';
  try {
    const u = document.getElementById('uName').value.trim();
    const d = document.getElementById('uDisp').value.trim();
    const p = document.getElementById('uPass').value;
    await api('/api/cli-admin/users', { method: 'POST', body: JSON.stringify({ username: u, display_name: d, password: p }) });
    msg.textContent = `Đã tạo tài khoản '${u}' thành công!`;
    document.getElementById('uName').value = '';
    document.getElementById('uDisp').value = '';
    document.getElementById('uPass').value = '';
    await loadAll();
  } catch (e) { msg.textContent = 'Lỗi: ' + e.message; }
}
async function toggleActive(u, nextState) {
  await api(`/api/cli-admin/users/${encodeURIComponent(u)}/active`, { method: 'POST', body: JSON.stringify({ active: nextState }) });
  await loadAll();
}
async function resetPass(u) {
  const p = prompt(`Nhập mật khẩu mới (>=6 ký tự) cho ${u}:`);
  if (!p) return;
  try {
    await api(`/api/cli-admin/users/${encodeURIComponent(u)}/password`, { method: 'POST', body: JSON.stringify({ password: p }) });
    alert(`Đã đổi mật khẩu & thu hồi token cũ của ${u}.`);
    await loadAll();
  } catch (e) { alert('Lỗi: ' + e.message); }
}
async function revokeUser(u) {
  await api(`/api/cli-admin/users/${encodeURIComponent(u)}/revoke`, { method: 'POST' });
  await loadAll();
}
async function delUser(u) {
  if (!confirm(`Xóa vĩnh viễn tài khoản ${u}?`)) return;
  await api(`/api/cli-admin/users/${encodeURIComponent(u)}`, { method: 'DELETE' });
  await loadAll();
}
async function setMaint(enabled) {
  const message = document.getElementById('maintMsg').value.trim();
  await api('/api/cli-admin/maintenance', { method: 'POST', body: JSON.stringify({ enabled, message }) });
  await loadAll();
}
function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
async function loadAll() {
  try {
    const [uRes, aRes, mRes] = await Promise.all([api('/api/cli-admin/users'), api('/api/cli-admin/audit'), api('/v1/cli-auth/status')]);
    showApp(true);
    const mb = document.getElementById('maintBadge');
    mb.className = 'pill ' + (mRes.maintenance ? 'off' : 'ok');
    mb.textContent = mRes.maintenance ? 'ĐANG BẢO TRÌ' : 'Hoạt động';
    if (!document.getElementById('maintMsg').value) document.getElementById('maintMsg').value = mRes.message || '';
    document.getElementById('usersTb').innerHTML = (uRes.users || []).map(u => `
      <tr>
        <td><b>${esc(u.username)}</b></td>
        <td>${esc(u.display_name || '')}</td>
        <td><span class="pill ${u.active ? 'ok' : 'off'}">${u.active ? 'Hoạt động' : 'Đã khóa'}</span></td>
        <td>${u.active_tokens}</td>
        <td>${fmtTs(u.last_login_at)}</td>
        <td class="row">
          <button class="${u.active ? 'warn' : ''}" onclick="toggleActive('${esc(u.username)}', ${!u.active})">${u.active ? 'Khóa' : 'Mở'}</button>
          <button class="sec" onclick="resetPass('${esc(u.username)}')">Đổi pass</button>
          <button class="sec" onclick="revokeUser('${esc(u.username)}')">Thu hồi token</button>
          <button class="danger" onclick="delUser('${esc(u.username)}')">Xóa</button>
        </td>
      </tr>`).join('') || '<tr><td colspan="6" style="color:var(--muted)">Chưa có tài khoản nào.</td></tr>';
    document.getElementById('auditTb').innerHTML = (aRes.audit || []).map(a => `
      <tr>
        <td>${fmtTs(a.ts)}</td>
        <td>${esc(a.username)}</td>
        <td>${esc(a.action)}</td>
        <td><span class="pill ${a.ok ? 'ok' : 'off'}">${a.ok ? 'OK' : 'FAIL'}</span></td>
        <td>${esc(a.ip || '')}</td>
        <td>${esc(a.detail || '')}</td>
      </tr>`).join('') || '<tr><td colspan="6" style="color:var(--muted)">Chưa có nhật ký.</td></tr>';
  } catch (e) { showApp(false); }
}
loadAll();
</script>
</body>
</html>
"""


def build_cli_users_router(store: CliUserStore) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/cli-auth/login")
    def cli_login(body: LoginReq, request: Request):
        ip = request.client.host if request.client else ""
        res = store.authenticate(
            body.username, body.password, platform_info=body.platform, cli_version=body.cli_version, ip=ip
        )
        if not res:
            raise HTTPException(401, "Sai tên đăng nhập/mật khẩu hoặc tài khoản đã bị khóa.")
        return JSONResponse(res, headers={"Cache-Control": "no-store"})

    @router.get("/v1/cli-auth/verify")
    def cli_verify(request: Request):
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        info = store.verify_token(token)
        if not info:
            raise HTTPException(401, "Token không hợp lệ hoặc đã bị thu hồi.")
        return JSONResponse(info, headers={"Cache-Control": "no-store"})

    @router.get("/admin/cli-users", response_class=HTMLResponse)
    def admin_page():
        return HTMLResponse(_ADMIN_HTML, headers={"Cache-Control": "no-store"})

    @router.post("/api/cli-admin/login")
    def admin_login(body: LoginReq, response: Response, request: Request):
        exp_u, exp_p = _admin_creds()
        if not (hmac.compare_digest(body.username.strip(), exp_u) and hmac.compare_digest(body.password, exp_p)):
            store.log_audit(body.username, "admin_login", False, ip=request.client.host if request.client else "")
            raise HTTPException(401, "Sai tài khoản hoặc mật khẩu Admin.")
        sid = secrets.token_urlsafe(32)
        _ADMIN_SESSIONS[sid] = (exp_u, time.time() + _ADMIN_TTL_S)
        store.log_audit(exp_u, "admin_login", True, ip=request.client.host if request.client else "")
        response.set_cookie(_ADMIN_COOKIE, sid, httponly=True, samesite="lax", max_age=_ADMIN_TTL_S)
        return {"ok": True, "admin": exp_u}

    @router.post("/api/cli-admin/logout")
    def admin_logout(request: Request, response: Response):
        _ADMIN_SESSIONS.pop(request.cookies.get(_ADMIN_COOKIE, ""), None)
        response.delete_cookie(_ADMIN_COOKIE)
        return {"ok": True}

    @router.get("/api/cli-admin/users")
    def admin_list_users(request: Request):
        _require_admin(request)
        return {"ok": True, "users": store.list_users()}

    @router.post("/api/cli-admin/users")
    def admin_create_user(body: CreateUserReq, request: Request):
        admin = _require_admin(request)
        try:
            u = store.create_user(body.username, body.password, body.display_name)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        store.log_audit(body.username, "admin_create", True, detail=f"by={admin}")
        return {"ok": True, "user": u}

    @router.post("/api/cli-admin/users/{username}/active")
    def admin_toggle_active(username: str, body: ToggleActiveReq, request: Request):
        admin = _require_admin(request)
        if not store.set_active(username, body.active):
            raise HTTPException(404, "Không tìm thấy tài khoản.")
        store.log_audit(username, "admin_enable" if body.active else "admin_disable", True, detail=f"by={admin}")
        return {"ok": True}

    @router.post("/api/cli-admin/users/{username}/password")
    def admin_reset_password(username: str, body: ResetPassReq, request: Request):
        admin = _require_admin(request)
        try:
            ok = store.reset_password(username, body.password)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not ok:
            raise HTTPException(404, "Không tìm thấy tài khoản.")
        store.log_audit(username, "admin_reset_pass", True, detail=f"by={admin}")
        return {"ok": True}

    @router.post("/api/cli-admin/users/{username}/revoke")
    def admin_revoke(username: str, request: Request):
        admin = _require_admin(request)
        n = store.revoke_tokens(username)
        store.log_audit(username, "admin_revoke", True, detail=f"revoked={n} by={admin}")
        return {"ok": True, "revoked": n}

    @router.delete("/api/cli-admin/users/{username}")
    def admin_delete(username: str, request: Request):
        admin = _require_admin(request)
        if not store.delete_user(username):
            raise HTTPException(404, "Không tìm thấy tài khoản.")
        store.log_audit(username, "admin_delete", True, detail=f"by={admin}")
        return {"ok": True}

    @router.get("/v1/cli-auth/status")
    def cli_status():
        return JSONResponse({"ok": True, **store.get_maintenance()}, headers={"Cache-Control": "no-store"})

    @router.post("/api/cli-admin/maintenance")
    def admin_maintenance(body: MaintenanceReq, request: Request):
        admin = _require_admin(request)
        st = store.set_maintenance(body.enabled, body.message)
        store.log_audit(admin, "admin_maintenance", True, detail=f"enabled={body.enabled}")
        return {"ok": True, **st}

    @router.get("/api/cli-admin/audit")
    def admin_audit(request: Request):
        _require_admin(request)
        return {"ok": True, "audit": store.list_audit(80)}

    return router


def create_cli_auth_app(db_path: Path | None = None) -> FastAPI:
    path = db_path or Path(os.environ.get("AO_CLI_USERS_DB") or (Path.home() / ".agent-office" / "cli_users.db"))
    store = CliUserStore(path)
    app = FastAPI(title="Agent Office CLI Auth & Admin UI", docs_url=None, redoc_url=None)
    app.include_router(build_cli_users_router(store))

    @app.get("/")
    def root():
        return RedirectResponse("/admin/cli-users")

    return app


if __name__ == "__main__":
    import argparse
    import uvicorn

    ap = argparse.ArgumentParser(description="Run Agent Office CLI Auth Server & Admin Web UI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--db", type=Path, default=None)
    ns = ap.parse_args()
    if not os.environ.get("AO_ADMIN_PASS"):
        print("ERROR: Set AO_ADMIN_PASS before starting the Admin UI server.", file=sys.stderr)
        raise SystemExit(2)
    print(f"Agent Office CLI Admin UI -> http://{ns.host}:{ns.port}/admin/cli-users")
    uvicorn.run(create_cli_auth_app(ns.db), host=ns.host, port=ns.port)
