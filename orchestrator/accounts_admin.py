"""Admin-only account management: page ``GET /admin`` and JSON API ``/api/admin/accounts``.

Accounts = operator logins (``operator_auth`` token file, SHA-256 only) + profiles (``AO_ACCOUNTS_FILE`` JSON:
display / niche / admin / agents). Only a verified operator whose profile has ``admin: true`` may use this module.
Keys of NON-admin accounts are additionally kept in plaintext in ``AO_ACCOUNT_KEYS_FILE`` (default
``account_keys.json`` next to the accounts file, mode 0600) so the admin page can reveal them (owner's choice, 08/12;
every reveal is audited). Admin keys are never kept: they are returned once on create/rotate only. Keys never go to
logs or the audit detail. Guards against locking yourself out: no self-delete, no self-demotion, never remove the last admin.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from . import accounts, operator_auth, safety
from .operator_auth import COOKIE, HEADER, OperatorId, operator_from_request

_LOCK = threading.Lock()
_RESERVED = {"env", "legacy"}
_NO_STORE = {"Cache-Control": "no-store", "Pragma": "no-cache"}


# ---------------------------------------------------------------- storage helpers

def _accounts_path() -> Path:
    p = accounts.accounts_file()
    if p is None:
        raise HTTPException(503, "Chưa cấu hình AO_ACCOUNTS_FILE")
    return p


def _read_profiles_raw() -> dict:
    p = accounts.accounts_file()
    if p is None or not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(500, "accounts.json hỏng, không đọc được") from exc
    return data if isinstance(data, dict) else {}


def _write_profiles_raw(data: dict) -> None:
    p = _accounts_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    os.replace(tmp, p)
    accounts.invalidate_cache()


def _login_names() -> list[str]:
    return [n for n, kind, _ in operator_auth._read_entries() if kind == "sha256"]


def _admins_with_login(profiles: dict, logins: set[str]) -> set[str]:
    return {n for n, v in profiles.items() if isinstance(v, dict) and v.get("admin") and n in logins}


def _keys_path() -> Path | None:
    raw = os.environ.get("AO_ACCOUNT_KEYS_FILE", "").strip()
    if raw:
        return Path(raw).expanduser()
    acc = accounts.accounts_file()
    return acc.with_name("account_keys.json") if acc is not None else None


def _read_keys() -> dict[str, str]:
    p = _keys_path()
    if p is None or not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items() if isinstance(v, str)} if isinstance(data, dict) else {}


def _write_keys(keys: dict[str, str]) -> None:
    p = _keys_path()
    if p is None:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(keys, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, p)


def _store_key(name: str, key: str | None) -> None:
    """Keep (key) or drop (None) the revealable plaintext key of ``name``."""
    keys = _read_keys()
    if key is None:
        if name not in keys:
            return
        keys.pop(name)
    else:
        keys[name] = key
    _write_keys(keys)


def _valid_saved_key(name: str) -> str | None:
    key = _read_keys().get(name)
    if key and operator_auth.identify(key) == (name, True):
        return key
    return None


# ---------------------------------------------------------------- auth

def _admin_or_raise(request: Request) -> OperatorId:
    op = operator_from_request(request)  # 401 / 403 / 503
    if not getattr(op, "verified", False) or not accounts.is_admin(op):
        raise HTTPException(403, "Bạn không có quyền quản trị")
    return op


def _me_name(op: OperatorId) -> str:
    return str(getattr(op, "credential", "") or op)


# ---------------------------------------------------------------- validation

class AccountIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    display: str | None = Field(default=None, max_length=80)
    niche: str | None = Field(default=None, max_length=64)
    agents: list[str] = Field(default_factory=list, max_length=64)
    admin: bool = False


class AccountPatch(BaseModel):
    display: str | None = Field(default=None, max_length=80)
    niche: str | None = Field(default=None, max_length=64)
    agents: list[str] | None = Field(default=None, max_length=64)
    admin: bool | None = None


def _check_username(name: str) -> str:
    name = (name or "").strip()
    if not operator_auth._NAME_RE.match(name) or name in _RESERVED:
        raise HTTPException(400, "Tên đăng nhập chỉ gồm chữ, số, . _ - @ (tối đa 64), không dùng env/legacy")
    return name


def _clean_agents(office, agents: list[str]) -> list[str]:
    out: list[str] = []
    for a in agents:
        a = str(a or "").strip()
        if not a:
            continue
        if a not in office.profiles:
            raise HTTPException(400, f"Agent không tồn tại: {a}")
        if a not in out:
            out.append(a)
    return out


def _profile_entry(display: str | None, niche: str | None, agents: list[str], admin: bool, name: str) -> dict:
    entry: dict = {"display": (display or "").strip() or name}
    if (niche or "").strip():
        entry["niche"] = niche.strip()
    if agents:
        entry["agents"] = agents
    if admin:
        entry["admin"] = True
    return entry


def _public(name: str, prof: dict | None, logins: set[str], saved: set[str] | None = None) -> dict:
    prof = prof if isinstance(prof, dict) else {}
    agents = [str(a) for a in prof.get("agents") or [] if str(a).strip()]
    admin = bool(prof.get("admin"))
    return {
        "username": name,
        "display": str(prof.get("display") or name),
        "niche": prof.get("niche") or None,
        "admin": admin,
        "agents": agents,
        "role": "admin" if admin else ("expert" if agents else "user"),
        "has_login": name in logins,
        "has_profile": bool(prof),
        "has_saved_password": (not admin) and name in (saved or set()),
    }


def _audit(office, event: str, op, username: str, fields: list[str] | None = None) -> None:
    try:
        safety.audit_append(office.db, event, op, detail={"username": username, "fields": sorted(fields or [])})
    except Exception:  # noqa: BLE001 — auditing must not break the admin action
        pass


def _json(data, status: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=status, headers=_NO_STORE)


# ---------------------------------------------------------------- router

def build_router(office) -> APIRouter:
    r = APIRouter()

    @r.get("/admin", response_class=HTMLResponse)
    def admin_page(request: Request):
        cand = request.headers.get(HEADER) or request.cookies.get(COOKIE)
        if not cand or operator_auth.identify(cand) is None:
            return RedirectResponse("/operator/login?next=%2Fadmin", status_code=302, headers=_NO_STORE)
        try:
            _admin_or_raise(request)
        except HTTPException:
            return HTMLResponse(FORBIDDEN_HTML, status_code=403, headers=_NO_STORE)
        return HTMLResponse(ADMIN_HTML, headers=_NO_STORE)

    @r.get("/api/admin/accounts")
    def list_accounts(request: Request):
        op = _admin_or_raise(request)
        profiles = _read_profiles_raw()
        logins = _login_names()
        names = list(dict.fromkeys([*profiles.keys(), *logins]))
        saved = {n for n in _read_keys() if _valid_saved_key(n)}
        rows = [_public(n, profiles.get(n), set(logins), saved) for n in names if n not in _RESERVED]
        rows.sort(key=lambda x: (not x["admin"], x["role"] != "expert", x["username"].lower()))
        agents = [{"id": aid, "name": str((office.profiles[aid] or {}).get("name") or aid)}
                  for aid in sorted(office.profiles)]
        return _json({"accounts": rows, "agents": agents, "me": _me_name(op)})

    @r.post("/api/admin/accounts")
    def create_account(body: AccountIn, request: Request):
        op = _admin_or_raise(request)
        name = _check_username(body.username)
        agents = _clean_agents(office, body.agents)
        _accounts_path()
        with _LOCK:
            if name in _login_names():
                raise HTTPException(409, f"Tài khoản '{name}' đã tồn tại")
            profiles = _read_profiles_raw()
            profiles[name] = _profile_entry(body.display, body.niche, agents, body.admin, name)
            _write_profiles_raw(profiles)
            password = operator_auth.add_operator(name)
            _store_key(name, None if body.admin else password)
            row = _public(name, profiles[name], set(_login_names()), set() if body.admin else {name})
        _audit(office, "account_create", op, name, ["display", "niche", "agents", "admin"])
        return _json({"account": row, "password": password}, 201)

    @r.patch("/api/admin/accounts/{username}")
    def update_account(username: str, body: AccountPatch, request: Request):
        op = _admin_or_raise(request)
        name = _check_username(username)
        _accounts_path()
        fields = [k for k, v in body.model_dump().items() if v is not None]
        with _LOCK:
            profiles = _read_profiles_raw()
            logins = set(_login_names())
            if name not in profiles and name not in logins:
                raise HTTPException(404, "Không có tài khoản này")
            cur = profiles.get(name) if isinstance(profiles.get(name), dict) else {}
            admin = cur.get("admin", False) if body.admin is None else body.admin
            if cur.get("admin") and not admin:
                if name == _me_name(op):
                    raise HTTPException(400, "Không thể tự bỏ quyền quản trị của chính mình")
                if _admins_with_login(profiles, logins) <= {name}:
                    raise HTTPException(400, "Không thể bỏ quyền của quản trị viên cuối cùng")
            agents = (cur.get("agents") or []) if body.agents is None else _clean_agents(office, body.agents)
            display = cur.get("display") if body.display is None else body.display
            niche = cur.get("niche") if body.niche is None else body.niche
            profiles[name] = _profile_entry(display, niche, list(agents), bool(admin), name)
            _write_profiles_raw(profiles)
            if admin:
                _store_key(name, None)  # admin keys are never kept
            saved = {name} if _valid_saved_key(name) else set()
            row = _public(name, profiles[name], logins, saved)
        _audit(office, "account_update", op, name, fields)
        return _json({"account": row})

    @r.post("/api/admin/accounts/{username}/rotate")
    def rotate_key(username: str, request: Request):
        op = _admin_or_raise(request)
        name = _check_username(username)
        with _LOCK:
            profiles = _read_profiles_raw()
            if name not in profiles and name not in set(_login_names()):
                raise HTTPException(404, "Không có tài khoản này")
            password = operator_auth.add_operator(name)
            is_adm = isinstance(profiles.get(name), dict) and bool(profiles[name].get("admin"))
            _store_key(name, None if is_adm else password)
        _audit(office, "account_rotate", op, name)
        return _json({"username": name, "password": password, "self": name == _me_name(op)})

    @r.get("/api/admin/accounts/{username}/password")
    def reveal_password(username: str, request: Request):
        op = _admin_or_raise(request)
        name = _check_username(username)
        profiles = _read_profiles_raw()
        if isinstance(profiles.get(name), dict) and profiles[name].get("admin"):
            raise HTTPException(403, "Không hiển thị mật khẩu của tài khoản quản trị")
        key = _valid_saved_key(name)
        if key is None:
            raise HTTPException(404, "Chưa lưu mật khẩu của tài khoản này — bấm \"Cấp lại key\" để tạo mới")
        _audit(office, "account_reveal", op, name)
        return _json({"username": name, "password": key})

    @r.delete("/api/admin/accounts/{username}")
    def delete_account(username: str, request: Request):
        op = _admin_or_raise(request)
        name = _check_username(username)
        if name == _me_name(op):
            raise HTTPException(400, "Không thể tự xoá tài khoản của chính mình")
        _accounts_path()
        with _LOCK:
            profiles = _read_profiles_raw()
            logins = set(_login_names())
            if name not in profiles and name not in logins:
                raise HTTPException(404, "Không có tài khoản này")
            if isinstance(profiles.get(name), dict) and profiles[name].get("admin") \
                    and _admins_with_login(profiles, logins) <= {name}:
                raise HTTPException(400, "Không thể xoá quản trị viên cuối cùng")
            operator_auth.remove_operator(name)
            _store_key(name, None)
            if name in profiles:
                del profiles[name]
                _write_profiles_raw(profiles)
        _audit(office, "account_delete", op, name)
        return _json({"ok": True, "username": name})

    return r


# ---------------------------------------------------------------- HTML

_STYLE = """
:root{--ink:#1B2A41;--paper:#F6F7F4;--sheet:#FFFFFF;--text:#18202B;--muted:#5B6573;--rule:#E2E5E0;--rule-strong:#C9CEC6;--run:#1F8A7A;--run-soft:#DDF1EC;--fail:#B8473A;--fail-soft:#F6E2DE;--hold:#D9930D;--hold-soft:#FBF0D9}
@media (prefers-color-scheme:dark){:root{--ink:#0F1826;--paper:#141A22;--sheet:#1B222C;--text:#E6EAEF;--muted:#9AA6B4;--rule:#2A333F;--rule-strong:#3A4553;--run:#3FB8A4;--run-soft:#16302B;--fail:#E07A6D;--fail-soft:#3A221F;--hold:#E8A93A;--hold-soft:#3A2E17}}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--paper);color:var(--text);font:15px/1.5 system-ui,-apple-system,sans-serif}
a{color:var(--run)}
.wrap{max-width:1100px;margin:0 auto;padding:20px 16px 48px}
header{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:18px}
header h1{font-size:22px;margin:0;display:flex;align-items:center;gap:10px}
.hdr-acts{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.btn{display:inline-flex;align-items:center;gap:6px;padding:7px 13px;border:1px solid var(--rule-strong);border-radius:8px;background:var(--sheet);color:var(--text);font:inherit;font-size:14px;cursor:pointer;text-decoration:none}
.btn.primary{background:var(--ink);color:#fff;border-color:var(--ink)}
@media (prefers-color-scheme:dark){.btn.primary{background:var(--run);color:#06201b;border-color:var(--run)}}
.btn.danger{color:var(--fail);border-color:var(--fail)}
.btn.sm{padding:4px 9px;font-size:13px}
.btn:disabled{opacity:.6;cursor:wait}
.card{background:var(--sheet);border:1px solid var(--rule);border-radius:12px;padding:18px;margin-bottom:18px}
.card h2{font-size:16px;margin:0 0 12px}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:9px 8px;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-size:12.5px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.03em}
.role{display:inline-block;padding:2px 9px;border-radius:99px;font-size:12px;font-weight:600}
.role.admin{background:var(--hold-soft);color:var(--hold)}
.role.expert{background:var(--run-soft);color:var(--run)}
.role.user{background:var(--paper);color:var(--muted);border:1px solid var(--rule)}
.muted{color:var(--muted);font-size:13px}
.acts{display:flex;gap:6px;flex-wrap:wrap}
.me{font-size:12px;color:var(--muted);font-weight:500}
.pw{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.pw code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;word-break:break-all;background:var(--paper);border:1px solid var(--rule);border-radius:6px;padding:2px 6px;max-width:260px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
label{display:block;font-size:13px;font-weight:600;margin:0 0 4px}
input[type=text]{width:100%;font:inherit;padding:8px 10px;border:1px solid var(--rule-strong);border-radius:8px;background:var(--paper);color:var(--text)}
.agents{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:4px}
.agents label,.chk{font-weight:400;display:inline-flex;gap:6px;align-items:center;font-size:14px;margin:0}
.msg{margin:10px 0 0;font-size:13.5px;min-height:1.2em}
.msg.err{color:var(--fail)}.msg.ok{color:var(--run)}
dialog{border:1px solid var(--rule);border-radius:14px;background:var(--sheet);color:var(--text);padding:20px;max-width:min(560px,92vw);width:100%}
dialog::backdrop{background:rgba(10,16,26,.45)}
.key{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;word-break:break-all;background:var(--paper);border:1px solid var(--rule-strong);border-radius:8px;padding:10px;margin:10px 0}
.warn{background:var(--hold-soft);color:var(--text);border-radius:8px;padding:8px 10px;font-size:13px}
.dlg-acts{display:flex;justify-content:flex-end;gap:8px;margin-top:14px;flex-wrap:wrap}
@media (max-width:700px){
  thead{display:none}
  table,tbody,tr,td{display:block;width:100%}
  tr{border:1px solid var(--rule);border-radius:10px;padding:8px 10px;margin-bottom:10px;background:var(--paper)}
  td{border:0;padding:4px 0}
  td::before{content:attr(data-l);display:block;font-size:11.5px;color:var(--muted);text-transform:uppercase}
}
"""

FORBIDDEN_HTML = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Không có quyền · Agent Office</title>
<style>""" + _STYLE + """</style></head><body><div class="wrap"><div class="card" style="max-width:30rem;margin:12vh auto">
<h1 style="font-size:20px;margin:0 0 8px">Bạn không có quyền quản trị</h1>
<p class="muted">Trang quản lý tài khoản chỉ dành cho tài khoản quản trị.</p>
<p><a class="btn" href="/">← Về Agent Office</a></p></div></div></body></html>"""

ADMIN_HTML = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Quản lý tài khoản · Agent Office</title>
<style>""" + _STYLE + """</style></head><body><div class="wrap">
<header>
  <h1><svg width="24" height="24" viewBox="0 0 26 26" aria-hidden="true"><rect x="1" y="5" width="24" height="4" rx="2" fill="#3FB8A4"/><rect x="1" y="11" width="15" height="4" rx="2" fill="#C8D1DE"/><rect x="6" y="17" width="19" height="4" rx="2" fill="#C8D1DE"/><rect x="17" y="10" width="6" height="6" rx="1" transform="rotate(45 20 13)" fill="#D9930D"/></svg>Quản lý tài khoản</h1>
  <div class="hdr-acts"><a class="btn" href="/">← Về Agent Office</a><button class="btn" id="logoutBtn" type="button">Đăng xuất</button></div>
</header>

<section class="card">
  <h2>Tài khoản <span class="muted" id="count"></span></h2>
  <table><thead><tr><th>Tài khoản</th><th>Tên hiển thị</th><th>Mảng</th><th>Vai trò</th><th>Agent phụ trách</th><th>Mật khẩu</th><th></th></tr></thead>
  <tbody id="rows"><tr><td colspan="7" class="muted">Đang tải…</td></tr></tbody></table>
  <p class="msg" id="listMsg" role="alert"></p>
</section>

<section class="card">
  <h2 id="formTitle">Thêm tài khoản</h2>
  <form id="accForm" autocomplete="off">
    <div class="grid">
      <div><label for="fUser">Tên đăng nhập</label><input type="text" id="fUser" maxlength="64" placeholder="vd: iot2" required></div>
      <div><label for="fDisplay">Tên hiển thị</label><input type="text" id="fDisplay" maxlength="80" placeholder="vd: Chuyên gia IoT 2"></div>
      <div><label for="fNiche">Mảng</label><input type="text" id="fNiche" maxlength="64" list="niches" placeholder="vd: IoT">
        <datalist id="niches"><option value="IoT"><option value="UAV"><option value="Phần mềm/Code"><option value="Nghiên cứu/Tổng hợp"></datalist></div>
    </div>
    <div style="margin-top:12px"><label>Agent phụ trách (xác nhận nhãn định tuyến)</label><div class="agents" id="fAgents"></div></div>
    <div style="margin-top:12px"><label class="chk"><input type="checkbox" id="fAdmin"> Quản trị (xem mọi task, vào trang này)</label></div>
    <div class="dlg-acts" style="justify-content:flex-start">
      <button class="btn primary" type="submit" id="saveBtn">Tạo tài khoản</button>
      <button class="btn" type="button" id="cancelEdit" hidden>Huỷ sửa</button>
    </div>
    <p class="msg" id="formMsg" role="alert"></p>
  </form>
</section>
</div>

<dialog id="keyDlg">
  <h2 style="margin:0 0 6px;font-size:18px" id="keyTitle">Key đăng nhập</h2>
  <p class="muted" style="margin:0">Tài khoản: <b id="keyUser"></b></p>
  <div class="key" id="keyVal"></div>
  <p class="warn">Hãy gửi key cho người dùng qua kênh riêng. Tài khoản thường: xem lại được ở cột "Mật khẩu". Tài khoản quản trị: key chỉ hiện <b>một lần</b> này.</p>
  <p class="muted" id="keySelf" hidden>Bạn vừa đổi key của chính mình: phiên hiện tại sẽ hết hiệu lực, hãy đăng nhập lại bằng key mới.</p>
  <div class="dlg-acts"><button class="btn" type="button" id="copyBtn">Sao chép</button><button class="btn primary" type="button" id="closeKey">Đã lưu, đóng</button></div>
</dialog>

<script>
const $ = s => document.querySelector(s);
let STATE = {accounts: [], agents: [], me: ""};
let editing = null;
let selfRotated = false;

async function api(method, url, body) {
  const opt = {method, headers: {}, credentials: "same-origin"};
  if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  const r = await fetch(url, opt);
  let data = {};
  try { data = await r.json(); } catch (_) {}
  if (r.status === 401) { location.href = "/operator/login?next=%2Fadmin"; throw new Error("Cần đăng nhập"); }
  if (!r.ok) {
    let d = data.detail;
    if (Array.isArray(d)) d = d.map(x => x.msg || "").join("; ");
    throw new Error(d || ("Lỗi " + r.status));
  }
  return data;
}
function setMsg(el, text, ok) { el.textContent = text || ""; el.className = "msg " + (text ? (ok ? "ok" : "err") : ""); }
function td(label, child) { const c = document.createElement("td"); c.dataset.l = label; if (child instanceof Node) c.append(child); else c.textContent = child ?? ""; return c; }
function btn(text, cls, fn) { const b = document.createElement("button"); b.type = "button"; b.className = "btn sm " + (cls || ""); b.textContent = text; b.onclick = fn; return b; }
const ROLE = {admin: "Quản trị", expert: "Chuyên gia", user: "Người dùng"};

function render() {
  const tb = $("#rows");
  tb.replaceChildren();
  $("#count").textContent = "(" + STATE.accounts.length + ")";
  for (const a of STATE.accounts) {
    const tr = document.createElement("tr");
    const u = document.createElement("span");
    u.textContent = a.username;
    if (a.username === STATE.me) { const m = document.createElement("span"); m.className = "me"; m.textContent = " (bạn)"; u.append(m); }
    if (!a.has_login) { const m = document.createElement("span"); m.className = "me"; m.textContent = " · chưa có key"; u.append(m); }
    const role = document.createElement("span"); role.className = "role " + a.role; role.textContent = ROLE[a.role] || a.role;
    const acts = document.createElement("div"); acts.className = "acts";
    acts.append(btn("Sửa", "", () => startEdit(a)), btn(a.has_login ? "Cấp lại key" : "Cấp key", "", () => rotate(a)));
    if (a.username !== STATE.me) acts.append(btn("Xoá", "danger", () => del(a)));
    tr.append(td("Tài khoản", u), td("Tên hiển thị", a.display), td("Mảng", a.niche || "—"), td("Vai trò", role),
              td("Agent phụ trách", a.agents.length ? a.agents.join(", ") : "—"), td("Mật khẩu", pwCell(a)), td("", acts));
    tb.append(tr);
  }
}
function pwCell(a) {
  const box = document.createElement("div"); box.className = "pw";
  if (a.admin) { const m = document.createElement("span"); m.className = "muted"; m.textContent = "Ẩn (quản trị)"; box.append(m); return box; }
  if (!a.has_saved_password) { const m = document.createElement("span"); m.className = "muted"; m.textContent = "Chưa lưu — bấm Cấp lại key"; box.append(m); return box; }
  const code = document.createElement("code"); code.textContent = "••••••••";
  let shown = false;
  const eye = btn("👁 Hiện", "", async () => {
    if (shown) { code.textContent = "••••••••"; eye.textContent = "👁 Hiện"; shown = false; return; }
    try { const r = await api("GET", "/api/admin/accounts/" + encodeURIComponent(a.username) + "/password");
          code.textContent = r.password; eye.textContent = "Ẩn"; shown = true; }
    catch (e) { setMsg($("#listMsg"), e.message); }
  });
  const cp = btn("Sao chép", "", async () => {
    try { const r = await api("GET", "/api/admin/accounts/" + encodeURIComponent(a.username) + "/password");
          await navigator.clipboard.writeText(r.password); cp.textContent = "Đã chép"; setTimeout(() => { cp.textContent = "Sao chép"; }, 2000); }
    catch (e) { setMsg($("#listMsg"), e.message || "Không sao chép được"); }
  });
  box.append(code, eye, cp); return box;
}
function renderAgentBoxes(selected) {
  const box = $("#fAgents"); box.replaceChildren();
  for (const ag of STATE.agents) {
    const l = document.createElement("label"); const c = document.createElement("input");
    c.type = "checkbox"; c.value = ag.id; c.checked = (selected || []).includes(ag.id);
    l.append(c, document.createTextNode(" " + ag.name + " (" + ag.id + ")")); box.append(l);
  }
}
async function load() {
  try { STATE = await api("GET", "/api/admin/accounts"); render(); if (!editing) renderAgentBoxes([]); setMsg($("#listMsg"), ""); }
  catch (e) { setMsg($("#listMsg"), e.message); }
}
function startEdit(a) {
  editing = a.username;
  $("#formTitle").textContent = "Sửa tài khoản: " + a.username;
  $("#fUser").value = a.username; $("#fUser").disabled = true;
  $("#fDisplay").value = a.display || ""; $("#fNiche").value = a.niche || "";
  $("#fAdmin").checked = !!a.admin; renderAgentBoxes(a.agents);
  $("#saveBtn").textContent = "Lưu thay đổi"; $("#cancelEdit").hidden = false; setMsg($("#formMsg"), "");
  $("#accForm").scrollIntoView({behavior: "smooth"});
}
function resetForm() {
  editing = null; $("#accForm").reset(); $("#fUser").disabled = false;
  $("#formTitle").textContent = "Thêm tài khoản"; $("#saveBtn").textContent = "Tạo tài khoản"; $("#cancelEdit").hidden = true;
  renderAgentBoxes([]);
}
function showKey(user, key, self, title) {
  $("#keyTitle").textContent = title; $("#keyUser").textContent = user; $("#keyVal").textContent = key;
  $("#keySelf").hidden = !self; selfRotated = !!self; $("#keyDlg").showModal();
}
$("#closeKey").onclick = () => { $("#keyVal").textContent = ""; $("#keyDlg").close(); if (selfRotated) location.href = "/operator/login?next=%2Fadmin"; };
$("#keyDlg").addEventListener("close", () => { $("#keyVal").textContent = ""; });
$("#copyBtn").onclick = async () => {
  const t = $("#keyVal").textContent;
  try { await navigator.clipboard.writeText(t); $("#copyBtn").textContent = "Đã sao chép"; }
  catch (_) { const rg = document.createRange(); rg.selectNodeContents($("#keyVal")); const s = getSelection(); s.removeAllRanges(); s.addRange(rg); $("#copyBtn").textContent = "Đã chọn, bấm Ctrl+C"; }
  setTimeout(() => { $("#copyBtn").textContent = "Sao chép"; }, 2500);
};
$("#cancelEdit").onclick = resetForm;
$("#accForm").addEventListener("submit", async e => {
  e.preventDefault();
  const b = $("#saveBtn"); b.disabled = true; setMsg($("#formMsg"), "");
  const agents = [...document.querySelectorAll("#fAgents input:checked")].map(x => x.value);
  const body = {display: $("#fDisplay").value.trim(), niche: $("#fNiche").value.trim(), agents, admin: $("#fAdmin").checked};
  try {
    if (editing) {
      await api("PATCH", "/api/admin/accounts/" + encodeURIComponent(editing), body);
      setMsg($("#formMsg"), "Đã lưu " + editing, true); resetForm();
    } else {
      body.username = $("#fUser").value.trim();
      const r = await api("POST", "/api/admin/accounts", body);
      resetForm(); showKey(r.account.username, r.password, false, "Đã tạo tài khoản");
    }
    await load();
  } catch (err) { setMsg($("#formMsg"), err.message); }
  finally { b.disabled = false; }
});
async function rotate(a) {
  const self = a.username === STATE.me;
  if (!confirm("Cấp key mới cho '" + a.username + "'? Key cũ sẽ hết hiệu lực ngay" + (self ? " và bạn phải đăng nhập lại." : "."))) return;
  try { const r = await api("POST", "/api/admin/accounts/" + encodeURIComponent(a.username) + "/rotate"); showKey(r.username, r.password, r.self, "Key mới"); await load(); }
  catch (e) { setMsg($("#listMsg"), e.message); }
}
async function del(a) {
  if (!confirm("Xoá tài khoản '" + a.username + "'? Người này sẽ không đăng nhập được nữa.")) return;
  try { await api("DELETE", "/api/admin/accounts/" + encodeURIComponent(a.username)); setMsg($("#listMsg"), "Đã xoá " + a.username, true); await load(); }
  catch (e) { setMsg($("#listMsg"), e.message); }
}
$("#logoutBtn").onclick = async () => { try { await fetch("/api/operator/logout", {method: "POST"}); } catch (_) {} location.href = "/operator/login"; };
load();
</script></body></html>"""
