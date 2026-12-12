"""Login to an Agent Office Gateway (accounts + keys issued by the admin) for agent_office_cli.

`agent_office_cli login` asks for the gateway URL, the account name and the key, checks them with
`POST /v1/login` and stores them in `~/.agent_office/credentials.json` (mode 0600; `AO_CLI_USER_DIR` overrides the
directory). After login, model calls go to the gateway (unless `AO_OLLAMA_URL` points elsewhere) with
`Authorization: Bearer <key>` and `X-AO-User: <account>`. The key is never printed or logged.

Installed packages (npm/.deb launcher) set `AO_CLI_REQUIRE_LOGIN=1`: the CLI then refuses to run tasks until a login
exists. The real enforcement is on the gateway, which rejects calls without a valid, unrevoked key.
For CI, `AO_CLI_GATEWAY_URL` + `AO_CLI_GATEWAY_USER` + `AO_CLI_GATEWAY_KEY` replace the credentials file.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

KEY_RE = re.compile(r"^aok_[0-9a-f]{8}_[A-Za-z0-9_\-]{20,128}$")


class LoginError(RuntimeError):
    pass


def _user_dir() -> Path:
    return Path(os.environ.get("AO_CLI_USER_DIR") or (Path.home() / ".agent_office")).expanduser()


def credentials_path() -> Path:
    return _user_dir() / "credentials.json"


def load_credentials() -> dict[str, str] | None:
    env = {k: os.environ.get(f"AO_CLI_GATEWAY_{k.upper()}", "").strip() for k in ("url", "user", "key")}
    if all(env.values()):
        return {"gateway_url": env["url"].rstrip("/"), "username": env["user"], "key": env["key"]}
    p = credentials_path()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not (isinstance(d, dict) and d.get("gateway_url") and d.get("username") and d.get("key")):
        return None
    return {"gateway_url": str(d["gateway_url"]).rstrip("/"), "username": str(d["username"]), "key": str(d["key"])}


def save_credentials(gateway_url: str, username: str, key: str) -> Path:
    p = credentials_path()
    p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(p.parent, 0o700)
    except OSError:
        pass
    tmp = p.with_suffix(".tmp")
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump({"gateway_url": gateway_url.rstrip("/"), "username": username, "key": key}, fh)
    os.replace(tmp, p)
    os.chmod(p, 0o600)
    return p


def delete_credentials() -> bool:
    try:
        credentials_path().unlink()
        return True
    except FileNotFoundError:
        return False


def auth_headers_for(url: str) -> dict[str, str]:
    """Gateway headers when `url` is the logged-in gateway; {} for any other endpoint (keys never leak elsewhere)."""
    c = load_credentials()
    u = (url or "").rstrip("/")
    if not c or not (u == c["gateway_url"] or u.startswith(c["gateway_url"] + "/")):
        return {}
    return {"Authorization": f"Bearer {c['key']}", "X-AO-User": c["username"]}


def login_required() -> bool:
    return os.environ.get("AO_CLI_REQUIRE_LOGIN") == "1"


_CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def clean(text: Any, limit: int = 300) -> str:
    """Server-supplied text without terminal control characters (no escape-sequence injection)."""
    return _CTRL.sub("", str(text))[:limit]


def _private_host(host: str) -> bool:
    import ipaddress
    if host in ("localhost",) or host.endswith(".ts.net"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip in ipaddress.ip_network("100.64.0.0/10")


def _check_url(url: str) -> str:
    """https:// anywhere; plain http:// only to loopback, private LAN or Tailscale (WireGuard-encrypted) hosts, so the
    key is never sent in clear text over the Internet. No userinfo, path, query or fragment."""
    url = (url or "").strip().rstrip("/")
    m = re.match(r"^(https?)://([A-Za-z0-9.\-]+|\[[0-9A-Fa-f:]+\])(?::(\d{1,5}))?$", url)
    if not m:
        raise LoginError("Gateway URL không hợp lệ (ví dụ http://100.64.0.10:21480 hoặc https://gw.example.com)")
    if m.group(1) == "http" and not _private_host(m.group(2).strip("[]").lower()):
        raise LoginError("Gateway qua Internet phải dùng https:// (http:// chỉ cho localhost/LAN/Tailscale)")
    return url


def login(gateway_url: str, username: str, key: str, timeout: float = 15.0) -> dict[str, Any]:
    url = _check_url(gateway_url)
    username, key = username.strip(), key.strip()
    if not KEY_RE.match(key):
        raise LoginError("Key sai định dạng (phải có dạng aok_xxxxxxxx_...)")
    try:
        r = httpx.post(url + "/v1/login", json={"username": username, "key": key}, timeout=timeout)
    except httpx.HTTPError as exc:
        raise LoginError(f"Không kết nối được gateway {url}: {type(exc).__name__}") from None
    try:
        data = r.json()
    except ValueError:
        data = {}
    if r.status_code != 200 or not data.get("ok"):
        raise LoginError(f"Đăng nhập thất bại ({r.status_code}): {clean(data.get('error') or r.text, 200)}")
    save_credentials(url, username, key)
    return data


def whoami(timeout: float = 15.0) -> dict[str, Any]:
    c = load_credentials()
    if not c:
        raise LoginError("Chưa đăng nhập. Chạy: agent_office_cli login")
    try:
        r = httpx.get(c["gateway_url"] + "/v1/whoami", headers=auth_headers_for(c["gateway_url"]), timeout=timeout)
    except httpx.HTTPError as exc:
        raise LoginError(f"Không kết nối được gateway {c['gateway_url']}: {type(exc).__name__}") from None
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code != 200:
        raise LoginError(f"Gateway từ chối ({r.status_code}): {clean(data.get('error', ''))}. Chạy lại: agent_office_cli login")
    return {**data, "gateway_url": c["gateway_url"]}
