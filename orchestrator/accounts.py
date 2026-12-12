"""Account metadata loader (``AO_ACCOUNTS_FILE``) for niche display, admin visibility, and route-expert scopes.

This module only maps verified operator credentials to display names, niche labels, admin flags, and
domain-scoped agent lists. It never stores or exposes tokens or password hashes; credential verification
remains solely in :mod:`orchestrator.operator_auth`.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

_CACHE_LOCK = threading.Lock()
_CACHE_KEY: tuple[str, int, int] | None = None
_CACHE_DATA: dict[str, dict[str, Any]] = {}


def accounts_file() -> Path | None:
    """Return configured ``AO_ACCOUNTS_FILE`` path, or ``None`` when unset."""
    raw = os.environ.get("AO_ACCOUNTS_FILE", "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def _normalize_accounts(raw: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key, val in raw.items():
        name = str(key or "").strip()
        if not name or not isinstance(val, dict):
            continue
        display = str(val.get("display") or name).strip() or name
        niche_raw = val.get("niche")
        niche = str(niche_raw).strip() if isinstance(niche_raw, str) and niche_raw.strip() else None
        admin = bool(val.get("admin", False))
        agents_raw = val.get("agents")
        agents: list[str] = []
        if isinstance(agents_raw, (list, tuple)):
            seen: set[str] = set()
            for item in agents_raw:
                aid = str(item or "").strip()
                if aid and aid not in seen:
                    seen.add(aid)
                    agents.append(aid)
        out[name] = {
            "username": name,
            "display": display,
            "niche": niche,
            "admin": admin,
            "agents": agents,
        }
    return out


def invalidate_cache() -> None:
    """Drop the cached accounts file (call after writing it; mtime may not change within one tick)."""
    global _CACHE_KEY, _CACHE_DATA
    with _CACHE_LOCK:
        _CACHE_KEY = None
        _CACHE_DATA = {}


def load_accounts() -> dict[str, dict[str, Any]]:
    """Load account definitions from ``AO_ACCOUNTS_FILE``, cached by ``(path, mtime_ns, size)``."""
    global _CACHE_KEY, _CACHE_DATA
    path = accounts_file()
    if path is None:
        return {}
    try:
        st = path.stat()
    except OSError:
        return {}
    if not path.is_file():
        return {}
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    with _CACHE_LOCK:
        if _CACHE_KEY == key:
            return _CACHE_DATA
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    parsed = _normalize_accounts(raw)
    with _CACHE_LOCK:
        _CACHE_KEY = key
        _CACHE_DATA = parsed
    return parsed


def _verified_name(operator: Any) -> str | None:
    if operator is None:
        return None
    if hasattr(operator, "verified") or hasattr(operator, "credential"):
        if not getattr(operator, "verified", False):
            return None
        cred = getattr(operator, "credential", None)
        name = str(cred or "").strip()
        return name or None
    if isinstance(operator, str):
        name = operator.strip()
        return name or None
    return None


def account_info(operator: Any) -> dict[str, Any] | None:
    """Return normalized account metadata for a verified operator, or ``None`` if absent/unverified."""
    name = _verified_name(operator)
    if not name:
        return None
    entry = load_accounts().get(name)
    if entry is None:
        return None
    return {
        "username": entry["username"],
        "display": entry["display"],
        "niche": entry["niche"],
        "admin": entry["admin"],
        "agents": list(entry["agents"]),
    }


def is_admin(operator: Any) -> bool:
    """Return ``True`` only when ``operator`` is a verified account with ``admin: true``."""
    info = account_info(operator)
    return bool(info and info.get("admin"))


def expert_agents(operator: Any) -> list[str]:
    """Return configured agent IDs for a verified domain-expert account (empty list otherwise)."""
    info = account_info(operator)
    if not info:
        return []
    return list(info.get("agents") or [])
