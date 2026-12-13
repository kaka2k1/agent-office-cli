"""Record provider counts only, without storing chat text or raw visitor IDs."""
import hashlib
import json
import logging
import os
import sqlite3

import httpx
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=4)
def _store(path):
    from .cli_users_admin import CliUserStore
    return CliUserStore(path)


def _deliver(path, event):
    # Prefer one configured collector. A timeout can occur after the server commits.
    remote = os.getenv("AO_CLI_AUTH_URL", "").strip().rstrip("/")
    key = os.getenv("AO_USAGE_INTERNAL_KEY", "").strip()
    if remote and key:
        try:
            response = httpx.post(remote + "/v1/cli-auth/usage", json=event,
                                  headers={"x-ao-internal-key": key}, timeout=1.5)
            response.raise_for_status()
            return
        except httpx.ConnectError:
            logging.getLogger(__name__).warning("Usage collector unreachable, recording locally")
        except httpx.HTTPError:
            logging.getLogger(__name__).warning("Could not confirm remote usage receipt")
            return
    _store(path).record_usage(**event)


def account_for(owner, *, named_operator=False):
    """Only a server-authenticated named operator can opt into shared CLI accounting."""
    if named_operator and owner.startswith("op_") and owner not in {"op_env", "op_legacy"}:
        login = owner[3:]
        try:
            mapping = json.loads(os.environ.get("AO_UI_USAGE_ACCOUNTS", "{}"))
        except ValueError:
            mapping = {}
        target = mapping.get(login) if isinstance(mapping, dict) else None
        if isinstance(target, str) and 2 <= len(target) <= 80 and all(
            c.isalnum() or c in "._-@" for c in target
        ):
            return target.lower()
        return "operator:" + login.lower()
    return "web:" + hashlib.sha256(str(owner).encode()).hexdigest()[:16]


def record_web_usage(owner, payload, db_path, *, named_operator=False):
    try:
        configured = os.getenv("AO_CLI_USERS_DB")
        if not configured and Path(db_path).resolve() != Path(__file__).resolve().parents[1] / "data/agent_office.db":
            return
        path = Path(configured).expanduser() if configured else Path.home() / ".agent-office/cli_users.db"
        if not path.is_file():
            return
        name = account_for(owner, named_operator=named_operator)
        for row in payload.get("candidates") or [payload]:
            usage = row.get("usage")
            if not isinstance(usage, dict):
                usage = {}
            if not usage and not row.get("model"):
                continue
            _deliver(path, dict(username=name, source="ui", model=row.get("model") or "",
                counts_complete=all(usage.get(k) is not None for k in ("prompt_tokens", "completion_tokens")),
                prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=usage.get("completion_tokens", 0),
                latency_ms=row.get("latency_ms") or 0, ok=bool(row.get("ok", True)) and not row.get("blocked")))
    except (OSError, sqlite3.Error, TypeError, ValueError, OverflowError):
        logging.getLogger(__name__).warning("Web usage could not be recorded")
