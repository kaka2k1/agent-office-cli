"""Operator authentication for human-only endpoints (approval decisions, task changes, audit log).

Credentials (never given to agent processes):
* env ``AO_OPERATOR_TOKEN`` (server process only) -> one *shared* credential ``env``; the operator label comes
  from ``AO_OPERATOR_ID`` or header ``X-AO-Operator-Id`` (free text, NOT an identity proof);
* token file ``AO_OPERATOR_TOKEN_FILE`` (default ``~/.config/agent_office/operator_token``, mode 0600) with one
  line per named operator: ``<name>:sha256:<hex>``. Only the SHA-256 of each token is stored, so an agent that
  manages to read the file learns nothing usable. A legacy single plaintext line is still accepted (credential
  ``legacy``) and ``python -m orchestrator.operator_auth harden`` rewrites it as a hash.

Manage operators (prints the new token ONCE, stores only its hash)::

    .venv/bin/python -m orchestrator.operator_auth add vi.nguyen
    .venv/bin/python -m orchestrator.operator_auth list | remove <name> | harden

Clients prove they are an operator with header ``X-AO-Operator: <token>`` or the HttpOnly cookie
``ao_operator`` set by ``POST /api/operator/login``. ``require_operator`` returns an :class:`OperatorId`
(a ``str`` label with ``.credential`` and ``.verified``): two-person rules compare ``credential``, never the
free-text label.

Limit (honest): agents run as the same OS user. Hash-only storage removes the token from disk, the policy denies
commands that touch the token path / DB / ``/proc/*/environ``, and ``AO_SANDBOX=bwrap`` (orchestrator/sandbox.py)
hides the config dir and DB at OS level; without bwrap a determined agent with unapproved code execution could
still tamper with the SQLite DB directly.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sys
from pathlib import Path

from fastapi import HTTPException, Request

HEADER = "x-ao-operator"
ID_HEADER = "x-ao-operator-id"
COOKIE = "ao_operator"
_ENV_PREFIXES = ("AO_OPERATOR",)
_NAME_RE = re.compile(r"^[A-Za-z0-9_.@-]{1,64}$")
_LINE_RE = re.compile(r"^([A-Za-z0-9_.@-]{1,64}):sha256:([0-9a-f]{64})$")


class OperatorId(str):
    """Operator label (what is recorded as ``decided_by``) plus the credential that proved it."""

    credential: str
    verified: bool

    def __new__(cls, label: str, credential: str, verified: bool):
        obj = super().__new__(cls, label)
        obj.credential = credential
        obj.verified = verified
        return obj


def token_file() -> Path:
    return Path(os.environ.get("AO_OPERATOR_TOKEN_FILE",
                               Path.home() / ".config" / "agent_office" / "operator_token")).expanduser()


def _digest(token: str) -> str:
    return hashlib.sha256(token.strip().encode()).hexdigest()


def _read_entries() -> list[tuple[str, str, str]]:
    """[(name, kind, value)] with kind 'sha256' (value = hex digest) or 'plain' (legacy plaintext)."""
    f = token_file()
    if not f.is_file():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _LINE_RE.match(line)
        if m:
            out.append((m.group(1), "sha256", m.group(2)))
        else:
            out.append(("legacy", "plain", line))
    return out


def _write_entries(entries: list[tuple[str, str, str]]) -> None:
    f = token_file()
    f.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    lines = [f"{n}:sha256:{v}" if k == "sha256" else v for n, k, v in entries]
    tmp = f.with_suffix(".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    os.replace(tmp, f)


def add_operator(name: str) -> str:
    """Create (or rotate) a named operator; returns the plaintext token (shown once, never stored)."""
    if not _NAME_RE.match(name or "") or name in ("env", "legacy"):
        raise ValueError("tên người vận hành chỉ gồm chữ, số, . _ - @ (tối đa 64), không dùng env/legacy")
    tok = secrets.token_urlsafe(32)
    entries = [e for e in _read_entries() if e[0] != name]
    entries.append((name, "sha256", _digest(tok)))
    _write_entries(entries)
    return tok


def remove_operator(name: str) -> bool:
    entries = _read_entries()
    kept = [e for e in entries if e[0] != name]
    _write_entries(kept)
    return len(kept) != len(entries)


def harden() -> int:
    """Rewrite legacy plaintext lines as hashes. Returns how many lines were converted."""
    entries, n = [], 0
    for name, kind, value in _read_entries():
        if kind == "plain":
            entries.append((name, "sha256", _digest(value)))
            n += 1
        else:
            entries.append((name, kind, value))
    if n:
        _write_entries(entries)
    return n


def has_operators() -> bool:
    return bool(os.environ.get("AO_OPERATOR_TOKEN", "").strip()) or bool(_read_entries())


def identify(candidate: str | None) -> tuple[str, bool] | None:
    """Return (credential, verified) for a valid token, else None. Constant-time per entry."""
    if not candidate or not candidate.strip():
        return None
    cand = candidate.strip()
    env_tok = os.environ.get("AO_OPERATOR_TOKEN", "").strip()
    found = None
    if env_tok and hmac.compare_digest(cand.encode(), env_tok.encode()):
        found = ("env", False)
    cd = _digest(cand)
    for name, kind, value in _read_entries():
        ok = hmac.compare_digest(cd if kind == "sha256" else cand, value)
        if ok and found is None:
            found = (name, kind == "sha256")
    return found


def check_token(candidate: str | None) -> bool:
    return identify(candidate) is not None


def operator_from_request(request: Request) -> OperatorId:
    """401 without credential, 403 with a wrong one, 503 when no operator is configured at all."""
    cand = request.headers.get(HEADER) or request.cookies.get(COOKIE)
    if not cand:
        if not has_operators():
            raise HTTPException(503, "Chưa cấu hình người vận hành: chạy "
                                     "`.venv/bin/python -m orchestrator.operator_auth add <tên>`")
        raise HTTPException(401, "Cần token người vận hành (X-AO-Operator hoặc đăng nhập /operator/login)")
    who = identify(cand)
    if who is None:
        raise HTTPException(403, "Token người vận hành sai")
    credential, verified = who
    if verified or credential == "legacy":
        label = credential
    else:  # shared env token: label is a free-text audit hint only
        label = (request.headers.get(ID_HEADER) or os.environ.get("AO_OPERATOR_ID") or "operator").strip()[:64]
        label = label or "operator"
    return OperatorId(label, credential, verified)


def require_operator(request: Request) -> OperatorId:
    """FastAPI dependency (see operator_from_request)."""
    return operator_from_request(request)


def agent_env(base: dict | None = None, **extra: str) -> dict:
    """Environment for any agent-side process: copies ``base`` (default os.environ) minus operator secrets."""
    env = {k: v for k, v in (base if base is not None else os.environ).items()
           if not k.upper().startswith(_ENV_PREFIXES)}
    env.update(extra)
    return env


def _cli(argv: list[str]) -> int:
    if not argv or argv[0] not in ("add", "remove", "list", "harden"):
        print(__doc__)
        return 2
    cmd = argv[0]
    if cmd == "add" and len(argv) == 2:
        tok = add_operator(argv[1])
        print(f"Người vận hành '{argv[1]}' — token (chỉ hiện 1 lần, file chỉ lưu SHA-256):\n{tok}")
    elif cmd == "remove" and len(argv) == 2:
        print("đã xoá" if remove_operator(argv[1]) else "không có")
    elif cmd == "list":
        for name, kind, _ in _read_entries():
            print(f"{name}\t{'hash' if kind == 'sha256' else 'PLAINTEXT (chạy harden)'}")
        print(f"file: {token_file()}")
    elif cmd == "harden":
        print(f"đã chuyển {harden()} dòng plaintext sang SHA-256")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
