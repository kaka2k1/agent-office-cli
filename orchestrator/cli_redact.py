"""Secret redaction utilities for agent_office_cli transcripts and outputs."""
from __future__ import annotations

import os
import re
from typing import Any

_REDACTED_TAG_RE = re.compile(r"\[REDACTED:[a-z0-9_]+\]")

_SENSITIVE_ENV_NAME_RE = re.compile(r"(?:KEY|TOKEN|SECRET|PASSWORD)", re.IGNORECASE)
_MIN_ENV_SECRET_LEN = 8

# Order matters: more specific token/key formats run before generic ones.
_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
)
_AUTH_BEARER_RE = re.compile(
    r"(?i)(\bAuthorization[\"']?\s*:\s*[\"']?Bearer\s+)([^\s\"';,\r\n]+)"
)
_URL_PASSWORD_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:\s/@\"'<>`]*:)([^@\s\"'<>`]+)(@)"
)
_ANTHROPIC_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])sk-ant-[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_-])"
)
_OPENROUTER_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])sk-or-[A-Za-z0-9_-]{12,}(?![A-Za-z0-9_-])"
)
_OPENAI_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])sk-(?:(?:proj|svcacct|admin|live|test|user)-[A-Za-z0-9_-]{12,}|[A-Za-z0-9]{20,}|(?=[A-Za-z0-9_-]*[0-9])[A-Za-z0-9_-]{20,})(?![A-Za-z0-9_-])"
)
_GITHUB_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})(?![A-Za-z0-9_])"
)
_AWS_ACCESS_KEY_RE = re.compile(
    r"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])"
)
_GOOGLE_API_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{20,}(?![A-Za-z0-9_-])"
)
_SLACK_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_-])xox[baprs]-[0-9A-Za-z-]{10,}(?![A-Za-z0-9_-])"
)
_AO_GATEWAY_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])aok_[0-9a-f]{8}_[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"
)
_JWT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}(?![A-Za-z0-9_-])"
)

_MISC_TOKEN_RE = re.compile(   # security audit 16/12: HF, npm, Tailscale, Stripe, GitLab, Telegram bot tokens
    r"(?<![A-Za-z0-9_-])(?:hf_[A-Za-z0-9]{30,}|npm_[A-Za-z0-9]{30,}|tskey-(?:auth|api|client)-[A-Za-z0-9-]{16,}|"
    r"(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}|glpat-[A-Za-z0-9_-]{20,}|[0-9]{8,10}:AA[A-Za-z0-9_-]{30,}|"
    # audit 16/12 (2): Discord bot tokens, Slack tokens, Azure storage AccountKey, PEM bodies without BEGIN/END lines
    r"[MN][A-Za-z0-9_-]{23,25}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,38})(?![A-Za-z0-9_-])"
    r"|(?<=AccountKey=)[A-Za-z0-9+/]{40,}={0,2}|(?:(?<=\"key\":\")|(?<=\"key\": \"))[0-9a-f]{32}(?![0-9a-f])|(?m:^[A-Za-z0-9+/]{64}$(?:\n^[A-Za-z0-9+/]{16,64}={0,2}$){2,})"
)

_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("service_token", _MISC_TOKEN_RE),
    ("anthropic_key", _ANTHROPIC_KEY_RE),
    ("openrouter_key", _OPENROUTER_KEY_RE),
    ("openai_key", _OPENAI_KEY_RE),
    ("github_token", _GITHUB_TOKEN_RE),
    ("aws_access_key", _AWS_ACCESS_KEY_RE),
    ("google_api_key", _GOOGLE_API_KEY_RE),
    ("slack_token", _SLACK_TOKEN_RE),
    ("jwt", _JWT_RE),
    ("agent_office_key", _AO_GATEWAY_KEY_RE),
)

_AWS_SECRET_KV_RE = re.compile(
    r"(?im)"
    r"(?P<prefix>(?:^|(?<=[\s,{(\[]))(?:export[ \t]+)?(?:[\"']?)aws_secret_access_key(?:[\"']?)[ \t]*(?:[:=])[ \t]*)"
    r"(?P<val>\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^\s,;}\])\r\n]+)"
)

_GENERIC_KV_RE = re.compile(
    r"(?im)"
    r"(?P<prefix>(?:^|(?<=[\s,{(\[]))(?:export[ \t]+)?(?P<kq>[\"']?)(?P<key>(?:[A-Za-z0-9_-]*[-_])?(?:password|passwd|pass|pwd|secret(?:[-_]key)?|token|api[-_]?key|sk|private[-_]?key))(?P=kq)[ \t]*(?P<sep>[:=])(?![=><])[ \t]*)"
    r"(?P<val>\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^\r\n,;}\])]+)"
)

_DICT_SENSITIVE_KEY_RE = re.compile(
    r"^(?:[a-z0-9_-]*[-_])?(password|passwd|secret(?:[-_]key)?|token|api[-_]?key|aws_secret_access_key|access_key|private_key)$",
    re.IGNORECASE,
)

_RESERVED_NON_SECRETS = frozenset({
    "none", "null", "nil", "true", "false", "undefined", "nan", "inf",
    "str", "int", "float", "bool", "bytes", "list", "dict", "set", "tuple",
    "any", "object", "string", "number", "boolean", "array",
    "optional", "required", "empty", "default", "unknown", "redacted",
    "...", "***",
})

_ENV_PLACEHOLDER_RE = re.compile(r"^\$\{?[A-Za-z_][A-Za-z0-9_]*\}?$")
_PURE_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z_]*$")
_DOTTED_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_ENV_UPPER_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


def _normalize_kind(key_name: str) -> str:
    low = key_name.lower().replace("-", "_")
    if "aws_secret_access_key" in low:
        return "aws_secret_key"
    if "api_key" in low or "apikey" in low:
        return "api_key"
    if "password" in low:
        return "password"
    if "passwd" in low:
        return "passwd"
    if "secret" in low:
        return "secret"
    if "token" in low:
        return "token"
    return "secret"


def _is_placeholder(val: str) -> bool:
    stripped = val.strip()
    if not stripped:
        return True
    if "[REDACTED:" in stripped:
        return True
    if _ENV_PLACEHOLDER_RE.match(stripped):
        return True
    if stripped.lower() in _RESERVED_NON_SECRETS:
        return True
    if set(stripped) <= {"*"}:
        return True
    return False


def _should_redact_unquoted_kv(key: str, sep: str, prefix: str, raw_val: str) -> str | None:
    """Return cleaned unquoted value to redact, or None if it looks like code/non-secret."""
    val = raw_val
    comment_match = re.search(r"[ \t]+#.*$", val)
    if comment_match:
        val = val[: comment_match.start()]
    val = val.strip()
    if len(val) < 3 or _is_placeholder(val):
        return None
    # Reject code expressions: function calls, indexing, braces, operators, spaces, variable refs.
    if any(ch in val for ch in ("(", ")", "[", "]", "{", "}", ";", ",", " ", "\t", "?", "<", ">")):
        return None
    if val.startswith("$"):
        return None
    if any(op in val for op in ("==", "!=", "<=", ">=", "->", "=>")):
        return None
    if _DOTTED_IDENTIFIER_RE.match(val):
        return None

    # Tight `.env` assignment (no whitespace around `=`, UPPER_SNAKE_CASE key) accepts opaque literals.
    is_env_tight = (
        sep == "="
        and _ENV_UPPER_KEY_RE.match(key) is not None
        and not prefix.endswith((" ", "\t"))
        and "= " not in prefix
        and " =" not in prefix
    )
    if _PURE_IDENTIFIER_RE.match(val) and not is_env_tight:
        # e.g. `token = raw_token` or `token: AuthToken` in source code.
        return None
    return val


def _apply_outside_redacted(text: str, transform) -> tuple[str, int]:
    """Apply `transform(segment) -> (new_segment, count)` only outside existing [REDACTED:...] tags."""
    parts: list[str] = []
    pos = 0
    total = 0
    for m in _REDACTED_TAG_RE.finditer(text):
        if m.start() > pos:
            new_seg, c = transform(text[pos : m.start()])
            parts.append(new_seg)
            total += c
        parts.append(m.group(0))
        pos = m.end()
    if pos < len(text):
        new_seg, c = transform(text[pos:])
        parts.append(new_seg)
        total += c
    return "".join(parts), total


def _redact_env_literals(text: str) -> tuple[str, int]:
    """Redact literal values of sensitive environment variables (length >= 8)."""
    secrets: list[str] = []
    seen: set[str] = set()
    for name, val in os.environ.items():
        if not _SENSITIVE_ENV_NAME_RE.search(name):
            continue
        if not isinstance(val, str) or len(val) < _MIN_ENV_SECRET_LEN:
            continue
        if not val.strip() or "[REDACTED:" in val:
            continue
        if val not in seen:
            seen.add(val)
            secrets.append(val)
    if not secrets:
        return text, 0

    secrets.sort(key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(s) for s in secrets))

    def _sub_segment(seg: str) -> tuple[str, int]:
        return pattern.subn("[REDACTED:env_secret]", seg)

    return _apply_outside_redacted(text, _sub_segment)


def redact(text: str) -> tuple[str, int]:
    """Redact secrets from `text`, returning `(redacted_text, replacement_count)`."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if not text:
        return text, 0

    count = 0

    # 1. PEM private key blocks.
    text, n = _PEM_PRIVATE_KEY_RE.subn("[REDACTED:pem_private_key]", text)
    count += n

    # 2. Authorization: Bearer <token>.
    def _sub_bearer(m: re.Match[str]) -> str:
        nonlocal count
        tok = m.group(2)
        if tok.startswith("[REDACTED:"):
            return m.group(0)
        count += 1
        return f"{m.group(1)}[REDACTED:bearer_token]"

    text = _AUTH_BEARER_RE.sub(_sub_bearer, text)

    # 3. Connection strings / URLs with embedded password (`scheme://user:pass@`).
    def _sub_url_pw(m: re.Match[str]) -> str:
        nonlocal count
        pw = m.group(2)
        if pw.startswith("[REDACTED:"):
            return m.group(0)
        count += 1
        return f"{m.group(1)}[REDACTED:url_password]{m.group(3)}"

    text = _URL_PASSWORD_RE.sub(_sub_url_pw, text)

    # 4. Known prefixed tokens & JWTs.
    for kind, pat in _TOKEN_PATTERNS:
        text, n = pat.subn(f"[REDACTED:{kind}]", text)
        count += n

    # 5. AWS secret access key assignments.
    def _sub_aws_secret(m: re.Match[str]) -> str:
        nonlocal count
        prefix = m.group("prefix")
        raw_val = m.group("val")
        if (raw_val.startswith('"') and raw_val.endswith('"')) or (
            raw_val.startswith("'") and raw_val.endswith("'")
        ):
            quote = raw_val[0]
            inner = raw_val[1:-1]
            if _is_placeholder(inner):
                return m.group(0)
            count += 1
            return f"{prefix}{quote}[REDACTED:aws_secret_key]{quote}"
        cleaned = _should_redact_unquoted_kv("aws_secret_access_key", "=", prefix, raw_val)
        if cleaned is None:
            return m.group(0)
        suffix = raw_val[len(cleaned) :]
        count += 1
        return f"{prefix}[REDACTED:aws_secret_key]{suffix}"

    text = _AWS_SECRET_KV_RE.sub(_sub_aws_secret, text)

    # 6. Config / env key = value pairs (`password|passwd|secret|token|api_key`).
    def _sub_kv(m: re.Match[str]) -> str:
        nonlocal count
        prefix = m.group("prefix")
        key = m.group("key")
        sep = m.group("sep")
        raw_val = m.group("val")
        kind = _normalize_kind(key)

        if (raw_val.startswith('"') and raw_val.endswith('"')) or (
            raw_val.startswith("'") and raw_val.endswith("'")
        ):
            quote = raw_val[0]
            inner = raw_val[1:-1]
            if _is_placeholder(inner):
                return m.group(0)
            count += 1
            return f"{prefix}{quote}[REDACTED:{kind}]{quote}"

        # Check line isn't a Python comparison/walrus or preceded by `=`/`!`/`<`/`:`
        cleaned = _should_redact_unquoted_kv(key, sep, prefix, raw_val)
        if cleaned is None:
            return m.group(0)
        # Preserve trailing comment/whitespace if any after the cleaned token.
        idx = raw_val.find(cleaned)
        leading = raw_val[:idx]
        trailing = raw_val[idx + len(cleaned) :]
        count += 1
        return f"{prefix}{leading}[REDACTED:{kind}]{trailing}"

    text = _GENERIC_KV_RE.sub(_sub_kv, text)

    # 7. Literal sensitive environment variable values.
    text, n = _redact_env_literals(text)
    count += n

    return text, count


def _redact_dict_value(key: str, val: str) -> str:
    redacted_val, n = redact(val)
    if key.lower() == "authorization":
        m = re.match(r"^(Bearer\s+)([^\s]+)$", redacted_val, re.IGNORECASE)
        if m and not m.group(2).startswith("[REDACTED:"):
            return f"{m.group(1)}[REDACTED:bearer_token]"
        return redacted_val

    m_key = _DICT_SENSITIVE_KEY_RE.match(key)
    if m_key and n == 0 and not _is_placeholder(redacted_val):
        kind = _normalize_kind(key)
        return f"[REDACTED:{kind}]"
    return redacted_val


def redact_obj(obj: Any) -> Any:
    """Recursively redact secrets inside dicts/lists/tuples/strings (returns a new structure)."""
    if isinstance(obj, str):
        return redact(obj)[0]
    if isinstance(obj, list):
        return [redact_obj(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(redact_obj(item) for item in obj)
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            new_k = redact(k)[0] if isinstance(k, str) else k
            if isinstance(v, str) and isinstance(k, str):
                out[new_k] = _redact_dict_value(k, v)
            else:
                out[new_k] = redact_obj(v)
        return out
    return obj


__all__ = ["redact", "redact_obj"]
