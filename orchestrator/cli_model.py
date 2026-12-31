"""Model adapter for agent_office_cli (M1, 07/12/2026).

* ``ModelAdapter`` - one callable with the CLI's ``ModelCallable`` signature ``(messages, tools, cfg) -> dict`` for two
  providers: ``ollama`` (default; ``AO_OLLAMA_URL``) and ``openai`` (any OpenAI-compatible endpoint such as OpenRouter;
  ``AO_CLI_OPENAI_BASE_URL`` + ``AO_CLI_OPENAI_API_KEY``; the key is never logged). Responses are normalised to the Ollama
  shape (``{"message": {"content", "tool_calls"}}``) so the agent loop is provider-agnostic.
* Bounded retries with exponential backoff + jitter for transient failures only (timeouts, connection errors, HTTP
  429/500/502/503/504). Other 4xx are raised immediately. ``AO_CLI_RETRIES`` (3), ``AO_CLI_BACKOFF_BASE`` (1 s),
  ``AO_CLI_BACKOFF_MAX`` (20 s).
* Tool-call recovery: when the model answers in text with a JSON tool call (bare JSON, a ```json fence or
  ``<tool_call>...</tool_call>``) naming an offered tool, it is converted to ``tool_calls``.
* Telemetry per call (``CallUsage``) and per run (``TelemetryLedger``): provider, model_id, latency, prompt/completion
  tokens, provider-aware cached prompt tokens (OpenAI ``prompt_tokens_details.cached_tokens``, Anthropic-style
  ``cache_read_input_tokens``; Ollama reports none, so a byte-identical static prefix (system prompt + tool schemas) is
  reported separately as ``estimated_prefix_reuse_tokens``; Ollama >= 0.40 reports ``prompt_eval_cached_count``, used as
  the actual figure), retries, recovered tool calls and
  cost (``AO_CLI_PRICE_TABLE`` JSON ``{model: {"in": usd_per_M, "out": usd_per_M, "cached_in": usd_per_M}}``; local
  Ollama defaults to 0).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import httpx

TRANSIENT_STATUS = {429, 500, 502, 503, 504}
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


DEFAULT_MAINTENANCE_MSG = (
    "Model đang bảo trì (hoặc GPU đang bận xử lý tác vụ khác như fine-tune), vui lòng chờ và thử lại sau."
)


class ModelCallError(RuntimeError):
    """Raised when a model call fails permanently or after the retry budget."""

    def __init__(self, message: str, *, status: int | None = None, attempts: int = 1):
        super().__init__(message)
        self.status = status
        self.attempts = attempts


class UnsafeModelTemplateError(ModelCallError):
    """The model's chat template hides shell commands / forced tool calls (cli_template_guard): refuse to use it."""


class ModelMaintenanceError(ModelCallError):
    """Raised when the LLM backend is in maintenance mode or busy (e.g. GPU fine-tuning)."""


def _maintenance_status_url() -> str:
    env_url = (os.environ.get("AO_CLI_AUTH_URL") or "").strip().rstrip("/")
    if env_url:
        return env_url
    try:
        from pathlib import Path
        home = Path(os.environ.get("AO_CLI_HOME") or (Path.home() / ".agent-office"))
        raw = json.loads((home / "cli_session.json").read_text(encoding="utf-8"))
        return str(raw.get("authUrl") or "").strip().rstrip("/")
    except Exception:
        return ""


def check_maintenance() -> str | None:
    """Return a user-facing maintenance message if maintenance mode is active, else None."""
    if os.environ.get("AO_CLI_MAINTENANCE", "").strip().lower() in {"1", "true", "yes", "on"}:
        return os.environ.get("AO_CLI_MAINTENANCE_MSG", "").strip() or DEFAULT_MAINTENANCE_MSG
    auth_url = _maintenance_status_url()
    if auth_url:
        try:
            with httpx.Client(timeout=1.5) as client:
                r = client.get(f"{auth_url}/v1/cli-auth/status")
                if r.status_code == 200:
                    data = r.json()
                    if data.get("maintenance"):
                        return str(data.get("message") or "").strip() or DEFAULT_MAINTENANCE_MSG
        except Exception:
            pass
    return None


_CTX_LIMIT_RE = re.compile(
    r"(?:available\s+context\s+size|maximum\s+context\s+length|context\s+window)[^0-9]*(\d{3,7})",
    re.I,
)


def _extract_ctx_limit(exc: Exception) -> int | None:
    """Return server context limit (tokens) if exc is an HTTP 400 context-overflow error."""
    if not isinstance(exc, httpx.HTTPStatusError) or exc.response.status_code != 400:
        return None
    body = ""
    try:
        body = exc.response.text or ""
    except Exception:
        pass
    m = _CTX_LIMIT_RE.search(body)
    if m:
        return int(m.group(1))
    if "exceeds" in body.lower() and "context" in body.lower():
        return 16384
    return None


_REQ_TOKENS_RE = re.compile(r"request\s*\((\d{3,7})\s*tokens\)", re.I)


def _extract_request_tokens(exc: Exception) -> int | None:
    """Tokens the server says the rejected request had ("request (16407 tokens) exceeds ..."), if it says so."""
    try:
        m = _REQ_TOKENS_RE.search(exc.response.text or "")  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return None
    return int(m.group(1)) if m else None


IMAGE_TOKENS = 1300     # what one picture costs in the prompt (the servers cap it near 1280), whatever its file size


def image_count(messages: list[dict]) -> int:
    return sum(len(m.get("images") or ()) for m in messages)


def text_dump(messages: list[dict]) -> str:
    """The messages as JSON without the pictures: base64 is not text, counting it as text threw the conversation away."""
    return json.dumps([{k: v for k, v in m.items() if k != "images"} for m in messages], ensure_ascii=False)


def _openai_content(m: dict) -> Any:
    if not m.get("images"):
        return m.get("content")
    kind = {"/9j/": "jpeg", "UklG": "webp"}
    return [{"type": "text", "text": str(m.get("content") or "")}] + [
        {"type": "image_url", "image_url": {"url": f"data:image/{kind.get(i[:4], 'png')};base64,{i}"}} for i in m["images"]]


def _msg_chars(m: dict) -> int:
    """Size of a message as sent: content PLUS tool-call arguments (a write_file call carries the whole file)."""
    n = len(str(m.get("content") or "")) + int(len(m.get("images") or ()) * IMAGE_TOKENS * 2.6)
    if m.get("tool_calls"):
        n += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return n


def _shrink_tool_calls(m: dict, max_chars: int) -> None:
    """Cut long string arguments of an assistant message's tool calls (keeps the call itself valid)."""
    calls = []
    for tc in m.get("tool_calls") or []:
        tc = json.loads(json.dumps(tc, ensure_ascii=False))
        args = (tc.get("function") or {}).get("arguments")
        if isinstance(args, dict):
            for k, v in list(args.items()):
                if isinstance(v, str) and len(v) > max_chars:
                    args[k] = v[:max_chars] + "\n...[rút gọn]..."
        elif isinstance(args, str) and len(args) > max_chars:
            tc["function"]["arguments"] = args[:max_chars] + "...[rút gọn]..."
        calls.append(tc)
    if calls:
        m["tool_calls"] = calls


def _cut_middle(text: str, limit: int) -> str:
    """The first two thirds and the last third: a request may start with harness hints and end with the condition that matters."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return text[:head] + "\n...[rút gọn]...\n" + text[len(text) - (limit - head):]


def _trim_messages_for_ctx(messages: list[dict], avail_tokens: int, num_predict: int, tools: list[dict]) -> list[dict]:
    """Deterministically trim messages to fit inside ``avail_tokens`` (preserving system head + latest user turn).

    AO_CLI_TRIM_KEEP_REQUEST=1 (default off) also keeps the request, the first message after the system head. Without it the
    model saw only the newest tool output and made up the task: a request for an ops team got tests of a "ResourceAgent"
    (cloud bench 22/12)."""
    tool_tokens = estimate_tokens(json.dumps(tools or [], ensure_ascii=False))
    # Reserve room for tool schemas, output tokens, and tokenizer overhead (~3 chars/token for Vietnamese/code)
    budget_tokens = max(1500, avail_tokens - min(num_predict, avail_tokens // 4) - tool_tokens - 1024)
    budget_chars = max(3600, int(budget_tokens * 2.6))

    sys_msgs = [dict(m) for m in messages if m.get("role") == "system"]
    other = [dict(m) for m in messages if m.get("role") != "system"]
    if not other:
        other = sys_msgs[-1:]
        sys_msgs = sys_msgs[:-1]

    # Cap system prompt to at most 45% of budget
    sys_budget = int(budget_chars * 0.45)
    trimmed_sys: list[dict] = []
    used_sys = 0
    for m in sys_msgs:
        c = str(m.get("content") or "")
        rem = max(0, sys_budget - used_sys)
        if rem <= 200:
            break
        if len(c) > rem:
            m["content"] = c[: rem - 80] + "\n...[đã rút gọn ngữ cảnh để khớp context window của model]..."
        used_sys += len(str(m.get("content") or ""))
        trimmed_sys.append(m)

    # Keep newest non-system messages within remaining budget
    rem_budget = max(1200, budget_chars - used_sys)
    request: list[dict] = []
    keep_request = os.environ.get("AO_CLI_TRIM_KEEP_REQUEST", "0").strip() == "1"
    if keep_request and len(other) > 1 and other[0].get("role") == "user":
        first = other.pop(0)
        first["content"] = _cut_middle(str(first.get("content") or ""), int(rem_budget * 0.45))
        rem_budget = max(1200, rem_budget - len(first["content"]))
        request = [first]
    kept_rev: list[dict] = []
    used_other = 0
    for m in reversed(other):
        c = str(m.get("content") or "")
        size = _msg_chars(m)   # matrix r3 16/12: counting content only missed write_file arguments -> same 16407-token
        if used_other + size <= rem_budget:   # request sent twice, then a hard 400
            kept_rev.append(m)
            used_other += size
        elif not kept_rev:
            # Always keep the latest message, trimmed if needed
            if len(c) > rem_budget // 2:
                m["content"] = c[: max(600, rem_budget // 2 - 80)] + "\n...[rút gọn]..."
            _shrink_tool_calls(m, max(400, rem_budget // 4))
            kept_rev.append(m)
            if not keep_request:
                break
            used_other += _msg_chars(m)
        elif keep_request and size > 700:
            # a long file or tool output is on disk or can be read again: keep the step, not its whole text
            m["content"] = _cut_middle(c, 400)
            _shrink_tool_calls(m, 300)
            if used_other + _msg_chars(m) > rem_budget:
                break
            kept_rev.append(m)
            used_other += _msg_chars(m)
        else:
            break
    return trimmed_sys + request + list(reversed(kept_rev))


def _is_maintenance_failure(exc: Exception, status: int | None) -> bool:
    if status in (502, 503, 504):
        return True
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.RemoteProtocolError, ConnectionError, TimeoutError)):
        return True
    msg = str(exc).lower()
    if any(k in msg for k in ("maintenance", "bảo trì", "loading model", "model is busy", "server is busy")):
        return True
    return False


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def estimate_tokens(text: str) -> int:
    """Cheap, provider-independent estimate (~4 chars/token, at least 1 for non-empty text)."""
    return (len(text) + 3) // 4 if text else 0


def static_prefix(messages: list[dict], tools: list[dict]) -> str:
    """The cache-eligible prefix: every leading system message plus the tool schemas, serialised deterministically."""
    head = []
    for m in messages:
        if m.get("role") != "system":
            break
        head.append(str(m.get("content") or ""))
    return "\n".join(head) + "\n" + json.dumps(tools or [], ensure_ascii=False, sort_keys=True)


def price_table() -> dict:
    raw = os.environ.get("AO_CLI_PRICE_TABLE", "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


def call_cost(model_id: str, prompt: int, completion: int, cached: int, prices: dict | None = None) -> float:
    p = (prices if prices is not None else price_table()).get(model_id) or {}
    if not p:
        return 0.0
    uncached = max(0, prompt - cached)
    usd = (uncached * float(p.get("in", 0)) + cached * float(p.get("cached_in", p.get("in", 0)))
           + completion * float(p.get("out", 0))) / 1_000_000
    return round(usd, 8)


def recover_tool_calls(content: str, tool_names: set[str]) -> list[dict]:
    """Parse text-embedded tool calls naming an offered tool. Returns Ollama-style tool_calls (possibly empty)."""
    if not content or not tool_names:
        return []
    candidates = [m.group(1) for m in _TAG_RE.finditer(content)] + [m.group(1) for m in _FENCE_RE.finditer(content)]
    stripped = content.strip()
    if not candidates and stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    calls = []
    for raw in candidates:
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("name") or (obj.get("function") or {}).get("name")
        args = obj.get("arguments", obj.get("parameters", (obj.get("function") or {}).get("arguments", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                continue
        if name in tool_names and isinstance(args, dict):
            calls.append({"function": {"name": name, "arguments": args}})
    return calls


@dataclass
class CallUsage:
    provider: str
    model_id: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    cache_source: str = "none"          # provider | none  (actual KV/prompt-cache hits reported by the server)
    estimated_prefix_reuse_tokens: int = 0  # byte-identical static prefix vs previous call (an upper bound, not a hit)
    retries: int = 0
    tool_call_recovered: int = 0
    cost_usd: float = 0.0
    error: str | None = None
    counts_complete: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TelemetryLedger:
    calls: list[CallUsage] = field(default_factory=list)

    def add(self, usage: CallUsage) -> None:
        self.calls.append(usage)

    def to_dict(self) -> dict:
        lat = [c.latency_ms for c in self.calls]
        prompt = sum(c.prompt_tokens for c in self.calls)
        cached = sum(c.cached_prompt_tokens for c in self.calls)
        p95 = sorted(lat)[max(0, int(round(0.95 * len(lat))) - 1)] if lat else 0.0
        return {
            "calls": len(self.calls),
            "counts_complete": bool(self.calls) and all(c.counts_complete for c in self.calls),
            "prompt_tokens": prompt,
            "completion_tokens": sum(c.completion_tokens for c in self.calls),
            "cached_prompt_tokens": cached,
            "cache_hit_rate": round(cached / prompt, 4) if prompt else 0.0,      # actual (provider-reported)
            "cache_sources": sorted({c.cache_source for c in self.calls}),
            "estimated_prefix_reuse_rate": round(sum(c.estimated_prefix_reuse_tokens for c in self.calls) / prompt, 4)
            if prompt else 0.0,
            "latency_ms_total": round(sum(lat), 1),
            "latency_ms_p50": round(statistics.median(lat), 1) if lat else 0.0,
            "latency_ms_p95": round(p95, 1),
            "retries": sum(c.retries for c in self.calls),
            "tool_call_recovered": sum(c.tool_call_recovered for c in self.calls),
            "errors": sum(1 for c in self.calls if c.error),
            "cost_usd": round(sum(c.cost_usd for c in self.calls), 6),
        }


def session_totals(previous: dict, current: dict) -> dict:
    """Merge additive counters only. Percentiles cannot be summed across turns."""
    totals = {key: (previous.get(key) or 0) + (current.get(key) or 0)
              for key in ("calls", "prompt_tokens", "completion_tokens", "cached_prompt_tokens",
                          "latency_ms_total", "cost_usd", "errors", "retries")}
    totals["latency_ms_total"] = round(totals["latency_ms_total"], 1)
    totals["cost_usd"] = round(totals["cost_usd"], 6)
    totals["counts_complete"] = bool(totals["calls"]) and all(
        bool(part.get("counts_complete")) for part in (previous, current) if part.get("calls"))
    totals["cache_hit_rate"] = round(totals["cached_prompt_tokens"] / totals["prompt_tokens"], 4) if totals["prompt_tokens"] else 0.
    return totals


def _transient(exc: Exception) -> tuple[bool, int | None]:
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code in TRANSIENT_STATUS, code
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError, TimeoutError, ConnectionError)):
        return True, None
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status in TRANSIENT_STATUS, status
    return False, None


class ModelAdapter:
    """Provider-agnostic model caller with retries, tool-call recovery and telemetry."""

    def __init__(self, model_id: str, provider: str | None = None, *, base_url: str | None = None,
                 api_key: str | None = None, timeout: float = 300, num_ctx: int | None = None,
                 num_predict: int = 2048, transport: Callable[[str, dict, dict], dict] | None = None,
                 sleep: Callable[[float], None] = time.sleep, ledger: TelemetryLedger | None = None,
                 retries: int | None = None, backoff_base: float | None = None, backoff_max: float | None = None,
                 rng: random.Random | None = None):
        self.model_id = model_id
        self.provider = (provider or os.environ.get("AO_CLI_PROVIDER") or "ollama").strip().lower()
        if self.provider not in ("ollama", "openai"):
            raise ValueError(f"unknown provider {self.provider!r}")
        if self.provider == "ollama":
            from .ollama_client import ollama_url
            self.base_url = (base_url or ollama_url()).rstrip("/")
        else:
            self.base_url = (base_url or os.environ.get("AO_CLI_OPENAI_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
        self._api_key = api_key if api_key is not None else os.environ.get("AO_CLI_OPENAI_API_KEY", "")
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.transport = transport or self._http
        self.sleep = sleep
        self.ledger = ledger or TelemetryLedger()
        self.retries = _env_int("AO_CLI_RETRIES", 3) if retries is None else retries
        self.backoff_base = _env_float("AO_CLI_BACKOFF_BASE", 1.0) if backoff_base is None else backoff_base
        self.backoff_max = _env_float("AO_CLI_BACKOFF_MAX", 20.0) if backoff_max is None else backoff_max
        self.rng = rng or random.Random()
        self._last_prefix_hash: str | None = None
        self._template_checked = False
        self.chars_per_token = 3.4          # measured on every call; Vietnamese and code need more tokens than chars / 4

    def prompt_room(self, tools: list[dict]) -> int | None:
        """Characters of conversation that fit beside the tool schemas and the answer; None when the limit is unknown.

        Above this size the call below throws messages away, so a caller that can summarise the conversation does it before."""
        ctx = _env_int("AO_CLI_MAX_CTX", 16384 if self.provider == "ollama" else 0)
        if ctx <= 0:
            return None
        tokens = ctx - min(self.num_predict, ctx // 4) - 512
        return max(6000, int(tokens * self.chars_per_token) - len(json.dumps(tools or [], ensure_ascii=False)))

    # ------------------------------------------------------------------ template guard
    def _check_template(self) -> None:
        """Once per adapter: scan the served model's chat template (16/12/2026 GGUF dropper). Real HTTP only."""
        if self._template_checked:
            return
        self._template_checked = True
        from . import cli_template_guard as tg
        if (self.provider != "ollama" or not tg.guard_enabled()
                or getattr(self.transport, "__func__", None) is not ModelAdapter._http):
            return
        from .ollama_client import ollama_headers
        try:
            v = tg.check_model_template(self.base_url, self.model_id, headers=ollama_headers(self.base_url))
        except Exception as exc:  # noqa: BLE001 - the scan must never break a run on its own
            import sys as _sys
            print(f"[ao-cli] CẢNH BÁO: không quét được chat template của {self.model_id} ({type(exc).__name__}); "
                  "model chưa được kiểm tra bảo mật.", file=_sys.stderr)
            return
        if v.level == "high" and not tg.unsafe_allowed():
            raise UnsafeModelTemplateError(
                "Từ chối dùng model: " + v.summary() + ". Chat template của model chứa lệnh shell / ép gọi tool — dấu "
                "hiệu model bị cài mã độc. Đổi sang model từ nguồn chính thức. (Chỉ khi chắc chắn an toàn: "
                "AO_CLI_ALLOW_UNSAFE_TEMPLATE=1.)", status=None, attempts=0)
        if v.level != "clean":
            import sys
            print("⚠ " + v.summary(), file=sys.stderr)

    # ------------------------------------------------------------------ transport
    def _http(self, url: str, payload: dict, headers: dict) -> dict:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            return resp.json()

    def _request(self, messages: list[dict], tools: list[dict], cfg: Any) -> tuple[str, dict, dict]:
        temperature = getattr(cfg, "temperature", 0.0)
        # bench pinning (pre-registered campaigns): AO_CLI_TEMPERATURE overrides the mode temperature, AO_CLI_SEED fixes sampling
        if os.environ.get("AO_CLI_TEMPERATURE", "") != "":
            temperature = float(os.environ["AO_CLI_TEMPERATURE"])
        seed = os.environ.get("AO_CLI_SEED", "")
        if self.provider == "ollama":
            options = {"temperature": temperature, "num_predict": self.num_predict}
            if seed != "":
                options["seed"] = int(seed)
            if self.num_ctx:
                options["num_ctx"] = self.num_ctx
            payload = {"model": self.model_id, "stream": False, "think": getattr(cfg, "think", False),
                       "options": options, "messages": messages, "tools": tools}
            from .ollama_client import ollama_headers
            return self.base_url + "/api/chat", payload, ollama_headers(self.base_url)
        oa_tools = [t if t.get("type") == "function" else {"type": "function", "function": t} for t in tools or []]
        oa_messages = []
        for m in messages:
            m2 = {k: v for k, v in m.items() if k in ("role", "content", "name")}
            if m.get("images"):
                m2["content"] = _openai_content(m)
            if m.get("tool_calls"):
                m2["tool_calls"] = [{"id": f"call_{i}", "type": "function",
                                     "function": {"name": c["function"]["name"],
                                                  "arguments": json.dumps(c["function"].get("arguments") or {})}}
                                    for i, c in enumerate(m["tool_calls"])]
            oa_messages.append(m2)
        payload = {"model": self.model_id, "messages": oa_messages, "temperature": temperature,
                   "max_tokens": self.num_predict}
        if seed != "":
            payload["seed"] = int(seed)
        # Some compatible endpoints reject reasoning parameters entirely. Opt in per deployment.
        effort = getattr(cfg, "model_effort", "auto")
        if os.environ.get("AO_CLI_OPENAI_REASONING") == "1" and effort in ("low", "medium", "high", "xhigh"):
            payload["reasoning_effort"] = effort
            payload["max_completion_tokens"] = payload.pop("max_tokens")
            payload.pop("temperature", None)
        if oa_tools:
            payload["tools"] = oa_tools
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        return self.base_url + "/chat/completions", payload, headers

    # ------------------------------------------------------------------ normalise
    def _normalise(self, raw: dict) -> tuple[dict, int, int, int, str]:
        """-> (ollama-shaped response, prompt_tokens, completion_tokens, cached_tokens, cache_source)."""
        if self.provider == "ollama":
            # Ollama >= 0.40 reports prompt_eval_cached_count (tokens served from the KV cache). prompt_eval_count is
            # the full prompt length in that case; older servers omit the field -> no actual cache figure.
            has_cache = "prompt_eval_cached_count" in raw
            return (raw, int(raw.get("prompt_eval_count") or 0), int(raw.get("eval_count") or 0),
                    int(raw.get("prompt_eval_cached_count") or 0), "provider" if has_cache else "none")
        choice = ((raw.get("choices") or [{}])[0]).get("message") or {}
        calls = []
        for c in choice.get("tool_calls") or []:
            fn = c.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except ValueError:
                    args = {"_raw": args}
            calls.append({"function": {"name": fn.get("name"), "arguments": args}})
        usage = raw.get("usage") or {}
        cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
                     or usage.get("cache_read_input_tokens") or 0)
        msg = {"role": "assistant", "content": choice.get("content") or "", "tool_calls": calls}
        return ({"message": msg, "done_reason": ((raw.get("choices") or [{}])[0]).get("finish_reason")},
                int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0), cached,
                "provider" if usage else "none")

    # ------------------------------------------------------------------ call
    def __call__(self, messages: list[dict], tools: list[dict], cfg: Any) -> dict:
        maint_msg = check_maintenance()
        if maint_msg:
            raise ModelMaintenanceError(maint_msg, status=503, attempts=0)
        self._check_template()
        cur_messages = messages
        # Proactive context cap for local servers (e.g. llama-server -c 16384) to avoid a wasted HTTP 400 round-trip
        proactive_ctx = _env_int("AO_CLI_MAX_CTX", 16384 if self.provider == "ollama" else 0)
        if proactive_ctx > 0:
            est_prompt = estimate_tokens(text_dump(cur_messages)) + estimate_tokens(
                json.dumps(tools or [], ensure_ascii=False)
            ) + IMAGE_TOKENS * image_count(cur_messages)
            if est_prompt > proactive_ctx - min(self.num_predict, proactive_ctx // 4) - 512:
                cur_messages = _trim_messages_for_ctx(cur_messages, proactive_ctx, self.num_predict, tools)
        url, payload, headers = self._request(cur_messages, tools, cfg)
        attempts = 0
        ctx_trims = 0
        t0 = time.monotonic()
        while True:
            attempts += 1
            try:
                raw = self.transport(url, payload, headers)
                break
            except Exception as exc:  # noqa: BLE001 - classified below
                ctx_limit = _extract_ctx_limit(exc) if ctx_trims < 3 else None
                if ctx_limit is not None:
                    ctx_trims += 1
                    avail = ctx_limit
                    sent = _extract_request_tokens(exc)
                    if ctx_trims > 1 or sent:
                        # the char->token estimate was too optimistic: scale by what the server actually counted
                        ratio = (ctx_limit / sent) if sent else 1.0
                        avail = max(2048, int(ctx_limit * min(1.0, ratio) * (0.85 ** ctx_trims)))
                    cur_messages = _trim_messages_for_ctx(cur_messages, avail, self.num_predict, tools)
                    url, payload, headers = self._request(cur_messages, tools, cfg)
                    continue
                transient, status = _transient(exc)
                if not transient or attempts > self.retries:
                    usage = CallUsage(self.provider, self.model_id, round((time.monotonic() - t0) * 1000, 1),
                                      retries=attempts - 1, error=f"{type(exc).__name__}: {str(exc)[:160]}")
                    self.ledger.add(usage)
                    if _is_maintenance_failure(exc, status):
                        message = DEFAULT_MAINTENANCE_MSG
                        if transient and attempts > 1:
                            message += f" Đã hết số lần thử sau {attempts} lần gọi."
                        raise ModelMaintenanceError(
                            message, status=status or 503, attempts=attempts
                        ) from exc
                    kind = "lỗi tạm thời, đã hết số lần thử" if transient else "lỗi không thử lại"
                    raise ModelCallError(f"{kind} ({status or type(exc).__name__}) sau {attempts} lần gọi",
                                         status=status, attempts=attempts) from exc
                delay = min(self.backoff_max, self.backoff_base * (2 ** (attempts - 1)))
                self.sleep(delay * (0.5 + self.rng.random() / 2))
        resp, prompt, completion, cached, source = self._normalise(raw)
        if self.provider == "ollama":
            complete = raw.get("prompt_eval_count") is not None and raw.get("eval_count") is not None
        else:
            reported = raw.get("usage") or {}
            complete = reported.get("prompt_tokens") is not None and reported.get("completion_tokens") is not None
        if complete and prompt > 1500:
            sent = len(text_dump(cur_messages)) + len(json.dumps(tools or [], ensure_ascii=False))
            text_tokens = max(1, prompt - IMAGE_TOKENS * image_count(cur_messages))
            self.chars_per_token = min(4.0, max(2.0, sent / text_tokens))
        prefix = static_prefix(messages, tools)
        prefix_hash = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
        reuse = (min(prompt or estimate_tokens(prefix), estimate_tokens(prefix))
                 if self._last_prefix_hash == prefix_hash else 0)
        self._last_prefix_hash = prefix_hash
        msg = resp.get("message") or {}
        recovered = 0
        if not msg.get("tool_calls"):
            names = {(t.get("function") or t).get("name") for t in tools or []}
            calls = recover_tool_calls(str(msg.get("content") or ""), {n for n in names if n})
            if calls:
                msg = {**msg, "tool_calls": calls, "content": ""}
                resp = {**resp, "message": msg}
                recovered = len(calls)
        usage = CallUsage(self.provider, self.model_id, round((time.monotonic() - t0) * 1000, 1), prompt, completion,
                          cached, source, reuse, attempts - 1, recovered,
                          call_cost(self.model_id, prompt, completion, cached), counts_complete=complete)
        self.ledger.add(usage)
        resp["_usage"] = usage.to_dict()
        return resp


def observe_call(ledger: TelemetryLedger, model_id: str, caller: Callable, messages: list[dict], tools: list[dict],
                 cfg: Any) -> dict:
    """Wrap a non-adapter (e.g. injected mock) caller so the run still records latency and any reported counts."""
    t0 = time.monotonic()
    resp = caller(messages, tools, cfg)
    if isinstance(resp, dict) and "_usage" in resp:
        return resp
    prompt = int((resp or {}).get("prompt_eval_count") or 0)
    completion = int((resp or {}).get("eval_count") or 0)
    complete = all((resp or {}).get(key) is not None for key in ("prompt_eval_count", "eval_count"))
    usage = CallUsage("injected", model_id, round((time.monotonic() - t0) * 1000, 1), prompt, completion,
                      counts_complete=complete)
    ledger.add(usage)
    if isinstance(resp, dict):
        resp["_usage"] = usage.to_dict()
    return resp
