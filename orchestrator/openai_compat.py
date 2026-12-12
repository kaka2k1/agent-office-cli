"""OpenAI-compatible chat backend (OpenRouter by default) for the iot_agent runner.

Opt-in with AO_IOT_AGENT_PROVIDER=openrouter. The agent loop keeps speaking the Ollama /api/chat dialect; this module
converts the request (tool-call ids, JSON-string arguments) and maps the reply back to the Ollama shape
({"message": {...}, "done_reason", "eval_count", "prompt_eval_count"}).

Key: env OPENROUTER_API_KEY, else the file AO_OPENROUTER_KEY_FILE (default ~/.config/agent_office/openrouter.key,
a path agents are denied by policy.py). The key is never logged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import httpx

DEFAULT_BASE = "https://openrouter.ai/api/v1"


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    path = Path(os.environ.get("AO_OPENROUTER_KEY_FILE", "~/.config/agent_office/openrouter.key")).expanduser()
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def to_openai_messages(messages: list[dict]) -> list[dict]:
    """Ollama-style history -> OpenAI chat messages (assistant tool_calls get ids, tool replies reference them)."""
    out: list[dict] = []
    pending: list[str] = []
    n = 0
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                n += 1
                cid = f"call_{n}"
                args = fn.get("arguments", {})
                calls.append({"id": cid, "type": "function", "function": {
                    "name": fn.get("name", ""),
                    "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
            pending = [c["id"] for c in calls]
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif role == "tool":
            if pending:
                out.append({"role": "tool", "tool_call_id": pending.pop(0), "content": str(m.get("content", ""))})
            else:   # orphan observation: keep the information as a user turn
                out.append({"role": "user", "content": f"[{m.get('tool_name', 'tool')}] {m.get('content', '')}"})
        else:
            pending = []
            out.append({"role": role or "user", "content": str(m.get("content") or "")})
    return out


def from_openai_response(data: dict) -> dict:
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments") or "{}"
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"_raw": args}
        calls.append({"function": {"name": fn.get("name", ""), "arguments": args}})
    usage = data.get("usage") or {}
    return {"message": {"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls},
            "done_reason": choice.get("finish_reason"), "eval_count": usage.get("completion_tokens"),
            "prompt_eval_count": usage.get("prompt_tokens"), "provider_model": data.get("model")}


def chat(model: str, messages: list[dict], tools: list[dict], options: dict, timeout: float = 300,
         transport: httpx.BaseTransport | None = None) -> dict:
    key = api_key()
    if not key:
        raise RuntimeError("Thiếu key OpenRouter: đặt OPENROUTER_API_KEY hoặc file ~/.config/agent_office/openrouter.key")
    body: dict = {"model": model, "messages": to_openai_messages(messages), "tools": tools,
                  "temperature": options.get("temperature", 0.2), "max_tokens": options.get("num_predict", 3072)}
    if os.environ.get("AO_OPENROUTER_REASONING", "1") == "1":
        body["reasoning"] = {"enabled": True}
    base = os.environ.get("AO_OPENAI_BASE_URL", DEFAULT_BASE).rstrip("/")
    with httpx.Client(timeout=timeout, transport=transport) as client:
        r = client.post(f"{base}/chat/completions", json=body,
                        headers={"Authorization": f"Bearer {key}", "X-Title": "agent-office-iot"})
        r.raise_for_status()
        data = r.json()
    if data.get("error"):
        raise httpx.HTTPStatusError(f"OpenRouter error: {str(data['error'])[:200]}", request=r.request, response=r)
    return from_openai_response(data)
