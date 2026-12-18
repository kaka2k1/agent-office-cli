"""Multi-provider LLM adapter for Agent Office CLI (Ollama, OpenAI-compatible, Anthropic, Gemini)
with multimodal image payload support, role-based model routing, and optional token streaming.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Callable

PROVIDERS = ("ollama", "openai", "anthropic", "gemini")


@dataclass(frozen=True)
class ProviderConfig:
    provider: str
    model: str
    base_url: str
    api_key: str = ""
    timeout_s: float = 120.0


def resolve_role_model(default_model: str, role: str = "main") -> str:
    """Optional role-based model routing (AO_PLAN_MODEL, AO_FAST_MODEL, AO_VISION_MODEL)."""
    env_map = {
        "plan": "AO_PLAN_MODEL",
        "fast": "AO_FAST_MODEL",
        "explore": "AO_FAST_MODEL",
        "vision": "AO_VISION_MODEL",
    }
    key = env_map.get((role or "main").lower())
    if key and os.environ.get(key, "").strip():
        return os.environ[key].strip()
    return default_model


def build_provider_config(
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    role: str = "main",
) -> ProviderConfig:
    prov = (provider or os.environ.get("AO_CLI_PROVIDER") or "ollama").strip().lower()
    if prov not in PROVIDERS:
        raise ValueError(f"Unsupported provider '{prov}'. Choose from: {', '.join(PROVIDERS)}")
    default_urls = {
        "ollama": os.environ.get("AO_OLLAMA_URL", "http://127.0.0.1:11434"),
        "openai": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "anthropic": os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"),
        "gemini": os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
    }
    default_keys = {
        "ollama": os.environ.get("AO_GATEWAY_API_KEY", ""),
        "openai": os.environ.get("OPENAI_API_KEY", ""),
        "anthropic": os.environ.get("ANTHROPIC_API_KEY", ""),
        "gemini": os.environ.get("GEMINI_API_KEY", ""),
    }
    chosen_model = resolve_role_model((model or os.environ.get("AO_CLI_MODEL") or "qwen4-unsloth:35b-a3b-iq4xs").strip(), role)
    return ProviderConfig(
        provider=prov,
        model=chosen_model,
        base_url=(base_url or default_urls[prov]).rstrip("/"),
        api_key=(api_key if api_key is not None else default_keys[prov]).strip(),
    )


def format_multimodal_message(role: str, text: str, images_b64: list[str] | None, provider: str) -> dict[str, Any]:
    """Build a provider-native multimodal chat message when base64 images are attached."""
    imgs = [x for x in (images_b64 or []) if x]
    if not imgs:
        return {"role": role, "content": text}
    if provider == "ollama":
        return {"role": role, "content": text, "images": imgs}
    if provider == "openai":
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for b64 in imgs:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        return {"role": role, "content": content}
    if provider == "anthropic":
        content = [{"type": "text", "text": text}]
        for b64 in imgs:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}})
        return {"role": role, "content": content}
    if provider == "gemini":
        parts: list[dict[str, Any]] = [{"text": text}]
        for b64 in imgs:
            parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})
        return {"role": "user" if role == "user" else "model", "parts": parts}
    return {"role": role, "content": text}


def call_provider_chat(
    cfg: ProviderConfig,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    stream_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Unified chat completion call returning normalized {'content', 'tool_calls', 'usage', 'provider'}."""
    import httpx

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if cfg.provider == "ollama":
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        payload: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "stream": bool(stream_cb),
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if tools:
            payload["tools"] = tools
        with httpx.Client(timeout=cfg.timeout_s) as client:
            if stream_cb:
                chunks: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                usage: dict[str, int] = {}
                with client.stream("POST", f"{cfg.base_url}/api/chat", headers=headers, json=payload) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        obj = json.loads(line)
                        msg = obj.get("message") or {}
                        piece = msg.get("content") or ""
                        if piece:
                            chunks.append(piece)
                            stream_cb(piece)
                        if msg.get("tool_calls"):
                            tool_calls.extend(msg["tool_calls"])
                        if obj.get("done"):
                            usage = {
                                "prompt_tokens": int(obj.get("prompt_eval_count") or 0),
                                "completion_tokens": int(obj.get("eval_count") or 0),
                            }
                return {"content": "".join(chunks), "tool_calls": tool_calls, "usage": usage, "provider": "ollama"}
            r = client.post(f"{cfg.base_url}/api/chat", headers=headers, json=payload)
            r.raise_for_status()
            d = r.json()
            msg = d.get("message") or {}
            return {
                "content": msg.get("content") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "usage": {"prompt_tokens": int(d.get("prompt_eval_count") or 0), "completion_tokens": int(d.get("eval_count") or 0)},
                "provider": "ollama",
            }

    if cfg.provider == "openai":
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"
        payload = {"model": cfg.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if tools:
            payload["tools"] = tools
        with httpx.Client(timeout=cfg.timeout_s) as client:
            r = client.post(f"{cfg.base_url}/chat/completions", headers=headers, json=payload)
            r.raise_for_status()
            d = r.json()
        choice = (d.get("choices") or [{}])[0].get("message") or {}
        content = choice.get("content") or ""
        if stream_cb and content:
            stream_cb(content)
        u = d.get("usage") or {}
        return {
            "content": content,
            "tool_calls": choice.get("tool_calls") or [],
            "usage": {"prompt_tokens": int(u.get("prompt_tokens") or 0), "completion_tokens": int(u.get("completion_tokens") or 0)},
            "provider": "openai",
        }

    if cfg.provider == "anthropic":
        headers["x-api-key"] = cfg.api_key
        headers["anthropic-version"] = "2023-06-01"
        sys_parts = [m["content"] for m in messages if m.get("role") == "system" and isinstance(m.get("content"), str)]
        user_msgs = [m for m in messages if m.get("role") != "system"]
        payload = {"model": cfg.model, "max_tokens": max_tokens, "temperature": temperature, "messages": user_msgs}
        if sys_parts:
            payload["system"] = "\n\n".join(sys_parts)
        with httpx.Client(timeout=cfg.timeout_s) as client:
            r = client.post(f"{cfg.base_url}/messages", headers=headers, json=payload)
            r.raise_for_status()
            d = r.json()
        blocks = d.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        if stream_cb and text:
            stream_cb(text)
        u = d.get("usage") or {}
        return {
            "content": text,
            "tool_calls": [b for b in blocks if b.get("type") == "tool_use"],
            "usage": {"prompt_tokens": int(u.get("input_tokens") or 0), "completion_tokens": int(u.get("output_tokens") or 0)},
            "provider": "anthropic",
        }

    if cfg.provider == "gemini":
        url = f"{cfg.base_url}/models/{cfg.model}:generateContent"
        if cfg.api_key:
            headers["x-goog-api-key"] = cfg.api_key
        contents = []
        for m in messages:
            if "parts" in m:
                contents.append(m)
            else:
                role = "model" if m.get("role") == "assistant" else "user"
                contents.append({"role": role, "parts": [{"text": str(m.get("content") or "")}]})
        payload = {"contents": contents, "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}}
        with httpx.Client(timeout=cfg.timeout_s) as client:
            r = client.post(url, headers=headers, json=payload)
            r.raise_for_status()
            d = r.json()
        cand = (d.get("candidates") or [{}])[0]
        parts = ((cand.get("content") or {}).get("parts") or [])
        text = "".join(p.get("text", "") for p in parts if "text" in p)
        if stream_cb and text:
            stream_cb(text)
        um = d.get("usageMetadata") or {}
        return {
            "content": text,
            "tool_calls": [],
            "usage": {"prompt_tokens": int(um.get("promptTokenCount") or 0), "completion_tokens": int(um.get("candidatesTokenCount") or 0)},
            "provider": "gemini",
        }

    raise ValueError(f"Unsupported provider: {cfg.provider}")
