"""Ollama endpoint helper shared by the harness (routing, specialist strategies, eval CLI).

`orchestrator.iot.LocalModel` (safety-owned file, not edited) hardcodes http://127.0.0.1:11434. The harness reads
AO_OLLAMA_URL (default the same address) and re-points the client, so behaviour is identical unless the env is set.
Tests monkeypatch `LocalModel.call`, which this helper does not bypass.
"""
import os

import httpx

DEFAULT_URL = "http://127.0.0.1:11434"


def ollama_url() -> str:
    """AO_OLLAMA_URL, else the gateway of an `agent_office_cli login`, else the local default."""
    env = os.environ.get("AO_OLLAMA_URL", "").rstrip("/")
    if env:
        return env
    from .cli_auth import load_credentials
    creds = load_credentials()
    return creds["gateway_url"] if creds else DEFAULT_URL


def ollama_headers(url: str) -> dict[str, str]:
    """Auth headers for `url` when it is the logged-in Agent Office Gateway; {} otherwise."""
    from .cli_auth import auth_headers_for
    return auth_headers_for(url)


def open_model(timeout: float = 240, url: str | None = None):
    """`url` overrides AO_OLLAMA_URL for one caller (e.g. the iot_agent runner on a remote GPU host)."""
    from .iot import LocalModel  # lazy: iot -> runners -> core would be a cycle at import time

    model = LocalModel(timeout=timeout)
    url = (url or "").rstrip("/") or ollama_url()
    if url != DEFAULT_URL:
        model.client.base_url = url
    headers = ollama_headers(url)
    if headers:
        model.client.headers.update(headers)
    return model



def gateway_failure(exc: Exception) -> str | None:
    """Identify retryable connectivity failures and gateway responses that can justify another endpoint."""
    if isinstance(exc, httpx.TransportError):
        return type(exc).__name__
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (502, 503, 504):
        return f"HTTP {exc.response.status_code}"
    # Some HTTP 500 responses represent truncated tool-call JSON. Preserve the runner's normal recovery.
    return None
