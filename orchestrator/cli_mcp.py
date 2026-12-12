"""Minimal MCP (Model Context Protocol) stdio client for agent_office_cli, Claude Code style.

Servers come from `<repo>/.mcp.json` (project scope) and `~/.agent_office/mcp.json` (user scope):
    {"mcpServers": {"name": {"command": "npx", "args": ["-y", "pkg"], "env": {"KEY": "value"}}}}
Only `stdio` servers are supported. Servers start lazily on first use, speak newline-delimited JSON-RPC 2.0
(`initialize` -> `notifications/initialized` -> `tools/list` / `tools/call`) and are stopped at the end of the run.

The model reaches them through the existing `mcp_bridge` tool (server, tool, arguments). An index of the available
server tools (`mcp__<server>__<tool>`: description) goes into the static prompt prefix. Permission: an MCP call is
allowed only by a matching `allow` rule (`mcp__server`, `mcp__server__tool`) or bypassPermissions; otherwise the user
is asked (confirm callback); with no callback it is refused. Results are screened/redacted like other tool output.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = "2025-06-18"


def _user_mcp_path() -> Path:
    return Path(os.environ.get("AO_CLI_USER_DIR") or (Path.home() / ".agent_office")).expanduser() / "mcp.json"


def load_mcp_config(repo: Path, *, project_trusted: bool | None = None) -> dict[str, dict]:
    """User servers always; project `.mcp.json` servers only when the project config is trusted (they start a local
    process with the user's privileges, so approval must happen before launch, not at tool-call time)."""
    servers: dict[str, dict] = {}
    if os.environ.get("AO_CLI_MCP", "1") == "0":
        return servers
    from .cli_settings import is_project_trusted
    trusted = is_project_trusted(repo) if project_trusted is None else project_trusted
    paths = [_user_mcp_path()] + ([Path(repo) / ".mcp.json"] if trusted else [])
    for path in paths:   # project overrides user
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except (OSError, ValueError):
            continue
        for name, spec in (data.get("mcpServers") or {}).items():
            if isinstance(spec, dict) and spec.get("command") and spec.get("type", "stdio") == "stdio":
                servers[str(name)] = spec
    return servers


class McpServer:
    def __init__(self, name: str, spec: dict, cwd: Path, timeout: float = 30.0):
        self.name, self.spec, self.cwd, self.timeout = name, spec, Path(cwd), timeout
        self.proc: subprocess.Popen | None = None
        self._id = 0
        self._q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self.tools: list[dict] = []

    def _reader(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._q.put(json.loads(line))
            except ValueError:
                continue

    def start(self) -> None:
        env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL", "TZ", "USER", "TMPDIR")}
        env.update({str(k): str(v) for k, v in (self.spec.get("env") or {}).items()})
        self.proc = subprocess.Popen([str(self.spec["command"]), *[str(a) for a in self.spec.get("args") or []]],
                                     cwd=self.cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        threading.Thread(target=self._reader, daemon=True).start()
        self.request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                    "clientInfo": {"name": "agent_office_cli", "version": "1.0"}})
        self.notify("notifications/initialized")
        self.tools = list((self.request("tools/list", {}) or {}).get("tools") or [])

    def notify(self, method: str, params: dict | None = None) -> None:
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict) -> dict:
        with self._lock:
            self._id += 1
            rid = self._id
            assert self.proc is not None and self.proc.stdin is not None
            self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
            self.proc.stdin.flush()
            deadline = time.monotonic() + self.timeout
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"MCP server '{self.name}' did not answer {method} in {self.timeout}s")
                try:
                    msg = self._q.get(timeout=left)
                except queue.Empty:
                    continue
                if msg.get("id") != rid:
                    continue   # notifications / unrelated messages
                if "error" in msg:
                    raise RuntimeError(f"MCP error from '{self.name}': {msg['error']}")
                return msg.get("result") or {}

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()   # type: ignore[union-attr]
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()


class McpManager:
    def __init__(self, repo: Path, timeout: float = 30.0, project_trusted: bool | None = None):
        self.repo = Path(repo)
        self.config = load_mcp_config(self.repo, project_trusted=project_trusted)
        self.timeout = timeout
        self._servers: dict[str, McpServer] = {}

    def server(self, name: str) -> McpServer:
        if name not in self.config:
            raise KeyError(f"MCP server '{name}' is not configured (.mcp.json). Configured: {sorted(self.config)}")
        if name not in self._servers:
            srv = McpServer(name, self.config[name], self.repo, self.timeout)
            srv.start()
            self._servers[name] = srv
        return self._servers[name]

    def index(self) -> list[tuple[str, str]]:
        """(`mcp__server__tool`, description) for every configured server; servers that fail to start are skipped."""
        out: list[tuple[str, str]] = []
        for name in sorted(self.config):
            try:
                tools = self.server(name).tools
            except (OSError, RuntimeError, TimeoutError, KeyError):
                continue
            for t in tools:
                desc = str(t.get("description") or "").split("\n")[0][:160]
                props = sorted(((t.get("inputSchema") or {}).get("properties") or {}).keys())
                out.append((f"mcp__{name}__{t.get('name')}", f"{desc} args={props}"))
        return out

    def call(self, server: str, tool: str, arguments: dict) -> dict[str, Any]:
        res = self.server(server).request("tools/call", {"name": tool, "arguments": arguments or {}})
        texts = [c.get("text", "") for c in res.get("content") or [] if isinstance(c, dict) and c.get("type") == "text"]
        out: dict[str, Any] = {"ok": not res.get("isError"), "server": server, "tool": tool,
                               "content": "\n".join(texts)[:20000]}
        if res.get("structuredContent") is not None:
            out["structured"] = res["structuredContent"]
        return out

    def close(self) -> None:
        for srv in self._servers.values():
            srv.stop()
        self._servers.clear()
