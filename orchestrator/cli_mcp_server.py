"""The drawing of model architectures as an MCP server over stdio.

    agent_office_cli mcp-serve [--repo DIR]

Any MCP client can start it: another agent or an IDE gets `draw_architecture`, which writes PNG and SVG files inside --repo. It runs on this
computer, without network and without an account. The transport is the one `cli_mcp.py` speaks: newline-delimited JSON-RPC 2.0
(`initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`). Shell, file editing, web and desktop control are not offered here.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Any, TextIO

PROTOCOL_VERSION = "2025-06-18"
TOOLS: tuple[str, ...] = ("draw_architecture",)


def tool_list(names: tuple[str, ...] = TOOLS) -> list[dict[str, Any]]:
    from .cli_tools import TOOL_DESCRIPTIONS, TOOL_SCHEMAS
    return [{"name": name, "description": TOOL_DESCRIPTIONS.get(name, ""), "inputSchema": TOOL_SCHEMAS[name]} for name in names if name in TOOL_SCHEMAS]


def handle(msg: dict, state: Any, names: tuple[str, ...] = TOOLS) -> dict | None:
    """The reply to one JSON-RPC message; None for a notification."""
    from .cli_tools import dispatch_cli_tool
    method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if mid is None:
        return None

    def reply(result: dict | None = None, error: tuple[int, str] | None = None) -> dict:
        out: dict[str, Any] = {"jsonrpc": "2.0", "id": mid}
        if error:
            out["error"] = {"code": error[0], "message": error[1]}
        else:
            out["result"] = result or {}
        return out

    if not isinstance(msg.get("params", {}), dict):
        return reply(error=(-32602, "params must be an object"))
    if method == "initialize":
        return reply({"protocolVersion": str(params.get("protocolVersion") or PROTOCOL_VERSION), "capabilities": {"tools": {}},
                      "serverInfo": {"name": "agent-office", "version": "1"}})
    if method == "ping":
        return reply({})
    if method == "tools/list":
        return reply({"tools": tool_list(names)})
    if method == "tools/call":
        name, args = str(params.get("name") or ""), params.get("arguments")
        if name not in names:
            return reply(error=(-32602, f"unknown tool: {name}"))
        try:
            with contextlib.redirect_stdout(sys.stderr):        # stdout carries the protocol only
                result = dispatch_cli_tool(state, name, args if isinstance(args, dict) else {})
        except Exception as exc:  # noqa: BLE001 - a tool error is an answer, the server stays up
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
        return reply({"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, default=str)}], "isError": not result.get("ok", False)})
    return reply(error=(-32601, f"method not found: {method}"))


def serve(repo: Path, names: tuple[str, ...] = TOOLS, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    from .cli_tools import ToolSessionState
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    state = ToolSessionState(repo=Path(repo).resolve())
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            out: dict | None = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            out = handle(msg, state, names) if isinstance(msg, dict) else None
        if out is not None:
            stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="agent_office_cli mcp-serve", description="Máy chủ MCP (stdio) vẽ kiến trúc mô hình")
    p.add_argument("--repo", default=".", help="Thư mục làm việc của các công cụ (mặc định: thư mục hiện tại)")
    p.add_argument("--tools", default=",".join(TOOLS), help="Danh sách công cụ, cách nhau bởi dấu phẩy: " + ", ".join(TOOLS))
    a = p.parse_args(argv)
    names = tuple(n.strip() for n in a.tools.split(",") if n.strip())
    unknown = [n for n in names if n not in TOOLS]
    if unknown:
        print(f"Công cụ không được phục vụ qua MCP: {', '.join(unknown)}. Chỉ có: {', '.join(TOOLS)}", file=sys.stderr)
        return 2
    return serve(Path(a.repo), names)


if __name__ == "__main__":
    raise SystemExit(main())
