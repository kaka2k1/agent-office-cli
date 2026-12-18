"""Terminal UI helpers for Agent Office CLI: ANSI colored diffs, live status indicators, and streaming output."""
from __future__ import annotations

import difflib
import os
import sys
from typing import TextIO

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_CYAN = "\033[36m"
_YELLOW = "\033[33m"


def use_color(stream: TextIO | None = None) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    st = stream or sys.stdout
    try:
        return bool(st.isatty())
    except Exception:  # noqa: BLE001
        return False


def render_colored_diff(
    old_text: str,
    new_text: str,
    filename: str = "file",
    *,
    color: bool | None = None,
    context_lines: int = 3,
    max_lines: int = 120,
) -> str:
    """Render a compact unified diff with optional ANSI color highlighting."""
    lines = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            n=context_lines,
            lineterm="",
        )
    )
    if not lines:
        return ""
    truncated = len(lines) > max_lines
    shown = lines[:max_lines]
    colored = use_color() if color is None else color
    out: list[str] = []
    for ln in shown:
        if not colored:
            out.append(ln)
            continue
        if ln.startswith(("+++", "---")):
            out.append(f"{_BOLD}{ln}{_RESET}")
        elif ln.startswith("@@"):
            out.append(f"{_CYAN}{ln}{_RESET}")
        elif ln.startswith("+"):
            out.append(f"{_GREEN}{ln}{_RESET}")
        elif ln.startswith("-"):
            out.append(f"{_RED}{ln}{_RESET}")
        else:
            out.append(f"{_DIM}{ln}{_RESET}")
    if truncated:
        extra = f"... ({len(lines) - max_lines} more diff lines)"
        out.append(f"{_YELLOW}{extra}{_RESET}" if colored else extra)
    return "\n".join(out)


def colorize_unified_diff(diff_text: str, *, color: bool | None = None, max_lines: int = 200) -> str:
    """Colorize an existing unified git diff string."""
    colored = use_color() if color is None else color
    lines = diff_text.splitlines()
    truncated = len(lines) > max_lines
    out: list[str] = []
    for ln in lines[:max_lines]:
        if not colored:
            out.append(ln)
        elif ln.startswith(("diff --git", "+++", "---")):
            out.append(f"{_BOLD}{ln}{_RESET}")
        elif ln.startswith("@@"):
            out.append(f"{_CYAN}{ln}{_RESET}")
        elif ln.startswith("+"):
            out.append(f"{_GREEN}{ln}{_RESET}")
        elif ln.startswith("-"):
            out.append(f"{_RED}{ln}{_RESET}")
        else:
            out.append(ln)
    if truncated:
        note = f"... ({len(lines) - max_lines} more lines)"
        out.append(f"{_YELLOW}{note}{_RESET}" if colored else note)
    return "\n".join(out)


class StreamPrinter:
    """Incremental token & tool-event printer for interactive CLI sessions."""

    def __init__(self, stream: TextIO | None = None, *, color: bool | None = None) -> None:
        self.stream = stream or sys.stdout
        self.color = use_color(self.stream) if color is None else color
        self._chunks = 0

    def on_token(self, chunk: str) -> None:
        if not chunk:
            return
        self.stream.write(chunk)
        self.stream.flush()
        self._chunks += 1

    def on_tool(self, tool_name: str, summary: str = "") -> None:
        prefix = f"{_CYAN}▸ {tool_name}{_RESET}" if self.color else f"> {tool_name}"
        line = f"{prefix} {summary}".rstrip()
        self.stream.write(f"\n{line}\n")
        self.stream.flush()

    def finish(self) -> None:
        if self._chunks > 0:
            self.stream.write("\n")
            self.stream.flush()
            self._chunks = 0
