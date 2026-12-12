"""Web `code_agent` on the agent_office_cli engine (opt-in): the Office's local coding runner gets the same
Claude Code-style harness as the CLI (read-before-edit, stale guard, receipts, hooks/settings, sub-agents, memory,
compaction, telemetry) while every mutating tool and every command still goes through the Office policy gate
(RunContext.tool: free / limited / approve / deny with human approvals).

Enable with `AO_CODE_AGENT_ENGINE=cli` or `engine: cli` in the agent profile. Mode: profile `cli_mode` or
`AO_CODE_AGENT_CLI_MODE` (default medium). Check command: profile `check` or `AO_CODE_AGENT_CHECK`; when absent and
the workspace has test_*.py files, `python -m pytest -q`.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from .runners import RunContext, RunResult

# CLI tool -> (Office policy tool name, how to build its input)
_GATED = {
    "write_file": "Write", "edit_file": "Edit", "multi_edit": "Edit", "notebook_edit": "Edit", "office_edit": "Edit",
    "bash": "Bash", "run_command": "Bash", "run_check": "Bash",
}


def _policy_input(ws: Path, name: str, args: dict[str, Any], default_check: str | None) -> dict[str, Any]:
    tool = _GATED[name]
    if tool == "Bash":
        return {"command": str(args.get("command") or default_check or ""), "description": "code agent (cli engine)"}
    p = str((ws / str(args.get("path") or "")).resolve())
    if name == "write_file":
        return {"file_path": p, "content": str(args.get("content") or "")}
    if name == "edit_file":
        return {"file_path": p, "old_string": str(args.get("old_string") or args.get("old") or ""),
                "new_string": str(args.get("new_string") or args.get("new") or "")}
    return {"file_path": p}


def office_policy_hook(ctx: RunContext, timeout: float = 1800.0):
    """Pre-tool hook for CliAgentRunner that defers to the Office policy gate (and its approval queue)."""
    ws = Path(ctx.workspace).resolve()

    def _hook(state, name: str, args: dict[str, Any]):
        if ctx.cancelled():
            return {"allow": False, "reason": "task cancelled"}
        if name not in _GATED or (name in ("bash", "run_command", "run_check") and args.get("action") in
                                  ("status", "logs", "stop")):
            return None
        inp = _policy_input(ws, name, args, state.default_check)
        allowed, approved, note = ctx.tool(_GATED[name], inp, timeout=timeout)
        if not allowed:
            return {"allow": False, "reason": f"Office policy từ chối {_GATED[name]}: {note or 'denied'}"}
        if _GATED[name] == "Bash" and isinstance(approved, dict) and approved.get("command") \
                and approved["command"] != inp["command"]:
            new_args = dict(args)
            new_args["command"] = approved["command"]   # operator edited the command while approving
            return {"args": new_args}
        return None

    return _hook


def _sha(p: Path) -> str:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    except OSError:
        return "đã xoá"


class CliEngineCodeRunner:
    def run(self, ctx: RunContext, model_caller=None) -> RunResult:
        from .cli_agent import CliAgentRunner
        from .code_agent import cfg
        ws = Path(ctx.workspace)
        prof = ctx.profile or {}
        mode = str(prof.get("cli_mode") or os.environ.get("AO_CODE_AGENT_CLI_MODE") or "medium")
        check = str(prof.get("check") or os.environ.get("AO_CODE_AGENT_CHECK") or "")
        if not check and (any(ws.glob("test_*.py")) or any(ws.glob("tests/test_*.py"))):
            check = "python -m pytest -q"
        model = cfg("MODEL", "") or None
        runner = CliAgentRunner(repo=ws, mode=mode, check=check, model_name=model, model_caller=model_caller,
                                trace_callback=lambda m: ctx.log("agent", m[:500]),
                                extra_pre_hooks=[office_policy_hook(ctx, float(cfg("APPROVAL_TIMEOUT_S", "1800")))],
                                # the workspace is agent-written: never trust its hooks/allow rules/.mcp.json, and do
                                # not run the server user's personal hooks for Office tasks
                                trust_project=False, user_settings=False)
        goal = str(ctx.task.get("title") or "")
        extra_instr = "\n".join(ctx.take_instructions() or [])
        prompt = goal + (f"\n\n{ctx.task.get('done_criteria')}" if ctx.task.get("done_criteria") else "") + (
            f"\n\nChỉ dẫn thêm của người vận hành:\n{extra_instr}" if extra_instr else "")
        try:
            res = runner.run(prompt)
        except Exception as exc:  # noqa: BLE001 - report as a failed run, never crash the worker
            ctx.log("warning", f"cli engine lỗi: {type(exc).__name__}: {exc}")
            return RunResult(False, error=f"{type(exc).__name__}: {exc}")
        lines = [f"# Kết quả task #{ctx.tid}: {goal}", "",
                 f"Engine: agent_office_cli (mode {res.mode}); model {runner.model_name}; {res.loops_used} lượt", "",
                 "## Tóm tắt", res.answer or "(không có)", "", "## Kiểm tra"]
        lines += [f"- `{c.get('command', '')[:120]}` → exit {c.get('exit_code')}" for c in res.checks_run[-12:]] or [
            "(không chạy lệnh kiểm tra)"]
        lines += ["", "## Tệp đã tạo/sửa (SHA-256 rút gọn)"]
        lines += [f"- {f} `{_sha(ws / f)}`" for f in sorted(set(res.files_edited))] or ["(không có)"]
        lines += ["", "## Giới hạn", res.limitations or "(không ghi)", ""]
        (ws / "RESULT.md").write_text("\n".join(lines), encoding="utf-8")
        extra = {"engine": "cli", "turns": res.loops_used, "model": runner.model_name,
                 "tools_called": list(res.tools_invoked), "files": sorted(set(res.files_edited)),
                 "verification_status": (res.trace or {}).get("verification_status"),
                 "telemetry": (res.trace or {}).get("telemetry")}
        if res.ok:
            return RunResult(True, summary=res.answer[:2000], extra=extra)
        return RunResult(False, error=(res.answer or "cli engine stopped")[:2000], extra=extra)
