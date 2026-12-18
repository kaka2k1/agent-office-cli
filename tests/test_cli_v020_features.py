"""Comprehensive unit tests for v0.2.0 Agent Office CLI features:
- Upgraded Computer Use (drag, clipboard, a11y_tree, base64 vision, grid)
- Streaming UI & colored diff (cli_ui)
- Multi-provider & multimodal formatting (cli_providers)
- Isolated Git Worktree sub-agents (cli_worktree)
- Background task manager & REPL scheduler (cli_background)
- Paired code + chat Rewind timeline (cli_rewind)
- Persistent Auto-Memory (cli_memory)
- New REPL slash commands & CI flags in agent_office_cli
"""
from __future__ import annotations

import io
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import agent_office_cli as cli
from orchestrator.cli_background import BackgroundManager, ReplScheduler
from orchestrator.cli_computer import encode_image_base64, run_computer_action
from orchestrator.cli_memory import MemoryStore
from orchestrator.cli_providers import build_provider_config, format_multimodal_message, resolve_role_model
from orchestrator.cli_rewind import RewindManager
from orchestrator.cli_tools import ToolSessionState
from orchestrator.cli_ui import StreamPrinter, colorize_unified_diff, render_colored_diff
from orchestrator.cli_worktree import create_worktree, remove_worktree, worktree_diff


def test_computer_use_drag_clipboard_and_vision(tmp_path: Path):
    st = ToolSessionState(repo=tmp_path, allow_computer=True)
    fake_ok = SimpleNamespace(returncode=0, stdout="hello clipboard", stderr="")
    with patch("orchestrator.cli_computer.shutil.which", return_value="/usr/bin/xdotool"), \
         patch("orchestrator.cli_computer._run_cmd", return_value=fake_ok) as mrun:
        r_drag = run_computer_action(st, {"action": "drag", "x": 10, "y": 20, "to_x": 300, "to_y": 400, "display": ":1"})
        assert r_drag["ok"] and r_drag["from"] == [10, 20] and r_drag["to"] == [300, 400]
        assert mrun.call_args[0][0] == ["xdotool", "mousemove", "--sync", "10", "20", "mousedown", "1", "mousemove", "--sync", "300", "400", "mouseup", "1"]

        r_clip_get = run_computer_action(st, {"action": "clipboard_get"})
        assert r_clip_get["ok"] and r_clip_get["text"] == "hello clipboard"

        r_clip_set = run_computer_action(st, {"action": "clipboard_set", "text": "abc"})
        assert r_clip_set["ok"] and r_clip_set["chars"] == 3

    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n1234")
    b64 = encode_image_base64(img)
    assert b64 is not None and len(b64) > 8


def test_cli_ui_colored_diff_and_stream_printer():
    diff_plain = render_colored_diff("a\nb\n", "a\nc\n", "demo.py", color=False)
    assert "-b" in diff_plain and "+c" in diff_plain
    diff_ansi = render_colored_diff("a\nb\n", "a\nc\n", "demo.py", color=True)
    assert "\033[32m+c\033[0m" in diff_ansi and "\033[31m-b\033[0m" in diff_ansi
    col = colorize_unified_diff("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n", color=True)
    assert "\033[36m@@ -1 +1 @@\033[0m" in col

    buf = io.StringIO()
    sp = StreamPrinter(stream=buf, color=False)
    sp.on_token("Hello ")
    sp.on_token("world")
    sp.on_tool("read_file", "main.py")
    sp.finish()
    out = buf.getvalue()
    assert "Hello world" in out and "> read_file main.py" in out


def test_multi_provider_and_multimodal_formatting(monkeypatch):
    monkeypatch.setenv("AO_PLAN_MODEL", "claude-opus-4")
    assert resolve_role_model("qwen4", "plan") == "claude-opus-4"
    assert resolve_role_model("qwen4", "main") == "qwen4"

    cfg = build_provider_config(provider="anthropic", model="claude-sonnet-4", api_key="test-key")
    assert cfg.provider == "anthropic" and cfg.model == "claude-sonnet-4"

    m_ol = format_multimodal_message("user", "hi", ["AAA="], "ollama")
    assert m_ol["images"] == ["AAA="]
    m_oa = format_multimodal_message("user", "hi", ["AAA="], "openai")
    assert m_oa["content"][1]["type"] == "image_url"
    m_an = format_multimodal_message("user", "hi", ["AAA="], "anthropic")
    assert m_an["content"][1]["type"] == "image"
    m_gm = format_multimodal_message("user", "hi", ["AAA="], "gemini")
    assert "inline_data" in m_gm["parts"][1]


def test_git_worktree_lifecycle(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

    wt = create_worktree(repo, "worker1")
    assert wt.path.is_dir()
    (wt.path / "app.py").write_text("x = 2\n", encoding="utf-8")
    diff = worktree_diff(wt)
    assert "-x = 1" in diff and "+x = 2" in diff
    assert (repo / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert remove_worktree(repo, wt)
    assert not wt.path.exists()


def test_background_manager_and_scheduler(tmp_path: Path):
    mgr = BackgroundManager(tmp_path)
    st = mgr.start("echo hi_bg && sleep 5")
    assert st["task_id"] == "bg-1" and st["pid"] > 0
    assert len(mgr.list_tasks()) == 1
    assert mgr.kill("bg-1")

    fired: list[str] = []
    sched = ReplScheduler(on_fire=lambda job: fired.append(job.prompt))
    job = sched.add(0.05, "ping")
    time.sleep(0.15)
    assert fired == ["ping"] and sched.pending_prompts == ["ping"]
    assert sched.cancel(job.job_id)


def test_rewind_restores_files_and_trims_messages(tmp_path: Path):
    f1 = tmp_path / "a.py"
    f1.write_text("v1\n", encoding="utf-8")
    rm = RewindManager(tmp_path, session_id="s1")
    cp = rm.record(turn=1, label="before edit", message_count=2, tracked_files=["a.py", "b.py"])

    f1.write_text("v2\n", encoding="utf-8")
    f2 = tmp_path / "b.py"
    f2.write_text("new file\n", encoding="utf-8")
    msgs = [{"role": "user", "content": "1"}, {"role": "assistant", "content": "2"}, {"role": "user", "content": "3"}]

    res = rm.rewind_to(cp.checkpoint_id, messages=msgs)
    assert res["ok"]
    assert f1.read_text(encoding="utf-8") == "v1\n"
    assert not f2.exists()
    assert len(res["messages"]) == 2


def test_memory_store_and_new_slash_commands(tmp_path: Path):
    ms = MemoryStore.for_repo(tmp_path)
    r = ms.remember("Always run pytest -q before committing")
    assert len(ms.list_memories()) == 1
    assert "Always run pytest -q" in ms.prompt_block()
    assert ms.forget(r["id"])
    assert ms.list_memories() == []

    a = SimpleNamespace(repo=str(tmp_path), mode="medium", model_effort="auto", permission_mode=None, allow_computer=False)
    assert cli._apply_slash_workflow(a, "/remember Use snake_case")[0]
    assert cli._apply_slash_workflow(a, "/memories")[0]
    handled, prompt = cli._apply_slash_workflow(a, "/pr-review main")
    assert handled and "[PR_REVIEW]" in (prompt or "") and a.permission_mode == "plan"
    assert cli._apply_slash_workflow(a, "/rewind")[0]
    assert cli._apply_slash_workflow(a, "/schedule list")[0]
    assert cli._apply_slash_workflow(a, "/bg list")[0]
    assert cli._apply_slash_workflow(a, "/map")[0]


def test_repo_map_and_edit_pace_nudge(tmp_path: Path):
    from orchestrator.cli_repomap import build_repo_map, edit_pace_nudge
    from orchestrator.cli_tools import dispatch_cli_tool

    (tmp_path / "billing.py").write_text("class Invoice:\n    def total(self): return 0\ndef compute_tax(): pass\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    res = build_repo_map(tmp_path, query="billing")
    assert res["ok"] and res["files_shown"] >= 2
    assert "billing.py: class Invoice(total), def compute_tax" in res["map"]

    st = ToolSessionState(repo=tmp_path)
    tr = dispatch_cli_tool(st, "repo_map", {"query": "billing"})
    assert tr["ok"] and "Invoice" in tr["map"]

    assert edit_pace_nudge(5, 25, 0) is None
    assert edit_pace_nudge(15, 25, 1) is None
    assert edit_pace_nudge(15, 25, 0, read_only=True) is None
    nudge = edit_pace_nudge(15, 25, 0)
    assert nudge is not None and "15/25" in nudge
