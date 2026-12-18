"""Tests for v0.2.4 power CLI commands (/init, /mcp, /export, /provider, /worktree, /commit, @file)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from orchestrator.cli_power_cmds import (
    export_session,
    extract_at_file_mentions,
    generate_agents_md,
    mcp_add_server,
    mcp_remove_server,
)
from orchestrator.cli_sessions import CliSessionStore


def test_init_generates_agents_md_and_respects_force(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    (tmp_path / "platformio.ini").write_text("[env:esp32]\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")

    res = generate_agents_md(tmp_path)
    assert res["ok"] is True
    assert "python" in res["stacks"]
    assert "platformio" in res["stacks"]
    assert "pytest -q" in res["checks"]
    text = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "## Build & Verification Commands" in text
    assert "def run" in text

    # Second run without force must not overwrite
    res2 = generate_agents_md(tmp_path, force=False)
    assert res2["ok"] is False
    assert "already exists" in res2["error"]

    # With force=True it succeeds
    res3 = generate_agents_md(tmp_path, force=True)
    assert res3["ok"] is True


def test_mcp_add_and_remove_repo_and_global(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    user_dir = tmp_path / "user_ao"
    monkeypatch.setenv("AO_CLI_USER_DIR", str(user_dir))

    r_add = mcp_add_server(repo, "filesystem", "npx", ["-y", "@modelcontextprotocol/server-filesystem", "."])
    assert r_add["ok"] is True
    cfg = json.loads((repo / ".mcp.json").read_text(encoding="utf-8"))
    assert cfg["mcpServers"]["filesystem"]["command"] == "npx"

    r_rm = mcp_remove_server(repo, "filesystem")
    assert r_rm["ok"] is True
    cfg2 = json.loads((repo / ".mcp.json").read_text(encoding="utf-8"))
    assert "filesystem" not in cfg2["mcpServers"]

    # Global scope
    g_add = mcp_add_server(repo, "github", "npx", ["-y", "mcp-github"], global_scope=True)
    assert g_add["ok"] is True
    assert (user_dir / "mcp.json").is_file()
    g_rm = mcp_remove_server(repo, "github", global_scope=True)
    assert g_rm["ok"] is True


def test_export_session_md_and_json(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    db_path = tmp_path / "sessions.db"

    store = CliSessionStore(db_path)
    store.save_checkpoint(
        session_id="sess-demo-1",
        repo=repo,
        mode="medium",
        goal="Fix PID tuning",
        status="done",
        turns_completed=2,
        loops_used=1,
        compactions=0,
        messages=[
            {"role": "user", "content": "Fix PID tuning"},
            {"role": "assistant", "content": "Adjusted Kp=0.45 and verified tests."},
        ],
        state={"model": "qwen4"},
        trace={},
    )
    store.close()

    md_res = export_session(db_path, "sess-demo-1", repo, fmt="md")
    assert md_res["ok"] is True
    assert md_res["messages"] == 2
    md_text = Path(md_res["path"]).read_text(encoding="utf-8")
    assert "Fix PID tuning" in md_text
    assert "Adjusted Kp=0.45" in md_text

    js_res = export_session(db_path, "sess-demo-1", repo, out_path="out.json", fmt="json")
    assert js_res["ok"] is True
    data = json.loads(Path(js_res["path"]).read_text(encoding="utf-8"))
    assert data["session_id"] == "sess-demo-1"
    assert len(data["messages"]) == 2

    # Path traversal blocked
    esc = export_session(db_path, "sess-demo-1", repo, out_path="../escape.md")
    assert esc["ok"] is False


def test_extract_at_file_mentions(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# hi\n", encoding="utf-8")

    prompt = "Sửa @src/main.cpp và kiểm tra @README.md, email test@example.com, bỏ qua @../etc/passwd và @missing.py"
    _, files = extract_at_file_mentions(prompt, tmp_path)
    assert files == ["src/main.cpp", "README.md"]


def test_slash_commands_provider_init_commit_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import agent_office_cli

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("def hello(): pass\n", encoding="utf-8")
    monkeypatch.setenv("AO_CLI_PROVIDER", "ollama")
    monkeypatch.setenv("AO_CLI_MODEL", "")
    monkeypatch.delenv("AO_CLI_PROVIDER", raising=False)
    monkeypatch.delenv("AO_CLI_MODEL", raising=False)

    ns = argparse.Namespace(
        repo=str(repo),
        mode="low",
        model=None,
        permission_mode="",
        sandbox="bwrap",
        model_effort="auto",
        sub_agent_effort="auto",
        session_db=str(tmp_path / "s.db"),
    )

    h, t = agent_office_cli._apply_slash_workflow(ns, "/init")
    assert h is True and t is None
    assert (repo / "AGENTS.md").is_file()
    assert "AGENTS.md" in capsys.readouterr().out

    h, t = agent_office_cli._apply_slash_workflow(ns, "/provider openai gpt-4o-mini")
    assert h is True and t is None
    assert ns.model == "gpt-4o-mini"
    assert "openai" in capsys.readouterr().out

    h, t = agent_office_cli._apply_slash_workflow(ns, "/mcp add mytool python3 -m my_mcp")
    assert h is True and t is None
    assert "mytool" in capsys.readouterr().out
    assert (repo / ".mcp.json").is_file()

    h, t = agent_office_cli._apply_slash_workflow(ns, "/commit fix pid")
    assert h is True and t is not None and "[COMMIT]" in t
