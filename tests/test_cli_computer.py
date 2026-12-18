"""Tests for opt-in Computer Use (Linux GUI) and Playwright Web Control tools."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import agent_office_cli as cli
from orchestrator.cli_computer import run_browser_action, run_computer_action
from orchestrator.cli_tools import ToolSessionState, dispatch_cli_tool, get_tool_specs, is_ssrf_blocked_url


def test_tool_specs_hide_computer_tools_by_default():
    names_off = {s["function"]["name"] for s in get_tool_specs(mode="medium", allow_web=False, allow_computer=False)}
    assert "browser_action" not in names_off
    assert "computer_action" not in names_off

    names_on = {s["function"]["name"] for s in get_tool_specs(mode="medium", allow_web=False, allow_computer=True)}
    assert "browser_action" in names_on
    assert "computer_action" in names_on


def test_opt_in_gating_blocks_when_disabled(tmp_path: Path):
    st = ToolSessionState(repo=tmp_path, allow_computer=False)
    r1 = dispatch_cli_tool(st, "browser_action", {"action": "open", "url": "https://example.com"})
    r2 = dispatch_cli_tool(st, "computer_action", {"action": "screenshot"})
    assert not r1["ok"] and "disabled" in r1["error"].lower()
    assert not r2["ok"] and "disabled" in r2["error"].lower()


def test_browser_ssrf_blocks_metadata_and_file(tmp_path: Path):
    st = ToolSessionState(repo=tmp_path, allow_computer=True)
    fake_sess = MagicMock()
    fake_sess._ensure_page.return_value = MagicMock()
    st.computer_runtime = fake_sess

    r_meta = run_browser_action(st, {"action": "open", "url": "http://169.254.169.254/latest/meta-data"}, is_ssrf_blocked_url)
    r_file = run_browser_action(st, {"action": "open", "url": "file:///etc/passwd"}, is_ssrf_blocked_url)
    assert not r_meta["ok"] and "ssrf" in r_meta["error"].lower()
    assert not r_file["ok"] and "invalid url" in r_file["error"].lower()


def test_browser_actions_with_mock_page(tmp_path: Path):
    st = ToolSessionState(repo=tmp_path, allow_computer=True)
    page = MagicMock()
    page.url = "https://example.com/"
    page.title.return_value = "Example Domain"
    page.inner_text.return_value = "Example Domain body"
    page.evaluate.return_value = {"url": page.url, "title": "Example Domain", "elements": [{"tag": "a", "selector": "a", "text": "More info", "href": "https://iana.org"}], "text_preview": "Example"}
    fake_sess = MagicMock()
    fake_sess._ensure_page.return_value = page
    st.computer_runtime = fake_sess

    r_open = run_browser_action(st, {"action": "open", "url": "https://example.com", "wait_ms": 0}, is_ssrf_blocked_url)
    assert r_open["ok"] and r_open["title"] == "Example Domain"

    r_snap = run_browser_action(st, {"action": "snapshot"}, is_ssrf_blocked_url)
    assert r_snap["ok"] and len(r_snap["elements"]) == 1

    r_click = run_browser_action(st, {"action": "click", "selector": "a", "wait_ms": 0}, is_ssrf_blocked_url)
    assert r_click["ok"]

    r_fill = run_browser_action(st, {"action": "fill", "selector": "#q", "text": "hello", "wait_ms": 0}, is_ssrf_blocked_url)
    assert r_fill["ok"] and r_fill["chars"] == 5

    r_close = run_browser_action(st, {"action": "close"}, is_ssrf_blocked_url)
    assert r_close["ok"] and st.computer_runtime is None


def test_computer_action_validation_and_shell_false(tmp_path: Path):
    st = ToolSessionState(repo=tmp_path, allow_computer=True)
    assert not run_computer_action(st, {"action": "click", "x": -5, "y": 10})["ok"]
    assert not run_computer_action(st, {"action": "key", "key": "Return; rm -rf /"})["ok"]
    assert not run_computer_action(st, {"action": "screenshot", "display": ":0;id"})["ok"]

    fake_proc = SimpleNamespace(returncode=0, stdout="", stderr="")
    with patch("orchestrator.cli_computer.shutil.which", return_value="/usr/bin/xdotool"), \
         patch("orchestrator.cli_computer._run_cmd", return_value=fake_proc) as mrun:
        res = run_computer_action(st, {"action": "click", "x": 120, "y": 240, "display": ":1"})
        assert res["ok"] and res["x"] == 120 and res["y"] == 240
        cmd, env = mrun.call_args[0][0], mrun.call_args[0][1]
        assert cmd == ["xdotool", "mousemove", "--sync", "120", "240", "click", "1"]
        assert env["DISPLAY"] == ":1"


def test_slash_computer_command():
    a = SimpleNamespace(allow_computer=False, mode="medium", model_effort="auto", permission_mode=None, repo=".")
    handled, prompt = cli._apply_slash_workflow(a, "/computer on")
    assert handled and prompt is None and a.allow_computer is True
    handled, prompt = cli._apply_slash_workflow(a, "/computer off")
    assert handled and prompt is None and a.allow_computer is False
