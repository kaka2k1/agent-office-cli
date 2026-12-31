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


def test_computer_action_validation_and_shell_false(tmp_path: Path):
    st = ToolSessionState(repo=tmp_path, allow_computer=True)
    with patch("orchestrator.cli_computer._grab_screen", side_effect=RuntimeError("no screen here")):   # not the user's
        assert not run_computer_action(st, {"action": "click", "x": -5, "y": 10})["ok"]
        assert not run_computer_action(st, {"action": "key", "key": "Return; rm -rf /"})["ok"]
    assert not run_computer_action(st, {"action": "screenshot", "display": ":0;id"})["ok"]

    fake_proc = SimpleNamespace(returncode=0, stdout="", stderr="")
    with patch("orchestrator.cli_computer.shutil.which", return_value="/usr/bin/xdotool"), \
         patch("orchestrator.cli_computer._grab_screen", side_effect=RuntimeError("no screen here")), \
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


def test_picture_reaches_the_model_as_a_picture():
    """31/12: the screenshot went to the model as base64 text, and it made up the code on the screen."""
    from orchestrator.cli_agent import _messages_char_size, show_tool_images
    st = ToolSessionState(repo=Path("."), collect_images=True)
    msgs = [{"role": "user", "content": "goal", "images": ["attached"]}]
    for shot in ("one", "two"):
        st.pending_images.append({"tool": "computer_action", "b64": shot, "label": "/x/desktop.png"})
        show_tool_images(msgs, st, True)
    assert msgs[-1]["images"] == ["two"] and not st.pending_images
    assert "images" not in msgs[1] and msgs[0]["images"] == ["attached"]      # the old screen goes, the user's file stays
    st.pending_images.append({"tool": "read_file", "b64": "three", "label": "a.png"})
    show_tool_images(msgs, st, False)
    assert "images" not in msgs[-1] and "KHÔNG đoán" in msgs[-1]["content"]
    assert _messages_char_size(msgs) < 2000


def test_picture_is_not_counted_as_text():
    from orchestrator import cli_model
    from orchestrator.cli_model import ModelAdapter
    sent = []

    def transport(url, payload, headers):
        sent.append(payload)
        return {"message": {"content": "ok"}, "prompt_eval_count": 1, "eval_count": 1}
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "the task"},
            {"role": "user", "content": "[picture]", "images": ["A" * 900_000]}]
    ModelAdapter("qwen4", "ollama", transport=transport)(msgs, [], SimpleNamespace(temperature=0))
    assert [m["content"] for m in sent[0]["messages"]] == ["s", "the task", "[picture]"]
    ModelAdapter("gpt-5", "openai", transport=transport, api_key="k")(msgs, [], SimpleNamespace(temperature=0))
    assert sent[1]["messages"][2]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,AAA")
    assert cli_model.image_count(msgs) == 1


def test_a_task_for_the_screen_gets_the_tools():
    from orchestrator.cli_agent import _SCREEN_TASK_RE
    from orchestrator.safeguard import normalize_for_safety
    for task in ("Mở http://127.0.0.1:8000/ rồi cho biết khách của đơn A101", "Chụp màn hình và đọc mã xác nhận",
                 "Vào trang web công ty xem giờ mở cửa", "Bấm nút Lưu giúp tôi"):
        assert _SCREEN_TASK_RE.search(normalize_for_safety(task)), task
    for task in ("Thủ đô của Pháp là gì?", "Giải thích đệ quy bằng 2 câu"):
        assert not _SCREEN_TASK_RE.search(normalize_for_safety(task)), task


def test_missing_playwright_names_an_installer_that_exists(monkeypatch):
    from orchestrator import cli_computer as cc
    monkeypatch.setattr(cc.importlib.util, "find_spec", lambda name: None)
    assert cc._pip_command().startswith("uv pip install --python ")
    monkeypatch.setattr(cc.importlib.util, "find_spec", lambda name: object())
    assert cc._pip_command().endswith("-m pip install")
