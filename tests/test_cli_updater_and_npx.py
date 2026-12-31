"""Tests for Agent Office CLI versioning, SHA-256 update verification, doctor, and npx launcher."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from orchestrator.cli_updater import (
    CLI_VERSION,
    is_newer_version,
    parse_semver,
    parse_sha256sums,
    verify_sha256_file,
)


def test_semver_comparison() -> None:
    assert parse_semver("v0.1.0") == (0, 1, 0)
    assert parse_semver("1.2.3") == (1, 2, 3)
    assert is_newer_version("0.2.0", "0.1.0") is True
    assert is_newer_version("0.1.0", "0.1.0") is False
    assert is_newer_version("0.0.9", "0.1.0") is False


def test_sha256_verification_rejects_tampering(tmp_path: Path) -> None:
    artifact = tmp_path / "agent_office_cli-0.2.0-py3-none-any.whl"
    artifact.write_bytes(b"legitimate wheel bytes")
    good_hex = hashlib.sha256(b"legitimate wheel bytes").hexdigest()
    sums = parse_sha256sums(f"{good_hex}  {artifact.name}\n")
    assert sums[artifact.name] == good_hex
    assert verify_sha256_file(artifact, good_hex) is True
    assert verify_sha256_file(artifact, "0" * 64) is False


def test_package_json_has_zero_deps_and_no_postinstall() -> None:
    root = Path(__file__).resolve().parents[1]
    pkg = json.loads((root / "package.json").read_text(encoding="utf-8"))
    assert pkg["version"] == CLI_VERSION
    assert pkg.get("dependencies") == {}
    scripts = pkg.get("scripts") or {}
    assert "postinstall" not in scripts and "preinstall" not in scripts
    assert "agent_office_cli" in pkg["bin"]


def test_node_npx_launcher_version_and_doctor() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = root / "bin" / "agent_office_cli.js"
    v = subprocess.run(["node", str(launcher), "--version"], capture_output=True, text=True, check=True)
    assert CLI_VERSION in v.stdout

    env = {**os.environ, "AO_CLI_PYTHON": sys.executable, "AO_CLI_NO_UPDATE_CHECK": "1"}
    d = subprocess.run(["node", str(launcher), "doctor"], capture_output=True, text=True, env=env, check=True)
    assert f"v{CLI_VERSION}" in d.stdout
    assert "AO_CLI_SANDBOX" in d.stdout


def test_agy_style_slash_commands(tmp_path: Path, monkeypatch) -> None:
    import argparse
    import agent_office_cli as cli

    args = argparse.Namespace(
        repo=tmp_path,
        mode="medium",
        permission_mode=None,
        max_loops=None,
        sandbox=None,
    )
    monkeypatch.setenv("AO_CLI_E4_PROTOCOL", "0")
    monkeypatch.setenv("AO_CLI_LEAN_TOOLS", "0")
    monkeypatch.setenv("AO_CLI_TX_EDIT", "0")

    # /auto toggles acceptEdits + E4_LEAN
    handled, task = cli._apply_slash_workflow(args, "/auto Fix bug")
    assert handled is True and task == "Fix bug"
    assert args.permission_mode == "acceptEdits"
    assert os.environ.get("AO_CLI_E4_PROTOCOL") == "1"

    # /plan switches to plan mode
    handled, task = cli._apply_slash_workflow(args, "/plan Design auth")
    assert handled is True and task is not None and "[PLAN_MODE]" in task
    assert args.permission_mode == "plan"

    # /goal elevates mode=high and max_loops>=8
    handled, task = cli._apply_slash_workflow(args, "/goal Ship feature")
    assert handled is True and task is not None and "[GOAL_MODE]" in task
    assert args.mode == "high" and args.max_loops >= 8

    # /boost sets mode=xhigh
    handled, task = cli._apply_slash_workflow(args, "/boost")
    assert handled is True and task is None and args.mode == "xhigh"

    # /mode & /sandbox & /status
    assert cli._apply_slash_workflow(args, "/mode low") == (True, None)
    assert args.mode == "low"
    assert cli._apply_slash_workflow(args, "/sandbox auto") == (True, None)
    assert args.sandbox == "auto"
    assert cli._apply_slash_workflow(args, "/status") == (True, None)

    # /grill-me sets plan mode and returns interview prompt
    handled, task = cli._apply_slash_workflow(args, "/grill-me API design")
    assert handled is True and task is not None and "[GRILL_ME]" in task
    assert args.permission_mode == "plan"


def test_npm_launcher_runs_the_copy_that_update_upgrades(tmp_path: Path) -> None:
    """31/12: `update` upgraded the runtime, but the launcher went on running the old files of the npm package."""
    root = Path(__file__).resolve().parents[1]
    venv_bin = tmp_path / "runtime" / f"v{CLI_VERSION}" / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to(sys.executable)
    (venv_bin / "agent_office_cli").write_text("#!/bin/sh\necho upgraded copy \"$@\"\n")
    (venv_bin / "agent_office_cli").chmod(0o755)
    (venv_bin.parent.parent / ".ready").write_text("ok\n")
    env = {**os.environ, "AO_CLI_HOME": str(tmp_path)}
    env.pop("AO_CLI_PYTHON", None)
    for args in (["--version"], ["doctor"]):
        out = subprocess.run(["node", str(root / "bin" / "agent_office_cli.js"), *args], capture_output=True, text=True, env=env)
        assert out.stdout.strip() == f"upgraded copy {args[0]}"


def test_doctor_tells_whether_the_key_exchange_is_post_quantum(monkeypatch):
    from orchestrator import cli_updater as u
    seen = []

    class Reply:
        def __init__(self, body): self.body = body
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, n): return self.body

    def answer(body):
        def urlopen(req, timeout):
            seen.append(req)
            return Reply(body)
        monkeypatch.setattr(u.urllib.request, "urlopen", urlopen)

    answer(b"tls=TLSv1.3\nkex=X25519MLKEM768\n")
    assert u.post_quantum_line("https://gw.example.com/x") == "yes (X25519MLKEM768)"
    assert seen[0].full_url == "https://gw.example.com/cdn-cgi/trace" and not seen[0].has_header("Authorization")
    answer(b"kex=X25519\n")
    monkeypatch.setattr(u.ssl, "OPENSSL_VERSION_INFO", (3, 0, 13, 0, 0))
    assert u.post_quantum_line("https://gw.example.com").startswith("NO (") and "--managed-python" in u.post_quantum_line("https://gw.example.com")
    monkeypatch.setattr(u.ssl, "OPENSSL_VERSION_INFO", (3, 5, 4, 0, 0))
    assert u.post_quantum_line("https://gw.example.com") == "NO (the server chose X25519)"
    answer(b"<html>404 kex=\x1b[2J</html>")
    assert u.post_quantum_line("https://gw.example.com").startswith("supported (")
    seen.clear()
    assert u.key_exchange("http://127.0.0.1:11434") == "" and not seen
