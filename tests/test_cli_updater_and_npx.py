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
