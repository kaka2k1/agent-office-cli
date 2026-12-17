"""AO_CLI_EXEC_DOCKER: benchmark executor that runs bash inside a container (SWE-bench)."""
import sys
from pathlib import Path

from orchestrator.cli_tools import ToolSessionState, _will_sandbox, sandbox_exec_argv


def _state(tmp_path: Path) -> ToolSessionState:
    return ToolSessionState(repo=tmp_path)


def test_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("AO_CLI_EXEC_DOCKER", raising=False)
    assert sandbox_exec_argv(_state(tmp_path), "ls")[:2] != ["docker", "exec"]


def test_runs_inside_container_with_path_rewrite(tmp_path, monkeypatch):
    monkeypatch.setenv("AO_CLI_EXEC_DOCKER", "ao_swe_django-1")
    st = _state(tmp_path)
    argv = sandbox_exec_argv(st, f"cat {tmp_path.resolve()}/a.py && {sys.executable} -m pytest -q")
    assert argv[:6] == ["docker", "exec", "-w", "/testbed", "ao_swe_django-1", "bash"]
    assert "/testbed/a.py" in argv[-1] and str(tmp_path.resolve()) not in argv[-1]
    assert "python -m pytest" in argv[-1] and sys.executable not in argv[-1]
    assert _will_sandbox(st)


def test_invalid_container_name_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("AO_CLI_EXEC_DOCKER", "x; rm -rf /")
    out = sandbox_exec_argv(_state(tmp_path), "ls")
    assert isinstance(out, dict) and out["blocked"]


def test_workdir_alias_maps_to_repo(tmp_path, monkeypatch):
    from orchestrator.cli_tools import _safe_repo_path, classify_bash_permission
    monkeypatch.setenv("AO_CLI_EXEC_DOCKER", "c1")
    (tmp_path / "pkg").mkdir()
    assert _safe_repo_path(tmp_path, "/testbed/pkg/a.py") == (tmp_path / "pkg" / "a.py").resolve()
    assert classify_bash_permission("cat /testbed/pkg/a.py", tmp_path)[0] != "deny"
    assert classify_bash_permission("cat /testbedx/a.py", tmp_path)[0] == "deny"
    monkeypatch.delenv("AO_CLI_EXEC_DOCKER")
    assert classify_bash_permission("cat /testbed/pkg/a.py", tmp_path)[0] == "deny"
