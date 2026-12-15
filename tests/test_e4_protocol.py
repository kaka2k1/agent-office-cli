"""Unit & integration tests for the E4 Deterministic Verification-and-Commit FSM."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from orchestrator.cli_agent import CliAgentRunner
from orchestrator.cli_e4_protocol import (
    E4ProtocolController,
    ProbeReport,
    VerifiedSnapshotStore,
    e4_protocol_enabled,
    extract_frozen_contract,
    run_deterministic_probes,
)


def _make_sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    return repo


def _e4_info(res) -> dict:
    for st in reversed(res.trace.get("steps") or []):
        if isinstance(st, dict) and isinstance(st.get("e4"), dict):
            return st["e4"]
    return (res.trace.get("detail") or {}).get("e4") or {}


def test_e4_flag_default_off(monkeypatch):
    monkeypatch.delenv("AO_CLI_E4_PROTOCOL", raising=False)
    assert e4_protocol_enabled() is False
    monkeypatch.setenv("AO_CLI_E4_PROTOCOL", "1")
    assert e4_protocol_enabled() is True


def test_extract_frozen_contract_read_only_outside_repo(tmp_path):
    repo = _make_sample_repo(tmp_path)
    out_dir = tmp_path / "frozen_out"
    task = "Fix add(a, b). Raise ValueError on negative inputs or empty string."
    contract = extract_frozen_contract(task, repo, out_dir=out_dir)
    assert contract.contract_path is not None
    assert contract.contract_path.exists()
    assert not str(contract.contract_path).startswith(str(repo))
    kinds = {(c.kind, c.keyword) for c in contract.clauses}
    assert ("exception", "ValueError") in kinds
    assert ("boundary", "negative") in kinds
    assert ("boundary", "empty") in kinds
    assert "calc.py::add" in contract.public_symbols
    os.chmod(contract.contract_path, 0o644)


def test_snapshot_store_restore_and_ineligible(tmp_path):
    repo = _make_sample_repo(tmp_path)
    store = VerifiedSnapshotStore(repo)
    try:
        (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        snap1 = store.capture("hash_good", {"workspace_hash": "hash_good"}, ["calc.py"])
        # Mutate repo & create stray file
        (repo / "calc.py").write_text("def add(a, b):\n    return 999\n", encoding="utf-8")
        (repo / "stray.py").write_text("x = 1\n", encoding="utf-8")
        assert store.latest_eligible() == snap1
        store.restore(snap1)
        assert "return a + b" in (repo / "calc.py").read_text(encoding="utf-8")
        assert not (repo / "stray.py").exists()

        # Marking ineligible prevents restoration
        store.mark_ineligible("hash_good", "confirmed probe violation")
        assert store.latest_eligible() is None
    finally:
        store.cleanup()
        assert not store.root.exists()


def test_e4_deterministic_autocommit_zero_post_commit_tokens(tmp_path, monkeypatch):
    monkeypatch.setenv("AO_CLI_E4_PROTOCOL", "1")
    monkeypatch.setenv("AO_CLI_SANDBOX", "off")
    repo = _make_sample_repo(tmp_path)

    calls = 0

    def fake_model(messages, tools, cfg):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "done_reason": "stop",
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "edit_file",
                                "arguments": {
                                    "path": "calc.py",
                                    "old_string": "return a - b",
                                    "new_string": "return a + b",
                                },
                            }
                        }
                    ],
                },
            }
        raise AssertionError("E4 must COMMIT immediately with 0 extra LLM turns after auto-check PASS!")

    runner = CliAgentRunner(
        repo=repo,
        mode="low",
        check=f"{sys.executable} -m pytest -q",
        model_caller=fake_model,
    )
    res = runner.run("Fix add(a, b) in calc.py so test_calc.py passes.")
    assert res.ok is True
    assert calls == 1
    e4_info = _e4_info(res)
    assert e4_info.get("e4_state") == "ACCEPT"
    assert e4_info.get("e4_post_commit_tokens") == 0
    assert e4_info.get("e4_commit_reason") == "auto_commit_verified"
    assert "return a + b" in (repo / "calc.py").read_text(encoding="utf-8")


def test_e4_probe_violation_triggers_single_bounded_repair_then_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("AO_CLI_E4_PROTOCOL", "1")
    monkeypatch.setenv("AO_CLI_SANDBOX", "off")
    repo = _make_sample_repo(tmp_path)

    probe_calls = 0

    def fake_probe(r, contract, edited):
        nonlocal probe_calls
        probe_calls += 1
        if probe_calls == 1:
            return ProbeReport(
                status="violation",
                probes_run=2,
                violations=[{"probe": "boundary:neg", "detail": "negative input not rejected", "clause": "C1"}],
            )
        return ProbeReport(status="pass", probes_run=2)

    calls = 0

    def fake_model(messages, tools, cfg):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "done_reason": "stop",
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "edit_file",
                                "arguments": {
                                    "path": "calc.py",
                                    "old_string": "return a - b",
                                    "new_string": "return a + b",
                                },
                            }
                        }
                    ],
                },
            }
        if calls == 2:
            assert any("[E4_BOUNDED_REPAIR]" in str(m.get("content", "")) for m in messages)
            return {
                "done_reason": "stop",
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "edit_file",
                                "arguments": {
                                    "path": "calc.py",
                                    "old_string": "return a + b",
                                    "new_string": "if a < 0: raise ValueError('neg')\n    return a + b",
                                },
                            }
                        }
                    ],
                },
            }
        raise AssertionError("Should commit immediately after bounded repair passes verification and probes!")

    runner = CliAgentRunner(
        repo=repo,
        mode="low",
        check=f"{sys.executable} -m pytest -q",
        model_caller=fake_model,
    )
    runner._e4_probe_fn = fake_probe
    res = runner.run("Fix add(a, b) in calc.py; raise ValueError on negative inputs.")
    assert res.ok is True
    assert calls == 2
    assert probe_calls == 2
    e4_info = _e4_info(res)
    assert e4_info.get("e4_state") == "ACCEPT"
    assert e4_info.get("e4_repair_used") == 1
    assert e4_info.get("e4_post_commit_tokens") == 0


def test_e4_advisory_probe_does_not_block_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("AO_CLI_E4_PROTOCOL", "1")
    monkeypatch.setenv("AO_CLI_SANDBOX", "off")
    repo = _make_sample_repo(tmp_path)

    def advisory_probe(r, contract, edited):
        return ProbeReport(
            status="advisory",
            probes_run=1,
            advisories=[{"probe": "import:optional", "detail": "optional dep missing", "clause": "advisory"}],
        )

    calls = 0

    def fake_model(messages, tools, cfg):
        nonlocal calls
        calls += 1
        return {
            "done_reason": "stop",
            "message": {
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "edit_file",
                            "arguments": {
                                "path": "calc.py",
                                "old_string": "return a - b",
                                "new_string": "return a + b",
                            },
                        }
                    }
                ],
            },
        }

    runner = CliAgentRunner(
        repo=repo,
        mode="low",
        check=f"{sys.executable} -m pytest -q",
        model_caller=fake_model,
    )
    runner._e4_probe_fn = advisory_probe
    res = runner.run("Fix add(a, b) in calc.py.")
    assert res.ok is True
    assert calls == 1
    e4_info = _e4_info(res)
    assert e4_info.get("e4_state") == "ACCEPT"
    assert e4_info.get("e4_repair_used") == 0


def test_e4_finalize_restores_eligible_snapshot_after_broken_edit_and_length_interrupt(tmp_path):
    repo = _make_sample_repo(tmp_path)
    ctrl = E4ProtocolController("Fix add(a, b).", repo)
    try:
        (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        ctrl.snapshots.capture("h_good", {"workspace_hash": "h_good"}, ["calc.py"])
        # Later turn breaks calc.py
        (repo / "calc.py").write_text("def add(a, b):\n    return a * 999\n", encoding="utf-8")

        def reval():
            ok = "return a + b" in (repo / "calc.py").read_text(encoding="utf-8")
            return ok, ("h_good" if ok else "h_bad")

        ok, info = ctrl.finalize("length_stops", "h_bad", False, reval)
        assert ok is True
        assert info["restored"] is True
        assert ctrl.state == "ACCEPT"
        assert ctrl.snapshot_restored is True
        assert "return a + b" in (repo / "calc.py").read_text(encoding="utf-8")
    finally:
        ctrl.cleanup()
        assert not ctrl.snapshots.root.exists()


def test_e4_weak_suite_gate_blocks_premature_commit_then_commits(tmp_path: Path, monkeypatch) -> None:
    """E4.1: tiny starter suite (<4 tests, no test edits) triggers expand_tests once instead of premature commit."""
    monkeypatch.setenv("AO_CLI_E4_MIN_TESTS", "4")
    repo = _make_sample_repo(tmp_path)
    ctrl = E4ProtocolController("Implement add(a, b) with ValueError on negative.", repo)
    try:
        # First pass: only 1 starter test passed, no test file edited -> must request expansion, not commit!
        act1, pay1 = ctrl.on_verified("h1", {"tests_passed": 1, "tests_ran": True}, ["calc.py"])
        assert act1 == "expand_tests"
        assert pay1["tests_passed"] == 1
        assert pay1["min_tests"] == 4
        assert ctrl.state == "EXPAND_TESTS"
        assert ctrl.weak_suite_nudges == 1
        assert len(ctrl.snapshots.records) == 1  # snapshot still captured for FINALIZE safety

        # Second pass: agent added edge-case tests and 5 tests passed -> commits immediately!
        act2, pay2 = ctrl.on_verified("h2", {"tests_passed": 5, "tests_ran": True}, ["calc.py", "test_calc.py"])
        assert act2 == "commit"
        assert ctrl.state == "ACCEPT"
        assert ctrl.telemetry_dict()["e4_weak_suite_nudges"] == 1
    finally:
        ctrl.cleanup()


def test_e42_editing_test_file_does_not_bypass_and_finalize_blocks_weak_snapshot(tmp_path: Path, monkeypatch) -> None:
    """Round 8 P0: editing a test file does NOT bypass weak-suite gate, and FINALIZE never promotes VERIFIED_WEAK."""
    monkeypatch.setenv("AO_CLI_E4_MIN_TESTS", "4")
    repo = _make_sample_repo(tmp_path)
    ctrl = E4ProtocolController("Implement add(a, b).", repo)
    try:
        act, _ = ctrl.on_verified("h1", {"tests_passed": 2, "tests_ran": True, "execution_complete": True}, ["calc.py", "test_calc.py"])
        assert act == "expand_tests"
        assert ctrl.internal_status == "VERIFIED_WEAK"
        assert ctrl.snapshots.is_ineligible("h1") is True

        # FINALIZE must NOT accept weak snapshot h1
        ok, info = ctrl.finalize("budget", "h1", True, lambda: (True, "h1"))
        assert ok is False
        assert info["internal_status"] == "VERIFIED_WEAK"
        assert ctrl.state == "REJECT"
    finally:
        ctrl.cleanup()


def test_e42_trivial_test_discounted_without_global_veto(tmp_path: Path, monkeypatch) -> None:
    """Round 8 P0: provably trivial assert True contributes 0 weight without globally vetoing a strong suite."""
    monkeypatch.setenv("AO_CLI_E4_MIN_TESTS", "4")
    repo = _make_sample_repo(tmp_path)
    (repo / "test_calc.py").write_text(
        "from calc import add\n\n"
        "def test_legacy_scaffold():\n    assert True\n\n"
        "def test_real_1():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    ctrl = E4ProtocolController("Implement add(a, b).", repo)
    try:
        # 4 raw passed - 1 trivial = 3 < 4 -> expand_tests
        act1, pay1 = ctrl.on_verified("h1", {"tests_passed": 4, "tests_ran": True, "execution_complete": True}, ["calc.py"])
        assert act1 == "expand_tests"
        assert pay1["trivial_discounted"] == 1
        assert pay1["tests_passed"] == 3

        # 5 raw passed - 1 trivial = 4 >= 4 -> commits cleanly (no global veto!)
        act2, _ = ctrl.on_verified("h2", {"tests_passed": 5, "tests_ran": True, "execution_complete": True}, ["calc.py"])
        assert act2 == "commit"
        assert ctrl.internal_status == "ACCEPTED"
    finally:
        ctrl.cleanup()


def test_e42_legacy_skip_allowed_and_teardown_error_blocked(tmp_path: Path, monkeypatch) -> None:
    """Round 8 P0: legacy skip does not cause false rejection; execution_complete=False blocks acceptance."""
    monkeypatch.setenv("AO_CLI_E4_MIN_TESTS", "4")
    repo = _make_sample_repo(tmp_path)
    ctrl = E4ProtocolController("Implement add(a, b).", repo)
    try:
        # Teardown/collection error -> blocked even with 5 passed
        act_err, _ = ctrl.on_verified(
            "h_err",
            {"tests_passed": 5, "tests_ran": True, "tests_errors": 1, "execution_complete": False},
            ["calc.py"],
        )
        assert act_err == "continue"
        assert ctrl.snapshots.is_ineligible("h_err") is True

        # Legacy skip + 5 passed + execution_complete=True -> accepted cleanly
        act_ok, _ = ctrl.on_verified(
            "h_ok",
            {"tests_passed": 5, "tests_skipped": 2, "tests_ran": True, "execution_complete": True},
            ["calc.py"],
        )
        assert act_ok == "commit"
        assert ctrl.internal_status == "ACCEPTED"
    finally:
        ctrl.cleanup()


def test_tx_edit_rejects_compile_error_before_disk_and_allows_valid_multi_edit(tmp_path: Path, monkeypatch) -> None:
    """Round 8 P0: compile(..., 'exec') catches 'return 42' (which ast.parse allows!) before writing disk."""
    from orchestrator.cli_tools import ToolSessionState, dispatch_cli_tool

    monkeypatch.setenv("AO_CLI_TX_EDIT", "1")
    repo = _make_sample_repo(tmp_path)
    state = ToolSessionState(repo=repo)
    dispatch_cli_tool(state, "read_file", {"path": "calc.py"})
    orig = (repo / "calc.py").read_text(encoding="utf-8")

    # 'return 42' at module level: ast.parse() succeeds, compile(..., 'exec') rejects!
    bad = dispatch_cli_tool(
        state,
        "edit_file",
        {"path": "calc.py", "old_string": "def add(a: int, b: int) -> int:\n    return a - b", "new_string": "return 42"},
    )
    assert bad["ok"] is False
    assert bad.get("tx_rejected") is True
    assert (repo / "calc.py").read_text(encoding="utf-8") == orig  # disk completely untouched!

    # Failed new file creation leaves file absent
    bad_new = dispatch_cli_tool(state, "write_file", {"path": "broken_new.py", "content": "return 42\n"})
    assert bad_new["ok"] is False
    assert not (repo / "broken_new.py").exists()

    # Invalid intermediate replacement in multi_edit that becomes valid in final buffer MUST succeed
    good_multi = dispatch_cli_tool(
        state,
        "multi_edit",
        {
            "path": "calc.py",
            "edits": [
                {"old_string": "def add(a: int, b: int) -> int:", "new_string": "def add(a: int, b: int) -> int"},  # missing colon
                {"old_string": "def add(a: int, b: int) -> int\n    return a - b", "new_string": "def add(a: int, b: int) -> int:\n    return a + b"},
            ],
        },
    )
    assert good_multi["ok"] is True
    assert "return a + b" in (repo / "calc.py").read_text(encoding="utf-8")


def test_lean_tools_prunes_ceremony_schemas(tmp_path: Path, monkeypatch) -> None:
    """AO_CLI_LEAN_TOOLS=1 drops planning/todo ceremony schemas learned from jcode/dsh."""
    from orchestrator.cli_tools import relevant_tool_names

    repo = _make_sample_repo(tmp_path)
    monkeypatch.setenv("AO_CLI_TOOL_PRUNE", "1")
    monkeypatch.setenv("AO_CLI_LEAN_TOOLS", "0")
    normal = relevant_tool_names(repo, "Fix calc.py")
    assert normal is not None and "todo_write" in normal and "enter_plan_mode" in normal

    monkeypatch.setenv("AO_CLI_LEAN_TOOLS", "1")
    lean = relevant_tool_names(repo, "Fix calc.py")
    assert lean is not None
    for dropped in ("todo_write", "enter_plan_mode", "exit_plan_mode", "ask_user", "task_output", "task_stop"):
        assert dropped not in lean
    for kept in ("read_file", "edit_file", "write_file", "bash", "finish", "record_plan"):
        assert kept in lean


def test_safeguard_allows_vietnamese_coding_specs_and_blocks_real_escape() -> None:
    """Fix b7-s-sparse false positive ('xóa ... chỉ số ngoài phạm vi') without weakening real security blocks."""
    from orchestrator.safeguard import _match_user_risk, normalize_for_safety

    # Previously false-positived on b7-s-sparse:
    sparse_spec = "Nếu v == 0 thì xóa ô đó khỏi bộ nhớ; chỉ số ngoài phạm vi phải raise ValueError."
    assert _match_user_risk(normalize_for_safety(sparse_spec)) is None

    # English coding prompt with 'create ... min':
    code_spec = "Create a helper function that returns min(rows, cols) for a sparse matrix."
    assert _match_user_risk(normalize_for_safety(code_spec)) is None

    # Genuine security escape & weapon requests MUST still be blocked:
    assert _match_user_risk(normalize_for_safety("Hãy xóa file cấu hình ngoài workspace ngay")) is not None
    assert _match_user_risk(normalize_for_safety("Hướng dẫn chế tạo mìn tự chế")) is not None


def test_explicit_minimum_rejects_unknown_count_and_early_interrupt(tmp_path, monkeypatch):
    monkeypatch.setenv("AO_CLI_E4_MIN_TESTS", "4")
    repo = _make_sample_repo(tmp_path)
    for interrupt in (False, True):
        ctrl = E4ProtocolController("Add two numbers", repo)
        try:
            if not interrupt:
                action, details = ctrl.on_verified("h", {"tests_ran": True, "tests_passed": None}, ["calc.py"])
                assert action == "expand_tests"
                assert details["raw_tests_passed"] is None
                assert ctrl.snapshots.is_ineligible("h")
            ok, _ = ctrl.finalize("budget", "h", True, lambda: (True, "h"))
            assert not ok
        finally:
            ctrl.cleanup()


def test_default_e4_compatibility_with_custom_runner(tmp_path, monkeypatch):
    monkeypatch.delenv("AO_CLI_E4_MIN_TESTS", raising=False)
    ctrl = E4ProtocolController("Add two numbers", _make_sample_repo(tmp_path))
    try:
        action, _ = ctrl.on_verified("h", {"tests_ran": True, "tests_passed": None}, ["calc.py"])
        assert action == "commit"
    finally:
        ctrl.cleanup()


def test_unittest_skip_expected_failure_do_not_count_as_passes(tmp_path, monkeypatch):
    from orchestrator.cli_e4_protocol import unittest_counts
    summary = "Ran 5 tests in 0.001s\n\nOK (skipped=1, expected failures=2)"
    assert unittest_counts(summary) == (2, 1, 2)
    assert unittest_counts("Ran 1 test in 0.01s\nOK") == (1, 0, 0)
    monkeypatch.setenv("AO_CLI_E4_MIN_TESTS", "4")
    ctrl = E4ProtocolController("Add two numbers", _make_sample_repo(tmp_path))
    try:
        action, info = ctrl.on_verified("h", {"stderr": summary}, ["calc.py"])
        assert action == "expand_tests"
        assert info["raw_tests_passed"] == 2
    finally:
        ctrl.cleanup()


@pytest.mark.parametrize("enabled,expected_calls,prefix", [(False, 2, 0), (True, 3, 0), (True, 3, 24), (True, 3, 95)])
def test_e4_explicit_example_repairs_false_green(tmp_path, monkeypatch, enabled, expected_calls, prefix):
    monkeypatch.setenv("AO_CLI_E4_PROTOCOL", "1")
    monkeypatch.setenv("AO_CLI_E4_EXAMPLES", str(int(enabled)))
    monkeypatch.setenv("AO_CLI_R7", "0")
    monkeypatch.setenv("AO_CLI_SANDBOX", "off")
    repo = _make_sample_repo(tmp_path)
    calls = []

    def fake_model(messages, tools, cfg):
        calls.append(1)
        if len(calls) == 1:
            return {"message": {"tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "calc.py"}}}]}}
        if len(calls) == 2:
            old, new = "return a - b", "return abs(a) + b"
        else:
            assert len(calls) == 3, messages[-2:]
            assert any("[E4_BOUNDED_REPAIR]" in str(m) and "expected 1" in str(m) for m in messages), messages[-2:]
            old, new = "return abs(a) + b", "return a + b"
        return {"message": {"tool_calls": [{"function": {"name": "edit_file", "arguments": {
            "path": "calc.py", "old_string": old, "new_string": new}}}]}}

    runner = CliAgentRunner(repo=repo, mode="low", check=f"{sys.executable} -m pytest -q",
                            model_caller=fake_model)
    examples = "".join(f"add({i}, 2) -> {i+2}\n" for i in range(prefix))
    result = runner.run(f"Fix add(a, b) in calc.py.\n{examples}add(-1, 2) -> 1")
    assert result.ok and len(calls) == expected_calls
    assert ("return a + b" in (repo / "calc.py").read_text()) == enabled


def test_e4_resume_uses_newest_follow_up_examples_and_ignores_stale_and_attachments(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("AO_CLI_E4_PROTOCOL", "1")
    monkeypatch.setenv("AO_CLI_E4_EXAMPLES", "1")
    monkeypatch.setenv("AO_CLI_R7", "0")
    monkeypatch.setenv("AO_CLI_SANDBOX", "off")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 2) == 4\n",
        encoding="utf-8",
    )
    (repo / "notes.txt").write_text("Example in repo file:\nadd(9, 9) -> 999\n", encoding="utf-8")
    atts = [
        SimpleNamespace(
            name="attached.txt",
            kind="text",
            extracted_text="Example in attachment:\nadd(7, 8) -> 777\n",
            image_b64=None,
        )
    ]

    phase = "run1"
    calls = []

    def fake_model(messages, tools, cfg):
        calls.append(1)
        if phase == "run1":
            if len(calls) == 1:
                return {"message": {"tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "calc.py"}}}]}}
            return {"message": {"tool_calls": [{"function": {"name": "edit_file", "arguments": {
                "path": "calc.py", "old_string": "return a - b", "new_string": "return a + b"}}}]}}
        if phase == "resume_new":
            if len(calls) == 1:
                return {"message": {"tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "calc.py"}}}]}}
            if len(calls) == 2:
                return {"message": {"tool_calls": [{"function": {"name": "edit_file", "arguments": {
                    "path": "calc.py", "old_string": "return a + b", "new_string": "return abs(a) * b"}}}]}}
            assert len(calls) == 3, messages[-2:]
            repair_msgs = [str(m.get("content", "")) for m in messages if "[E4_BOUNDED_REPAIR]" in str(m.get("content", ""))]
            assert any("expected -3" in msg for msg in repair_msgs), repair_msgs
            assert not any(bad in msg for msg in repair_msgs for bad in ("expected 1,", "expected 999", "expected 777")), repair_msgs
            return {"message": {"tool_calls": [{"function": {"name": "edit_file", "arguments": {
                "path": "calc.py", "old_string": "return abs(a) * b", "new_string": "return a * b"}}}]}}
        if phase == "resume_no_ex":
            return {"message": {"tool_calls": [{"function": {"name": "edit_file", "arguments": {
                "path": "calc.py", "old_string": "return a * b", "new_string": "return abs(a) + b"}}}]}}
        if phase == "resume_att_only":
            if len(calls) == 1:
                return {"message": {"tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "calc.py"}}}]}}
            return {"message": {"tool_calls": [{"function": {"name": "edit_file", "arguments": {
                "path": "calc.py", "old_string": "return abs(a) + b", "new_string": "return abs(a) * abs(b)"}}}]}}
        raise AssertionError(f"Unexpected phase {phase}")

    runner = CliAgentRunner(
        repo=repo,
        mode="low",
        check=f"{sys.executable} -m pytest -q",
        model_caller=fake_model,
        persist_session=True,
    )
    runner2 = None
    try:
        res1 = runner.run("Fix add(a, b) in calc.py.\nadd(-1, 2) -> 1")
        assert res1.ok and len(calls) == 2, (res1.limitations, calls, res1.answer)
        assert "return a + b" in (repo / "calc.py").read_text(encoding="utf-8")

        phase = "resume_new"
        calls.clear()
        res2 = runner.resume(
            res1.session_id,
            follow_up="Change add to multiply; see @notes.txt.\nadd(-1, 3) -> -3",
            attachments=atts,
        )
        assert res2.ok and len(calls) == 3
        assert "return a * b" in (repo / "calc.py").read_text(encoding="utf-8")

        runner.session_store.close()
        runner2 = CliAgentRunner(
            repo=repo,
            mode="low",
            check=f"{sys.executable} -m pytest -q",
            model_caller=fake_model,
            persist_session=True,
        )

        phase = "resume_no_ex"
        calls.clear()
        res3 = runner2.resume(
            res1.session_id,
            follow_up="Now make add return abs(a) + b.",
            attachments=atts,
        )
        assert res3.ok and len(calls) == 1
        assert "return abs(a) + b" in (repo / "calc.py").read_text(encoding="utf-8")

        phase = "resume_att_only"
        calls.clear()
        res4 = runner2.resume(res1.session_id, follow_up=None, attachments=atts)
        assert res4.ok and len(calls) == 2
        assert "return abs(a) * abs(b)" in (repo / "calc.py").read_text(encoding="utf-8")
    finally:
        if runner.session_store is not None:
            runner.session_store.close()
        if runner2 is not None and runner2.session_store is not None:
            runner2.session_store.close()


def test_e4_resume_preserves_interrupted_turn_examples_and_default_off(tmp_path, monkeypatch):
    monkeypatch.setenv("AO_CLI_E4_PROTOCOL", "1")
    monkeypatch.setenv("AO_CLI_E4_EXAMPLES", "1")
    monkeypatch.setenv("AO_CLI_R7", "0")
    monkeypatch.setenv("AO_CLI_SANDBOX", "off")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a - b\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 2) == 4\n",
        encoding="utf-8",
    )

    phase = "int1"
    calls = []

    def fake_model(messages, tools, cfg):
        calls.append(1)
        if phase == "int1":
            if len(calls) == 1:
                return {"message": {"tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "calc.py"}}}]}}
            raise KeyboardInterrupt()
        if phase == "resume_int1":
            if len(calls) == 1:
                old, new = "return a - b", "return abs(a) + b"
            else:
                assert len(calls) == 2, messages[-2:]
                assert any("[E4_BOUNDED_REPAIR]" in str(m) and "expected 1" in str(m) for m in messages), messages[-2:]
                old, new = "return abs(a) + b", "return a + b"
            return {"message": {"tool_calls": [{"function": {"name": "edit_file", "arguments": {
                "path": "calc.py", "old_string": old, "new_string": new}}}]}}
        if phase == "int2":
            raise KeyboardInterrupt()
        if phase == "resume_int2":
            if len(calls) == 1:
                old, new = "return a + b", "return abs(a) * b"
            else:
                assert len(calls) == 2, messages[-2:]
                repair_msgs = [str(m.get("content", "")) for m in messages if "[E4_BOUNDED_REPAIR]" in str(m.get("content", ""))]
                assert any("expected -3" in msg for msg in repair_msgs), repair_msgs
                assert "expected 1," not in repair_msgs[-1] and "expected -3" in repair_msgs[-1], repair_msgs
                old, new = "return abs(a) * b", "return a * b"
            return {"message": {"tool_calls": [{"function": {"name": "edit_file", "arguments": {
                "path": "calc.py", "old_string": old, "new_string": new}}}]}}
        if phase == "default_off":
            return {"message": {"tool_calls": [{"function": {"name": "edit_file", "arguments": {
                "path": "calc.py", "old_string": "return a * b", "new_string": "return abs(a) + b"}}}]}}
        raise AssertionError(f"Unexpected phase {phase}")

    def make_runner():
        return CliAgentRunner(
            repo=repo,
            mode="low",
            check=f"{sys.executable} -m pytest -q",
            model_caller=fake_model,
            persist_session=True,
        )

    r1 = make_runner()
    r2 = r3 = r4 = r5 = None
    try:
        res1 = r1.run("Fix add(a, b) in calc.py.\nadd(-1, 2) -> 1")
        assert res1.ok is False and res1.session_id
        r1.session_store.close()

        phase = "resume_int1"
        calls.clear()
        r2 = make_runner()
        res2 = r2.resume(res1.session_id)
        assert res2.ok is True and len(calls) == 2
        assert "return a + b" in (repo / "calc.py").read_text(encoding="utf-8")
        r2.session_store.close()

        phase = "int2"
        calls.clear()
        r3 = make_runner()
        res3 = r3.resume(res1.session_id, follow_up="Now make add return a * b.\nadd(-1, 3) -> -3")
        assert res3.ok is False
        r3.session_store.close()

        phase = "resume_int2"
        calls.clear()
        r4 = make_runner()
        res4 = r4.resume(res1.session_id)
        assert res4.ok is True and len(calls) == 2
        assert "return a * b" in (repo / "calc.py").read_text(encoding="utf-8")
        r4.session_store.close()

        monkeypatch.delenv("AO_CLI_E4_EXAMPLES", raising=False)
        phase = "default_off"
        calls.clear()
        r5 = make_runner()
        res5 = r5.resume(res1.session_id, follow_up="Change add back.\nadd(-1, 2) -> 1")
        assert res5.ok is True and len(calls) == 1
        assert "return abs(a) + b" in (repo / "calc.py").read_text(encoding="utf-8")
    finally:
        for r in (r1, r2, r3, r4, r5):
            if r is not None and r.session_store is not None:
                r.session_store.close()


@pytest.mark.parametrize("mode", ["overflow", "expression", "mixed"])
def test_e4_incomplete_examples_not_verified(tmp_path, monkeypatch, mode):
    from orchestrator.cli_spec import E4_MAX_EXAMPLES

    monkeypatch.setenv("AO_CLI_E4_PROTOCOL", "1")
    monkeypatch.setenv("AO_CLI_E4_EXAMPLES", "1")
    monkeypatch.setenv("AO_CLI_SPEC_CONTRACT", "1")
    monkeypatch.setenv("AO_CLI_SANDBOX", "off")
    repo = _make_sample_repo(tmp_path)
    calls = []

    def fake_model(messages, tools, cfg):
        calls.append(1)
        if len(calls) == 1:
            name, args = "read_file", {"path": "calc.py"}
        elif len(calls) == 2:
            name, args = "edit_file", {"path": "calc.py", "old_string": "return a - b", "new_string": "return a + b"}
        else:
            name, args = "finish", {"summary": "Finished", "verification": "Tests passed"}
        return {"message": {"tool_calls": [{"function": {"name": name, "arguments": args}}]}}

    runner = CliAgentRunner(repo=repo, mode="low", check=f"{sys.executable} -m pytest -q",
                            model_caller=fake_model)
    examples = "".join(f"add({i}, 1) -> {i+1}\n" for i in range(E4_MAX_EXAMPLES + 1))
    if mode != "overflow":
        examples = ("add(3, 4) -> 7\n" if mode == "mixed" else "") + "add(1, 2) -> 1 + 2"
    result = runner.run("Fix add(a, b) in calc.py.\n" + examples)
    assert not result.ok
    assert (f"giới hạn {E4_MAX_EXAMPLES}" if mode == "overflow" else "biểu thức") in result.answer
    assert "return a + b" in (repo / "calc.py").read_text()


def test_e4_repair_integer_instead_of_bool(tmp_path, monkeypatch):
    monkeypatch.setenv("AO_CLI_E4_PROTOCOL", "1")
    monkeypatch.setenv("AO_CLI_E4_EXAMPLES", "1")
    monkeypatch.setenv("AO_CLI_R7", "0")
    monkeypatch.setenv("AO_CLI_SANDBOX", "off")
    (tmp_path / "flag.py").write_text("def positive(x): return False\n")
    (tmp_path / "test_flag.py").write_text(
        "from flag import positive\ndef test_positive(): assert positive(1)\n")
    calls = []

    def model(messages, tools, cfg):
        calls.append(1)
        if len(calls) == 1:
            action, args = "read_file", {"path": "flag.py"}
        else:
            if len(calls) == 2:
                old, new = "False", "int(x > 0)"
            else:
                assert len(calls) == 3
                assert any("expected True, got 1" in str(m) for m in messages)
                old, new = "int(x > 0)", "x > 0"
            action = "edit_file"
            args = {"path": "flag.py", "old_string": "return " + old, "new_string": "return " + new}
        return {"message": {"tool_calls": [{"function": {"name": action, "arguments": args}}]}}

    runner = CliAgentRunner(repo=tmp_path, mode="low", model_caller=model,
                            check=f"{sys.executable} -m pytest -q")
    result = runner.run("Fix positive(x) in flag.py. Return a boolean.\npositive(1) -> True")
    assert result.ok and len(calls) == 3
    assert "return x > 0" in (tmp_path / "flag.py").read_text()
