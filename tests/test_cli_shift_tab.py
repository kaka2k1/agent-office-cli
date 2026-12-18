"""Tests for Shift+Tab permission mode cycling and /perm slash command."""
from types import SimpleNamespace

import agent_office_cli as cli
from orchestrator.cli_repl import (
    PERMISSION_CYCLE,
    cycle_permission_mode,
    permission_mode_label,
    resolve_permission_mode,
    toolbar_text,
)


def _args(**kw):
    base = {
        "mode": "medium",
        "model_effort": "auto",
        "permission_mode": None,
        "repo": ".",
        "max_loops": 4,
    }
    base.update(kw)
    return SimpleNamespace(**base)


def test_cycle_permission_mode_full_loop():
    a = _args()
    seen = []
    for _ in range(len(PERMISSION_CYCLE)):
        mode, label = cycle_permission_mode(a)
        seen.append((mode, label))
    assert seen == [
        ("acceptEdits", "accept edits"),
        ("plan", "plan"),
        ("bypassPermissions", "auto"),
        ("default", "ask"),
    ]
    assert a.permission_mode == "default"


def test_toolbar_text_reflects_permission_mode():
    a = _args(mode="high", model_effort="medium")
    assert "[ask]" in toolbar_text(a)
    assert "Shift+Tab" in toolbar_text(a)
    cycle_permission_mode(a)
    assert "[accept edits]" in toolbar_text(a)
    cycle_permission_mode(a)
    assert "[plan]" in toolbar_text(a)
    cycle_permission_mode(a)
    assert "[auto]" in toolbar_text(a)


def test_resolve_permission_mode_aliases():
    assert resolve_permission_mode("ask") == "default"
    assert resolve_permission_mode("accept") == "acceptEdits"
    assert resolve_permission_mode("acceptEdits") == "acceptEdits"
    assert resolve_permission_mode("plan") == "plan"
    assert resolve_permission_mode("auto") == "bypassPermissions"
    assert resolve_permission_mode("bypassPermissions") == "bypassPermissions"
    assert resolve_permission_mode("invalid") is None
    assert permission_mode_label(None) == "ask"


def test_slash_perm_command():
    a = _args()
    handled, prompt = cli._apply_slash_workflow(a, "/perm plan")
    assert handled and prompt is None and a.permission_mode == "plan"
    handled, prompt = cli._apply_slash_workflow(a, "/perm auto")
    assert handled and prompt is None and a.permission_mode == "bypassPermissions"
    handled, prompt = cli._apply_slash_workflow(a, "/perm accept")
    assert handled and prompt is None and a.permission_mode == "acceptEdits"
    handled, prompt = cli._apply_slash_workflow(a, "/perm ask")
    assert handled and prompt is None and a.permission_mode == "default"
    handled, prompt = cli._apply_slash_workflow(a, "/perm bogus")
    assert handled and prompt is None and a.permission_mode == "default"
