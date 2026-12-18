"""Tests for v0.2.5 autonomous `schedule` tool, recurring ReplScheduler, and /schedule slash commands."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from orchestrator.cli_background import (
    ReplScheduler,
    get_active_scheduler,
    set_active_scheduler,
)
from orchestrator.cli_tools import ToolSessionState, dispatch_cli_tool, get_tool_specs


def test_repl_scheduler_repeat_and_max_iterations():
    sched = ReplScheduler()
    try:
        job = sched.add(0.03, "check bots", repeat=True, max_iterations=2)
        assert job.repeat is True
        assert job.max_iterations == 2
        assert sched.has_active_jobs() is True

        assert sched.wait_for_due(timeout=0.5) is True
        time.sleep(0.12)
        due = sched.pop_due()
        assert len(due) == 2
        assert all(jid == job.job_id and p == "check bots" for jid, p in due)
        assert sched.has_due() is False
        assert sched.has_active_jobs() is False

        jobs = sched.list_jobs()
        assert jobs[0]["fired"] == 2
        assert jobs[0]["completed"] is True
        assert jobs[0]["max_iterations"] == 2
    finally:
        sched.cancel_all()


def test_schedule_tool_in_specs_and_dispatch(tmp_path: Path):
    spec_names = [s["function"]["name"] for s in get_tool_specs(mode="medium")]
    assert "schedule" in spec_names

    sched = ReplScheduler()
    set_active_scheduler(sched)
    try:
        state = ToolSessionState(repo=tmp_path)
        res = dispatch_cli_tool(
            state,
            "schedule",
            {
                "action": "add",
                "delay_s": 0.04,
                "prompt": "inspect status",
                "repeat": True,
                "max_iterations": 2,
            },
        )
        assert res["ok"] is True
        assert res["in_repl"] is True
        assert res["repeat"] is True
        assert res["max_iterations"] == 2
        jid = res["job_id"]

        listed = dispatch_cli_tool(state, "schedule", {"action": "list"})
        assert listed["ok"] is True
        assert any(j["job_id"] == jid for j in listed["jobs"])

        cancelled = dispatch_cli_tool(state, "schedule", {"action": "cancel", "job_id": jid})
        assert cancelled["ok"] is True
        assert sched.has_active_jobs() is False

        # Add two more and cancel_all
        dispatch_cli_tool(state, "schedule", {"action": "add", "delay_s": 60, "prompt": "p1"})
        dispatch_cli_tool(state, "schedule", {"action": "add", "delay_s": 60, "prompt": "p2"})
        cleared = dispatch_cli_tool(state, "schedule", {"action": "cancel_all"})
        assert cleared["ok"] is True
        assert cleared["cancelled_count"] == 2
    finally:
        sched.cancel_all()
        set_active_scheduler(None)
        assert get_active_scheduler() is None


def test_schedule_slash_command_repeat_and_clear(tmp_path: Path, capsys):
    import agent_office_cli as cli

    args = argparse.Namespace(repo=str(tmp_path))
    try:
        handled, wf = cli._apply_slash_workflow(args, "/schedule repeat 30 max=5 Check progress")
        assert handled is True
        assert wf is None
        out = capsys.readouterr().out
        assert "lặp mỗi 30s (tối đa 5 lần)" in out

        handled2, _ = cli._apply_slash_workflow(args, "/schedule list")
        assert handled2 is True
        out2 = capsys.readouterr().out
        assert "repeat(max=5)" in out2
        assert "ACTIVE" in out2

        handled3, _ = cli._apply_slash_workflow(args, "/schedule clear")
        assert handled3 is True
        out3 = capsys.readouterr().out
        assert "Đã huỷ 1 lịch hẹn" in out3
    finally:
        if getattr(args, "_scheduler", None):
            args._scheduler.cancel_all()
        set_active_scheduler(None)
