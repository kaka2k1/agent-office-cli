"""Hàng đợi đơn giản: 1 worker thread chạy tuần tự các task 'queued' (cũ nhất trước)."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from .core import Office
from .operator_auth import agent_env
from .iot import IoTRunner
from .runners import ClaudeRunner, MockRunner, RunContext, RunResult


class Worker(threading.Thread):
    def __init__(self, office: Office, api_url: str = "http://127.0.0.1:8765",
                 mock_delay: float | None = None, poll: float = 0.3):
        super().__init__(daemon=True, name="ao-worker")
        self.office = office
        self.api_url = api_url
        self.mock_delay = mock_delay
        self.poll = poll
        self.tokens: dict[int, str] = {}
        self.current: int | None = None
        self._stop_ev = threading.Event()
        self._wake = threading.Event()

    def wake(self) -> None:
        self._wake.set()

    def stop(self) -> None:
        self._stop_ev.set()
        self._wake.set()

    def run(self) -> None:
        while not self._stop_ev.is_set():
            t = self.office.db.one("SELECT * FROM tasks WHERE status='queued' ORDER BY id LIMIT 1")
            if not t:
                self._wake.wait(self.poll)
                self._wake.clear()
                continue
            try:
                self.run_task(t)
            except Exception:  # noqa: BLE001 — worker không được chết
                self.office.set_status(t["id"], "failed", "Lỗi orchestrator: " + traceback.format_exc()[-300:],
                                       error="orchestrator_error", finished_at=time.time())
            finally:
                self.current = None

    def _runner(self, kind: str):
        if kind == "claude":
            return ClaudeRunner(self.api_url, self.tokens)
        if kind == "uav_mission":
            from .uav_mission import UAVMissionRunner

            return UAVMissionRunner()
        if kind == "uav_review":
            from .uav_review import UAVReviewRunner

            return UAVReviewRunner()
        if kind == "specialist_local":
            from .specialist_runner import SpecialistRunner

            return SpecialistRunner()
        if kind == "iot_local":
            return IoTRunner()
        if kind == "uav_plan":
            from .uav_plan_agent import UAVPlanRunner

            return UAVPlanRunner()
        if kind in ("code_agent", "dynamic_agent"):
            from .code_agent import CodeAgentRunner, DynamicAgentRunner

            return CodeAgentRunner() if kind == "code_agent" else DynamicAgentRunner()
        if kind == "iot_agent":
            from .iot_agent import IoTAgentRunner

            return IoTAgentRunner()
        return MockRunner(self.mock_delay)

    def run_task(self, t: dict) -> None:
        office = self.office
        self.current = t["id"]
        office.set_status(t["id"], "running", "Worker bắt đầu chạy",
                          started_at=t["started_at"] or time.time(), finished_at=None)
        ctx = RunContext(office, office.get_task(t["id"]))
        try:
            res = self._runner(t["runner"]).run(ctx)
        except Exception as e:  # noqa: BLE001
            res = RunResult(False, error=f"{type(e).__name__}: {e}")
        cur = office.get_task(t["id"])
        cost = (cur["cost_usd"] or 0) + (res.cost_usd or 0)
        office.db.update("tasks", t["id"], cost_usd=cost, session_id=res.session_id or cur["session_id"])
        if res.awaiting_approval:
            return
        if cur["status"] == "failed":  # đã bị huỷ trong lúc chạy
            return
        if not res.ok:
            office.set_status(t["id"], "failed", f"Runner thất bại: {res.error}", error=res.error,
                              result=res.summary, finished_at=time.time())
            return
        office.set_status(t["id"], "review", "Agent nộp kết quả, chạy done_check", result=res.summary)
        ok, msg = self.done_check(ctx)
        office.db.add_event(t["id"], t["agent_id"], "done_check", ("ĐẠT: " if ok else "KHÔNG ĐẠT: ") + msg)
        if ok:
            office.set_status(t["id"], "done", "Hoàn thành", finished_at=time.time(), error=None)
        else:
            office.set_status(t["id"], "failed", "done_check không đạt", error="done_check: " + msg,
                              finished_at=time.time())

    def done_check(self, ctx: RunContext) -> tuple[bool, str]:
        if ctx.task["runner"] == "iot_agent":  # evidence lives in RESULT.md (tool calls + SHA-256), not evidence.json
            result = ctx.workspace / "RESULT.md"
            text = result.read_text(encoding="utf-8") if result.is_file() else ""
            missing = [h for h in ("Bằng chứng", "Kết luận", "Khuyến nghị", "Giới hạn") if h not in text]
            return (not missing, "RESULT.md đủ 4 mục" if not missing else "RESULT.md thiếu mục: " + ", ".join(missing))
        local_answer = ctx.task["runner"] == "specialist_local"
        if local_answer or (ctx.workspace / "SOURCE_ANSWER.md").is_file():
            result = ctx.workspace / "RESULT.md"
            if not result.is_file() or not result.read_text(encoding="utf-8").strip():
                return False, "RESULT.md rỗng hoặc chưa được tạo"
            if local_answer:
                return True, "Đã nộp câu trả lời trong RESULT.md"
        script = ctx.profile.get("done_check")
        if not script:
            return True, "profile không có done_check"
        path = Path(ctx.profile["_dir"]) / script
        try:
            p = subprocess.run([sys.executable, str(path), str(ctx.workspace)], capture_output=True,
                               text=True, timeout=60, cwd=str(ctx.workspace),
                               env=agent_env(AO_DONE_CRITERIA=ctx.task["done_criteria"] or ""))
        except subprocess.TimeoutExpired:
            return False, "done_check quá 60s"
        msg = (p.stdout.strip() or p.stderr.strip())[-300:] or f"exit {p.returncode}"
        return p.returncode == 0, msg
