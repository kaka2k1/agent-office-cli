"""Background task manager (tracked strictly by PID) and lightweight REPL timer scheduler."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class BackgroundTask:
    task_id: str
    command: str
    pid: int
    log_path: Path
    started_at: float
    process: subprocess.Popen[Any] | None = field(default=None, repr=False)

    def poll_status(self) -> dict[str, Any]:
        rc = self.process.poll() if self.process is not None else None
        running = rc is None
        tail = ""
        if self.log_path.is_file():
            try:
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            except OSError:
                pass
        return {
            "task_id": self.task_id,
            "pid": self.pid,
            "command": self.command,
            "running": running,
            "returncode": rc,
            "elapsed_s": round(time.time() - self.started_at, 1),
            "log_tail": tail,
        }


class BackgroundManager:
    """Spawn, inspect, and stop background shell commands cleanly by PID."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo.resolve()
        self.tasks: dict[str, BackgroundTask] = {}
        self._seq = 0

    def start(self, command: str) -> dict[str, Any]:
        if sys.platform == "win32":
            return {"error": "Chạy nền chưa dùng được trên Windows thuần; hãy chạy lệnh ở một cửa sổ khác."}
        self._seq += 1
        tid = f"bg-{self._seq}"
        log_dir = Path(tempfile.gettempdir()) / "ao_cli_bg"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"{tid}_{int(time.time())}.log"
        fh = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            ["/bin/bash", "-lc", command],
            cwd=str(self.repo),
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        fh.close()
        task = BackgroundTask(task_id=tid, command=command, pid=proc.pid, log_path=log_path, started_at=time.time(), process=proc)
        self.tasks[tid] = task
        return task.poll_status()

    def list_tasks(self) -> list[dict[str, Any]]:
        return [t.poll_status() for t in self.tasks.values()]

    def status(self, task_id: str) -> dict[str, Any] | None:
        t = self.tasks.get(task_id)
        return t.poll_status() if t else None

    def kill(self, task_id: str) -> bool:
        t = self.tasks.get(task_id)
        if not t:
            return False
        try:
            os.killpg(t.pid, signal.SIGTERM)
            if t.process is not None:
                try:
                    t.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(t.pid, signal.SIGKILL)
            return True
        except ProcessLookupError:
            return True
        except OSError:
            return False


@dataclass
class ScheduledJob:
    job_id: str
    delay_s: float
    prompt: str
    repeat: bool = False
    max_iterations: int | None = None
    created_at: float = field(default_factory=time.time)
    fired: int = 0
    cancelled: bool = False
    completed: bool = False
    _timer: threading.Timer | None = field(default=None, repr=False)


class ReplScheduler:
    """In-process one-shot or recurring timer scheduler for interactive REPL sessions."""

    def __init__(self, on_fire: Callable[[ScheduledJob], None] | None = None) -> None:
        self.jobs: dict[str, ScheduledJob] = {}
        self.pending_prompts: list[str] = []
        self._pending_items: list[tuple[str, str]] = []
        self._on_fire = on_fire
        self._seq = 0
        self._lock = threading.Lock()
        self._wake_event = threading.Event()

    def add(
        self,
        delay_s: float,
        prompt: str,
        *,
        repeat: bool = False,
        max_iterations: int | None = None,
    ) -> ScheduledJob:
        if delay_s <= 0:
            raise ValueError("delay_s must be > 0")
        if not str(prompt or "").strip():
            raise ValueError("prompt must not be empty")
        if max_iterations is not None:
            max_iterations = int(max_iterations)
            if max_iterations < 1:
                raise ValueError("max_iterations must be >= 1")
        with self._lock:
            self._seq += 1
            jid = f"sched-{self._seq}"
            job = ScheduledJob(
                job_id=jid,
                delay_s=float(delay_s),
                prompt=str(prompt).strip(),
                repeat=bool(repeat),
                max_iterations=max_iterations,
            )
            self.jobs[jid] = job
            self._arm(job)
            return job

    def _arm(self, job: ScheduledJob) -> None:
        def _trigger():
            with self._lock:
                if job.cancelled or job.completed:
                    return
                job.fired += 1
                self.pending_prompts.append(job.prompt)
                self._pending_items.append((job.job_id, job.prompt))
                self._wake_event.set()
                can_repeat = job.repeat and (
                    job.max_iterations is None or job.fired < job.max_iterations
                )
                if can_repeat:
                    self._arm(job)
                else:
                    job.completed = True
            if self._on_fire:
                self._on_fire(job)

        t = threading.Timer(job.delay_s, _trigger)
        t.daemon = True
        job._timer = t
        t.start()

    def has_due(self) -> bool:
        with self._lock:
            return bool(self._pending_items)

    def has_active_jobs(self) -> bool:
        with self._lock:
            return any(not j.cancelled and not j.completed for j in self.jobs.values())

    def pop_due(self) -> list[tuple[str, str]]:
        """Drain and return all fired (job_id, prompt) pairs in FIFO order."""
        with self._lock:
            items = list(self._pending_items)
            self._pending_items.clear()
            self.pending_prompts.clear()
            self._wake_event.clear()
            return items

    def wait_for_due(self, timeout: float = 0.5) -> bool:
        """Block up to timeout seconds until at least one scheduled job fires."""
        return self._wake_event.wait(timeout=timeout)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                return False
            job.cancelled = True
            if job._timer:
                job._timer.cancel()
            return True

    def cancel_all(self) -> int:
        with self._lock:
            count = 0
            for job in self.jobs.values():
                if not job.cancelled and not job.completed:
                    count += 1
                job.cancelled = True
                if job._timer:
                    job._timer.cancel()
            return count

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "job_id": j.job_id,
                    "delay_s": j.delay_s,
                    "repeat": j.repeat,
                    "max_iterations": j.max_iterations,
                    "fired": j.fired,
                    "cancelled": j.cancelled,
                    "completed": j.completed,
                    "prompt": j.prompt[:120],
                }
                for j in self.jobs.values()
            ]


_ACTIVE_SCHEDULER_LOCK = threading.Lock()
_ACTIVE_SCHEDULER: ReplScheduler | None = None


def set_active_scheduler(scheduler: ReplScheduler | None) -> None:
    """Register or clear the process-wide REPL scheduler so the LLM `schedule` tool can access it."""
    global _ACTIVE_SCHEDULER
    with _ACTIVE_SCHEDULER_LOCK:
        _ACTIVE_SCHEDULER = scheduler


def get_active_scheduler() -> ReplScheduler | None:
    """Return the active REPL scheduler if running inside an interactive session."""
    with _ACTIVE_SCHEDULER_LOCK:
        return _ACTIVE_SCHEDULER
