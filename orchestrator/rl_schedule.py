"""Scheduled RL hybrid rounds on VERIFIED feedback. Decides, snapshots, records. Never promotes.

Flow (driven by deploy/wisdom1/rl_schedule.sh, all logic lives here so it is testable):
  check   read-only decision (no lock, no state write, no snapshot)
  tick    decide -> lock -> sqlite-backup snapshot of the feedback DB -> launcher -> commit (or abort)
  finish  after the run: gate result per stage (rl_hybrid_eval.compare vs the base eval), REPORT.md, state, unlock

Rules kept here:
  * "new verified feedback" = pairs that load_feedback_pairs(db, "verified_only") would feed to DPO and whose
    effective id (max of the correction row id and the id of the verified outcome that confirmed it) is above the
    watermark. A correction confirmed later therefore counts when the outcome arrives, not when it was typed.
  * the watermark and last_run_at advance ONLY after the launcher reported success (commit).
  * a lock file (rl_runs/schedule.lock) means a run is in progress; a lock whose tmux session is gone is stale.
  * promotion is never done here: the operator promotes by hand (POST /api/learn/promote/policy).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path

MIN_NEW = 50
MIN_WEEKLY = 10
WEEK_S = 7 * 86400
LOCK_GRACE_S = 900          # a fresh lock is never stale (launcher may not have created the tmux session yet)
LOCK_MAX_AGE_S = 7 * 86400  # tmux unknown (not installed here) and older than this -> stale
SESSION = "arlsched"
SNAPSHOT_NAME = "feedback_snapshot.db"
STATE_NAME = "schedule_state.json"
LOCK_NAME = "schedule.lock"


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# --------------------------------------------------------------------------------------------- state / lock
def read_state(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_state(path: Path, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def lock_info(path: Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"unreadable": True}
    except (OSError, ValueError):
        return {"unreadable": True}


def tmux_session_alive(session: str = SESSION) -> bool | None:
    """True / False, or None when tmux is not available (unknown)."""
    try:
        return subprocess.run(["tmux", "has-session", "-t", f"={session}"], capture_output=True,
                              timeout=15).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return None


def lock_active(info: dict | None, now: float, session_alive=tmux_session_alive) -> bool:
    """A lock blocks a new run unless it is provably stale. Unknown/unreadable fails closed (blocks)."""
    if info is None:
        return False
    created = info.get("created")
    age = now - created if isinstance(created, (int, float)) else 0.0
    if age < LOCK_GRACE_S:
        return True
    alive = session_alive(info.get("session") or SESSION)
    if alive is None:
        return age < LOCK_MAX_AGE_S
    return bool(alive)


def acquire_lock(path: Path, run: str, now: float, session: str = SESSION) -> bool:
    """Atomic create. False when somebody else holds it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"run": run, "session": session, "pid": os.getpid(), "created": now}, f)
    return True


def release_lock(path: Path, run: str | None = None) -> bool:
    """Remove the lock; with `run`, only when it belongs to that run."""
    info = lock_info(path)
    if info is None:
        return False
    if run is not None and info.get("run") != run:
        return False
    Path(path).unlink(missing_ok=True)
    return True


# --------------------------------------------------------------------------------------------- feedback count
def usable_feedback_ids(db_path: str | Path) -> list[int]:
    """Effective ids of the verified feedback that load_feedback_pairs would train on (read-only)."""
    from .rl_hybrid_episodes import load_feedback_pairs

    path = str(db_path)
    refs = []
    for pair in load_feedback_pairs(path, "verified_only"):
        ref = str(pair.episode_id or "")
        if ref.startswith("feedback:") and ref[9:].isdigit():
            refs.append(int(ref[9:]))
    if not refs:
        return []
    outcome_id: dict[int, int] = {}
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for oid, target in conn.execute(
                "SELECT id, target_ref FROM learn_feedback WHERE signal='outcome' AND verified=1 "
                "AND target_kind='corrected_output' AND label IN (0,1) AND target_ref LIKE 'feedback:%' "
                "ORDER BY id"):
            tail = str(target)[9:]
            if tail.isdigit():
                outcome_id[int(tail)] = oid
    return sorted(max(r, outcome_id.get(r, 0)) for r in refs)


def max_feedback_id(db_path: str | Path) -> int:
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='learn_feedback'").fetchone():
            return 0
        return conn.execute("SELECT COALESCE(MAX(id), 0) FROM learn_feedback").fetchone()[0]


# --------------------------------------------------------------------------------------------- decision
@dataclass
class Decision:
    run: bool
    reason: str
    new_verified: int = 0
    usable_verified: int = 0
    watermark_id: int = 0
    days_since_last_run: float | None = None
    min_new: int = MIN_NEW
    min_weekly: int = MIN_WEEKLY
    in_progress: bool = False
    stale_lock: bool = False
    rule: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def should_run(db_path: str | Path, state: dict, *, now: float | None = None, lock_path: Path | None = None,
               min_new: int | None = None, min_weekly: int | None = None, usable=usable_feedback_ids,
               session_alive=tmux_session_alive) -> Decision:
    """Pure decision. Reads the DB read-only and the lock; writes nothing."""
    now = time.time() if now is None else now
    min_new = env_int("AO_SCHED_MIN_NEW", MIN_NEW) if min_new is None else min_new
    min_weekly = env_int("AO_SCHED_MIN_WEEKLY", MIN_WEEKLY) if min_weekly is None else min_weekly
    watermark = int(state.get("watermark_id") or 0)
    last = state.get("last_run_at")
    days = (now - last) / 86400 if isinstance(last, (int, float)) else None
    ids = usable(db_path)
    new = sum(1 for i in ids if i > watermark)
    base = dict(new_verified=new, usable_verified=len(ids), watermark_id=watermark, days_since_last_run=days,
                min_new=min_new, min_weekly=min_weekly)
    info = lock_info(lock_path) if lock_path else None
    if info is not None:
        if lock_active(info, now, session_alive):
            return Decision(False, f"a run is in progress (lock for {info.get('run', '?')})", in_progress=True, **base)
        base["stale_lock"] = True
    if new >= min_new:
        return Decision(True, f"{new} new verified feedback >= {min_new}", rule="a", **base)
    due = last is None or now - last >= WEEK_S
    if due and new >= min_weekly:
        since = "never run" if last is None else f"{days:.1f} days since last run"
        return Decision(True, f"{since} and {new} new verified feedback >= {min_weekly}", rule="b", **base)
    if due:
        return Decision(False, f"weekly window open but only {new} new verified feedback (< {min_weekly})", **base)
    return Decision(False, f"{new} new verified feedback (< {min_new}); next weekly window in "
                           f"{(WEEK_S - (now - last)) / 86400:.1f} days", **base)


# --------------------------------------------------------------------------------------------- snapshot
def snapshot_db(src: str | Path, dst: str | Path) -> dict:
    """Consistent copy via the sqlite backup API (a read transaction on the source; the source is not modified)."""
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        raise FileNotFoundError(f"feedback DB not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        source = sqlite3.connect(src.resolve().as_uri() + "?mode=ro", uri=True)
    except sqlite3.Error:
        source = sqlite3.connect(src)
    with closing(source), closing(sqlite3.connect(tmp)) as target:
        source.backup(target)
        if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise sqlite3.DatabaseError("snapshot failed integrity_check")
    os.replace(tmp, dst)
    return {"path": str(dst), "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(), "bytes": dst.stat().st_size}


# --------------------------------------------------------------------------------------------- tick
def run_name(now: float) -> str:
    return "sched_" + time.strftime("%Y%m%d_%H%M%S", time.localtime(now))


def prepare(db_path: str | Path, runs: Path, state: dict, now: float, session_alive=tmux_session_alive) -> dict:
    """Lock + run dir + frozen DB copy. The watermark is taken from the SNAPSHOT so that accounting is exact."""
    runs = Path(runs)
    name = run_name(now)
    run_dir = runs / name
    lock = runs / LOCK_NAME
    stale = lock_info(lock)
    if stale is not None and not lock_active(stale, now, session_alive):
        lock.unlink(missing_ok=True)
    if not acquire_lock(lock, name, now):
        raise RuntimeError("lock held: a run is in progress")
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
        snap = snapshot_db(db_path, run_dir / SNAPSHOT_NAME)
        ids = usable_feedback_ids(snap["path"])
        watermark = max_feedback_id(snap["path"])
        prev = int(state.get("watermark_id") or 0)
        launch = {"run": name, "run_dir": str(run_dir), "created_at": now, "watermark_id": watermark,
                  "previous_watermark_id": prev, "usable_verified": len(ids),
                  "new_verified": sum(1 for i in ids if i > prev), "snapshot": snap}
        (run_dir / "launch.json").write_text(json.dumps(launch, indent=1), encoding="utf-8")
        return launch
    except Exception:
        release_lock(lock, name)
        shutil.rmtree(run_dir, ignore_errors=True)
        raise


def commit(state_path: Path, launch: dict, now: float) -> dict:
    """The ONLY place where the watermark / last_run_at advance. Call after a successful launch."""
    state = read_state(state_path)
    state.update(last_run_at=now, watermark_id=launch["watermark_id"], last_run_dir=launch["run_dir"],
                 last_run_name=launch["run"], last_run_status="launched")
    state.setdefault("history", []).append({"run": launch["run"], "at": now, "watermark_id": launch["watermark_id"],
                                            "new_verified": launch["new_verified"]})
    state["history"] = state["history"][-50:]
    write_state(state_path, state)
    return state


def abort(runs: Path, launch: dict) -> None:
    """Launch failed: free the lock and drop the run dir; the state file is not touched."""
    release_lock(Path(runs) / LOCK_NAME, launch["run"])
    shutil.rmtree(launch["run_dir"], ignore_errors=True)


def tick(db_path: str | Path, runs: Path, launcher, *, now: float | None = None, **kw) -> dict:
    """launcher(launch: dict) -> bool. Returns {"launched": bool, "decision": ..., "launch": ...}."""
    now = time.time() if now is None else now
    runs = Path(runs)
    state = read_state(runs / STATE_NAME)
    decision = should_run(db_path, state, now=now, lock_path=runs / LOCK_NAME, **kw)
    out = {"launched": False, "decision": decision.to_dict()}
    if not decision.run:
        return out
    launch = prepare(db_path, runs, state, now, kw.get("session_alive", tmux_session_alive))
    try:
        ok = bool(launcher(launch))
    except Exception as exc:  # launcher failure must never advance state
        out["error"] = f"{type(exc).__name__}: {exc}"
        ok = False
    if not ok:
        abort(runs, launch)
        out["error"] = out.get("error", "launcher reported failure; state not advanced")
        return out
    commit(runs / STATE_NAME, launch, now)
    out.update(launched=True, launch=launch)
    return out


# --------------------------------------------------------------------------------------------- finish / report
def stage_gates(summary: dict, compare_fn=None) -> dict:
    """Gate verdict per trained stage, each compared with the base-model eval of the same run."""
    if compare_fn is None:
        from .rl_hybrid_eval import compare as compare_fn
    evals = summary.get("evals") or {}
    base = evals.get("base")
    stages = {}
    for tag, cand in evals.items():
        if tag == "base":
            continue
        if not base:
            stages[tag] = {"passed": False, "failed_checks": ["no_base_eval"]}
            continue
        try:
            verdict = compare_fn(cand, base)
            failed = sorted(k for k, v in verdict["checks"].items() if not v.get("passed"))
            stages[tag] = {"passed": bool(verdict["passed"]), "failed_checks": failed}
        except Exception as exc:
            stages[tag] = {"passed": False, "failed_checks": [f"compare_error: {type(exc).__name__}: {exc}"]}
    return stages


def report_text(run: str, run_dir: Path, status: str, summary: dict | None, gates: dict, launch: dict) -> str:
    fb = ((summary or {}).get("manifest") or {}).get("feedback") or {}
    lines = [f"# Báo cáo vòng RL theo lịch: {run}", "",
             f"- Trạng thái: **{status}**",
             f"- Feedback đã xác minh dùng để huấn luyện: {fb.get('pairs', '?')} cặp "
             f"(mới so với lần trước: {launch.get('new_verified', '?')}; watermark id {launch.get('watermark_id', '?')})",
             f"- DB đóng băng: `{run_dir / SNAPSHOT_NAME}` (sha256 {str((launch.get('snapshot') or {}).get('sha256', ''))[:16]}...)",
             f"- Vòng tốt nhất theo huấn luyện: {(summary or {}).get('best') or 'không có'}", "",
             "## Cổng đánh giá (rl_hybrid_eval.compare so với model gốc cùng run)", ""]
    if not gates:
        lines.append("Không có stage nào được đánh giá.")
    for tag, g in gates.items():
        lines.append(f"- {tag}: {'ĐẠT' if g['passed'] else 'KHÔNG ĐẠT'}"
                     + ("" if g["passed"] else f" ({', '.join(g['failed_checks'][:6])}"
                        f"{'...' if len(g['failed_checks']) > 6 else ''})"))
    lines += ["", "## Quan trọng", "",
              "Hệ thống KHÔNG tự promote. Kết quả trên chỉ so với model gốc; cổng thật (so với policy đang chạy, "
              "policy_probe) chạy khi đề xuất. Người vận hành quyết định:", "",
              "```bash", "T=$(cat ~/.config/agent_office/phong.token)",
              f"curl -s -X POST 127.0.0.1:8765/api/learn/policies -H \"X-AO-Operator: $T\" "
              f"-H 'Content-Type: application/json' -d '{{\"run_dir\":\"{run}\",\"round\":\"round_N\"}}'",
              "curl -s 127.0.0.1:8765/api/learn/policies | python3 -m json.tool | head -60   # xem gate, lấy policy_id",
              "# chỉ khi đã xem eval và gate đạt:",
              "curl -s -X POST 127.0.0.1:8765/api/learn/promote/policy -H \"X-AO-Operator: $T\" "
              "-H 'Content-Type: application/json' -d '{\"policy_id\": ID, \"note\": \"...\"}'", "```", ""]
    return "\n".join(lines)


def finish(runs: Path, run_dir: Path, exit_code: int, *, now: float | None = None, compare_fn=None) -> dict:
    """Record the gate result in state + REPORT.md and release the lock. Never promotes."""
    now = time.time() if now is None else now
    runs, run_dir = Path(runs), Path(run_dir)
    run = run_dir.name
    try:
        launch = json.loads((run_dir / "launch.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        launch = {}
    summary = None
    try:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    status = "completed" if exit_code == 0 and summary else "failed"
    gates = stage_gates(summary, compare_fn) if summary else {}
    (run_dir / "REPORT.md").write_text(report_text(run, run_dir, status, summary, gates, launch), encoding="utf-8")
    state = read_state(runs / STATE_NAME)
    state.update(last_run_status=status, last_gate={
        "run": run, "at": now, "status": status, "exit_code": exit_code, "stages": gates,
        "any_stage_passed": any(g["passed"] for g in gates.values()), "best": (summary or {}).get("best"),
        "promoted": False})
    write_state(runs / STATE_NAME, state)
    release_lock(runs / LOCK_NAME, run)
    return state["last_gate"]


# --------------------------------------------------------------------------------------------- CLI
def _defaults() -> tuple[str, str]:
    base = Path(os.environ.get("AO_BASE") or Path.home() / "agent_office_phong")
    return (os.environ.get("AO_SCHED_DB") or str(base / "agent_office" / "data" / "agent_office.db"),
            os.environ.get("AO_SCHED_RUNS") or str(base / "rl_runs"))


def main(argv=None) -> int:
    db_default, runs_default = _defaults()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=("check", "tick", "finish"))
    p.add_argument("--db", default=db_default)
    p.add_argument("--runs", default=runs_default)
    p.add_argument("--launcher", help="tick: shell command; {run_dir} and {run} are substituted; exit 0 = launched")
    p.add_argument("--run-dir", help="finish: the run directory")
    p.add_argument("--exit-code", type=int, default=0)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    runs = Path(a.runs)
    if a.command == "check":
        d = should_run(a.db, read_state(runs / STATE_NAME), lock_path=runs / LOCK_NAME)
        print(json.dumps(d.to_dict(), ensure_ascii=False) if a.json else
              f"{'RUN' if d.run else 'SKIP'}: {d.reason} (new_verified={d.new_verified}, watermark={d.watermark_id})")
        return 0
    if a.command == "tick":
        if not a.launcher:
            p.error("tick needs --launcher")

        def launcher(launch: dict) -> bool:
            cmd = a.launcher.replace("{run_dir}", launch["run_dir"]).replace("{run}", launch["run"])
            return subprocess.run(cmd, shell=True).returncode == 0

        out = tick(a.db, runs, launcher)
        print(json.dumps(out, ensure_ascii=False) if a.json else
              ("LAUNCHED " + out["launch"]["run"] if out["launched"] else
               f"NOT LAUNCHED: {out.get('error') or out['decision']['reason']}"))
        return 0 if out["launched"] or "error" not in out else 1
    if not a.run_dir:
        p.error("finish needs --run-dir")
    gate = finish(runs, Path(a.run_dir), a.exit_code)
    print(json.dumps(gate, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
