"""Coding-agent bench graded by HIDDEN tests (bench/code/tasks.jsonl): each task runs through the real Office/worker
path (routing -> code_agent runner -> policy gate -> done_check), then the hidden pytest file is copied into a COPY of
the workspace and run there. Success = every hidden test passes.

  python -m orchestrator.code_agent_eval --model gemma4:12b --out results/code/gemma4_12b.json [--tasks c-lru ...]
Results are appended to the regression ledger (orchestrator/eval_ledger.py, bench "code").
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import sys
import time
from pathlib import Path

from . import sandbox

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "bench" / "code" / "tasks.jsonl"


def _case_id(value: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."} or Path(value).name != value:
        raise ValueError("Benchmark case id must be one path component")
    return value


def load(path: Path = TASKS) -> list[dict]:
    tasks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for task in tasks:
        _case_id(task["id"])
    return tasks


def _hidden_argv(argv: list[str], run: Path) -> list[str]:
    mode = sandbox.mode()
    if mode == "off":
        return argv
    ok, info = sandbox.bwrap_usable()
    if not ok:
        if mode == "bwrap":
            raise sandbox.SandboxUnavailable(info)
        print(f"Cảnh báo: chấm kiểm thử ẩn không có bwrap ({info}).", file=sys.stderr)
        return argv
    # Mount only the interpreter and system libraries. Agent output may import code while collecting tests.
    paths = [Path(path) for path in ("/usr", "/lib", "/lib64", "/bin", sys.base_prefix, sys.prefix)]
    runtime = []
    for path in sorted(set(paths), key=lambda path: len(path.parts)):
        if path.is_dir() and not any(path.is_relative_to(parent) for parent in runtime):
            runtime.append(path)
    prefix = [info, "--die-with-parent", "--unshare-net", "--unshare-pid", "--unshare-ipc",
              "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
    for path in runtime:
        prefix.extend(["--ro-bind", str(path), str(path)])
    return [*prefix, "--bind", str(run), str(run), "--chdir", str(run), "--", *argv]


def hidden_check(ws: Path, task: dict, scratch: Path) -> dict:
    run = scratch.resolve() / _case_id(task["id"])
    if run.is_symlink():
        return {"passed": 0, "failed": 0, "ok": False, "tail": "unsafe benchmark workspace"}
    shutil.rmtree(run, ignore_errors=True)
    shutil.copytree(ws, run, symlinks=True, ignore=shutil.ignore_patterns(".agent-home", "__pycache__", ".pytest_cache"))
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=run, prefix="hidden_test_",
                                     suffix=".py", delete=False) as test:
        test.write(task["hidden_test"])
    argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", Path(test.name).name]
    env = {"HOME": str(run), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    try:
        p = subprocess.run(_hidden_argv(argv, run), cwd=run, env=env, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return {"passed": 0, "failed": 0, "ok": False, "tail": "timeout"}
    except (sandbox.SandboxUnavailable, OSError) as exc:
        return {"passed": 0, "failed": 0, "ok": False, "tail": f"sandbox unavailable: {exc}"[:200]}
    tail = (p.stdout or p.stderr).strip().splitlines()[-1:] or [""]
    m_pass = re.search(r"(\d+) passed", tail[0])
    m_fail = re.search(r"(\d+) (failed|error)", tail[0])
    return {"passed": int(m_pass.group(1)) if m_pass else 0, "failed": int(m_fail.group(1)) if m_fail else 0,
            "ok": p.returncode == 0, "tail": tail[0][:200]}


def run_one(task: dict, workdir: Path) -> dict:
    os.environ["AO_WORKSPACES"] = str(workdir / "ws")
    from .core import Office
    from .worker import Worker
    office = Office(db_path=workdir / "eval.db", default_runner="specialist_local")
    t = office.create_task(task["title"], done_criteria=task["done_criteria"])
    for name, content in (task.get("seed") or {}).items():     # existing code the agent must fix/extend
        (Path(t["workspace"]) / name).write_text(content, encoding="utf-8")
    t0 = time.monotonic()
    Worker(office).run_task(office.get_task(t["id"]))
    secs = time.monotonic() - t0
    t = office.get_task(t["id"])
    events = office.events(t["id"])
    hidden = hidden_check(Path(t["workspace"]), task, workdir / "hidden")
    turns = [e for e in events if e["kind"] == "model"]
    return {"id": task["id"], "agent": t["agent_id"], "runner": t["runner"], "status": t["status"],
            "error": t["error"], "secs": round(secs, 1), "turns": len(turns),
            "tool_calls": sum(e["kind"] == "tool_call" for e in events),
            "bounces": sum(e["kind"] == "agent" and "Finish bị trả lại" in e["message"] for e in events),
            "hidden": hidden, "success": hidden["ok"], "ready": t["status"] == "done" and hidden["ok"],
            "hard": bool(task.get("hard")),
            "repeats": sum(e["kind"] == "tool_call" and "lặp lại" in e["message"] for e in events)}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default="")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tasks-file", help="another bench in the same format (e.g. bench/code_blind/tasks.jsonl)")
    args = ap.parse_args(argv)
    os.environ["AO_CODE_AGENT_MODEL"] = args.model
    out = Path(args.out).expanduser().resolve()
    workdir = Path(args.workdir or out.with_suffix("")).resolve()
    src = Path(args.tasks_file).resolve() if args.tasks_file else TASKS
    tasks = [t for t in load(src) if not args.tasks or t["id"] in args.tasks]
    doc = json.loads(out.read_text(encoding="utf-8")) if args.resume and out.is_file() else {"tasks": {}}
    doc["meta"] = {"model": args.model, "bench": "code" if src == TASKS else f"code:{src.parent.name}",
                   "n_tasks": len(tasks)}
    for i, task in enumerate(tasks, 1):
        if task["id"] in doc["tasks"]:
            continue
        rec = run_one(task, workdir / task["id"])
        doc["tasks"][task["id"]] = rec
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        h = rec["hidden"]
        print(f"[{i}/{len(tasks)}] {task['id']}: {'ĐẠT' if rec['success'] else 'KHÔNG'} hidden {h['passed']} pass/"
              f"{h['failed']} fail; status={rec['status']} ready={rec['ready']} "
              f"turns={rec['turns']} bounces={rec['bounces']} "
              f"{rec['secs']}s", flush=True)
    recs = list(doc["tasks"].values())
    for record in recs:
        record["ready"] = record["status"] == "done" and record["success"]
    doc["aggregate"] = {"n": len(recs), "success": sum(r["success"] for r in recs),
                        "ready": sum(r["ready"] for r in recs),
                        "hidden_pass_not_done": sum(r["success"] and r["status"] != "done" for r in recs),
                        "done_check_pass": sum(r["status"] == "done" for r in recs),
                        "hidden_tests_passed": sum(r["hidden"]["passed"] for r in recs),
                        "hard_success": sum(r["success"] for r in recs if r.get("hard")),
                        "n_hard": sum(bool(r.get("hard")) for r in recs),
                        "mean_secs": round(sum(r["secs"] for r in recs) / max(1, len(recs)), 1)}
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(doc["aggregate"], ensure_ascii=False))
    if os.environ.get("AO_EVAL_LEDGER", "") != "off":
        from . import eval_ledger
        eval_ledger.append(doc["meta"]["bench"], tasks, args.model, {r["id"]: r["success"] for r in recs}, str(out))
    return doc


if __name__ == "__main__":
    main()
