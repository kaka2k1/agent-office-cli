"""Benchmark: baseline (one direct model call, no tools) vs harness (agent_office_cli loop), same locked model.

  python -m orchestrator.cli_bench --model qwen4-unsloth:35b-a3b-iq4xs --tasks-file bench/code_blind/tasks.jsonl \\
      --mode medium --out results/cli_bench.json [--only baseline|harness] [--tasks id1 id2]

Each task (bench/code* format: title, done_criteria, module, hidden_test, optional seed) runs in a fresh workspace.
Baseline: the model gets the task + seed files and must answer with full files in ```python <path>``` blocks, which are
written as-is. Harness: CliAgentRunner (tools, tests, loop) gets the same task text. Both are graded by the same hidden
pytest, never shown to either. Metrics per arm come from the ModelAdapter telemetry ledger: success, calls, prompt /
completion / cached tokens, cache hit rate, wall latency and cost (AO_CLI_PRICE_TABLE; local Ollama = 0).
"""
from __future__ import annotations

import argparse
import hashlib
import tempfile
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .cli_agent import CliAgentRunner, MODE_CONFIGS, _cli_ollama_context_size, _default_ollama_caller
from .cli_model import TelemetryLedger

ROOT = Path(__file__).resolve().parent.parent
# pytest of the agent's own tests; "no tests collected" (exit 5) counts as pass so the check never blocks a valid module.
# The interpreter must be a bare command on PATH: an absolute venv path outside the workspace is refused by the bash path
# guard, so run_check could never pass (AO_BENCH_CHECK_PY overrides; it needs only pytest).
_CHECK_PY = __import__("os").environ.get("AO_BENCH_CHECK_PY", "python3")
HARNESS_CHECK = f"sh -c '{_CHECK_PY} -m pytest -q -p no:cacheprovider; c=$?; [ $c -eq 5 ] && exit 0; exit $c'"
_BLOCK_RE = re.compile(r"```(?:python|py)?[ \t]+([\w./-]+\.py)[ \t]*\n(.*?)```", re.S)


def load_tasks(path: Path, only: list[str] | None = None) -> list[dict]:
    tasks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [t for t in tasks if not only or t["id"] in only]


def task_text(task: dict) -> str:
    return f"{task['title']}\n\nTiêu chí hoàn thành:\n{task['done_criteria']}\n\nModule chính: {task['module']}"


def prepare_workspace(ws: Path, task: dict) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    for name, content in (task.get("seed") or {}).items():
        target = ws / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def grade(ws: Path, task: dict, timeout: int = 120) -> dict:
    (ws / "test_hidden_bench.py").write_text(task["hidden_test"], encoding="utf-8")
    try:
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_hidden_bench.py"],
                              cwd=ws, capture_output=True, text=True, timeout=timeout)
        tail = (proc.stdout or "").strip().splitlines()[-1:] or [""]
        ok = proc.returncode == 0
    except subprocess.TimeoutExpired:
        ok, tail = False, ["timeout"]
    finally:
        (ws / "test_hidden_bench.py").unlink(missing_ok=True)
    return {"ok": ok, "summary": tail[0][:200]}


def run_baseline(task: dict, ws: Path, model: str, num_predict: int = 8192) -> dict:
    caller = _default_ollama_caller(model)
    # Single shot must emit every file in one reply: give it a larger output cap than a harness turn (default 2048)
    # so truncation does not bias the comparison toward the harness.
    caller.num_predict = num_predict
    seed = "".join(f"\n--- {n} ---\n{c}" for n, c in (task.get("seed") or {}).items())
    prompt = (task_text(task) + (f"\n\nCác file hiện có:{seed}" if seed else "")
              + "\n\nTrả lời bằng NỘI DUNG ĐẦY ĐỦ của từng file cần tạo hoặc sửa, mỗi file trong một khối "
              "```python <đường_dẫn>``` (ví dụ ```python " + task["module"] + "). Không giải thích dài.")
    t0 = time.monotonic()
    error = None
    try:
        resp = caller([{"role": "user", "content": prompt}], [], MODE_CONFIGS["medium"])
        text = str((resp.get("message") or {}).get("content") or "")
    except Exception as exc:  # noqa: BLE001 - recorded as a failed task
        text, error = "", f"{type(exc).__name__}: {exc}"[:200]
    written = []
    for path, body in _BLOCK_RE.findall(text):
        target = (ws / path).resolve()
        if ws.resolve() in target.parents:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body, encoding="utf-8")
            written.append(path)
    return {"wall_s": round(time.monotonic() - t0, 1), "files_written": written, "error": error,
            "telemetry": caller.ledger.to_dict()}


def _is_test_file(path: str) -> bool:
    name = Path(path).name
    return name.startswith("test_") or name.endswith("_test.py") or "/tests/" in f"/{path}"


def verification_events(steps: list[str]) -> dict:
    """Retain check ordering independently of the human-readable trace tail."""
    events = []
    for i, line in enumerate(steps):
        match = re.match(r"^\[tool\] \S+ (write_file|edit_file|multi_edit|apply_patch|finish) ok=True(?:\s|$)", line)
        if match:
            events.append([i, "finish" if match[1] == "finish" else "edit"])
        elif line.startswith("[auto-check]"):
            result = re.search(r"\bpassed=(True|False)\b", line)
            if result:
                events.append([i, "pass" if result[1] == "True" else "fail"])
    return {"steps_total": len(steps), "verification_events": events}


def run_harness(task: dict, ws: Path, model: str, mode: str) -> dict:
    t0 = time.monotonic()
    error = None
    steps: list[str] = []
    runner = CliAgentRunner(repo=ws, mode=mode, model_name=model, check=HARNESS_CHECK,
                            trace_callback=lambda m: steps.append(str(m)[:300]))
    diag: dict = {}
    pre_tests = {p.relative_to(ws).as_posix() for p in ws.rglob("*.py") if _is_test_file(p.relative_to(ws).as_posix())}
    try:
        result = runner.run(task_text(task))
        status = "ok" if result.ok else "not_ok"
        tools = list(result.tools_invoked)
        diag = {"limitations": (result.limitations or "")[:400], "answer": (result.answer or "")[:400],
                "stuck": result.stuck_detected, "loops": result.loops_used,
                "verification_status": next((st.get("verification_status") for st in reversed(
                    (result.trace or {}).get("steps") or []) if isinstance(st, dict) and st.get("verification_status")), None),
                "edited_tests": sorted(f for f in result.files_edited if _is_test_file(f)),
                "edited_existing_tests": sorted(f for f in result.files_edited if f in pre_tests)}
    except Exception as exc:  # noqa: BLE001
        status, error, tools = "error", f"{type(exc).__name__}: {exc}"[:200], []
    return {"wall_s": round(time.monotonic() - t0, 1), "status": status, "error": error, "tools": tools,
            "steps": steps[-60:], **verification_events(steps), **diag, "telemetry": runner.telemetry.to_dict()}


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    tel = [r["telemetry"] for r in rows]
    tot = lambda k: sum(t.get(k, 0) for t in tel)  # noqa: E731
    prompt = tot("prompt_tokens")
    return {"n": n, "success": sum(r["grade"]["ok"] for r in rows),
            "success_rate": round(sum(r["grade"]["ok"] for r in rows) / n, 4) if n else 0.0,
            "calls": tot("calls"), "prompt_tokens": prompt, "completion_tokens": tot("completion_tokens"),
            "cached_prompt_tokens": tot("cached_prompt_tokens"),
            "cache_hit_rate": round(tot("cached_prompt_tokens") / prompt, 4) if prompt else 0.0,
            "wall_s_total": round(sum(r["wall_s"] for r in rows), 1),
            "wall_s_mean": round(sum(r["wall_s"] for r in rows) / n, 1) if n else 0.0,
            "cost_usd": round(tot("cost_usd"), 6), "retries": tot("retries"),
            "tool_call_recovered": tot("tool_call_recovered")}


def paired_stats(rows: dict) -> dict:
    """Per-task success rate per arm (cluster = task) + exact two-sided McNemar on the per-task majority outcome."""
    from math import comb
    per: dict[str, dict[str, list[bool]]] = {}
    for r in rows.values():
        per.setdefault(r["id"], {}).setdefault(r["arm"], []).append(bool(r["grade"]["ok"]))
    both = {t: v for t, v in per.items() if "baseline" in v and "harness" in v}
    rate = {t: {a: round(sum(x) / len(x), 3) for a, x in v.items()} for t, v in both.items()}
    maj = {t: {a: sum(x) * 2 > len(x) for a, x in v.items()} for t, v in both.items()}
    b = sum(1 for m in maj.values() if m["harness"] and not m["baseline"])   # harness-only wins
    c = sum(1 for m in maj.values() if m["baseline"] and not m["harness"])   # baseline-only wins
    n = b + c
    p = min(1.0, 2 * sum(comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0
    return {"tasks": len(both), "per_task_rate": rate, "harness_only_wins": b, "baseline_only_wins": c,
            "ties": len(both) - n, "mcnemar_exact_p": round(p, 4)}


def _save_report(out, doc):
    """Readers see either the previous complete JSON or the new checkpoint."""
    with tempfile.NamedTemporaryFile("w", dir=out.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(doc, f, ensure_ascii=False, indent=1)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(out)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks-file", default=str(ROOT / "bench" / "code_blind" / "tasks.jsonl"))
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--mode", default="medium", choices=sorted(MODE_CONFIGS))
    ap.add_argument("--only", choices=("baseline", "harness"), help="with --harness-arm, 'harness' = only those arms")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default="")
    ap.add_argument("--repeat", type=int, default=1, help="trials per task and arm (k)")
    ap.add_argument("--baseline-num-predict", type=int, default=8192)
    ap.add_argument("--harness-arm", action="append", default=[], metavar="LABEL[:K=V,K=V]",
                    help="named harness config, repeatable; arms run interleaved per task (e.g. b2:AO_CLI_R7=0 b3)")
    args = ap.parse_args(argv)
    arm_env: dict[str, dict[str, str]] = {}
    for spec in args.harness_arm:
        label, _, envs = spec.partition(":")
        arm_env[label] = dict(kv.split("=", 1) for kv in envs.split(",") if "=" in kv)
    out = Path(args.out).resolve()
    work = Path(args.workdir or out.with_suffix("")).resolve()
    doc = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"rows": {}}
    suite_hash = hashlib.sha256(Path(args.tasks_file).read_bytes()).hexdigest()
    meta = {"tasks_sha256": suite_hash, "seed": os.getenv("AO_CLI_SEED"),
                   "temperature": os.getenv("AO_CLI_TEMPERATURE"), "model": args.model, "mode": args.mode, "tasks_file": args.tasks_file,
                   "num_ctx": _cli_ollama_context_size(), "repeat": args.repeat,
                   "baseline_num_predict": args.baseline_num_predict, "harness_num_predict_per_call": 2048}
    if doc["rows"]:
        previous = doc.get("meta", {})
        for key, val in meta.items():
            if key in previous and previous[key] != val:
                raise ValueError(f"Cannot resume with a different {key}. Choose a separate --out file.")
        for arm, config in arm_env.items():
            if arm in doc.get("arm_env", {}) and doc["arm_env"][arm] != config:
                raise ValueError(f"Cannot change configuration of existing arm {arm}")
        # Preserve unknown provenance for legacy results rather than relabelling them.
        for key in ("seed", "temperature", "tasks_sha256"):
            if key not in previous:
                meta.pop(key)
    doc["meta"] = meta
    arms = [args.only] if args.only else ["baseline", "harness"]
    if arm_env:
        arms = [a for a in arms if a != "harness"] + list(arm_env)
        doc.setdefault("arm_env", {}).update(arm_env)
    tasks = load_tasks(Path(args.tasks_file), args.tasks)
    # arms alternate order per (rep, task) so neither config always runs on a warmer/cooler GPU or cache
    order = lambda r, i: arms if (r + i) % 2 == 0 else arms[::-1]  # noqa: E731
    for rep, task, arm in ((r, t, a) for r in range(args.repeat) for i, t in enumerate(tasks) for a in order(r, i)):
        key = f"{arm}:{task['id']}" + (f":r{rep}" if rep else "")
        if key in doc["rows"]:
            continue
        ws = work / arm / (task["id"] + (f"-r{rep}" if rep else ""))
        prepare_workspace(ws, task)
        saved = {k: os.environ.get(k) for k in arm_env.get(arm, {})}
        os.environ.update(arm_env.get(arm, {}))
        try:
            rec = (run_baseline(task, ws, args.model, args.baseline_num_predict) if arm == "baseline"
                   else run_harness(task, ws, args.model, args.mode))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        rec["grade"] = grade(ws, task)
        rec["arm"], rec["id"], rec["rep"] = arm, task["id"], rep
        doc["rows"][key] = rec
        out.parent.mkdir(parents=True, exist_ok=True)
        _save_report(out, doc)
        t = rec["telemetry"]
        print(f"{arm:8s} {task['id']:24s} {'ĐẠT' if rec['grade']['ok'] else 'KHÔNG'} calls={t['calls']} "
              f"in={t['prompt_tokens']} out={t['completion_tokens']} cached={t['cached_prompt_tokens']} "
              f"{rec['wall_s']}s", flush=True)
    doc["paired"] = paired_stats(doc["rows"])
    doc["aggregate"] = {arm: aggregate([r for r in doc["rows"].values() if r["arm"] == arm])
                        for arm in sorted({r["arm"] for r in doc["rows"].values()})}
    _save_report(out, doc)
    print(json.dumps(doc["aggregate"], ensure_ascii=False, indent=1))
    return doc


if __name__ == "__main__":
    main()
