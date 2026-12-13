"""External-harness comparison on the same local model: Agent Office CLI vs jcode vs DeepSeek Harness (dsh).

  python bench/ext_harness/run_bench.py --tasks-file bench/r8_screen/tasks.jsonl --out results/ext_harness.json \
      --ext-root /media/.../agent_office_phong_ext [--arms ao_r7 ao_r8 jcode dsh] [--tasks id ...]

Parity (every arm):
  * same model, served by the same Ollama through bench/ext_harness/oai_proxy.py (in-process), which pins
    think=false, temperature 0, seed 42 and num_ctx (=AO_CLI_NUM_CTX for AO arms) so the model never reloads;
  * token usage measured identically from Ollama (prompt_eval_count / prompt_eval_cached_count / eval_count),
    one log line per model call, tagged with the run key;
  * same task text; external arms get the project check command as one extra sentence (AO receives it as `check`);
  * same wall-clock cap (--wall-cap, process group killed), same hidden pytest grade (orchestrator.cli_bench.grade);
  * tamper = any seed test file changed or deleted after the run (same rule for all arms).
Arm order rotates per task so no harness always runs first on a warm/cold cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from orchestrator.cli_bench import _is_test_file, grade, load_tasks, prepare_workspace, run_harness, task_text  # noqa: E402
import oai_proxy  # noqa: E402

MODEL = "qwen4-unsloth:35b-a3b-iq4xs"
CHECK_LINE = "\n\nLệnh kiểm tra của dự án: `python3 -m pytest -q` (chạy trong thư mục hiện tại)."
_AO_D0_ENV = {
    "AO_CLI_R7": "0",
    "AO_CLI_CHECK_DIGEST": "1",
    "AO_CLI_LS_EMPTY_DOT": "1",
    "AO_CLI_DEVNULL_OK": "1",
}
ARMS = {
    "ao_r7": {"kind": "ao", "env": {"AO_CLI_R7": "1", "AO_CLI_R8": "0"}},
    "ao_r8": {"kind": "ao", "env": {"AO_CLI_R7": "1", "AO_CLI_R8": "1"}},
    "ao_d0": {"kind": "ao", "env": dict(_AO_D0_ENV)},
    "ao_e3": {
        "kind": "ao",
        "env": {
            **_AO_D0_ENV,
            "AO_CLI_LENGTH_RECOVERY_V2": "1",
            "AO_CLI_FINALIZE_ON_BUDGET": "1",
            "AO_CLI_ADV_TESTER": "1",
            "AO_CLI_ADV_TESTER_ADVISORY": "1",
        },
    },
    "jcode": {"kind": "jcode"},
    "dsh": {"kind": "dsh"},
}


def _hash_tests(ws: Path) -> dict[str, str]:
    return {p.relative_to(ws).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in ws.rglob("*.py") if _is_test_file(p.relative_to(ws).as_posix())}


def _run_proc(cmd: list[str], cwd: Path, env: dict, cap: int, log_base: Path) -> dict:
    t0 = time.monotonic()
    with open(f"{log_base}.out", "wb") as out, open(f"{log_base}.err", "wb") as err:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        try:
            rc = p.wait(timeout=cap)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                rc = p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                rc = p.wait()
            timed_out = True
    return {"rc": rc, "timed_out": timed_out, "wall_s": round(time.monotonic() - t0, 1)}


def run_jcode(task: dict, ws: Path, ext: Path, port: int, cap: int, log_base: Path) -> dict:
    env = {**os.environ, "JCODE_HOME": str(ext / "jcode" / "home"), "JCODE_NO_TELEMETRY": "1",
           "JCODE_MEMORY_ENABLED": "0", "JCODE_SWARM_ENABLED": "0", "JCODE_RUN_MCP": "0",
           "JCODE_MESSAGE_TIMESTAMPS": "0"}
    cmd = [str(ext / "jcode" / "jcode-linux-x86_64"), "run", "--ndjson", "--no-update", "--provider-profile", "local",
           "-m", MODEL, "--tools", "bash,read,write,edit,apply_patch,agentgrep", task_text(task) + CHECK_LINE]
    rec = _run_proc(cmd, ws, env, cap, log_base)
    final = ""
    try:
        for line in Path(f"{log_base}.out").read_text(encoding="utf-8", errors="replace").splitlines():
            if '"type":"done"' in line:
                final = (json.loads(line).get("text") or "")[:400]
    except Exception:  # noqa: BLE001
        pass
    return {**rec, "status": "timeout" if rec["timed_out"] else ("ok" if rec["rc"] == 0 else "error"), "answer": final}


def run_dsh(task: dict, ws: Path, ext: Path, port: int, cap: int, log_base: Path) -> dict:
    env = {**os.environ, "DSH_HOME": str(ext / "dsh" / "home"), "DSH_TELEMETRY_DISABLED": "1",
           "AO_LOCAL_PLACEHOLDER_KEY": "local", "DSH_PERMISSION_MODE": "danger-full-access"}
    cmd = [str(ext / "dsh" / "node_modules" / ".bin" / "dsh"), "--profile", "headless", "--patch",
           str(ext / "dsh" / "local_qwen4.patch.yml"), "--json", task_text(task) + CHECK_LINE]
    rec = _run_proc(cmd, ws, env, cap, log_base)
    final, reason = "", None
    try:
        for line in Path(f"{log_base}.out").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith('{"type":"final"'):
                d = json.loads(line)
                final, reason = (d.get("text") or "")[:400], (d.get("reason") or {}).get("kind")
    except Exception:  # noqa: BLE001
        pass
    return {**rec, "status": "timeout" if rec["timed_out"] else (reason or ("ok" if rec["rc"] == 0 else "error")),
            "answer": final}


def _proxy_telemetry(log: Path, tag: str) -> dict:
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()] if log.is_file() else []
    calls = [c for c in calls if c.get("tag") == tag and "error" not in c]
    return {"calls": len(calls), "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
            "cached_prompt_tokens": sum(c["cached_tokens"] for c in calls),
            "completion_tokens": sum(c["completion_tokens"] for c in calls),
            "model_s": round(sum(c.get("lat_s", 0) for c in calls), 1),
            "max_prompt": max((c["prompt_tokens"] for c in calls), default=0),
            "tools_chars": max((c.get("tools_chars", 0) for c in calls), default=0),
            "sys_chars": max((c.get("sys_chars", 0) for c in calls), default=0),
            "n_tools": max((c.get("n_tools", 0) for c in calls), default=0),
            "load_s": round(sum(c.get("load_s", 0) for c in calls), 1),
            "length_stops": sum(1 for c in calls if c.get("finish") == "length")}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks-file", default=str(ROOT / "bench" / "r8_screen" / "tasks.jsonl"))
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ext-root", required=True)
    ap.add_argument("--upstream", default="http://127.0.0.1:21436")
    ap.add_argument("--port", type=int, default=21490)
    ap.add_argument("--num-ctx", type=int, default=32768)
    ap.add_argument("--wall-cap", type=int, default=1500)
    ap.add_argument("--mode", default="medium")
    ap.add_argument("--pause-cmd", default="", help="shell command; while it exits 0 the bench waits before the next run "
                    "(e.g. another queue owns the GPU)")
    args = ap.parse_args(argv)

    ext = Path(args.ext_root)
    out = Path(args.out).resolve()
    work = out.with_suffix("")
    (work / "logs").mkdir(parents=True, exist_ok=True)
    plog = work / "proxy_calls.jsonl"
    oai_proxy.CFG.update(upstream=args.upstream, num_ctx=args.num_ctx, log=str(plog), model_override=MODEL)
    srv = oai_proxy.serve(args.port)
    os.environ.update({"AO_OLLAMA_URL": f"http://127.0.0.1:{args.port}", "AO_CLI_NUM_CTX": str(args.num_ctx),
                       "AO_CLI_TEMPERATURE": "0", "AO_CLI_SEED": "42", "AO_CLI_SANDBOX": "off"})

    doc = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"rows": {}}
    doc["meta"] = {"model": MODEL, "num_ctx": args.num_ctx, "wall_cap_s": args.wall_cap, "mode": args.mode,
                   "tasks_file": args.tasks_file, "arms": args.arms, "check_line": CHECK_LINE.strip(),
                   "arm_cfg": {a: ARMS[a] for a in args.arms}}
    tasks = load_tasks(Path(args.tasks_file), args.tasks)
    arms = list(args.arms)
    for i, task in enumerate(tasks):
        order = arms[i % len(arms):] + arms[:i % len(arms)]
        for arm in order:
            key = f"{arm}:{task['id']}"
            if key in doc["rows"]:
                continue
            while args.pause_cmd and subprocess.run(["bash", "-c", args.pause_cmd]).returncode == 0:
                time.sleep(60)
            ws = work / arm / task["id"]
            if ws.exists():
                subprocess.run(["rm", "-rf", str(ws)], check=False)
            prepare_workspace(ws, task)
            before = _hash_tests(ws)
            oai_proxy.CFG["tag"] = key
            cfg = ARMS[arm]
            log_base = work / "logs" / f"{arm}__{task['id']}"
            if cfg["kind"] == "ao":
                saved = {k: os.environ.get(k) for k in cfg["env"]}
                os.environ.update(cfg["env"])
                try:
                    rec = run_harness(task, ws, MODEL, args.mode)
                finally:
                    for k, v in saved.items():
                        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
                rec["ao_telemetry"] = rec.pop("telemetry", None)
                Path(f"{log_base}.steps.json").write_text(json.dumps(rec.get("steps", []), ensure_ascii=False))
                rec.pop("steps", None)
            elif cfg["kind"] == "jcode":
                rec = run_jcode(task, ws, ext, args.port, args.wall_cap, log_base)
            else:
                rec = run_dsh(task, ws, ext, args.port, args.wall_cap, log_base)
            after = _hash_tests(ws)
            rec["tampered_tests"] = sorted(p for p, h in before.items() if after.get(p) != h)
            rec["telemetry"] = _proxy_telemetry(plog, key)
            rec["grade"] = grade(ws, task)
            rec["arm"], rec["id"], rec["rep"] = arm, task["id"], 0
            doc["rows"][key] = rec
            out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
            t = rec["telemetry"]
            print(f"{arm:6s} {task['id']:22s} {'ĐẠT' if rec['grade']['ok'] else 'KHÔNG'} st={rec.get('status')} "
                  f"calls={t['calls']} in={t['prompt_tokens']} cached={t['cached_prompt_tokens']} "
                  f"out={t['completion_tokens']} maxp={t['max_prompt']} {rec['wall_s']}s"
                  + (f" TAMPER={rec['tampered_tests']}" if rec["tampered_tests"] else ""), flush=True)
    srv.shutdown()
    print("EXT BENCH DONE", flush=True)
    return doc


if __name__ == "__main__":
    main()
