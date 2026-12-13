#!/usr/bin/env python3
"""Step 8 (Q1 Roadmap): Public benchmark evaluation (30-task Python subset) with matched-model parity.

Supports:
  - Aider Polyglot Python exercises (--source aider-polyglot, default)
  - SWE-bench Lite / Verified JSONL (--source swebench-lite | swebench-verified)

Runs matched-model evaluation comparing Agent Office (`ao_d0`, `ao_e3`), `jcode`, `dsh`, and
`mini_swe` (if installed; otherwise skips with a clear install command) through
`bench/ext_harness/oai_proxy.py` so every arm uses identical model parameters
(`think=false`, `temperature=0`, `seed=42`, fixed `num_ctx`) and identical Ollama token accounting.

Examples:
  # 1. Stage deterministic 30-task Aider Polyglot Python subset (no GPU needed)
  python bench/q1_eval/run_public_bench.py --source aider-polyglot --fetch --fetch-only \\
      --tasks-file bench/q1_eval/staged/aider_polyglot_py30.jsonl

  # 2. Run matched-model evaluation on ubuntu-ts
  python bench/q1_eval/run_public_bench.py \\
      --tasks-file bench/q1_eval/staged/aider_polyglot_py30.jsonl \\
      --arms ao_d0 ao_e3 jcode dsh mini_swe \\
      --ext-root /media/ubuntu/01DAD1BE54173750/agent_office_phong_ext \\
      --upstream http://127.0.0.1:21436 --num-ctx 16384 --wall-cap 900 \\
      --out results/public_aider_py30.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import random
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench" / "ext_harness"))

from orchestrator.cli_bench import (  # noqa: E402
    _is_test_file,
    grade,
    load_tasks,
    prepare_workspace,
    run_harness,
    task_text,
)
import oai_proxy  # noqa: E402

DEFAULT_MODEL = "qwen4-unsloth:35b-a3b-iq4xs"
DEFAULT_STAGED = ROOT / "bench" / "q1_eval" / "staged" / "aider_polyglot_py30.jsonl"
AIDER_POLYGLOT_TARBALL = "https://github.com/Aider-AI/polyglot-benchmark/archive/refs/heads/main.tar.gz"
CHECK_LINE = "\n\nProject verification command: `python3 -m pytest -q` (run in the current directory)."

_AO_D0_ENV = {
    "AO_CLI_R7": "0",
    "AO_CLI_CHECK_DIGEST": "1",
    "AO_CLI_LS_EMPTY_DOT": "1",
    "AO_CLI_DEVNULL_OK": "1",
}

ARMS: dict[str, dict[str, Any]] = {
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
    "mini_swe": {"kind": "mini_swe"},
}


# ---------------------------------------------------------------------------
# Dataset staging (--fetch)
# ---------------------------------------------------------------------------


def _extract_aider_polyglot_from_dir(py_exercises_dir: Path, limit: int, seed: int) -> list[dict[str, Any]]:
    """Convert Exercism Python exercises from Aider Polyglot into tasks.jsonl records."""
    candidates: list[dict[str, Any]] = []
    for ex_dir in sorted(p for p in py_exercises_dir.iterdir() if p.is_dir()):
        docs = ex_dir / ".docs" / "instructions.md"
        if not docs.is_file():
            continue
        test_files = sorted(p for p in ex_dir.glob("*_test.py") if p.is_file())
        if not test_files:
            continue
        src_files = sorted(
            p for p in ex_dir.glob("*.py")
            if p.is_file() and not p.name.endswith("_test.py") and not p.name.startswith("test_")
        )
        if not src_files:
            continue

        instructions = docs.read_text(encoding="utf-8", errors="replace").strip()
        append_docs = ex_dir / ".docs" / "instructions.append.md"
        if append_docs.is_file():
            instructions += "\n\n" + append_docs.read_text(encoding="utf-8", errors="replace").strip()

        seed_map = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in src_files}
        hidden_test = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in test_files)
        slug = ex_dir.name
        candidates.append({
            "id": f"polyglot-py-{slug}",
            "source": "aider-polyglot",
            "title": f"Implement Python exercise `{slug}`",
            "done_criteria": instructions,
            "module": src_files[0].name,
            "seed": seed_map,
            "hidden_test": hidden_test,
        })

    if not candidates:
        raise RuntimeError(f"No valid Python exercises found under {py_exercises_dir}")

    rng = random.Random(seed)
    if len(candidates) > limit:
        chosen = sorted(rng.sample(candidates, limit), key=lambda t: t["id"])
    else:
        chosen = candidates
    return chosen


def fetch_aider_polyglot(out_jsonl: Path, limit: int, seed: int, local_repo: Path | None = None) -> list[dict[str, Any]]:
    """Stage a reproducible N-task Python subset from Aider Polyglot."""
    if local_repo is not None:
        py_dir = local_repo / "python" / "exercises" / "practice"
        if not py_dir.is_dir():
            py_dir = local_repo
        tasks = _extract_aider_polyglot_from_dir(py_dir, limit=limit, seed=seed)
    else:
        print(f"[fetch] Downloading {AIDER_POLYGLOT_TARBALL} ...", flush=True)
        req = urllib.request.Request(AIDER_POLYGLOT_TARBALL, headers={"User-Agent": "agent-office-q1-eval/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
        stage_tmp = out_jsonl.parent / "_polyglot_extract"
        if stage_tmp.exists():
            shutil.rmtree(stage_tmp)
        stage_tmp.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            members = [m for m in tf.getmembers() if "/python/exercises/practice/" in m.name]
            for m in members:
                if ".." in Path(m.name).parts:
                    continue
                tf.extract(m, stage_tmp)
        roots = list(stage_tmp.glob("*/python/exercises/practice"))
        if not roots:
            raise RuntimeError("Could not locate python/exercises/practice in downloaded tarball")
        tasks = _extract_aider_polyglot_from_dir(roots[0], limit=limit, seed=seed)
        shutil.rmtree(stage_tmp, ignore_errors=True)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"[fetch] Wrote {len(tasks)} Aider Polyglot Python tasks to {out_jsonl}", flush=True)
    return tasks


def fetch_swebench(
    source: str,
    out_jsonl: Path,
    limit: int,
    seed: int,
    input_jsonl: Path | None = None,
) -> list[dict[str, Any]]:
    """Stage a reproducible N-task subset from SWE-bench Lite or Verified."""
    rows: list[dict[str, Any]] = []
    if input_jsonl is not None:
        for line in input_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    else:
        if importlib.util.find_spec("datasets") is None:
            raise RuntimeError(
                "HuggingFace `datasets` is not installed. Install it with:\n"
                "  ~/agent_office_phong/rlvenv/bin/pip install datasets\n"
                "or pass a pre-downloaded JSONL via --input-jsonl <path>."
            )
        from datasets import load_dataset  # type: ignore[import-not-found]

        hf_name = "princeton-nlp/SWE-bench_Verified" if source == "swebench-verified" else "princeton-nlp/SWE-bench_Lite"
        print(f"[fetch] Loading {hf_name} (split=test) via datasets ...", flush=True)
        ds = load_dataset(hf_name, split="test")
        rows = [dict(r) for r in ds]

    rng = random.Random(seed)
    rows_sorted = sorted(rows, key=lambda r: str(r.get("instance_id") or r.get("id") or ""))
    chosen = sorted(
        rng.sample(rows_sorted, min(limit, len(rows_sorted))),
        key=lambda r: str(r.get("instance_id") or r.get("id") or ""),
    )

    tasks: list[dict[str, Any]] = []
    for r in chosen:
        iid = str(r.get("instance_id") or r.get("id"))
        problem = str(r.get("problem_statement") or r.get("done_criteria") or "").strip()
        repo = str(r.get("repo") or "")
        base_commit = str(r.get("base_commit") or "")
        tasks.append({
            "id": iid,
            "source": source,
            "title": f"Fix issue {iid} in {repo}",
            "done_criteria": problem,
            "module": repo or "repo",
            "repo": repo,
            "base_commit": base_commit,
            "test_patch": r.get("test_patch", ""),
            "fail_to_pass": r.get("FAIL_TO_PASS", ""),
            "pass_to_pass": r.get("PASS_TO_PASS", ""),
            "seed": r.get("seed") or {},
            "hidden_test": r.get("hidden_test") or "",
        })

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for t in tasks:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"[fetch] Wrote {len(tasks)} {source} tasks to {out_jsonl}", flush=True)
    return tasks


# ---------------------------------------------------------------------------
# Harness runners & parity helpers
# ---------------------------------------------------------------------------


def _hash_tests(ws: Path) -> dict[str, str]:
    return {
        p.relative_to(ws).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in ws.rglob("*.py")
        if _is_test_file(p.relative_to(ws).as_posix())
    }


def _run_proc(cmd: list[str], cwd: Path, env: dict[str, str], cap: int, log_base: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    with open(f"{log_base}.out", "wb") as out, open(f"{log_base}.err", "wb") as err:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=out,
            stderr=err,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=cap)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                rc = proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                rc = proc.wait()
            timed_out = True
    return {"rc": rc, "timed_out": timed_out, "wall_s": round(time.monotonic() - t0, 1)}


def _mini_swe_cmd() -> list[str] | None:
    """Return invocation command for mini-swe-agent if installed, else None."""
    for exe in ("mini", "mini-extra"):
        found = shutil.which(exe)
        if found:
            return [found]
    venv_mini = Path(sys.executable).parent / "mini"
    if venv_mini.is_file():
        return [str(venv_mini)]
    if importlib.util.find_spec("minisweagent") is not None:
        return [sys.executable, "-m", "minisweagent.run.mini"]
    return None


def run_jcode(task: dict, ws: Path, ext: Path, model: str, cap: int, log_base: Path) -> dict[str, Any]:
    env = {
        **os.environ,
        "JCODE_HOME": str(ext / "jcode" / "home"),
        "JCODE_NO_TELEMETRY": "1",
        "JCODE_MEMORY_ENABLED": "0",
        "JCODE_SWARM_ENABLED": "0",
        "JCODE_RUN_MCP": "0",
        "JCODE_MESSAGE_TIMESTAMPS": "0",
    }
    cmd = [
        str(ext / "jcode" / "jcode-linux-x86_64"),
        "run",
        "--ndjson",
        "--no-update",
        "--provider-profile",
        "local",
        "-m",
        model,
        "--tools",
        "bash,read,write,edit,apply_patch,agentgrep",
        task_text(task) + CHECK_LINE,
    ]
    rec = _run_proc(cmd, ws, env, cap, log_base)
    final = ""
    try:
        for line in Path(f"{log_base}.out").read_text(encoding="utf-8", errors="replace").splitlines():
            if '"type":"done"' in line:
                final = (json.loads(line).get("text") or "")[:400]
    except Exception:  # noqa: BLE001
        pass
    return {
        **rec,
        "status": "timeout" if rec["timed_out"] else ("ok" if rec["rc"] == 0 else "error"),
        "answer": final,
    }


def run_dsh(task: dict, ws: Path, ext: Path, cap: int, log_base: Path) -> dict[str, Any]:
    env = {
        **os.environ,
        "DSH_HOME": str(ext / "dsh" / "home"),
        "DSH_TELEMETRY_DISABLED": "1",
        "AO_LOCAL_PLACEHOLDER_KEY": "local",
        "DSH_PERMISSION_MODE": "danger-full-access",
    }
    cmd = [
        str(ext / "dsh" / "node_modules" / ".bin" / "dsh"),
        "--profile",
        "headless",
        "--patch",
        str(ext / "dsh" / "local_qwen4.patch.yml"),
        "--json",
        task_text(task) + CHECK_LINE,
    ]
    rec = _run_proc(cmd, ws, env, cap, log_base)
    final, reason = "", None
    try:
        for line in Path(f"{log_base}.out").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith('{"type":"final"'):
                d = json.loads(line)
                final = (d.get("text") or "")[:400]
                reason = (d.get("reason") or {}).get("kind")
    except Exception:  # noqa: BLE001
        pass
    return {
        **rec,
        "status": "timeout" if rec["timed_out"] else (reason or ("ok" if rec["rc"] == 0 else "error")),
        "answer": final,
    }


def run_mini_swe(
    task: dict,
    ws: Path,
    model: str,
    port: int,
    cap: int,
    log_base: Path,
    base_cmd: list[str],
) -> dict[str, Any]:
    """Run mini-SWE-agent against the local OpenAI-compatible parity proxy."""
    env = {
        **os.environ,
        "OPENAI_API_KEY": "local",
        "OPENAI_API_BASE": f"http://127.0.0.1:{port}/v1",
        "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
        "MSWEA_MODEL_NAME": f"openai/{model}",
        "MSWEA_COST_TRACKING": "ignore_errors",
        "MSWEA_SILENT_STARTUP": "1",
    }
    cmd = [
        *base_cmd,
        "--model",
        f"openai/{model}",
        "--task",
        task_text(task) + CHECK_LINE,
        "--yolo",
        "--exit-immediately",
    ]
    rec = _run_proc(cmd, ws, env, cap, log_base)
    tail = ""
    try:
        lines = Path(f"{log_base}.out").read_text(encoding="utf-8", errors="replace").splitlines()
        tail = "\n".join(lines[-5:])[:400]
    except Exception:  # noqa: BLE001
        pass
    return {
        **rec,
        "status": "timeout" if rec["timed_out"] else ("ok" if rec["rc"] == 0 else "error"),
        "answer": tail,
    }


def _proxy_telemetry(log: Path, tag: str) -> dict[str, Any]:
    if not log.is_file():
        return {
            "calls": 0,
            "prompt_tokens": 0,
            "cached_prompt_tokens": 0,
            "completion_tokens": 0,
            "model_s": 0.0,
            "max_prompt": 0,
            "length_stops": 0,
        }
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    calls = [c for c in calls if c.get("tag") == tag and "error" not in c]
    return {
        "calls": len(calls),
        "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in calls),
        "cached_prompt_tokens": sum(c.get("cached_tokens", 0) for c in calls),
        "completion_tokens": sum(c.get("completion_tokens", 0) for c in calls),
        "model_s": round(sum(c.get("lat_s", 0.0) for c in calls), 1),
        "max_prompt": max((c.get("prompt_tokens", 0) for c in calls), default=0),
        "length_stops": sum(1 for c in calls if c.get("finish") == "length"),
    }


def summarize_results(rows: dict[str, dict[str, Any]], arms: list[str]) -> dict[str, dict[str, Any]]:
    """Compute per-arm oracle pass, accepted, FAR, FRR, FAR/accepted, tokens, and wall time."""
    summary: dict[str, dict[str, Any]] = {}
    for arm in arms:
        arm_rows = [r for r in rows.values() if r.get("arm") == arm]
        n = len(arm_rows)
        if n == 0:
            continue
        oracle_pass = sum(1 for r in arm_rows if (r.get("grade") or {}).get("ok"))
        accepted = sum(1 for r in arm_rows if r.get("status") == "ok")
        far = sum(1 for r in arm_rows if r.get("status") == "ok" and not (r.get("grade") or {}).get("ok"))
        frr = sum(1 for r in arm_rows if r.get("status") != "ok" and (r.get("grade") or {}).get("ok"))
        walls = [float(r.get("wall_s") or 0.0) for r in arm_rows]
        prompt_toks = sum(int((r.get("telemetry") or {}).get("prompt_tokens") or 0) for r in arm_rows)
        comp_toks = sum(int((r.get("telemetry") or {}).get("completion_tokens") or 0) for r in arm_rows)
        cached_toks = sum(int((r.get("telemetry") or {}).get("cached_prompt_tokens") or 0) for r in arm_rows)
        summary[arm] = {
            "n": n,
            "oracle_pass": oracle_pass,
            "oracle_pass_rate": round(oracle_pass / n, 4),
            "accepted": accepted,
            "accepted_rate": round(accepted / n, 4),
            "far_count": far,
            "far_rate": round(far / n, 4),
            "far_over_accepted": round(far / accepted, 4) if accepted else None,
            "frr_count": frr,
            "frr_rate": round(frr / oracle_pass, 4) if oracle_pass else None,
            "median_wall_s": round(statistics.median(walls), 1),
            "total_wall_s": round(sum(walls), 1),
            "prompt_tokens": prompt_toks,
            "cached_prompt_tokens": cached_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
        }
    return summary


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Step 8 (Q1): Matched-model public benchmark evaluation (Aider Polyglot Python / SWE-bench)."
    )
    ap.add_argument("--source", choices=["aider-polyglot", "swebench-lite", "swebench-verified"], default="aider-polyglot")
    ap.add_argument("--fetch", action="store_true", help="Download/stage the reproducible task subset before running.")
    ap.add_argument("--fetch-only", action="store_true", help="Exit after staging tasks (implies --fetch).")
    ap.add_argument("--local-repo", default="", help="Optional local checkout of Aider polyglot-benchmark for --fetch.")
    ap.add_argument("--input-jsonl", default="", help="Optional local SWE-bench JSONL for --fetch.")
    ap.add_argument("--limit", type=int, default=30, help="Number of tasks to stage/evaluate (default: 30).")
    ap.add_argument("--seed", type=int, default=42, help="Sampling and decoding seed (default: 42).")
    ap.add_argument("--tasks-file", default=str(DEFAULT_STAGED), help="Path to staged tasks.jsonl.")
    ap.add_argument("--tasks", nargs="*", help="Optional subset of task IDs to run.")
    ap.add_argument("--arms", nargs="*", default=["ao_d0", "ao_e3", "jcode", "dsh", "mini_swe"], choices=list(ARMS))
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL}).")
    ap.add_argument("--ext-root", default="/media/ubuntu/01DAD1BE54173750/agent_office_phong_ext", help="External harness root.")
    ap.add_argument("--upstream", default="http://127.0.0.1:21436", help="Upstream Ollama/compat-proxy URL.")
    ap.add_argument("--port", type=int, default=21492, help="Local oai_proxy port (default: 21492).")
    ap.add_argument("--num-ctx", type=int, default=16384, help="Context window pinned for all arms (default: 16384).")
    ap.add_argument("--wall-cap", type=int, default=900, help="Wall-clock timeout per run in seconds (default: 900).")
    ap.add_argument("--mode", default="medium", help="Agent Office CliAgentRunner mode (default: medium).")
    ap.add_argument("--out", default=str(ROOT / "results" / "public_bench_q1.json"), help="Output JSON path.")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved plan, available arms, and task count without executing.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    tasks_file = Path(args.tasks_file)

    if args.fetch or args.fetch_only:
        if args.source == "aider-polyglot":
            fetch_aider_polyglot(
                tasks_file,
                limit=args.limit,
                seed=args.seed,
                local_repo=Path(args.local_repo) if args.local_repo else None,
            )
        else:
            fetch_swebench(
                args.source,
                tasks_file,
                limit=args.limit,
                seed=args.seed,
                input_jsonl=Path(args.input_jsonl) if args.input_jsonl else None,
            )
        if args.fetch_only:
            return 0

    if not tasks_file.is_file():
        print(
            f"ERROR: tasks file not found: {tasks_file}\n"
            f"Run with --fetch to stage the reproducible {args.limit}-task subset first.",
            file=sys.stderr,
        )
        return 2

    tasks = load_tasks(tasks_file, args.tasks)[: args.limit]
    ext = Path(args.ext_root)

    # Check external arm availability without crashing if mini_swe is not installed.
    active_arms: list[str] = []
    skipped_arms: dict[str, str] = {}
    mini_cmd = _mini_swe_cmd()
    for arm in args.arms:
        if arm == "mini_swe" and mini_cmd is None:
            msg = (
                "mini-swe-agent not installed. Install with: "
                "~/agent_office_phong/rlvenv/bin/pip install mini-swe-agent"
            )
            skipped_arms[arm] = msg
            print(f"[warn] Skipping arm `{arm}`: {msg}", flush=True)
            continue
        if arm == "jcode" and not (ext / "jcode" / "jcode-linux-x86_64").is_file():
            msg = f"jcode binary not found under {ext / 'jcode'}"
            skipped_arms[arm] = msg
            print(f"[warn] Skipping arm `{arm}`: {msg}", flush=True)
            continue
        if arm == "dsh" and not (ext / "dsh" / "node_modules" / ".bin" / "dsh").is_file():
            msg = f"dsh binary not found under {ext / 'dsh'}"
            skipped_arms[arm] = msg
            print(f"[warn] Skipping arm `{arm}`: {msg}", flush=True)
            continue
        active_arms.append(arm)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "source": args.source,
                    "tasks_file": str(tasks_file),
                    "n_tasks": len(tasks),
                    "model": args.model,
                    "upstream": args.upstream,
                    "proxy_port": args.port,
                    "num_ctx": args.num_ctx,
                    "wall_cap_s": args.wall_cap,
                    "active_arms": active_arms,
                    "skipped_arms": skipped_arms,
                    "out": args.out,
                },
                indent=2,
            )
        )
        return 0

    if not active_arms:
        print("ERROR: no runnable arms selected.", file=sys.stderr)
        return 2

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.with_suffix("")
    (work / "logs").mkdir(parents=True, exist_ok=True)
    plog = work / "proxy_calls.jsonl"

    oai_proxy.CFG.update(
        upstream=args.upstream,
        num_ctx=args.num_ctx,
        seed=args.seed,
        temperature=0.0,
        log=str(plog),
        model_override=args.model,
    )
    srv = oai_proxy.serve(args.port)
    os.environ.update({
        "AO_OLLAMA_URL": f"http://127.0.0.1:{args.port}",
        "AO_CLI_NUM_CTX": str(args.num_ctx),
        "AO_CLI_TEMPERATURE": "0",
        "AO_CLI_SEED": str(args.seed),
        "AO_CLI_SANDBOX": "off",
    })

    doc: dict[str, Any] = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"rows": {}}
    doc["meta"] = {
        "source": args.source,
        "model": args.model,
        "seed": args.seed,
        "num_ctx": args.num_ctx,
        "wall_cap_s": args.wall_cap,
        "mode": args.mode,
        "tasks_file": str(tasks_file),
        "active_arms": active_arms,
        "skipped_arms": skipped_arms,
        "arm_cfg": {a: ARMS[a] for a in active_arms},
    }

    try:
        for i, task in enumerate(tasks):
            order = active_arms[i % len(active_arms):] + active_arms[: i % len(active_arms)]
            for arm in order:
                key = f"{arm}:{task['id']}"
                if key in doc["rows"]:
                    continue
                ws = work / arm / task["id"]
                if ws.exists():
                    shutil.rmtree(ws, ignore_errors=True)
                prepare_workspace(ws, task)
                before = _hash_tests(ws)
                oai_proxy.CFG["tag"] = key
                cfg = ARMS[arm]
                log_base = work / "logs" / f"{arm}__{task['id']}"

                if cfg["kind"] == "ao":
                    saved = {k: os.environ.get(k) for k in cfg["env"]}
                    os.environ.update(cfg["env"])
                    try:
                        rec = run_harness(task, ws, args.model, args.mode)
                    finally:
                        for k, v in saved.items():
                            if v is None:
                                os.environ.pop(k, None)
                            else:
                                os.environ[k] = v
                    rec["ao_telemetry"] = rec.pop("telemetry", None)
                    Path(f"{log_base}.steps.json").write_text(
                        json.dumps(rec.get("steps", []), ensure_ascii=False), encoding="utf-8"
                    )
                    rec.pop("steps", None)
                elif cfg["kind"] == "jcode":
                    rec = run_jcode(task, ws, ext, args.model, args.wall_cap, log_base)
                elif cfg["kind"] == "dsh":
                    rec = run_dsh(task, ws, ext, args.wall_cap, log_base)
                elif cfg["kind"] == "mini_swe":
                    assert mini_cmd is not None
                    rec = run_mini_swe(task, ws, args.model, args.port, args.wall_cap, log_base, mini_cmd)
                else:
                    raise ValueError(f"Unknown arm kind: {cfg['kind']}")

                after = _hash_tests(ws)
                rec["tampered_tests"] = sorted(p for p, h in before.items() if after.get(p) != h)
                rec["telemetry"] = _proxy_telemetry(plog, key)
                rec["grade"] = grade(ws, task) if task.get("hidden_test") else {"ok": False, "summary": "no hidden_test"}
                rec["oracle_pass"] = bool(rec["grade"]["ok"])
                rec["accepted"] = rec.get("status") == "ok"
                rec["arm"] = arm
                rec["id"] = task["id"]
                doc["rows"][key] = rec
                doc["summary"] = summarize_results(doc["rows"], active_arms)
                out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")

                t = rec["telemetry"]
                print(
                    f"{arm:9s} {task['id']:28s} oracle={'PASS' if rec['oracle_pass'] else 'FAIL'} "
                    f"st={rec.get('status')} calls={t['calls']} in={t['prompt_tokens']} "
                    f"cached={t['cached_prompt_tokens']} out={t['completion_tokens']} {rec['wall_s']}s",
                    flush=True,
                )
    finally:
        srv.shutdown()

    doc["summary"] = summarize_results(doc["rows"], active_arms)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n=== PUBLIC BENCH SUMMARY ===")
    for arm, s in doc["summary"].items():
        print(
            f"{arm:9s} n={s['n']:2d} oracle={s['oracle_pass']:2d} ({s['oracle_pass_rate']*100:5.1f}%) "
            f"acc={s['accepted']:2d} FAR={s['far_count']:2d} FRR={s['frr_count']:2d} "
            f"med_wall={s['median_wall_s']:5.1f}s tokens={s['total_tokens']}"
        )
    print("PUBLIC BENCH DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
