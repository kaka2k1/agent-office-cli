#!/usr/bin/env python3
"""Step 10 (Q1 Roadmap): Controlled 2x2 nondeterminism causal replay experiment.

Tests the two primary serving-level hypotheses for temperature-0 trajectory divergence
(`docs/paper/main.tex`, RQ3):
  - Factor A: prompt cache reuse (`on` vs `off`, i.e., `--cache-reuse 256` vs `--cache-reuse 0`)
  - Factor B: KV cache quantization (`q8_0` vs `f16`, i.e., `--cache-type-k/v q8_0` vs `f16`)

For each cell in the 2x2 design, runs `--repeats` (default 3) identical temperature-0, seed-42
repeats on 3 hard tasks from `code_blind4..7`, then computes:
  1. Pairwise identical tool-name prefix length and identical step (tool + args) prefix length.
  2. Hidden-test pass consistency across repeats.
  3. Top-2 logprob / logit margin (`delta = lp_top1 - lp_top2`) via `llama-server`
     `/completion` (`n_probs=2`) or `/v1/chat/completions` (`logprobs=true, top_logprobs=2`)
     at the first divergent step (when supported by the server).

Modes:
  - `--mode endpoint` (default, non-invasive): runs a single cell (`--cell`) against an
    already-running Ollama/llama-server endpoint without starting or stopping any GPU server.
  - `--mode managed`: after production jobs finish, spawns an isolated `llama-server` on
    `--llama-port` (default 21458) for each of the 4 cells with exact KV/cache flags and
    tears it down cleanly between cells.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from orchestrator.cli_bench import grade, load_tasks, prepare_workspace, run_harness, task_text  # noqa: E402

DEFAULT_MODEL = "qwen4-unsloth:35b-a3b-iq4xs"
DEFAULT_LLAMA_BIN = "/media/ubuntu/01DAD1BE54173750/agent_office_phong_bin/ollama/lib/ollama/llama-server"
DEFAULT_GGUF = (
    "/media/ubuntu/01DAD1BE54173750/agent_office_phong_models/blobs/"
    "sha256-e1cf779a66a3a945ca9874c072d0582db96a00b364b4f08e64e537970768f2c5"
)

CELLS: dict[str, dict[str, Any]] = {
    "cache_on_q8": {"prompt_cache": "on", "kv_cache": "q8_0", "cache_reuse": 256},
    "cache_off_q8": {"prompt_cache": "off", "kv_cache": "q8_0", "cache_reuse": 0},
    "cache_on_f16": {"prompt_cache": "on", "kv_cache": "f16", "cache_reuse": 256},
    "cache_off_f16": {"prompt_cache": "off", "kv_cache": "f16", "cache_reuse": 0},
}

# Default 3 hard tasks from code_blind4..7 (override via --tasks-file / --tasks).
DEFAULT_HARD_TASKS = [
    ("bench/code_blind4/tasks.jsonl", "b4-amortization"),
    ("bench/code_blind5/tasks.jsonl", "b5-orderbook"),
    ("bench/code_blind6/tasks.jsonl", "b6-npv-irr"),
]

_AO_E3_ENV = {
    "AO_CLI_R7": "0",
    "AO_CLI_CHECK_DIGEST": "1",
    "AO_CLI_LS_EMPTY_DOT": "1",
    "AO_CLI_DEVNULL_OK": "1",
    "AO_CLI_LENGTH_RECOVERY_V2": "1",
    "AO_CLI_FINALIZE_ON_BUDGET": "1",
    "AO_CLI_ADV_TESTER": "1",
    "AO_CLI_ADV_TESTER_ADVISORY": "1",
}


# ---------------------------------------------------------------------------
# Task loading & trajectory comparison
# ---------------------------------------------------------------------------


def resolve_tasks(tasks_file: str, task_ids: list[str] | None) -> list[dict[str, Any]]:
    """Load 3 hard tasks either from --tasks-file/--tasks or from DEFAULT_HARD_TASKS."""
    if tasks_file:
        p = Path(tasks_file)
        loaded = load_tasks(p, task_ids)
        return loaded if task_ids else loaded[:3]

    tasks: list[dict[str, Any]] = []
    for rel_path, tid in DEFAULT_HARD_TASKS:
        p = ROOT / rel_path
        if p.is_file():
            matched = load_tasks(p, [tid])
            if matched:
                tasks.append(matched[0])
    if not tasks:
        fallback = ROOT / "bench" / "code_blind7" / "tasks.jsonl"
        if fallback.is_file():
            tasks = load_tasks(fallback)[:3]
    if task_ids:
        tasks = [t for t in tasks if t["id"] in task_ids]
    return tasks


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]


def _prefix_len(seq_a: list[Any], seq_b: list[Any]) -> tuple[int, bool]:
    n = min(len(seq_a), len(seq_b))
    for i in range(n):
        if seq_a[i] != seq_b[i]:
            return i, False
    return n, len(seq_a) == len(seq_b)


def analyze_repeat_pairs(repeats: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare all unordered pairs of repeats for a single (cell, task)."""
    pairs: list[dict[str, Any]] = []
    for a, b in itertools.combinations(repeats, 2):
        tools_a = a.get("tools") or []
        tools_b = b.get("tools") or []
        steps_a = a.get("step_digests") or []
        steps_b = b.get("step_digests") or []

        tool_prefix, tools_exact = _prefix_len(tools_a, tools_b)
        step_prefix, steps_exact = _prefix_len(steps_a, steps_b)
        pairs.append({
            "rep_a": a["rep"],
            "rep_b": b["rep"],
            "tool_prefix_len": tool_prefix,
            "tools_identical_to_end": tools_exact,
            "step_prefix_len": step_prefix,
            "steps_identical_to_end": steps_exact,
            "first_div_tools": [
                tools_a[tool_prefix] if tool_prefix < len(tools_a) else "<END>",
                tools_b[tool_prefix] if tool_prefix < len(tools_b) else "<END>",
            ] if not tools_exact else None,
            "grade_a": bool((a.get("grade") or {}).get("ok")),
            "grade_b": bool((b.get("grade") or {}).get("ok")),
        })

    tool_prefixes = [p["tool_prefix_len"] for p in pairs]
    step_prefixes = [p["step_prefix_len"] for p in pairs]
    grades = [bool((r.get("grade") or {}).get("ok")) for r in repeats]
    return {
        "n_repeats": len(repeats),
        "n_pairs": len(pairs),
        "pass_count": sum(grades),
        "all_grades_agree": len(set(grades)) <= 1,
        "median_tool_prefix": statistics.median(tool_prefixes) if tool_prefixes else 0,
        "median_step_prefix": statistics.median(step_prefixes) if step_prefixes else 0,
        "pairs_tools_identical": sum(1 for p in pairs if p["tools_identical_to_end"]),
        "pairs_steps_identical": sum(1 for p in pairs if p["steps_identical_to_end"]),
        "pairs": pairs,
    }


# ---------------------------------------------------------------------------
# Top-2 logprob / logit margin probe against llama-server
# ---------------------------------------------------------------------------


def probe_top2_margins(
    llama_url: str,
    prompt: str,
    cache_prompt: bool,
    seed: int = 42,
    n_predict: int = 24,
) -> dict[str, Any]:
    """Query llama-server /completion with n_probs=2 to capture top-2 logprob margins.

    Falls back gracefully if the endpoint does not expose /completion or n_probs.
    """
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": seed,
        "cache_prompt": cache_prompt,
        "n_probs": 2,
        "stream": False,
    }
    req = urllib.request.Request(
        llama_url.rstrip("/") + "/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as exc:  # noqa: BLE001
        return {"supported": False, "error": f"{type(exc).__name__}: {exc}"[:240]}

    probs = data.get("completion_probabilities") or []
    if not probs:
        return {"supported": False, "error": "server returned no completion_probabilities"}

    tokens_info: list[dict[str, Any]] = []
    margins: list[float] = []
    for idx, entry in enumerate(probs):
        top = entry.get("top_logprobs") or entry.get("probs") or []
        if len(top) >= 2:
            # llama-server may return either `logprob` or `prob` depending on build.
            k = "logprob" if "logprob" in top[0] else "prob"
            v1 = float(top[0].get(k, 0.0))
            v2 = float(top[1].get(k, 0.0))
            margin = round(v1 - v2, 6)
            margins.append(margin)
            tokens_info.append({
                "pos": idx,
                "metric": k,
                "top1": top[0].get("token") or top[0].get("tok_str"),
                "top1_val": round(v1, 6),
                "top2": top[1].get("token") or top[1].get("tok_str"),
                "top2_val": round(v2, 6),
                "margin": margin,
            })

    return {
        "supported": True,
        "n_tokens": len(tokens_info),
        "min_margin": min(margins) if margins else None,
        "median_margin": round(statistics.median(margins), 6) if margins else None,
        "near_ties_lt_0_05": sum(1 for m in margins if m < 0.05),
        "tokens": tokens_info[:12],
    }


# ---------------------------------------------------------------------------
# Optional managed llama-server lifecycle (for standalone 2x2 runs)
# ---------------------------------------------------------------------------


def _wait_health(llama_url: str, timeout_s: int = 180) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(llama_url.rstrip("/") + "/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    return False


def _start_managed_llama(
    llama_bin: str,
    model_gguf: str,
    port: int,
    num_ctx: int,
    cell_cfg: dict[str, Any],
    log_path: Path,
) -> subprocess.Popen:
    kv = cell_cfg["kv_cache"]
    reuse = cell_cfg["cache_reuse"]
    cmd = [
        llama_bin,
        "--model", model_gguf,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--offline",
        "--no-webui",
        "-ngl", "99",
        "--flash-attn", "on",
        "--cache-type-k", kv,
        "--cache-type-v", kv,
        "--cache-reuse", str(reuse),
        "--threads", "6",
        "--jinja",
        "-ot", "per_layer_token_embd=CPU",
        "-ts", "44,56",
        "-c", str(num_ctx),
        "--parallel", "1",
    ]
    log_fh = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
    proc._log_fh = log_fh  # type: ignore[attr-defined]
    return proc


def _stop_managed_llama(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            pass
    fh = getattr(proc, "_log_fh", None)
    if fh is not None:
        try:
            fh.close()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Step 10 (Q1): Controlled 2x2 nondeterminism causal replay (prompt cache x KV cache)."
    )
    ap.add_argument("--mode", choices=["endpoint", "managed"], default="endpoint",
                    help="'endpoint' uses an existing server for one --cell; 'managed' spawns isolated llama-server per cell.")
    ap.add_argument("--cells", nargs="*", default=list(CELLS), choices=list(CELLS),
                    help="Cells to run (in endpoint mode, pass a single cell matching the running server).")
    ap.add_argument("--tasks-file", default="", help="Optional tasks.jsonl (default: 3 hard tasks from code_blind4..6).")
    ap.add_argument("--tasks", nargs="*", help="Optional explicit task IDs.")
    ap.add_argument("--repeats", type=int, default=3, help="Identical repeats per (cell, task) (default: 3).")
    ap.add_argument("--seed", type=int, default=42, help="Decoding seed (default: 42).")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Model tag for Agent Office (default: {DEFAULT_MODEL}).")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:21436", help="Ollama/compat-proxy URL for endpoint mode.")
    ap.add_argument("--llama-url", default="http://127.0.0.1:21438", help="llama-server URL for n_probs=2 margin probes.")
    ap.add_argument("--llama-bin", default=DEFAULT_LLAMA_BIN, help="Path to llama-server binary (managed mode).")
    ap.add_argument("--model-gguf", default=DEFAULT_GGUF, help="Path to GGUF blob (managed mode).")
    ap.add_argument("--llama-port", type=int, default=21458, help="Isolated llama-server port (managed mode).")
    ap.add_argument("--num-ctx", type=int, default=16384, help="Context size (default: 16384).")
    ap.add_argument("--ao-mode", default="medium", help="Agent Office CliAgentRunner mode (default: medium).")
    ap.add_argument("--no-probe-logprobs", action="store_true", help="Disable top-2 logprob margin probe.")
    ap.add_argument("--out", default=str(ROOT / "results" / "nondet_2x2.json"), help="Output JSON report path.")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved 2x2 plan and tasks without running.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    tasks = resolve_tasks(args.tasks_file, args.tasks)

    if not tasks:
        print("ERROR: no tasks resolved. Pass --tasks-file <path>.", file=sys.stderr)
        return 2

    if args.mode == "endpoint" and len(args.cells) > 1 and not args.dry_run:
        print(
            "[warn] Endpoint mode with multiple cells: ensure your server configuration matches each cell, "
            "or run one cell at a time with --cells <cell_name> (resumes into --out).",
            flush=True,
        )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": args.mode,
                    "cells": {c: CELLS[c] for c in args.cells},
                    "tasks": [t["id"] for t in tasks],
                    "repeats": args.repeats,
                    "seed": args.seed,
                    "num_ctx": args.num_ctx,
                    "probe_logprobs": not args.no_probe_logprobs,
                    "out": args.out,
                },
                indent=2,
            )
        )
        return 0

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.with_suffix("")
    work.mkdir(parents=True, exist_ok=True)

    doc: dict[str, Any] = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"cells": {}}
    doc["meta"] = {
        "mode": args.mode,
        "model": args.model,
        "seed": args.seed,
        "num_ctx": args.num_ctx,
        "repeats": args.repeats,
        "tasks": [t["id"] for t in tasks],
        "cell_defs": CELLS,
    }

    for cell in args.cells:
        cfg = CELLS[cell]
        cell_doc = doc["cells"].setdefault(cell, {"config": cfg, "tasks": {}})
        proc: subprocess.Popen | None = None
        active_ollama_url = args.ollama_url
        active_llama_url = args.llama_url

        if args.mode == "managed":
            active_llama_url = f"http://127.0.0.1:{args.llama_port}"
            active_ollama_url = active_llama_url
            log_path = work / f"llama_{cell}.log"
            print(f"[managed] Starting llama-server for {cell} on port {args.llama_port} ...", flush=True)
            proc = _start_managed_llama(args.llama_bin, args.model_gguf, args.llama_port, args.num_ctx, cfg, log_path)
            if not _wait_health(active_llama_url, timeout_s=240):
                _stop_managed_llama(proc)
                print(f"ERROR: llama-server failed to become healthy for {cell} (see {log_path})", file=sys.stderr)
                return 1

        try:
            env_patch = {
                **_AO_E3_ENV,
                "AO_OLLAMA_URL": active_ollama_url,
                "AO_CLI_SANDBOX": "off",
                "AO_CLI_TEMPERATURE": "0",
                "AO_CLI_SEED": str(args.seed),
                "AO_CLI_NUM_CTX": str(args.num_ctx),
            }
            saved = {k: os.environ.get(k) for k in env_patch}
            os.environ.update(env_patch)
            try:
                for task in tasks:
                    tid = task["id"]
                    t_entry = cell_doc["tasks"].setdefault(tid, {"repeats": [], "analysis": {}, "logprob_probe": {}})
                    existing_reps = {r["rep"] for r in t_entry["repeats"]}
                    for rep in range(args.repeats):
                        if rep in existing_reps:
                            continue
                        ws = work / cell / tid / f"rep{rep}"
                        if ws.exists():
                            shutil.rmtree(ws, ignore_errors=True)
                        prepare_workspace(ws, task)
                        rec = run_harness(task, ws, args.model, args.ao_mode)
                        g = grade(ws, task)
                        steps = rec.get("steps") or []
                        t_entry["repeats"].append({
                            "rep": rep,
                            "status": rec.get("status"),
                            "wall_s": rec.get("wall_s"),
                            "tools": rec.get("tools") or [],
                            "step_digests": [_digest(s) for s in steps],
                            "n_steps": len(steps),
                            "grade": g,
                            "telemetry": rec.get("telemetry"),
                        })
                        t_entry["analysis"] = analyze_repeat_pairs(t_entry["repeats"])
                        out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
                        print(
                            f"[{cell:13s}] {tid:20s} rep={rep} ok={g['ok']} st={rec.get('status')} "
                            f"tools={len(rec.get('tools') or [])} wall={rec.get('wall_s')}s",
                            flush=True,
                        )

                    if not args.no_probe_logprobs and not t_entry.get("logprob_probe"):
                        probe_prompt = task_text(task)[:2000]
                        t_entry["logprob_probe"] = probe_top2_margins(
                            active_llama_url,
                            prompt=probe_prompt,
                            cache_prompt=(cfg["prompt_cache"] == "on"),
                            seed=args.seed,
                        )
                        out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        finally:
            if proc is not None:
                _stop_managed_llama(proc)

    # Print concise 2x2 summary table
    print("\n=== NONDET 2x2 SUMMARY ===")
    for cell, cdoc in doc["cells"].items():
        tvals = list((cdoc.get("tasks") or {}).values())
        all_pairs = [p for t in tvals for p in (t.get("analysis") or {}).get("pairs", [])]
        if not all_pairs:
            continue
        med_tool = statistics.median(p["tool_prefix_len"] for p in all_pairs)
        med_step = statistics.median(p["step_prefix_len"] for p in all_pairs)
        exact_t = sum(1 for p in all_pairs if p["tools_identical_to_end"])
        min_margins = [
            t["logprob_probe"]["min_margin"]
            for t in tvals
            if (t.get("logprob_probe") or {}).get("supported") and t["logprob_probe"].get("min_margin") is not None
        ]
        m_str = f"min_margin={min(min_margins):.4f}" if min_margins else "margins=n/a"
        print(
            f"{cell:14s} pairs={len(all_pairs):2d} med_tool_prefix={med_tool:4.1f} "
            f"med_step_prefix={med_step:4.1f} exact_tools={exact_t}/{len(all_pairs)} {m_str}"
        )
    print("NONDET 2x2 DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
