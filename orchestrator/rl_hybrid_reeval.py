"""Re-evaluate the stages of a finished hybrid RL run under the CURRENT code and benchmark, then gate them.

A run's own evaluations are bound to the code that existed when it ran. After a pipeline or validator fix, the
base and every adapter must be scored again with identical code before compare() is meaningful.

  python -m orchestrator.rl_hybrid_reeval eval --run RUN_DIR --out OUT_DIR --base MODEL --stages base,warm_sft
  python -m orchestrator.rl_hybrid_reeval gate --out OUT_DIR

The original run directory is only read; adapters are copied into OUT_DIR/<stage>/adapter. Never promotes.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

from .rl_hybrid_eval import compare
from .rl_hybrid_loop import Budget, Paused, evaluate_stage, evaluation_metadata, read_json, restore_adapter, save_json

STAGES = ("base", "warm_sft", "round_1", "round_2", "round_3")


def stage_eval_path(out: Path, stage: str) -> Path:
    return out / stage / ("base_eval.json" if stage == "base" else "round_eval.json")


def prepare_stage(run: Path, out: Path, stage: str) -> Path:
    directory = out / stage
    directory.mkdir(parents=True, exist_ok=True)
    if stage != "base" and not (directory / "adapter").exists():
        source = run / stage / "adapter"
        if not source.is_dir():
            raise ValueError(f"No adapter for {stage} in {run}")
        shutil.copytree(source, directory / "adapter")
    return directory


def run_eval(args) -> int:
    from .rl_hybrid_eval import evaluation_tasks
    from .rl_policy import load_policy

    run, out = Path(args.run).resolve(), Path(args.out).resolve()
    stages = [s for s in args.stages.split(",") if s]
    if not stages or any(s not in STAGES for s in stages):
        raise ValueError(f"stages must be a subset of {STAGES}")
    dirs = {stage: prepare_stage(run, out, stage) for stage in stages}
    ns = SimpleNamespace(base=args.base, smoke=False, grammar=args.grammar)
    tasks, shas = evaluation_tasks(False)
    meta = evaluation_metadata(ns, shas)
    save_json(out / f"reeval_manifest.{'_'.join(stages)}.json", {**meta, "source_run": str(run), "stages": stages})
    model, tok = load_policy(args.base, four_bit=True, trainable=True, lora_r=args.lora_r)
    for module in model.modules():
        for dropout in getattr(module, "lora_dropout", {}).values():
            if hasattr(dropout, "p"):
                dropout.p = 0.0
    model.eval()
    for stage in stages:
        budget = Budget(dirs[stage] / "reeval_elapsed.json", args.hours)
        if stage == "base":
            with model.disable_adapter():
                evaluate_stage(model, tok, tasks, meta, dirs[stage], ns, budget, "base")
        else:
            restore_adapter(model, dirs[stage] / "adapter")
            evaluate_stage(model, tok, tasks, meta, dirs[stage], ns, budget, stage)
        print(f"[reeval] {stage} done", flush=True)
    return 0


def gate(out: Path) -> dict:
    base = read_json(stage_eval_path(out, "base"))
    report = {}
    for stage in STAGES[1:]:
        path = stage_eval_path(out, stage)
        if path.exists():
            candidate = read_json(path)
            result = compare(candidate, base)
            report[stage] = {"passed": result["passed"],
                             "failed_checks": {k: v for k, v in result["checks"].items() if not v["passed"]},
                             "task_pass": {f"{sp}/{arm}": candidate["splits"][sp][arm]["task_pass"]
                                           for sp in candidate["splits"] for arm in candidate["splits"][sp]}}
    report["base_task_pass"] = {f"{sp}/{arm}": base["splits"][sp][arm]["task_pass"]
                                for sp in base["splits"] for arm in base["splits"][sp]}
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--run", required=True)
    ev.add_argument("--out", required=True)
    ev.add_argument("--base", required=True)
    ev.add_argument("--stages", required=True)
    ev.add_argument("--lora-r", type=int, default=16)
    ev.add_argument("--hours", type=float, default=6)
    ev.add_argument("--grammar", action="store_true", help="Skeleton decoding for the hybrid arm")
    gt = sub.add_parser("gate")
    gt.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "gate":
        import json
        report = gate(Path(args.out).resolve())
        save_json(Path(args.out) / "gate.json", report)
        print(json.dumps(report, indent=1, ensure_ascii=False))
        return 0
    try:
        return run_eval(args)
    except Paused as exc:
        print(f"Paused: {exc}", flush=True)
        return 75


if __name__ == "__main__":
    sys.exit(main())
