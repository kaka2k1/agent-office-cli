"""Regression ledger for agent evals (audit 02/12, gap G6): one JSON line per finished eval run, so every harness or
model change is compared on the SAME tasks with a paired test instead of eyeballing two numbers.

Line: {ts, git, bench, tasks_sha, model, code_sha (agent code + instructions), env (AO_IOT_AGENT_*/AO_CODE_AGENT_*),
       n, passed, per_task {id: 0|1}, out}.
CLI:
  python -m orchestrator.eval_ledger list [--bench indep4]
  python -m orchestrator.eval_ledger compare <row A> <row B>     # rows = index in `list` (negative ok)
compare uses only tasks present in both runs: wins/losses, exact two-sided sign test and a paired permutation p-value.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE_FILES = ("orchestrator/iot_agent.py", "orchestrator/code_agent.py", "orchestrator/iot_reference.py",
              "agents/iot/INSTRUCTIONS.md", "orchestrator/iot_tools/registry.py")


def ledger_path() -> Path:
    return Path(os.environ.get("AO_EVAL_LEDGER", ROOT / "results" / "ledger.jsonl")).expanduser()


def _git() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=5).stdout.strip() or "?"
    except (OSError, subprocess.TimeoutExpired):
        return "?"


def code_sha() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        p = ROOT / f
        if p.is_file():
            h.update(f.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()[:12]


def append(bench: str, tasks: list[dict], model: str, per_task: dict[str, bool], out: str = "") -> dict:
    row = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "git": _git(), "bench": bench,
           "tasks_sha": hashlib.sha256(json.dumps(tasks, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12],
           "model": model, "code_sha": code_sha(),
           "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith(("AO_IOT_AGENT_", "AO_CODE_AGENT_"))
                   and "KEY" not in k and "TOKEN" not in k},
           "n": len(per_task), "passed": sum(bool(v) for v in per_task.values()),
           "per_task": {k: int(bool(v)) for k, v in sorted(per_task.items())}, "out": out}
    p = ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def rows() -> list[dict]:
    p = ledger_path()
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def permutation_p(diffs: list[int], iters: int = 20000, seed: int = 0) -> float:
    obs = abs(sum(diffs))
    if obs == 0:
        return 1.0
    rng = random.Random(seed)
    hit = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= obs for _ in range(iters))
    return (hit + 1) / (iters + 1)


def compare(a: dict, b: dict) -> dict:
    common = sorted(set(a["per_task"]) & set(b["per_task"]))
    diffs = [b["per_task"][t] - a["per_task"][t] for t in common]
    wins, losses = diffs.count(1), diffs.count(-1)
    return {"common": len(common), "a_pass": sum(a["per_task"][t] for t in common),
            "b_pass": sum(b["per_task"][t] for t in common), "b_wins": wins, "b_losses": losses,
            "sign_p": round(sign_test(wins, losses), 4), "perm_p": round(permutation_p(diffs), 4),
            "same_tasks": a.get("tasks_sha") == b.get("tasks_sha")}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--bench", default="")
    cp = sub.add_parser("compare")
    cp.add_argument("a", type=int)
    cp.add_argument("b", type=int)
    args = ap.parse_args(argv)
    all_rows = rows()
    if args.cmd == "list":
        for i, r in enumerate(all_rows):
            if args.bench in r["bench"]:
                print(f"{i:3} {r['ts']} {r['bench']:<14} {r['model']:<28} {r['passed']}/{r['n']} code={r['code_sha']} "
                      f"git={r['git']}")
        return
    print(json.dumps(compare(all_rows[args.a], all_rows[args.b]), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
