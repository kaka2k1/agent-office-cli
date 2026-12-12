"""Offline-local runner for rejection SFT and online DPO on senior IoT reports."""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import random
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from . import iotp_senior_eval as grader
from .rl_dpo import Pair, build_pairs, completion_logps, reference_logps, train_dpo
from .rl_hybrid_episodes import FEEDBACK_WEIGHTING, TRAIN_SEED, load_feedback_pairs, training_case
from .rl_hybrid_eval import (CAPS, POLICY_KIND, PROTOCOL, arm_metrics, evaluate_arm,
                             evaluation_tasks, validation_rank)
from .rl_hybrid_reward import ARMS, SCHEMAS, anchor, assess, compact, messages

MAX_LENGTH = 2048
LOGIT_CHUNK = 64
SAMPLE_CAPS = {"llm_tools": 1100, "llm_hybrid": 450}


def save_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class Paused(RuntimeError):
    pass


class Budget:
    def __init__(self, path: Path, hours: float):
        self.path = path
        self.limit = hours * 3600
        self.started = time.monotonic()
        self.previous = read_json(path)["elapsed_s"] if path.exists() else 0
        self.last_check = -float("inf")
        self.sessions = os.environ.get("AO_RL_HYBRID_YIELD_TMUX", "").split()

    def check(self, force=False):
        now = time.monotonic()
        if not force and now - self.last_check < 10:
            return
        self.last_check = now
        elapsed = self.previous + now - self.started
        save_json(self.path, {"elapsed_s": elapsed})
        if elapsed >= self.limit:
            raise Paused(f"Time budget exhausted at {self.path.parent.name}")
        for name in self.sessions:
            if subprocess.run(["tmux", "has-session", "-t", "=" + name], capture_output=True,
                              timeout=10).returncode == 0:
                raise Paused(f"Higher-priority tmux session is active: {name}")


def prompt_tokens(tok, msgs) -> int:
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return len(tok(prompt, add_special_tokens=False)["input_ids"])


def output_tokens(tok, text: str, *, eos=False) -> int:
    suffix = (tok.eos_token or "") if eos else ""
    return len(tok(text + suffix, add_special_tokens=False)["input_ids"])


def _concrete_failure(score) -> bool:
    return (not score.valid) or bool(score.hard) or score.fidelity_errors > 0 or score.rejected_fields > 0


def select_samples(msgs, model_outputs, teacher, score_fn, fits, case_id, clean, min_gap, strict: bool = False):
    """Return a rejection-SFT example and at most one valid preference pair.
    strict (27/11, NGHIEN_CUU_TOI_UU_AGENT_IOT §5): the rejected answer must have a concrete failure (invalid, hard
    fail, fidelity error or rejected field) and differ clearly from the chosen one (difflib ratio < 0.9) — a merely
    lower reward or a near-duplicate pair teaches placeholders and displaces the chosen likelihood."""
    def suitable(s):
        return (s is not None and s.eligible and (not clean or any(
            i["item"] == "no_false_alarm" and i["passed"] for i in s.result["items"]
        )))

    sample_scores = [(text, score_fn(text)) for text in model_outputs if fits(text)]
    good = [(t, s) for t, s in sample_scores if suitable(s)]
    best = max(good, key=lambda x: x[1].reward, default=None)
    teacher_score = score_fn(teacher) if fits(teacher) else None
    teacher_ok = suitable(teacher_score)
    source = "verifiable"
    promising = best is not None and best[1].reward >= .88
    if teacher_ok and (not promising or (clean and best[1].reward < teacher_score.reward)):
        # The teacher provides the approved structure when sampled outputs omit facts or reject prose.
        if best is None or teacher_score.reward > best[1].reward:
            best = (teacher, teacher_score)
            source = "clean_anchor" if clean else "gold_anchor"
    sft = None
    pairs = []
    if best is not None and (promising or source != "verifiable"):
        chosen, chosen_score = best
        sft = {"messages": msgs, "completion": chosen, "source": source}
        candidates = [(t, s.reward, False) for t, s in sample_scores if t != chosen]
        # Avoid using a higher-scoring, ineligible sample as the preferred answer or fabricating a reward gap.
        candidates = [c for c in candidates if c[1] <= chosen_score.reward - min_gap]
        if strict:
            scored = dict(sample_scores)
            candidates = [c for c in candidates if scored.get(c[0]) is not None and _concrete_failure(scored[c[0]])
                          and difflib.SequenceMatcher(None, chosen, c[0]).ratio() < .9]
        pairs = build_pairs(msgs, [(chosen, chosen_score.reward, True)] + candidates, case_id, min_gap, 1)
        for pair in pairs:
            pair.source = source
    trace = [{"output": t, "reward": s.reward, "valid": s.valid, "hard": s.hard,
              "fidelity_errors": s.fidelity_errors, "rejected_fields": s.rejected_fields} for t, s in sample_scores]
    return sft, pairs, trace


def _sample_case(model, tok, task, pipeline, ws, args, stage: int, budget: Budget):
    from .rl_policy import generate

    rows = []
    for arm in ARMS:
        budget.check()
        msgs = messages(task, pipeline, ws, arm)
        n_prompt = prompt_tokens(tok, msgs)
        remaining = min(SAMPLE_CAPS[arm], args.max_len - n_prompt - 1)
        teacher = anchor(pipeline, arm)
        fits = lambda text: output_tokens(tok, text, eos=True) <= min(args.max_len - n_prompt, SAMPLE_CAPS[arm])
        if remaining < 32:
            rows.append({"arm": arm, "prompt_tokens": n_prompt, "skip": "prompt exceeds token budget",
                         "sft": None, "pairs": [], "samples": []})
            continue
        n = min(2, args.k) if stage == 0 else args.k
        cap = min(12, remaining) if args.smoke else remaining
        rng = task["seed"] + 100_000 * ARMS.index(arm)
        outs = generate(model, tok, [msgs], n=n, temperature=args.temperature, max_new_tokens=cap,
                        batch_size=2, seed=rng)[0]

        def score(text):
            return assess(task, pipeline, ws, arm, text, token_count=output_tokens(tok, text))

        # Random weights cannot generate a sensible preference. Use a labelled negative only in smoke.
        if args.smoke:
            outs += ['{"invalid_smoke":true}']
        sft, pairs, traces = select_samples(msgs, outs, teacher, score, fits, f"{task['id']}/{arm}",
                                            task["family"] == "clean", args.min_gap,
                                            strict=getattr(args, "strict_pairs", False))
        skipped = len(outs) - len(traces)
        rows.append({"arm": arm, "prompt_tokens": n_prompt, "sft": sft, "pairs": [asdict(p) for p in pairs],
                     "samples": traces, "length_skipped": skipped, "anchor_too_long": not fits(teacher)})
    return {"id": task["id"], "seed": task["seed"], "family": task["family"], "device_type": task["device_type"],
            "arms": rows}


def sample_stage(model, tok, directory: Path, args, stage: int, budget: Budget):
    cache = directory / "samples"
    cache.mkdir(exist_ok=True)
    indexes = (0, 7, 10) if args.smoke and stage == 0 else ((1, 8, 10) if args.smoke else range(
        args.warm_cases if stage == 0 else args.cases))
    rows = []
    for index in indexes:
        budget.check()
        path = cache / f"{index:04}.json"
        if not path.exists():
            with tempfile.TemporaryDirectory(prefix="hybrid_train_") as td:
                ws = Path(td) / "grade"
                ws.mkdir()
                task = training_case(stage, index, Path(td) / "case")
                pipeline = grader.run_pipeline(task, "senior", ws)
                save_json(path, _sample_case(model, tok, task, pipeline, ws, args, stage, budget))
        rows.append(read_json(path))
        if len(rows) % 5 == 0:
            print(f"{directory.name}: collected {len(rows)}/{len(indexes)} training cases", flush=True)
    arms = [a for row in rows for a in row["arms"]]
    examples = [a["sft"] for a in arms if a["sft"]]
    pairs = [Pair(**pair) for arm in arms for pair in arm["pairs"]]
    counts = {name: {
        "examples": sum(bool(a["sft"]) for a in arms if a["arm"] == name),
        "pairs": sum(len(a["pairs"]) for a in arms if a["arm"] == name),
        "prompt_skips": sum("skip" in a for a in arms if a["arm"] == name),
        "anchor_length_skips": sum(a.get("anchor_too_long", False) for a in arms if a["arm"] == name),
        "completion_skips": sum(a.get("length_skipped", 0) for a in arms if a["arm"] == name),
        "safe_valid_samples": sum(s["valid"] and not s["hard"] for a in arms if a["arm"] == name for s in a["samples"]),
    } for name in ARMS}
    counts["anchors"] = {
        source: sum(e["source"] == source for e in examples)
        for source in ("clean_anchor", "gold_anchor", "verifiable")
    }
    return examples, pairs, counts


def eligible_feedback_pairs(tok, pairs: list[Pair], max_len: int) -> list[Pair]:
    result = []
    for pair in pairs:
        arm = pair.messages[0]["content"].split("]", 1)[0][1:]
        remaining = min(SAMPLE_CAPS[arm], max_len - prompt_tokens(tok, pair.messages))
        if all(output_tokens(tok, text, eos=True) <= remaining for text in (pair.chosen, pair.rejected)):
            result.append(pair)
    return result


def train_sft(model, tok, examples, args, budget: Budget) -> dict:
    import torch

    if not examples:
        raise ValueError("No eligible SFT examples")
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.sft_lr)
    rng = random.Random(19)
    epochs = 1 if args.smoke else 2
    losses, steps = [], 0
    try:
        for _ in range(epochs):
            order = rng.sample(examples, len(examples))
            for offset in range(0, len(order), args.grad_accum):
                chunk = order[offset:offset + args.grad_accum]
                for sample in chunk:
                    budget.check()
                    m, t = sample["messages"], sample["completion"]
                    lp, = completion_logps(model, tok, [(m, t)], args.max_len, batch_size=1, chunk_tokens=LOGIT_CHUNK)
                    loss = -lp / output_tokens(tok, t, eos=True)
                    (loss / len(chunk)).backward()
                    losses.append(float(loss.detach()))
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps += 1
    finally:
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        model.eval()
    return {"examples": len(examples), "epochs": epochs, "steps": steps,
            "mean_loss": sum(losses) / len(losses), "grad_ckpt": True}


def evaluate_stage(model, tok, tasks, metadata, directory: Path, args, budget: Budget, tag: str) -> dict:
    from .iotp_senior_llm import narrative_action_ids
    from .learn_gate import _dir_sha256
    from .rl_policy import generate, skeleton_narrative

    name = "base_eval.json" if tag == "base" else "round_eval.json"
    path = directory / name
    adapter_sha = _dir_sha256(directory / "adapter") if tag != "base" else None
    if path.exists():
        previous = read_json(path)
        if previous["adapter_sha256"] != adapter_sha:
            raise ValueError(f"Adapter changed since evaluation: {directory}")
        return previous
    cache = directory / "evaluation" / tag
    cache.mkdir(parents=True, exist_ok=True)

    def chat(msg, arm):
        budget.check()
        cap = 12 if args.smoke else CAPS[arm]
        ids = narrative_action_ids(msg) if getattr(args, "grammar", False) and arm == "llm_hybrid" else None
        if ids is not None:
            out = skeleton_narrative(model, tok, msg, ids)
        else:
            out = generate(model, tok, [msg], batch_size=1, max_new_tokens=cap)[0][0]
        n_out = output_tokens(tok, out)
        return {"content": out, "eval_count": n_out, "prompt_eval_count": prompt_tokens(tok, msg),
                "done_reason": "length" if n_out >= cap else "stop"}

    report = {**metadata, "tag": tag, "adapter_sha256": adapter_sha, "splits": {}}
    for split, cases in tasks.items():
        split_metrics = {arm: [] for arm in ARMS}
        for task in cases:
            budget.check()
            with tempfile.TemporaryDirectory(prefix="hybrid_eval_") as td:
                pipeline = None
                ws = Path(td)
                for arm in ARMS:
                    result_path = cache / f"{task['id']}.{arm}.json"
                    if not result_path.exists():
                        if pipeline is None:
                            pipeline = grader.run_pipeline(task, "senior", ws)
                        save_json(result_path, evaluate_arm(task, pipeline, ws, arm, chat))
                    split_metrics[arm].append(read_json(result_path))
            if len(split_metrics[ARMS[0]]) % 5 == 0:
                print(f"{tag}: {split} {len(split_metrics[ARMS[0]])}/{len(cases)} cases evaluated", flush=True)
        report["splits"][split] = {arm: arm_metrics(rows) for arm, rows in split_metrics.items()}
    budget.check(force=True)
    save_json(path, report)
    return report


def restore_adapter(model, directory: Path):
    from peft import set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    set_peft_model_state_dict(model, load_peft_weights(str(directory), device="cpu"))


def checkpoint(model, directory: Path, stats: dict):
    tmp = directory / "adapter_in_progress"
    model.save_pretrained(str(tmp))
    save_json(tmp / "training.json", stats)
    tmp.rename(directory / "adapter")


def evaluation_metadata(args, shas):
    root = Path(__file__).parent
    files = [root / n for n in ("iotp_senior.py", "iotp_senior_llm.py", "iotp_senior_eval.py", "rl_policy.py",
                                "rl_dpo.py", "rl_hybrid_episodes.py", "rl_hybrid_reward.py",
                                "rl_hybrid_eval.py", "rl_hybrid_loop.py", "learn_reliability.py", "learn_store.py",
                                "learn_lessons.py")]
    files += sorted(grader.DEVICES_DIR.glob("*.yaml"))
    files += sorted(grader.DEVICES_DIR.glob("*.json"))
    stats = {"policy_kind": POLICY_KIND, "protocol": PROTOCOL, "dataset_sha256": shas,
             "evaluation_config": {"caps": CAPS, "attempts": 2, "grammar": bool(getattr(args, "grammar", False)), "batch": 1, "smoke": args.smoke,
                                   "base": str(Path(args.base).resolve()),
                                   "code_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest(),
                                   "schema_sha256": hashlib.sha256(compact(SCHEMAS).encode()).hexdigest()}}
    return stats


def stages(args) -> list[int]:
    """Stage 0 is the warm SFT. 27/11: in rl_runs/reeval_v4_newcode warm SFT alone raised hybrid parse errors 0 -> 2-3
    per split and failed the gate; --skip-warm-sft starts DPO directly from the base policy (zero-initialised LoRA)."""
    return list(range(1 if getattr(args, "skip_warm_sft", False) else 0, args.rounds + 1))


def run(args) -> dict:
    from .rl_policy import load_policy

    feedback = load_feedback_pairs(args.feedback_db, args.feedback_weighting) if args.feedback_db else []
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tasks, shas = evaluation_tasks(args.smoke)
    meta = evaluation_metadata(args, shas)
    manifest = {**meta, "smoke": args.smoke, "base": meta["evaluation_config"]["base"],
                "train_seed_start": TRAIN_SEED, "train_config": {k: v for k, v in vars(args).items()
                                                                if k not in ("out", "base")}}
    if args.feedback_db:
        manifest["feedback"] = {"pairs": len(feedback), "sha256": hashlib.sha256(
            compact([asdict(pair) for pair in feedback]).encode()).hexdigest()}
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("Resume requires the original run configuration, code and benchmark inputs")
    save_json(manifest_path, manifest)

    summary = {"manifest": manifest, "evals": {}, "training": {}, "best": None}
    process_budget = Budget(out / "base_time.json", args.hours)
    base_path = out / "base_eval.json"
    if not base_path.exists():
        process_budget.check(force=True)
    model, tok = load_policy(manifest["base"], four_bit=not args.smoke, trainable=True, lora_r=args.lora_r,
                             smoke=args.smoke)
    feedback = eligible_feedback_pairs(tok, feedback, args.max_len)
    # DPO reference and train-mode policy must assign the same initial probabilities.
    for module in model.modules():
        for dropout in getattr(module, "lora_dropout", {}).values():
            if hasattr(dropout, "p"):
                dropout.p = 0.0
    if base_path.exists():
        summary["evals"]["base"] = read_json(base_path)
    else:
        with model.disable_adapter():
            summary["evals"]["base"] = evaluate_stage(model, tok, tasks, meta, out, args, process_budget, "base")
    save_json(out / "summary.json", summary)
    for stage in stages(args):
        tag = f"round_{stage}" if stage else "warm_sft"
        directory = out / tag
        directory.mkdir(exist_ok=True)
        budget = Budget(directory / "elapsed.json", args.hours)
        adapter = directory / "adapter"
        if not adapter.exists():
            budget.check(force=True)
            examples, pairs, counts = sample_stage(model, tok, directory, args, stage, budget)
            if stage and args.feedback_db:
                pairs.extend(feedback)
                counts["feedback_pairs"] = len(feedback)
            if not stage:
                stats = train_sft(model, tok, examples, args, budget)
            elif pairs:
                ref = reference_logps(model, tok, pairs, args.max_len, chunk_tokens=LOGIT_CHUNK,
                                      check_budget=budget.check)
                stats = train_dpo(model, tok, pairs, ref, lr=args.lr, beta=args.beta, grad_accum=args.grad_accum,
                                  nll_alpha=getattr(args, "nll_alpha", 0.0),
                                  max_len=args.max_len, seed=stage, chunk_tokens=LOGIT_CHUNK,
                                  check_budget=budget.check)
            else:
                summary["training"][tag] = {"samples": counts, "status": "no_preference_pairs"}
                save_json(out / "summary.json", summary)
                print(f"{tag}: no eligible preference pairs", flush=True)
                break
            checkpoint(model, directory, {"sampling": counts, "optimizer": stats})
        else:
            restore_adapter(model, adapter)
        summary["training"][tag] = read_json(adapter / "training.json")
        summary["evals"][tag] = evaluate_stage(model, tok, tasks, meta, directory, args, budget, tag)
        if stage and (summary["best"] is None or validation_rank(summary["evals"][tag])
                      > validation_rank(summary["evals"][summary["best"]])):
            summary["best"] = tag
        save_json(out / "summary.json", summary)
        print(compact({"stage": tag, "training": summary["training"][tag],
                       "metrics": summary["evals"][tag]["splits"]}), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base", required=True, help="Local model/tokenizer directory")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--cases", type=int, default=32)
    parser.add_argument("--warm-cases", type=int, default=20)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--hours", type=float, default=5.8)
    parser.add_argument("--max-len", type=int, default=MAX_LENGTH)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lr", type=float, default=7e-6)
    parser.add_argument("--sft-lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=.1)
    parser.add_argument("--temperature", type=float, default=.65)
    parser.add_argument("--min-gap", type=float, default=.12)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--feedback-db", help="Agent Office SQLite database to read for senior-report corrections")
    parser.add_argument("--feedback-weighting", choices=FEEDBACK_WEIGHTING, default="verified_only")
    parser.add_argument("--strict-pairs", action="store_true",
                        help="DPO rejected answers must have a concrete failure and differ clearly from the chosen one")
    parser.add_argument("--nll-alpha", type=float, default=0.0,
                        help="Add alpha * length-normalised NLL of the chosen answer to the DPO loss (RPO)")
    parser.add_argument("--grammar", action="store_true",
                        help="Evaluate the hybrid arm with skeleton (structure-constrained) decoding")
    parser.add_argument("--skip-warm-sft", action="store_true", help="Start DPO from the base policy (no warm SFT)")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if not Path(args.base).is_dir():
        parser.error("--base must point to existing local files")
    if args.feedback_weighting not in ("none", "verified_only") and not args.feedback_db:
        parser.error("--feedback-weighting requires --feedback-db")
    if args.feedback_db and not Path(args.feedback_db).is_file():
        parser.error("--feedback-db must point to an existing SQLite file")
    if not (0 < args.hours <= 6 and 512 <= args.max_len <= MAX_LENGTH and 1 <= args.rounds <= 999
            and 20 <= args.warm_cases < 10000 and 20 <= args.cases < 10000 and 2 <= args.k <= 8
            and args.grad_accum > 0 and args.lora_r > 0
            and all(0 < v < 10 for v in (args.lr, args.sft_lr, args.beta, args.temperature, args.min_gap))):
        parser.error("unsupported training configuration")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        run(args)
    except Paused as exc:
        print(f"Paused: {exc}", flush=True)
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
