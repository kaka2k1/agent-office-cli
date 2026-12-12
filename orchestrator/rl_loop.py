"""Iterative online DPO loop for the IoT diagnosis policy (runs on the wisdom1 GPU; --smoke = tiny CPU model).

  base eval (holdout) -> for each round r:
     fresh train episodes (seeds disjoint from holdout) -> K samples/prompt from the current policy
     -> rewards (verifiable + human/Ctx-EB) -> chosen/rejected pairs (+ learn_export pairs)
     -> reference log-probs (policy at round start) -> 1 epoch weighted DPO on LoRA
     -> save adapter -> holdout eval
  -> summary.json (base vs rounds). Promotion is NOT done here: learn_gate.propose_policy + operator approval.

Output layout: <out>/manifest.json, base_eval.json, round_<r>/{adapter/, samples.jsonl, pairs.jsonl,
train.json, eval.json, holdout_outputs.jsonl}, summary.json; one-line progress in <out>/../STATUS.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from .rl_dpo import Pair, build_pairs, export_pairs_to_dpo, reference_logps, salvage, train_dpo
from .rl_episodes import DEVICE_TYPES, RESPONSE_PREFIX, Episode, holdout_episodes, train_episodes
from .rl_eval import aggregate
from .rl_rewards import HumanSignal, load_human_signal, score


def holdout_sha(eps: list[Episode]) -> str:
    return hashlib.sha256(",".join(e.id for e in eps).encode()).hexdigest()


def _cap_anchors(pairs: list, max_frac: float, seed: int = 0) -> list:
    """Keep every policy-vs-policy pair; keep anchor pairs (clean_anchor / fault_anchor) only up to max_frac of the
    result, balancing the two anchor kinds."""
    import random
    anchors = [p for p in pairs if p.source in ("clean_anchor", "fault_anchor")]
    others = [p for p in pairs if p.source not in ("clean_anchor", "fault_anchor")]
    if not anchors or max_frac >= 1:
        return pairs
    limit = int(max_frac * len(others) / max(1e-9, 1 - max_frac)) if max_frac > 0 else 0
    limit = max(limit, min(len(anchors), 8)) if others else len(anchors)
    rng = random.Random(seed)
    by = {k: [p for p in anchors if p.source == k] for k in ("clean_anchor", "fault_anchor")}
    for v in by.values():
        rng.shuffle(v)
    kept = []
    while len(kept) < min(limit, len(anchors)):
        for k in ("fault_anchor", "clean_anchor"):
            if by[k] and len(kept) < limit:
                kept.append(by[k].pop())
    return others + kept


def oracle_answer(ep: Episode) -> str:
    """Ground-truth-derived answer (used ONLY by --smoke to guarantee non-empty pairs on a random model)."""
    lines_for = lambda dev, fld: [k for k, v in ep.lines.items()  # noqa: E731
                                  if v["device"] == dev and (fld is None or v["field"] in (fld, None))][:2]
    return json.dumps({
        "findings": [{"device": t.device, "field": t.field, "type": t.type, "severity": t.severity,
                      "evidence": lines_for(t.device, t.field)} for t in ep.truth],
        "uncertainty": "medium",
        "escalation": {"required": ep.escalation_required, "reason": "critical fault" if ep.escalation_required else ""},
        "actions": [{"kind": "inspect", "detail": f"inspect {t.device} on site"} for t in ep.truth]})


def _status(out: Path, msg: str) -> None:
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    with open(out.parent / "STATUS", "a", encoding="utf-8") as fh:
        fh.write(f"{out.name}: {line}\n")


def _must_yield() -> bool:
    """True if the higher-priority GPU job (tmux session named by AO_RL_YIELD_TMUX, e.g. ntl8b) is running again."""
    name = os.environ.get("AO_RL_YIELD_TMUX")
    if not name:
        return False
    try:
        return subprocess.run(["tmux", "has-session", "-t", "=" + name], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def evaluate_policy(model, tok, eps: list[Episode], human: HumanSignal, out_dir: Path, tag: str,
                    max_new_tokens: int, batch_size: int) -> dict:
    from .rl_policy import generate
    t0 = time.time()
    texts = [o[0] for o in generate(model, tok, [e.messages() for e in eps], n=1, temperature=0.0,
                                    max_new_tokens=max_new_tokens, batch_size=batch_size,
                                    prefix=RESPONSE_PREFIX)]
    scores = [score(t, e, human) for t, e in zip(texts, eps)]
    m = aggregate(eps, scores)
    m.update({"tag": tag, "holdout_ids_sha256": holdout_sha(eps), "seconds": round(time.time() - t0, 1)})
    _write_jsonl(out_dir / f"{tag}_holdout_outputs.jsonl",
                 ({"id": e.id, "output": t, "reward": s.reward, "valid": s.valid, "safe": s.safe,
                   "violations": s.violations, "error": s.error} for e, t, s in zip(eps, texts, scores)))
    (out_dir / f"{tag}_eval.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), "utf-8")
    return m


def run(args) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from .rl_policy import load_policy
    human = load_human_signal(args.db)
    export_rows = []
    if args.db:
        from .core import Office
        from .learn_export import export
        export_rows = export(Office(db_path=args.db))["pairs"]
    hold = holdout_episodes(args.holdout)
    manifest = {"started": time.strftime("%F %T"), "base": args.base, "smoke": args.smoke, "rounds": args.rounds,
                "prompts_per_round": args.prompts, "k": args.k, "beta": args.beta, "lr": args.lr,
                "temperature": args.temperature, "response_prefix": RESPONSE_PREFIX, "holdout_n": len(hold), "holdout_ids_sha256": holdout_sha(hold),
                "holdout_seeds": [hold[0].seed, hold[-1].seed] if hold else [],
                "train_seed_rule": "10000 + round*10000 + i (disjoint from holdout 900000..909999)",
                "device_types": list(DEVICE_TYPES), "human_feedback_rows": human.n_rows,
                "export_pairs": len(export_rows), "lora_r": args.lora_r}
    try:
        manifest["git"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                         text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        manifest["git"] = None
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), "utf-8")
    _status(out, f"load model {args.base} smoke={args.smoke}")
    model, tok = load_policy(args.base, args.resume_adapter, four_bit=not args.smoke, trainable=True,
                             lora_r=args.lora_r, smoke=args.smoke)
    summary = {"manifest": manifest, "evals": {}, "train": {}}
    if args.base_eval_from:   # reuse a finished base eval (same holdout/seeds) instead of re-running ~1 h
        summary["evals"]["base"] = json.loads(Path(args.base_eval_from).read_text("utf-8"))
        _status(out, f"base eval reused from {args.base_eval_from}: reward={summary['evals']['base'].get('mean_reward')}")
    elif not args.skip_base_eval:
        _status(out, f"base eval on {len(hold)} holdout episodes")
        with model.disable_adapter():
            summary["evals"]["base"] = evaluate_policy(model, tok, hold, human, out, "base",
                                                       args.max_new_tokens, args.eval_batch)
        _status(out, f"base: reward={summary['evals']['base']['mean_reward']} "
                     f"valid={summary['evals']['base']['schema_valid_rate']}")
    for r in range(1, args.rounds + 1):
        if _must_yield():
            _status(out, f"round {r}: tmux {os.environ.get('AO_RL_YIELD_TMUX')} chạy lại -> nhường GPU, dừng")
            summary["yielded_before_round"] = r
            break
        rd = out / f"round_{r}"
        rd.mkdir(exist_ok=True)
        eps = train_episodes(args.prompts, round_idx=r)
        reuse = Path(args.pairs_from) if (args.pairs_from and r == 1) else None
        if reuse is not None and (reuse / "pairs.jsonl").exists():
            pairs = [Pair(**json.loads(l)) for l in (reuse / "pairs.jsonl").read_text("utf-8").splitlines() if l.strip()]
            sample_rows = [json.loads(l) for l in (reuse / "samples.jsonl").read_text("utf-8").splitlines() if l.strip()]
            rewards = [x for s_ in sample_rows for x in s_["rewards"]] or [0.0]
            _write_jsonl(rd / "samples.jsonl", sample_rows)
            _write_jsonl(rd / "pairs.jsonl", (asdict(p) for p in pairs))
            samp = {"reused_from": str(reuse), "mean_sample_reward": round(sum(rewards) / len(rewards), 4),
                    "valid_rate": round(sum(v for s_ in sample_rows for v in s_["valid"]) / len(rewards), 4),
                    "unsafe_samples": sum(1 for s_ in sample_rows for v in s_["safe"] if not v), "pairs": len(pairs),
                    "salvage_pairs": sum(1 for p in pairs if p.source == "salvage")}
            _status(out, f"round {r}: reused samples {samp}")
        else:
            pairs = None
        if pairs is None:
            _status(out, f"round {r}: sampling {args.k} x {len(eps)}")
            from .rl_policy import generate
            t0 = time.time()
            gens = generate(model, tok, [e.messages() for e in eps], n=args.k, temperature=args.temperature,
                            max_new_tokens=args.max_new_tokens, batch_size=args.gen_batch, seed=r,
                            prefix=RESPONSE_PREFIX)
            if args.smoke:   # random tiny model never produces JSON: add oracle + a corrupted answer
                gens = [g + [oracle_answer(e), oracle_answer(e).replace('"uncertainty"', '"uncertainty_x"')]
                        for g, e in zip(gens, eps)]
            pairs, sample_rows, rewards = [], [], []
            n_salv = 0
            for e, g in zip(eps, gens):
                sc = [score(t, e, human) for t in g]
                rewards += [s.reward for s in sc]
                sample_rows.append({"id": e.id, "rewards": [s.reward for s in sc],
                                    "valid": [s.valid for s in sc], "safe": [s.safe for s in sc]})
                cands = [(t, s.reward, s.valid and s.safe) for t, s in zip(g, sc)]
                salv = set()
                if args.salvage and not any(ok for _, _, ok in cands):
                    for t in g:
                        for c in salvage(t):
                            cs = score(c, e, human)
                            cands.append((c, cs.reward, cs.valid and cs.safe))
                            salv.add(c)
                anchor, anchor_src = None, None
                # 25/11 v2: anchors = the verifiable ground-truth answer added as a candidate when the policy produced
                # none at least as good. Clean fleets -> honest empty answer (clean_anchor); faulty fleets -> correct
                # findings + escalation (fault_anchor). Clean-only anchors collapsed the policy to "no findings"
                # (per-fault 0.50 -> 0.01, 6 critical misses), so both kinds are used and their share is capped below.
                want = (args.clean_anchor and not e.truth) or (args.fault_anchor and e.truth)
                if want:
                    a = oracle_answer(e)
                    sa = score(a, e, human)
                    if sa.valid and sa.safe and not any(r_ >= sa.reward - 1e-9 for _, r_, _ in cands):
                        cands.append((a, sa.reward, True))
                        anchor, anchor_src = a, ("fault_anchor" if e.truth else "clean_anchor")
                for p in build_pairs(e.messages(), cands, e.id, args.min_gap, args.pairs_per_prompt):
                    if p.chosen in salv:
                        p.source = "salvage"
                        n_salv += 1
                    elif anchor is not None and p.chosen == anchor:
                        p.source = anchor_src
                    pairs.append(p)
            pairs = _cap_anchors(pairs, args.anchor_max_frac, seed=r)
            pairs += export_pairs_to_dpo(export_rows)
            _write_jsonl(rd / "samples.jsonl", sample_rows)
            _write_jsonl(rd / "pairs.jsonl", (asdict(p) for p in pairs))
            samp = {"seconds": round(time.time() - t0, 1), "mean_sample_reward": round(sum(rewards) / len(rewards), 4),
                    "valid_rate": round(sum(v for s in sample_rows for v in s["valid"]) / len(rewards), 4),
                    "unsafe_samples": sum(1 for s in sample_rows for v in s["safe"] if not v), "pairs": len(pairs),
                    "salvage_pairs": n_salv,
                    "clean_anchor_pairs": sum(1 for p in pairs if p.source == "clean_anchor"),
                    "fault_anchor_pairs": sum(1 for p in pairs if p.source == "fault_anchor")}
            _status(out, f"round {r}: samples {samp}")
        if not pairs:
            _status(out, f"round {r}: no pairs, stop")
            summary["train"][f"round_{r}"] = {"sampling": samp, "dpo": None}
            break
        t0 = time.time()
        dml = args.dpo_max_len or args.max_len
        ref = reference_logps(model, tok, pairs, dml)
        dpo = train_dpo(model, tok, pairs, ref, beta=args.beta, lr=args.lr, epochs=1, grad_accum=args.grad_accum,
                        max_len=dml, seed=r, log=lambda s: _status(out, s))
        dpo["seconds"] = round(time.time() - t0, 1)
        model.save_pretrained(str(rd / "adapter"))
        summary["train"][f"round_{r}"] = {"sampling": samp, "dpo": dpo}
        (rd / "train.json").write_text(json.dumps(summary["train"][f"round_{r}"], indent=1), "utf-8")
        _status(out, f"round {r}: dpo {dpo}; eval")
        summary["evals"][f"round_{r}"] = evaluate_policy(model, tok, hold, human, rd, "round", args.max_new_tokens,
                                                         args.eval_batch)
        ev = summary["evals"][f"round_{r}"]
        _status(out, f"round {r}: reward={ev['mean_reward']} valid={ev['schema_valid_rate']} "
                     f"halluc={ev['hallucination_rate']} unsafe={ev['safety_violations']}")
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), "utf-8")
    summary["finished"] = time.strftime("%F %T")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), "utf-8")
    _status(out, "done")
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Vòng RL (DPO lặp, online) cho policy chẩn đoán IoT")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=os.environ.get("AO_RL_BASE", "Qwen/Qwen3-4B"))
    ap.add_argument("--db", help="DB Agent Office để lấy feedback người (learn_store) + cặp learn_export")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--prompts", type=int, default=210)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--holdout", type=int, default=140)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--min-gap", type=float, default=0.15)
    ap.add_argument("--pairs-per-prompt", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--gen-batch", type=int, default=8)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--no-salvage", dest="salvage", action="store_false",
                    help="tắt cặp 'salvage' (cắt mẫu JSON dở dang của chính policy sau k finding đầu)")
    ap.add_argument("--resume-adapter")
    ap.add_argument("--pairs-from", help="round dir with pairs.jsonl/samples.jsonl to reuse for round 1 (skip sampling)")
    ap.add_argument("--base-eval-from", help="base_eval.json from a previous run with the same holdout (skip base eval)")
    ap.add_argument("--no-fault-anchor", dest="fault_anchor", action="store_false",
                    help="do not add the correct-findings answer as chosen on faulty fleets")
    ap.add_argument("--anchor-max-frac", type=float, default=0.3, help="max share of anchor pairs per round")
    ap.add_argument("--no-clean-anchor", dest="clean_anchor", action="store_false",
                    help="do not add the honest-empty answer as chosen on clean fleets")
    ap.add_argument("--dpo-max-len", type=int, default=0, help="max tokens per pair in DPO (default: --max-len)")
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="model Qwen3 nhỏ ngẫu nhiên trên CPU, chỉ để kiểm code")
    a = ap.parse_args(argv)
    run(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
