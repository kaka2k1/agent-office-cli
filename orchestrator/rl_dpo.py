"""Iterative / online DPO pieces: preference-pair construction (pure python) + a minimal DPO trainer (torch).

Pairs (OpenClaw-RL style, "next-state" = verifiable reward + human signal):
  * on-policy: K sampled completions per prompt, ranked by rl_rewards.score(); chosen = best (must be valid and
    safe), rejected = worst, plus (best, 2nd worst) when the gap is large enough; identical texts never paired.
  * human: learn_export pairs (chosen = operator correction, rejected = agent output) with their Ctx-EB weight.
Loss (Rafailov et al. 2023), per pair weight w:  -w * log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))
where pi/ref are summed log-probs of the completion tokens. The reference is the policy at the START of the
round (iterative DPO); ref log-probs are precomputed once, so only one model (4-bit base + LoRA) is in memory.
We implement the loss ourselves instead of trl.DPOTrainer: it is ~60 lines, runs the same code on a tiny CPU
model in the tests/smoke run, and avoids trl API churn; trl is not required.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class Pair:
    messages: list[dict]
    chosen: str
    rejected: str
    weight: float = 1.0
    source: str = "verifiable"
    margin: float = 0.0
    episode_id: str = ""


def build_pairs(messages: list[dict], samples: list[tuple[str, float, bool]], episode_id: str = "",
                min_gap: float = 0.15, max_pairs: int = 2) -> list[Pair]:
    """samples: (text, reward, valid_and_safe). Returns up to max_pairs (chosen, rejected) pairs."""
    uniq: dict[str, tuple[float, bool]] = {}
    for text, r, ok in samples:
        if text not in uniq or r > uniq[text][0]:
            uniq[text] = (r, ok)
    ranked = sorted(uniq.items(), key=lambda kv: -kv[1][0])
    if len(ranked) < 2:
        return []
    best_text, (best_r, best_ok) = ranked[0]
    if not best_ok:
        return []
    out = []
    for text, (r, _) in reversed(ranked[1:]):
        if best_r - r < min_gap or len(out) >= max_pairs:
            break
        out.append(Pair(messages, best_text, text, 1.0, "verifiable", round(best_r - r, 4), episode_id))
    return out


def salvage(text: str, max_keep: int = 3) -> list[str]:
    """Bootstrap for a base model that never closes its JSON (greedy/sampled outputs loop until the token limit):
    from an INVALID completion that starts with RESPONSE_PREFIX, keep its first k complete finding objects
    (k = 0..max_keep, the policy's own tokens) and close the JSON with a fixed tail (uncertainty "medium",
    escalation required iff a kept finding is critical, no actions). Candidates are scored like any sample;
    rl_loop marks pairs whose chosen text is salvaged (source "salvage"). Returns [] if nothing parseable."""
    import json
    from .rl_episodes import RESPONSE_PREFIX
    if not text.startswith(RESPONSE_PREFIX):
        return []
    dec, objs, i, body = json.JSONDecoder(), [], 0, text[len(RESPONSE_PREFIX):]
    while len(objs) < max_keep:
        while i < len(body) and body[i] in " \n\t,":
            i += 1
        if i >= len(body) or body[i] != "{":
            break
        try:
            obj, j = dec.raw_decode(body, i)
        except ValueError:
            break
        if not isinstance(obj, dict):
            break
        objs.append(obj)
        i = j
    out = []
    for k in range(0, len(objs) + 1):
        kept = objs[:k]
        crit = any(isinstance(o, dict) and o.get("severity") == "critical" for o in kept)
        out.append(json.dumps({"findings": kept, "uncertainty": "medium",
                               "escalation": {"required": crit, "reason": "critical finding" if crit else ""},
                               "actions": []}, ensure_ascii=False))
    return out


def export_pairs_to_dpo(rows: list[dict], max_weight: float = 1.0) -> list[Pair]:
    """learn_export.export(office)["pairs"] -> Pair list (human corrections)."""
    out = []
    for p in rows:
        if not p.get("chosen") or not p.get("rejected") or p["chosen"] == p["rejected"]:
            continue
        out.append(Pair([{"role": "user", "content": p["prompt"]}], p["chosen"], p["rejected"],
                        min(max_weight, float(p.get("weight", 0.5))), "human", 0.0, f"feedback:{p.get('feedback_id')}"))
    return out


def dpo_loss_value(pi_c: float, pi_r: float, ref_c: float, ref_r: float, beta: float = 0.1, w: float = 1.0) -> float:
    """Reference implementation (python floats) of the per-pair weighted DPO loss."""
    z = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    return -w * (-math.log1p(math.exp(-z)) if z > -30 else z)


# ---------------------------------------------------------------- torch part (lazy imports)
def _encode(tok, messages, completion, max_len):
    from .rl_episodes import RESPONSE_PREFIX
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if completion.startswith(RESPONSE_PREFIX):     # prefilled part belongs to the prompt, not to the policy's choice
        prompt, completion = prompt + RESPONSE_PREFIX, completion[len(RESPONSE_PREFIX):]
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion + (tok.eos_token or ""), add_special_tokens=False)["input_ids"]
    ids = (p_ids + c_ids)[-max_len:]
    n_c = min(len(c_ids), len(ids) - 1)   # the first kept token has no predictor
    return ids, n_c


def completion_logps(model, tok, items: list[tuple[list[dict], str]], max_len: int = 3072, batch_size: int = 2,
                     chunk_tokens: int = 0):
    """Summed log-prob of each completion given its prompt. Returns a list of 0-dim tensors (graph kept if grad)."""
    import torch
    out = []
    dev = next(model.parameters()).device
    base = model.get_base_model() if hasattr(model, "get_base_model") else model

    def token_logps(hidden, targets):
        logits = base.lm_head(hidden.to(base.lm_head.weight.dtype)).float()
        return -torch.nn.functional.cross_entropy(logits, targets, reduction="sum")

    for i in range(0, len(items), batch_size):
        enc = [_encode(tok, m, c, max_len) for m, c in items[i:i + batch_size]]
        L = max(len(ids) for ids, _ in enc)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        input_ids = torch.full((len(enc), L), pad, dtype=torch.long)
        attn = torch.zeros((len(enc), L), dtype=torch.long)
        for j, (ids, _) in enumerate(enc):     # right padding
            input_ids[j, :len(ids)] = torch.tensor(ids)
            attn[j, :len(ids)] = 1
        input_ids, attn = input_ids.to(dev), attn.to(dev)
        # memory: never materialise [B, L, vocab] logits (152k vocab); run the decoder, then lm_head only on the
        # completion positions of each sequence. LoRA layers are injected in place, so they are active here.
        hidden = base.model(input_ids=input_ids, attention_mask=attn, use_cache=False).last_hidden_state
        for j, (ids, n_c) in enumerate(enc):
            end = len(ids) - 1                      # position predicting the last token
            h = hidden[j, end - n_c:end]            # positions predicting the n_c completion tokens
            tgt = input_ids[j, end - n_c + 1:end + 1]
            if chunk_tokens:
                from torch.utils.checkpoint import checkpoint
                parts = zip(h.split(chunk_tokens), tgt.split(chunk_tokens))
                if torch.is_grad_enabled():
                    out.append(sum(checkpoint(token_logps, hs, ts, use_reentrant=False) for hs, ts in parts))
                else:
                    out.append(sum(token_logps(hs, ts) for hs, ts in parts))
            else:
                out.append(token_logps(h, tgt))
    return out


def reference_logps(model, tok, pairs: list[Pair], max_len: int = 3072, *, chunk_tokens: int = 0,
                    check_budget=lambda: None) -> list[tuple[float, float]]:
    import torch
    model.eval()
    res = []
    with torch.no_grad():
        for p in pairs:
            check_budget()
            c, r = completion_logps(model, tok, [(p.messages, p.chosen), (p.messages, p.rejected)], max_len,
                                    batch_size=1 if chunk_tokens else 2, chunk_tokens=chunk_tokens)
            res.append((float(c), float(r)))
    return res


def train_dpo(model, tok, pairs: list[Pair], ref: list[tuple[float, float]], *, beta: float = 0.1,
              lr: float = 5e-6, epochs: int = 1, grad_accum: int = 8, max_len: int = 3072, seed: int = 0,
              log=print, chunk_tokens: int = 0, check_budget=lambda: None, nll_alpha: float = 0.0) -> dict:
    """One pass of weighted DPO over pairs (LoRA params only are trainable). Returns training stats.
    nll_alpha > 0 adds alpha * (length-normalised NLL of the chosen answer) — RPO (Pang et al., NeurIPS 2024), which
    keeps the chosen likelihood from falling when chosen and rejected are similar."""
    import torch
    model.train()
    # 24/11: a 4B policy at 3k tokens OOMed a 12 GB GPU during DPO; checkpoint activations while training.
    gc_on = False
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            if getattr(model, "config", None) is not None:
                model.config.use_cache = False
            gc_on = True
        except (TypeError, ValueError, AttributeError):
            gc_on = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    order = list(range(len(pairs)))
    stats = {"pairs": len(pairs), "steps": 0, "loss": [], "acc": [], "margin": []}
    rng = random.Random(seed)
    step_in_acc = 0
    for ep in range(epochs):
        rng.shuffle(order)
        for k, i in enumerate(order):
            check_budget()
            p = pairs[i]
            pc, pr = completion_logps(model, tok, [(p.messages, p.chosen), (p.messages, p.rejected)], max_len,
                                      batch_size=1 if chunk_tokens else 2, chunk_tokens=chunk_tokens)
            rc, rr = ref[i]
            z = beta * ((pc - rc) - (pr - rr))
            loss = -p.weight * torch.nn.functional.logsigmoid(z)
            if nll_alpha > 0:
                n_tok = max(1, len(tok(p.chosen, add_special_tokens=False)["input_ids"]))
                loss = loss + nll_alpha * p.weight * (-pc / n_tok)
            (loss / grad_accum).backward()
            step_in_acc += 1
            stats["loss"].append(float(loss.detach()))
            stats["acc"].append(float(z > 0))
            stats["margin"].append(float(z) / beta)
            if step_in_acc == grad_accum or k == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step_in_acc = 0
                stats["steps"] += 1
                if stats["steps"] % 5 == 0:
                    n = min(40, len(stats["loss"]))
                    log(f"  dpo step {stats['steps']}: loss={sum(stats['loss'][-n:]) / n:.4f} "
                        f"acc={sum(stats['acc'][-n:]) / n:.2f}")
    if gc_on:
        try:
            model.gradient_checkpointing_disable()
            if getattr(model, "config", None) is not None:
                model.config.use_cache = True
        except (AttributeError, ValueError):
            pass
    model.eval()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    n = len(stats["loss"]) or 1
    return {"pairs": len(pairs), "steps": stats["steps"], "grad_ckpt": gc_on, "mean_loss": round(sum(stats["loss"]) / n, 5),
            "first_loss": round(stats["loss"][0], 5) if stats["loss"] else None,
            "last40_loss": round(sum(stats["loss"][-40:]) / max(1, len(stats["loss"][-40:])), 5),
            "reward_acc": round(sum(stats["acc"]) / n, 4),
            "mean_margin": round(sum(stats["margin"]) / n, 4)}
