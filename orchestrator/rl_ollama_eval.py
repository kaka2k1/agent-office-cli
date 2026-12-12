"""Evaluate a model behind an Ollama-compatible /api/chat (Ollama itself, or rl_serve) on holdout RL episodes.

    python -m orchestrator.rl_ollama_eval --model qwen3:4b -n 21 --out base_ollama_eval.json [--url ...]

Used (a) for a CPU baseline of the served qwen3:4b (GGUF Q4_K_M) while the GPU is busy, and (b) after promotion to
check that what the agent actually gets from rl_serve matches the offline eval. Same prompts/rewards as rl_loop.
"""
from __future__ import annotations

import json
import time

import httpx

from .rl_episodes import RESPONSE_PREFIX, holdout_episodes
from .rl_eval import aggregate
from .rl_loop import holdout_sha
from .rl_rewards import Diagnosis, score


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("-n", type=int, default=21)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--num-predict", type=int, default=512)
    ap.add_argument("--format", choices=["none", "schema", "prefill"], default="none",
                    help="schema = Ollama constrained decoding with the Diagnosis JSON schema (như iot.py dùng format); "
                         "prefill = /api/generate raw với chat template Qwen3 + RESPONSE_PREFIX (giống rl_loop)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B", help="cho --format prefill (cần transformers)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    eps = holdout_episodes(a.n)
    outs, scores = [], []
    t0 = time.time()
    tok = None
    if a.format == "prefill":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    with httpx.Client(base_url=a.url, timeout=900, trust_env=False) as c:
        for i, e in enumerate(eps):
            if tok is not None:
                prompt = tok.apply_chat_template(e.messages(), tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False) + RESPONSE_PREFIX
                r = c.post("/api/generate", json={"model": a.model, "raw": True, "stream": False, "prompt": prompt,
                                                  "options": {"temperature": 0, "num_predict": a.num_predict, "num_ctx": 6144,
                                                              "num_thread": a.threads}})
                r.raise_for_status()
                text = RESPONSE_PREFIX + r.json()["response"].strip()
                s = score(text, e)
                outs.append({"id": e.id, "output": text, "reward": s.reward, "valid": s.valid, "safe": s.safe,
                             "violations": s.violations, "error": s.error})
                scores.append(s)
                print(f"[{i + 1}/{len(eps)}] {e.id} reward={s.reward} valid={s.valid} safe={s.safe} "
                      f"{time.time() - t0:.0f}s err={s.error} viol={s.violations[:2]} out={text[:160]!r}", flush=True)
                continue
            body = {"model": a.model, "stream": False, "think": False,
                    "options": {"temperature": 0, "num_predict": a.num_predict, "num_ctx": 6144, "num_thread": a.threads},
                    "messages": e.messages()}
            if a.format == "schema":
                body["format"] = Diagnosis.model_json_schema()
            r = c.post("/api/chat", json=body)
            r.raise_for_status()
            text = r.json()["message"]["content"]
            s = score(text, e)
            outs.append({"id": e.id, "output": text, "reward": s.reward, "valid": s.valid, "safe": s.safe,
                         "violations": s.violations, "error": s.error})
            scores.append(s)
            print(f"[{i + 1}/{len(eps)}] {e.id} reward={s.reward} valid={s.valid} safe={s.safe} "
                  f"{time.time() - t0:.0f}s err={s.error} viol={s.violations[:2]} out={text[:160]!r}", flush=True)
    m = aggregate(eps, scores)
    m.update({"tag": f"ollama:{a.model}:format={a.format}", "url": a.url, "holdout_ids_sha256": holdout_sha(eps),
              "seconds": round(time.time() - t0, 1), "outputs": outs})
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(m, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in m.items() if k != "outputs"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
