"""Embedding-based routing helpers (03/12): kNN over labelled example titles + agent descriptions.

* embed_route      - Ollama /api/embed (AO_ROUTER_EMBED_MODEL, default qwen3-embedding:0.6b); score per agent = mean of
                     the top-k cosine similarities to that agent's examples (k = AO_ROUTER_EMBED_K, default 3), the
                     agent description counts as one more example. Returns (agent, margin, ranked scores, neighbours).
* fewshot_messages - router prompt for the LLM with the nearest labelled examples as few-shot hints.

Examples: AO_ROUTER_EXEMPLARS (JSONL with `title` + `gold_agent`, or `agent`), default iot/bench/harness/tasks.jsonl
(the author-written dev split; never the holdout or blind sets). Embeddings are cached in-process per model.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from .ollama_client import open_model

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EXEMPLARS = ROOT / "iot" / "bench" / "harness" / "tasks.jsonl"
QUERY_INSTRUCT = "Instruct: Given a user's task request, find requests that should be handled by the same agent\nQuery: "

_CACHE: dict[tuple[str, str], list[float]] = {}
_EXEMPLARS: dict[str, list[tuple[str, str]]] = {}


def embed_model() -> str:
    return os.environ.get("AO_ROUTER_EMBED_MODEL", "qwen3-embedding:0.6b")


def load_exemplars(path: str | Path | None = None) -> list[tuple[str, str]]:
    p = str(path or os.environ.get("AO_ROUTER_EXEMPLARS") or DEFAULT_EXEMPLARS)
    if p not in _EXEMPLARS:
        rows = []
        if Path(p).is_file():
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    agent = d.get("gold_agent") or d.get("agent")
                    if d.get("title") and agent:
                        rows.append((d["title"], agent))
        _EXEMPLARS[p] = rows
    return _EXEMPLARS[p]


def embed(texts: list[str], model: str | None = None, timeout: float = 60) -> list[list[float]]:
    model = model or embed_model()
    missing = [t for t in dict.fromkeys(texts) if (model, t) not in _CACHE]
    for i in range(0, len(missing), 32):
        batch = missing[i:i + 32]
        with open_model(timeout=timeout) as m:
            resp = m.call("/api/embed", model=model, input=batch)
        vecs = resp.get("embeddings") or []
        if len(vecs) != len(batch):
            raise ValueError("embedding trả về sai số lượng")
        for t, v in zip(batch, vecs):
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            _CACHE[(model, t)] = [x / n for x in v]
    return [_CACHE[(model, t)] for t in texts]


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def embed_route(title: str, agents: list[str], hints: dict[str, str], exemplars: list[tuple[str, str]] | None = None,
                k: int | None = None, model: str | None = None) -> tuple[str, float, list[tuple[str, float]], list[tuple[float, str, str]]]:
    k = k or int(os.environ.get("AO_ROUTER_EMBED_K", "3"))
    ex = [(t, a) for t, a in (load_exemplars() if exemplars is None else exemplars) if a in agents and t != title]
    ex += [(hints[a], a) for a in agents if hints.get(a)]
    q = embed([QUERY_INSTRUCT + title], model)[0]
    vecs = embed([t for t, _ in ex], model)
    sims = sorted(((_cos(q, v), t, a) for (t, a), v in zip(ex, vecs)), reverse=True)
    per: dict[str, list[float]] = {}
    for s, _, a in sims:
        per.setdefault(a, []).append(s)
    ranked = sorted(((a, sum(v[:k]) / len(v[:k])) for a, v in per.items()), key=lambda x: -x[1])
    margin = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else 0.0)
    return ranked[0][0], margin, ranked, sims[:8]


def fewshot_block(neighbours: list[tuple[float, str, str]], n: int = 6) -> str:
    lines = [f"- \"{t}\" -> {a}" for _, t, a in neighbours[:n]]
    return ("Ví dụ đã phân loại đúng (gần giống task này nhất, chỉ để tham khảo, quyết định theo việc chính):\n"
            + "\n".join(lines)) if lines else ""
