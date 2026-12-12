"""Verified-case retrieval (RAG) for the hybrid narrative prompt of "Hỏi kỹ sư IoT" (iot_ask._narrate).

A tester's feedback is checked by an expert on /learning (an `outcome` signal, verified=1). A single verified case
may then help the very next similar question without waiting for a fine-tune. The LLM still only writes narrative;
findings, actions and safety decisions come from the deterministic pipeline, so a case is a *style/wording hint*.

A case is DERIVED (nothing new is stored) from an answered ask (iot_asks.report) and its answer-level feedback:
  * verified correct   an answer-level `confirm`/`like` whose `iot_ask:<id>:answer` target has a verified outcome
                       label 1 and nobody (unverified) said the opposite -> the pipeline's own narrative is used;
  * verified correction an answer-level `correction` whose corrected text a verified outcome accepted
                       (target_kind=corrected_output, target_ref=feedback:<id>, label 1) -> the CORRECTED text is used.
Unverified feedback never becomes a case. Case id == ask id.

Kept per case: device_type, finding-kind set, root-cause category, safety status, a <=600-char narrative (root-cause
statement + verification plan). No telemetry, no operator names (emails, URLs, token-like strings and the ids of the
people involved are redacted).

Retrieval is deterministic: same device_type required; score = Jaccard(finding kinds) + CATEGORY_BONUS when the
root-cause category matches (score 0 = not similar); ties -> newest. Top-k <= MAX_CASES, snippets <= BUDGET chars in
total. Every snippet passes `is_safety_relaxing` and `unsafe_prose(restricted=True)` exactly like lessons (unsafe
ones are dropped, they do not take a slot). Never retrieved: an ask that came from a benchmark sample, an ask whose
input hash is a benchmark input (dev or holdout), the same input as the current ask, the current ask itself.
`AO_IOT_CASES=0` disables retrieval.

OPTIONAL semantic term (AO_IOT_CASES_EMBED, see `embed_enabled`): final = structured score + w * cosine(query_text,
case_text) using Ollama embeddings (default qwen3-embedding:0.6b; AO_IOT_CASES_EMBED_MODEL=bge-m3 also works). It only RE-ORDERS cases that already passed the structured gate (same
device_type AND structured score > 0): an embedding can never admit another device type or a case with zero
structural overlap. The term is at most w (cosine clamped to [0, 1]), so with the small default w only cases whose
structured scores differ by < w can swap (typically exact ties, which used to be broken by recency only). Any embedding error (timeout, bad shape, NaN, Ollama down)
silently falls back to the structured order; after a failure embedding is skipped for EMBED_COOLDOWN seconds so asks
do not each wait for the timeout. Case vectors are cached in memory by (model, sha256(text)).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache

import httpx

from . import iotp_senior_llm as hybrid
from .iotp_registry import ROOT
from .learn_lessons import is_safety_relaxing
from .learn_store import ensure_schema

LOG = logging.getLogger(__name__)
MAX_CASES = 2
BUDGET = 1200
MAX_TEXT = 600
CATEGORY_BONUS = 0.25
MAX_ASKS_SCANNED = 300
EMBED_MODEL = "qwen3-embedding:0.6b"  # already served on wisdom1 (iot.py); bge-m3 measured within noise
EMBED_WEIGHT = 0.15
EMBED_TIMEOUT = 6.0
EMBED_COOLDOWN = 60.0
EMBED_CANDIDATES = 24  # at most this many structurally-eligible cases are embedded per ask
EMBED_CACHE_MAX = 2000
EMBED_URL = "http://127.0.0.1:11434"
_EMBED_CACHE: "OrderedDict[tuple[str, str], tuple[float, ...]]" = OrderedDict()
_EMBED_LOCK = threading.Lock()
_embed_down_until = 0.0
BENCH_ROOT = ROOT / "iot" / "bench"
_ANSWER_REF = re.compile(r"iot_ask:([1-9][0-9]{0,17}):answer")
_ASK_REF = re.compile(r"iot_ask:([1-9][0-9]{0,17}):")
_REDACT = (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), re.compile(r"https?://\S+"),
           re.compile(r"(?<![\w-])[A-Za-z0-9_\-]{24,}(?![\w-])"))
FRAME = ("Ví dụ đã xác minh bởi chuyên gia ở các lần hỏi trước (chỉ tham khảo cách diễn giải; "
         "không thay đổi finding, hành động hay quyết định an toàn của báo cáo hiện tại):")


@dataclass(frozen=True)
class Case:
    ask_id: int
    feedback_id: int
    feedback_kind: str  # confirm | correction
    device_type: str
    kinds: frozenset
    category: str
    safety_status: str
    text: str
    created_at: float
    input_sha256: str
    sample: str | None
    question: str = ""


def enabled() -> bool:
    return os.environ.get("AO_IOT_CASES", "1").strip().lower() not in {"0", "false", "off", "no"}


@lru_cache(maxsize=1)
def benchmark_hashes() -> frozenset:
    """sha256 of every benchmark input file (dev ST*, holdout NH*/NV*...): an upload of one is still a benchmark."""
    out = set()
    for path in BENCH_ROOT.glob("*/*/input/**/*"):
        try:
            if path.is_file() and path.stat().st_size <= 8 * 1024 * 1024:
                out.add(hashlib.sha256(path.read_bytes()).hexdigest())
        except OSError:
            continue
    return frozenset(out)


def _redact(text: str, names: set[str]) -> str:
    for rx in _REDACT:
        text = rx.sub("[ẩn]", text)
    for name in sorted((n for n in names if n and len(n) >= 3), key=len, reverse=True):
        text = re.sub(re.escape(name), "[ẩn]", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def _compose(statement: str, plan: list, names: set[str]) -> str:
    steps = [s for s in (_redact(str(x), names) for x in plan[:8]) if s]
    text = _redact(statement, names)
    if steps:
        text += " Kiểm chứng: " + " ".join(steps)
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT - 1].rstrip() + "…"


def _corrected(raw: str) -> tuple[str, list] | None:
    """answer-level correction output is the compact narrative snapshot with the statement replaced."""
    try:
        obj = json.loads(raw)
        statement = obj["root_cause"]["statement"]
        plan = obj.get("verification_plan") or []
        if isinstance(statement, str) and isinstance(plan, list):
            return statement, plan
    except (ValueError, KeyError, TypeError, AttributeError):
        pass
    return (raw, []) if isinstance(raw, str) and raw.strip() and not raw.lstrip().startswith(("{", "[")) else None


def _outcomes(rows: list[dict]) -> tuple[dict, dict]:
    plain: dict[str, set] = {}
    fixes: dict[str, set] = {}
    for row in rows:
        if row["signal"] == "outcome" and row["verified"] and row["label"] in (0, 1) and row["target_ref"]:
            target = fixes if row["target_kind"] == "corrected_output" else plain
            target.setdefault(row["target_ref"], set()).add(row["label"])
    return plain, fixes


def _has_table(db, name: str) -> bool:
    return bool(db.one("SELECT 1 AS x FROM sqlite_master WHERE type='table' AND name=?", (name,)))


def build_cases(db) -> list[Case]:
    """All currently eligible, safety-clean cases, newest first."""
    if not _has_table(db, "iot_asks"):
        return []
    ensure_schema(db)
    rows = db.q("SELECT * FROM learn_feedback WHERE target_ref LIKE 'iot_ask:%' OR target_kind='corrected_output' "
                "ORDER BY id")
    plain, fixes = _outcomes(rows)
    by_ask: dict[int, list[dict]] = {}
    for row in rows:
        match = _ASK_REF.match(row["target_ref"] or "")
        if match and row["signal"] != "outcome":
            by_ask.setdefault(int(match[1]), []).append(row)
    picks: dict[int, tuple[dict, str, list]] = {}
    for ask_id, items in by_ask.items():
        answers = [r for r in items if _ANSWER_REF.fullmatch(r["target_ref"])]
        accepted = [r for r in answers if r["signal"] == "correction" and r["corrected_output"]
                    and r["target_kind"] == "answer" and fixes.get(f"feedback:{r['id']}") == {1}]
        if accepted:
            row = accepted[-1]
            fixed = _corrected(row["corrected_output"])
            if fixed:
                picks[ask_id] = (row, "correction", fixed)
            continue
        ref = f"iot_ask:{ask_id}:answer"
        positive = [r for r in answers if r["signal"] in ("confirm", "rating") and r["label"] == 1]
        if positive and plain.get(ref) == {1} and not any(r["label"] == 0 for r in items):
            picks[ask_id] = (positive[-1], "confirm", None)
    if not picks:
        return []
    ids = sorted(picks, reverse=True)[:MAX_ASKS_SCANNED]
    asks = db.q("SELECT id, operator, device_type, sample, input_sha256, created_at, status, report, question FROM iot_asks "
                f"WHERE id IN ({','.join('?' * len(ids))})", tuple(ids))
    bench = benchmark_hashes()
    cases = []
    for ask in asks:
        row, kind, fixed = picks[ask["id"]]
        if ask["status"] != "done" or ask["sample"] or ask["input_sha256"] in bench or not ask["report"]:
            continue
        try:
            report = json.loads(ask["report"])
            kinds = frozenset(str(e["kind"]) for e in report["evidence"])
            root = report["root_cause"]
            statement, plan = fixed if fixed else (str(root["statement"]), report.get("verification_plan") or [])
            status = str(report["safety_check"]["status"])
            category = str(root["category"])
        except (ValueError, KeyError, TypeError):
            continue
        names = {ask["operator"], row["source_id"]}
        text = _compose(statement, plan, names)
        if not text or is_safety_relaxing(text) or hybrid.unsafe_prose(text, restricted=True):
            continue
        cases.append(Case(ask["id"], row["id"], kind, ask["device_type"], kinds, category, status, text,
                          ask["created_at"], ask["input_sha256"], ask["sample"],
                          _redact(str(ask["question"] or ""), names)[:300]))
    return sorted(cases, key=lambda c: (c.created_at, c.ask_id), reverse=True)


def similarity(case: Case, kinds: set, category: str) -> float:
    union = case.kinds | kinds
    jaccard = len(case.kinds & kinds) / len(union) if union else 1.0
    return jaccard + (CATEGORY_BONUS if case.category == category else 0.0)


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() not in {"0", "false", "off", "no", ""}


def embed_enabled() -> bool:
    """AO_IOT_CASES_EMBED=1 turns the semantic term on (default OFF, see docs/tasks/T_IOT_CASES_EMBED.report.md)."""
    return _flag("AO_IOT_CASES_EMBED", "0")


def embed_weight() -> float:
    try:
        w = float(os.environ.get("AO_IOT_CASES_EMBED_W", EMBED_WEIGHT))
    except ValueError:
        return EMBED_WEIGHT
    return w if math.isfinite(w) and w >= 0 else EMBED_WEIGHT


def embed_model() -> str:
    return os.environ.get("AO_IOT_CASES_EMBED_MODEL", "").strip() or EMBED_MODEL


def reset_embed_state() -> None:
    """Forget cached vectors and the failure cooldown (tests, model change)."""
    global _embed_down_until
    with _EMBED_LOCK:
        _EMBED_CACHE.clear()
        _embed_down_until = 0.0


def ollama_embed(texts: list[str]) -> list[list[float]]:
    """POST /api/embed on the local Ollama; short timeout, no proxies (same style as iot.LocalModel)."""
    url = os.environ.get("AO_IOT_CASES_EMBED_URL", "").strip() or EMBED_URL
    with httpx.Client(timeout=EMBED_TIMEOUT, trust_env=False, follow_redirects=False) as client:
        response = client.post(f"{url.rstrip('/')}/api/embed",
                               json={"model": embed_model(), "input": list(texts), "truncate": True,
                                     "options": {"num_thread": 2}})
        response.raise_for_status()
        return response.json()["embeddings"]


def query_text(question: str, device_type: str, kinds) -> str:
    return f"{question.strip()}\nThiết bị: {device_type}\nFinding: {', '.join(sorted(kinds))}"


def case_text(case: Case) -> str:
    return (f"{case.question}\nThiết bị: {case.device_type}\nFinding: {', '.join(sorted(case.kinds))}\n"
            f"{case.text}")


def _unit(vector) -> tuple[float, ...]:
    if not isinstance(vector, (list, tuple)) or not vector:
        raise ValueError("embedding rỗng")
    values = [float(x) for x in vector]
    norm = math.sqrt(sum(x * x for x in values))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("embedding không hợp lệ")
    return tuple(x / norm for x in values)


def _vectors(texts: list[str], embed, model: str) -> list[tuple[float, ...]]:
    """Unit vectors for `texts`; only texts missing from the cache go to `embed` (one call). Raises on any problem."""
    keys = [(model, hashlib.sha256(t.encode("utf-8")).hexdigest()) for t in texts]
    with _EMBED_LOCK:
        have = {k: _EMBED_CACHE[k] for k in keys if k in _EMBED_CACHE}
    missing = list(dict.fromkeys(k for k in keys if k not in have))
    if missing:
        by_key = dict(zip(keys, texts))
        raw = embed([by_key[k] for k in missing])
        if not isinstance(raw, (list, tuple)) or len(raw) != len(missing):
            raise ValueError("số embedding không khớp")
        fresh = [_unit(v) for v in raw]
        if len({len(v) for v in fresh}) != 1:
            raise ValueError("embedding khác chiều")
        have.update(zip(missing, fresh))
        with _EMBED_LOCK:
            for k, v in zip(missing, fresh):
                _EMBED_CACHE[k] = v
                _EMBED_CACHE.move_to_end(k)
            while len(_EMBED_CACHE) > EMBED_CACHE_MAX:
                _EMBED_CACHE.popitem(last=False)
    out = [have[k] for k in keys]
    if len({len(v) for v in out}) != 1:
        raise ValueError("embedding khác chiều")
    return out


def _semantic(question: str, device_type: str, kinds: set, cases: list[Case], embed, model: str) -> list[float] | None:
    """cosine(query, case) in [0, 1] per case, or None when the embedding path is unavailable (fallback)."""
    global _embed_down_until
    if time.monotonic() < _embed_down_until:
        return None
    try:
        vectors = _vectors([query_text(question, device_type, kinds), *(case_text(c) for c in cases)], embed, model)
    except Exception as exc:  # noqa: BLE001 - never break /api/iot/ask because of an embedding problem
        _embed_down_until = time.monotonic() + EMBED_COOLDOWN
        LOG.warning("IoT case embedding unavailable, using structured score only: %s", type(exc).__name__)
        return None
    query, *rest = vectors
    return [min(1.0, max(0.0, sum(a * b for a, b in zip(query, v)))) for v in rest]


def retrieve(db, *, device_type: str, kinds, category: str, exclude_sha: str | None = None,
             exclude_ask_id: int | None = None, k: int = MAX_CASES, budget: int = BUDGET,
             question: str = "", embed=None, model: str | None = None) -> list[Case]:
    if not enabled() or not device_type:
        return []
    kinds = {str(x) for x in kinds}
    ranked = []
    for case in build_cases(db):
        if (case.device_type != device_type or case.ask_id == exclude_ask_id
                or (exclude_sha and case.input_sha256 == exclude_sha)):
            continue
        score = similarity(case, kinds, category)
        if score > 0:
            ranked.append((score, case.created_at, case.ask_id, case))
    ranked.sort(key=lambda t: t[:3], reverse=True)
    if ranked and embed_enabled():
        w = embed_weight()
        pool = ranked[:EMBED_CANDIDATES]
        sims = _semantic(question or "", device_type, kinds, [t[3] for t in pool],
                         embed or ollama_embed, model or embed_model()) if w > 0 else None
        if sims is not None:
            ranked = sorted(((t[0] + w * s, t[1], t[2], t[3]) for t, s in zip(pool, sims)),
                            key=lambda t: t[:3], reverse=True)
    out, used = [], 0
    for *_, case in ranked:
        if len(out) >= k:
            break
        if used + len(case.text) <= budget:
            out.append(case)
            used += len(case.text)
    return out


def prompt_block(cases: list[Case]) -> str:
    if not cases:
        return ""
    lines = [f"- Ví dụ {i} (finding: {', '.join(sorted(c.kinds)) or 'không có'}; nguyên nhân gốc: {c.category}): "
             f"{c.text}" for i, c in enumerate(cases, 1)]
    return "\n" + FRAME + "\n" + "\n".join(lines)
