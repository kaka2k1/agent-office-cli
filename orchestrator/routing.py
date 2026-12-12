"""Agent routing strategies for the coordinator (env AO_ROUTER, default keyword).

* keyword  - the existing weighted keyword scoring (core.keyword_route). Default until measured.
* llm      - one Ollama /api/chat call at temperature 0 with a JSON schema whose `agent` is an enum of the candidate
             agent ids (+ a short `reason`). Any failure (transport, bad JSON, id outside the enum) -> keyword.
* hybrid   - keyword when the best score beats the runner-up by >= margin (AO_ROUTER_MARGIN, default 2 = one title
             hit); otherwise (ambiguous or no evidence) the LLM; LLM failure -> keyword.
* openjev  - local System One classification of the task, with llm routing on failure or low confidence.
* minilm   - distilled MiniLM student (loopback CPU service, router_distill/serve.py, AO_ROUTER_MINILM_URL); used when
             its calibrated top probability >= AO_ROUTER_MINILM_MIN_CONF (default 0.8), otherwise (or on any failure)
             llm routing with AO_ROUTER_MODEL (Qwen4 in production). 09/12 user decision.

The explicit-domain rule stays in core and never reaches this module. This module never imports core (core imports
it); the keyword result is passed in. Candidate agents: AO_ROUTER_AGENTS (comma list or `all`); default = every
profile except `uav`. Agents with `explicit_only` require an explicit selection regardless of the candidate list.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import Lock

import httpx

from .ollama_client import open_model

EMBED_STRATEGIES = ("embed", "fewshot", "embed_llm", "vote")   # 03/12, see route_embed.py
STRATEGIES = ("keyword", "llm", "hybrid", "openjev", "minilm") + EMBED_STRATEGIES
DEFAULT_MARGIN = 2
DEFAULT_EXCLUDED = ("uav",)
_OPENJEV_GPU_LOCK = Lock()


class OpenJevGpuBusy(ValueError):
    """A sleeping OpenJev cannot safely attempt to load on these GPUs."""

# One-line job descriptions shown to the router model (profile `role` is used when an id is missing here).
ROUTE_HINTS = {
    "iot": "cảm biến, thiết bị IoT, PLC, MQTT/Modbus/OCPP, trạm sạc EV, telemetry, firmware thiết bị, bơm/HVAC/khoá thông minh",
    "software": "thiết kế phần mềm: yêu cầu, kiến trúc, luồng dữ liệu, tiêu chí nghiệm thu, kế hoạch phát hành (không phải viết mã cụ thể)",
    "learning": "tài liệu học tập: giáo án, bài giảng, bài tập, đề ôn, lộ trình học cho người học",
    "coder": "viết hoặc sửa mã nguồn: hàm, script, test, sửa lỗi, refactor",
    "researcher": "tra cứu, so sánh, tổng hợp thông tin, báo cáo nghiên cứu (việc không thuộc các mảng chuyên biệt khác)",
    "dynamic": "việc không thuộc mảng nào ở trên (marketing, pháp lý, tài chính, vận hành, ...): agent chính tạo agent con chuyên gia",
    "uav": "nhiệm vụ bay mô phỏng máy bay không người lái / PX4 SITL",
}

ROUTE_SCHEMA_KEYS = ("reason", "agent")


@dataclass
class RouteDecision:
    agent: str
    reason: str
    router: str = "keyword"          # strategy requested
    via: str = "keyword"             # what actually decided: domain | keyword | llm | keyword_fallback
    scores: dict = field(default_factory=dict)
    llm: dict | None = None          # {model, latency_s, eval_count, prompt_eval_count, error?}

    def event_data(self) -> dict:
        data = {"agent": self.agent, "reason": self.reason, "router": self.router, "via": self.via}
        if self.scores:
            data["scores"] = self.scores
        if self.llm:
            data["llm"] = self.llm
        return data


def configured_router() -> str:
    value = os.environ.get("AO_ROUTER", "keyword").strip().lower()
    return value if value in STRATEGIES else "keyword"


def configured_margin() -> int:
    try:
        return max(0, int(os.environ.get("AO_ROUTER_MARGIN", DEFAULT_MARGIN)))
    except ValueError:
        return DEFAULT_MARGIN


def router_model() -> str:
    return os.environ.get("AO_ROUTER_MODEL") or os.environ.get("AO_SPECIALIST_MODEL", "qwen3:4b")


def candidate_agents(profiles: dict[str, dict], spec: str | None = None) -> list[str]:
    profiles = {aid: profile for aid, profile in profiles.items() if not profile.get("explicit_only")}
    spec = os.environ.get("AO_ROUTER_AGENTS", "") if spec is None else spec
    spec = spec.strip()
    if spec.lower() == "all":
        return list(profiles)
    if spec:
        chosen = [a.strip() for a in spec.split(",") if a.strip() in profiles]
        if chosen:
            return chosen
    chosen = [a for a in profiles if a not in DEFAULT_EXCLUDED]
    return chosen or list(profiles)


def keyword_confident(scores: dict, margin: int) -> bool:
    """True when the best keyword score beats the runner-up (0 when absent) by at least `margin`."""
    ranked = sorted(scores.values(), reverse=True)
    if not ranked:
        return False
    runner_up = ranked[1] if len(ranked) > 1 else 0
    return ranked[0] - runner_up >= margin


def route_schema(agents: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {"reason": {"type": "string"}, "agent": {"type": "string", "enum": list(agents)}},
        "required": list(ROUTE_SCHEMA_KEYS),
        "additionalProperties": False,
    }


def build_messages(profiles: dict[str, dict], agents: list[str], title: str, source_answer: str,
                   model_name: str, extra: str = "") -> list[dict]:
    lines = [f"- {a}: {ROUTE_HINTS.get(a) or (profiles.get(a) or {}).get('role', a)}" for a in agents]
    system = (
        "Bạn là điều phối viên của một văn phòng agent. Chọn ĐÚNG MỘT agent phù hợp nhất để làm task.\n"
        "Agent:\n" + "\n".join(lines) + "\n"
        "Chọn theo việc chính phải làm và sản phẩm đầu ra, không chọn theo từ khoá phụ trong tiêu đề. "
        "Tiêu đề có thể viết không dấu hoặc rất ngắn. "
        "Trả JSON: reason (một câu ngắn, dưới 25 từ) rồi agent (một trong các id ở trên)."
    )
    user = f"Tiêu đề task: {title}"
    if (source_answer or "").strip():
        user += f"\nBản nháp đính kèm (rút gọn): {source_answer.strip()[:600]}"
    if extra:
        user += "\n" + extra
    if model_name.lower().startswith("qwen3"):
        user += "\n/no_think"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def llm_route(profiles: dict[str, dict], agents: list[str], title: str, source_answer: str = "",
              model_name: str | None = None, timeout: float = 90, extra: str = "") -> tuple[str, str, dict]:
    """(agent, reason, meta). Raises ValueError/OSError-like on any failure; callers fall back to keyword."""
    model_name = model_name or router_model()
    messages = build_messages(profiles, agents, title, source_answer, model_name, extra)
    t0 = time.monotonic()
    with open_model(timeout=timeout) as model:
        response = model.call(
            "/api/chat", model=model_name, stream=False, think=False, format=route_schema(agents),
            options={"temperature": 0, "num_ctx": 4096, "num_predict": 200,
                     "num_thread": int(os.environ.get("AO_SPECIALIST_THREADS", "2"))},
            messages=messages)
    meta = {"model": model_name, "latency_s": round(time.monotonic() - t0, 3),
            "eval_count": response.get("eval_count"), "prompt_eval_count": response.get("prompt_eval_count")}
    if response.get("done_reason") == "length":
        raise ValueError("phân loại bị cắt vì vượt giới hạn độ dài")
    try:
        parsed = json.loads(response["message"]["content"])
        agent, reason = parsed["agent"], str(parsed.get("reason", "")).strip()
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError(f"sai định dạng phân loại: {type(exc).__name__}") from exc
    if agent not in agents:
        raise ValueError(f"agent ngoài danh sách: {agent!r}")
    return agent, reason, meta


def decide(strategy: str, profiles: dict[str, dict], title: str, source_answer: str,
           keyword: tuple[str, str, dict], margin: int | None = None, agents: list[str] | None = None,
           model_name: str | None = None, llm=None, *, fallback_title: str = "") -> RouteDecision:
    """Apply `strategy` given the keyword result (agent, reason, scores). Never raises: LLM failure -> keyword.
    `llm` replaces llm_route (same signature); the eval CLI uses it to memoise LLM calls across routers."""
    kw_agent, kw_reason, scores = keyword
    base = RouteDecision(kw_agent, kw_reason, router=strategy, via="keyword", scores=dict(scores))
    if strategy == "openjev":
        candidates = agents or candidate_agents(profiles)
        try:
            return openjev_route(profiles, candidates, title, base.scores)
        except (OSError, httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            fallback = decide("llm", profiles, fallback_title or title, source_answer, keyword, agents=candidates,
                              model_name=model_name, llm=llm)
            fallback.router = strategy
            fallback.llm = {**(fallback.llm or {}), "openjev_error": type(exc).__name__}
            fallback.reason = f"OpenJev không chọn được agent ({type(exc).__name__}); {fallback.reason}"
            return fallback
    if strategy == "minilm":
        candidates = agents or candidate_agents(profiles)
        try:
            decision = minilm_route(candidates, title, base.scores)
        except (OSError, httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            decision, note = None, f"MiniLM lỗi ({type(exc).__name__})"
            meta = {"minilm_error": type(exc).__name__}
        else:
            if decision.llm["confidence"] >= minilm_min_conf():
                return decision
            note = f"MiniLM chưa đủ tự tin ({decision.agent} {decision.llm['confidence']:.2f} < {minilm_min_conf():.2f})"
            meta = {"minilm": decision.llm}
        fallback = decide("llm", profiles, fallback_title or title, source_answer, keyword, agents=candidates,
                          model_name=model_name, llm=llm)
        fallback.router = strategy
        fallback.llm = {**(fallback.llm or {}), **meta}
        fallback.reason = f"{note}; {fallback.reason}"
        return fallback
    if strategy in EMBED_STRATEGIES:
        return _decide_embed(strategy, profiles, title, source_answer, base, agents or candidate_agents(profiles),
                             model_name, llm)
    if strategy not in ("llm", "hybrid"):
        base.router = "keyword"
        return base
    margin = configured_margin() if margin is None else margin
    if strategy == "hybrid" and keyword_confident(scores, margin):
        base.reason = f"hybrid: từ khoá đủ chắc (margin>={margin}); {kw_reason}"
        return base
    agents = agents or candidate_agents(profiles)
    try:
        agent, reason, meta = (llm or llm_route)(profiles, agents, title, source_answer, model_name)
    except Exception as exc:  # transport, JSON, enum: keyword stays the safety net
        base.via = "keyword_fallback"
        base.llm = {"error": f"{type(exc).__name__}: {exc}"[:200]}
        base.reason = f"{strategy}: LLM lỗi nên dùng từ khoá; {kw_reason}"
        return base
    why = f"{strategy}: LLM chọn {agent}" + (f" ({reason})" if reason else "")
    if strategy == "hybrid":
        why += f"; từ khoá không đủ chắc (margin<{margin})"
    return RouteDecision(agent, why, router=strategy, via="llm", scores=dict(scores), llm=meta)


def _check_openjev_gpu(client: httpx.Client, min_free_mib: int) -> None:
    props = client.get("http://127.0.0.1:21470/props", timeout=2)
    props.raise_for_status()
    sleeping = props.json()["is_sleeping"]
    if sleeping is False:
        return
    if sleeping is not True:
        raise ValueError("OpenJev thiếu trạng thái ngủ hợp lệ")
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=2,
        )
    except subprocess.SubprocessError as exc:
        raise ValueError("không đọc được VRAM") from exc
    free_mib = [int(line) for line in result.stdout.splitlines() if line.strip()]
    if not free_mib:
        raise ValueError("không tìm thấy GPU để kiểm tra VRAM")
    if min(free_mib) < min_free_mib:
        raise OpenJevGpuBusy("GPU thiếu VRAM để nạp OpenJev")


def openjev_route(profiles: dict[str, dict], agents: list[str], title: str, scores: dict) -> RouteDecision:
    """Classify the task description using the loopback System One endpoint."""
    if not agents:
        raise ValueError("không có agent phù hợp")
    options = {a: ROUTE_HINTS.get(a) or str(profiles[a].get("role") or a) for a in agents}
    choice = {"type": "choice", "criteria": options,
              "instructions": "Chọn agent theo mục tiêu chính và sản phẩm người dùng yêu cầu."}
    timeout = float(os.environ.get("AO_OPENJEV_TIMEOUT", "25"))
    min_free_mib = int(os.environ.get("AO_OPENJEV_GPU_MIN_FREE_MIB", "0"))
    start = time.monotonic()
    # Serialize the capacity check and wake within this app process.
    with (_OPENJEV_GPU_LOCK if min_free_mib > 0 else nullcontext()), httpx.Client(
        timeout=httpx.Timeout(timeout, connect=2), trust_env=False,
    ) as client:
        if min_free_mib > 0:
            _check_openjev_gpu(client, min_free_mib)
        response = client.post("http://127.0.0.1:21470/v1/systemone",
                               json={"state": title[:2000], "questions": {"route": choice}})
        response.raise_for_status()
        result = response.json()
    answer = result["answers"]["route"]
    agent, confidence = answer["choice"], float(answer["confidence"])
    if agent not in options or not 0.55 <= confidence <= 1:
        raise ValueError("agent ngoài danh sách hoặc độ tin cậy thấp")
    return RouteDecision(agent, f"OpenJev chọn {agent}", router="openjev", via="openjev", scores=scores,
                         llm={"model": result.get("model") or "OpenJev", "confidence": confidence,
                              "latency_s": round(time.monotonic() - start, 3)})


def minilm_min_conf() -> float:
    try:
        return min(1.0, max(0.0, float(os.environ.get("AO_ROUTER_MINILM_MIN_CONF", "0.8"))))
    except ValueError:
        return 0.8


def minilm_route(agents: list[str], title: str, scores: dict) -> RouteDecision:
    """Ask the loopback MiniLM service; probabilities are renormalised over the candidate agents."""
    if not agents:
        raise ValueError("không có agent phù hợp")
    url = os.environ.get("AO_ROUTER_MINILM_URL", "http://127.0.0.1:21472").rstrip("/")
    timeout = float(os.environ.get("AO_ROUTER_MINILM_TIMEOUT", "5"))
    start = time.monotonic()
    with httpx.Client(timeout=httpx.Timeout(timeout, connect=1), trust_env=False) as client:
        response = client.post(f"{url}/route", json={"text": title[:2000]})
        response.raise_for_status()
        result = response.json()
    raw = {a: float(result["probs"].get(a, 0.0)) for a in agents}
    total = sum(raw.values())
    if not total > 0:
        raise ValueError("MiniLM không có xác suất cho các agent ứng viên")
    probs = {a: v / total for a, v in raw.items()}
    agent = max(probs, key=probs.get)
    return RouteDecision(agent, f"MiniLM chọn {agent} (tin cậy {probs[agent]:.2f})", router="minilm", via="minilm",
                         scores=scores, llm={"model": result.get("model") or "MiniLM", "confidence": round(probs[agent], 4),
                                             "latency_s": round(time.monotonic() - start, 3)})


def embed_margin() -> float:
    try:
        return float(os.environ.get("AO_ROUTER_EMBED_MARGIN", "0.04"))
    except ValueError:
        return 0.04


def _decide_embed(strategy, profiles, title, source_answer, base: RouteDecision, agents, model_name, llm):
    """embed | fewshot | embed_llm | vote. Failure chain: LLM -> embedding -> keyword."""
    from . import route_embed
    hints = {a: ROUTE_HINTS.get(a) or (profiles.get(a) or {}).get("role", a) for a in agents}
    try:
        e_agent, margin, ranked, neigh = route_embed.embed_route(title, agents, hints)
    except Exception as exc:  # noqa: BLE001 - embedding server down: keyword
        base.via = "keyword_fallback"
        base.llm = {"error": f"embed {type(exc).__name__}: {exc}"[:200]}
        base.reason = f"{strategy}: embedding lỗi nên dùng từ khoá; {base.reason}"
        return base
    emb = {"embed_margin": round(margin, 4), "embed_top": [(a, round(s, 4)) for a, s in ranked[:3]]}
    if strategy == "embed" or (strategy == "embed_llm" and margin >= embed_margin()):
        return RouteDecision(e_agent, f"{strategy}: embedding chọn {e_agent} (margin {margin:.3f})", router=strategy,
                             via="embed", scores=dict(base.scores), llm=emb)
    extra = route_embed.fewshot_block(neigh) if strategy in ("fewshot", "embed_llm") else ""
    try:
        call = llm or llm_route
        agent, reason, meta = call(profiles, agents, title, source_answer, model_name, extra=extra) if extra else \
            call(profiles, agents, title, source_answer, model_name)
    except Exception as exc:  # noqa: BLE001
        return RouteDecision(e_agent, f"{strategy}: LLM lỗi nên dùng embedding ({e_agent})", router=strategy,
                             via="embed_fallback", scores=dict(base.scores), llm={**emb, "error": str(exc)[:200]})
    if strategy == "vote":
        votes = [base.agent, e_agent, agent]
        top = max(set(votes), key=votes.count)
        agent = top if votes.count(top) >= 2 else agent
        reason = f"phiếu từ khoá={base.agent}, embedding={e_agent}, LLM={votes[2]}"
    return RouteDecision(agent, f"{strategy}: {reason}", router=strategy, via="llm", scores=dict(base.scores),
                         llm={**meta, **emb})
