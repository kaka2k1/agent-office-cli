"""Small Ollama-compatible server for the promoted RL policy (transformers + peft, 4-bit), bound to 127.0.0.1.

  POST /api/chat  with model == SERVED_NAME ("iot-diag-rl")  -> the ACTIVE policy from learn_gate's pointer file
                  (data/learn_active_policy.json). No active policy (never promoted / rolled back) -> the request
                  is forwarded to the upstream Ollama with model = FALLBACK ("qwen3:4b", the same base model).
  anything else   -> forwarded unchanged to the upstream Ollama (embeddings, other models, /api/tags...).
The pointer is re-read on every request (mtime), so promote/rollback through the API takes effect without restart.
Chosen over GGUF conversion because it needs no llama.cpp build, serves the exact adapter that passed the gate
(sha256 re-checked on load) and rollback = pointer change. Cost: a second copy of the base weights (~3 GB VRAM).
Thinking is disabled. Hybrid narrative prompts are decoded with the JSON skeleton fixed by code
(rl_policy.skeleton_narrative), so the output always matches NARRATIVE_SCHEMA; other prompts are validated by the caller.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

SERVED_NAME = os.environ.get("AO_RL_MODEL_NAME", "iot-diag-rl")
HYBRID_NAME = "iot-senior-rl"
FALLBACK = os.environ.get("AO_RL_FALLBACK_MODEL", "qwen3:4b")


class PolicyHolder:
    def __init__(self, pointer: Path, loader=None, kind: str = "diagnosis"):
        self.pointer = pointer
        self.loader = loader or _hf_loader
        self.lock = threading.Lock()
        self.mtime = None
        self.active: dict | None = None
        self.model = None    # (model, tok, generate_fn)
        self.kind = kind

    def current(self) -> dict | None:
        try:
            m = self.pointer.stat().st_mtime
        except OSError:
            self.active, self.mtime, self.model = None, None, None
            return None
        if m != self.mtime:
            data = json.loads(self.pointer.read_text(encoding="utf-8"))
            if data.get("policy_kind", "diagnosis") != self.kind:
                raise RuntimeError("con trỏ không dành cho policy này")
            if data.get("policy_id") is None:
                self.active, self.model = None, None
            elif not self.active or data["policy_id"] != self.active.get("policy_id"):
                from .learn_gate import _dir_sha256
                if _dir_sha256(Path(data["adapter_path"])) != data.get("adapter_sha256"):
                    raise RuntimeError("adapter sha256 không khớp con trỏ policy")
                self.model = self.loader(data, self.model)
                self.active = data
            self.mtime = m
        return self.active

    def chat(self, messages: list[dict], options: dict) -> str:
        with self.lock:
            fn = self.model[2]
            return fn(messages, options)


def _hf_loader(data: dict, previous):
    """Load base (4-bit) once, then (re)load the adapter of the active policy."""
    from .rl_episodes import RESPONSE_PREFIX
    from .rl_policy import generate, load_policy
    hybrid = data.get("policy_kind") == "senior_hybrid"
    if previous is not None:
        model, tok, _ = previous
        name = f"p{data['policy_id']}"
        if name not in model.peft_config:
            model.load_adapter(data["adapter_path"], adapter_name=name)
        model.set_adapter(name)
    else:
        model, tok = load_policy(data["base_model"], data["adapter_path"], four_bit=True, trainable=False)

    def fn(messages, options):
        cap = int(options.get("num_predict", 512))
        if hybrid:
            from .iotp_senior_llm import NUM_PREDICT_REPORT, narrative_action_ids
            from .rl_policy import skeleton_narrative
            ids = narrative_action_ids(messages)
            if ids is not None:
                return skeleton_narrative(model, tok, messages, ids, float(options.get("temperature", 0.0)))
            cap = min(NUM_PREDICT_REPORT, max(1, cap))
        return generate(model, tok, [messages], n=1, temperature=float(options.get("temperature", 0.0)),
                        max_new_tokens=cap, batch_size=1, prefix="" if hybrid else RESPONSE_PREFIX)[0][0]
    return model, tok, fn


def create_app(upstream: str, pointer: Path, holder: PolicyHolder | None = None,
               client: httpx.Client | None = None, *, policy_kind: str = "diagnosis") -> FastAPI:
    app = FastAPI(title="rl_serve")
    hybrid = policy_kind == "senior_hybrid"
    served = HYBRID_NAME if hybrid else SERVED_NAME
    holder = holder or PolicyHolder(pointer, kind=policy_kind)
    client = client or httpx.Client(base_url=upstream, timeout=600, trust_env=False)

    def forward(method: str, path: str, body: bytes, headers: dict) -> Response:
        r = client.request(method, path, content=body,
                           headers={k: v for k, v in headers.items() if k.lower() in ("content-type", "accept")})
        return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))

    def chat_response(data, stream=False, status_code=200):
        if stream and status_code == 200:
            return Response(json.dumps(data, ensure_ascii=False) + "\n", media_type="application/x-ndjson")
        return JSONResponse(data, status_code=status_code)

    @app.post("/api/chat")
    async def chat(request: Request):
        raw = await request.body()
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            return JSONResponse({"error": "invalid json"}, status_code=400)
        if body.get("model") != served:
            return forward("POST", "/api/chat", raw, dict(request.headers))
        stream = body.get("stream", True)
        if stream and not hybrid:
            return JSONResponse({"error": "stream=true không hỗ trợ, dùng stream=false"}, status_code=400)
        active = holder.current()
        if active is None:
            fwd = dict(body, model=FALLBACK, stream=False)
            resp = forward("POST", "/api/chat", json.dumps(fwd).encode(), {"content-type": "application/json"})
            try:
                data = json.loads(resp.body)
                data["model"] = served
                data["ao_policy"] = {"policy_id": None, "served_by": f"upstream:{FALLBACK}"}
                return chat_response(data, stream, resp.status_code)
            except ValueError:
                return resp
        t0 = time.time()
        text = holder.chat(body.get("messages") or [], body.get("options") or {})
        return chat_response({"model": served, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             "message": {"role": "assistant", "content": text}, "done": True,
                             "done_reason": "stop", "total_duration": int((time.time() - t0) * 1e9),
                             "ao_policy": {"policy_id": active["policy_id"],
                                           "adapter_sha256": active.get("adapter_sha256")}}, stream)

    @app.get("/api/tags")
    def tags():
        r = client.get("/api/tags")
        data = r.json() if r.status_code == 200 else {"models": []}
        a = holder.current()
        data.setdefault("models", []).append({"name": served, "model": served,
                                              "details": {"policy_id": a["policy_id"] if a else None}})
        return data

    @app.get("/healthz")
    def health():
        a = holder.current()
        return {"ok": True, "active_policy": a["policy_id"] if a else None, "served_name": served,
                "fallback": FALLBACK, "upstream": upstream}

    @app.api_route("/{path:path}", methods=["GET", "POST", "DELETE", "HEAD"])
    async def proxy(path: str, request: Request):
        return forward(request.method, "/" + path, await request.body(), dict(request.headers))

    return app


def main(argv: list[str] | None = None) -> int:
    import argparse
    import uvicorn
    from .learn_gate import policy_pointer_file
    ap = argparse.ArgumentParser(description="Server tương thích Ollama cho policy RL đã promote")
    ap.add_argument("--port", type=int)
    ap.add_argument("--upstream", default="http://127.0.0.1:11434")
    ap.add_argument("--pointer", help="mặc định: data/learn_active_policy.json cạnh DB (AO_DB)")
    ap.add_argument("--policy", help="(bỏ qua, giữ tương thích start.sh)")
    ap.add_argument("--kind", choices=["diagnosis", "senior_hybrid"], default="diagnosis")
    a = ap.parse_args(argv)
    pointer = Path(a.pointer) if a.pointer else policy_pointer_file(kind=a.kind)
    port = a.port or (11436 if a.kind == "senior_hybrid" else 11435)
    uvicorn.run(create_app(a.upstream, pointer, policy_kind=a.kind), host="127.0.0.1", port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
