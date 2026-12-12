"""Minimal Ollama-compatible chat server backed by a HuggingFace model (+ optional LoRA adapter).

Why: the IoT tool agent (orchestrator/iot_agent.py) talks to Ollama's POST /api/chat. On the server Ollama can no longer
load safetensors / LoRA adapters, so this process serves `AutoModelForCausalLM` (+ `PeftModel`, merged) behind the same
subset of the API. Point the agent at it with AO_OLLAMA_URL=http://127.0.0.1:<port>.

    python -m orchestrator.iot_sft_serve --base Qwen/Qwen3-4B-Instruct-2507 [--adapter DIR] [--name NAME]
        --host 127.0.0.1 --port 21500 [--device cuda:0] [--dtype bf16]

Endpoints: GET /api/tags, GET /api/version, POST /api/chat (stream=false only). One generation at a time (lock).
Stdlib only for the HTTP layer; torch/transformers/peft are imported lazily in HFGenerator, so the pure parts (message
normalisation, tool-call parsing, response building, request validation, HTTP handler) are importable and testable
without them.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

VERSION = "0.0.1-iot-sft-serve"
ROLES = ("system", "user", "assistant", "tool")
DEFAULT_NUM_PREDICT = 3072          # used when the client sends none (or Ollama's -1/-2 "unbounded")
MAX_NUM_PREDICT = 8192
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_PROMPT_TOKENS = 32768

_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


class RequestError(Exception):
    """Invalid request; carries the HTTP status to answer with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class ToolCallParseError(ValueError):
    """The model emitted a <tool_call> block that is not valid JSON of the expected shape."""


# --------------------------------------------------------------------------- pure helpers
def _coerce_arguments(arguments: Any) -> dict:
    """Tool-call arguments as a dict (Ollama returns dicts, OpenAI clients send JSON strings)."""
    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(f"arguments không phải JSON: {exc}") from exc
    if not isinstance(arguments, dict):
        raise ValueError("arguments phải là object JSON")
    return arguments


def normalize_messages(messages: list[dict]) -> list[dict]:
    """Keep role/content/tool_calls only; content -> str; tool_call arguments -> dict. Raises RequestError(400)."""
    out: list[dict] = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise RequestError(400, f"messages[{i}] phải là object")
        role = m.get("role")
        if role not in ROLES:
            raise RequestError(400, f"messages[{i}].role không hợp lệ: {role!r}")
        content = m.get("content")
        item: dict = {"role": role, "content": "" if content is None else str(content)}
        calls = m.get("tool_calls")
        if calls:
            if role != "assistant" or not isinstance(calls, list):
                raise RequestError(400, f"messages[{i}].tool_calls chỉ hợp lệ cho assistant (dạng list)")
            norm = []
            for j, tc in enumerate(calls):
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
                    raise RequestError(400, f"messages[{i}].tool_calls[{j}].function.name thiếu")
                try:
                    args = _coerce_arguments(fn.get("arguments"))
                except ValueError as exc:
                    raise RequestError(400, f"messages[{i}].tool_calls[{j}]: {exc}") from exc
                norm.append({"type": "function", "function": {"name": fn["name"], "arguments": args}})
            item["tool_calls"] = norm
        out.append(item)
    return out


def validate_request(body: Any, served_names: set[str]) -> dict:
    """Validate an /api/chat body. Returns {model, messages, tools, options}. Raises RequestError."""
    if not isinstance(body, dict):
        raise RequestError(400, "body phải là object JSON")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise RequestError(400, "thiếu trường model")
    if model not in served_names:
        raise RequestError(404, f"model {model!r} not found")
    if body.get("stream"):
        raise RequestError(400, "stream=true chưa được hỗ trợ (chỉ stream=false)")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError(400, "messages phải là list không rỗng")
    tools = body.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
            raise RequestError(400, "tools phải là list các object")
    options = body.get("options")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise RequestError(400, "options phải là object")
    return {"model": model, "messages": normalize_messages(messages), "tools": tools or None,
            "options": parse_options(options)}


def _num(options: dict, key: str, kind: type, default: Any) -> Any:
    value = options.get(key)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestError(400, f"options.{key} phải là số")
    return kind(value)


def parse_options(options: dict) -> dict:
    """temperature (default 0.8 like Ollama), top_p, seed, num_predict -> max_new_tokens, num_ctx (informational)."""
    temperature = _num(options, "temperature", float, 0.8)
    top_p = _num(options, "top_p", float, 0.9)
    seed = _num(options, "seed", int, None)
    num_predict = _num(options, "num_predict", int, DEFAULT_NUM_PREDICT)
    if num_predict <= 0:                       # Ollama: -1 infinite, -2 fill context
        num_predict = DEFAULT_NUM_PREDICT
    return {"temperature": temperature, "top_p": min(max(top_p, 0.0), 1.0), "seed": seed,
            "max_new_tokens": min(num_predict, MAX_NUM_PREDICT), "num_ctx": _num(options, "num_ctx", int, None)}


def parse_model_output(text: str) -> tuple[str, list[dict]]:
    """Split Qwen3 output into (content, tool_calls). Raises ToolCallParseError on a malformed/unterminated block."""
    text = _THINK_RE.sub("", text)
    if "</think>" in text:                     # template opened <think> in the prompt; only the closing tag is generated
        text = text.split("</think>", 1)[1]
    calls: list[dict] = []
    for raw in _TOOL_CALL_RE.findall(text):
        try:
            obj = json.loads(raw.strip())
        except json.JSONDecodeError as exc:
            raise ToolCallParseError(f"tool_call không phải JSON hợp lệ: {exc}") from exc
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"]:
            raise ToolCallParseError("tool_call thiếu 'name'")
        try:
            args = _coerce_arguments(obj.get("arguments", obj.get("parameters")))
        except ValueError as exc:
            raise ToolCallParseError(f"tool_call: {exc}") from exc
        calls.append({"function": {"name": obj["name"], "arguments": args}})
    rest = _TOOL_CALL_RE.sub("", text)
    if "<tool_call>" in rest:                  # opened but never closed: generation was cut inside a call
        raise ToolCallParseError("tool_call bị cắt giữa chừng (chưa có </tool_call>)")
    return rest.strip(), calls


def build_response(model: str, content: str, tool_calls: list[dict], done_reason: str, prompt_tokens: int,
                   completion_tokens: int, total_ns: int) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"model": model, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "message": message, "done": True, "done_reason": done_reason if done_reason in ("stop", "length") else "stop",
            "total_duration": int(total_ns), "prompt_eval_count": int(prompt_tokens), "eval_count": int(completion_tokens)}


def tags_payload(name: str) -> dict:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"models": [{"name": name, "model": name, "modified_at": now, "size": 0,
                        "digest": "0" * 64, "details": {"format": "safetensors", "family": "qwen3"}}]}


def served_names(name: str) -> set[str]:
    return {name, name + ":latest"} if ":" not in name else {name}


# --------------------------------------------------------------------------- generation
class GenResult:
    __slots__ = ("text", "prompt_tokens", "completion_tokens", "done_reason")

    def __init__(self, text: str, prompt_tokens: int, completion_tokens: int, done_reason: str):
        self.text, self.prompt_tokens, self.completion_tokens, self.done_reason = (
            text, prompt_tokens, completion_tokens, done_reason)


class HFGenerator:
    """HuggingFace model (+ merged LoRA). Not thread-safe; the HTTP layer serialises calls."""

    def __init__(self, base: str, adapter: str | None, device: str, dtype: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch_dtype)
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
            model = model.merge_and_unload()
        self.model = model.to(device).eval()
        self.device = device
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
        if self.tokenizer.eos_token_id is not None:
            eos_ids.add(self.tokenizer.eos_token_id)
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        self.eos_ids = eos_ids

    def render(self, messages: list[dict], tools: list[dict] | None) -> str:
        return self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False)

    def generate(self, messages: list[dict], tools: list[dict] | None, options: dict) -> GenResult:
        torch = self.torch
        prompt = self.render(messages, tools)
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        n_prompt = int(enc["input_ids"].shape[1])
        if n_prompt > MAX_PROMPT_TOKENS:
            raise RequestError(400, f"prompt quá dài: {n_prompt} token (tối đa {MAX_PROMPT_TOKENS})")
        temperature = options["temperature"]
        kwargs: dict = {"max_new_tokens": options["max_new_tokens"], "pad_token_id": self.tokenizer.pad_token_id
                        if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
                        "eos_token_id": sorted(self.eos_ids)}
        if temperature <= 0:
            kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            kwargs.update(do_sample=True, temperature=temperature, top_p=options["top_p"], top_k=0)
            if options["seed"] is not None:
                torch.manual_seed(options["seed"])
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(options["seed"])
        with torch.inference_mode():
            out = self.model.generate(**enc, **kwargs)
        new = out[0, n_prompt:]
        ids = [int(t) for t in new.tolist()]
        hit_eos = bool(ids) and ids[-1] in self.eos_ids
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        return GenResult(text, n_prompt, len(ids), "stop" if hit_eos or len(ids) < options["max_new_tokens"] else "length")


# --------------------------------------------------------------------------- HTTP
def make_handler(generator: Any, name: str, lock: threading.Lock | None = None):
    """BaseHTTPRequestHandler subclass bound to `generator` (anything with .generate(messages, tools, options))."""
    lock = lock or threading.Lock()
    names = served_names(name)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # one line per request on stderr
            import sys
            sys.stderr.write("[%s] %s\n" % (time.strftime("%F %T"), fmt % args))

        def _send(self, status: int, payload: dict):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/tags":
                self._send(200, tags_payload(name))
            elif path == "/api/version":
                self._send(200, {"version": VERSION})
            else:
                self._send(404, {"error": f"không có đường dẫn {path}"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY_BYTES:
                self.close_connection = True       # cannot drain the body: do not reuse the connection
                self._send(400, {"error": "Content-Length sai hoặc quá lớn"})
                return
            raw = self.rfile.read(length) if length else b""   # always drain (keep-alive)
            if path != "/api/chat":
                self._send(404, {"error": f"không có đường dẫn {path}"})
                return
            if not raw:
                self._send(400, {"error": "body rỗng"})
                return
            try:
                body = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._send(400, {"error": "body không phải JSON hợp lệ"})
                return
            try:
                req = validate_request(body, names)
                t0 = time.monotonic_ns()
                with lock:
                    result = generator.generate(req["messages"], req["tools"], req["options"])
                content, calls = parse_model_output(result.text)
                payload = build_response(name, content, calls, result.done_reason, result.prompt_tokens,
                                         result.completion_tokens, time.monotonic_ns() - t0)
            except RequestError as exc:
                self._send(exc.status, {"error": exc.message})
                return
            except ToolCallParseError as exc:
                # Ollama answers 500 when a tool call cannot be parsed; the agent then asks for a shorter call.
                self._send(500, {"error": f"error parsing tool call: {exc}"})
                return
            except Exception as exc:  # noqa: BLE001 - never kill the server on one bad generation
                self._send(500, {"error": f"lỗi sinh văn bản: {type(exc).__name__}: {exc}"})
                return
            self._send(200, payload)

    return Handler


def make_server(generator: Any, name: str, host: str, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(generator, name))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="HF model id or local dir (offline cache via HF_HOME/HF_HUB_OFFLINE)")
    ap.add_argument("--adapter", help="LoRA adapter dir (merged into the base at load)")
    ap.add_argument("--name", help="served model name (default: basename of base, +'-sft' with adapter)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=21500)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    args = ap.parse_args(argv)
    name = args.name or (args.base.rstrip("/").split("/")[-1].lower() + ("-sft" if args.adapter else ""))
    print(f"loading {args.base} adapter={args.adapter} dtype={args.dtype} device={args.device} ...", flush=True)
    generator = HFGenerator(args.base, args.adapter, args.device, args.dtype)
    server = make_server(generator, name, args.host, args.port)
    print(f"serving {name!r} on http://{args.host}:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
