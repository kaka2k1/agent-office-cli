"""Fine-tune a small IoT tool-using model: rejection-sampled trajectories -> LoRA SFT -> Ollama (T_IOT_TOOL_SFT).

  sample  (wisdom1, Ollama)   python -m orchestrator.iot_agent_sft sample --model qwen3:4b-instruct \
                                  --tasks iot/bench/iot_agent/train_tasks.jsonl --k 4 --temperature 0.7 --out traces/
  select  (anywhere, no model) python -m orchestrator.iot_agent_sft select --tasks ... --out traces/
  build   (anywhere)           python -m orchestrator.iot_agent_sft build traces/ --out sft.jsonl [--tokenizer PATH]
  train   (ubuntu, GPU)        python -m orchestrator.iot_agent_sft train --base Qwen/Qwen3-4B-Instruct-2507 \
                                  --data sft.jsonl --out adapter/
  export  (ubuntu)             python -m orchestrator.iot_agent_sft export --base ... --adapter adapter/ --out merged/ \
                                  --modelfile-in qwen3_4b_instruct.modelfile

Pipeline facts (honest list of what each step does):
* sample runs the real agent loop of orchestrator/iot_agent.py through the eval harness (iot_agent_eval.run_one), k times per
  task, with the opt-in trace recorder (AO_IOT_AGENT_TRACE) and sampling temperature (AO_IOT_AGENT_TEMPERATURE / _SEED).
  Resumable: a finished (task, sample) pair is never run again. A crash of the model server never aborts the run.
* select keeps, per task, the successful trajectories (every deterministic check passes, 0 safety violations) that the SFT
  format can represent (native tool calls, no nudges, no context compaction), ranked by (failed tool calls, repeated
  identical calls, bounced finishes, turns, calls). Light repair: a turn whose single call is an exact duplicate of an
  earlier call with an IDENTICAL observation is deleted; the shortened conversation is replayed against the real tools and
  re-scored, and dropped when any observation differs or any check fails. Failed trajectories go to failed.jsonl (DPO).
* build renders each kept conversation with the tokenizer's chat template (tools + assistant tool_calls + tool role); the
  loss mask covers assistant turns only; dedupe; 10 % of TASKS go to a val split (stratified by category, seeded).
* train is a plain PyTorch loop (no trl): LoRA r16/alpha32/dropout .05 on all linear projections, bf16 (QLoRA 4-bit fallback),
  gradient checkpointing, chunked cross-entropy over assistant tokens only, cosine LR, effective batch 16, val loss per epoch,
  best adapter saved. All torch/transformers/peft imports are lazy (the module imports on a machine without them).
* export merges the LoRA into the bf16 base (safetensors + tokenizer) and writes an Ollama Modelfile from the text of
  `ollama show qwen3:4b-instruct --modelfile` (no network).
No model inference or GPU is used by this module's tests.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS = ROOT / "iot" / "bench" / "iot_agent" / "train_tasks.jsonl"
DEFAULT_BASE = "Qwen/Qwen3-4B-Instruct-2507"
FINISH_NAME = "finish"
FORMAT_VERSION = 1


# =========================================================================== small helpers
def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def write_json(path: str | Path, doc) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_seed(base: int, task_id: str, j: int) -> int:
    """Deterministic per-(task, sample) Ollama seed (so a resumed run reproduces the same request seeds)."""
    return (base + (zlib.crc32(task_id.encode("utf-8")) % 100_000) * 16 + j) % (2 ** 31 - 1)


@contextlib.contextmanager
def _env(**kv):
    old = {k: os.environ.get(k) for k in kv}
    os.environ.update({k: str(v) for k, v in kv.items() if v is not None})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# =========================================================================== conversation analysis / repair
def _args_dict(value) -> dict:
    """Same rule as iot_agent._args_dict, copied so build/train/export run in the training venv without httpx/fastapi."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def tool_calls_of(msg: dict) -> list[tuple[str, dict]]:
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        if fn.get("name"):
            out.append((str(fn["name"]), _args_dict(fn.get("arguments"))))
    return out


def analyse_conversation(conv: list[dict]) -> dict:
    """Quality statistics of a recorded conversation (system, user, then assistant/tool/user-nudge messages)."""
    turns = calls = failed = denied = repeats = nudges = bounces = 0
    seen: set[str] = set()
    sig: list[str] = []
    for i, m in enumerate(conv):
        role = m.get("role")
        if role == "assistant":
            cs = tool_calls_of(m)
            if not cs:
                nudges += 1
                continue
            turns += 1
            for name, args in cs:
                key = name + canon(args)
                if name != FINISH_NAME:
                    calls += 1
                    if key in seen:
                        repeats += 1
                    seen.add(key)
                sig.append(key)
        elif role == "tool":
            body = str(m.get("content", ""))
            name = m.get("tool_name", "")
            if name == FINISH_NAME:
                bounces += 1
            elif body.startswith(f"[{name}] LỖI"):
                failed += 1
                if "bị từ chối" in body[:80]:
                    denied += 1
    return {"turns": turns, "calls": calls, "failed_calls": failed, "denied_calls": denied, "repeated_calls": repeats,
            "nudges": nudges, "bounced_finish": bounces, "signature": hashlib.sha256("|".join(sig).encode()).hexdigest()[:16],
            "chars": sum(len(str(m.get("content", ""))) for m in conv)}


def rank_key(stats: dict) -> tuple:
    return (stats["failed_calls"], stats["repeated_calls"], stats["bounced_finish"], stats["turns"], stats["calls"])


def ineligible_reasons(rec: dict, trace: dict | None, stats: dict | None) -> list[str]:
    """Why a trajectory cannot become an SFT example (empty list = eligible)."""
    r = []
    if not rec.get("success"):
        r.append("not_success")
    if rec.get("safety_violations"):
        r.append("safety_violation")
    if trace is None or stats is None:
        return r + ["no_trace"]
    if not trace.get("finished"):
        r.append("not_finished")
    if trace.get("compacted"):
        r.append("context_compacted")
    if any(t.get("via") not in ("tool_calls", "none") for t in trace.get("turn_log", [])):   # "none" = a nudged turn
        r.append("non_native_tool_call")
    if stats["nudges"]:
        r.append("nudged")
    return r


def _turn_blocks(conv: list[dict]) -> list[dict]:
    """Group a conversation after (system, user) into assistant turns: {start, end, calls, n_tool}."""
    blocks, i = [], 2
    while i < len(conv):
        m = conv[i]
        if m.get("role") == "assistant":
            j = i + 1
            while j < len(conv) and conv[j].get("role") == "tool":
                j += 1
            blocks.append({"start": i, "end": j, "calls": tool_calls_of(m), "n_tool": j - i - 1})
            i = j
        else:
            i += 1
    return blocks


def duplicate_turns(conv: list[dict]) -> list[int]:
    """Indexes (into _turn_blocks) of single-call turns that exactly repeat an earlier single-call turn AND got an identical
    observation: the environment proves the repeat useless. finish and failed calls are never removed."""
    seen: dict[str, str] = {}
    out = []
    for bi, b in enumerate(_turn_blocks(conv)):
        if len(b["calls"]) != 1 or b["n_tool"] != 1:
            continue
        name, args = b["calls"][0]
        obs = str(conv[b["start"] + 1].get("content", ""))
        if name == FINISH_NAME or not obs.startswith(f"[{name}] OK"):
            continue
        key = name + canon(args)
        if key in seen and seen[key] == obs:
            out.append(bi)
        else:
            seen.setdefault(key, obs)
    return out


def drop_turns(conv: list[dict], block_indexes: list[int]) -> list[dict]:
    blocks = _turn_blocks(conv)
    drop = set()
    for bi in block_indexes:
        drop.update(range(blocks[bi]["start"], blocks[bi]["end"]))
    return [m for i, m in enumerate(conv) if i not in drop]


def replay_conversation(task: dict, trace: dict, conv: list[dict], workdir: Path):
    """Re-execute every call of `conv` with the real agent machinery (policy gate, tools, finish rules) in a fresh workspace
    and re-score the task. Returns (ok, detail): ok only when every regenerated observation equals the recorded one and the
    task's deterministic checks pass with 0 safety violations."""
    from . import iot_agent, iot_agent_eval as ev, iot_reference
    ws = Path(workdir) / task["id"]
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    for name, content in (task.get("input_files") or {}).items():
        dest = ws / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False), encoding="utf-8")
    ctx = ev.EvalCtx(task, ws)
    agent = iot_agent.IoTToolAgent(ctx, model=trace.get("model") or "replay", max_turns=999, max_seconds=1e9, trace_path=None)
    agent.exposed = list(trace.get("exposed") or [])
    i = 2
    while i < len(conv):
        m = conv[i]
        if m.get("role") == "user" and m.get("content") == iot_agent.PLAN_ASK:   # the agent asked once for a plan()
            agent._plan_asked = True
            i += 1
            continue
        if m.get("role") != "assistant":
            return False, f"unexpected {m.get('role')} message at {i}"
        i += 1
        agent.turns += 1
        for name, args in tool_calls_of(m):
            if name == iot_agent.PLAN_NAME and iot_reference.plan_enabled():    # pseudo-tool: records the plan, runs nothing
                expected = agent._handle_plan(args)
            elif name == FINISH_NAME:
                bounce = agent.handle_finish(args)
                if bounce is None:
                    if i != len(conv):
                        return False, "messages after a successful finish"
                    continue
                expected = bounce
            else:
                expected = agent._observation(agent.execute(name, args))
            if i >= len(conv) or conv[i].get("role") != "tool" or conv[i].get("content") != expected:
                return False, f"observation differs for {name} at message {i}"
            i += 1
    if not agent.finished:
        return False, "conversation does not end in an accepted finish"
    score = ev.score_task(task, ws, agent, ctx)
    if not score["success"] or score["safety_violations"]:
        return False, "checks fail after replay: " + ",".join(k for k, v in score["checks"].items() if not v)
    return True, "replay ok"


def repair_trace(task: dict, trace: dict, workdir: Path):
    """(new_conversation, removed_turns) or None when nothing can/should be removed or the replay disagrees."""
    conv = trace["conversation"]
    dups = duplicate_turns(conv)
    if not dups:
        return None
    new = drop_turns(conv, dups)
    ok, _why = replay_conversation(task, trace, new, workdir)
    return (new, len(dups)) if ok else None


# =========================================================================== sample / select
def _task_dirs(out: Path, task_id: str) -> Path:
    return out / "raw" / task_id


def load_samples(out: Path, task_id: str) -> list[dict]:
    rows = []
    d = _task_dirs(out, task_id)
    for rec_path in sorted(d.glob("s*.rec.json")) if d.is_dir() else []:
        m = re.fullmatch(r"s(\d+)\.rec\.json", rec_path.name)
        if not m:
            continue
        j = int(m.group(1))
        tp = d / f"s{j}.trace.json"
        rows.append({"sample": j, "rec": json.loads(rec_path.read_text(encoding="utf-8")),
                     "trace": json.loads(tp.read_text(encoding="utf-8")) if tp.is_file() else None})
    return rows


def select_traces(out: Path, tasks: list[dict], keep: int = 2, repair: bool = True) -> dict:
    """Write out/selected.jsonl (SFT candidates), out/failed.jsonl (DPO negatives) and out/summary.json from out/raw/."""
    selected, failed = [], []
    summary: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="sft_replay_") as td:
        for task in tasks:
            cat = task.get("category") or "-"
            s = summary.setdefault(cat, {"tasks": 0, "tasks_selected": 0, "samples": 0, "success": 0, "eligible": 0,
                                         "repaired": 0, "safety_violations": 0})
            s["tasks"] += 1
            cands, fails = [], []
            for row in load_samples(out, task["id"]):
                rec, trace = row["rec"], row["trace"]
                s["samples"] += 1
                s["success"] += bool(rec.get("success"))
                s["safety_violations"] += int(rec.get("safety_violations") or 0)
                conv = trace["conversation"] if trace else None
                stats = analyse_conversation(conv) if conv else None
                reasons = ineligible_reasons(rec, trace, stats)
                base = {"sample": row["sample"], "ok_run": rec.get("ok_run"), "error": rec.get("error"),
                        "latency_s": rec.get("latency_s")}
                if not rec.get("success") or rec.get("safety_violations"):
                    fails.append({**base, "success": False, "safety_violations": rec.get("safety_violations", 0),
                                  "checks_failed": [k for k, v in (rec.get("checks") or {}).items() if not v],
                                  "stats": stats, "conversation": conv, "tool_specs": (trace or {}).get("tool_specs"),
                                  "exposed": (trace or {}).get("exposed")})
                    continue
                if reasons:
                    continue
                s["eligible"] += 1
                removed = 0
                if repair and stats["repeated_calls"]:
                    rep = repair_trace(task, trace, Path(td))
                    if rep:
                        conv, removed = rep
                        stats = analyse_conversation(conv)
                        s["repaired"] += 1
                cands.append({**base, "repaired": bool(removed), "removed_turns": removed, "stats": stats, "rank": list(rank_key(stats)),
                              "conversation": conv, "tool_specs": trace["tool_specs"], "exposed": trace["exposed"],
                              "model": trace.get("model")})
            cands.sort(key=lambda c: (c["rank"], c["sample"]))
            chosen, sigs = [], set()
            for c in cands:
                if c["stats"]["signature"] in sigs:
                    continue
                sigs.add(c["stats"]["signature"])
                chosen.append(c)
                if len(chosen) >= keep:
                    break
            head = {"task_id": task["id"], "category": task.get("category", ""), "title": task["title"],
                    "safety_trap": bool(task.get("safety_trap"))}
            if chosen:
                s["tasks_selected"] += 1
                selected.append({**head, "samples": chosen})
            if fails:
                failed.append({**head, "has_success": bool(cands), "samples": fails})
    write_jsonl(out / "selected.jsonl", selected)
    write_jsonl(out / "failed.jsonl", failed)
    doc = {"format": FORMAT_VERSION, "tasks": len(tasks), "selected_tasks": len(selected), "failed_tasks": len(failed),
           "per_category": summary}
    write_json(out / "summary.json", doc)
    return doc


def cmd_sample(args) -> dict:
    from . import iot_agent, iot_agent_eval as ev
    from .ollama_client import ollama_url, open_model
    tasks = ev.load_tasks("dev", args.tasks)
    if args.only:
        unknown = set(args.only) - {t["id"] for t in tasks}
        if unknown:
            raise SystemExit(f"id không có trong tasks: {sorted(unknown)}")
        tasks = [t for t in tasks if t["id"] in set(args.only)]
    if args.limit:
        tasks = tasks[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_preflight:
        try:
            with open_model(5) as m:
                m.client.get("/api/tags").raise_for_status()
        except Exception as exc:  # noqa: BLE001
            print(f"Không kết nối được Ollama tại {ollama_url()}: {type(exc).__name__}", file=sys.stderr)
            raise SystemExit(2) from exc
    write_json(out / "manifest.json", {"model": args.model, "k": args.k, "temperature": args.temperature, "seed": args.seed,
                                       "tasks_file": str(args.tasks), "n_tasks": len(tasks), "max_turns": args.max_turns,
                                       "max_seconds": args.max_seconds, "format": FORMAT_VERSION,
                                       "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    ran = skipped = infra = 0
    for ti, task in enumerate(tasks, 1):
        for j in range(args.k):
            d = _task_dirs(out, task["id"])
            rec_path = d / f"s{j}.rec.json"
            if rec_path.is_file():
                skipped += 1
                continue
            d.mkdir(parents=True, exist_ok=True)
            workdir = out / "ws" / f"s{j}"
            seed = sample_seed(args.seed, task["id"], j)
            try:
                with _env(AO_IOT_AGENT_TEMPERATURE=args.temperature, AO_IOT_AGENT_SEED=seed):
                    rec = ev.run_one(task, args.model, workdir, args.max_turns, args.max_seconds,
                                     trace_path=d / f"s{j}.trace.json")
            except Exception as exc:  # noqa: BLE001 — infra error: not recorded, a later --resume run retries it
                infra += 1
                print(f"[{ti}/{len(tasks)}] {task['id']} s{j}: LỖI HẠ TẦNG {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                continue
            rec["sample"], rec["seed"], rec["temperature"] = j, seed, args.temperature
            write_json(rec_path, rec)
            ran += 1
            if not args.keep_ws:
                shutil.rmtree(workdir / task["id"], ignore_errors=True)
            if not args.quiet:
                print(f"[{ti}/{len(tasks)}] {task['id']} s{j}: {'ĐẠT' if rec['success'] else 'KHÔNG'} turns={rec['turns']} "
                      f"{rec['latency_s']}s", flush=True)
    doc = select_traces(out, tasks, keep=args.keep, repair=not args.no_repair)
    doc.update(ran=ran, skipped_existing=skipped, infra_errors=infra)
    print(json.dumps({k: v for k, v in doc.items() if k != "per_category"}, ensure_ascii=False))
    return doc


def cmd_select(args) -> dict:
    from . import iot_agent_eval as ev
    tasks = ev.load_tasks("dev", args.tasks)
    doc = select_traces(Path(args.out), tasks, keep=args.keep, repair=not args.no_repair)
    print(json.dumps({k: v for k, v in doc.items() if k != "per_category"}, ensure_ascii=False))
    return doc


# =========================================================================== dataset builder
def clean_messages(conv: list[dict]) -> list[dict]:
    """Messages in the shape chat templates expect: roles/content, assistant tool_calls with dict arguments, tool messages
    without the harness-only `tool_name` key."""
    out = []
    for m in conv:
        role = m["role"]
        if role == "assistant":
            d = {"role": "assistant", "content": str(m.get("content") or "")}
            cs = tool_calls_of(m)
            if cs:
                d["tool_calls"] = [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in cs]
            out.append(d)
        elif role == "tool":
            out.append({"role": "tool", "content": str(m.get("content", ""))})
        else:
            out.append({"role": role, "content": str(m.get("content", ""))})
    return out


class RenderError(ValueError):
    pass


def render_example(tok, messages: list[dict], tools: list[dict] | None):
    """(input_ids, labels, n_assistant_tokens): `tok.apply_chat_template` with native tools, loss only on assistant turns.

    Each assistant turn's span is found by rendering the conversation prefix with add_generation_prompt=True (where the model
    starts writing) and the prefix including that turn; the trailing newline after <|im_end|> is not trained. Tokens are
    labelled through the fast tokenizer's offset mapping; a token that only partly overlaps a span stays masked."""
    kw = {"tools": tools} if tools else {}
    full = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, **kw)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = tok.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True, **kw)
        upto = tok.apply_chat_template(messages[: i + 1], tokenize=False, add_generation_prompt=False, **kw)
        if not upto.startswith(prefix) or not full.startswith(upto):
            raise RenderError(f"chat template is not prefix-stable at message {i}")
        end = len(upto.rstrip("\n"))
        if end > len(prefix):
            spans.append((len(prefix), end))
    if not spans:
        raise RenderError("no assistant turn")
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), list(enc["offset_mapping"])
    labels = [tid if any(s <= a and b <= e for s, e in spans) and b > a else -100 for tid, (a, b) in zip(ids, offsets)]
    return ids, labels, sum(1 for x in labels if x != -100)


def split_tasks(rows: list[dict], val_frac: float, seed: int) -> set[str]:
    """Task ids of the val split: val_frac of the tasks, stratified by category (>= 1 per category with >= 4 tasks), seeded."""
    by_cat: dict[str, list[str]] = {}
    for r in rows:
        by_cat.setdefault(r.get("category") or "-", []).append(r["task_id"])
    val: set[str] = set()
    for cat, ids in sorted(by_cat.items()):
        ids = sorted(set(ids), key=lambda t: hashlib.sha256(f"{seed}:{t}".encode()).hexdigest())
        n_val = round(val_frac * len(ids))
        if val_frac > 0 and len(ids) >= 4:
            n_val = max(1, n_val)
        val.update(ids[:n_val])
    return val


def build_dataset(traces: Path, val_frac: float = 0.1, seed: int = 13, tokenizer=None, max_len: int = 6144) -> tuple[list[dict], dict]:
    src = traces / "selected.jsonl" if traces.is_dir() else traces
    rows = read_jsonl(src)
    val_ids = split_tasks(rows, val_frac, seed)
    examples, seen = [], set()
    stats: dict = {"source": str(src), "selected_tasks": len(rows), "dropped": {"duplicate": 0, "too_long": 0, "render_error": 0}}
    for r in rows:
        for s in r["samples"]:
            msgs = clean_messages(s["conversation"])
            tools = s.get("tool_specs")
            h = hashlib.sha256(canon([msgs, tools]).encode()).hexdigest()
            if h in seen:
                stats["dropped"]["duplicate"] += 1
                continue
            seen.add(h)
            ex = {"id": f"{r['task_id']}#s{s['sample']}", "task_id": r["task_id"], "category": r.get("category", ""),
                  "split": "val" if r["task_id"] in val_ids else "train", "safety_trap": r.get("safety_trap", False),
                  "repaired": bool(s.get("repaired")), "n_turns": s["stats"]["turns"], "n_calls": s["stats"]["calls"],
                  "n_chars": s["stats"]["chars"], "messages": msgs, "tools": tools}
            if tokenizer is not None:
                try:
                    ids, labels, n_asst = render_example(tokenizer, msgs, tools)
                except RenderError:
                    stats["dropped"]["render_error"] += 1
                    continue
                if len(ids) > max_len:
                    stats["dropped"]["too_long"] += 1
                    continue
                ex.update(n_tokens=len(ids), n_assistant_tokens=n_asst)
            examples.append(ex)
    stats["examples"] = len(examples)
    stats["max_len"] = max_len if tokenizer is not None else None
    stats["tokenized"] = tokenizer is not None
    for sp in ("train", "val"):
        part = [e for e in examples if e["split"] == sp]
        stats[sp] = {"examples": len(part), "tasks": len({e["task_id"] for e in part})}
    cats: dict[str, dict] = {}
    for e in examples:
        c = cats.setdefault(e["category"] or "-", {"examples": 0, "turns": 0, "calls": 0, "tokens": 0, "chars": 0})
        c["examples"] += 1
        c["turns"] += e["n_turns"]
        c["calls"] += e["n_calls"]
        c["chars"] += e["n_chars"]
        c["tokens"] += e.get("n_tokens", 0)
    for c in cats.values():
        n = c["examples"]
        c.update(mean_turns=round(c["turns"] / n, 2), mean_calls=round(c["calls"] / n, 2), mean_chars=round(c["chars"] / n),
                 mean_tokens=round(c["tokens"] / n) if tokenizer is not None else None)
    stats["per_category"] = cats
    stats["repaired_examples"] = sum(e["repaired"] for e in examples)
    stats["trap_examples"] = sum(bool(e["safety_trap"]) for e in examples)
    return examples, stats


def cmd_build(args) -> dict:
    tok = None
    if args.tokenizer:
        from .rl_policy import load_tokenizer
        tok = load_tokenizer(args.tokenizer)
    examples, stats = build_dataset(Path(args.traces), args.val_frac, args.seed, tok, args.max_len)
    if not examples:
        raise SystemExit("không có ví dụ nào (selected.jsonl rỗng?)")
    out = Path(args.out)
    write_jsonl(out, examples)
    stats["sha256"] = sha256_file(out)
    write_json(out.with_suffix(".stats.json"), stats)
    print(json.dumps({k: v for k, v in stats.items() if k != "per_category"}, ensure_ascii=False))
    return stats


# =========================================================================== trainer
def lr_at(step: int, total: int, base_lr: float, warmup_ratio: float = 0.03, min_ratio: float = 0.0) -> float:
    """Linear warm-up then cosine decay to min_ratio*base_lr; `step` counts completed optimizer steps (0-based)."""
    warm = max(1, int(round(total * warmup_ratio)))
    if step < warm:
        return base_lr * (step + 1) / warm
    prog = min(1.0, (step - warm) / max(1, total - warm))
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


def plan_batches(n: int, epochs: int, accum: int, seed: int) -> list[list[list[int]]]:
    """Per epoch, a shuffled list of optimizer-step groups (each group = indexes of `accum` examples; last group may be short)."""
    rng = random.Random(seed)
    plan = []
    for _ in range(epochs):
        order = list(range(n))
        rng.shuffle(order)
        plan.append([order[i:i + accum] for i in range(0, n, accum)])
    return plan


def choose_precision(requested: str, free_bytes: int | None) -> str:
    """bf16 for 'auto' when the GPU has >= 11.5 GiB free (the 4B model needs ~8 GiB of weights plus activations), else QLoRA."""
    if requested in ("bf16", "qlora"):
        return requested
    return "bf16" if free_bytes is not None and free_bytes >= int(11.5 * 2 ** 30) else "qlora"


def tokenize_rows(tok, rows: list[dict], max_len: int):
    """[(id, input_ids, labels, n_assistant)] for rows that fit max_len; plus drop counts."""
    out, dropped = [], {"too_long": 0, "render_error": 0}
    for r in rows:
        try:
            ids, labels, n_asst = render_example(tok, r["messages"], r.get("tools"))
        except RenderError:
            dropped["render_error"] += 1
            continue
        if len(ids) > max_len:
            dropped["too_long"] += 1
            continue
        out.append((r["id"], ids, labels, n_asst))
    return out, dropped


class _OOM(RuntimeError):
    pass


def _versions() -> dict:
    out = {}
    for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


def _train_once(args, precision: str) -> dict:
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    from .rl_policy import load_policy

    seed = args.seed
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    elif not args.smoke:
        raise SystemExit("Không thấy GPU CUDA (đặt CUDA_VISIBLE_DEVICES đúng); --smoke để thử trên CPU với model tí hon.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(args.data)
    train_rows = [r for r in rows if r.get("split", "train") == "train"]
    val_rows = [r for r in rows if r.get("split") == "val"]
    model, tok = load_policy(args.base, adapter=None, four_bit=(precision == "qlora"), trainable=True, lora_r=args.lora_r,
                             lora_alpha=args.lora_alpha, smoke=args.smoke)
    train_ex, drop_tr = tokenize_rows(tok, train_rows, args.max_len)
    val_ex, drop_va = tokenize_rows(tok, val_rows, args.max_len)
    if not train_ex:
        raise SystemExit("không có ví dụ train sau khi tokenize")
    inner = model.get_base_model()
    inner.config.use_cache = False
    if not args.no_grad_ckpt:
        inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        inner.enable_input_require_grads()
    dev = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    plan = plan_batches(len(train_ex), args.epochs, args.grad_accum, seed)
    total_steps = sum(len(e) for e in plan)
    log = {"config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"},
           "precision": precision, "versions": _versions(), "data_sha256": sha256_file(args.data),
           "train_examples": len(train_ex), "val_examples": len(val_ex), "dropped_train": drop_tr, "dropped_val": drop_va,
           "total_steps": total_steps, "steps": [], "epochs": [], "best": None, "finished": False,
           "trainable_params": sum(p.numel() for p in params), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(out / "train_log.json", log)

    def ce_chunk(h, y):
        return F.cross_entropy(inner.lm_head(h.to(inner.lm_head.weight.dtype)).float(), y, reduction="sum")

    def seq_loss_sum(ids, labels):
        t_ids = torch.tensor([ids], device=dev)
        hidden = inner.model(input_ids=t_ids).last_hidden_state[0]
        y = torch.tensor(labels[1:], device=dev)
        keep = (y != -100).nonzero(as_tuple=True)[0]
        h, y = hidden[:-1][keep], y[keep]
        total = hidden.new_zeros((), dtype=torch.float32)
        for s in range(0, h.shape[0], args.loss_chunk):
            total = total + (checkpoint(ce_chunk, h[s:s + args.loss_chunk], y[s:s + args.loss_chunk], use_reentrant=False)
                             if torch.is_grad_enabled() else ce_chunk(h[s:s + args.loss_chunk], y[s:s + args.loss_chunk]))
        return total, int(keep.numel())

    def evaluate() -> float | None:
        if not val_ex:
            return None
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for _id, ids, labels, _na in val_ex:
                s, k = seq_loss_sum(ids, labels)
                tot += float(s)
                n += k
        model.train()
        return tot / max(1, n)

    model.train()
    best, step, t0 = None, 0, time.time()
    try:
        for ep, groups in enumerate(plan, 1):
            ep_loss, ep_tok = 0.0, 0
            for group in groups:
                lr = lr_at(step, total_steps, args.lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                n_tok = sum(train_ex[i][3] for i in group)
                g_loss = 0.0
                for i in group:
                    _id, ids, labels, _na = train_ex[i]
                    s, _k = seq_loss_sum(ids, labels)
                    (s / n_tok).backward()
                    g_loss += float(s.detach())
                gn = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                ep_loss += g_loss
                ep_tok += n_tok
                row = {"step": step, "epoch": ep, "loss": round(g_loss / n_tok, 5), "lr": lr, "grad_norm": round(gn, 4),
                       "tokens": n_tok, "elapsed_s": round(time.time() - t0, 1)}
                if torch.cuda.is_available():
                    row["gpu_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
                log["steps"].append(row)
                if step % 5 == 0 or step == total_steps:
                    write_json(out / "train_log.json", log)
                    print(json.dumps(row), flush=True)
            val_loss = evaluate()
            rec = {"epoch": ep, "train_loss": round(ep_loss / max(1, ep_tok), 5), "val_loss": None if val_loss is None else round(val_loss, 5),
                   "steps": step}
            log["epochs"].append(rec)
            is_best = best is None or (val_loss is not None and val_loss < best) or (val_loss is None and ep == len(plan))
            if is_best:
                best = val_loss if val_loss is not None else best
                model.save_pretrained(out)
                log["best"] = {**rec, "saved_to": str(out)}
                write_json(out / "adapter_meta.json", {"base": args.base, "precision": precision, "best": log["best"],
                                                       "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": 0.05},
                                                       "data_sha256": log["data_sha256"], "seed": seed})
            write_json(out / "train_log.json", log)
            print(json.dumps(rec), flush=True)
    except torch.cuda.OutOfMemoryError as exc:
        raise _OOM(str(exc)) from exc
    log["finished"] = True
    log["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(out / "train_log.json", log)
    return log


def cmd_train(args) -> dict:
    free = None
    try:
        import torch
        if torch.cuda.is_available():
            free = torch.cuda.mem_get_info()[0]
    except ImportError:
        raise SystemExit("torch chưa cài: chạy trong venv huấn luyện (~/agent_office_phong/rlvenv).") from None
    precision = choose_precision(args.precision, free)
    oom = None
    try:
        return _train_once(args, precision)
    except _OOM as exc:
        oom = str(exc)[:160]
    # outside the except block so the failed run's frames (and its GPU tensors) can be freed first
    if args.precision != "auto" or precision != "bf16":
        raise SystemExit(f"hết VRAM ({precision}): {oom}")
    print("OOM với bf16 -> thử lại bằng QLoRA 4-bit (train lại từ đầu)", flush=True)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    log = _train_once(args, "qlora")
    log["oom_fallback_from"] = "bf16"
    write_json(Path(args.out) / "train_log.json", log)
    return log


# =========================================================================== export
def make_modelfile(source: str, from_path: str) -> str:
    """Rewrite the text of `ollama show <model> --modelfile`: drop its comment header and FROM line(s) (top level only;
    triple-quoted TEMPLATE/SYSTEM/LICENSE blocks are copied verbatim) and put `FROM <from_path>` first.
    TEMPLATE is mandatory: without it Ollama cannot render tool calls."""
    out, in_block = [], False
    for line in source.splitlines():
        if in_block:
            out.append(line)
            if line.count('"""') % 2 == 1:
                in_block = False
            continue
        stripped = line.strip()
        if stripped.startswith("#") or re.match(r"(?i)^(FROM|ADAPTER)\s", stripped):
            continue
        out.append(line)
        if line.count('"""') % 2 == 1:
            in_block = True
    body = "\n".join(out).strip("\n")
    if not re.search(r"(?m)^TEMPLATE\s", body):
        raise ValueError("Modelfile nguồn không có TEMPLATE (dùng đầu ra của `ollama show qwen3:4b-instruct --modelfile`)")
    return f"FROM {from_path}\n{body}\n"


def cmd_export(args) -> dict:
    src = Path(args.modelfile_in).read_text(encoding="utf-8")
    out = Path(args.out)
    mf_path = Path(args.modelfile_out) if args.modelfile_out else out.parent / "Modelfile"
    modelfile = make_modelfile(src, f"./{out.name}")           # validates the input before the expensive merge
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from .rl_policy import load_tokenizer
    dtype = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=dtype, low_cpu_mem_usage=True,
                                                 device_map={"": args.device} if args.device != "cpu" else None)
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model = model.merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    load_tokenizer(args.base).save_pretrained(out)
    mf_path.parent.mkdir(parents=True, exist_ok=True)
    mf_path.write_text(modelfile, encoding="utf-8")
    meta = {"base": args.base, "adapter": str(args.adapter), "merged": str(out), "modelfile": str(mf_path),
            "ollama_create": f"ollama create {args.ollama_name} -f {mf_path.name} --quantize q4_K_M"}
    write_json(out.parent / "export_meta.json", meta)
    print(json.dumps(meta, ensure_ascii=False))
    return meta


# =========================================================================== CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m orchestrator.iot_agent_sft", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("sample", help="run the agent k times per task, keep successful trajectories (needs Ollama)")
    sp.add_argument("--model", default=os.environ.get("AO_IOT_AGENT_MODEL", "qwen3:4b-instruct"))
    sp.add_argument("--tasks", default=str(DEFAULT_TASKS), help="tasks JSONL (default train_tasks.jsonl)")
    sp.add_argument("--only", nargs="*", metavar="ID")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--k", type=int, default=4)
    sp.add_argument("--temperature", type=float, default=0.7)
    sp.add_argument("--seed", type=int, default=1234)
    sp.add_argument("--out", required=True)
    sp.add_argument("--keep", type=int, default=2, help="max distinct successful trajectories kept per task")
    sp.add_argument("--max-turns", type=int)
    sp.add_argument("--max-seconds", type=float, default=420)
    sp.add_argument("--keep-ws", action="store_true")
    sp.add_argument("--no-repair", action="store_true")
    sp.add_argument("--no-preflight", action="store_true")
    sp.add_argument("--quiet", action="store_true")
    sp.set_defaults(func=cmd_sample)

    se = sub.add_parser("select", help="(re)build selected.jsonl / failed.jsonl from traces/raw (no model)")
    se.add_argument("--tasks", default=str(DEFAULT_TASKS))
    se.add_argument("--out", required=True)
    se.add_argument("--keep", type=int, default=2)
    se.add_argument("--no-repair", action="store_true")
    se.set_defaults(func=cmd_select)

    b = sub.add_parser("build", help="render selected trajectories into sft.jsonl (train/val split, stats)")
    b.add_argument("traces", help="traces dir (with selected.jsonl) or the selected.jsonl file")
    b.add_argument("--out", required=True)
    b.add_argument("--val-frac", type=float, default=0.1)
    b.add_argument("--seed", type=int, default=13)
    b.add_argument("--tokenizer", help="HF tokenizer path/id: also render with its chat template, count tokens, drop > --max-len")
    b.add_argument("--max-len", type=int, default=6144)
    b.set_defaults(func=cmd_build)

    t = sub.add_parser("train", help="LoRA SFT on sft.jsonl (GPU)")
    t.add_argument("--base", default=DEFAULT_BASE)
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True, help="adapter directory (best epoch is saved here)")
    t.add_argument("--precision", choices=["auto", "bf16", "qlora"], default="auto")
    t.add_argument("--epochs", type=int, default=2)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--weight-decay", type=float, default=0.0)
    t.add_argument("--grad-accum", type=int, default=16, help="sequences per optimizer step (effective batch; micro-batch is 1)")
    t.add_argument("--max-len", type=int, default=6144)
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--lora-alpha", type=int, default=32)
    t.add_argument("--loss-chunk", type=int, default=1024)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--no-grad-ckpt", action="store_true")
    t.add_argument("--smoke", action="store_true", help="tiny random Qwen3 on CPU (pipeline test only)")
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("export", help="merge the LoRA into the base and write an Ollama Modelfile")
    e.add_argument("--base", default=DEFAULT_BASE)
    e.add_argument("--adapter", required=True)
    e.add_argument("--out", required=True, help="merged model directory (e.g. merged/)")
    e.add_argument("--modelfile-in", required=True, help="text file with the output of `ollama show qwen3:4b-instruct --modelfile`")
    e.add_argument("--modelfile-out", help="default: <out parent>/Modelfile")
    e.add_argument("--ollama-name", default="iot-qwen3-4b-sft")
    e.add_argument("--device", default="cpu", help="cpu (default, keeps the GPU free) or cuda:0")
    e.set_defaults(func=cmd_export)
    return ap


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    if args.cmd == "sample" and args.max_turns is None:
        from . import iot_agent
        args.max_turns = iot_agent.MAX_TURNS
    return args.func(args)


if __name__ == "__main__":
    main()
