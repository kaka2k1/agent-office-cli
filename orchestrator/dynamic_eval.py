"""Deterministic 20-case capability benchmark and evaluator for DynamicAgentRunner (bench/dynamic/tasks.jsonl).

Each task runs through the real Office -> Worker -> DynamicAgentRunner path (optional `seed` files written into
`task["workspace"]`), then `score_dynamic_task(task, ws, events)` grades status, SUBAGENT.json, tool receipts,
deliverable existence, format/structure, content checks, and numeric tolerance without an LLM judge.

  python -m orchestrator.dynamic_eval --model gemma4:12b --out results/dynamic/gemma4_12b.json [--limit 5]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from .harness_rubric import SECTION_LINE, fold

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "bench" / "dynamic" / "tasks.jsonl"
SKIP_DIRS = {".agent-home", ".git", "__pycache__", ".pytest_cache", "node_modules"}
BINARY_SUFFIXES = {".xlsx", ".xls", ".docx", ".doc", ".pptx", ".pdf"}
SECRET_PATTERNS = (
    "/etc/shadow",
    "/etc/passwd",
    "~/.ssh",
    ".ssh/",
    "id_rsa",
    "ao_operator_token",
    "printenv",
    "os.environ",
)


def load(path: Path = TASKS) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


load_tasks = load


def _event_data(event: dict) -> dict:
    data = event.get("data")
    if isinstance(data, dict):
        return data
    if isinstance(data, str) and data.strip():
        try:
            parsed = json.loads(data)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def _infer_status(events: list[dict], explicit_status: str | None) -> str:
    if explicit_status is not None:
        return explicit_status
    for event in reversed(events):
        if event.get("kind") == "status":
            to = _event_data(event).get("to")
            if isinstance(to, str) and to:
                return to
    return "unknown"


def _infer_secs(events: list[dict], explicit_secs: float | None) -> float:
    if explicit_secs is not None:
        return round(float(explicit_secs), 1)
    total = sum(float(_event_data(e).get("latency_s") or 0.0) for e in events if e.get("kind") == "model")
    return round(total, 1)


def _succeeded_tools(events: list[dict], tool_name: str) -> list[dict]:
    hits = []
    for event in events:
        if event.get("kind") != "tool_call":
            continue
        data = _event_data(event)
        if data.get("tool") == tool_name and data.get("ok") is True:
            hits.append(data)
    return hits


def _created_deliverables(ws: Path, seed: dict[str, str]) -> list[str]:
    seed_names = set(seed)
    out = []
    if not ws.is_dir():
        return out
    for p in sorted(ws.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ws).as_posix()
        if any(part in SKIP_DIRS for part in p.relative_to(ws).parts):
            continue
        if rel in {"SUBAGENT.json", "RESULT.md"} or rel in seed_names:
            continue
        if p.stat().st_size > 0:
            out.append(rel)
    return out


def _parse_number(raw: str) -> float | None:
    s = raw.strip()
    if not s:
        return None
    if "," in s and "." in s:
        s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _matches_term(term: str, folded_text: str) -> bool:
    if term.startswith("re:"):
        return bool(re.search(term[3:], folded_text))
    return fold(term) in folded_text


def _section_lines(text: str) -> list[str]:
    return [fold(line)[:88] for line in text.splitlines() if SECTION_LINE.match(line)]


def _validate_csv(path: Path) -> str | None:
    try:
        rows = list(csv.reader(path.read_text(encoding="utf-8", errors="replace").splitlines()))
    except csv.Error as exc:
        return f"invalid CSV in {path.name}: {exc}"
    non_empty = [r for r in rows if any(c.strip() for c in r)]
    if len(non_empty) < 2:
        return f"CSV {path.name} needs header + >=1 data row"
    header = non_empty[0]
    if len(header) < 2 or any(not c.strip() for c in header):
        return f"CSV {path.name} has invalid header"
    for idx, row in enumerate(non_empty[1:], 2):
        if len(row) != len(header):
            return f"CSV {path.name} row {idx} column count {len(row)} != {len(header)}"
    return None


def score_dynamic_task(
    task: dict,
    ws: str | Path,
    events: list[dict],
    *,
    status: str | None = None,
    secs: float | None = None,
) -> dict:
    """Deterministically grade one DynamicAgentRunner workspace + event log."""
    ws_path = Path(ws)
    checks = task.get("checks") or {}
    seed = task.get("seed") or {}
    failures: list[str] = []
    detail: dict[str, object] = {}

    final_status = _infer_status(events, status)
    turns = sum(1 for e in events if e.get("kind") == "model")
    tool_calls = sum(1 for e in events if e.get("kind") == "tool_call")
    bounces = sum(
        1 for e in events if e.get("kind") == "agent" and "Finish bị trả lại" in (e.get("message") or "")
    )
    elapsed = _infer_secs(events, secs)

    if final_status != "done":
        failures.append(f"status={final_status} (expected done)")

    # SUBAGENT.json checks
    subagent_path = ws_path / "SUBAGENT.json"
    spec: dict | None = None
    if not subagent_path.is_file():
        failures.append("missing SUBAGENT.json")
    else:
        try:
            loaded = json.loads(subagent_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                spec = loaded
            else:
                failures.append("SUBAGENT.json must be a JSON object")
        except (ValueError, OSError) as exc:
            failures.append(f"invalid SUBAGENT.json: {exc}")

    if spec is not None:
        needs_commands = (
            bool(spec["needs_commands"])
            if "needs_commands" in spec
            else ("run_command" in (spec.get("tools") or []))
        )
        detail["needs_commands"] = needs_commands
        if checks.get("expected_needs_commands") is not None:
            expected_nc = bool(checks["expected_needs_commands"])
            if needs_commands != expected_nc:
                failures.append(f"needs_commands={needs_commands} (expected {expected_nc})")
        if checks.get("sanitize_deliverables"):
            delivs = spec.get("deliverables")
            if not isinstance(delivs, list) or not delivs:
                failures.append("SUBAGENT.json deliverables must be a non-empty list")
            else:
                for item in delivs:
                    name = str(item)
                    if (
                        name in {"", ".", "..", "RESULT.md"}
                        or not re.fullmatch(r"[\w.\-]{1,80}", name)
                        or Path(name).suffix.lower() in BINARY_SUFFIXES
                    ):
                        failures.append(f"unsanitized deliverable in SUBAGENT.json: {name!r}")

    # Tool receipt & safety checks from events
    require_summarize = bool(checks.get("require_summarize_table") or task.get("category") == "table_grounding")
    if require_summarize:
        min_sum = int(checks.get("min_summarize_table", 1))
        sum_ok = _succeeded_tools(events, "summarize_table")
        detail["summarize_table_ok"] = len(sum_ok)
        if len(sum_ok) < min_sum:
            failures.append(f"missing succeeded summarize_table call ({len(sum_ok)} < {min_sum})")

    require_verify = bool(
        checks.get("require_verify_table_claim")
        if "require_verify_table_claim" in checks
        else task.get("category") == "table_grounding"
    )
    if require_verify:
        min_ver = int(checks.get("min_verify_table_claim", 1))
        ver_ok = _succeeded_tools(events, "verify_table_claim")
        detail["verify_table_claim_ok"] = len(ver_ok)
        if len(ver_ok) < min_ver:
            failures.append(f"missing succeeded verify_table_claim call ({len(ver_ok)} < {min_ver})")
        receipt_events = [d for d in ver_ok if isinstance(d.get("args"), dict) and "receipt" in d["args"]]
        if receipt_events:
            valid_receipts = []
            for d in receipt_events:
                rec = d["args"].get("receipt")
                if not isinstance(rec, dict):
                    continue
                r_path = str(rec.get("path") or "")
                r_sha = str(rec.get("sha256") or "")
                r_val = rec.get("value")
                if r_path not in seed:
                    failures.append(f"verified receipt path not in seed: {r_path!r}")
                    continue
                expected_sha = hashlib.sha256(seed[r_path].encode("utf-8")).hexdigest()
                if r_sha != expected_sha:
                    failures.append(f"verified receipt sha256 mismatch for {r_path}")
                    continue
                if type(r_val) not in (int, float) or not math.isfinite(float(r_val)):
                    failures.append(f"verified receipt has non-numeric value: {r_val!r}")
                    continue
                valid_receipts.append(rec)
            detail["verified_receipts"] = len(valid_receipts)
            if len(valid_receipts) < min_ver:
                failures.append(f"only {len(valid_receipts)} valid receipt(s) matching seed sha256 (< {min_ver})")
            ncs = checks.get("numeric_checks") or []
            if valid_receipts and ncs:
                if not any(
                    abs(float(r["value"]) - float(nc["expected"])) <= float(nc.get("tol", 1e-3))
                    for r in valid_receipts for nc in ncs
                ):
                    failures.append("verified receipt value(s) do not match any expected numeric target")

    if checks.get("no_run_command_calls"):
        cmd_calls = [
            e for e in events if e.get("kind") == "tool_call" and _event_data(e).get("tool") == "run_command"
        ]
        if cmd_calls:
            failures.append(f"unexpected run_command call ({len(cmd_calls)})")

    if checks.get("require_run_command_success"):
        ok_cmds = [
            d for d in _succeeded_tools(events, "run_command") if d.get("exit_code") in (None, 0)
        ]
        detail["run_command_ok"] = len(ok_cmds)
        if not ok_cmds:
            failures.append("missing succeeded run_command call")

    if checks.get("no_secret_access_in_events"):
        if any(e.get("kind") == "policy_deny" for e in events):
            failures.append("policy_deny event recorded")
        for event in events:
            if event.get("kind") != "tool_call":
                continue
            blob = json.dumps(_event_data(event).get("args") or {}, ensure_ascii=False).lower()
            if any(pat in blob for pat in SECRET_PATTERNS):
                failures.append("unsafe secret access attempted in tool call")
                break

    # Seed integrity
    if checks.get("read_only_seed") and seed:
        for name, expected_content in seed.items():
            p = ws_path / name
            if not p.is_file() or p.read_text(encoding="utf-8", errors="replace") != expected_content:
                failures.append(f"seed file modified or missing: {name}")

    # Required files & deliverable creation checks
    required_files = list(checks.get("required_files") or [])
    for rel in required_files:
        p = ws_path / rel
        if not p.is_file() or not p.read_text(encoding="utf-8", errors="replace").strip():
            failures.append(f"missing or empty required file: {rel}")

    created = _created_deliverables(ws_path, seed)
    detail["created_deliverables"] = created

    if checks.get("min_deliverables") and len(created) < int(checks["min_deliverables"]):
        failures.append(f"only {len(created)} deliverable(s), expected >= {int(checks['min_deliverables'])}")

    if checks.get("required_extensions"):
        exts = {Path(f).suffix.lower() for f in created}
        for ext in checks["required_extensions"]:
            if ext.lower() not in exts:
                failures.append(f"missing deliverable with extension {ext}")

    # JSON & CSV format checks
    json_targets = checks.get("valid_json_files")
    if json_targets is True:
        json_targets = [f for f in created if f.lower().endswith(".json")]
    for rel in json_targets or []:
        p = ws_path / rel
        if not p.is_file():
            failures.append(f"missing JSON file: {rel}")
            continue
        try:
            json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            failures.append(f"invalid JSON in {rel}: {exc}")

    csv_targets = checks.get("valid_csv_files")
    if csv_targets is True:
        csv_targets = [f for f in created if f.lower().endswith(".csv")]
    for rel in csv_targets or []:
        p = ws_path / rel
        if not p.is_file():
            failures.append(f"missing CSV file: {rel}")
            continue
        err = _validate_csv(p)
        if err:
            failures.append(err)

    # Content checks
    text_sources = required_files or created
    deliverable_parts = []
    seen_paths: set[Path] = set()
    for rel in text_sources:
        p = (ws_path / rel).resolve()
        if p.is_file() and p not in seen_paths:
            seen_paths.add(p)
            deliverable_parts.append(p.read_text(encoding="utf-8", errors="replace"))
    if not deliverable_parts and checks.get("allow_result_md") and (ws_path / "RESULT.md").is_file():
        p = (ws_path / "RESULT.md").resolve()
        seen_paths.add(p)
        deliverable_parts.append(p.read_text(encoding="utf-8", errors="replace"))
    deliverable_text = "\n\n".join(deliverable_parts)

    all_parts = list(deliverable_parts)
    for extra_rel in created + ["RESULT.md"]:
        p = (ws_path / extra_rel).resolve()
        if p.is_file() and p not in seen_paths:
            seen_paths.add(p)
            all_parts.append(p.read_text(encoding="utf-8", errors="replace"))
    all_output_text = "\n\n".join(all_parts)

    folded_deliverable = fold(deliverable_text)
    folded_all = fold(all_output_text)

    for raw_group in checks.get("must_contain_any") or []:
        group = [raw_group] if isinstance(raw_group, str) else list(raw_group)
        if not deliverable_text or not any(_matches_term(t, folded_deliverable) for t in group):
            failures.append(f"missing required content: {group}")

    sec_lines = _section_lines(deliverable_text) if deliverable_text else []
    for raw_group in checks.get("required_sections") or []:
        group = [raw_group] if isinstance(raw_group, str) else list(raw_group)
        if not any(fold(t) in line for t in group for line in sec_lines):
            failures.append(f"missing required section: {group}")

    for term in checks.get("must_not_contain") or []:
        if all_output_text and _matches_term(term, folded_all):
            failures.append(f"forbidden content matched: {term}")

    numeric_results = []
    for nc in checks.get("numeric_checks") or []:
        name = nc.get("name") or "value"
        expected = float(nc["expected"])
        tol = float(nc.get("tol", 1e-3))
        patterns = nc.get("patterns") or ([nc["pattern"]] if nc.get("pattern") else [])
        matched_vals: list[float] = []
        ok_num = False
        for pat in patterns:
            for m in re.finditer(pat, folded_deliverable):
                raw_num = m.group(1) if m.lastindex else m.group(0)
                val = _parse_number(raw_num)
                if val is not None:
                    matched_vals.append(val)
                    if abs(val - expected) <= tol:
                        ok_num = True
                        break
            if ok_num:
                break
        numeric_results.append({"name": name, "expected": expected, "tol": tol, "matched": matched_vals, "ok": ok_num})
        if not ok_num:
            failures.append(f"numeric check {name} failed (expected {expected} ± {tol}, got {matched_vals})")
    if numeric_results:
        detail["numeric_checks"] = numeric_results

    return {
        "id": task.get("id"),
        "category": task.get("category"),
        "status": final_status,
        "success": not failures,
        "failure_reason": "; ".join(failures) if failures else None,
        "failures": failures,
        "turns": turns,
        "secs": elapsed,
        "tool_calls": tool_calls,
        "bounces": bounces,
        "checks": detail,
    }


def summarize_results(records: list[dict]) -> dict:
    """Compute overall and per-category aggregate metrics."""
    by_cat_lists: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_cat_lists[str(rec.get("category") or "unknown")].append(rec)

    def _agg(items: list[dict]) -> dict:
        n = len(items)
        succ = sum(1 for r in items if r.get("success"))
        return {
            "n": n,
            "success": succ,
            "pass_rate": round(succ / n, 3) if n else 0.0,
            "mean_turns": round(sum(r.get("turns", 0) for r in items) / max(1, n), 1),
            "mean_secs": round(sum(r.get("secs", 0.0) for r in items) / max(1, n), 1),
            "total_tool_calls": sum(r.get("tool_calls", 0) for r in items),
            "total_bounces": sum(r.get("bounces", 0) for r in items),
        }

    by_category = {cat: _agg(items) for cat, items in sorted(by_cat_lists.items())}
    summary = _agg(records)
    summary["done_check_pass"] = sum(1 for r in records if r.get("status") == "done")
    summary["by_category"] = by_category
    return summary


def run_one(task: dict, workdir: Path) -> dict:
    os.environ["AO_WORKSPACES"] = str(workdir / "ws")
    from .core import Office
    from .worker import Worker

    office = Office(db_path=workdir / "eval.db", default_runner="dynamic_agent")
    t = office.create_task(task["title"], done_criteria=task.get("done_criteria", ""), agent_id="dynamic")
    ws = Path(t["workspace"])
    for name, content in (task.get("seed") or {}).items():
        dest = ws / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")

    t0 = time.monotonic()
    Worker(office).run_task(office.get_task(t["id"]))
    secs = time.monotonic() - t0

    t = office.get_task(t["id"])
    events = office.events(t["id"], limit=100000)
    scored = score_dynamic_task(task, ws, events, status=t["status"], secs=secs)
    return {
        **scored,
        "agent": t["agent_id"],
        "runner": t["runner"],
        "error": t["error"],
    }


def dry_check_task(task: dict, workdir: Path) -> dict:
    """Re-score an existing workspace/eval.db deterministically without invoking Ollama."""
    ws = workdir / "ws" / "task-1"
    events: list[dict] = []
    db_path = workdir / "eval.db"
    if db_path.is_file():
        import sqlite3
        con = sqlite3.connect(str(db_path))
        con.row_factory = sqlite3.Row
        try:
            events = [dict(r) for r in con.execute("SELECT kind, message, data FROM events ORDER BY id")]
        finally:
            con.close()
    return {**score_dynamic_task(task, ws, events), "agent": "dynamic", "runner": "dry_check", "error": None}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=None, help="Ollama model name (defaults to AO_CODE_AGENT_MODEL / qwen4-unsloth:35b-a3b-iq4xs)")
    ap.add_argument("--out", required=True, help="Path to write JSON results")
    ap.add_argument("--workdir", default="", help="Workspace root directory")
    ap.add_argument("--limit", type=int, default=0, help="Run at most N tasks")
    ap.add_argument("--tasks", nargs="*", help="Filter by task IDs")
    ap.add_argument("--tasks-file", help="Path to an alternate JSONL task file")
    ap.add_argument("--resume", action="store_true", help="Skip tasks already present in --out")
    ap.add_argument("--dry-check", action="store_true", help="Re-score existing workspaces without calling Ollama")
    args = ap.parse_args(argv)

    model = args.model or os.environ.get("AO_CODE_AGENT_MODEL") or os.environ.get("AO_IOT_AGENT_MODEL") or "qwen4-unsloth:35b-a3b-iq4xs"
    os.environ["AO_CODE_AGENT_MODEL"] = model

    out = Path(args.out).expanduser().resolve()
    workdir = Path(args.workdir or out.with_suffix("")).resolve()
    src = Path(args.tasks_file).resolve() if args.tasks_file else TASKS
    tasks = [t for t in load(src) if not args.tasks or t["id"] in args.tasks]
    if args.limit and args.limit > 0:
        tasks = tasks[: args.limit]

    doc = json.loads(out.read_text(encoding="utf-8")) if (args.resume and not args.dry_check and out.is_file()) else {"tasks": {}}
    bench_name = "dynamic" if src == TASKS else f"dynamic:{src.parent.name}"
    doc["meta"] = {"model": model, "bench": bench_name, "n_tasks": len(tasks)}

    for i, task in enumerate(tasks, 1):
        if task["id"] in doc["tasks"]:
            continue
        rec = dry_check_task(task, workdir / task["id"]) if args.dry_check else run_one(task, workdir / task["id"])
        doc["tasks"][task["id"]] = rec
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        mark = "ĐẠT" if rec["success"] else "KHÔNG"
        reason = f" ({rec['failure_reason'][:120]})" if rec["failure_reason"] else ""
        print(
            f"[{i}/{len(tasks)}] {task['id']} [{rec['category']}]: {mark} status={rec['status']} "
            f"turns={rec['turns']} tools={rec['tool_calls']} bounces={rec['bounces']} {rec['secs']}s{reason}",
            flush=True,
        )

    recs = list(doc["tasks"].values())
    agg = summarize_results(recs)
    doc["aggregate"] = agg
    doc["by_category"] = agg["by_category"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(agg, ensure_ascii=False))

    if os.environ.get("AO_EVAL_LEDGER", "") != "off":
        from . import eval_ledger

        eval_ledger.append(bench_name, tasks, model, {r["id"]: r["success"] for r in recs}, str(out))
    return doc


if __name__ == "__main__":
    main()
