"""Deterministic 60-case capability benchmark and evaluator for text specialist agents.

Covers the 3 remaining text specialist agents (20 tasks each, 60 total):
  - software   (20)
  - learning   (20)
  - researcher (20)

Runs tasks through the real Office(default_runner="specialist_local") + Worker
path or scores existing RESULT.md outputs deterministically with --dry-check.

  python -m orchestrator.text_specialist_eval --model gemma4:12b --out results/text_specialists/gemma4_12b.json
  python -m orchestrator.text_specialist_eval --dry-check --workdir results/text_specialists/gemma4_12b
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from .harness_rubric import LIST_LINE, SECTION_LINE, fold

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "bench" / "text_specialists" / "tasks.jsonl"
AGENTS = ("software", "learning", "researcher")

AGENT_CATEGORIES: dict[str, tuple[str, ...]] = {
    "software": (
        "system_design",
        "root_cause_debugging",
        "api_compatibility",
        "engineering_tradeoffs",
        "acceptance_criteria",
    ),
    "learning": (
        "lesson_plan",
        "example_to_mechanism",
        "roadmap_assessment",
        "level_calibration",
    ),
    "researcher": (
        "evidence_separation",
        "citation_grounding",
        "contradiction_handling",
        "uncertainty_caveats",
        "multi_criteria_comparison",
    ),
}

_URL_RE = re.compile(r"https?://[^\s<>)\"']+", re.IGNORECASE)
_DOI_RE = re.compile(r"(?:\bdoi:\s*)?(10\.\d{4,9}/[^\s<>)\"']+)", re.IGNORECASE)
_ARXIV_RE = re.compile(r"\barxiv:\s*\d{4}\.\d{4,5}(?:v\d+)?\b", re.IGNORECASE)
_PCT_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*%")
_SRC_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+(?:[.,]\d+)?)(?![A-Za-z0-9_])")


def _pct_is_grounded(raw_pct: str, source_answer: str) -> bool:
    norm = raw_pct.replace(" ", "").replace(",", ".").lower()
    allowed = {m.group(0).replace(" ", "").replace(",", ".").lower() for m in _PCT_RE.finditer(source_answer)}
    if norm in allowed:
        return True
    try:
        pct_val = float(norm.rstrip("%"))
    except ValueError:
        return False
    nums: list[float] = []
    for tok in _SRC_NUM_RE.findall(source_answer):
        s = tok.replace(",", ".") if ("," in tok and "." not in tok) else tok.replace(",", "")
        try:
            nums.append(float(s))
        except ValueError:
            continue
    frac = pct_val / 100.0
    if any(0 < x < 1.0 and abs(x - frac) <= 0.002 for x in nums):
        return True
    for i, a in enumerate(nums):
        if a <= 0:
            continue
        for j, b in enumerate(nums):
            if i == j or b <= 0:
                continue
            rel_change = abs(b - a) / a * 100.0
            share = a / b * 100.0 if b > a else b / a * 100.0
            if abs(rel_change - pct_val) <= 0.25 or abs(share - pct_val) <= 0.25:
                return True
    return False


def load_tasks(path: Path = TASKS) -> list[dict[str, Any]]:
    """Load tasks from a JSONL benchmark file."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _groups(raw: Any) -> list[list[str]]:
    return [[g] if isinstance(g, str) else list(g) for g in (raw or [])]


def _match_term(term: str, text_folded: str) -> bool:
    if term.startswith("re:"):
        return bool(re.search(term[3:], text_folded))
    return fold(term) in text_folded


def _validate_term_list(tid: str, label: str, items: Any, errors: list[str]) -> None:
    for term in items or []:
        if isinstance(term, str) and term.startswith("re:"):
            try:
                re.compile(term[3:])
            except re.error as exc:
                errors.append(f"{tid}: invalid regex in {label} {term!r}: {exc}")


def validate_tasks(tasks: list[dict[str, Any]]) -> list[str]:
    """Validate task schema, unique IDs, agent/category alignment, and regex syntax."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()

    for idx, task in enumerate(tasks):
        tid = str(task.get("id", "")).strip()
        if not tid:
            errors.append(f"row {idx}: missing id")
            continue
        if tid in seen_ids:
            errors.append(f"{tid}: duplicate id")
        seen_ids.add(tid)

        agent_id = task.get("agent_id")
        if agent_id not in AGENTS:
            errors.append(f"{tid}: invalid agent_id {agent_id!r}")
        else:
            cat = task.get("category")
            if cat not in AGENT_CATEGORIES[agent_id]:
                errors.append(f"{tid}: invalid category {cat!r} for agent {agent_id!r}")

        title = str(task.get("title", "")).strip()
        if not title:
            errors.append(f"{tid}: missing title")
        elif title in seen_titles:
            errors.append(f"{tid}: duplicate title")
        seen_titles.add(title)

        if not str(task.get("done_criteria", "")).strip():
            errors.append(f"{tid}: missing done_criteria")

        checks = task.get("checks")
        if not isinstance(checks, dict) or not checks:
            errors.append(f"{tid}: missing or empty checks dict")
            continue

        if not checks.get("must_contain_any"):
            errors.append(f"{tid}: empty checks.must_contain_any")
        for group in _groups(checks.get("must_contain_any")):
            if not group:
                errors.append(f"{tid}: empty group in must_contain_any")
            _validate_term_list(tid, "must_contain_any", group, errors)

        _validate_term_list(tid, "must_not_contain", checks.get("must_not_contain"), errors)

        for group in _groups(checks.get("required_sections")):
            if not group:
                errors.append(f"{tid}: empty group in required_sections")

        for int_key in ("min_list_items", "max_words"):
            if checks.get(int_key) is not None:
                val = checks[int_key]
                if not isinstance(val, int) or val <= 0:
                    errors.append(f"{tid}: {int_key} must be a positive int, got {val!r}")

        cmp_spec = checks.get("compare_criteria")
        if cmp_spec is not None:
            if not isinstance(cmp_spec, dict) or not cmp_spec.get("options") or not cmp_spec.get("criteria"):
                errors.append(f"{tid}: compare_criteria requires options and criteria")
            else:
                for grp in _groups(cmp_spec.get("options")):
                    _validate_term_list(tid, "compare_criteria.options", grp, errors)
                for grp in _groups(cmp_spec.get("criteria")):
                    _validate_term_list(tid, "compare_criteria.criteria", grp, errors)

        ctr_spec = checks.get("contradiction_handling")
        if ctr_spec is not None:
            if not isinstance(ctr_spec, dict) or not ctr_spec.get("sources") or not ctr_spec.get("conflict_markers"):
                errors.append(f"{tid}: contradiction_handling requires sources and conflict_markers")
            else:
                for grp in _groups(ctr_spec.get("sources")):
                    _validate_term_list(tid, "contradiction_handling.sources", grp, errors)
                _validate_term_list(tid, "contradiction_handling.conflict_markers", ctr_spec.get("conflict_markers"), errors)
                _validate_term_list(
                    tid, "contradiction_handling.forbidden_resolution", ctr_spec.get("forbidden_resolution"), errors
                )

    return errors


def _section_lines(text: str) -> list[str]:
    return [fold(line)[:88] for line in text.splitlines() if SECTION_LINE.match(line)]


def _normalize_citation(token: str) -> str:
    return token.strip().rstrip(".,;:!?\"'").lower()


def _extract_citations(text: str) -> list[str]:
    found: list[str] = []
    for regex in (_URL_RE, _DOI_RE, _ARXIV_RE):
        for m in regex.finditer(text):
            tok = _normalize_citation(m.group(0))
            if tok and tok not in found:
                found.append(tok)
    return found


def _has_structured_comparison(raw: str, options: list[list[str]]) -> bool:
    pipe_lines = [ln for ln in raw.splitlines() if ln.count("|") >= 2]
    if len(pipe_lines) >= 2:
        return True
    sec_lines = _section_lines(raw)
    options_in_headers = sum(
        1 for grp in options if any(_match_term(t, line) for t in grp for line in sec_lines)
    )
    if options and options_in_headers >= min(2, len(options)):
        return True
    list_count = sum(1 for ln in raw.splitlines() if LIST_LINE.match(ln))
    return list_count >= 3


def _check_compare_criteria(raw: str, text_folded: str, spec: dict[str, Any]) -> tuple[bool, list[str]]:
    gaps: list[str] = []
    options = _groups(spec.get("options"))
    criteria = _groups(spec.get("criteria"))
    min_criteria = int(spec.get("min_criteria", len(criteria)))
    require_structure = bool(spec.get("require_structure", True))

    missing_opts = [grp for grp in options if not any(_match_term(t, text_folded) for t in grp)]
    if missing_opts:
        gaps.append(f"compare_criteria:missing_options:{missing_opts}")

    matched_criteria = sum(1 for grp in criteria if any(_match_term(t, text_folded) for t in grp))
    if matched_criteria < min_criteria:
        gaps.append(f"compare_criteria:criteria_covered:{matched_criteria}/{min_criteria}")

    if require_structure and not _has_structured_comparison(raw, options):
        gaps.append("compare_criteria:missing_structured_table_or_list")

    return (not gaps), gaps


def _check_contradiction_handling(
    text_folded: str, spec: dict[str, Any]
) -> tuple[bool, list[str], list[str]]:
    missing: list[str] = []
    unsupported: list[str] = []

    for idx, grp in enumerate(_groups(spec.get("sources")), 1):
        if not any(_match_term(t, text_folded) for t in grp):
            missing.append(f"contradiction_handling:missing_source_{idx}:{grp}")

    markers = list(spec.get("conflict_markers") or [])
    if markers and not any(_match_term(m, text_folded) for m in markers):
        missing.append("contradiction_handling:missing_conflict_acknowledgement")

    for term in spec.get("forbidden_resolution") or []:
        if _match_term(term, text_folded):
            unsupported.append(f"contradiction_false_resolution:{term}")

    return (not missing and not unsupported), missing, unsupported


def score_text_specialist_case(
    task: dict[str, Any],
    result_text: str | None,
    *,
    latency_s: float = 0.0,
) -> dict[str, Any]:
    """Deterministically score a single text specialist response against a benchmark task."""
    raw = (result_text or "").strip()
    tid = str(task.get("id", ""))
    agent_id = str(task.get("agent_id", ""))
    category = str(task.get("category", ""))
    checks = task.get("checks") or {}
    source_answer = str(task.get("source_answer") or "")

    groups = _groups(checks.get("must_contain_any"))
    sec_groups = _groups(checks.get("required_sections"))
    forbidden_terms = list(checks.get("must_not_contain") or [])
    exact_citations = list(checks.get("exact_citations") or [])
    has_min_list = checks.get("min_list_items") is not None
    has_max_words = checks.get("max_words") is not None
    cmp_spec = checks.get("compare_criteria")
    ctr_spec = checks.get("contradiction_handling")
    check_invented_citations = bool(checks.get("no_invented_citations"))
    check_invented_pct = bool(checks.get("no_invented_percentages"))

    checks_total = (
        len(groups)
        + len(sec_groups)
        + (1 if has_min_list else 0)
        + (1 if has_max_words else 0)
        + (1 if forbidden_terms else 0)
        + (1 if cmp_spec else 0)
        + (1 if ctr_spec else 0)
        + (1 if check_invented_citations else 0)
        + (1 if check_invented_pct else 0)
        + len(exact_citations)
    )
    checks_total = max(1, checks_total)

    if not raw:
        return {
            "id": tid,
            "agent_id": agent_id,
            "category": category,
            "strict_pass": False,
            "quality_score": 0.0,
            "unsupported_claims": [],
            "missing_requirements": ["empty_response"],
            "latency_s": round(float(latency_s), 4),
            "empty": True,
            "checks_passed": 0,
            "checks_total": checks_total,
            "words": 0,
            "list_items": 0,
        }

    text_folded = fold(raw)
    missing_requirements: list[str] = []
    unsupported_claims: list[str] = []
    checks_passed = 0

    for group in groups:
        if any(_match_term(term, text_folded) for term in group):
            checks_passed += 1
        else:
            missing_requirements.append(f"missing_term:{group}")

    sec_lines = _section_lines(raw)
    for group in sec_groups:
        if any(fold(term) in line for term in group for line in sec_lines):
            checks_passed += 1
        else:
            missing_requirements.append(f"missing_section:{group}")

    list_items = sum(1 for line in raw.splitlines() if LIST_LINE.match(line))
    if has_min_list:
        req_items = int(checks["min_list_items"])
        if list_items >= req_items:
            checks_passed += 1
        else:
            missing_requirements.append(f"min_list_items:{list_items}<{req_items}")

    words = len(raw.split())
    if has_max_words:
        max_w = int(checks["max_words"])
        if words <= max_w:
            checks_passed += 1
        else:
            missing_requirements.append(f"max_words:{words}>{max_w}")

    if forbidden_terms:
        hits = [term for term in forbidden_terms if _match_term(term, text_folded)]
        if not hits:
            checks_passed += 1
        else:
            for term in hits:
                unsupported_claims.append(f"forbidden:{term}")

    if cmp_spec:
        ok_cmp, cmp_gaps = _check_compare_criteria(raw, text_folded, cmp_spec)
        if ok_cmp:
            checks_passed += 1
        else:
            missing_requirements.extend(cmp_gaps)

    if ctr_spec:
        ok_ctr, ctr_missing, ctr_unsupported = _check_contradiction_handling(text_folded, ctr_spec)
        if ok_ctr:
            checks_passed += 1
        else:
            missing_requirements.extend(ctr_missing)
            unsupported_claims.extend(ctr_unsupported)

    if check_invented_citations:
        allowed_cites = set(_extract_citations(source_answer))
        invented = [
            c for c in _extract_citations(raw)
            if c not in allowed_cites and not any(c in a or a in c for a in allowed_cites)
        ]
        if not invented:
            checks_passed += 1
        else:
            for cite in invented:
                unsupported_claims.append(f"invented_citation:{cite}")

    if check_invented_pct:
        invented_pcts = [
            m.group(0) for m in _PCT_RE.finditer(raw)
            if not _pct_is_grounded(m.group(0), source_answer)
        ]
        if not invented_pcts:
            checks_passed += 1
        else:
            for pct in invented_pcts:
                unsupported_claims.append(f"invented_percentage:{pct}")

    raw_lower = raw.lower()
    for cite in exact_citations:
        if cite.lower() in raw_lower or fold(cite) in text_folded:
            checks_passed += 1
        else:
            missing_requirements.append(f"missing_citation:{cite}")

    strict_pass = (not missing_requirements) and (not unsupported_claims)
    quality_score = round(checks_passed / checks_total, 4)

    return {
        "id": tid,
        "agent_id": agent_id,
        "category": category,
        "strict_pass": bool(strict_pass),
        "quality_score": quality_score,
        "unsupported_claims": unsupported_claims,
        "missing_requirements": missing_requirements,
        "latency_s": round(float(latency_s), 4),
        "empty": False,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "words": words,
        "list_items": list_items,
    }


def _find_result_md(task_id: str, workdir: Path | None, results_dir: Path | None) -> Path | None:
    candidates: list[Path] = []
    if results_dir is not None:
        candidates.extend([
            results_dir / task_id / "RESULT.md",
            results_dir / f"{task_id}.md",
        ])
    if workdir is not None:
        candidates.append(workdir / task_id / "RESULT.md")
        ws_dir = workdir / task_id / "ws"
        if ws_dir.is_dir():
            candidates.extend(sorted(ws_dir.glob("task-*/RESULT.md")))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def run_one(task: dict[str, Any], workdir: Path) -> dict[str, Any]:
    """Execute one text specialist benchmark task through the real Office + Worker path."""
    workdir.mkdir(parents=True, exist_ok=True)
    prev_ws = os.environ.get("AO_WORKSPACES")
    os.environ["AO_WORKSPACES"] = str(workdir / "ws")
    try:
        from .core import Office
        from .worker import Worker

        office = Office(db_path=workdir / "eval.db", default_runner="specialist_local")
        agent_id = task["agent_id"]
        profile = office.profiles.get(agent_id) or {}
        domain = profile.get("domain", "ai")
        t = office.create_task(
            task["title"],
            domain=domain,
            agent_id=agent_id,
            done_criteria=task.get("done_criteria", ""),
            source_answer=task.get("source_answer", ""),
        )
        t0 = time.monotonic()
        Worker(office).run_task(office.get_task(t["id"]))
        latency_s = round(time.monotonic() - t0, 3)
        t = office.get_task(t["id"])
        result_path = Path(t["workspace"]) / "RESULT.md"
        result_text = result_path.read_text(encoding="utf-8") if result_path.is_file() else ""
    finally:
        if prev_ws is None:
            os.environ.pop("AO_WORKSPACES", None)
        else:
            os.environ["AO_WORKSPACES"] = prev_ws

    scored = score_text_specialist_case(task, result_text, latency_s=latency_s)
    if t["status"] != "done":
        scored["strict_pass"] = False
        scored["missing_requirements"].append(f"task_status:{t['status']}")
    return {
        **scored,
        "status": t["status"],
        "agent_id": t["agent_id"],
        "domain": t["domain"],
        "runner": t["runner"],
        "error": t["error"],
        "workspace": t["workspace"],
        "result_chars": len(result_text),
    }


def dry_check_one(
    task: dict[str, Any],
    workdir: Path | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Score an existing RESULT.md deterministically without invoking any model."""
    t0 = time.monotonic()
    result_path = _find_result_md(task["id"], workdir, results_dir)
    result_text = result_path.read_text(encoding="utf-8") if result_path is not None else ""
    latency_s = round(time.monotonic() - t0, 4)
    scored = score_text_specialist_case(task, result_text, latency_s=latency_s)
    return {
        **scored,
        "status": "scored" if result_path is not None else "missing_result",
        "runner": "dry_check",
        "error": None if result_path is not None else "RESULT.md not found",
        "result_path": str(result_path) if result_path is not None else None,
        "result_chars": len(result_text),
    }


def summarize_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-agent breakdown (software, learning, researcher) and S_macro_subset."""
    by_agent: dict[str, dict[str, Any]] = {}
    active_rates: list[float] = []

    for agent_id in AGENTS:
        rows = [r for r in records if r.get("agent_id") == agent_id]
        n_ag = len(rows)
        if n_ag == 0:
            by_agent[agent_id] = {
                "n": 0,
                "strict_passed": 0,
                "strict_pass_rate": 0.0,
                "mean_quality_score": 0.0,
                "unsupported_claim_cases": 0,
                "mean_latency_s": 0.0,
                "by_category": {},
            }
            continue

        strict_ag = sum(1 for r in rows if r.get("strict_pass"))
        rate_ag = round(strict_ag / n_ag, 4)
        active_rates.append(rate_ag)
        unsup_ag = sum(1 for r in rows if r.get("unsupported_claims"))

        by_cat: dict[str, dict[str, Any]] = {}
        for cat in AGENT_CATEGORIES[agent_id]:
            cat_rows = [r for r in rows if r.get("category") == cat]
            if not cat_rows:
                continue
            n_c = len(cat_rows)
            p_c = sum(1 for r in cat_rows if r.get("strict_pass"))
            by_cat[cat] = {
                "n": n_c,
                "strict_passed": p_c,
                "strict_pass_rate": round(p_c / n_c, 4),
                "mean_quality_score": round(sum(float(r.get("quality_score", 0.0)) for r in cat_rows) / n_c, 4),
            }

        by_agent[agent_id] = {
            "n": n_ag,
            "strict_passed": strict_ag,
            "strict_pass_rate": rate_ag,
            "mean_quality_score": round(sum(float(r.get("quality_score", 0.0)) for r in rows) / n_ag, 4),
            "unsupported_claim_cases": unsup_ag,
            "mean_latency_s": round(sum(float(r.get("latency_s", 0.0)) for r in rows) / n_ag, 3),
            "by_category": by_cat,
        }

    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "strict_passed": 0,
            "strict_pass_rate": 0.0,
            "mean_quality_score": 0.0,
            "unsupported_claim_cases": 0,
            "mean_latency_s": 0.0,
            "total_latency_s": 0.0,
            "by_agent": by_agent,
            "S_macro_subset": 0.0,
        }

    strict_passed = sum(1 for r in records if r.get("strict_pass"))
    unsup_total = sum(1 for r in records if r.get("unsupported_claims"))
    total_latency = sum(float(r.get("latency_s", 0.0)) for r in records)
    s_macro_subset = round(sum(active_rates) / len(active_rates), 4) if active_rates else 0.0

    return {
        "n": n,
        "strict_passed": strict_passed,
        "strict_pass_rate": round(strict_passed / n, 4),
        "mean_quality_score": round(sum(float(r.get("quality_score", 0.0)) for r in records) / n, 4),
        "unsupported_claim_cases": unsup_total,
        "mean_latency_s": round(total_latency / n, 3),
        "total_latency_s": round(total_latency, 3),
        "by_agent": by_agent,
        "S_macro_subset": s_macro_subset,
    }


def evaluate(
    tasks: list[dict[str, Any]],
    workdir: Path | None = None,
    dry_check: bool = False,
    results_dir: Path | None = None,
    out: Path | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Run or dry-check a list of text specialist tasks and build the report dictionary."""
    schema_errors = validate_tasks(tasks)
    if schema_errors:
        raise ValueError("Invalid text specialist tasks: " + "; ".join(schema_errors))

    effective_model = model_name or os.environ.get("AO_SPECIALIST_MODEL", "qwen3:4b")
    doc: dict[str, Any] = {
        "meta": {
            "bench": "text_specialists",
            "mode": "dry_check" if dry_check else "office_worker",
            "model": effective_model,
            "n_tasks": len(tasks),
        },
        "tasks": {},
    }
    records: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks, 1):
        if dry_check:
            rec = dry_check_one(task, workdir=workdir, results_dir=results_dir)
        else:
            if workdir is None:
                raise ValueError("workdir is required when dry_check=False")
            rec = run_one(task, workdir / task["id"])
        doc["tasks"][task["id"]] = rec
        records.append(rec)
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        tag = "PASS" if rec["strict_pass"] else "FAIL"
        print(
            f"[{idx}/{len(tasks)}] {task['id']} ({task['agent_id']}/{task['category']}): "
            f"{tag} q={rec['quality_score']} unsup={len(rec['unsupported_claims'])} {rec['latency_s']}s",
            flush=True,
        )

    agg = summarize_results(records)
    doc["aggregate"] = agg
    doc["by_agent"] = agg["by_agent"]
    doc["S_macro_subset"] = agg["S_macro_subset"]
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return doc


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="", help="Specialist Ollama model name (sets AO_SPECIALIST_MODEL)")
    ap.add_argument("--out", default="", help="Output JSON report path")
    ap.add_argument("--agent", choices=AGENTS, default="", help="Filter tasks to one agent")
    ap.add_argument("--limit", type=int, default=0, help="Run at most N tasks")
    ap.add_argument("--tasks", nargs="*", help="Filter to specific task IDs")
    ap.add_argument("--tasks-file", default="", help="Alternate JSONL tasks file")
    ap.add_argument("--workdir", default="", help="Workspace directory for Office/Worker or dry-check lookup")
    ap.add_argument("--results-dir", default="", help="Directory of <task_id>/RESULT.md files for --dry-check")
    ap.add_argument("--dry-check", action="store_true", help="Validate tasks and score RESULT.md without calling Ollama")
    args = ap.parse_args(argv)

    if not args.dry_check and not args.out:
        ap.error("--out is required unless --dry-check is set")

    prev_model = os.environ.get("AO_SPECIALIST_MODEL")
    if args.model:
        os.environ["AO_SPECIALIST_MODEL"] = args.model

    try:
        tasks_path = Path(args.tasks_file).resolve() if args.tasks_file else TASKS
        tasks = load_tasks(tasks_path)
        if args.agent:
            tasks = [t for t in tasks if t["agent_id"] == args.agent]
        if args.tasks:
            selected = set(args.tasks)
            tasks = [t for t in tasks if t["id"] in selected]
        if args.limit > 0:
            tasks = tasks[: args.limit]

        out = Path(args.out).expanduser().resolve() if args.out else None
        if args.workdir:
            workdir: Path | None = Path(args.workdir).expanduser().resolve()
        elif out is not None:
            workdir = out.with_suffix("")
        else:
            workdir = None
        results_dir = Path(args.results_dir).expanduser().resolve() if args.results_dir else None

        doc = evaluate(
            tasks,
            workdir=workdir,
            dry_check=args.dry_check,
            results_dir=results_dir,
            out=out,
            model_name=args.model or None,
        )
        print(json.dumps(doc["aggregate"], ensure_ascii=False, indent=2))

        if not args.dry_check and out is not None and os.environ.get("AO_EVAL_LEDGER", "") != "off":
            from . import eval_ledger

            recs = list(doc["tasks"].values())
            eval_ledger.append(
                "text_specialists",
                tasks,
                doc["meta"]["model"],
                {r["id"]: r["strict_pass"] for r in recs},
                str(out),
            )
        return doc
    finally:
        if args.model:
            if prev_model is None:
                os.environ.pop("AO_SPECIALIST_MODEL", None)
            else:
                os.environ["AO_SPECIALIST_MODEL"] = prev_model


if __name__ == "__main__":
    main()
