"""Deterministic context planner: rank workspace files relevant to a task before the first model call.

A local 30B model spends several 60-second turns on glob/grep just to locate files. The harness does that search
in-process (identifiers and file names from the task -> filename match + content hits + paired tests) and puts a
compact hint list (paths, line numbers, matched symbols; never file content) into the first user message. Hints grant
no read receipt: the model must still read_file before editing. AO_CLI_CONTEXT_HINTS=0 disables it.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

_SKIP_DIRS = {".git", ".ao_sessions", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv", "venv",
              "node_modules", ".tox", ".ao_checkpoints", "dist", "build"}
_TEXT_EXT = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".js", ".ts", ".tsx", ".jsx",
             ".html", ".css", ".sh", ".sql", ".csv", ".rs", ".go", ".java", ".c", ".h", ".cpp"}
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*")
_STOP = {"this", "that", "with", "from", "file", "files", "code", "test", "tests", "return", "python", "module",
         "function", "class", "should", "must", "make", "when", "then", "into", "the", "and", "for", "not", "none",
         "true", "false", "self", "repo", "task", "print", "value", "values", "list", "dict", "data", "error"}


def task_terms(task: str) -> tuple[set[str], set[str]]:
    """(strong, weak) terms: strong = file names / snake_case / CamelCase / dotted; weak = other identifiers >= 5."""
    strong: set[str] = set()
    weak: set[str] = set()
    for tok in _IDENT_RE.findall(task or ""):
        low = tok.lower()
        if len(tok) < 3 or low in _STOP:
            continue
        if "." in tok or "_" in tok or (tok[1:] != tok[1:].lower() and tok[1:] != tok[1:].upper()) or any(
                ch.isdigit() for ch in tok):
            strong.add(tok)
        elif len(tok) >= 5 and tok.isascii():
            weak.add(tok)
    return strong, weak


def rank_relevant_files(repo: Path, task: str, k: int = 5, max_files: int = 3000,
                        max_bytes: int = 200_000) -> list[dict]:
    strong, weak = task_terms(task)
    if not strong and not weak:
        return []
    names = {t.lower() for t in strong}
    stems = {t.rsplit(".", 1)[0].lower() for t in strong if "." in t} | names
    scored: list[dict] = []
    seen = 0
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
        for name in sorted(files):
            path = Path(root, name)
            if path.suffix.lower() not in _TEXT_EXT:
                continue
            seen += 1
            if seen > max_files:
                break
            rel = path.relative_to(repo).as_posix()
            score = 0.0
            why: list[str] = []
            if name.lower() in names or rel.lower() in names:
                score += 8
                why.append("tên file trong task")
            elif path.stem.lower() in stems:
                score += 5
                why.append("tên module trong task")
            try:
                if path.stat().st_size > max_bytes:
                    continue
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            hits: dict[str, list[int]] = {}
            for i, line in enumerate(lines, 1):
                for term in strong | weak:
                    if term in line:
                        hits.setdefault(term, []).append(i)
            for term, where in hits.items():
                score += (2.0 if term in strong else 0.5) + min(len(where), 5) * 0.1
            if score <= 0:
                continue
            first_lines = sorted({n for where in hits.values() for n in where[:3]})[:8]
            scored.append({"path": rel, "score": round(score, 2), "lines": first_lines,
                           "symbols": sorted(hits)[:6], "why": ", ".join(why) or "chứa symbol của task"})
    scored.sort(key=lambda r: (-r["score"], r["path"]))
    top = scored[:k]
    # Pair each chosen source file with its test file (and vice versa) when present.
    chosen = {r["path"] for r in top}
    for r in list(top):
        p = Path(r["path"])
        for cand in (p.with_name(f"test_{p.name}"), Path("tests") / f"test_{p.name}"):
            if cand.as_posix() not in chosen and (repo / cand).is_file():
                top.append({"path": cand.as_posix(), "score": 0.0, "lines": [], "symbols": [],
                            "why": f"test đi kèm {p.name}"})
                chosen.add(cand.as_posix())
    return top[: k + 2]


def context_hints_block(repo: Path, task: str, k: int = 5) -> str:
    if os.environ.get("AO_CLI_CONTEXT_HINTS", "1") == "0":
        return ""
    try:
        ranked = rank_relevant_files(repo, task, k=k)
    except (OSError, ValueError):
        return ""
    if not ranked:
        return ""
    rows = []
    for r in ranked:
        extra = f" dòng {r['lines']}" if r["lines"] else ""
        sym = f" symbol {r['symbols']}" if r["symbols"] else ""
        rows.append(f"- {r['path']} ({r['why']}){extra}{sym}")
    return ("Gợi ý ngữ cảnh (harness tự tìm theo từ khoá của task, CHƯA đọc nội dung; phải read_file trước khi sửa):\n"
            + "\n".join(rows))
