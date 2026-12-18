"""Fast, deterministic Repo-Map & Python AST symbol index for Agent Office CLI.

Inspired by Aider's RepoMap: gives local 16k-context models an immediate 1-call overview of
large repositories (files + top-level classes/functions) so they spend fewer turns exploring
before making targeted edits. Pure stdlib, respects common ignore dirs, strictly bounded output.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Any

_SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build",
    ".ao_sessions", ".ao_checkpoints", ".ao_worktrees", ".ao_screenshots",
}
_CODE_EXTS = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".c", ".cpp", ".h", ".hpp", ".md", ".toml", ".json", ".yaml", ".yml"}


def _python_symbols(path: Path, max_syms: int = 12) -> list[str]:
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        if len(src) > 200_000:
            return []
        tree = ast.parse(src)
    except (OSError, SyntaxError, ValueError):
        return []
    syms: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("__")][:4]
            sig = f"class {node.name}({', '.join(methods)})" if methods else f"class {node.name}"
            syms.append(sig)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            syms.append(f"def {node.name}")
        if len(syms) >= max_syms:
            break
    return syms


def build_repo_map(
    repo: Path,
    *,
    subdir: str = "",
    query: str = "",
    max_files: int = 60,
    max_chars: int = 4000,
) -> dict[str, Any]:
    """Build a compact repository structure + AST symbol map."""
    root = Path(repo).resolve()
    base = (root / subdir).resolve() if subdir else root
    if base != root and root not in base.parents:
        return {"ok": False, "error": "subdir escapes repository root"}
    if not base.is_dir():
        return {"ok": False, "error": f"Directory not found: {subdir or '.'}"}

    q_terms = [t.lower() for t in (query or "").split() if len(t) >= 2]
    candidates: list[tuple[int, str, Path]] = []

    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS and not d.startswith("."))
        for fname in sorted(filenames):
            p = Path(dirpath) / fname
            if p.suffix.lower() not in _CODE_EXTS:
                continue
            rel = p.relative_to(root).as_posix()
            score = 0
            if q_terms:
                low = rel.lower()
                score = sum(3 for t in q_terms if t in low)
            if p.suffix == ".py":
                score += 1
            candidates.append((score, rel, p))
            if len(candidates) >= 2000:
                break
        if len(candidates) >= 2000:
            break

    # Prioritize query matches, then shorter paths (top-level modules first)
    candidates.sort(key=lambda item: (-item[0], item[1].count("/"), item[1]))
    lines: list[str] = []
    used = 0
    shown = 0
    for _, rel, p in candidates[:max_files]:
        syms = _python_symbols(p) if p.suffix == ".py" else []
        entry = f"{rel}: {', '.join(syms)}" if syms else rel
        if used + len(entry) + 1 > max_chars:
            break
        lines.append(entry)
        used += len(entry) + 1
        shown += 1

    return {
        "ok": True,
        "root": str(root),
        "total_scanned": len(candidates),
        "files_shown": shown,
        "map": "\n".join(lines),
    }


def edit_pace_nudge(turn: int, max_turns: int, files_edited: int, *, read_only: bool = False) -> str | None:
    """Return a concise budget nudge if >=60% of a coding run's turns passed with zero edits."""
    if read_only or files_edited > 0 or max_turns < 12:
        return None
    if turn >= int(max_turns * 0.6):
        return (
            f"Budget notice: {turn}/{max_turns} turns used with 0 file edits so far. "
            "Stop broad exploration — focus on the target file, apply your fix, and run verification now."
        )
    return None
