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
_CODE_EXTS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java",
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".ino",
    ".cmake", ".xml", ".urdf", ".xacro", ".sdf", ".plan", ".waypoints", ".param",
    ".kicad_sch", ".kicad_pcb", ".kicad_pro",
    ".md", ".toml", ".json", ".yaml", ".yml", ".ini",
}
_C_CPP_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".ino"}
_C_KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "else", "do", "sizeof", "typedef"}
_C_CLASS_RE = __import__("re").compile(r"^\s*(?:template\s*<[^>]*>\s*)?(class|struct|enum(?:\s+class)?)\s+([A-Za-z_]\w*)")
_C_FUNC_RE = __import__("re").compile(
    r"^\s*(?:static\s+|inline\s+|virtual\s+|constexpr\s+|extern\s+)*"
    r"[A-Za-z_][\w:<>*&\s]{1,48}?\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)\s*\([^;{}]*\)\s*(?:const\s*)?(?:override\s*)?\{"
)


def _c_cpp_symbols(path: Path, max_syms: int = 12) -> list[str]:
    """Lightweight regex-based symbol extractor for C/C++/Arduino (.ino) firmware files."""
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        if len(src) > 200_000:
            return []
    except OSError:
        return []
    syms: list[str] = []
    seen: set[str] = set()
    for line in src.splitlines():
        m = _C_CLASS_RE.match(line)
        if m:
            sig = f"{m.group(1)} {m.group(2)}"
            if sig not in seen:
                seen.add(sig)
                syms.append(sig)
        else:
            fm = _C_FUNC_RE.match(line)
            if fm:
                name = fm.group(1)
                base = name.split("::")[-1]
                if base not in _C_KEYWORDS:
                    sig = f"fn {name}"
                    if sig not in seen:
                        seen.add(sig)
                        syms.append(sig)
        if len(syms) >= max_syms:
            break
    return syms


def detect_uav_iot_stack(repo: Path) -> dict[str, Any]:
    """Detect common UAV/IoT project toolchains and suggest safe non-flashing build/check commands."""
    root = Path(repo).resolve()
    stacks: list[str] = []
    checks: list[str] = []
    if (root / "platformio.ini").is_file():
        stacks.append("platformio")
        checks.append("pio run")
    if (root / "sdkconfig").is_file() or (root / "idf_component.yml").is_file() or (
        (root / "CMakeLists.txt").is_file() and "idf.cmake" in (root / "CMakeLists.txt").read_text(encoding="utf-8", errors="ignore")[:2000]
    ):
        stacks.append("esp-idf")
        checks.append("idf.py build")
    if any(root.glob("*.ino")):
        stacks.append("arduino")
        checks.append("arduino-cli compile")
    if (root / "package.xml").is_file() and ((root / "CMakeLists.txt").is_file() or (root / "setup.py").is_file()):
        stacks.append("ros2")
        checks.append("colcon build")
    if (root / "Tools" / "autotest").is_dir() or (root / "boards").is_dir() and (root / "ROMFS").is_dir():
        stacks.append("px4-ardupilot")
        checks.append("make test")
    if any(root.glob("*.kicad_pro")):
        stacks.append("kicad")
        checks.append("kicad-cli --version")
    return {"stacks": stacks, "recommended_checks": checks}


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
        ext = p.suffix.lower()
        syms = _python_symbols(p) if ext == ".py" else (_c_cpp_symbols(p) if ext in _C_CPP_EXTS else [])
        entry = f"{rel}: {', '.join(syms)}" if syms else rel
        if used + len(entry) + 1 > max_chars:
            break
        lines.append(entry)
        used += len(entry) + 1
        shown += 1

    detected = detect_uav_iot_stack(root)
    return {
        "ok": True,
        "root": str(root),
        "total_scanned": len(candidates),
        "files_shown": shown,
        "uav_iot_stacks": detected["stacks"],
        "recommended_checks": detected["recommended_checks"],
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
