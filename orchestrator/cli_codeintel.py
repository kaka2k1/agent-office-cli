"""Code intelligence for agent_office_cli (the role of Claude Code's LSP tool), dependency-free.

Actions:
  symbols     outline of one file: classes / functions / methods / module constants with line ranges and signatures
  definition  where a symbol (name or dotted `Class.method`) is defined across the repo
  references  where a name is used (Python: real NAME tokens, so strings/comments are skipped; others: word match)
  hover       signature + first docstring paragraph of a symbol

Python uses `ast`/`tokenize` (exact). Other languages (JS/TS/Go/Rust/Java/C/C++/Shell) use declaration regexes
(best effort, marked `approximate`). Results are capped and sorted; nothing is executed.
"""
from __future__ import annotations

import ast
import io
import os
import re
import tokenize
from pathlib import Path
from typing import Any, Callable

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv", ".mypy_cache", ".ruff_cache",
             ".ao_sessions", ".ao_checkpoints", "dist", "build", ".tox"}
CODE_EXT = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".c", ".h", ".cpp", ".hpp", ".cc", ".sh"}
_DECL_RES = [
    re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*\("),
    re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)"),
    re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[\w$]+)\s*=>"),
    re.compile(r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][\w$]*)"),
    re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\("),
    re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|mod)\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:public|private|protected|static|final|\s)*\s*(?:class|interface|enum|record)\s+([A-Za-z_]\w*)"),
    re.compile(r"^\s*(?:[A-Za-z_][\w:<>*&\s]*\s+)?([A-Za-z_]\w*)\s*\([^;]*\)\s*\{\s*$"),
    re.compile(r"^\s*(?:function\s+)?([A-Za-z_]\w*)\s*\(\)\s*\{"),
]


def _iter_files(repo: Path, max_files: int = 4000, exclude: Callable[[str], bool] | None = None):
    n = 0
    for dirpath, dirnames, filenames in os.walk(repo):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for f in sorted(filenames):
            p = Path(dirpath) / f
            if p.suffix.lower() in CODE_EXT and not p.is_symlink() and not (
                    exclude and exclude(p.relative_to(repo).as_posix())):
                n += 1
                if n > max_files:
                    return
                yield p


def _read(p: Path, max_bytes: int = 1_000_000) -> str | None:
    try:
        if p.stat().st_size > max_bytes:
            return None
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _sig(node: ast.AST) -> str:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        try:
            args = ast.unparse(node.args)
        except Exception:  # noqa: BLE001
            args = "..."
        ret = f" -> {ast.unparse(node.returns)}" if getattr(node, "returns", None) is not None else ""
        pre = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        return f"{pre} {node.name}({args}){ret}"
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(b) for b in node.bases) if node.bases else ""
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    return ""


def _py_symbols(text: str) -> list[dict[str, Any]]:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return [{"error": f"SyntaxError line {exc.lineno}: {exc.msg}"}]
    out: list[dict[str, Any]] = []

    def walk(body, prefix: str, depth: int) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(node, ast.ClassDef) else ("method" if prefix else "function")
                out.append({"name": prefix + node.name, "kind": kind, "line": node.lineno,
                            "end_line": getattr(node, "end_lineno", node.lineno), "signature": _sig(node),
                            "doc": (ast.get_docstring(node) or "").split("\n\n")[0][:300]})
                if isinstance(node, ast.ClassDef) and depth < 3:
                    walk(node.body, prefix + node.name + ".", depth + 1)
            elif not prefix and isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        out.append({"name": t.id, "kind": "variable", "line": node.lineno,
                                    "end_line": getattr(node, "end_lineno", node.lineno), "signature": "", "doc": ""})
    walk(tree.body, "", 0)
    return out


def _regex_symbols(text: str) -> list[dict[str, Any]]:
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        for rx in _DECL_RES:
            m = rx.match(line)
            if m and m.group(1) not in ("if", "for", "while", "switch", "return", "catch"):
                out.append({"name": m.group(1), "kind": "declaration", "line": i, "end_line": i,
                            "signature": line.strip()[:200], "doc": "", "approximate": True})
                break
    return out


def file_symbols(path: Path) -> list[dict[str, Any]]:
    text = _read(path)
    if text is None:
        return []
    return _py_symbols(text) if path.suffix == ".py" else _regex_symbols(text)


def _rel(repo: Path, p: Path) -> str:
    return p.relative_to(repo).as_posix()


def definition(repo: Path, symbol: str, limit: int = 20,
               exclude: Callable[[str], bool] | None = None) -> list[dict[str, Any]]:
    want_last = symbol.split(".")[-1]
    hits = []
    for p in _iter_files(repo, exclude=exclude):
        text = _read(p)
        if text is None or want_last not in text:
            continue
        for s in file_symbols(p):
            if "name" not in s:
                continue
            if s["name"] == symbol or s["name"].split(".")[-1] == symbol or (
                    "." in symbol and s["name"].endswith(symbol)):
                hits.append({"path": _rel(repo, p), **s})
    hits.sort(key=lambda h: (h["kind"] == "variable", h.get("approximate", False), h["path"], h["line"]))
    return hits[:limit]


def references(repo: Path, name: str, limit: int = 200,
               exclude: Callable[[str], bool] | None = None) -> tuple[list[dict[str, Any]], int]:
    name = name.split(".")[-1]
    word = re.compile(rf"(?<![\w$]){re.escape(name)}(?![\w$])")
    refs: list[dict[str, Any]] = []
    total = 0
    for p in _iter_files(repo, exclude=exclude):
        text = _read(p)
        if text is None or name not in text:
            continue
        lines = text.splitlines()
        rel = _rel(repo, p)
        found: list[int] = []
        if p.suffix == ".py":
            try:
                for tok in tokenize.generate_tokens(io.StringIO(text).readline):
                    if tok.type == tokenize.NAME and tok.string == name:
                        found.append(tok.start[0])
            except (tokenize.TokenError, IndentationError, SyntaxError):
                found = [i for i, ln in enumerate(lines, 1) if word.search(ln)]
        else:
            found = [i for i, ln in enumerate(lines, 1) if word.search(ln)]
        for ln_no in sorted(set(found)):
            total += 1
            if len(refs) < limit:
                refs.append({"path": rel, "line": ln_no, "text": lines[ln_no - 1].strip()[:200]})
    return refs, total


def code_intel(repo: Path, action: str, *, path: str | None = None, symbol: str | None = None,
               limit: int = 50, exclude: Callable[[str], bool] | None = None) -> dict[str, Any]:
    repo = Path(repo).resolve()
    if action == "symbols":
        if not path:
            return {"ok": False, "error": "symbols needs `path`."}
        target = (repo / path).resolve()
        if not target.is_file():
            return {"ok": False, "error": f"File not found: {path}"}
        syms = file_symbols(target)
        return {"ok": True, "path": path, "symbols": syms[:300], "count": len(syms),
                "approximate": target.suffix != ".py"}
    if not symbol:
        return {"ok": False, "error": f"{action} needs `symbol`."}
    if action == "definition":
        defs = definition(repo, symbol, limit=limit, exclude=exclude)
        return {"ok": True, "symbol": symbol, "definitions": defs, "count": len(defs)}
    if action == "references":
        refs, total = references(repo, symbol, limit=max(1, limit), exclude=exclude)
        return {"ok": True, "symbol": symbol, "references": refs, "count": len(refs), "total": total,
                "truncated": total > len(refs)}
    if action == "hover":
        defs = definition(repo, symbol, limit=3, exclude=exclude)
        if not defs:
            return {"ok": True, "symbol": symbol, "found": False}
        d = defs[0]
        return {"ok": True, "symbol": symbol, "found": True, "path": d["path"], "line": d["line"],
                "signature": d.get("signature"), "doc": d.get("doc"), "kind": d.get("kind")}
    return {"ok": False, "error": f"Unknown action '{action}' (symbols|definition|references|hover)."}
