"""Spec-only adversarial tester (review round 4: ChatGPT + Gemini + Claude, after code_blind5).

Flag `AO_CLI_ADV_TESTER=1` (round-9 family, default off). When the agent calls finish after editing files, one isolated
model call sees ONLY the task text and the public signatures of the workspace's non-test Python files (no bodies, no
agent tests, no agent reasoning) and writes a few pytest tests. Each test must be preceded by `# SPEC: "<quote>"`
whose quote occurs verbatim in the task; tests without a valid quote are dropped, which keeps the tester from inventing
requirements (the main FRR risk). The tests run in a temp copy of the workspace; they are never written into the repo.

Only `failed` outcomes count against the solution; collection/import `error`s are treated as tester defects.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

ADV_TEST_FILE = "test_ao_adversarial_tmp.py"
MAX_TESTS = 5

_SYSTEM = (
    "You are an independent test author. You see a task specification and the public signatures of a Python "
    "solution, never its implementation. Write at most {n} pytest test functions that check behaviour the "
    "specification states explicitly: boundaries, empty inputs, stated error conditions, worked examples. "
    "Directly above EVERY test function write one comment line `# SPEC: \"<exact quote from the specification>\"` "
    "naming the sentence the test checks; copy the quote character for character. Do not test anything the "
    "specification does not state (no assumed error messages, no assumed types, no performance). "
    "Reply with one ```python code block containing imports and the tests only."
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def public_signatures(files: dict[str, bytes], limit: int = 6000) -> str:
    """def/class headers (+ first docstring line) of non-test .py files; bodies are never included."""
    out: list[str] = []
    for rel in sorted(files):
        p = Path(rel)
        if p.suffix != ".py" or p.name.startswith("test_") or p.name.endswith("_test.py") or "tests" in p.parts:
            continue
        try:
            tree = ast.parse(files[rel].decode("utf-8", errors="replace"))
        except SyntaxError:
            continue
        lines = [f"# module: {p.with_suffix('').as_posix().replace('/', '.')}"]

        def emit(node: Any, indent: str = "") -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_") and node.name != "__init__":
                    return
                kw = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
                lines.append(f"{indent}{kw} {node.name}({ast.unparse(node.args)}){ret}: ...")
            elif isinstance(node, ast.ClassDef):
                if node.name.startswith("_"):
                    return
                bases = ", ".join(ast.unparse(b) for b in node.bases)
                lines.append(f"{indent}class {node.name}({bases}):" if bases else f"{indent}class {node.name}:")
                for child in node.body:
                    emit(child, indent + "    ")
                return
            else:
                return
            doc = ast.get_docstring(node)
            if doc:
                lines.append(f'{indent}    """{doc.strip().splitlines()[0][:160]}"""')

        for node in tree.body:
            emit(node)
        if len(lines) > 1:
            out.append("\n".join(lines))
    return "\n\n".join(out)[:limit]


def build_messages(task_text: str, signatures: str, n: int = MAX_TESTS) -> list[dict]:
    return [
        {"role": "system", "content": _SYSTEM.format(n=n)},
        {"role": "user", "content": f"<specification>\n{task_text[:12000]}\n</specification>\n\n"
                                    f"<public_signatures>\n{signatures}\n</public_signatures>"},
    ]


def parse_tests(reply: str, task_text: str, n: int = MAX_TESTS) -> tuple[str | None, list[dict]]:
    """Return (test file source or None, kept tests [{name, quote}]). Tests whose SPEC quote is missing or not a
    verbatim (whitespace/case-normalised) substring of the task are dropped."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", reply or "", re.S)
    src = m.group(1) if m else (reply or "")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None, []
    lines = src.splitlines()
    spec = _norm(task_text)
    header: list[str] = []
    kept: list[dict] = []
    blocks: list[str] = []
    for node in tree.body:
        seg = "\n".join(lines[node.lineno - 1: node.end_lineno])
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            header.append(seg)
            continue
        if not (isinstance(node, ast.FunctionDef) and node.name.startswith("test_")):
            continue
        start = node.lineno - 1 - len(node.decorator_list)
        quote = None
        for k in range(start - 1, max(-1, start - 4), -1):
            mm = re.match(r'\s*#\s*SPEC:\s*["“](.+?)["”]\s*$', lines[k])
            if mm:
                quote = mm.group(1)
                break
        if not quote or len(_norm(quote)) < 8 or _norm(quote) not in spec:
            continue
        deco = "\n".join(lines[start: node.lineno - 1])
        new_name = "test_aoadv_" + node.name[len("test_"):]   # unique prefix: never collides with agent tests
        seg = re.sub(rf"\bdef {re.escape(node.name)}\b", f"def {new_name}", seg, count=1)
        blocks.append(f"# SPEC: \"{quote}\"\n" + (deco + "\n" if deco else "") + seg)
        kept.append({"name": new_name, "quote": quote})
        if len(kept) >= n:
            break
    if not kept:
        return None, []
    return "\n".join(header) + "\n\n\n" + "\n\n\n".join(blocks) + "\n", kept


def failing_tests(outcomes: dict[str, str] | None, kept: list[dict]) -> list[str]:
    """Names of adversarial tests that FAILED (assertion). `error`/missing outcomes are tester defects, not failures."""
    if not outcomes:
        return []
    names = {k["name"] for k in kept}
    bad = []
    for test_id, outcome in outcomes.items():
        base = test_id.rsplit("::", 1)[-1].split(".")[-1].split("[")[0]
        if base in names and outcome == "failed":
            bad.append(base)
    return sorted(set(bad))


def dispute_ok(dispute: Any, task_text: str) -> bool:
    """A SPEC_DISPUTE is valid only if it quotes the task verbatim (>= 8 normalised chars)."""
    q = _norm(str(dispute or "")).strip('"“” ')
    return len(q) >= 8 and q in _norm(task_text)


def dispute_quote(text: Any) -> str | None:
    """Extract `SPEC_DISPUTE: "<quote>"` from the agent's finish text (limitations/summary)."""
    m = re.search(r'SPEC_DISPUTE:\s*["“](.+?)["”]', str(text or ""), re.S)
    return m.group(1) if m else None
