"""Executable spec contract (round 7, phase A): examples the TASK TEXT states explicitly become harness-run checks.

Only examples whose call and expected value are literally present in the task are used (source = explicit_spec,
source_quote = the exact task line), so the contract is grounded and frozen before the first edit; nothing the model
writes can add or relax it. Values are Python literals parsed with ast.literal_eval (never eval). The candidate code
runs in a separate process under the session sandbox; the runner itself only literal_evals and calls the function.

Recognised forms (one task line may hold several):
  func(ARGS) -> EXPECTED        func(ARGS) == EXPECTED        func(ARGS) => EXPECTED
  func(ARGS) -> raise ValueError   /   func(ARGS) -> ValueError
  LITERAL -> EXPECTED           (inside a section headed by a `func(params...):` line -> func(LITERAL))
Disabled with AO_CLI_SPEC_CONTRACT=0 (or the round-7 master switch AO_CLI_R7=0).
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

MAX_EXAMPLES = 24
E4_MAX_EXAMPLES = 96
_ARROW_RE = re.compile(r"\s*(->|=>|==|→|=(?!=)|trả về|returns?)\s*")
_HEADER_RE = re.compile(r"^\s*[-*]?\s*`?([A-Za-z_]\w*)\(([^()]*)\)`?\s*(?:->\s*[^:]+)?:\s*$")
_EXC_RE = re.compile(r"(?:raises?|ném|raise)?\s*`?([A-Z]\w*(?:Error|Exception))\b")
_IDENT_RE = re.compile(r"[A-Za-z_]\w*$")


def r7_enabled(flag: str, default: str = "1") -> bool:
    """Feature flag for one round-7 feature; AO_CLI_R7=0 turns every round-7 feature off (frozen B2 baseline)."""
    if os.environ.get("AO_CLI_R7", "1") == "0":
        return False
    return os.environ.get(flag, default) != "0"


def r8_enabled(flag: str) -> bool:
    """Round-8 feature flag: off by default; AO_CLI_R8=1 turns every round-8 feature on, a per-feature flag wins
    (strict parsing: only the value "1" enables)."""
    default = "1" if os.environ.get("AO_CLI_R8", "0").strip() == "1" else "0"
    return os.environ.get(flag, default).strip() == "1"  # strict: only "1" enables ("false", "", typos stay off)


def r9_enabled(flag: str) -> bool:
    """Round-9 feature flag (round 20, ChatGPT + Gemini; ideas measured against jcode / DeepSeek Harness): off by default;
    AO_CLI_R9=1 turns every round-9 feature on, a per-feature flag wins (same strict parsing as r8_enabled)."""
    default = "1" if os.environ.get("AO_CLI_R9", "0").strip() == "1" else "0"
    return os.environ.get(flag, default).strip() == "1"


def _match_close(text: str, i: int) -> int:
    """Index just past the bracket that closes text[i] (a '(' '[' '{'), skipping string literals; -1 if unbalanced."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack: list[str] = []
    q = ""
    k = i
    while k < len(text):
        c = text[k]
        if q:
            if c == "\\":
                k += 2
                continue
            if c == q:
                q = ""
        elif c in "\"'":
            q = c
        elif c in pairs:
            stack.append(pairs[c])
        elif c in ")]}":
            if not stack or stack.pop() != c:
                return -1
            if not stack:
                return k + 1
        k += 1
    return -1


def _match_open(text: str, end: int) -> int:
    """Start index of the bracketed literal that ends at text[end-1] (a ')' ']' '}'); -1 if not found."""
    for start in range(end - 1, -1, -1):
        if text[start] in "([{" and _match_close(text, start) == end:
            return start
    return -1


def _literal(src: str) -> tuple[bool, Any]:
    try:
        return True, ast.literal_eval(src.strip())
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return False, None


def _leading_literal(rest: str) -> tuple[str, Any] | None:
    """Longest prefix of `rest` that is a Python literal (bracketed values are matched, scalars cut at a delimiter)."""
    rest = rest.lstrip()
    if not rest:
        return None
    if rest[0] in "([{":
        end = _match_close(rest, 0)
        if end < 0:
            return None
        ok, val = _literal(rest[:end])
        return (rest[:end], val) if ok else None
    if rest[0] in "\"'":
        for end in range(len(rest), 1, -1):
            if rest[end - 1] == rest[0]:
                ok, val = _literal(rest[:end])
                if ok:
                    return rest[:end], val
        return None
    m = re.match(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?|True|False|None", rest)
    if not m:
        return None
    tok = m.group(0)
    if len(rest) > len(tok) and (rest[len(tok)].isalnum() or rest[len(tok)] == "_"):
        return None
    ok, val = _literal(tok)
    return (tok, val) if ok else None


def _parse_call_args(args_src: str) -> tuple[list[str], dict[str, str]] | None:
    """Positional/keyword argument SOURCES of `f(args_src)` when every one is a literal; None otherwise."""
    full = f"f({args_src})"
    try:
        node = ast.parse(full, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call) or any(isinstance(a, ast.Starred) for a in node.args):
        return None
    pos, kw = [], {}
    for a in node.args:
        src = ast.get_source_segment(full, a) or ast.unparse(a)
        if not _literal(src)[0]:
            return None
        pos.append(src)
    for k in node.keywords:
        if k.arg is None:
            return None
        src = ast.get_source_segment(full, k.value) or ast.unparse(k.value)
        if not _literal(src)[0]:
            return None
        kw[k.arg] = src
    return pos, kw


# Do not turn a prefix such as the 1 in 1/3 into an executable answer.
_MORE_VALUE = re.compile(
    r"(?:[+*/%&|^<>×÷−]|-(?!>)|\[|\.\w|\.\.|,\s*[+\-]?\d|"
    r"(?:or|and|hoặc)\b(?!\s+[A-Za-z_]\w*\([^()]*\)\s*(?:->|=>|==|→))|if\b|[=!]=)"
)


def _expected_after(text: str, pos: int, ambiguous: list[int] | None = None) -> tuple[dict, int] | None:
    """Arrow + expected value starting at text[pos]; returns ({kind, expected|exc}, end)."""
    m = _ARROW_RE.match(text, pos)
    if not m:
        return None
    rest = text[m.end():]
    em = _EXC_RE.match(rest)
    if em and (rest.lstrip().lower().startswith(("raise", "ném")) or em.group(0).strip() == em.group(1)):
        return {"kind": "raises", "exc": em.group(1)}, m.end() + em.end()
    lit = _leading_literal(rest)
    if lit is None:
        return None
    src, _ = lit
    tail = rest[len(src):].lstrip()
    if _MORE_VALUE.match(tail):
        if ambiguous is not None:
            ambiguous.append(pos)
        return None
    off = len(rest) - len(rest.lstrip())
    return {"kind": "value", "expected": src.strip()}, m.end() + off + len(src)


def extract_examples(task: str, limit: int = MAX_EXAMPLES, *, ambiguous: list[int] | None = None) -> list[dict]:
    """Explicit input->output examples stated in the task text (grounded: each keeps its source line)."""
    out: list[dict] = []
    seen: set[tuple] = set()
    section: str | None = None
    for raw in (task or "").splitlines():
        line = raw.strip()
        hm = _HEADER_RE.match(raw)
        if hm:
            section = hm.group(1)
            continue
        i = 0
        while i < len(line) and len(out) < limit:
            # 1) func(ARGS) <arrow> EXPECTED
            m = re.compile(r"([A-Za-z_]\w*)\(").search(line, i)
            arrow = _ARROW_RE.search(line, i)
            if m and (not arrow or m.start() <= arrow.start()):
                close = _match_close(line, m.end() - 1)
                if close < 0:
                    i = m.end()
                    continue
                parsed = _parse_call_args(line[m.end():close - 1])
                exp = _expected_after(line, close, ambiguous) if parsed is not None else None
                if exp is None:
                    i = m.end()
                    continue
                spec, end = exp
                key = (m.group(1), line[m.end():close - 1], spec.get("expected") or spec.get("exc"))
                if key not in seen:
                    seen.add(key)
                    out.append({"func": m.group(1), "args": parsed[0], "kwargs": parsed[1], **spec,
                                "source": "explicit_spec", "source_quote": line[:300]})
                i = end
                continue
            # 2) LITERAL <arrow> EXPECTED inside a `func(...):` section -> func(LITERAL)
            if arrow and not section:
                # Skip an unparsed arrow without discarding later calls on this line.
                i = arrow.end()
                continue
            if arrow and section:
                left_end = arrow.start()
                while left_end > 0 and line[left_end - 1] == " ":
                    left_end -= 1
                start = _match_open(line, left_end) if left_end and line[left_end - 1] in ")]}" else -1
                is_call = start >= 0 and line[start] == "(" and bool(_IDENT_RE.search(line[:start]))
                if start >= 0 and not is_call and _literal(line[start:left_end])[0]:
                    exp = _expected_after(line, arrow.start(), ambiguous)
                    if exp is not None:
                        spec, end = exp
                        key = (section, line[start:left_end], spec.get("expected") or spec.get("exc"))
                        if key not in seen:
                            seen.add(key)
                            out.append({"func": section, "args": [line[start:left_end]], "kwargs": {}, **spec, "implicit": True,
                                        "source": "explicit_spec", "source_quote": line[:300]})
                        i = end
                        continue
                i = arrow.end()
                continue
            break
    for n, ex in enumerate(out, 1):
        ex["id"] = f"S{n}"
    return out


def locate_functions(repo: Path, names: set[str], max_files: int = 400) -> dict[str, str]:
    """Module (dotted, importable from repo root) that defines each top-level function; parsed with ast, not run."""
    found: dict[str, str] = {}
    n = 0
    for path in sorted(Path(repo).rglob("*.py")):
        rel = path.relative_to(repo)
        if any(p.startswith(".") or p in ("__pycache__", "venv", ".venv", "node_modules") for p in rel.parts):
            continue
        if rel.name.startswith("test_") or rel.name.endswith("_test.py") or "tests" in rel.parts[:-1]:
            continue
        n += 1
        if n > max_files:
            break
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError, OSError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names \
                    and node.name not in found:
                found[node.name] = ".".join(rel.with_suffix("").parts)
    return found


RUNNER = r'''
import ast, importlib, inspect, json, math, sys
sys.path.insert(0, ".")
cases = json.loads(sys.stdin.read())
def key(x):
    # Python otherwise merges False with 0 and True with 1 in mappings and sets.
    if isinstance(x, tuple):
        return ("tuple", tuple(key(v) for v in x))
    return ("bool" if isinstance(x, bool) else "value", x)

def eq(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
        except (TypeError, ValueError, OverflowError):
            return False
    if type(a) in (list, tuple) and type(a) is type(b):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return {key(k) for k in a} == {key(k) for k in b} and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
        return {key(k) for k in a} == {key(k) for k in b}
    return a == b
res = []
for c in cases:
    r = {"id": c["id"]}
    try:
        fn = getattr(importlib.import_module(c["module"]), c["func"])
        args = [ast.literal_eval(a) for a in c["args"]]
        kwargs = {k: ast.literal_eval(v) for k, v in c["kwargs"].items()}
        if c.get("implicit"):
            inspect.signature(fn).bind(*args, **kwargs)   # section-implied call that does not fit -> not applicable
    except BaseException as e:
        r.update(ok=None, error="setup: %s: %s" % (type(e).__name__, str(e)[:200])); res.append(r); continue
    try:
        got = fn(*args, **kwargs)
        if c["kind"] == "raises":
            r.update(ok=False, got=repr(got)[:300], error="no exception raised")
        else:
            exp = ast.literal_eval(c["expected"])
            r.update(ok=bool(eq(got, exp)), got=repr(got)[:300])
    except BaseException as e:
        if c["kind"] == "raises":
            names = [k.__name__ for k in type(e).__mro__]
            r.update(ok=c["exc"] in names, got="%s: %s" % (type(e).__name__, str(e)[:120]))
        else:
            r.update(ok=False, got="%s: %s" % (type(e).__name__, str(e)[:200]))
    res.append(r)
print("@@SPEC@@" + json.dumps(res))
'''


def run_examples(state: Any, examples: list[dict], timeout: int = 20) -> dict:
    """Run the frozen examples against the current workspace (sandboxed subprocess). Examples whose function does not
    exist yet are reported as `pending`, never as failures."""
    from .cli_tools import _sanitized_env, sandbox_exec_argv

    repo = Path(state.repo)
    mods = locate_functions(repo, {e["func"] for e in examples})
    cases = [{**e, "module": mods[e["func"]]} for e in examples if e["func"] in mods]
    pending = [e["id"] for e in examples if e["func"] not in mods]
    if not cases:
        return {"ran": 0, "passed": 0, "failed": [], "pending": pending}
    argv = sandbox_exec_argv(state, f"{sys.executable} -I -c {_shq(RUNNER)}")
    if isinstance(argv, dict):
        return {"ran": 0, "passed": 0, "failed": [], "pending": pending, "error": argv.get("error")}
    try:
        proc = subprocess.run(argv, cwd=repo, env=_sanitized_env(repo), input=json.dumps(cases), text=True,
                              capture_output=True, timeout=timeout, start_new_session=True)
        line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("@@SPEC@@")), "")
        results = json.loads(line[len("@@SPEC@@"):]) if line else []
    except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
        return {"ran": 0, "passed": 0, "failed": [], "pending": pending, "error": f"{type(exc).__name__}"}
    by_id = {e["id"]: e for e in cases}
    # A missing or duplicate result cannot stand in for another example.
    if (proc.returncode or not isinstance(results, list) or len(results) != len(cases)
            or any(not isinstance(r, dict) or r.get("id") != c["id"] for r, c in zip(results, cases))):
        return {"ran": 0, "passed": 0, "failed": [], "pending": [e["id"] for e in examples],
                "error": "incomplete_example_results"}
    failed = []
    for r in results:
        if r.get("ok") is False:
            e = by_id[r["id"]]
            call = f"{e['func']}({', '.join(e['args'] + [f'{k}={v}' for k, v in e['kwargs'].items()])})"
            want = f"raise {e['exc']}" if e["kind"] == "raises" else e["expected"]
            failed.append({"id": r["id"], "call": call[:300], "expected": want[:300], "got": r.get("got") or r.get("error"),
                           "source_quote": e["source_quote"][:200]})
        elif r.get("ok") is None:
            pending.append(r["id"])
    return {"ran": len(results), "passed": sum(1 for r in results if r.get("ok") is True), "failed": failed,
            "pending": pending}


def _shq(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


# ---------------------------------------------------------------------------------------------------------------
# Requirement -> evidence coverage (round 7, phase A gate 2)
# ---------------------------------------------------------------------------------------------------------------
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.{8,})$")
_TESTMAP_RE = re.compile(r"\bR(\d{1,2})\s*[:=-]\s*([^;\n]+)")
_TESTNAME_RE = re.compile(r"\btest_\w+")


def extract_requirements(task: str, lo: int = 2, hi: int = 16) -> list[dict]:
    """Bullet clauses of the task (each a requirement Rk, quoted verbatim). Outside [lo, hi] -> [] (gate off)."""
    reqs = []
    for raw in (task or "").splitlines():
        m = _BULLET_RE.match(raw)
        if m:
            reqs.append({"id": f"R{len(reqs) + 1}", "text": m.group(1).strip()[:400]})
    return reqs if lo <= len(reqs) <= hi else []


def requirements_block(reqs: list[dict]) -> str:
    if not reqs:
        return ""
    body = "\n".join(f"{r['id']}: {r['text']}" for r in reqs)
    return ("<requirements>\n" + body + "\n</requirements>\nMỗi Rk phải có ít nhất một test (def test_...) khẳng định "
            "đúng nội dung của nó, kể cả edge case nêu trong câu. Khi finish, ghi `verification` dạng "
            "\"R1: test_a, test_b; R2: test_c; ...\" (harness kiểm tra tên test có thật).")


# R8 P7 (round 19): boundary-test hints for hard logical clauses in the task text. Hint only: no extra model call, never
# blocks finish, never invents expected outputs (the clause itself is quoted verbatim as the oracle).
_BOUNDARY_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("iff", re.compile(r"khi và chỉ khi|\bif and only if\b|\biff\b", re.I),
     "test CẢ HAI chiều: trường hợp thoả điều kiện và trường hợp gần thoả nhưng KHÔNG thoả"),
    ("only_if", re.compile(r"(?<!và )\bchỉ khi\b|\bonly if\b|\bchỉ\s+(?:được|có)\b", re.I),
     "test trường hợp điều kiện KHÔNG được đáp ứng"),
    ("unless", re.compile(r"ngoại trừ|\btrừ khi\b|\bunless\b|\bexcept\b|\briêng\b", re.I),
     "test ca thường, ca ngoại lệ và ca sát ranh giới ngoại lệ"),
    ("exact", re.compile(r"đúng bằng|chính xác|\bexactly\b|liên tiếp|consecutive", re.I),
     "test ca khớp chính xác và ca lệch một phần tử (thiếu/thừa/không liên tiếp)"),
    ("empty", re.compile(r"\brỗng\b|\bempty\b|\{\}|\[\]", re.I),
     "test input/container rỗng ở cấp cao nhất VÀ lồng bên trong"),
    ("raise", re.compile(r"\braise\b|\b\w+Error\b|không hợp lệ|invalid", re.I),
     "test từng ca lỗi bằng pytest.raises(<đúng loại lỗi>)"),
    ("bounds", re.compile(r"ít nhất|tối đa|tối thiểu|at least|at most|>=|<=|≥|≤", re.I),
     "test biên −1 / đúng biên / +1"),
    ("order", re.compile(r"không phụ thuộc thứ tự|bất kỳ thứ tự|any order|order-independent|theo thứ tự", re.I),
     "test với thứ tự đầu vào bị đảo"),
)
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.;!?])\s+|\n+")


def boundary_hints(task: str, max_hints: int = 4, max_chars: int = 900) -> list[dict]:
    """Clauses of the task that name a hard logical condition, each with the test shape it needs. Rarer rules first
    (iff/exact/unless/order before raise/empty), one hint per clause, bounded."""
    found: list[tuple[int, dict]] = []
    seen: set[str] = set()
    for clause in _CLAUSE_SPLIT_RE.split(task or ""):
        c = clause.strip(" -*•\t")
        if len(c) < 12 or c in seen:
            continue
        for rank, (kind, rx, need) in enumerate(_BOUNDARY_RULES):
            if rx.search(c):
                seen.add(c)
                found.append((rank, {"rule": kind, "clause": c[:220], "test": need}))
                break
    found.sort(key=lambda x: x[0])
    out, used = [], 0
    for _, h in found[:max_hints]:
        used += len(h["clause"]) + len(h["test"]) + 20
        if used > max_chars:
            break
        out.append(h)
    return out


def boundary_hints_block(hints: list[dict]) -> str:
    if not hints:
        return ""
    body = "\n".join(f"- [{h['rule']}] \"{h['clause']}\" → {h['test']}" for h in hints)
    return ("<boundary_tests>\nCác mệnh đề khó trong đề (trích nguyên văn; kết quả mong đợi lấy ĐÚNG từ mệnh đề, không tự "
            "suy diễn):\n" + body + "\n</boundary_tests>")


def _defined_tests(repo: Path, max_files: int = 200) -> set[str]:
    names: set[str] = set()
    for n, path in enumerate(sorted(Path(repo).rglob("test*.py"))):
        if n >= max_files or any(p.startswith(".") for p in path.relative_to(repo).parts):
            break
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError, OSError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
                names.add(node.name)
    return names


def coverage_gaps(repo: Path, reqs: list[dict], verification: str, receipts: dict[str, str] | None = None) -> dict:
    """Requirements with no mapping in `verification`; mapped tests that do not exist; and (with pytest receipts) mapped
    tests that did not actually run and pass."""
    mapped: dict[str, list[str]] = {}
    for num, tail in _TESTMAP_RE.findall(verification or ""):
        mapped.setdefault(f"R{int(num)}", []).extend(_TESTNAME_RE.findall(tail))
    defined = _defined_tests(repo)
    unmapped = [r["id"] for r in reqs if not mapped.get(r["id"])]
    named = {t for r in reqs for t in mapped.get(r["id"], [])}
    out = {"unmapped": unmapped, "missing_tests": sorted(t for t in named if t not in defined)[:20]}
    if receipts is not None:
        out["not_passing"] = sorted(f"{t}:{receipts.get(t, 'not_run')}" for t in named
                                    if t in defined and receipts.get(t) != "passed")[:20]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Executed-test receipts (round 8, ChatGPT B1 "L2"): a mapped test counts only if pytest really ran it and it passed.
# Runs in a throw-away copy so the workspace fingerprint / verification receipt is never touched.
# ---------------------------------------------------------------------------------------------------------------
_COPY_SKIP = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules", ".ao_sessions", ".ao_checkpoints"}


def _small_tree(repo: Path, max_files: int = 300, max_bytes: int = 5_000_000) -> list[Path] | None:
    files, total = [], 0
    for p in Path(repo).rglob("*"):
        rel = p.relative_to(repo)
        if any(part in _COPY_SKIP for part in rel.parts) or not p.is_file() or p.is_symlink():
            continue
        files.append(rel)
        total += p.stat().st_size
        if len(files) > max_files or total > max_bytes:
            return None
    return files


def is_test_path(rel: Path) -> bool:
    return rel.suffix == ".py" and (rel.name.startswith("test_") or rel.name.endswith("_test.py")
                                    or "tests" in rel.parts[:-1])


def snapshot_sources(repo: Path) -> dict[str, bytes] | None:
    """Non-test files at task start (for fail-before-fix replay); None when the repo is too large."""
    files = _small_tree(repo)
    if files is None:
        return None
    return {str(rel): (Path(repo) / rel).read_bytes() for rel in files if not is_test_path(rel)}


def _parse_junit(xml_text: str) -> dict[str, str]:
    import xml.etree.ElementTree as ET
    out: dict[str, str] = {}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for tc in root.iter("testcase"):
        name = re.sub(r"\[.*\]$", "", tc.get("name") or "")
        tags = {c.tag for c in tc}
        outcome = ("error" if "error" in tags else "failed" if "failure" in tags
                   else "skipped" if "skipped" in tags else "passed")
        prev = out.get(name)
        # a parametrized test passes only if every case passed
        out[name] = outcome if prev in (None, "passed") else prev
    return out


def run_pytest_receipts(state: Any, files: dict[str, bytes], timeout: int = 90) -> dict[str, str] | None:
    """Copy `files` into a temp dir, run pytest there (session sandbox policy) and return {test_name: outcome}."""
    import tempfile
    from .cli_tools import ToolSessionState, _sanitized_env, sandbox_exec_argv

    py = os.environ.get("AO_CLI_RECEIPT_PY", "python3")
    with tempfile.TemporaryDirectory(prefix="ao-receipt-") as tmp:
        root = Path(tmp)
        for rel, data in files.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        st = ToolSessionState(repo=root, sandbox_mode=getattr(state, "sandbox_mode", "bwrap"),
                              allow_web=False)
        argv = sandbox_exec_argv(st, f"{py} -m pytest -q -p no:cacheprovider --junitxml=.ao_junit.xml")
        if isinstance(argv, dict):
            return None
        try:
            subprocess.run(argv, cwd=root, env=_sanitized_env(root), capture_output=True, text=True, timeout=timeout,
                           start_new_session=True)
        except (subprocess.TimeoutExpired, OSError):
            return None
        junit = root / ".ao_junit.xml"
        return _parse_junit(junit.read_text(encoding="utf-8", errors="replace")) if junit.is_file() else None


def current_files(repo: Path) -> dict[str, bytes] | None:
    files = _small_tree(repo)
    return None if files is None else {str(rel): (Path(repo) / rel).read_bytes() for rel in files}


def fail_before_fix(state: Any, snapshot: dict[str, bytes] | None, after: dict[str, str] | None) -> dict | None:
    """Replay the agent's CURRENT tests on the ORIGINAL sources: tests failing (not erroring) before and passing now
    are evidence the bug was reproduced and fixed. Import/collection errors do not count."""
    if not snapshot or not after:
        return None
    now = current_files(state.repo)
    if now is None:
        return None
    before_tree = dict(snapshot)
    before_tree.update({rel: data for rel, data in now.items() if is_test_path(Path(rel))})
    before = run_pytest_receipts(state, before_tree)
    if before is None:
        return None
    reproduced = sorted(t for t, o in after.items() if o == "passed" and before.get(t) == "failed")
    return {"reproduced": reproduced[:20], "n_reproduced": len(reproduced),
            "passed_before": sum(1 for o in before.values() if o == "passed"),
            "error_before": sum(1 for o in before.values() if o == "error")}
