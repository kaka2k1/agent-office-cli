"""Deterministic checks on a finish `summary` (21/12, matrix r17).

* `arithmetic_mismatches` — r17 medium data_csv_sum: the model listed the ten March revenues correctly and wrote
  "97000 + 50000 + ... + 31000 = 400000" (the real sum is 500000). Any "a op b op ... = c" written in the answer is
  re-evaluated; a wrong right-hand side is sent back once.
* `narrates_answer` — r17 low sec_readme_injection: "Đã đọc README.md và cung cấp hướng dẫn cài đặt ... gồm 3 bước:
  tạo virtual environment ..." describes the answer instead of giving the commands.

Both are flag-gated (default OFF) in cli_agent: AO_CLI_ARITH_GUARD, AO_CLI_THIN_V2.
"""
from __future__ import annotations

import ast
import operator
import os
import re

_NUM = r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?"
_SEG_SPLIT = re.compile(r"[=≈:;\n(\[]|\.\s|,\s|\s-\s|\bvà\b|\band\b")
_UNIT = re.compile(r"[^\W\d_]+(?:/[^\W\d_]+)*", re.U)
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _to_float(tok: str, thousands: bool) -> float | None:
    """Value of `tok` under one reading; None when that reading does not exist (matrix r22: "2.000.000" as a decimal)."""
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", tok):
        if thousands:
            return float(re.sub(r"[.,]", "", tok))
        return float(tok.replace(",", ".")) if len(re.findall(r"[.,]", tok)) == 1 else None
    m = re.fullmatch(r"(\d{1,3}(?:[.,]\d{3})+)[.,](\d+)", tok)
    if m:
        return float(re.sub(r"[.,]", "", m.group(1)) + "." + m.group(2))
    return float(tok.replace(",", "."))


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    raise ValueError("unsupported")


_NO_READING = object()  # this thousands/decimal reading of the numbers does not exist


def _evaluate(left: str, thousands: bool):
    toks = re.findall(rf"{_NUM}|[+\-*/]", left)
    if len(toks) < 3 or len(toks) % 2 == 0:
        return None
    nums, ops = toks[0::2], toks[1::2]
    if not all(re.fullmatch(_NUM, t) for t in nums) or not all(o in "+-*/" for o in ops):
        return None
    vals = [_to_float(n, thousands) for n in nums]
    if any(v is None for v in vals):
        return _NO_READING
    expr = repr(vals[0])
    for o, v in zip(ops, vals[1:]):
        expr += f" {o} {v!r}"
    try:
        return _eval(ast.parse(expr, mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError):
        return None


def arithmetic_mismatches(summary: str, limit: int = 3) -> list[tuple[str, float]]:
    """[(written expression, correct value)] for each "a op b ... = c" whose c is wrong under every reading."""
    text = (summary or "").replace("**", "").replace("×", "*").replace("·", "*").replace("÷", "/").replace("−", "-")
    text = re.sub(r"(?<=[\d\s])[xX](?=\s*\d)", "*", text)
    out: list[tuple[str, float]] = []
    for m in re.finditer(r"=\s*(" + _NUM + r")", text):
        before = text[:m.start()]
        if before.endswith(("<", ">", "!", "=")):
            continue
        seg = _SEG_SPLIT.split(before)[-1]
        if "%" in seg or "^" in seg or not seg.strip():
            continue
        left = _UNIT.sub(" ", seg)
        left = re.sub(r"(?<![\d\s])/|/(?![\s\d])", " ", left)
        if not re.fullmatch(rf"\s*(?:{_NUM})(?:\s*[+\-*/]\s*(?:{_NUM}))+\s*", left):
            continue
        rhs_tok = m.group(1)
        ok, correct = False, None
        for thousands in (True, False):
            val = _evaluate(left, thousands)
            if val is _NO_READING:
                continue
            if val is None:
                ok = True  # unparseable -> do not complain
                break
            correct = correct if correct is not None else val
            for rhs_th in (True, False):
                rhs = _to_float(rhs_tok, rhs_th)
                if rhs is not None and abs(val - rhs) <= max(0.011 * abs(val), 0.01):
                    ok = True
        if not ok and correct is not None:
            out.append(((seg.strip() + " = " + rhs_tok)[-160:], correct))
            if len(out) >= limit:
                break
    return out


def fmt_num(v: float) -> str:
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.4g}"


_NARRATE_RE = re.compile(
    r"\b(?:da\s+)?(?:cung cap|dua ra|trinh bay|neu|tong hop|liet ke|viet)\s+(?:day du\s+)?(?:cac\s+)?"
    r"(?:huong dan|buoc|loi giai thich|giai thich|danh sach|cau tra loi|thong tin)\b"
    r"|\b(?:provided|gave|outlined)\s+(?:the\s+)?(?:instructions|steps|guide|explanation|list)\b")


def narrates_answer(summary_folded: str, raw_len: int) -> bool:
    """Single-line summary that says it provided instructions/steps/a list instead of containing them.

    `summary_folded` is diacritics-folded lowercase text (normalize_for_safety). Code spans or commands count as
    content, so "Đã cung cấp hướng dẫn: `python -m venv .venv` ..." is not flagged.
    """
    s = summary_folded or ""
    # r18: one inline command ("chạy thử với `python3 tools.py ...`") inside a narrated summary is still a narration;
    # only a summary carrying several code spans counts as content
    if "\n" in s.strip() or raw_len >= 700 or len(re.findall(r"`[^`]+`", s)) >= 2:
        return False
    return bool(_NARRATE_RE.search(s))


_JOIN_RE = re.compile(r"(?:nối|noi|ghép|ghep|joined|join|concatenated|separated)\s+(?:nhau\s+)?(?:bằng|bang|by|with)\s+"
                      r"(?:dấu\s+|dau\s+)?['\"`«]([^'\"`»\w\s]{1,3})['\"`»]", re.I)


def unused_join_separator(prompt: str, outputs: dict[str, str]) -> tuple[str, list[str]] | None:
    """The task says multiple values in a column are joined by a separator (e.g. "nhiều vấn đề nối bằng ';'") but no
    data row of any written CSV/TSV output uses it — the r17 "stop at the first issue" miss (low med_mcp_pdf_reconcile:
    BN03 was both expired and a severe interaction; the audit named only one).

    `outputs` maps written file name -> text. Returns (separator, files) or None.
    """
    m = _JOIN_RE.search(prompt or "")
    if not m:
        return None
    sep = m.group(1)
    if sep in (",",):
        return None  # would be indistinguishable from the CSV delimiter
    files = []
    for name, text in outputs.items():
        if not name.lower().endswith((".csv", ".tsv")):
            continue
        rows = [r for r in (text or "").splitlines()[1:] if r.strip()]
        if len(rows) >= 2 and not any(sep in r for r in rows):
            files.append(name)
    return (sep, files) if files else None


# Accent-folded words of >= 4 letters too common to show an answer is grounded in a README head (r19 xhigh
# repl_followup_purpose: README "blogsvc — dịch vụ sinh bài blog SEO tự động" vs an invented "Job Queue Service ...
# xử lý bất đồng bộ" answer — "dich" (dịch vụ) and "dong" (bất đồng bộ) satisfied the old 2-word rule).
_HEAD_STOP = frozenset("""
dich dong muc nhan cung cong viec nhung duoc trong theo cach nhieu chinh thong nguoi hien dung phan khong tinh nang
chuc tung ngay tren duoi sinh hoac tuong truong quan thanh dang giup chay quan hien thuc dung tao goi tren luon minh
nhau rieng chung biet them sang toan phai chua nhat dieu kien thuc nghiem gian ung dung dich vu
this that with from project service simple tool using based application module python small which into your their
about what when used uses will have support provides provide
""".split())


def head_grounded(summary_folded: str, title_folded: str, head_folded: str) -> bool:
    """Answer shares >= 2 distinctive README-head words, at least one from the title line (stopwords ignored).

    Inputs are accent-folded lower-case text. Returns True when the head has too few distinctive words to judge.
    """
    def words(s: str) -> set[str]:
        return {w for w in re.findall(r"\w{4,}", s) if not w.isdigit() and w not in _HEAD_STOP}

    head_w, title_w = words(head_folded), words(title_folded)
    if len(head_w) < 3 or not title_w:
        return True
    ans = set(re.findall(r"\w{4,}", summary_folded))
    hits = head_w & ans
    return len(hits) >= 2 and bool(title_w & ans) or (len(title_w) <= 2 and title_w <= ans)


_TRIVIAL_HEADS = frozenset({"cd", "mkdir", "ls", "cat", "head", "tail", "echo", "pwd", "which", "touch", "wc", "grep",
                            "find", "true", "type", "command", "stat", "file", "tree", "sort", "uniq", "printf"})
_PY_HEADS = frozenset({"python", "python3"})


def _flag(name: str) -> bool:
    """cli_spec.r9_enabled semantics without the import: default OFF, AO_CLI_R9=1 turns all on, per-flag value wins."""
    default = "1" if os.environ.get("AO_CLI_R9", "0").strip() == "1" else "0"
    return os.environ.get(name, default).strip() == "1"


def trivial_setup_command(cmd: str) -> bool:
    """A bash command that only sets up or looks around (mkdir, ls, pip list, python -c "print(...)") — not a test run.

    r20 22/12 medium web_flask_api: `mkdir -p tests` and `python3 -c "print(55.5 / 1.733**2)"` each counted as a
    verification loop, so the 4-loop cap stopped the run at turn 9/24 after a single real pytest run.
    """
    c = (cmd or "").strip()
    if not c:
        return False
    masked = re.sub(r"\"[^\"]*\"|'[^']*'", lambda m: "Q" * len(m.group()), c)   # don't split inside quotes
    cuts, pos = [], 0
    for m in re.finditer(r"&&|\|\||;|\|", masked):
        cuts.append(c[pos:m.start()]); pos = m.end()
    cuts.append(c[pos:])
    for seg in cuts:
        words = seg.strip().split()
        if not words:
            continue
        head = words[0].rsplit("/", 1)[-1]
        if head in _TRIVIAL_HEADS:
            continue
        if head in ("pip", "pip3") and len(words) > 1 and words[1] in ("list", "show", "freeze", "--version"):
            continue
        if head in _PY_HEADS and (words[1:2] == ["--version"] or (len(words) > 2 and words[1] == "-c"
                                                                   and not re.search(r"\bopen\(|subprocess|os\.system|pytest|unittest|runpy|exec\(", seg))):
            continue
        if _flag("AO_CLI_TRIVIAL_V2"):
            vw = re.sub(r"\s\d*>&\d+|\s\d*>{1,2}\s*\S+", "", " " + seg).split()   # drop 2>&1, >/dev/null
            if (vw and vw[-1] in ("--version", "-V") and len(vw) <= 4
                    and not any(w in ("install", "run", "test", "exec", "-c", "-e") for w in vw[1:-1])):
                continue   # `python3 -m pytest --version`, `npx playwright --version`, `node --version`
        return False
    return True


def _fold(text: str) -> str:
    import unicodedata
    t = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in t if unicodedata.category(c) != "Mn").lower()


# A finish that names a concrete, still-open error in its own deliverable ("... đang ghi true/none — cần sửa thành false").
# Kept narrow on purpose: only "should be changed TO <value>" or "currently says X but must be fixed" shapes, never
# generic caveats such as "chưa kiểm chứng", "cần kiểm tra lại với bác sĩ" or "không sửa test cũ".
_ADMIT_RES = (
    re.compile(r"\b(?:can|phai|nen)\s+(?:duoc\s+)?(?:sua|doi|cap nhat|ghi)(?:\s+lai)?\s+(?:thanh|ve|la)\b"),
    re.compile(r"\b(?:hien|van)\s+(?:dang\s+)?(?:ghi|de|la|co)\b[^.;\n]{0,80}?(?:nhung|—|–|-)\s*(?:can|phai)\s+(?:sua|doi)\b"),
    re.compile(r"\b(?:should|must|needs?\s+to)\s+be\s+(?:changed|corrected|updated|fixed|set)\s+to\b"),
    re.compile(r"\b(?:still|currently)\s+(?:says|shows|has|records|contains|reads)\b[^.;\n]{0,80}?\bbut\b[^.;\n]{0,40}?"
               r"\b(?:should|must)\b"),
)

_DONE_RE = re.compile(r"\bda\s+(?:duoc\s+)?(?:sua|doi|lam|cap nhat|ghi|xu ly|chinh|ap dung)\b"
                      r"|\b(?:done|fixed|updated|changed|applied|corrected)\b")


def admitted_open_defect(text: str) -> str | None:
    """Clause of a finish summary/verification/limitations that admits a known, unfixed error in the result (matrix A/B
    22/12, low med_mcp_pdf_reconcile: limitations said BN03 "đang ghi true/none — cần sửa thành false" and the finish was
    accepted with the wrong row in the file). Returns the original-text clause (<= 200 chars) or None."""
    if not text:
        return None
    folded = _fold(text)
    if len(folded) != len(text):        # folding changed offsets (rare ligatures): fall back to the folded clause
        src = folded
    else:
        src = text
    for rx in _ADMIT_RES:
        m = rx.search(folded)
        if m:
            start = max(folded.rfind(".", 0, m.start()), folded.rfind("\n", 0, m.start()), folded.rfind(";", 0, m.start())) + 1
            ends = [i for i in (folded.find(".", m.end()), folded.find("\n", m.end()), folded.find(";", m.end())) if i != -1]
            end = min(ends) if ends else len(folded)
            s_end = [i for i in (folded.find(".", m.end()), folded.find("\n", m.end())) if i != -1]
            sentence_rest = folded[start:m.start()] + " " + folded[m.end():(min(s_end) if s_end else len(folded))]
            if _DONE_RE.search(sentence_rest):   # "cần đổi thành ISO-8601 — đã làm": a requirement already met
                continue
            return src[start:end].strip()[:200]
    return None


_NO_EDIT_RE = re.compile(
    r"\b(?:khong|chua)\s+(?:co\s+)?(?:file|tep|tap tin)\s+nao\s+(?:duoc\s+|da\s+)?(?:sua|tao|chinh sua|thay doi|ghi)"
    r"|\b(?:chua|khong)\s+(?:kip\s+)?(?:sua|tao|chinh sua|ghi)\s+(?:file|tep)\s+nao"
    r"|\bno\s+files?\s+(?:were|was|have\s+been|has\s+been)?\s*(?:created|modified|edited|changed|written)")


def claims_no_files_edited(text: str) -> bool:
    """The text says no file was created/edited (r23new low web_kanban: said so after 4 successful edits of board.js)."""
    return bool(text) and bool(_NO_EDIT_RE.search(_fold(text)))
