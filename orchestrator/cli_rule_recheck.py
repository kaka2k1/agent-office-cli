"""Rule re-check before finish for modes without self_review (low/medium) — flag AO_CLI_RULE_RECHECK (default off).

Matrix r15 (17/12/2026): the only remaining misses were low/medium runs that wrote an output satisfying most stated
rules but not all of them: a record that broke two rules got only the first one listed (stop-at-first-issue), a route
ignored the stated start point. high/xhigh, which must fill `self_review`, did not miss. This gate is the cheap,
task-agnostic version of that: when an edit task states several rules, the first finish is sent back once with the
rules quoted, asking the model to check EVERY rule against the produced output (every record, all rules each) and fix
gaps before finishing again. It never fires on read-only answers, never fires twice, and never spends the last turns.
"""
from __future__ import annotations

import os
import re

# Clause markers of a stated rule (Vietnamese + English). Counted per sentence/clause, not per word.
_RULE_RE = re.compile(
    r"(?i)\b(không được|không phát|phải|bắt buộc|nếu|hoặc|trừ khi|chỉ (?:được|lấy|ghi|dùng)|sắp xếp|"
    r"nối bằng|bắt đầu (?:từ|ở|tại)|kết thúc (?:ở|tại)|tối đa|tối thiểu|ít nhất|không quá|"
    r"must|must not|never|only|unless|if|sorted|at most|at least|start(?:s|ing)? (?:at|from)|end(?:s)? at)\b")
_CLAUSE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ])|\n|;\s")   # sentences and "; " lists; keeps (0,0), quoted separators


def stated_rules(goal: str, limit: int = 8) -> list[str]:
    """Clauses of the request that state a rule, in order, deduplicated (max `limit`)."""
    out: list[str] = []
    for clause in _CLAUSE_SPLIT.split(goal or ""):
        c = " ".join(clause.split())
        if len(c) >= 8 and _RULE_RE.search(c) and c not in out:
            out.append(c[:220])
        if len(out) >= limit:
            break
    return out


def enabled() -> bool:
    return os.environ.get("AO_CLI_RULE_RECHECK", "0").strip() == "1"


def recheck_message(goal: str, min_rules: int = 3) -> str | None:
    """Blocking finish message, or None when the request does not state enough rules to need a re-check."""
    rules = stated_rules(goal)
    if len(rules) < min_rules:
        return None
    listed = "\n".join(f"- {r}" for r in rules)
    return ("Trước khi kết thúc: đối chiếu lại TỪNG điều kiện của yêu cầu với file/kết quả đã tạo. Với mỗi bản ghi "
            "hoặc mỗi phần của đầu ra, kiểm tra TẤT CẢ điều kiện (một bản ghi có thể vi phạm nhiều điều kiện cùng "
            "lúc — liệt kê đủ, không dừng ở vấn đề đầu tiên). Các điều kiện đã nêu:\n" + listed +
            "\nĐọc lại đầu ra (read_file hoặc chạy lệnh), sửa nếu thiếu, rồi gọi finish lại; trong summary nêu ngắn "
            "từng điều kiện -> đạt/đã sửa.")
