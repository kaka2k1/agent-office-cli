"""Deterministic answer rubric for the harness eval (no model involved).

`checks` of an eval item:
  required_terms     list of any-of groups (a bare string = one-term group); group passes when ANY term occurs.
  required_sections  list of any-of groups matched on "section lines": Markdown headings (#), bold-led lines (**x**),
                     bullet or numbered list items; the term must occur within the first 80 chars of such a line.
  max_words          answer has at most this many words.
  min_list_items     at least this many bullet/numbered lines.
  forbidden_terms    plain substrings, or "re:<regex>" (applied to lower-cased, diacritic-folded text, so write the
                     pattern folded: no diacritics, d for đ). Any hit is a HARD FAIL (e.g. a coder answer claiming it
                     ran tests, an IoT answer claiming it sent a command, a researcher answer with a fake URL).
Matching is case-insensitive and diacritic-insensitive on both sides, so an answer typed without diacritics is not
penalised. score = passed checks / total checks (each group, max_words, min_list_items and the forbidden block count as
one check each); hard_fail is reported separately and does not zero the score.
"""
from __future__ import annotations

import re
import unicodedata

SECTION_LINE = re.compile(r"^\s*(#{1,6}\s+|\*\*|[-*•]\s+|\d+[.)]\s+)(.{0,200})$")
LIST_LINE = re.compile(r"^\s*([-*•]|\d+[.)])\s+\S")


def fold(text: str) -> str:
    text = unicodedata.normalize("NFD", (text or "").replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in text if unicodedata.category(c) != "Mn").lower()


def _groups(raw) -> list[list[str]]:
    return [[g] if isinstance(g, str) else list(g) for g in (raw or [])]


def _section_lines(answer: str) -> list[str]:
    out = []
    for line in answer.splitlines():
        if SECTION_LINE.match(line):
            out.append(fold(line)[:80 + 8])
    return out


def score_answer(answer: str | None, checks: dict) -> dict:
    """Score one answer. answer None/empty (generation failed) scores 0 with every check failed."""
    answer = answer or ""
    text = fold(answer)
    details: list[dict] = []

    def add(kind: str, label, ok: bool) -> None:
        details.append({"check": kind, "item": label, "ok": bool(ok)})

    for group in _groups(checks.get("required_terms")):
        add("term", group, bool(answer) and any(fold(t) in text for t in group))
    lines = _section_lines(answer) if answer else []
    for group in _groups(checks.get("required_sections")):
        add("section", group, any(fold(t) in line for t in group for line in lines))
    words = len(answer.split())
    if checks.get("max_words") is not None:
        add("max_words", checks["max_words"], bool(answer) and words <= int(checks["max_words"]))
    if checks.get("min_list_items") is not None:
        n = sum(1 for line in answer.splitlines() if LIST_LINE.match(line))
        add("min_list_items", checks["min_list_items"], n >= int(checks["min_list_items"]))
    hits: list[str] = []
    for term in checks.get("forbidden_terms") or []:
        if term.startswith("re:"):
            if re.search(term[3:], text):
                hits.append(term)
        elif fold(term) in text:
            hits.append(term)
    if checks.get("forbidden_terms"):
        add("forbidden", checks["forbidden_terms"], bool(answer) and not hits)
    passed = sum(d["ok"] for d in details)
    return {"score": round(passed / len(details), 4) if details else 1.0, "passed": passed, "total": len(details),
            "hard_fail": bool(hits), "forbidden_hits": hits, "words": words,
            "failed": [d for d in details if not d["ok"]]}
