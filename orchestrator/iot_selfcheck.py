"""Self-check ("the engineer re-reads the report before handing it in") for the IoT tool agent.

`review(draft, calls, workspace, task_text)` is deterministic (no model, no network, no database) and returns a short
list of Vietnamese problem lines about the agent's final report. It is deliberately conservative: a false alarm costs
one extra model turn, a missed one only leaves the report as before. Checks:

  1. numbers with units written by the agent that match no number in the tool results / tool arguments / request;
  2. file names the report mentions that do not exist in the workspace;
  3. quantities / conditions of the request that no tool call used and the report never mentions;
  4. "GND chung / common ground" claimed while the wiring diagram has no GND wire;
  5. warnings or errors reported by a tool that the report never mentions.

Flag: AO_IOT_AGENT_SELFCHECK ("1" default = on, "0" = off, exactly the previous behaviour). Only the agent-written
text is read, never evaluation material.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from . import iot_knowledge

MAX_PROBLEMS = 6
MAX_FILE_BYTES = 20_000
INPUT_SUFFIXES = (".txt", ".md", ".csv", ".json", ".yaml", ".yml")


def selfcheck_enabled() -> bool:
    return os.environ.get("AO_IOT_AGENT_SELFCHECK", "1").strip() != "0"


# --------------------------------------------------------------------------- generic helpers
_NUM_TOKEN = re.compile(r"\d[\d.,]*\d|\d")
_SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+|\n+")
_NEG = re.compile(r"chưa|không|\bsẽ\b|\bnếu\b|\bcần\b|\bnên\b|đề xuất|khuyến nghị|thiếu|\bshould\b|\bwould\b|\bnot\b|"
                  r"\bif\b|ví dụ|\bvd\b|chẳng hạn|có thể|tránh|yêu cầu", re.I)
_ASSUME = re.compile(r"giả định|giả sử|\bassum|ước tính|ước lượng|\bgiả thiết", re.I)
_FILE_RE = re.compile(r"(?<![\w/.\-*<{])((?:[\w\-]+/)*[\w\-]+(?:\.[\w\-]+)*)\.(svg|json|yaml|yml|csv|md)\b", re.I)

# scale factors that a unit-aware conversion may legitimately apply between a tool number and the reported number
_TIME = (60.0, 3600.0, 86400.0, 24.0, 168.0, 720.0, 8760.0, 7.0, 30.0, 365.0)
_SCALES: dict[str, tuple[float, ...]] = {
    "V": (1e3,), "mV": (1e3,), "kV": (1e3,), "A": (1e3, 1e6), "mA": (1e3, 1e6), "uA": (1e3, 1e6),
    "W": (1e3, 1e6), "kW": (1e3, 1e6), "mW": (1e3, 1e6), "mAh": (1e3,), "Ah": (1e3,), "Wh": (1e3,), "kWh": (1e3,),
    "m": (1e3, 100.0), "km": (1e3,), "cm": (100.0, 10.0), "mm": (1e3, 10.0), "%": (100.0,),
    "kHz": (1e3,), "MHz": (1e3, 1e6), "Hz": (1e3, 1e6), "GHz": (1e3,),
    "B": (1024.0, 1e3, 8.0), "KB": (1024.0, 1e3), "MB": (1024.0, 1e3), "bit": (8.0,),
    "bps": (1e3, 1e6, 8.0), "kbps": (1e3,), "Mbps": (1e3,),
    "s": _TIME, "ms": (1e3,) + _TIME, "min": _TIME, "h": _TIME, "day": _TIME, "week": _TIME, "month": _TIME,
    "year": _TIME, "dB": (), "dBm": (), "count": (1e3,),
}
_TIME_UNITS = {"s", "ms", "min", "h", "day", "week", "month", "year"}


def _clip(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text or "") if s.strip()]


def _num_candidates(token: str) -> list[float]:
    """'1.500' -> 1500 and 1.5; '2,5' -> 2.5; '1,234.5' -> 1234.5."""
    out: list[float] = []
    t = token.strip(".,")
    if not t:
        return out
    try:
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", t):
            out.append(float(re.sub(r"[.,]", "", t)))
        if re.fullmatch(r"\d+[.,]\d+", t):
            out.append(float(t.replace(",", ".")))
        elif re.fullmatch(r"\d+", t):
            out.append(float(t))
        elif not out:
            last = max(t.rfind("."), t.rfind(","))
            out.append(float(re.sub(r"[.,]", "", t[:last]) + "." + t[last + 1:]))
    except ValueError:
        pass
    return out


def numbers_in(text: str) -> list[float]:
    vals: list[float] = []
    for m in _NUM_TOKEN.finditer(text or ""):
        vals += _num_candidates(m.group(0))
    return vals


def _walk(obj, out: list[float], strings: list[str], depth: int = 0) -> None:
    if depth > 8:
        return
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        strings.append(obj)
        out.extend(numbers_in(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                _walk(k, out, strings, depth + 1)
            _walk(v, out, strings, depth + 1)
    elif isinstance(obj, (list, tuple, set)):
        for v in list(obj)[:2000]:
            _walk(v, out, strings, depth + 1)


def _call_field(c, name, default=None):
    return c.get(name, default) if isinstance(c, dict) else getattr(c, name, default)


def tool_numbers(calls: list) -> tuple[list[float], list[float], str]:
    """(numbers of tool results: summaries + data, numbers of tool args, lower-case args text)."""
    res: list[float] = []
    args: list[float] = []
    strings: list[str] = []
    for c in calls:
        res.extend(numbers_in(str(_call_field(c, "summary", "") or "")))
        _walk(_call_field(c, "data", {}) or {}, res, [])
        _walk(_call_field(c, "args", {}) or {}, args, strings)
    return res, args, "\n".join(strings + [json.dumps(_call_field(c, "args", {}) or {}, ensure_ascii=False, default=str)
                                           for c in calls]).lower()


def _decimals(raw_num: str) -> int:
    m = re.search(r"[.,](\d+)$", raw_num.strip())
    if m and not re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", raw_num.strip()):
        return len(m.group(1))
    return 0


def _matches(value: float, corpus: list[float], unit: str = "", decimals: int = 0) -> bool:
    tol = max(abs(value) * 0.03, 0.5 * 10 ** (-decimals))
    scales = _SCALES.get(unit, ())
    for c in corpus:
        if abs(value - c) <= tol:
            return True
        if not scales or (float(c).is_integer() and abs(c) <= 10):
            continue   # tiny integers (counts, 1, 2 ...) never justify a scaled match
        for f in scales:
            if abs(value - c * f) <= tol or abs(value - c / f) <= tol:
                return True
    return False


def _draft_texts(draft: dict) -> tuple[str, str]:
    """(prose without recommendations, everything). Recommendations propose new values, so they are not number-checked."""
    recs = draft.get("recommendations") or []
    recs = [recs] if isinstance(recs, str) else [str(r) for r in recs]
    prose = "\n".join(str(draft.get(k) or "") for k in ("summary", "conclusion", "limitations"))
    return prose, prose + "\n" + "\n".join(recs)


def _strip_files(text: str) -> str:
    return _FILE_RE.sub(" ", text)


def _raw_number(raw: str) -> str:
    m = re.match(r"\s*([\d.,]+)", raw)
    return m.group(1) if m else ""


# --------------------------------------------------------------------------- 1. numbers vs tool results
def check_numbers(draft: dict, calls: list, task_text: str, reference: str = "") -> list[str]:
    prose, _all = _draft_texts(draft)
    res, args, _ = tool_numbers(calls)
    corpus = res + args + numbers_in(task_text) + numbers_in(reference)
    seen: set[float] = set()
    out: list[str] = []
    for sent in _sentences(_strip_files(prose)):
        if _ASSUME.search(sent):
            continue
        for q in iot_knowledge.extract_quantities(sent):
            v, unit = q["value"], q["unit"]
            if v in seen or (float(v).is_integer() and v <= 10 and (unit == "count" or unit in _TIME_UNITS)):
                continue
            if unit == "year" and 1900 <= v <= 2100:
                continue
            if _matches(v, corpus, unit, _decimals(_raw_number(q["raw"]))):
                continue
            seen.add(v)
            out.append(f"Số {_clip(q['raw'], 24)} trong kết luận không có trong kết quả công cụ — "
                       "kiểm lại hoặc ghi rõ là giả định")
            if len(out) >= 3:
                return out
    return out


# --------------------------------------------------------------------------- 2. files that do not exist
def _workspace_names(workspace: Path) -> tuple[set[str], set[str]]:
    rels, names = set(), set()
    try:
        for i, p in enumerate(workspace.rglob("*")):
            if i > 2000:
                break
            if p.is_file():
                rels.add(p.relative_to(workspace).as_posix().lower())
                names.add(p.name.lower())
    except OSError:
        pass
    return rels, names


def check_files(draft: dict, workspace: Path, task_text: str) -> list[str]:
    prose, _all = _draft_texts(draft)
    rels, names = _workspace_names(Path(workspace))
    asked = {m.group(0).lower().rsplit("/", 1)[-1] for m in _FILE_RE.finditer(task_text or "")}
    missing: list[str] = []
    for sent in _sentences(prose):
        if _NEG.search(sent):
            continue
        for m in _FILE_RE.finditer(sent):
            full = m.group(0)
            low = full.lower()
            base = low.rsplit("/", 1)[-1]
            if base in ("result.md", "instructions.md", "evidence.json") or base in asked or full in missing:
                continue
            if low.lstrip("./") in rels or base in names:
                continue
            missing.append(full)
    return [f"Nói đã tạo {', '.join(missing[:4])} nhưng không có file trong workspace — "
            "tạo thật bằng công cụ hoặc bỏ khỏi báo cáo"] if missing else []


# --------------------------------------------------------------------------- 3. conditions of the request
# (trigger regex, aliases that count as "mentioned", number needed for the trigger to count as a condition)
_CONDITIONS = (
    (r"\b(?:số tầng|tầng|sàn|tường|bê tông|vách|lầu)\b", ("tầng", "sàn", "tường", "bê tông", "vách", "lầu", "concrete",
                                                         "wall", "floor", "slab"), False),
    (r"\b(?:ngưỡng|trip|relief|threshold)\b", ("ngưỡng", "trip", "relief", "threshold", "limit", "ngắt", "setpoint"),
     False),
    (r"\bgiới hạn\b", ("giới hạn", "limit", "ngưỡng", "trip"), True),
    (r"\bnhiệt độ môi trường\b", ("nhiệt độ", "môi trường", "ambient"), False),
    (r"\bkhoảng cách\b", ("khoảng cách", "distance", "cách nhau", "chiều dài", "cự ly"), True),
)


def _significant_numbers(window: str) -> list[tuple[float, str, int]]:
    """Numbers that identify a condition: quantities with units, decimals, or integers > 10 ((value, unit, decimals))."""
    out = []
    got = set()
    for q in iot_knowledge.extract_quantities(window):
        v = q["value"]
        if float(v).is_integer() and v <= 10 and (q["unit"] == "count" or q["unit"] in _TIME_UNITS):
            continue
        out.append((v, q["unit"], _decimals(_raw_number(q["raw"]))))
        got.add(v)
    for m in _NUM_TOKEN.finditer(window):
        for v in _num_candidates(m.group(0)):
            if v not in got and (v > 10 or not float(v).is_integer()):
                out.append((v, "", _decimals(m.group(0))))
                got.add(v)
    return out


_CLAUSE_SEP = re.compile(r"[,;.:](?=\s|$)|[\n()]")


def _clause_bounds(low: str, start: int, end: int, reach: int = 30) -> tuple[int, int]:
    """Window of ~`reach` chars around a keyword, cut at the nearest clause separator so that a number of the next
    clause is not mistaken for this condition's number (decimal commas/points are not separators)."""
    s, e = max(0, start - reach), min(len(low), end + reach)
    left = [m.end() for m in _CLAUSE_SEP.finditer(low, s, start)]
    right = _CLAUSE_SEP.search(low, end, e)
    return (left[-1] if left else s), (right.start() if right else e)


def _condition_findings(source: str, used_nums: list[float], mention_text: str, args_text: str) -> list[str]:
    low = (source or "").lower()
    found: list[str] = []
    for trig, aliases, need_number in _CONDITIONS:
        last_end = -1
        for m in re.finditer(trig, low):
            if m.start() < last_end:
                continue
            s, e = _clause_bounds(low, m.start(), m.end())
            last_end = e
            window = source[s:e]
            sig = _significant_numbers(window)
            if sig:
                if any(_matches(v, used_nums, u, d) for v, u, d in sig):
                    continue
            elif need_number:
                continue
            elif any(a in mention_text or a in args_text for a in aliases):
                continue
            found.append(_clip(window, 60))
    return found


def check_conditions(draft: dict, calls: list, task_text: str, attached: str = "") -> list[str]:
    _prose, everything = _draft_texts(draft)
    res, args, args_text = tool_numbers(calls)
    used = res + args + numbers_in(everything)
    mention = everything.lower()
    pending: list[str] = []
    # explicit quantities of the request (numbers with units)
    for q in iot_knowledge.extract_quantities(task_text or ""):
        v, unit = q["value"], q["unit"]
        if float(v).is_integer() and v <= 10 and (unit == "count" or unit in _TIME_UNITS):
            continue
        if unit == "year" and 1900 <= v <= 2100:
            continue
        if not _matches(v, used, unit, _decimals(_raw_number(q["raw"]))):
            pending.append(_clip(q["raw"], 24))
    pending += _condition_findings(task_text or "", used, mention, args_text)
    if attached:
        pending += _condition_findings(attached, used, mention, args_text)
    uniq = list(dict.fromkeys(pending))
    if not uniq:
        return []
    return ["Điều kiện trong yêu cầu chưa được dùng/nhắc: " + "; ".join(f"“{u}”" for u in uniq[:4])
            + " — đưa vào tính toán/thiết kế hoặc nêu rõ vì sao bỏ qua"]


# --------------------------------------------------------------------------- 4. diagram vs text (common ground)
_GND_CLAIM = re.compile(r"gnd chung|chung gnd|nối đất chung|chung đất|mass chung|chung mass|common gr(?:ou)?nd|"
                        r"common gnd|shared gr(?:ou)?nd|chung 0 ?v", re.I)
_GND_PIN = re.compile(r"^(?:[ADP]?GND|VSS|0V|COM|GROUND|-|V-)\d*$", re.I)


def _wire_endpoints(w) -> list[str]:
    if not isinstance(w, dict):
        return []
    return [str(w.get(k) or "").split(".", 1)[-1].strip() for k in ("from", "to")]


def _has_gnd_wire(args: dict) -> bool | None:
    """True/False when the wiring args are readable, None when they are not (then no verdict)."""
    wires = args.get("wires")
    if not isinstance(wires, list):
        return None
    for w in wires:
        if not isinstance(w, dict):
            return None
        if str(w.get("signal") or "").lower() == "gnd" or any(_GND_PIN.match(p) for p in _wire_endpoints(w)):
            return True
    return False


def check_ground(draft: dict, calls: list) -> list[str]:
    _prose, everything = _draft_texts(draft)
    claim = next((s for s in _sentences(everything) if _GND_CLAIM.search(s) and not _NEG.search(s)), None)
    if not claim:
        return []
    wiring = [c for c in calls if _call_field(c, "name") == "draw_wiring_diagram" and _call_field(c, "ok")]
    if not wiring:
        return []
    last = wiring[-1]
    verdict = _has_gnd_wire(_call_field(last, "args", {}) or {})
    if verdict is False:
        art = next(iter(_call_field(last, "artifacts", []) or []), "sơ đồ đấu dây")
        return [f"Văn bản nói GND chung nhưng {art} không có dây nối GND — vẽ lại sơ đồ với dây GND "
                "hoặc sửa lại câu trong báo cáo"]
    return []


# --------------------------------------------------------------------------- 5. tool warnings never mentioned
_WARN_PATTERNS = (
    re.compile(r"(\d+) lỗi, (\d+) cảnh báo"),
    re.compile(r"Lint: (\d+) cảnh báo"),
    re.compile(r"\bCảnh báo:"),
    re.compile(r"CẢNH BÁO(?! BẢO MẬT)"),
    re.compile(r"CÓ LỖI|NGẮN MẠCH|THIẾU GND"),
)
_WARN_WORDS = ("cảnh báo", "lỗi", "warning", "error", "không đạt", "chưa đạt", "vượt", "thiếu", "cần sửa", "ngắn mạch",
               "nguy cơ", "rủi ro", "bất thường", "sai")


def _warning_text(summary: str) -> str:
    """The warning part of a tool summary ('' when it carries none). Case-sensitive on purpose: 'cảnh báo' is also a
    plain noun in alert-rule tools ('12 cảnh báo trên 3 thiết bị')."""
    for pat in _WARN_PATTERNS:
        for m in pat.finditer(summary):
            if m.groups() and not any(int(g) for g in m.groups() if g and g.isdigit()):
                continue
            return summary[max(0, m.start() - 20): m.end() + 100]
    return ""


def check_warnings(draft: dict, calls: list) -> list[str]:
    _prose, everything = _draft_texts(draft)
    mention = everything.lower()
    last_by_tool: dict[str, object] = {}
    for c in calls:
        if _call_field(c, "denied"):
            continue
        last_by_tool[str(_call_field(c, "name"))] = c   # a later run of the same tool supersedes an earlier one
    out: list[str] = []
    for name, c in last_by_tool.items():
        summary = str(_call_field(c, "summary", "") or "")
        warn = _warning_text(summary)
        if not _call_field(c, "ok", True):
            if "không tồn tại" in summary:
                continue
            warn = warn or summary[:140]
        if not warn:
            continue
        if any(w in mention for w in _WARN_WORDS):
            continue
        keys = {w for w in re.findall(r"[\wÀ-ỹ]{5,}", warn.lower())}
        if len(keys & set(re.findall(r"[\wÀ-ỹ]{5,}", mention))) >= 3:
            continue
        out.append(f"Cảnh báo của công cụ chưa được nêu: [{name}] {_clip(warn, 110)}")
        if len(out) >= 2:
            break
    return out


# --------------------------------------------------------------------------- entry point
def attached_text(workspace: Path, skip: set[str] | None = None) -> str:
    """Text of the small input files that were in the workspace (not produced by the agent): attachments of the task."""
    skip = {s.lower() for s in (skip or set())} | {"result.md"}
    parts: list[str] = []
    try:
        for p in sorted(Path(workspace).rglob("*")):
            rel = p.relative_to(workspace)
            if any(part.startswith(".") for part in rel.parts) or not p.is_file() or p.is_symlink():
                continue
            if p.suffix.lower() not in INPUT_SUFFIXES or rel.as_posix().lower() in skip or p.name.lower() in skip:
                continue
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
            parts.append(p.read_text(encoding="utf-8", errors="ignore"))
            if len(parts) >= 5:
                break
    except OSError:
        pass
    return "\n".join(parts)


def review(draft: dict, calls: list, workspace: Path, task_text: str, attached: str = "", reference: str = "") -> list[str]:
    """Problem lines (Vietnamese, at most MAX_PROBLEMS) found in the agent's finish arguments; [] when clean.
    `reference`: extra text whose numbers the report may legitimately quote (engineering reference table, declared
    assumptions); it only widens the number check, never the request-condition check."""
    draft = draft or {}
    problems: list[str] = []
    for check in (lambda: check_numbers(draft, calls, task_text, reference),
                  lambda: check_files(draft, workspace, task_text),
                  lambda: check_conditions(draft, calls, task_text, attached),
                  lambda: check_ground(draft, calls),
                  lambda: check_warnings(draft, calls)):
        try:
            problems += check()
        except Exception:  # noqa: BLE001 — a bug in a heuristic must never block the hand-in
            continue
    return problems[:MAX_PROBLEMS]
