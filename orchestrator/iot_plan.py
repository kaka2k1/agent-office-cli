"""Planning step of the IoT tool agent ("a senior engineer writes down what must be delivered before starting").

`plan(deliverables, key_conditions, assumptions)` is a pseudo-tool: the agent handles it like `finish` (it is not in the
tool registry, runs nothing and is not a policy-gated call). At finish the agent checks the plan deterministically:

  * every deliverable is addressed: diagram / chart / config / BOM-type deliverables need an artifact made by a tool,
    any other deliverable must be mentioned in the final text (or be visible in the tools called);
  * every key condition appears in some tool argument or in the final text.

Pure helpers (no I/O, no model, no network) so that small models are tolerated: the plan may arrive as text JSON, as a
string instead of a list, or with objects instead of strings; list sizes are capped. Gated by AO_IOT_AGENT_PLAN
(see iot_reference.plan_enabled).
"""
from __future__ import annotations

import json
import math
import re

from . import iot_knowledge

PLAN_NAME = "plan"
MAX_DELIVERABLES = 8
MAX_CONDITIONS = 8
MAX_ASSUMPTIONS = 6
MAX_ITEM = 160

PLAN_SPEC = {
    "type": "function",
    "function": {
        "name": PLAN_NAME,
        "description": "Ghi kế hoạch NGAY ở lượt đầu tiên (không chạy gì, chỉ là ghi chú): sản phẩm phải giao, điều kiện then chốt "
                       "của yêu cầu, giả định bạn tự chọn. Cuối task mỗi sản phẩm phải có artifact/được nêu và mỗi điều kiện phải "
                       "được dùng trong công cụ hoặc nêu trong kết luận. Write the plan first.",
        "parameters": {
            "type": "object",
            "properties": {
                "deliverables": {"type": "array", "items": {"type": "string"},
                                 "description": "Sản phẩm phải giao, vd 'sơ đồ đấu dây', 'BOM', 'file cấu hình ESPHome', "
                                                "'bảng tính sụt áp' (tối đa 8)"},
                "key_conditions": {"type": "array", "items": {"type": "string"},
                                   "description": "Điều kiện/số liệu then chốt của yêu cầu, vd 'cáp nhôm 25 mm2', 'dài 120 m', "
                                                  "'sụt áp <= 3 %', 'nhiệt độ môi trường 45 °C' (tối đa 8)"},
                "assumptions": {"type": "array", "items": {"type": "string"},
                                "description": "Giá trị mặc định/giả định tự chọn khi yêu cầu không nêu, vd 'nhiệt độ dây 70 °C'"},
            },
            "required": ["deliverables"],
            "additionalProperties": False,
        },
    },
}

_ALIASES = {
    "deliverables": ("deliverables", "deliverable", "outputs", "products", "san_pham", "sanpham", "ket_qua", "items"),
    "key_conditions": ("key_conditions", "conditions", "keyconditions", "constraints", "dieu_kien", "dieukien"),
    "assumptions": ("assumptions", "assumption", "gia_dinh", "giadinh"),
}
_CAPS = {"deliverables": MAX_DELIVERABLES, "key_conditions": MAX_CONDITIONS, "assumptions": MAX_ASSUMPTIONS}


def _fold(text: str) -> str:
    return iot_knowledge._fold_lower(text or "").replace("đ", "d")


def _items(value, cap: int) -> list[str]:
    """list / JSON text / newline- or ';'-separated string / list of objects -> short unique strings (at most `cap`)."""
    if isinstance(value, str):
        v = value.strip()
        if v[:1] in "[{":
            try:
                value = json.loads(v)
            except ValueError:
                pass
        if isinstance(value, str):
            value = [p for p in re.split(r"[\n;]+|(?:^|\s)[-*•]\s+", value) if p.strip()]
    if isinstance(value, dict):
        value = list(value.values())
    if not isinstance(value, (list, tuple)):
        return []
    out: list[str] = []
    for x in value:
        if isinstance(x, dict):
            x = x.get("name") or x.get("title") or x.get("deliverable") or x.get("condition") or x.get("text") \
                or " ".join(str(v) for v in x.values() if isinstance(v, (str, int, float)))
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            x = str(x)
        if not isinstance(x, str):
            continue
        s = re.sub(r"\s+", " ", x).strip(" -*•\t")
        if not s:
            continue
        s = s if len(s) <= MAX_ITEM else s[: MAX_ITEM - 1] + "…"
        if s.lower() not in {o.lower() for o in out}:
            out.append(s)
        if len(out) >= cap:
            break
    return out


def normalize_plan(args) -> dict | None:
    """Plan dict {deliverables, key_conditions, assumptions} (cleaned, capped) or None when it has nothing usable."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict):
        return None
    for wrap in ("plan", "args", "arguments", "parameters"):   # {"plan": {...}} / {"args": {...}}
        if isinstance(args.get(wrap), (dict, str)) and not any(a in args for k in _ALIASES.values() for a in k):
            inner = normalize_plan(args[wrap])
            if inner:
                return inner
    low = {str(k).lower(): v for k, v in args.items()}
    plan = {}
    for key, names in _ALIASES.items():
        val = next((low[n] for n in names if n in low), None)
        plan[key] = _items(val, _CAPS[key]) if val is not None else []
    if not plan["deliverables"] and not plan["key_conditions"]:
        return None
    return plan


# --------------------------------------------------------------------------- deliverable kinds
_KINDS = (
    ("diagram", r"so do|diagram|wiring|dau day|di day|ban ve|\bsvg\b|kien truc|architecture|topic tree|cay topic|sequence|"
                r"trinh tu|bo tri|placement|schematic|mach dien"),
    ("chart", r"bieu do|\bchart\b|do thi|\bplot\b|\bgraph\b"),
    ("config", r"cau hinh|\bconfig|\byaml\b|esphome|node-?red|\bflow\b|luat canh bao|alert rule|ban do thanh ghi|modbus map|"
               r"register map|\bfile (?:luat|rule)\b"),
    ("bom", r"\bbom\b|bill of material|vat tu|danh sach (?:linh kien|vat tu|thiet bi)|bang linh kien|\blinh kien\b"),
)
KIND_LABELS = {"diagram": "file sơ đồ (SVG)", "chart": "file biểu đồ", "config": "file cấu hình/luật",
               "bom": "file hoặc bảng BOM/vật tư"}
_CONFIG_EXT = (".yaml", ".yml", ".json", ".csv", ".py", ".toml", ".ini")
_NOT_CONFIG = ("evidence.json", "backtest.json", "truth.json", "proposal.json")
_BOM_NAME = re.compile(r"bom|vat[ _-]?tu|parts|linh[ _-]?kien|material|danh[ _-]?sach|bill", re.I)


def deliverable_kinds(text: str) -> list[str]:
    f = _fold(text)
    return [k for k, pat in _KINDS if re.search(pat, f)]


def _kind_ok(kind: str, produced: dict[str, tuple[str, str]], final_text: str) -> bool:
    """`produced`: artifact path -> (tool category, tool name)."""
    for path, (cat, tool) in produced.items():
        low = path.lower()
        if kind == "diagram" and (cat == "draw" or low.endswith((".svg", ".png"))):
            return True
        if kind == "chart" and (("chart" in tool or re.search(r"chart|bieu|plot|graph", low)) or
                                (tool == "write_file" and low.endswith((".svg", ".png")))):
            return True
        if kind == "config" and (cat == "config" or (tool == "write_file" and low.endswith(_CONFIG_EXT))) \
                and low.rsplit("/", 1)[-1] not in _NOT_CONFIG:
            return True
        if kind == "bom" and (_BOM_NAME.search(low) or (tool == "write_file" and low.endswith((".csv", ".md", ".json", ".txt", ".xlsx")))):
            return True
    if kind == "bom":   # a BOM table written in the answer itself
        lines = [ln for ln in final_text.splitlines() if re.match(r"\s*(?:[-*|]|\d+[.)])\s*\S", ln)]
        if len(lines) >= 3 and re.search(r"\bbom\b|vat tu|linh kien", _fold(final_text)):
            return True
    return False


# --------------------------------------------------------------------------- word / number matching
_STOP = {"cho", "cua", "va", "voi", "tinh", "lap", "viet", "ket", "qua", "bang", "the", "and", "for", "theo", "nhung", "cac",
         "mot", "nay", "khi", "duoc", "can", "tao", "sinh", "thiet", "de", "xuat", "kiem", "tra", "danh", "gia", "bao", "cao",
         "file", "cua", "tai", "cap", "day", "may", "thong", "trong", "ngoai", "tren", "duoi", "den", "tu", "mm2", "xac", "dinh", "nen", "phai", "co",
         "ra", "hay", "hoac", "tai", "lieu", "cac", "gom", "bao", "gom", "ve", "so", "lieu", "gia", "tri"}
_SYN = {"nhom": ("aluminium", "aluminum", "alu"), "dong": ("copper", "current", "amp"), "sut": ("drop",), "tiet": ("cross", "mm2"),
        "nhiet": ("temp", "ambient", "celsius", "degc", "°c"), "dien": ("volt", "electric", "power"), "day": ("wire", "cable", "cap"),
        "cap": ("cable", "day", "wire"), "pin": ("battery", "cell"), "tre": ("delay", "latency"), "canh": ("alert", "alarm"),
        "nguong": ("threshold", "limit", "trip"), "khoang": ("distance", "range", "gap"), "dai": ("length", "chieu", "long"),
        "rong": ("width",), "cao": ("height", "high"), "thap": ("low",), "cong": ("power", "watt"), "suat": ("power", "rate"),
        "tan": ("freq",), "toc": ("speed", "rate", "baud"), "tai": ("load",), "moi": ("every", "interval", "period", "per"),
        "chu": ("period", "interval"), "ky": ("period", "interval", "cycle")}
_NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", _fold(text)) if len(w) >= 3 and w not in _STOP and not w.isdigit()]


def _numbers(text: str) -> list[float]:
    t = re.sub(r"mm2|mm²|mm\^2", " ", text, flags=re.I)
    out = []
    for m in _NUM.findall(t):
        try:
            out.append(float(m.replace(",", ".")))
        except ValueError:
            pass
    return out


def _has_number(v: float, corpus: list[float]) -> bool:
    tol = max(abs(v) * 0.005, 1e-9)
    return any(abs(v - c) <= tol for c in corpus)


def _word_hit(w: str, hay: str) -> bool:
    if w in hay:
        return True
    return any(s in hay for s in _SYN.get(w, ()))


def _words_ok(text: str, hay: str) -> bool:
    """>= 60 % of the significant words of `text` (rounded up, at least 1) occur in `hay`; vacuously true without words."""
    ws = _words(text)
    if not ws:
        return True
    return sum(_word_hit(w, hay) for w in ws) >= max(1, math.ceil(0.6 * len(ws)))


def args_text(calls: list) -> str:
    """Lower-case folded text of every real tool call's arguments."""
    parts = []
    for c in calls:
        a = c.get("args") if isinstance(c, dict) else getattr(c, "args", {})
        try:
            parts.append(json.dumps(a, ensure_ascii=False, default=str))
        except (TypeError, ValueError):
            parts.append(str(a))
    return _fold(" ".join(parts))


# --------------------------------------------------------------------------- the check
def check_plan(plan: dict | None, final_text: str, calls: list, produced: dict[str, tuple[str, str]],
               artifacts_only: bool = False) -> dict:
    """{"deliverables": [(text, why)], "conditions": [text]} — what the plan promised but the work does not show.
    `artifacts_only` (mid-run reminders): only the artifact-type deliverables still missing."""
    out = {"deliverables": [], "conditions": []}
    if not plan:
        return out
    if artifacts_only:
        for d in plan.get("deliverables", []):
            bad = [k for k in deliverable_kinds(d) if not _kind_ok(k, produced, "")]
            if bad:
                out["deliverables"].append((d, "chưa có " + " và ".join(KIND_LABELS[k] for k in bad)))
        return out
    folded_final = _fold(final_text)
    tool_names = " ".join(_fold(getattr(c, "name", "") or (c.get("name", "") if isinstance(c, dict) else "")).replace("_", " ")
                          for c in calls)
    prod_names = " ".join(_fold(p).replace("_", " ").replace("/", " ") for p in produced)
    deliver_hay = f"{folded_final} {tool_names} {prod_names}"
    for d in plan.get("deliverables", []):
        kinds = deliverable_kinds(d)
        bad = [k for k in kinds if not _kind_ok(k, produced, final_text)]
        if bad:
            out["deliverables"].append((d, "chưa có " + " và ".join(KIND_LABELS[k] for k in bad)))
        elif not kinds and not _words_ok(d, deliver_hay):
            out["deliverables"].append((d, "chưa được nêu trong kết luận/khuyến nghị"))
    hay = f"{folded_final} {args_text(calls)}"
    hay_nums = _numbers(final_text) + _numbers(" ".join(
        json.dumps(c.get("args") if isinstance(c, dict) else getattr(c, "args", {}), ensure_ascii=False, default=str) for c in calls))
    for cond in plan.get("key_conditions", []):
        nums = _numbers(cond)
        if (nums and not all(_has_number(n, hay_nums) for n in nums)) or not _words_ok(cond, hay):
            out["conditions"].append(cond)     # a number alone is not enough: "nhôm 25 mm2" with copper args must still be flagged
    return out


def format_gaps(gaps: dict) -> list[str]:
    lines = [f"Sản phẩm trong kế hoạch “{d}”: {why}" for d, why in gaps.get("deliverables", [])]
    if gaps.get("conditions"):
        lines.append("Điều kiện then chốt chưa thấy dùng trong tham số công cụ hay nêu trong kết luận: "
                     + "; ".join(f"“{c}”" for c in gaps["conditions"][:4]))
    return lines


def echo(plan: dict | None, gaps: dict | None = None, limit: int = 700) -> str:
    """Compact reminder of the plan for later turns (<= `limit` chars)."""
    if not plan:
        return ""
    parts = []
    for label, key in (("Sản phẩm", "deliverables"), ("Điều kiện", "key_conditions"), ("Giả định", "assumptions")):
        if plan.get(key):
            parts.append(f"{label}: " + "; ".join(plan[key]))
    text = "KẾ HOẠCH (bạn đã ghi; đừng ghi lại): " + " | ".join(parts)
    if gaps and gaps.get("deliverables"):
        text += " | Còn thiếu: " + "; ".join(d for d, _ in gaps["deliverables"][:3])
    return text if len(text) <= limit else text[: limit - 1] + "…"
