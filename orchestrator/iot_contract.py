"""Deterministic extraction, answer checks and evidence-backed composition for IoT reports."""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Deliverable:
    id: str
    source_span: str
    kind: str
    unit: str | None = None


HEADING = "### Trả lời từng yêu cầu"
_PATTERNS = {
    "count": r"bao nhieu lan|may lan|so lan|so (?:luong|mau|su kien)|how many|(?:event |sample )?count(?:s|ed)?\b|number of",
    "time": r"may gio|luc nao|khi nao|thoi diem|moc gio|gio dia phuong|"
            r"\bwhen\b|what time|local time|timestamps?|(?:start|end) time|time of",
    "duration": r"bao lau|keo dai|thoi luong|thoi gian (?:gian doan|mat ket noi|hoat dong|cho|tat|dung)|"
                r"may (?:giay|phut|ngay)|how long|how many (?:milliseconds?|seconds?|minutes?|hours?|days?)|"
                r"durations?|elapsed time|uptime|downtime",
    "device/entity": r"(?:thiet bi|cam bien|kenh|tram|nut|may|may bom|bom|van|cong|bo dieu khien|dong ho|doi tuong|nguon|id|gateway) nao|"
                     r"which (?:device|sensor|channel|station|node|pump|valve|meter|controller|gateway|port|id|unit|entity|source)s?\b|"
                     r"(?:ten|ma) (?:thiet bi|cam bien|kenh|tram)|(?:device|sensor|channel|entity) (?:name|id)",
    "list": r"liet ke|ke ten|danh sach|\blist\b|enumerate|itemize",
    "recommendation": r"de xuat|khuyen nghi|kien nghi|(?:nen|can) lam gi|recommend(?:ation)?s?\b|suggest(?:ions?)?\b|"
                      r"next steps?|what should",
}
_CUES = "|".join(_PATTERNS.values())
_ACTION = (r"hay|vui long|cho biet|cho toi biet|tim|xac dinh|bao cao|trinh bay|giai thich|phan tich|"
           r"tom tat|mo ta|kiem tra|so sanh|danh gia|ket luan|tra loi|phan biet|"
           r"please|report|identify|determine|explain|describe|analy[sz]e|summari[sz]e|compare|check|assess|"
           r"verify|give|show|tell(?: me)?|find|provide")
_QUANTITY = r"tinh|tinh toan|do|uoc tinh|tong hop|calculate|estimate|measure|compute|quantify"
_QUANTITY_METRIC = (r"(?:tong )?(?:nang luong|dien nang|cong suat|dien ap|dong dien|nhiet do|luu luong|luong ro ri|"
                    r"the tich|energy|power|voltage|current|temperature|volume|flow(?: rate)?)\b")
_FILE_ACTION = (r"(?:luu|xuat|tao|ghi|ve|sinh|dinh kem|viet) (?:ra |vao )?(?:tep|file|bao cao|so do|cau hinh)|"
                r"(?:luu|xuat|ghi) (?:vao|ra)\b|(?:save|export|write|create|generate|attach|draw|render)"
                r"(?:\s+\w+){0,4}\s+(?:file|report|diagram|config(?:uration)?)\b")
_FILE = re.compile(r"[\w./-]+\.(?:xlsx?|jsonl?|ndjson|ya?ml|csv|tsv|txt|md|svg|png|pdf|html|st|xml|"
                   r"log|parquet|zip|jpe?g|webp|toml|ini|conf|acl|sql|py|sh|dot)\b", re.I)
_YES_NO = r"\bco\b.{1,160}\b(?:khong|hay khong)\b|\blieu\b.+|^(?:(?:please )?(?:check|verify) (?:if|whether)|whether)\b"
_EN_QUESTION = r"^(?:is|are|was|were|has|have|did|does|do|can|could|should|will|would)\b"
_START = re.compile(rf"(?:{_CUES}|{_ACTION}|{_QUANTITY}|dem|{_FILE_ACTION}|{_EN_QUESTION}|\bco\b.+\bkhong\b)\b", re.I)
_BOUNDARY = re.compile(r"\n+|(?<=[^\s.!?;])[!?;]+(?=\s|$)|(?<=[^\s.])\.(?=\s|$)")
_CONJUNCTION = re.compile(r"(?:,\s*(?:(?:and|va)\s+)?|\s+(?:and|va|roi|sau do|dong thoi)\s+)")
_BULLET = re.compile(r"^\s*(?:[-*+•]\s+|\(?\d{1,3}[.)]\s+|[a-zA-Z][.)]\s+)")
_PARENTHETICAL = re.compile(r"\([^()]*\)")
_COUNT_VERB = re.compile(r"^(?:(?:hay|vui long|can)\s+)?(dem)\b(?!\s+(?:co|nay|qua|hom|truoc|sau)\b)")
_NUMBER = r"[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:[eE][+-]?\d+)?"
_CLOCK = r"(?<![\d+−-])(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?!\d)"
_INTEGER = r"(?<![\w:.,/+-])\+?\d+(?![\w:/-]|[.,]\d)"
_UNIT_NAMES = {
    "kWh": r"kwh|kilowatt[- ]hours?", "Wh": r"wh|watt[- ]hours?", "MWh": r"mwh|megawatt[- ]hours?",
    "kW": r"kw|kilowatts?", "W": r"w|watts?", "mW": r"mw|milliwatts?",
    "mAh": r"mah", "Ah": r"ah", "mA": r"ma", "A": r"a|amps?|amperes?",
    "mV": r"mv", "V": r"v|volts?", "°C": r"°\s*c|deg\s*c|do c|celsius", "°F": r"°\s*f|do f|fahrenheit",
    "Hz": r"hz", "kHz": r"khz", "MHz": r"mhz", "dBm": r"dbm", "dB": r"db",
    "ppm": r"ppm", "%RH": r"%\s*rh", "%": r"%|percent|phan tram", "bar": r"bar", "kPa": r"kpa",
    "Pa": r"pa", "Ω": r"ω|ohms?",
    "m³/h": r"m[3³]\s*(?:/\s*(?:hours?|gio|h)|moi gio|per hour|h[-−]1)",
    "m³": r"m[3³]", "L/min": r"l\s*/\s*min", "L": r"liters?|litres?|lit|l",
    "GB": r"gb", "MB": r"mb", "KB": r"kb", "kbps": r"kbps", "Mbps": r"mbps",
    "m": r"meters?|metres?|met|m", "km": r"km|kilometers?|kilometres?", "mm": r"mm",
    "ms": r"ms|milliseconds?|mili giay", "s": r"s|sec(?:ond)?s?|giay", "min": r"minutes?|phut|min",
    "h": r"h|hrs?|hours?|gio", "d": r"days?|ngay",
}
_DURATION_UNITS = ("ms", "s", "min", "h", "d")
# Single-letter symbols in an unquantified request are case-sensitive, e.g. "as A", not the article "a".
_UNIT_CUE = re.compile(r"\b(?:theo|don vi|tinh bang|measured in|in units of|express(?:ed)? in|in|as)\s*$")
_UNIT_SCAN = re.compile("|".join(
    f"(?P<U{i}>(?<![a-z])(?:{expr})(?![a-z0-9/²³]|\\s*/))"
    for i, expr in enumerate(_UNIT_NAMES.values())
))
_UNIT_KEYS = {f"U{i}": unit for i, unit in enumerate(_UNIT_NAMES)}
_DURATION_EXPR = "|".join(_UNIT_NAMES[u] for u in _DURATION_UNITS)
_UNKNOWN = re.compile(r"^(?:chua (?:xac dinh|ro|biet)|khong (?:ro|biet|du du lieu|xac dinh(?: duoc)?|co du (?:bang chung|du lieu))|"
                      r"(?:du lieu|bang chung) khong du|unknown|undetermined|not (?:known|available|determined)|"
                      r"n/?a\b|cannot (?:tell|determine)|insufficient (?:data|evidence)|tbd\b)")
_LIST = re.compile(r"[,;]|\s+(?:va|and)\s+|\||^(?:\d+[.)]|[-*•])\s+")
_RECOMMEND = re.compile(r"^(?:nen|can|hay|de xuat|khuyen nghi|"
                        r"kiem tra|thay|do|ghi|theo doi|giam|tang|doi|cap nhat|bao tri|cach ly|"
                        r"inspect|check|monitor|replace|measure|record|adjust|reduce|increase|review|"
                        r"recommend|consider|calibrate|verify|isolate|run|use|keep|add|set)\b")
_ENTITY = re.compile(r"(?<!\w)(?:[A-Za-z][\w]*[-_/][\w-]+|[A-Za-z]+\d[\w-]*|"
                     r"[A-Z]{2,}(?:\s+\d+)?|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
_SECTION = re.compile(r"^#{2,6}\s+tra loi tung yeu cau\s*$")
_ANSWER = re.compile(r"^\s*(?:[-*+]\s+)?\[\s*(D\d+)\s*\]\s*(?:[:–-]\s*)?(.*?)\s*$", re.I)


def _fold_map(text: str) -> tuple[str, list[int]]:
    chars, offsets = [], []
    for i, original in enumerate(text):
        for char in unicodedata.normalize("NFD", original.lower().replace("đ", "d")):
            if not unicodedata.combining(char):
                chars.append(char)
                offsets.append(i)
    return "".join(chars), [*offsets, len(text)]


def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
                   if not unicodedata.combining(c))


def _requested_unit(source: str, folded: str, offsets: list[int], *, allow_duration: bool) -> str | None:
    bare = []
    for match in _UNIT_SCAN.finditer(folded):
        unit = _UNIT_KEYS[match.lastgroup]
        if not allow_duration and (unit in _DURATION_UNITS or unit == "m"):
            continue
        spelling = source[offsets[match.start()]:offsets[match.end()]]
        if _UNIT_CUE.search(folded[:match.start()]):
            if unit != "A" or spelling == "A":
                return unit
        if not re.search(r"\d\s*$", folded[:match.start()]) and (
                unit in {"kWh", "Wh", "MWh", "°C", "°F", "%RH", "%", "m³", "m³/h", "L/min"} or
                spelling in {"V", "A", "W", "kW", "mW", "L", "mV", "mA", "Hz"}):
            bare.append(unit)
    return bare[0] if len(set(bare)) == 1 else None


def _kind(source: str, *, explicit: bool) -> tuple[str, str | None] | None:
    text, offsets = _fold_map(source)
    has_action = bool(re.search(rf"^(?:{_ACTION}|{_QUANTITY})\b", text))
    cue_text = text if has_action or explicit else _PARENTHETICAL.sub(" ", text)
    found = {key for key, pattern in _PATTERNS.items() if re.search(rf"\b(?:{pattern})\b", cue_text)}
    count = _COUNT_VERB.match(cue_text)
    if count:
        word = unicodedata.normalize("NFC", source[offsets[count.start(1)]:offsets[count.end(1)]]).lower()
        if word == "đếm" or (word not in {"đêm", "dêm"} and "time" not in found):
            found.add("count")
    if re.search(rf"\b(?:{_FILE_ACTION})", text) or (_FILE.search(source) and re.match(
            r"^(?:(?:hay|please) )?(?:ghi|luu|xuat|tao|ve|sinh|viet|save|export|write|create|generate|draw)\b", text)):
        return "file", None
    if "recommendation" in found and re.match(r"^(?:hay |please )?(?:de xuat|khuyen nghi|kien nghi|recommend|suggest)", text):
        return "recommendation", None
    if "list" in found and re.match(r"^(?:hay |please )?(?:liet ke|ke ten|list|enumerate|itemize)", text):
        return "list", None
    if "duration" in found and not re.search(r"may gio (?:dia phuong|sang|chieu|toi)|what time|\bluc nao\b", text):
        unit = _requested_unit(source, text, offsets, allow_duration=True)
        return "duration", unit if unit in _DURATION_UNITS else None
    if "count" in found:
        return "count", None
    if "time" in found:
        return "time", None
    if "device/entity" in found:
        return "device/entity", None
    if re.search(_YES_NO, text) and (explicit or has_action or re.search(r"\bkhong\s*$", text)):
        return "yes/no", None
    if explicit and re.search(_EN_QUESTION, text):
        return "yes/no", None
    unit = _requested_unit(source, text, offsets, allow_duration=False)
    quantitative = bool(re.match(rf"^(?:(?:hay|please|can) +)?(?:{_QUANTITY})\b", text))
    if unit and (has_action or quantitative or explicit or re.match(_QUANTITY_METRIC, text) or
                 re.search(r"bao nhieu|how much", text)):
        return "energy/number-with-unit", unit
    if quantitative and re.search(r"\b(?:nang luong|dien nang|energy)\b", text):
        return "energy/number-with-unit", None
    if quantitative or re.search(r"bao nhieu|how much", text):
        return "energy/number-with-unit", None
    if "recommendation" in found:
        return "recommendation", None
    if "list" in found or has_action:
        return "list", None
    return None


def extract_contract(task_text: str) -> list[Deliverable]:
    """Return deliverables in source order, keeping each original clause verbatim."""
    parts = []
    start = 0
    for boundary in _BOUNDARY.finditer(task_text):
        # A numbered list marker such as "1." belongs to the next words on that line.
        if boundary[0] == "." and re.fullmatch(r"\s*(?:\d{1,3}|[A-Za-z])", task_text[start:boundary.start()]):
            continue
        parts.append((task_text[start:boundary.start()], boundary[0]))
        start = boundary.end()
    parts.append((task_text[start:], ""))
    deliverables, seen = [], set()
    for part, punctuation in parts:
        bullet = _BULLET.match(part)
        part = part[bullet.end():] if bullet else part.lstrip()
        folded, offsets = _fold_map(part)
        end = len(part)
        boundaries = [end]
        for join in reversed(list(_CONJUNCTION.finditer(folded))):
            following = folded[join.end():]
            if (_START.match(following) or re.match(rf"bao nhieu\b|how much\b|{_QUANTITY_METRIC}", following)) and _kind(
                    part[offsets[join.end()]:end].strip(), explicit=bool(bullet or punctuation == "?")):
                end = offsets[join.start()]
                boundaries.extend((offsets[join.end()], end))
        boundaries.append(0)
        boundaries.reverse()
        for start, end in zip(boundaries[::2], boundaries[1::2]):
            source = part[start:end].strip()
            classified = _kind(source, explicit=bool(bullet or punctuation == "?")) if source else None
            key = _fold(source)
            if classified and key not in seen:
                seen.add(key)
                deliverables.append(Deliverable(f"D{len(deliverables) + 1}", source, *classified))
    return deliverables


def prompt_block(contract: list[Deliverable]) -> str:
    if not contract:
        return ""
    items = [f"[{d.id}] {d.source_span} ({d.kind}{', ' + d.unit if d.unit else ''})" for d in contract]
    return ("\nCÁC Ý PHẢI TRẢ LỜI\n" + "\n".join(items) +
            f"\nTrong finish(conclusion), viết mục \"{HEADING}\". Mỗi ý một dòng theo dạng "
            "[Dn] <câu trả lời cụ thể kèm số, đơn vị hoặc mốc giờ>. "
            "Dùng kết quả công cụ. Nếu thiếu dữ liệu, ghi \"chưa xác định\".\n")


def answer_section(text: str) -> tuple[bool, dict[str, str]]:
    """Read only tagged lines in the requested Markdown section; duplicates are ambiguous."""
    active, found, answers = False, False, {}
    for line in text.splitlines():
        folded = _fold(line.strip()).rstrip(": ")
        if _SECTION.fullmatch(folded):
            active = found = True
        elif line.lstrip().startswith("#"):
            active = False
        elif active and (match := _ANSWER.fullmatch(line)):
            key = match[1].upper()
            answers[key] = "" if key in answers else match[2]
    return found, answers


def _with_unit(text: str, unit: str) -> bool:
    return bool(re.search(rf"(?<![\w.]){_NUMBER}\s*(?:{_UNIT_NAMES[unit]})(?![\w/]|\s*/)", text))


def requested_files(source: str) -> tuple[set[str], bool]:
    """Recognize explicit output lists and keep alternatives interchangeable."""
    separators = re.compile(r"\b(?:tu|dua tren|from|based on|using|as input)\b")
    source = re.sub(r"\([^()]*\)", "", source)
    match = separators.search(_fold(source))
    if match:
        # Folded offsets can differ for text with decomposed accents.
        _, offsets = _fold_map(source)
        source = source[:offsets[match.start()]]
    filenames = list(_FILE.finditer(source))
    paths = {match[0] for match in filenames}
    joins = [_fold(source[left.end():right.start()]).strip(" \t`*'\"")
             for left, right in zip(filenames, filenames[1:])]
    required = len(paths) > 1 and all(re.fullmatch(r",?\s*(?:va|and)|,|&", join) for join in joins)
    return paths, required


def valid_answer(d: Deliverable, answer: str, artifacts: set[str] | None = None) -> bool:
    text = _fold(answer).strip(" `*_.…")
    if not text or _UNKNOWN.match(text) or text in {"none", "khong co thong tin", "todo", "-", "—"} or text.endswith("?"):
        return False
    if d.kind == "count":
        return bool(re.search(_INTEGER, text))
    if d.kind == "time":
        return bool(re.search(_CLOCK, text))
    if d.kind == "duration":
        if d.unit:
            return _with_unit(text, d.unit)
        return bool(re.search(rf"(?<![\w.]){_NUMBER}\s*(?:{_DURATION_EXPR})(?![\w/])", text) or
                    re.search(r"(?<!\d)\d{2,}:[0-5]\d:[0-5]\d(?!\d)", text))
    if d.kind == "energy/number-with-unit":
        return any(_with_unit(text, unit) for unit in ((d.unit,) if d.unit else _UNIT_NAMES))
    if d.kind == "device/entity":
        return bool(_ENTITY.search(answer) or re.search(r"[\"“`][\w][\w .-]*[\"”`]", answer) or
                    re.search(r"\b(?:cam bien|thiet bi|kenh|tram|may bom|gateway|sensor|channel|pump)\s+"
                              r"(?:[a-z]\b|\d+\b)", text))
    if d.kind == "yes/no":
        return bool(re.match(r"(?:co|khong|dung|sai|yes|no|true|false|correct|incorrect)\b", text) and
                    not re.match(r"(?:co the|co le|co kha nang|khong chac|khong the ket luan|no idea|no way to tell)\b", text))
    if d.kind == "recommendation":
        return bool(_RECOMMEND.match(text) and len(text.split()) >= 2)
    if d.kind == "file":
        requested, require_all = requested_files(d.source_span)
        paths = set(_FILE.findall(answer))
        if artifacts is not None:
            paths &= artifacts
        return requested <= paths if require_all else bool(paths and (not requested or paths & requested))
    return bool(_LIST.search(text) and re.search(r"[a-z0-9]", text) or _ENTITY.search(answer) or
                len(re.findall(r"\b[\w-]+\b", text)) >= 3)


# Scope candidates by the measured signal/step rather than selecting the first number in a summary.
_SCOPE_WORDS = set(("hay vui long cho biet toi nao may bao nhieu dem so lan mot cac su kien at in on the how many when what "
                    "time local gio dia phuong luc thoi diem tinh tong count number calculate compute estimate of "
                    "was were is are did does do co khong long duration bao lau seconds minutes hours theo bang "
                    "kwh wh mwh energy nang luong power dien tieu thu total report ghi xuat luu vao tep file").split())


def _scope(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", _fold(text))) - _SCOPE_WORDS


def _tool_facts(call, d: Deliverable):
    data, args = call.data or {}, call.args or {}
    if d.kind == "file":
        for path in call.artifacts:
            if isinstance(path, str):
                yield path, path
    if call.name == "calc_formula" and d.kind in {"energy/number-with-unit", "duration", "count"}:
        for step in data.get("steps", []):
            value, unit = step.get("value"), step.get("unit")
            if isinstance(value, (int, float)) and math.isfinite(value):
                label_text = step.get("label") or step.get("name") or ""
                suffix = f" {unit}" if unit else ""
                yield label_text, f"{label_text} = {value:g}{suffix}"
    elif call.name.startswith("calc_") and d.kind in {"energy/number-with-unit", "duration", "count"}:
        for k, v in data.items():
            if isinstance(v, (int, float)) and math.isfinite(v) and not isinstance(v, bool):
                yield k, f"{k} = {v:g}"
    if call.name in {"decode_can", "parse_broker_log"} and isinstance(data, dict):
        if call.name == "parse_broker_log":
            for cid, cnt in (data.get("takeover_counts") or {}).items():
                if d.kind == "count":
                    yield cid, f"{cid}: {cnt} lần"
            for ip, info in (data.get("auth_failures_by_ip") or {}).items():
                if isinstance(info, dict):
                    if d.kind == "count":
                        yield ip, f"{ip}: {info.get('count', 0)} lần"
                    elif d.kind == "time" and info.get("first_utc"):
                        yield ip, f"{ip}: {info['first_utc']}"
        for k, v in data.items():
            if isinstance(v, (int, float, str)) and not isinstance(v, bool):
                yield k, f"{k}: {v}"
    if call.name != "analyze_table":
        return
    operation = args.get("operation")
    column = args.get("column", "")
    if operation == "correlate_events" and d.kind in {"count", "list", "time"}:
        cnt = data.get("count")
        pairs = data.get("pairs") or []
        if isinstance(cnt, int):
            if d.kind == "count":
                yield column or "correlate", f"{column or 'correlate'}: {cnt} cặp"
            elif d.kind == "time" and len(pairs) == 1:
                b_ts = (pairs[0].get("b") or {}).get("ts") or (pairs[0].get("a") or {}).get("ts")
                if b_ts:
                    yield column or "correlate", f"{column or 'correlate'}: {b_ts}"
        return
    for result in data.get("groups", [data]):
        group = result.get("group")
        if group is None:
            group = args.get("group_value")
        if group is not None:
            group_id = r"\s+".join(re.escape(part) for part in str(group).split())
            if not group_id or not re.search(rf"(?<![\w./-]){group_id}(?![\w/-]|\.[\w])", d.source_span):
                continue
        label = f"{group} / {column}" if group is not None else column
        if not label:
            continue
        if d.kind == "count" and operation == "count_events" and isinstance(result.get("count"), int):
            yield label, f"{label}: {result['count']} lần ({args.get('condition', '== 1')})"
        elif d.kind == "duration" and operation in {"extract_intervals", "threshold_excursions"}:
            longest = bool(re.search(r"dai nhat|lau nhat|longest|maximum", _fold(d.source_span)))
            value = (result.get("longest_interval") or {}).get("duration_s") if longest else result.get("total_duration_s")
            if isinstance(value, (int, float)) and math.isfinite(value):
                yield label, f"{label}: {value} s ({'dài nhất' if longest else 'tổng'})"
        elif d.kind == "time" and operation == "count_events":
            stamps = [event["ts"] for event in result.get("events", []) if event.get("ts")]
            if len(stamps) == 1:
                yield label, f"{label}: {stamps[0]}"
        elif d.kind == "energy/number-with-unit" and operation == "integrate_timeseries":
            value, unit = result.get("integral"), result.get("unit")
            if isinstance(value, (int, float)) and math.isfinite(value) and unit and result.get("included_duration_s"):
                yield label, f"{label}: {value} {unit}"
        elif operation == "counter_delta":
            if (d.kind == "count" and isinstance(result.get("reset_count"), int)
                    and re.search(r"\b(reset|rollover|dat lai|ve 0)\b", _fold(d.source_span))):
                yield label, f"{label}: {result['reset_count']} lần reset"
            elif (d.kind == "energy/number-with-unit" and "/" not in (d.unit or "")
                  and isinstance(result.get("total_delta"), (int, float))):
                u = result.get("unit") or ""
                yield label, f"{label}: {result['total_delta']:g}{(' ' + u) if u else ''}"
        elif operation == "counter_rate_by_window" and isinstance(result.get("daily"), list) and result["daily"]:
            text = _fold(d.source_span)
            daily_request = re.search(r"\b(tung ngay|theo ngay|moi ngay|daily|per day|each day)\b", text)
            if ((len(result["daily"]) == 1 or daily_request)
                    and (re.search(r"toc do|rate|moi gio|per hour|/h\b", text) or (d.unit and "/" in d.unit))):
                rates = "; ".join(f"{it['date']}: {it['median_rate_per_hour']:g}" for it in result["daily"][:7])
                u = result.get("unit") or "đơn vị/giờ"
                yield label, f"{label}: {rates} {u}"
        elif operation == "aggregate_by_group":
            val = result.get("value")
            if isinstance(val, (int, float)) and math.isfinite(val):
                u = result.get("unit") or ""
                yield label, f"{label} ({result.get('fn', args.get('fn', 'mean'))}): {val:g}{(' ' + u) if u else ''}"


def compose_answers(contract: list[Deliverable], calls: list, artifacts: set[str]) -> dict[str, str]:
    """Fill only unambiguous typed facts. Preserve the tool's value and unit."""
    answers = {}
    for d in contract:
        if d.kind == "file":
            requested, require_all = requested_files(d.source_span)
            if require_all:
                if requested <= artifacts:
                    answers[d.id] = ", ".join(sorted(requested))
                continue
        scope = _scope(d.source_span)
        candidates = set()
        for call in calls:
            if not call.ok or call.denied or call.summary.startswith("Đã gọi y hệt"):
                continue
            if d.kind == "time" and re.search(r"gio dia phuong|local time", _fold(d.source_span)) and not (
                    call.args.get("tz") or call.args.get("utc_offset")):
                continue
            for label, answer in _tool_facts(call, d):
                if d.kind == "file":
                    if not _FILE.search(d.source_span):
                        continue
                else:
                    # The same device can have several signals. A matching group alone proves nothing.
                    metric = _scope(call.args.get("column") or label)
                    if not metric or not metric <= scope:
                        if scope or not d.unit or d.kind != "energy/number-with-unit":
                            continue
                if "\n" not in answer and valid_answer(d, answer, artifacts):
                    candidates.add(answer)
        if len(candidates) == 1:
            answers[d.id] = candidates.pop()
    return answers
