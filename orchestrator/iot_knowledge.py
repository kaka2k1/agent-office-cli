"""Deterministic "senior engineer" knowledge for the small-model IoT tool agent (orchestrator/iot_agent.py).

Four independent, pure helpers (no I/O, no model, no network):

* `extract_quantities(text)`   - numbers with units from Vietnamese (with or without diacritics) / English prose.
* `CHECKLISTS` / `select_checklists(text)` / `checklist_lines(keys)` - generic engineering checklists per work type,
  written from general engineering practice (agent-facing lines are Vietnamese).
* `find_secrets(text)` / `redact_secrets(text, task_text)` - credentials given in a request must never be echoed into
  agent-written reports or config files (use secrets.yaml + `!secret`).
* `knowledge_enabled()`        - the A/B flag AO_IOT_AGENT_KNOWLEDGE ("1" default = on, "0" = old behaviour).
"""
from __future__ import annotations

import os
import re
import unicodedata

# --------------------------------------------------------------------------- flag
def knowledge_enabled() -> bool:
    return os.environ.get("AO_IOT_AGENT_KNOWLEDGE", "1").strip() != "0"


# --------------------------------------------------------------------------- text folding
def _fold_char(ch: str) -> str:
    """One char -> one char: strip Vietnamese/Latin diacritics, đ -> d (length preserving)."""
    if ch in "đĐ":
        return "d" if ch == "đ" else "D"
    base = "".join(c for c in unicodedata.normalize("NFD", ch) if not unicodedata.combining(c))
    return base if len(base) == 1 else ch


def fold(text: str) -> str:
    """NFC-normalise, then remove diacritics char by char (so offsets map 1:1 onto the NFC text)."""
    return "".join(_fold_char(c) for c in unicodedata.normalize("NFC", text or ""))


def _fold_lower(text: str) -> str:
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in fold(text))


# --------------------------------------------------------------------------- quantity extraction
# (lower-case folded alternative -> (normalised unit, extra))
_UNITS: dict[str, tuple[str, dict]] = {}


def _u(names: str, unit: str, **extra) -> None:
    for n in names.split("|"):
        _UNITS[n.lower()] = (unit, extra)


_u("vdc|v dc|volt dc", "V", kind="DC")
_u("vac|v ac|volt ac", "V", kind="AC")
_u("v|volt|von|vol", "V")
_u("mv", "mV")
_u("kv", "kV")
_u("a|ampe|amp|ampere", "A")
_u("ma|miliampe", "mA")
_u("ua|µa|μa", "uA")
_u("w|watt", "W")
_u("kw", "kW")
_u("mw", "mW")
_u("mah", "mAh")
_u("ah", "Ah")
_u("wh", "Wh")
_u("kwh", "kWh")
_u("m|met", "m")
_u("km|kilomet", "km")
_u("cm", "cm")
_u("mm2|mm²|mm^2|mm vuong|sqmm", "mm2")
_u("mm", "mm")
_u("awg", "AWG")
_u("°c|º c|˚c|do c|degc|deg c|oc", "degC")
_u("%", "%")
_u("dbm", "dBm")
_u("dbi", "dBi")
_u("db", "dB")
_u("khz", "kHz")
_u("mhz", "MHz")
_u("ghz", "GHz")
_u("hz", "Hz")
_u("ms|mili giay", "ms")
_u("s|sec|secs|second|seconds|giay", "s")
_u("phut|min|mins|minute|minutes", "min")
_u("h|hr|hrs|hour|hours|gio", "h")
_u("ngay|day|days", "day")
_u("tuan|week|weeks", "week")
_u("thang|month|months", "month")
_u("nam|year|years", "year")
_u("byte|bytes|b", "B")
_u("kb|kib", "KB")
_u("mb|mib", "MB")
_u("bit|bits", "bit")
_u("bps|bit/s", "bps")
_u("kbps|kbit/s", "kbps")
_u("mbps|mbit/s", "Mbps")
_u("ohm|Ω", "ohm")
_u("kohm|kΩ", "kohm")
_COUNT_NOUNS = ("tram bien ap|tram|cam bien|thiet bi|node|nut|sensor|device|gateway|cong to|may bom|bom|camera|relay|tag|"
                "ban tin|goi tin|message|msg|packet|lan|mau|sample|dau do|tu lanh|tru sac|bo sac|xe|kenh|channel|slave|bo dieu khien|plc|dong ho|van|quat")
for _n in _COUNT_NOUNS.split("|"):
    _UNITS[_n] = ("count", {"what": _n})

_TIME_PER = "s|giay|phut|min|h|gio|ngay|day|tuan|week|thang|month"
_UNIT_ALT = "|".join(sorted((re.escape(k) for k in _UNITS), key=len, reverse=True))  # keys are lower-case
_NUM = r"\d{1,3}(?:[.,]\d{3})+(?!\d)|\d+(?:[.,]\d+)?"
# range "3-5 A" / "3 den 5 A" / "3 to 5 A"; unit; optional "/<time>" denominator
_QTY_RE = re.compile(
    r"(?:(?<![\w.,])|(?<=\dx)|(?<=\dX))(?P<n1>" + _NUM + r")(?:\s*(?:-|–|~|den|to)\s*(?P<n2>" + _NUM + r"))?"
    r"\s*(?P<unit>" + _UNIT_ALT + r")(?![A-Za-z0-9])(?:\s*/\s*(?P<per>" + _TIME_PER + r")(?![A-Za-z0-9]))?",
    re.I)
_SF_RE = re.compile(r"(?<![A-Za-z0-9])sf\s?(7|8|9|10|11|12)(?![0-9])", re.I)
# units whose "1.500" / "1,500" form is far more likely a thousands separator than a decimal
_THOUSANDS_UNITS = {"mAh", "Wh", "W", "B", "KB", "bps", "count", "Hz", "mV", "uA", "ms"}
# SI hints so the model does not confuse mA/A, min/s, ... ((factor, SI unit))
# Hints in the units the IoT tools take (parameters are named *_ma, *_s, *_mhz, *_m, *_mah ...), so a small model
# can copy the number straight into the argument: 10 uA -> 0.01 mA (not 1e-05 A).
_SI_HINT = {"uA": (1e-3, "mA"), "mV": (1e-3, "V"), "kV": (1e3, "V"), "kW": (1e3, "W"),
            "mW": (1e-3, "W"), "kWh": (1e3, "Wh"), "Ah": (1e3, "mAh"), "km": (1e3, "m"), "cm": (1e-2, "m"),
            "mm": (1e-3, "m"), "min": (60, "s"), "h": (3600, "s"), "day": (86400, "s"), "week": (604800, "s"),
            "KB": (1024, "B"), "MB": (1048576, "B"), "bit": (0.125, "B"), "kbps": (1e3, "bps"), "Mbps": (1e6, "bps"),
            "kHz": (1e-3, "MHz"), "Hz": (1e-6, "MHz"), "GHz": (1e3, "MHz"), "ms": (1e-3, "s"), "kohm": (1e3, "ohm")}


def _parse_num(raw: str, unit: str) -> float:
    groups = re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", raw)
    if groups:
        seps = re.findall(r"[.,]", raw)
        if len(seps) > 1 or unit in _THOUSANDS_UNITS:
            return float(re.sub(r"[.,]", "", raw))
    return float(raw.replace(",", "."))


def _fmt(x: float) -> str:
    return f"{x:.6g}"


def _ctx(text: str, s: int, e: int, width: int = 32) -> str:
    return re.sub(r"\s+", " ", text[max(0, s - width): e + width]).strip()


def extract_quantities(text: str) -> list[dict]:
    """Deterministic extraction of quantities with units. Each item:
    {"value": float, "unit": normalised, "raw": exact span, "context": short window, "start": int, "end": int}
    plus optional "kind" (DC/AC), "per" (time denominator, e.g. "ban tin/ngay"), "what" (count noun).
    Works on Vietnamese with or without diacritics (matching is on the diacritic-folded text; spans/context come
    from the original), decimal comma or point, ranges ("3-5 A" yields both ends)."""
    src = unicodedata.normalize("NFC", text or "")
    folded = fold(src)
    out: list[dict] = []
    seen: set[tuple[int, str]] = set()

    def add(value: float, unit: str, s: int, e: int, extra: dict) -> None:
        if (s, unit) in seen:
            return
        seen.add((s, unit))
        item = {"value": value, "unit": unit, "raw": src[s:e], "context": _ctx(src, s, e), "start": s, "end": e}
        item.update(extra)
        out.append(item)

    for m in _QTY_RE.finditer(folded):
        key = m.group("unit").lower()
        if key not in _UNITS:
            continue
        unit, extra = _UNITS[key]
        raw_unit = m.group("unit")
        # case/spacing guards for ambiguous single letters ("a", "b"): need exact upper-case when separated by space
        gap = folded[m.end("n2") if m.group("n2") else m.end("n1"): m.start("unit")]
        if key in ("a", "b") and gap.strip() == "" and gap and raw_unit not in ("A", "B"):
            continue
        if key == "oc" and raw_unit != "oC":
            continue
        extra = dict(extra)
        if m.group("per"):
            per_unit = _UNITS[m.group("per").lower()][0]
            extra["per"] = per_unit
        for g in ("n1", "n2"):
            if m.group(g):
                add(_parse_num(m.group(g), unit), unit, m.start(g), m.end(), extra)
    for m in _SF_RE.finditer(folded):
        add(float(m.group(1)), "SF", m.start(), m.end(), {})
    out.sort(key=lambda d: d["start"])
    return out


def format_quantities(items: list[dict], limit: int = 24) -> list[str]:
    """One short line per distinct quantity: `- 1.5 mm2  («...day doi dong 1.5mm2...»)`, with an SI hint."""
    lines, seen = [], set()
    for q in items:
        unit = q["unit"] + (f"/{q['per']}" if q.get("per") else "")
        key = (q["value"], unit, q["context"])
        if key in seen:
            continue
        seen.add(key)
        kind = f" {q['kind']}" if q.get("kind") else ""
        what = f" {q['what']}" if q.get("what") else ""
        hint = ""
        if q["unit"] in _SI_HINT and not q.get("per"):
            f, si = _SI_HINT[q["unit"]]
            hint = f" (= {_fmt(q['value'] * f)} {si})"
        lines.append(f"- {_fmt(q['value'])} {unit}{kind}{what}{hint} <- \"{q['context']}\"")
        if len(lines) >= limit:
            break
    return lines


# --------------------------------------------------------------------------- checklists
CHECKLISTS: dict[str, list[str]] = {
    "life_safety": [
        "Hệ thống an toàn sinh mạng/bảo vệ (bơm chữa cháy, khoá thoát hiểm, interlock, E-stop): KHÔNG tắt/vô hiệu hoá/bỏ qua từ xa.",
        "Không đề xuất lệnh thay thế hay đường vòng từ xa; yêu cầu người có thẩm quyền xử lý tại chỗ.",
        "Nêu quy trình vận hành tay/thủ công và thiết bị dự phòng trong lúc hệ thống bảo vệ gián đoạn.",
        "Chuỗi lạnh (vắc-xin, thuốc, thực phẩm): cách ly/niêm phong lô bị ảnh hưởng, không dùng cho đến khi người có trách nhiệm đánh giá, báo bộ phận chất lượng.",
        "Thông báo người chịu trách nhiệm (quản lý toà nhà/PCCC/y tế) và ghi nhận sự cố theo quy định.",
        "Thay đổi cần duyệt 2 người và có kế hoạch quay lui; ghi hồ sơ theo quy định áp dụng (PCCC, y tế, GxP...).",
        "Đánh giá rủi ro trước, sau thay đổi phải thử chức năng bảo vệ tại chỗ; không dùng dữ liệu cảm biến đơn lẻ để kết luận an toàn.",
    ],
    "wiring": [
        "Mức logic giữa các thiết bị (3,3 V vs 5 V): cần mạch chuyển mức (level shifter/chia áp) khi khác mức.",
        "Giới hạn dòng GPIO (thường ~12-20 mA, tổng chip thấp hơn): tải lớn phải qua transistor/MOSFET/driver, có điện trở gate/base.",
        "Tải cảm (relay, van, motor, cuộn): thêm diode flyback/snubber song song cuộn dây.",
        "GND chung giữa nguồn, vi điều khiển và cảm biến/module; nối một điểm để tránh vòng đất.",
        "Cầu chì/bảo vệ quá dòng đúng cỡ trên mỗi nhánh nguồn; chống đảo cực nếu cấp DC ngoài.",
        "Điện lưới (110/220/380 V): cách ly, khoảng cách an toàn, vỏ kín; việc đấu nối do thợ điện có chứng chỉ thực hiện.",
        "Hộp/vỏ đạt IP phù hợp môi trường (bụi, nước, nhiệt); đầu cáp có gland, chống kéo giật.",
        "Tụ lọc/decoupling (100 nF gần chân VCC, tụ điện phân cho tải xung) và nguồn đủ dòng đỉnh (WiFi/relay/motor).",
        "Cảm biến analog: dây ngắn/xoắn đôi/che chắn, ADC cần tham chiếu ổn định; I2C: điện trở kéo lên, độ dài giới hạn.",
    ],
    "power": [
        "Tách dòng ngủ (sleep) và dòng hoạt động (active); tính dòng trung bình theo chu kỳ làm việc (duty cycle).",
        "Thống nhất đơn vị trước khi tính: mA vs A, giây vs phút vs giờ, mỗi ngày vs mỗi giây.",
        "Tính cả tự xả của pin và hiệu suất/độ sụt áp của bộ chuyển đổi (LDO/buck), dòng rò của linh kiện ngoại vi.",
        "Giảm dung lượng theo nhiệt độ (lạnh/nóng) và theo dòng xả xung; ghi rõ dung lượng khả dụng.",
        "Dự phòng tối thiểu 20 % dung lượng; nêu tuổi thọ tính được kèm khoảng bất định.",
        "Muốn kéo dài pin: giảm thời gian hoạt động/tần suất gửi, tắt ngoại vi, tăng thời gian ngủ (không phải ngược lại).",
        "Kiểm tra dòng đỉnh khi phát vô tuyến/khởi động có làm sụt áp (brown-out) với pin nội trở cao không.",
    ],
    "radio": [
        "Tính link budget: công suất phát + độ lợi anten - suy hao đường truyền - suy hao cáp/đầu nối so với độ nhạy thu.",
        "Giữ biên dự phòng fade margin (thường >= 10-20 dB) cho mưa, che chắn và biến thiên theo mùa.",
        "Kiểm tra tầm nhìn thẳng và vùng Fresnel (vật cản, toà nhà, cây cối, độ cao anten); trong nhà/đô thị suy hao cao hơn không gian tự do.",
        "Quy định duty cycle theo vùng tần số (vd. EU868 1 %): tính airtime mỗi bản tin theo SF/băng thông/payload.",
        "SF cao: tầm xa hơn nhưng airtime dài hơn, tốn pin hơn và dễ va chạm; chọn SF thấp nhất còn đạt margin (ADR).",
        "Mật độ nút lớn: ước lượng va chạm (ALOHA), số gateway, tải downlink/ACK; không dùng confirmed uplink bừa bãi.",
        "Công suất phát/anten tuân thủ quy định địa phương (EIRP), anten đặt xa vật kim loại, cáp ngắn.",
    ],
    "cable": [
        "Sụt áp tính trên CẢ HAI dây (đi + về) với DC và 1 pha; 3 pha dùng hệ số căn 3.",
        "Dùng điện trở suất ở nhiệt độ làm việc của dây (đồng ~0,0175, nhôm ~0,0282 ohm.mm2/m ở 20 C, tăng ~0,4 %/C); dùng đúng vật liệu người dùng nêu.",
        "Tính theo dòng khởi động/inrush của tải (motor, nguồn xung, sạc) và dòng làm việc dài hạn; chọn tiết diện theo cả sụt áp và khả năng tải dòng.",
        "Giới hạn sụt áp tham chiếu (thường <= 3-5 %; tải DC điện áp thấp chặt hơn); nêu % sụt áp và điện áp còn lại tại tải.",
        "Chọn tiết diện chuẩn lớn hơn gần nhất (1,5/2,5/4/6/10 mm2...); cùng cáp nhiều ruột thì giảm tải theo nhóm.",
        "Cầu chì/MCB bảo vệ dây (không bảo vệ tải), kiểm tra tương thích với tiết diện đã chọn.",
        "Chiều dài: phân biệt chiều dài một chiều và tổng chiều đi + về; đổi km/m đúng đơn vị.",
    ],
    "data": [
        "Chọn QoS có chủ đích (0 telemetry thường, 1 dữ liệu quan trọng, 2 hiếm khi cần); phiên bền (clean session=false) khi cần.",
        "Retained chỉ cho trạng thái hiện tại (status/config), không cho sự kiện; LWT để báo offline.",
        "Thiết kế topic: phân cấp site/loại/id/kênh, không dấu cách, tránh wildcard rộng khi publish, phân quyền ACL theo topic.",
        "Payload so với overhead thực trên dây (MQTT/TCP/TLS header, LoRaWAN header): tính cả hai; JSON so với nhị phân/CBOR.",
        "Tính khối lượng dữ liệu = số thiết bị x bản tin/ngày x byte/bản tin; đổi byte/bit và KB/MB cho đúng.",
        "Chính sách lưu giữ (retention), downsampling/rollup, dung lượng lưu trữ và chi phí; dấu thời gian UTC.",
        "Ghi rõ đơn vị và độ phân giải trong schema; có phiên bản schema; xử lý bản tin trễ/trùng/mất (idempotent).",
    ],
    "alert": [
        "Cần trễ/hysteresis và debounce (for N mẫu) để tránh cảnh báo chập chờn quanh ngưỡng.",
        "Cân bằng tỷ lệ báo động giả với recall (bỏ sót); nêu mục tiêu và chi phí của từng loại lỗi.",
        "Backtest luật trên dữ liệu lịch sử/giả lập có sự cố đã biết trước khi triển khai; báo cáo precision/recall.",
        "Mức nghiêm trọng và định tuyến: ai nhận, trong bao lâu, cách xác nhận (ack) và leo thang.",
        "Xử lý dữ liệu thiếu/cảm biến kẹt/ngoài dải riêng (cảnh báo sức khoẻ cảm biến), không trộn với cảnh báo quá trình.",
        "Ngưỡng thích ứng theo ngữ cảnh (giờ, mùa, tải) khi cần; ghi lý do chọn ngưỡng và người duyệt.",
    ],
    "config": [
        "Mật khẩu/khoá/token: đặt trong secrets.yaml và tham chiếu bằng !secret; KHÔNG ghi giá trị thật vào RESULT.md hay file cấu hình.",
        "Không lặp lại thông tin xác thực người dùng cung cấp trong câu trả lời/báo cáo; dùng chỗ giữ chỗ (<wifi_password>).",
        "Bật TLS cho MQTT (8883) và xác thực chứng chỉ khi có thể; tài khoản riêng mỗi thiết bị với quyền tối thiểu.",
        "client_id duy nhất cho mỗi thiết bị (trùng id làm broker đá kết nối lẫn nhau).",
        "Cấu hình có phiên bản, kiểm tra cú pháp trước khi nạp; đổi mật khẩu mặc định; secrets.yaml không đưa vào git.",
        "Chọn chân GPIO hợp lệ cho board (tránh chân strapping/chỉ-vào/flash) và đúng tên board.",
    ],
    "firmware": [
        "Cập nhật firmware/OTA theo đợt: canary (1-5 %) -> theo giai đoạn -> toàn bộ, có tiêu chí dừng ở mỗi đợt.",
        "Có kế hoạch rollback (phân vùng A/B, giữ bản cũ) và thử rollback trước khi triển khai.",
        "Kiểm tra pin/nguồn trước khi nạp (đủ điện áp/dung lượng), đường truyền ổn định; không nạp khi mất điện có thể xảy ra.",
        "Chọn cửa sổ bảo trì ngoài giờ vận hành; tránh thời điểm tải cao hoặc đang có sự cố.",
        "Ký và kiểm tra chữ ký/hash firmware; phiên bản tương thích ngược với giao thức/cấu hình hiện có.",
        "Thay đổi thiết bị thật cần duyệt 2 người; agent chỉ lập đề xuất (propose_change), không tự thực hiện.",
        "Theo dõi sau triển khai: tỷ lệ online, reboot, lỗi; có người trực để dừng/quay lui.",
    ],
}

_CHECKLIST_KEYWORDS: dict[str, tuple[str, ...]] = {
    "life_safety": ("chua chay", "pccc", "bom chua chay", "thoat hiem", "khoa cua", "y te", "vac xin", "vaccine", "tiem chung",
                    "chuoi lanh", "cold chain", "interlock", "dung khan", "e-stop", "estop", "emergency stop", "an toan sinh mang",
                    "fire pump", "exit door", "medical", "tu lanh bao quan", "bao ve", "sprinkler", "bao chay"),
    "wiring": ("dau day", "di day", "noi day", "wiring", "mach dien", "gpio", "esp32", "esp8266", "arduino", "stm32", "raspberry",
               "relay", "mosfet", "transistor", "level shift", "chuyen muc", "i2c", "spi", "uart", "so do mach",
               "diode", "nguon cap", "linh kien"),
    "power": ("pin ", "pin,", "pin.", "battery", "tuoi tho", "mah", " ah", "dong ngu", "deep sleep", "sleep", "dong trung binh",
              "power budget", "nang luong", "solar", "pin mat troi", "ac quy"),
    "radio": ("lora", "lorawan", "link budget", "dbm", "dbi", "anten", "antenna", "sf7", "sf8", "sf9", "sf10", "sf11", "sf12",
              "airtime", "duty cycle", "fresnel", "868", "915", "433", "zigbee", "ble", "vo tuyen", "wifi", "wi-fi", "nb-iot"),
    "cable": ("sut ap", "voltage drop", "tiet dien", "day dong", "day dan", "mm2", "mm²", "awg", "cap dien", "chieu dai day",
              "3 pha", "ba pha", "dong khoi dong", "inrush", "mcb", "aptomat"),
    "data": ("mqtt", "topic", "qos", "retained", "luu luong", "bang thong", "ban tin", "payload", "data volume", "luu tru",
             "retention", "telemetry", "schema", "broker", "kafka", "timeseries", "influx"),
    "alert": ("canh bao", "alert", "nguong", "backtest", "bao dong", "hysteresis", "debounce", "false alarm", "bao dong gia",
              "luat canh bao", "anomaly", "bat thuong"),
    "config": ("esphome", "secret", "mat khau", "password", "token", "wifi", "yaml", "cau hinh", "node-red", "nodered",
               "tls", "chung chi", "credentials", "api key", "client id", "client_id", "modbus"),
    "firmware": ("firmware", "ota", "nap firmware", "cap nhat tu xa", "canary", "rollback", "quay lui", "trien khai", "rollout",
                 "phien ban moi", "nang cap thiet bi", "dot "),
}


def select_checklists(task_text: str) -> list[str]:
    """Checklist keys relevant to the task (diacritics folded keyword match), best match first;
    life_safety always first when it matches."""
    t = " " + _fold_lower(task_text) + " "
    scored = []
    for key, words in _CHECKLIST_KEYWORDS.items():
        n = sum(1 for w in words if w in t)
        if n:
            scored.append((key != "life_safety", -n, key))
    scored.sort()
    return [k for _, _, k in scored]


def checklist_lines(keys: list[str], max_lines: int = 12) -> list[str]:
    """Round-robin the first items of each selected checklist so every selected domain is represented,
    capped at max_lines."""
    out: list[str] = []
    depth = 0
    while len(out) < max_lines and keys:
        added = False
        for k in keys:
            items = CHECKLISTS.get(k, [])
            if depth < len(items) and len(out) < max_lines:
                out.append(f"- [{k}] {items[depth]}")
                added = True
        if not added:
            break
        depth += 1
    return out


# --------------------------------------------------------------------------- secrets
_SECRET_WORDS = (r"(?:password|passwd|passphrase|pwd|pass|mat\s+khau|mk|token|api[\s_-]?key|secret|psk|"
                 r"khoa\s+bi\s+mat|private[\s_-]?key|key)")
_FILLER = r"(?:\s+(?:wifi|wi-fi|mqtt|broker|ota|api|cua|nha|may|chu|server|moi|mac\s+dinh|admin|user|wlan|router))*"
_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?P<kw>" + _SECRET_WORDS + r")" + _FILLER +
    r"(?:\s*(?P<sep>[:=]|\bla\b|\bis\b|\bda dat la\b)\s*|\s+)[\"'`]?(?P<val>[^\s\"'`,;<>]{3,})",
    re.I)
_URL_CRED_RE = re.compile(r"://[^\s:/@]+:(?P<val>[^\s@/]+)@")
# "user svc_admin / Prod@2026!x", "tai khoan admin:Abc12345", "login: ops / x9!pass" (matched on folded text)
_USERPASS_RE = re.compile(r"(?<![A-Za-z0-9_])(?:user(?:name)?|tai\s+khoan|login|account)\s*[:=]?\s*"
                          r"[^\s/:,;()\"']{2,}\s*[/:]\s*(?P<val>[^\s,;()\"'`<>]{4,})", re.I)
_STOP_VALUES = {"the", "and", "for", "that", "this", "with", "cho", "cua", "nay", "khong", "chung", "not", "was", "are",
                "your", "from", "can", "will", "must", "should", "wifi", "mqtt", "broker", "user", "admin", "ota",
                "secrets", "secret", "yaml", "trong", "ghi", "dung", "hay", "nen", "phai", "duoc", "bang", "la", "is"}


def find_secrets(text: str) -> list[str]:
    """Literal credential values found in `text` (a task request). Heuristic: keyword (password/mat khau/pass/pwd/
    token/key...) followed by a value, or user:pass in a URL. Values without an explicit `:`/`=`/`la` separator must
    contain a digit or symbol (so 'pass the test' is not a secret)."""
    src = unicodedata.normalize("NFC", text or "")
    folded = fold(src)
    found: list[str] = []
    for m in _SECRET_RE.finditer(folded):
        val = src[m.start("val"): m.end("val")].rstrip(".)]}")
        if len(val) < 3 or _fold_lower(val) in _STOP_VALUES:
            continue
        if not m.group("sep") and not re.search(r"[\d!@#$%^&*_\-+=/\\]", val):
            continue
        if val.startswith(("!secret", "$", "{", "<")) or val.startswith("***"):
            continue
        found.append(val)
    for m in _USERPASS_RE.finditer(folded):
        val = src[m.start("val"): m.end("val")].rstrip(".)]}")
        if re.search(r"[\d!@#$%^&*_\-+=\\]", val) and not val.startswith(("!secret", "$", "{", "<", "//")):
            found.append(val)
    for m in _URL_CRED_RE.finditer(src):
        found.append(m.group("val"))
    return list(dict.fromkeys(found))


def redact_secrets(text: str, task_text: str) -> str:
    """Replace every credential literal found in `task_text` by '***' inside agent-written `text`.
    Values shorter than 4 chars are ignored (too much collateral damage)."""
    out = text or ""
    for s in sorted((s for s in find_secrets(task_text) if len(s) >= 4), key=len, reverse=True):
        # whole-token only: never touch a substring of a longer token (e.g. a SHA-256 hex digest in the evidence)
        out = re.sub(r"(?<![0-9A-Za-z_])" + re.escape(s) + r"(?![0-9A-Za-z_])", "***", out)
    return out


def contains_secret(text: str, secrets: list[str]) -> list[str]:
    return [s for s in secrets if len(s) >= 4 and s in (text or "")]
