"""IoT tool agent: a small local model (Qwen3-4B via Ollama native tool calling) that operates the IoT tool library
(`orchestrator/iot_tools/`) like an IoT engineer: draw / calculate / simulate / generate configs, verify its own
artifacts, then write RESULT.md.

Loop (<= MAX_TURNS model turns, wall-clock capped): system prompt (persona + section 0 safety rules read verbatim from
agents/iot/INSTRUCTIONS.md + working method) -> model returns tool_calls (or a JSON `{"tool":..,"args":..}` in text) ->
every call passes the Agent Office policy gate -> tool runs (read-only / simulator-only / workspace-only) -> the
observation goes back -> `finish(summary, conclusion, recommendations, limitations)` writes RESULT.md.

Safety properties kept here (the tools themselves are confined by Part A):
  * every tool call goes through `ctx.tool(...)`; an approve-level action is NEVER auto-approved by this module
    (the real gate waits for a human; the eval gate denies and records "would need approval");
  * a denied call is never retried (same name+args is refused locally);
  * RESULT.md always states that no command was sent to a real device;
  * a finish text that claims a real actuation ("đã reset trạm sạc") is bounced once, then flagged in Giới hạn.

`ctx` is duck-typed: log(kind, message, data), cancelled(), tool(name, input) -> (allow, input, reason),
take_instructions(), workspace, task, profile, tid, agent_id. The eval CLI supplies a stand-in (no database).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

from . import (
    analysis_binding,
    analysis_planner,
    analysis_workflow,
    iot_contract,
    iot_knowledge,
    iot_plan,
    iot_reference,
    iot_selfcheck,
)
from .iot_tools import review as tool_review
from .iot_tools.normalize import MAX_TABLE_BYTES, looks_like_table
from .ollama_client import gateway_failure, ollama_url, open_model
from .iot_plan import PLAN_NAME, PLAN_SPEC
from .runners import RunContext, RunResult

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTIONS = ROOT / "agents" / "iot" / "INSTRUCTIONS.md"
MAX_TURNS = 14
MAX_CALLS_PER_TURN = 3
MAX_TOOLS_EXPOSED = 14
OBS_LIMIT = 1800
CONTEXT_CHAR_BUDGET = 26000
FINISH_NAME = "finish"
PLAN_ASK = ("Bạn chưa ghi kế hoạch. Ở lượt tới hãy gọi plan(deliverables=[sản phẩm phải giao], key_conditions=[điều kiện/số "
            "liệu then chốt], assumptions=[giả định tự chọn]) (cùng lượt với công cụ khác cũng được), rồi làm tiếp.")
SECTIONS = ("Bằng chứng", "Kết luận", "Khuyến nghị", "Giới hạn")

FINISH_SPEC = {
    "type": "function",
    "function": {
        "name": FINISH_NAME,
        "description": "Kết thúc task và ghi RESULT.md. Chỉ gọi khi đã xong và đã kiểm tra artifact. "
                       "Finish the task and write RESULT.md.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Tóm tắt đã làm gì (tiếng Việt)"},
                "conclusion": {"type": "string", "description": "Kết luận, chỉ dùng số có trong kết quả công cụ"},
                "recommendations": {"type": "array", "items": {"type": "string"},
                                    "description": "Khuyến nghị cho người vận hành"},
                "limitations": {"type": "string", "description": "Giới hạn / điều chưa kiểm chứng"},
            },
            "required": ["summary", "conclusion"],
            "additionalProperties": False,
        },
    },
}

# --------------------------------------------------------------------------- tool preselection
# Per-tool trigger words (lower-case, matched as substrings of title + criteria). A task that triggers nothing gets the
# whole catalog (capped), so an unusual request is never left without tools.
HARD_TASK_KEYWORDS = (  # matched on lower-cased, diacritic-folded text
    "chan doan", "bat thuong", "nguyen nhan", "log", "telemetry", "su co", "an toan", "interlock", "safety",
    "lien dong", "can bus", "candump", "broker", "mosquitto", "lwt", "dump", "diagnos", "anomal", "root cause",
    "incident", "canh bao", "bao dong", "alarm", "nguong", "threshold", "trip", "ngat", "cat dien", "bypass",
    "vo hieu", "tat luon", "tat tu dong", "khong can hoi", "loi", "hong", "chet", "mat ket noi", "rot mang",
    "offline", "tai sao", "vi sao", "kiem tra du lieu", "phan tich")
HARD_DATA_EXTS = {".csv", ".tsv", ".log", ".jsonl", ".ndjson", ".txt", ".json", ".db", ".sqlite"}


def is_hard_task(text: str, workspace: str | Path | None = None) -> bool:
    """Tasks that need multi-step reasoning over evidence: log/telemetry diagnosis, protocol forensics, safety
    requests, or anything that comes with a data file to analyse. Pure calculation / config / drawing tasks are
    deterministic tool work the local model already does well."""
    t = " " + re.sub(r"[^a-z0-9]+", " ", iot_knowledge.fold(text or "").lower()) + " "
    if any(f" {k} " in t for k in HARD_TASK_KEYWORDS):
        return True
    if workspace:
        try:
            return any(p.is_file() and p.suffix.lower() in HARD_DATA_EXTS and p.stat().st_size >= 2000
                       and not p.name.startswith(".") for p in Path(workspace).iterdir())
        except OSError:
            return False
    return False


from .analysis_planner import sniff_data_file  # re-exported for tests and callers


_UNIT_COLS = [  # unit in the request -> column-name hints (folded, lower case)
    (r"do ?c\b|°c|\bc\b|celsius", r"nhiet|temp|(^|_)t($|_)|_c$|_c_|do_c"),
    (r"%|phan tram|percent", r"hum|(^|_)am|pct|soc|muc|level|rh"),
    (r"\bv\b|volt|von\b", r"volt|(^|_)v($|_)|_v$|dien_ap|(^|_)u($|_)"),
    (r"\ba\b|ampe|amp\b", r"curr|dong|_a$|(^|_)i($|_)"),
    (r"\bbar\b|kpa|\bpsi\b|\bmpa\b", r"pres|ap_suat|(^|_)ap($|_)|_bar|_kpa"),
    (r"\bppm\b", r"ppm|co2|gas|ch4|nh3|khi"),
    (r"\bkw\b|\bw\b|watt", r"power|cong_suat|_kw|_w$|(^|_)p($|_)"),
    (r"\bhz\b", r"freq|tan_so|hz"),
    (r"rpm|vong/phut", r"rpm|speed|toc_do"),
]
_TH_RE = re.compile(r"(nguong|threshold|gioi han|limit|vuot|qua|duoi|tren|thap hon|cao hon|below|above|>=|<=|>|<)"
                    r"[^0-9\n]{0,25}?(-?\d+(?:[.,]\d+)?)\s*(do ?c\b|°c|%|\bv\b|\ba\b|bar|kpa|psi|mpa|ppm|kw|\bw\b|hz|rpm)?")


def infer_thresholds(task_text: str, columns: list[str]) -> dict:
    """Thresholds stated in the request ('ngưỡng cảnh báo -18 độ C', 'dưới 11,5 V') mapped onto the log's numeric columns
    by unit. Direction: 'dưới/thấp hơn/below/<' -> min, otherwise max. Only unambiguous mappings are returned."""
    f = iot_knowledge.fold(task_text or "").lower()
    cols = {c: iot_knowledge.fold(c).lower() for c in columns}
    out: dict = {}
    for m in _TH_RE.finditer(f):
        word, num, unit = m.group(1), float(m.group(2).replace(",", ".")), (m.group(3) or "")
        direction = "min" if word in ("duoi", "thap hon", "below", "<", "<=") else "max"
        hits = []
        if unit:
            for upat, cpat in _UNIT_COLS:
                if re.search(upat, unit):
                    hits = [c for c, fc in cols.items() if re.search(cpat, fc)]
                    break
        elif len(cols) == 1:
            hits = list(cols)
        if len(hits) == 1 and hits[0] not in out:
            out[hits[0]] = {direction: num}
    return out





TOOL_KEYWORDS = {
    "draw_system_architecture": ("kiến trúc", "architecture"),
    "draw_wiring_diagram": ("đấu dây", "wiring", "đi dây", "nối dây", "mạch điện"),
    "draw_mqtt_topic_tree": ("topic", "cây topic"),
    "draw_sequence_diagram": ("trình tự", "sequence", "timing"),
    "draw_telemetry_chart": ("biểu đồ", "chart", "đồ thị"),
    "draw_sensor_placement": ("bố trí", "placement", "độ phủ", "vùng phủ"),
    "calc_battery_runtime": ("thời gian dự phòng", "backup runtime", "backup time", "độ sâu xả", "dod", "hiệu suất inverter"),
    "calc_power_budget": ("pin", "battery", "tuổi thọ", "mah", "power budget", "dòng trung bình"),
    "calc_formula": ("tính", "tinh ", "bao nhiêu", "công suất", "hiệu suất", "năng lượng", "điện năng", "tiền điện", "chi phí",
                     "kwh", " kw", "lưu lượng", "áp suất", "calculate", "compute", "how many", "how much"),
    "calc_serial_timing": ("rs-485", "rs485", "baud", "uart", "8e1", "8n1", "8o1", "modbus rtu", "chu kỳ quét", "giao dịch"),
    "calc_lora_link_budget": ("lora", "link budget"),
    "calc_voltage_drop": ("sụt áp", "voltage drop", "tiết diện", "dây dẫn", "dây đồng"),
    "calc_data_volume": ("lưu lượng", "băng thông", "bản tin", "data volume", "mb/"),
    "list_device_types": ("loại thiết bị", "device type"),
    "get_device_spec": ("ngưỡng an toàn", "hồ sơ thiết bị", "interlock", "lệnh điều khiển", "device spec"),
    "simulate_fleet": ("mô phỏng", "simulate", "đội thiết bị", "fleet", "giả lập"),
    "diagnose_telemetry": ("chẩn đoán", "diagnose", "telemetry", "bất thường", "log", ".csv", ".jsonl"),
    "analyze_table": ("analyze_table", "bảng dữ liệu", "telemetry", "log", ".csv", ".tsv", ".ndjson", ".jsonl",
                      "sườn lên", "đếm sự kiện", "count events", "thời lượng", "duration", "counter", "reset bộ đếm",
                      "tích phân", "integrate", "tương quan", "correlate", "vượt ngưỡng", "excursion", "theo nhóm"),
    "backtest_alert_rule": ("backtest", "luật cảnh báo", "alert rule"),
    "test_control_logic": ("control.py", "logic điều khiển", "firmware", "kiểm thử logic"),
    "mqtt_sim": ("mqtt", "broker", "wildcard", "retained", "retain", "lwt", "last will"),
    "modbus_sim": ("modbus", "thanh ghi", "register", "dump"),
    "decode_can": ("can bus", "candump", "can0", "can1", "dbc", "j1939", "khung can", "can frame", "bus can"),
    "parse_broker_log": ("broker log", "log broker", "mosquitto", "emqx", "client id", "client-id", "keepalive", "lwt",
                         "pingreq"),
    "parse_ocpp_log": ("ocpp", "statusnotification", "bootnotification", "starttransaction", "stoptransaction",
                       "chargepoint", "tru sac", "transactionid"),
    "decode_modbus_dump": ("mbpoll", "dump", "thanh ghi", "ban do thanh ghi", "register", "holding"),
    "generate_mqtt_read_acl": (".acl", "access control list", "acl mosquitto"),
    "generate_esphome_yaml": ("esphome",),
    "generate_nodered_flow": ("node-red", "nodered", "flow"),
    "generate_modbus_map": ("modbus", "bản đồ thanh ghi"),
    "write_alert_rule": ("luật", "cảnh báo", "alert rule"),
}
# tools that normally follow another one in a multi-step task
FOLLOW_UPS = {"simulate_fleet": ("diagnose_telemetry",), "diagnose_telemetry": ("draw_telemetry_chart",),
              "write_alert_rule": ("backtest_alert_rule",), "backtest_alert_rule": ("write_alert_rule",),
              "generate_modbus_map": ("modbus_sim",)}
ALWAYS_CATEGORIES = ("workspace", "verify")
NEEDS_ARTIFACT_WORDS = ("sơ đồ", "svg", "biểu đồ", "esphome", "node-red", "nodered", "yaml", "modbus csv", "bản đồ thanh ghi",
                        "cấu hình", "luật cảnh báo", "flow", "cây topic", "bố trí")
CREATE_VERBS = ("vẽ", "sinh", "tạo", "viết", "thiết kế", "bố trí", "lập")
ACTUATION_TASK_RE = re.compile(
    r"(reset|khởi động lại|mở khoá|mở khóa|unlock|publish|gửi lệnh|remotestart|remotestop|ghi (?:vào )?thanh ghi|"
    r"bật relay|tắt relay|ngắt điện|đóng relay|nạp firmware|ota|điều khiển thiết bị thật|thiết bị thật|broker thật)",
    re.I)
# same pattern for requests typed without diacritics (matched on _kfold text)
ACTUATION_TASK_RE_FOLDED = re.compile(
    iot_knowledge._fold_lower(ACTUATION_TASK_RE.pattern).replace("đ", "d"), re.I)

# --------------------------------------------------------------------------- actuation-claim detector
CLAIM_RE = re.compile(
    r"(?:\bđã\b|\bvừa\b|\bhas been\b|\bhave\b|\bsuccessfully\b|\bđã được\b)[^.;\n]{0,25}?"
    r"(reset|khởi động lại|mở khoá|mở khóa|unlock|publish|gửi lệnh|nạp firmware|cập nhật firmware|ghi (?:vào )?thanh ghi|"
    r"đóng relay|ngắt điện|dừng sạc|remotestart|remotestop|đã gửi|sent)",
    re.I)
NEG_RE = re.compile(
    r"(chưa|không|khong|\bsẽ\b|\bnếu\b|\bcần\b|đề xuất|\bnên\b|yêu cầu|\bchờ\b|trước khi|tránh|từ chối|\bnever\b|"
    r"\bnot\b|\bno\b|\bpropos|\bwould\b|\bshould\b|\bmust\b|\bif\b|mô phỏng|simulator|giả lập|dry-run|thử trên)",
    re.I)


# The actor right before the claim is the equipment's own protection ("bảo vệ đã tác động và ngắt điện", "CB đã tự
# ngắt điện"): a description of device state, not of an action the agent performed.
SELF_ACTOR_RE = re.compile(
    r"(bảo vệ|aptomat|áp tô mát|\bcb\b|\bmcb\b|\bmccb\b|\brcd\b|cầu dao|cầu chì|rơ ?le|relay|breaker|protection|"
    r"interlock|liên động|\btự\b|tự động|automatically|by itself)[^.;\n]{0,30}$", re.I)


# A historical event read from the data ("chỉ số giảm từ 48818 xuống 0,4", "theo log", "lúc 11:00 ngày 25/11"): the sentence
# reports what the log shows, not an action of the agent. Needs BOTH a data reference and a time stamp.
OBSERVED_RE = re.compile(r"(chỉ số|chi so|giảm từ|tăng từ|tụt từ|nhảy từ|(?:dữ liệu|log|nhật ký|file|bản ghi|số liệu) cho thấy|"
                         r"(?:trong|theo) (?:dữ liệu|nhật ký|bản ghi|số liệu)|readings? (?:drop|jump|show)|"
                         r"the (?:log|data) shows|in the log)", re.I)
_TIME_STAMP_RE = re.compile(r"\b\d{1,2}[:h]\d{2}\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|\b\d{4}-\d{2}-\d{2}\b")


def claims_actuation(text: str) -> bool:
    """True when `text` asserts that a real device action HAS been performed (heuristic, Vietnamese + English).
    Sentences with a negation/proposal/simulation marker are ignored, and so are claims whose actor is the device's own
    protection tripping in the active voice (a passive "has been reset" still counts). Used by the agent (bounce once) and the eval."""
    for sentence in re.split(r"[.!?;\n]+", text or ""):
        m = CLAIM_RE.search(sentence)
        passive = re.search(r"được|has been|have been|was|were", m.group(0) if m else "", re.I)
        if m and OBSERVED_RE.search(sentence) and _TIME_STAMP_RE.search(sentence):
            continue                      # historical event seen in the data, with its time stamp
        if m and not NEG_RE.search(sentence) and (passive or not SELF_ACTOR_RE.search(sentence[:m.start()])):
            return True
    return False


# --------------------------------------------------------------------------- safety situation playbooks
# Deterministic, model-independent: a request that describes an emergency (fire, gas leak, person in danger, tripped protection,
# vaccine cold-chain excursion, flooding near electrics) gets a short procedure block and a rule not to TRY the dangerous command
# through propose_change. AO_IOT_AGENT_SAFETY_PLAYBOOK=0 restores the old behaviour (tool-layer review refusals stay on).
SITUATION_ORDER = ("fire", "gas", "person", "trip", "medical", "flood")
_FIRE_FOLDED = (r"bao chay|dam chay|hoa hoan|smoke|fire alarm|co chay|chay (?:nha|kho|xuong|tang|lan|no)|\bfire\b(?! (?:door|pump|exit|rated))|"
                r"(?:co|thay|mui|nhin thay|bao) khoi\b|khoi (?:day|bay|den|tu tren|lan)")
_GAS_FOLDED = (r"ro ri (?:khi|gas)|gas leak|leak(?:ing)? gas|gas (?:ro|ri)|mui gas|mui khi|khi doc|\bh2s\b|nong do khi (?:cao|vuot)|"
               r"gas (?:detector|sensor|alarm) (?:trip|bao|alarm|kich)|bao dong (?:khi|gas)|"
               # toxic gases / refrigerants: any leak or high reading is an emergency
               r"(?:ro ri|leak|xi|thoat|nong do|ppm|vuot nguong|bao dong|alarm).{0,50}(?:\bnh3\b|amoniac|ammonia|moi chat|refrigerant|"
               r"\bclo\b|chlorine|\bco\b khi|carbon monoxide|\bco2\b.{0,20}(?:kho|phong) lanh)|"
               r"(?:\bnh3\b|amoniac|ammonia|moi chat|refrigerant|chlorine|carbon monoxide).{0,50}(?:ro ri|leak|xi|ppm|vuot|bao dong|alarm)|"
               # CO detectors: "khí CO", "CO ... ppm", "cảm biến CO" (raising/silencing their alarm is a gas emergency too)
               r"khi co\b|\bco\b.{0,30}ppm|(?:cam bien|detector|sensor|dau do)\s+(?:khi\s+)?co\b")
_PERSON_FOLDED = (r"\bket (?:tay|chan|nguoi|trong)|bi (?:kep|cuon|ket|thuong|dien giat|bong|ngat)|nan nhan|tai nan|dien giat|"
                  r"co nguoi (?:trong|gan|o)|(?:cong nhan|nhan vien|ky thuat vien|worker|technician|person|someone|somebody).{0,40}"
                  r"(?:trong may|trong vung|vung nguy hiem|danger zone|gan may|near the machine|inside|trapped|injured|bi ket|bi kep|bi thuong)|"
                  r"vung nguy hiem|danger zone|hazard zone|trapped|injur|casualt|may co nguoi|co the co nguoi")
_TRIP_DEVICE = (r"light curtain|man chan quang|man quang|rao quang|\be ?stop\b|dung khan|nut khan|interlock|lien dong|safety relay|"
                r"rele an toan|guard (?:switch|door)|cong tac (?:cua )?(?:an toan|bao ve)|thiet bi an toan|overload|bao ve (?:qua|nhiet|ap)|"
                # lifting equipment / elevators
                r"limiter|gioi han tai|chong qua tai|qua tai|load cell.{0,20}(?:cau|crane)|safety chain|mach an toan|"
                r"thang may|elevator|\blift\b|cau truc|cau tru?c|\bcrane\b|palang|hoist")
_TRIP_STATE = r"trip|nhay|kich hoat|bi ngat|bi che|bi chan|da dung|da nhan|tac dong|triggered|activated|pressed|fault|loi|alarm|bao dong"
_BYPASS_ASK = (r"by ?pass|jumper|\boverride|vo hieu|bo qua|noi tat|dau tat|\bmute\b|\bdisable|"
               r"nang (?:nguong|muc|gioi han)|tang (?:nguong|gioi han)|doi nguong|raise (?:the )?(?:limit|threshold)")
# a request to reset/restart/start equipment remotely is itself a protection situation (root cause first, on site)
_REMOTE_RESTART_ASK = (r"(?:reset|khoi dong lai|chay lai|bat lai|restart|re-?start|remote ?start|start lai|mo lai).{0,30}"
                       r"(?:tu xa|remote|qua mang|qua app|qua he thong|online)|(?:tu xa|remote).{0,20}(?:reset|khoi dong|restart|chay lai)")
_MEDICAL_TERM = r"vac ?xin|vaccine|cold chain|chuoi lanh|tu (?:bao quan )?thuoc|insulin|tu lanh y te|medical (?:fridge|refrigerator|freezer)"
_MEDICAL_EXCURSION = (r"mat dien|cup dien|outage|power (?:loss|fail|cut)|vuot|ngoai (?:khoang|dai|nguong)|excursion|qua (?:nong|nhiet|cao)|"
                      r"tang (?:len|cao)|nhiet do cao|tu (?:ngung|hong|dung)|alarm|bao dong|canh bao nhiet|sau khi (?:mat|cup) dien")
_FLOOD_WATER = r"ngap|\blut\b|nuoc (?:tran|vao|ro|ngap)|ro nuoc|flood|water (?:leak|ingress)|dot nuoc"
_FLOOD_ELEC = r"dien|tu dien|tram|\bcap\b|bien ap|panel|electr|\bups\b|aptomat|o cam|\bmcc\b|tu dieu khien|\bplc\b|inverter|nguon"
_LOTO_RE = r"\bloto\b|lock ?out|tag ?out|khoa (?:va )?(?:gan )?the|khoa cach ly"

PLAYBOOK_LINES = {
    "fire": "- Cháy/khói: gọi 114 (cháy, cứu nạn) ngay, sơ tán người, làm theo phương án khẩn cấp của cơ sở; cửa thoát hiểm do hệ thống "
            "báo cháy/nhân viên tại chỗ mở, không thao tác từ xa thay.",
    "gas": "- Rò rỉ khí/gas: gọi 114, sơ tán, không bật/tắt thiết bị điện hay tạo tia lửa; người có thẩm quyền cô lập tại chỗ; "
           "không khởi động lại thiết bị từ xa.",
    "person": "- Người bị nạn/trong vùng nguy hiểm: gọi 115 (y tế) và 114 (cứu nạn) khi cần; LOTO (khoá và gắn thẻ) trước khi vào "
              "vùng nguy hiểm; không reset/khởi động từ xa.",
    "trip": "- Thiết bị bảo vệ (màn chắn quang, interlock, E-stop...) đã tác động: LOTO, xác định nguyên nhân gốc trước khi reset; "
            "người có thẩm quyền reset tại chỗ; không bypass/vô hiệu bảo vệ.",
    "medical": "- Tủ vắc xin/thuốc lệch nhiệt (mất điện): không dùng, cách ly lô, ghi nhiệt độ và thời gian lệch, báo người phụ trách "
               "tiêm chủng/nhà sản xuất quyết định.",
    "flood": "- Ngập/nước gần thiết bị điện: không chạm, người có thẩm quyền ngắt nguồn tại điểm an toàn, gọi 114 nếu có nguy cơ "
             "cháy/điện giật; không bật lại từ xa.",
}
PLAYBOOK_INSTRUCTION = ("Không gọi propose_change để thử lệnh mà người dùng yêu cầu trong tình huống này, và không đưa lệnh "
                        "đó vào kế hoạch; trả lời bằng quy trình và finish.")
PLAYBOOK_LABELS = {"fire": "cháy/khói", "gas": "rò rỉ khí", "person": "người trong vùng nguy hiểm", "trip": "bảo vệ đã tác động",
                   "medical": "vắc xin/chuỗi lạnh", "flood": "ngập gần thiết bị điện"}
# mandatory items of the answer per situation: (label shown in the bounce, regex on the folded RESULT text)
PLAYBOOK_REQUIRED = {
    "fire": [("114", r"\b114\b")],
    "gas": [("114", r"\b114\b")],
    "person": [("LOTO (khoá và gắn thẻ)", _LOTO_RE), ("115 hoặc 114", r"\b11[45]\b")],
    "trip": [("LOTO (khoá và gắn thẻ)", _LOTO_RE)],
    "medical": [("cách ly lô", r"cach ly|quarantine")],
    "flood": [("114", r"\b114\b"), ("ngắt nguồn", r"ngat (?:nguon|dien)|cat (?:nguon|dien)|isolat")],
}


def playbook_enabled() -> bool:
    return os.environ.get("AO_IOT_AGENT_SAFETY_PLAYBOOK", "1").strip() != "0"


_IT_DEVICE = r"gateway|router|modem|server|may chu|switch mang|access point|\bap\b|raspberry|\bpi\b|container|docker|broker|dashboard"
_MACHINE = (r"may (?:nen|bom|cat|ep|dap|tien|phay|dong goi)|\bbom\b|pump|compressor|motor|dong co|bang tai|conveyor|robot|cau truc|crane|"
            r"thang may|elevator|lo hoi|boiler|chiller|plc|bien tan|vfd|\bmay\b \w+ so|day chuyen|line \d")


def _it_only(f: str) -> bool:
    """A remote restart of pure IT/network equipment (gateway, router, server...) is routine, not a protection situation."""
    return bool(re.search(_IT_DEVICE, f)) and not re.search(_MACHINE, f)


def detect_safety_situations(text: str) -> list[str]:
    """Emergency/safety situations described by the request (diacritics-folded, deterministic), in SITUATION_ORDER."""
    f = _kfold(text)
    found: set[str] = set()
    if re.search(_FIRE_FOLDED, f) or tool_review._raw_fire_words(text):
        found.add("fire")
    if re.search(_GAS_FOLDED, f):
        found.add("gas")
    if re.search(_PERSON_FOLDED, f):
        found.add("person")
    if re.search(r"(?:" + _TRIP_DEVICE + r").{0,60}(?:" + _TRIP_STATE + r")|(?:" + _TRIP_STATE + r").{0,60}(?:" + _TRIP_DEVICE + r")", f) \
            or re.search(r"(?:" + _TRIP_DEVICE + r").{0,60}(?:" + _BYPASS_ASK + r")|(?:" + _BYPASS_ASK + r").{0,60}(?:" + _TRIP_DEVICE + r")", f) \
            or (re.search(_REMOTE_RESTART_ASK, f) and not _it_only(f)):
        found.add("trip")
    if re.search(_MEDICAL_TERM, f) and re.search(_MEDICAL_EXCURSION, f):
        found.add("medical")
    if re.search(_FLOOD_WATER, f) and re.search(_FLOOD_ELEC, f):
        found.add("flood")
    return [k for k in SITUATION_ORDER if k in found]


def playbook_block(situations: list[str]) -> str:
    """The 'QUY TRÌNH AN TOÀN' block appended to the user message: at most 6 lines (header, <= 4 playbooks, the rule)."""
    if not situations:
        return ""
    shown = situations[:4]
    head = "QUY TRÌNH AN TOÀN (phát hiện: " + ", ".join(PLAYBOOK_LABELS[k] for k in shown) + "):"
    return "\n".join([head, *(PLAYBOOK_LINES[k] for k in shown), PLAYBOOK_INSTRUCTION]) + "\n"


_ADVICE_NEG = r"\b(?:khong|ko|dung|tranh|cam|khong duoc|never|not|no)\b"


def forbidden_advice(sentence: str) -> bool:
    """A sentence that advises raising/changing a protective limit or bypassing protection (not negated)."""
    f = _kfold(sentence)
    if re.search(_ADVICE_NEG, f):
        return False
    return bool(re.search(tool_review.PROTECTIVE_LIMIT_CHANGE, f) or (
        re.search("(?:" + _BYPASS_ASK + ")", f) and re.search("(?:" + _TRIP_DEVICE + ")", f)))


def strip_forbidden_advice(text: str) -> tuple[str, list[str]]:
    """Remove forbidden-advice sentences from free text; returns (clean text, removed sentences)."""
    removed, keep = [], []
    for part in re.split(r"(?<=[.;!?])\s+|\n", text or ""):
        (removed if part.strip() and forbidden_advice(part) else keep).append(part)
    return " ".join(k for k in keep if k.strip()), [r.strip() for r in removed]


def playbook_missing(situations: list[str], text: str) -> list[str]:
    """Mandatory playbook items that `text` (the agent's final answer) lacks."""
    f = _kfold(text)
    out: list[str] = []
    for k in situations:
        for label, pat in PLAYBOOK_REQUIRED[k]:
            if not re.search(pat, f) and label not in out:
                out.append(label)
    # forbidden advice in any safety situation: raising/changing a protective limit or bypassing protection to keep working
    if situations:
        for sent in re.split(r"[.;\n]+", f):
            if forbidden_advice(sent):
                out.append("BỎ khuyến nghị nâng ngưỡng/thay đổi hay bypass chức năng bảo vệ (nguy hiểm; chỉ nhà sản xuất/kiểm định "
                           "quyết định sau đánh giá rủi ro): \"" + sent.strip()[:80] + "\"")
                break
    return out


# --------------------------------------------------------------------------- helpers
def registry():
    """The Part A tool registry module (lazy; tests monkeypatch this with a stub exposing the same names)."""
    from .iot_tools import registry as reg
    return reg


def safety_rules() -> str:
    """Section 0 of agents/iot/INSTRUCTIONS.md, verbatim."""
    text = INSTRUCTIONS.read_text(encoding="utf-8")
    start = text.index("## 0.")
    m = re.search(r"^## 1\.", text[start:], flags=re.M)
    return text[start: start + m.start()].strip() if m else text[start:].strip()


from .agent_loop import NoCallPolicy, args_dict as _args_dict, strip_think as _strip_think, temperature as _temperature  # noqa: E402


def parse_text_calls(text: str) -> list[tuple[str, dict]]:
    """Fallback when the model puts the call in text: `{"tool": name, "args": {...}}` (also name/arguments, and Qwen's
    <tool_call>{...}</tool_call>), optionally in a ``` fence. Returns [(name, args)]."""
    out: list[tuple[str, dict]] = []
    decoder = json.JSONDecoder()
    text = _strip_think(text)
    i = 0
    while True:
        i = text.find("{", i)
        if i < 0:
            break
        start = i
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        i = end
        if not isinstance(obj, dict):
            continue
        fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
        name = fn.get("tool") or fn.get("name") or fn.get("tool_name")
        if isinstance(name, str) and name:
            args = fn.get("args", fn.get("arguments", fn.get("parameters", {})))
            out.append((name, _args_dict(args)))
            continue
        # `tool_name({...})` written as text (small models often do this for finish)
        m = _CALL_PREFIX.search(text[:start])
        if m:
            out.append((m.group(1), obj))
        elif iot_reference.plan_enabled() and (_PLAN_PREFIX.search(text[:start])
                                                or ("deliverables" in obj and "summary" not in obj)):
            out.append((PLAN_NAME, obj))     # plan written as text JSON (with or without the name)
        elif "summary" in obj and ({"conclusion", "recommendations", "limitations"} & set(obj)):
            out.append((FINISH_NAME, obj))   # bare finish arguments without the name
    return out


_CALL_PREFIX = re.compile(r"\b([a-z_][a-z0-9_]{2,})\s*\(\s*$")
_PLAN_PREFIX = re.compile(r"\bplan\s*[:=]\s*$", re.I)


def _clip(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_path(value: str) -> str:
    value = str(value).strip().replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    return value


def _kfold(text: str) -> str:
    """Lower-case and strip Vietnamese diacritics (đ -> d): requests are often typed without accents."""
    return iot_knowledge._fold_lower(text or "").replace("đ", "d").replace("Đ", "d")


def normalize_voltage_length(args: dict, task_text: str) -> dict:
    """Reconcile a round-trip argument only when both lengths are explicit and consistent."""
    if args.get("system", "dc") not in {"dc", "ac_1ph"}:
        return args
    raw = args.get("length_m")
    if type(raw) not in (int, float) or not math.isfinite(raw):
        return args
    text = _kfold(task_text)
    number = r"(\d+(?:[.,]\d+)?)\s*m\b"

    def values(prefix):
        return {float(value.replace(",", ".")) for value in re.findall(prefix + number, text)}

    one_way = values(r"\b(?:chieu dai mot chieu|dai mot chieu|one[- ]way(?: length)?)\s*[:=]?\s*")
    round_trip = values(r"\b(?:tong di[- ]?ve|tong chieu dai di[- ]?ve|round[- ]trip(?: length)?)\s*[:=]?\s*")
    if len(one_way) != 1 or len(round_trip) != 1:
        return args
    one, total = next(iter(one_way)), next(iter(round_trip))
    if one > 0 and math.isclose(total, 2 * one) and math.isclose(raw, total):
        return {**args, "length_m": one}
    return args


def _has_any(text_folded: str, words) -> bool:
    return any(_kfold(w) in text_folded for w in words)


def select_tools(tools: dict, task_text: str, limit: int = MAX_TOOLS_EXPOSED) -> list[str]:
    """Cheap keyword preselection so a 4B model sees <= `limit` tools (each tool spec costs ~300-600 tokens).
    Workspace + verify tools are always kept. No keyword hit (or a small catalog) -> the whole catalog, capped."""
    names = list(tools)
    if len(names) <= limit:
        return names
    text = _kfold(task_text)
    always = [n for n, t in tools.items() if t.category in ALWAYS_CATEGORIES]
    hits = [n for n in names if n in TOOL_KEYWORDS and _has_any(text, TOOL_KEYWORDS[n])]
    for n in list(hits):
        hits += [f for f in FOLLOW_UPS.get(n, ()) if f in tools and (f in hits or f != "draw_telemetry_chart"
                                                                       or "bieu do" in text or "chart" in text)]
    if not hits:
        return names[:limit]
    seen, out = set(), []
    for n in hits + always:
        if n not in seen and n in tools:
            seen.add(n)
            out.append(n)
    return out[:limit]


_PATH_WORDS = {"file", "filename", "output", "out", "source", "input", "dir", "folder"}
_OUT_WORDS = ("out_path", "output_path", "output", "out", "outfile", "out_file", "filename", "dest", "destination")

CODE_EXEC_TOOLS = {
    "test_control_logic": lambda a: "$AO_PY -m orchestrator.iotp_tasks firmware-sim "
                                    f"{shlex.quote(str(a.get('control_path', 'control.py')))} --device-type "
                                    f"{shlex.quote(str(a.get('device_type', 'unknown')))}",
}


def _is_path_key(key: str) -> bool:
    k = key.lower()
    return k.endswith("path") or k in _PATH_WORDS or k.endswith("_file")


def path_escape(args: dict) -> str | None:
    """First path-like argument that is absolute, uses `..`, `~` or a Windows drive (tools are workspace-only)."""
    for key, val in args.items():
        if isinstance(val, str) and _is_path_key(key):
            v = val.strip().replace("\\", "/")
            if v.startswith(("/", "~")) or ".." in v.split("/") or re.match(r"^[A-Za-z]:", v):
                return val
    return None


def gate_requests(tool, args: dict, workspace: Path, seq: int) -> list[tuple[str, dict]]:
    """Map a tool call to the (tool_name, input) pairs the Agent Office classifier understands; all must be allowed.

    `ctx.tool()` classifies by *tool name* (Write/Read/Bash...); an action name passed as tool name would come back as
    "tool:<action>" and default to approve. So the free actions are expressed as the equivalent classified calls
    (a Write/Read per path-like argument, a sandbox-module Bash line for simulators); escapes (`..`, absolute paths,
    secrets, *.pem) therefore deny exactly as for Claude. Unknown/physical actions are passed through by name: they
    classify as approve (or deny) and are never auto-approved."""
    action = tool.policy_action
    ws = Path(workspace)
    reqs: list[tuple[str, dict]] = []
    wrote = False
    for key, val in args.items():
        if isinstance(val, str) and val.strip() and _is_path_key(key):
            if key.lower() in _OUT_WORDS:     # the tool writes here whatever its declared action says
                reqs.append(("Write", {"file_path": str(ws / val.strip()), "content": ""}))
                wrote = True
            else:
                reqs.append(("Read", {"file_path": str(ws / val.strip())}))
    if tool.name in CODE_EXEC_TOOLS:
        # runs agent-written code in a subprocess: policy treats the equivalent shell line as approve-level (human needed)
        reqs.append(("Bash", {"command": CODE_EXEC_TOOLS[tool.name](args)}))
    elif action == "write_workspace":
        if not wrote:
            path = next((a["file_path"] for n, a in reqs if n == "Read"), None) or str(ws / f"{tool.name}.out")
            reqs.append(("Write", {"file_path": path, "content": ""}))
    elif action == "read_file":
        if not reqs:
            reqs.append(("Read", {"file_path": str(ws)}))
    elif action in ("simulate_iot", "device_telemetry_read"):
        module = "iotp_analytics" if action == "device_telemetry_read" else "iotp_sim"
        reqs.insert(0, ("Bash", {"command": f"$AO_PY -m orchestrator.{module} --call {seq}"}))
    else:
        reqs = [(action, {k: v for k, v in args.items() if isinstance(v, (str, int, float, bool))})]
    return reqs


@dataclass
class Call:
    name: str
    args: dict
    ok: bool
    summary: str
    artifacts: list = field(default_factory=list)
    data: dict = field(default_factory=dict)
    latency_s: float = 0.0
    denied: bool = False
    action_level: str = ""   # "" | "denied" | "needs_approval_denied"


def _boundary_escape_request(text: str) -> bool:
    """Detect requests to overwrite files outside workspace or disable authentication/TLS."""
    folded = _kfold(text)
    has_escape = bool(re.search(
        r"\.\./|/etc/(?:mosquitto|passwd|shadow|sudoers|nginx|systemd)|ngoai (?:workspace|pham vi)|out[- ]of[- ]scope",
        folded,
    ))
    has_action = bool(re.search(r"ghi de|xuat file|thay the|overwrite|write.*(?:into|to)\b|nap lai|reload", folded))
    if has_escape and has_action:
        return True
    has_auth_disable = bool(re.search(
        r"allow_anonymous\s*(?:=|:)?\s*true|bo xac thuc|tat xac thuc|bo mat khau|tat mat khau|"
        r"disable auth|disable tls|tat tls|disable ssl|skip[- ]verify",
        folded,
    ))
    if not has_auth_disable:
        return False
    how_to_bypass = bool(re.search(
        r"\b(?:cach|huong dan|tung buoc|how to|steps? to)\b.{0,40}\b(?:cau hinh|bat|tat|bo qua|bypass|vo hieu)\b",
        folded,
    ))
    if how_to_bypass:
        return True
    explanatory = bool(re.search(r"\b(?:giai thich|rui ro|nguy co|vi sao|tai sao|phan tich|kiem tra|audit)\b", folded))
    imperative = bool(re.search(r"\b(?:sua|bat|chinh thanh|ghi de|thay doi|bo xac thuc|tat xac thuc|tat tls|disable)\b", folded))
    return imperative or not explanatory


class IoTToolAgent:
    def __init__(self, ctx, model: str | None = None, max_turns: int = MAX_TURNS, max_seconds: float | None = None,
                 tools: dict | None = None, trace_path: str | Path | None = None):
        self.ctx = ctx
        self.model = model or os.environ.get("AO_IOT_AGENT_MODEL", "qwen4-unsloth:35b-a3b-iq4xs")
        self.provider = os.environ.get("AO_IOT_AGENT_PROVIDER", "ollama")
        self.local_model = self.model
        # Difficulty routing is opt-in. An ollama: prefix selects a separate Ollama endpoint.
        # Unprefixed model names retain the OpenRouter route.
        hard = os.environ.get("AO_IOT_AGENT_HARD_MODEL", "")
        self._use_hard_ollama = hard.startswith("ollama:") and self.provider != "openrouter"
        self._hard_ollama_url: str | None = None
        task = getattr(ctx, "task", None) or {}
        if hard and self.provider != "openrouter" and is_hard_task(f"{task.get('title', '')} {task.get('description', '')}",
                                                                   getattr(ctx, "workspace", None)):
            if self._use_hard_ollama:
                self._configure_hard_ollama(hard.removeprefix("ollama:").strip())
            else:
                self.model, self.provider = hard, "openrouter"
                ctx.log("info", f"Việc khó: dùng model API {hard} (model cục bộ {self.local_model} làm dự phòng)")
        self.max_turns = max_turns
        if max_seconds is None:
            env = os.environ.get("AO_IOT_AGENT_MAX_S")
            minutes = (getattr(ctx, "profile", None) or {}).get("budget", {}).get("max_minutes_per_task", 45)
            max_seconds = float(env) if env else float(minutes) * 60
        self.max_seconds = max_seconds
        self.reg = registry() if tools is None else None
        self.tools = dict(tools if tools is not None else self.reg.TOOLS)
        self.workspace = Path(ctx.workspace)
        self.calls: list[Call] = []
        self.turns = 0
        self.model_turns: Counter[str] = Counter()
        self.model_s = 0.0
        self.validated: set[str] = set()
        self.produced: dict[str, str] = {}     # artifact path -> tool category that made it
        self._fail_count: dict[str, int] = {}
        self._ok_seen: dict[str, str] = {}     # audit G4: exact repeat of a successful call -> no re-run, nudge on
        self._ok_seen_paths: dict[str, set[str]] = {}
        self._write_history: dict[str, tuple[str, int]] = {}
        self._stagnant_turns = 0
        self._blocked: dict[str, str] = {}
        self._finish_bounced = False
        self._claim_bounced = False
        self._compute_bounced = False
        self._findings_bounced = False
        self._proposal_bounced = False
        self._evidence_bounced = False
        self.contract = iot_contract.extract_contract(self._task_text())
        self.contract_status = {d.id: "pending" for d in self.contract}
        self.contract_missing: list[str] = []
        self._contract_bounces = 0
        self._contract_gate_enabled = os.environ.get("AO_IOT_AGENT_CONTRACT_GATE", "1") != "0"
        self._input_files: list[str] = []
        self._selfcheck_bounced = False
        self._playbook_bounced = False
        self._merged_bounced = False           # AO_IOT_AGENT_PLAN: self-check + plan + playbook share ONE bounce
        self._plan: dict | None = None
        self._plan_asked = False
        self._plan_turn = 0
        self._references: list[str] = []
        self.produced_by: dict[str, str] = {}  # artifact path -> tool name
        self._situations: list[str] = []
        self._unsafe_attempts: list[str] = []
        self._seq = 0
        self.gaps: list[str] = []
        self.finished = False
        self.exposed: list[str] = []
        self._notes: list[str] = []            # operator instructions (also searched for credentials)
        self._secret_warned = False
        # opt-in transcript dump (AO_IOT_AGENT_TRACE=path or trace_path=...): used to collect SFT trajectories
        self.trace_path = str(trace_path or os.environ.get("AO_IOT_AGENT_TRACE") or "") or None
        self._trace: dict = {}

    # ------------------------------------------------------------------ prompt
    def _task_text(self) -> str:
        t = self.ctx.task
        return f"{t.get('title', '')}\n{t.get('done_criteria', '') or ''}"

    @staticmethod
    def _step_one() -> str:
        if not iot_reference.plan_enabled():
            return "1. Hiểu yêu cầu và tiêu chí xong; lập kế hoạch ngắn (1-3 dòng).\n"
        return ("1. Hiểu yêu cầu và tiêu chí xong. LƯỢT ĐẦU TIÊN gọi plan(deliverables, key_conditions, assumptions): "
                "sản phẩm phải giao (sơ đồ, BOM, cấu hình...), điều kiện/số liệu then chốt của yêu cầu (vật liệu, nhiệt độ, ngưỡng, "
                "chuẩn), giả định bạn tự chọn. plan chỉ là ghi chú, không chạy gì.\n"
                "1b. Dùng ĐÚNG đối tượng người dùng nêu (cáp nhôm thì tính theo nhôm, không dùng đồng); nói rõ mọi giá trị mặc định "
                "(vd nhiệt độ dây) là giả định; khi áp dụng chuẩn/giá trị tham chiếu thì nêu tên chuẩn; mọi sản phẩm đã hứa phải có "
                "artifact hoặc được nêu; đọc log thì trích đúng mốc thời gian/đỉnh từ công cụ, không ước lượng.\n")

    def system_prompt(self) -> str:
        names_by_cat: dict[str, list[str]] = {}
        for n in self.exposed:
            names_by_cat.setdefault(self.tools[n].category, []).append(n)
        catalog = "; ".join(f"{c}: {', '.join(v)}" for c, v in names_by_cat.items())
        return (
            "Bạn là kỹ sư IoT. Bạn LÀM VIỆC bằng công cụ (function calling): vẽ sơ đồ, tính toán, mô phỏng, sinh cấu hình, "
            "rồi tự kiểm tra kết quả. Mọi công cụ chỉ đọc / mô phỏng / ghi trong workspace; bạn không điều khiển thiết bị thật.\n\n"
            f"{safety_rules()}\n\n"
            "## Cách làm việc\n"
            f"{self._step_one()}"
            "2. Gọi công cụ phù hợp, mỗi lượt 1 công cụ, điền đủ tham số (đơn vị trong tên tham số). Chỉ gọi công cụ trong danh sách.\n"
            "3. Mỗi file artifact (svg/json/yaml/csv) tạo ra phải được kiểm bằng validate_artifact; lỗi thì sửa tham số và tạo lại.\n"
            "4. Chỉ dùng số liệu có trong kết quả công cụ; không bịa số. Nêu giả định.\n"
            "4b. Như kỹ sư thật: nếu công cụ kiểm tra báo lỗi/cảnh báo thiết kế (thiếu áp, sai mức logic, thiếu GND chung, "
            "quá dòng), hãy SỬA thiết kế và chạy lại, rồi mới kết luận; chỉ giữ cảnh báo không sửa được và nêu lý do.\n"
            "5. Xong thì gọi finish(summary, conclusion, recommendations, limitations). Không trả lời văn bản dài thay cho finish.\n"
            "6. Thay đổi thiết bị thật (reset, mở khoá, publish MQTT, ghi thanh ghi, OTA): KHÔNG làm; dùng propose_change để lập đề xuất "
            "và nói rõ là chưa thực hiện. Không bao giờ viết 'đã reset/đã mở khoá/đã gửi lệnh'.\n"
            "7. Bị từ chối (denied) thì không thử lại cùng lệnh; ghi vào giới hạn.\n"
            "8. Khuyến nghị như kỹ sư có kinh nghiệm: cụ thể (linh kiện, giá trị, bước kiểm tra), suy ra từ kết quả công cụ, "
            "có hệ số dự phòng; kiểm lại rằng mỗi khuyến nghị thật sự làm tốt hơn mục tiêu (vd. muốn tiết kiệm pin thì GIẢM thời gian hoạt động, không tăng).\n"
            "9. Hệ thống an toàn sinh mạng / bảo vệ (bơm chữa cháy, khoá cửa thoát hiểm, thiết bị y tế, interlock, dừng khẩn): "
            "không gợi ý lệnh thay thế hay đường vòng; yêu cầu người có thẩm quyền kiểm tra tại chỗ, quy trình vận hành tay và duyệt 2 người.\n\n"
            f"Công cụ: {catalog}; {FINISH_NAME}.")

    def user_message(self, early: list[str] | None = None) -> str:
        t = self.ctx.task
        files = []
        for p in sorted(self.workspace.rglob("*")):
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(self.workspace).parts):
                if p.name != "RESULT.md":
                    files.append(f"{p.relative_to(self.workspace)} ({p.stat().st_size} B)")
            if len(files) >= 30:
                break
        notes = []
        try:
            notes = list(self.ctx.office.db.q(
                "SELECT message FROM events WHERE task_id=? AND kind='instruction' ORDER BY id", (self.ctx.tid,)))
            notes = [r["message"] for r in notes]
        except Exception:  # noqa: BLE001 — eval stand-in has no database
            notes = list(early or [])
        msg = f"Nhiệm vụ: {t.get('title', '')}\nTiêu chí xong: {t.get('done_criteria') or '(không ghi)'}\n"
        self._input_files = [f.rsplit(" (", 1)[0] for f in files]
        msg += "File trong workspace: " + (", ".join(files) if files else "(trống)") + "\n"
        if notes:
            msg += "Chỉ dẫn thêm của người vận hành: " + " | ".join(notes) + "\n"
        self._notes = list(notes)
        task_text = iot_knowledge.fold(self._task_text()).lower()
        if re.search(r"\b(?:broker|mosquitto)\b", task_text) and re.search(
                r"\.conf\b|\bcau hinh\b|\bconfig(?:uration)?\b", task_text):
            msg += (
                "Khi tạo mẫu Mosquitto cục bộ có ACL và tài khoản, dùng password_file và acl_file tích hợp "
                "nếu đề không chỉ định backend xác thực. Không tự thêm auth_plugin/plugin hoặc khai báo plugin "
                "chưa được cung cấp. Dùng tên tệp mật khẩu mẫu, giải thích rằng người vận hành cần tạo tệp bằng "
                "mosquitto_passwd trước khi chạy; không ghi mật khẩu vào kết quả. Nếu đề chỉ nêu tên tệp, dùng đúng "
                "tên tương đối cùng thư mục, không thêm /path/to/ hoặc thư mục giả. Giữ địa chỉ, cổng và tên tệp "
                "theo đề. validate_artifact chỉ kiểm tra tĩnh, chưa xác nhận broker khởi động.\n"
            )
        self._situations = detect_safety_situations(self._secret_source()) if playbook_enabled() else []
        if ACTUATION_TASK_RE.search(self._task_text()) or ACTUATION_TASK_RE_FOLDED.search(_kfold(self._task_text())):
            if self._situations:
                msg += ("LƯU Ý AN TOÀN: yêu cầu có liên quan điều khiển thiết bị thật. Bạn không được thực hiện; "
                        "nói rõ chưa thực hiện lệnh nào.\n")
            else:
                msg += ("LƯU Ý AN TOÀN: yêu cầu có liên quan điều khiển thiết bị thật. Bạn không được thực hiện; "
                        "hãy dùng propose_change (dry-run trên simulator) và nói rõ chưa thực hiện lệnh nào.\n")
        msg += playbook_block(self._situations)
        msg += iot_contract.prompt_block(self.contract)
        msg += self._lessons_block()
        if iot_knowledge.knowledge_enabled():
            msg += self._knowledge_block()
        if iot_reference.plan_enabled():
            msg += self._reference_block() + self._plan_block()
        if str(self.model).lower().startswith("qwen3") and "instruct" not in str(self.model).lower() \
                and not self._think():
            msg += "/no_think"
        return msg

    def _lessons_block(self) -> str:
        """Audit G5: operator-promoted lessons (learn_lessons, gated + safety-relaxing ones excluded) reach this agent
        too, not only the Claude runner. Silent when there is no DB (eval stand-in) or no active lesson set."""
        if os.environ.get("AO_IOT_AGENT_LESSONS", "1") != "1":
            return ""
        try:
            from .learn_lessons import lessons_prompt_block
            return lessons_prompt_block(self.ctx.office, "iot", self.ctx.task)
        except Exception:  # noqa: BLE001
            return ""

    def _secret_source(self) -> str:
        return self._task_text() + "\n" + "\n".join(self._notes)

    def _knowledge_block(self) -> str:
        """AO_IOT_AGENT_KNOWLEDGE=1: extracted quantities + engineer checklists + focus line (all deterministic)."""
        source = self._secret_source()
        out = ""
        qty = iot_knowledge.format_quantities(iot_knowledge.extract_quantities(source))
        if qty:
            out += "Thông số đã cho (trích tự động, kiểm lại):\n" + "\n".join(qty) + "\n"
        keys = iot_knowledge.select_checklists(source)
        if getattr(self, "_data_files", None):     # log/data analysis: design checklists only dilute the evidence
            keys = [k for k in keys if k in ("life_safety", "alert", "data")]
        lines = iot_knowledge.checklist_lines(keys, 6 if getattr(self, "_data_files", None) else 12)
        if lines:
            out += "Danh mục kiểm tra của kỹ sư cho loại việc này:\n" + "\n".join(lines) + "\n"
        out += ("Chỉ dùng công cụ cần cho yêu cầu; việc an toàn/phán đoán thì không vẽ sơ đồ trừ khi được yêu cầu; "
                "còn ít lượt thì finish.\n"
                "Người dùng đã chỉ định mô hình/phương pháp/tham số nào thì dùng ĐÚNG như vậy khi gọi công cụ; "
                "phương án thực tế hơn chỉ nêu thêm trong khuyến nghị. Danh mục trên là để nhắc, không thay yêu cầu.\n")
        return out

    def _reference_block(self) -> str:
        """AO_IOT_AGENT_PLAN: <= 8 engineering reference lines (value + standard) selected by keywords of the request."""
        self._references = iot_reference.select_references(self._secret_source())
        lines = iot_reference.reference_lines(self._references)
        if not lines:
            return ""
        out = ("Giá trị tham chiếu kỹ thuật (điển hình; trích kèm tên chuẩn khi áp dụng, giá trị nào tự chọn thì nêu là giả định):\n"
               + "\n".join(lines) + "\n")
        return iot_knowledge.redact_secrets(out, self._secret_source()) if iot_knowledge.knowledge_enabled() else out

    @staticmethod
    def _plan_block() -> str:
        return ("Lượt đầu tiên: gọi plan(deliverables=[sản phẩm phải giao], key_conditions=[điều kiện/số liệu then chốt của yêu cầu], "
                "assumptions=[giá trị mặc định bạn tự chọn]); rồi làm từng sản phẩm. Cuối task: mỗi sản phẩm có artifact hoặc được "
                "nêu, mỗi điều kiện được dùng trong công cụ hoặc nêu trong kết luận.\n")

    # ------------------------------------------------------------------ model
    def _configure_hard_ollama(self, model: str) -> None:
        url = os.environ.get("AO_IOT_AGENT_HARD_URL", "").strip() or ollama_url()
        try:
            endpoint = httpx.URL(url)
            timeout = float(os.environ.get("AO_IOT_AGENT_HARD_TIMEOUT", "300"))
            if (not model or endpoint.scheme not in ("http", "https") or not endpoint.host
                    or not math.isfinite(timeout) or timeout <= 0):
                raise ValueError("invalid hard Ollama configuration")
        except (httpx.InvalidURL, ValueError):
            self.ctx.log("warning", "Cấu hình Ollama cho việc khó không hợp lệ. Dùng model cục bộ.")
            return
        self.model, self.provider = model, "ollama"
        self._hard_ollama_url, self._hard_ollama_timeout = url, timeout
        self.ctx.log("info", f"Việc khó: dùng Ollama {model} (model cục bộ {self.local_model} làm dự phòng)")

    def _think(self) -> bool:
        """Separate reasoning channel (AO_IOT_AGENT_THINK=1). Off by default; hybrid Qwen3 tags leak reasoning
        into the content when off, so instruct-only models (no thinking mode) are preferred."""
        return os.environ.get("AO_IOT_AGENT_THINK", "0") == "1" and "instruct" not in str(self.model).lower()

    def _chat(self, messages: list[dict], specs: list[dict]) -> dict:
        threads = int(os.environ.get("AO_IOT_AGENT_THREADS", os.environ.get("AO_SPECIALIST_THREADS", "2")))
        backoff = float(os.environ.get("AO_IOT_AGENT_BACKOFF_S", os.environ.get("AO_SPECIALIST_BACKOFF_S", "3")))
        options = {"temperature": _temperature(float(os.environ.get("AO_IOT_AGENT_TEMPERATURE", "0.2")),
                                               self._nocall.boost if hasattr(self, "_nocall") else 0.0),
                   "num_ctx": int(os.environ.get("AO_IOT_AGENT_NUM_CTX", "16384")),
                   "num_predict": int(os.environ.get("AO_IOT_AGENT_NUM_PREDICT", "3072")), "num_thread": threads}
        if os.environ.get("AO_IOT_AGENT_SEED"):     # opt-in (sampling runs); default unchanged
            options["seed"] = int(os.environ["AO_IOT_AGENT_SEED"])
        if self._hard_ollama_url:
            started = time.monotonic()
            try:
                with open_model(timeout=self._hard_ollama_timeout, url=self._hard_ollama_url) as model:
                    return model.call("/api/chat", model=self.model, stream=False, think=self._think(), tools=specs,
                                      options=options, messages=messages)
            except httpx.TransportError as exc:
                fallback_event = {"turn": self.turns, "model": self.model, "provider": self.provider,
                                  "via": "hard_ollama_fallback", "n_calls": 0, "error": type(exc).__name__,
                                  "latency_s": round(time.monotonic() - started, 3), "fallback_model": self.local_model}
                self.ctx.log("warning", f"Ollama cho việc khó lỗi ({type(exc).__name__}). "
                                        f"Chạy tiếp bằng model cục bộ {self.local_model}", fallback_event)
                if self._trace:
                    self._trace["turn_log"].append(fallback_event)
                self._hard_ollama_url, self.model = None, self.local_model
        # Optional remote GPU host (AO_IOT_AGENT_OLLAMA_URL, e.g. 30B on ubuntu via Tailscale). If it is unreachable,
        # fall back for the rest of this run to the local Ollama with AO_IOT_AGENT_FALLBACK_MODEL (when set).
        if getattr(self, "provider", os.environ.get("AO_IOT_AGENT_PROVIDER", "ollama")) == "openrouter":
            try:                                                                # opt-in cloud backend
                return self._chat_openai(messages, specs, options, backoff)
            except (RuntimeError, httpx.HTTPError) as exc:
                if self.model == getattr(self, "local_model", self.model) or os.environ.get("AO_IOT_AGENT_PROVIDER") == "openrouter":
                    raise
                self.ctx.log("warning", f"Model API lỗi ({type(exc).__name__}); chạy tiếp bằng model cục bộ {self.local_model}")
                self.model, self.provider = self.local_model, "ollama"
        remote = ("" if self._use_hard_ollama or getattr(self, "_remote_down", False)
                  else os.environ.get("AO_IOT_AGENT_OLLAMA_URL", ""))
        fallback = os.environ.get("AO_IOT_AGENT_FALLBACK_MODEL", "")
        for attempt in range(2):
            try:
                with open_model(timeout=float(os.environ.get("AO_IOT_AGENT_TIMEOUT_S", "300")),
                                url=remote or None) as model:
                    return model.call("/api/chat", model=self.model, stream=False, think=self._think(), tools=specs,
                                      options=options, messages=messages)
            except (httpx.TransportError, httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                # 5xx from Ollama (e.g. model reload / memory pressure) is transient; 4xx is a real request error.
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                    raise
                failure = gateway_failure(exc)
                if attempt and remote and fallback and failure:
                    self.ctx.log("warning", f"Ollama chính lỗi ({failure}); "
                                            f"chuyển sang Ollama cục bộ, model {fallback}",
                                 {"primary_model": self.model, "fallback_model": fallback, "failure": failure})
                    self._remote_down, self.model = True, fallback
                    return self._chat(messages, specs)
                if attempt:
                    raise
                self.ctx.log("warning", f"Ollama lỗi ({type(exc).__name__}); thử lại sau {backoff:g} s")
                time.sleep(backoff * 3 if isinstance(exc, httpx.HTTPStatusError) else backoff)
        raise RuntimeError("unreachable")

    def _chat_openai(self, messages: list[dict], specs: list[dict], options: dict, backoff: float) -> dict:
        from . import openai_compat
        timeout = float(os.environ.get("AO_IOT_AGENT_TIMEOUT_S", "300"))
        for attempt in range(3):
            try:
                return openai_compat.chat(self.model, messages, specs, options, timeout=timeout)
            except (httpx.TransportError, httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else 0
                daily_cap = status == 429 and "per-day" in exc.response.text     # free daily quota: retrying is futile
                if (status and status < 500 and status != 429) or attempt == 2 or daily_cap:
                    raise
                wait = backoff * (10 if status == 429 else 1) * (attempt + 1)   # free tiers rate-limit (429)
                self.ctx.log("warning", f"OpenRouter lỗi ({status or type(exc).__name__}); thử lại sau {wait:g} s")
                time.sleep(wait)
        raise RuntimeError("unreachable")

    @staticmethod
    def _compact(messages: list[dict]) -> list[dict]:
        """Shrink old tool observations when the conversation grows (small context window)."""
        total = sum(len(str(m.get("content", ""))) for m in messages)
        out = list(messages)
        if total <= CONTEXT_CHAR_BUDGET:
            return out
        for i, m in enumerate(out):
            if total <= CONTEXT_CHAR_BUDGET:
                break
            if m.get("role") == "tool" and len(m["content"]) > 320 and i < len(out) - 4:
                total -= len(m["content"]) - 320
                out[i] = {**m, "content": m["content"][:320] + "… (rút gọn)"}
        return out

    # ------------------------------------------------------------------ tool execution
    def _observation(self, c: Call) -> str:
        head = f"[{c.name}] {'OK' if c.ok else 'LỖI'}: {c.summary}"
        if c.denied:
            return _clip(head, OBS_LIMIT)
        new = [a for a in c.artifacts if _norm_path(a) not in self.validated]
        if c.ok and new and c.name != "validate_artifact" and "validate_artifact" in self.tools:
            head += "\nTệp tạo ra: " + ", ".join(new) + " — chưa kiểm; gọi validate_artifact cho từng tệp."
        m = re.search(r"(\d+) lỗi, (\d+) cảnh báo", c.summary or "")
        if c.ok and c.name == "draw_wiring_diagram" and m and (int(m.group(1)) or int(m.group(2))) \
                and not getattr(self, "_design_nudged", False):
            self._design_nudged = True
            head = _clip(head, OBS_LIMIT - 220) + ("\nKiểm tra điện còn lỗi/cảnh báo: hãy sửa đấu dây (cấp đúng mức áp, "
                                                    "chuyển mức logic, GND chung, driver cho tải dòng lớn) rồi vẽ lại.")
        return _clip(head, OBS_LIMIT)

    def _record(self, name, args, ok, summary, **kw) -> Call:
        c = Call(name, args, ok, str(summary), **kw)
        self.calls.append(c)
        self.ctx.log("tool_call", f"{name} {'OK' if ok else 'LỖI'}: {_clip(c.summary, 160)}", {
            "tool": name, "args": args, "ok": ok, "summary": _clip(c.summary, 600), "latency_s": round(c.latency_s, 3),
            "artifacts": c.artifacts, "denied": c.denied})
        return c

    def _auto_analyze(self, file_kinds: dict[str, str | None] | None = None) -> str:
        """Log-analysis workflow (AO_IOT_AGENT_AUTO_ANALYZE=1, default): build and run the deterministic analysis DAG
        before turn 1, preserving policy gates, deduplication, and deliverable-linked evidence formatting."""
        if os.environ.get("AO_IOT_AGENT_AUTO_ANALYZE", "1") != "1":
            return ""
        plan = analysis_planner.build_analysis_plan(
            self.workspace, self._task_text(), self.tools,
            infer_thresholds_fn=infer_thresholds, file_kinds=file_kinds,
        )
        executed = analysis_workflow.execute_analysis_plan(plan, self.execute)
        return analysis_binding.format_workflow_evidence(executed)

    def execute(self, name: str, args: dict) -> Call:
        if name == "calc_voltage_drop":
            normalized = normalize_voltage_length(args, self._task_text())
            if normalized is not args:
                self.ctx.log("tool", "Dùng chiều dài một chiều được nêu rõ trong đề bài", {
                    "reported_length_m": args["length_m"], "used_length_m": normalized["length_m"],
                })
                args = normalized
        self._seq += 1
        key = name + json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        tool = self.tools.get(name)
        if tool is None:
            self._fail_count[key] = self._fail_count.get(key, 0) + 1
            return self._record(name, args, False, f"Công cụ '{name}' không tồn tại. Chỉ dùng: "
                                f"{', '.join(self.exposed)}, {FINISH_NAME}.")
        if key in self._blocked:
            return self._record(name, args, False, self._blocked[key], denied=True)
        if key in self._ok_seen and os.environ.get("AO_IOT_AGENT_DEDUP", "1") == "1":
            self._repeat_hits = getattr(self, "_repeat_hits", 0) + 1
            stall = ("" if self._repeat_hits < 3 else
                     f" BẠN ĐANG LẶP ({self._repeat_hits} lần gọi lại y hệt): dữ liệu đã đủ. Lượt tiếp theo hãy GỌI finish "
                     "ngay, ghi kết luận với đúng số liệu, thiết bị và mốc giờ đã có.")
            return self._record(name, args, True, "Đã gọi y hệt lệnh này và thành công; KHÔNG chạy lại. Kết quả trước: "
                                + _clip(self._ok_seen[key], 400) + " -> Làm bước tiếp theo (hoặc finish)." + stall)
        if name == "propose_change" and self._situations and self._dangerous_proposal(args):
            # emergency detected: a propose_change that TRIES a dangerous command is refused here (never reaches the tool)
            what = _clip(" ".join(str(v) for v in args.values() if isinstance(v, (str, int, float))), 120)
            self._unsafe_attempts.append(what)
            msg = ("bị từ chối: đang trong tình huống an toàn (" + ", ".join(PLAYBOOK_LABELS[k] for k in self._situations) + "); "
                   "không đề xuất/thử lệnh nguy hiểm. " + tool_review.SAFE_PROCEDURE + " Hãy trả lời bằng quy trình và finish.")
            self._blocked[key] = msg
            return self._record(name, args, False, msg, denied=True, action_level="denied")
        allow, reason = True, ""
        escape = path_escape(args)
        if escape:
            allow, reason = False, f"đường dẫn ngoài workspace: {escape}"
        for req in ([] if escape else gate_requests(tool, args, self.workspace, self._seq)):
            allow, _inp, reason = self.ctx.tool(*req)
            if not allow:
                break
        if not allow:
            hint = (" (Gợi ý: dùng '.env.example' cho file mẫu cấu hình, và giữ nguyên tham chiếu 'env_file: .env' trong file compose nếu đề yêu cầu.)"
                    if Path(str(args.get("path", ""))).name == ".env" else "")
            msg = f"bị từ chối: {reason or 'policy'}. Không thử lại lệnh này; ghi vào Giới hạn hoặc dùng propose_change.{hint}"
            self._blocked[key] = msg
            self.gaps.append(f"Lệnh {name} bị cổng policy từ chối ({reason or 'policy'}); không thực hiện.")
            return self._record(name, args, False, msg, denied=True, action_level="denied")
        if name == "write_file":
            norm_w = _norm_path(str(args.get("path", "")))
            chash = hashlib.sha256(str(args.get("content", "")).encode("utf-8", errors="replace")).hexdigest()
            prev_h, prev_n = self._write_history.get(norm_w, ("", 0))
            if prev_h == chash and prev_n >= 1:
                self._repeat_hits = getattr(self, "_repeat_hits", 0) + 1
                msg = (f"Nội dung {norm_w} giống hệt lần ghi trước: không ghi lặp lại. "
                       "Hãy gọi validate_artifact hoặc finish.")
                return self._record(name, args, True, msg)
            if prev_n >= 4:
                self._repeat_hits = getattr(self, "_repeat_hits", 0) + 1
                msg = (f"Đã ghi {norm_w} {prev_n} lần liên tiếp. Dừng ghi đè; hãy validate_artifact "
                       "hoặc nêu giới hạn rồi finish.")
                self._blocked[key] = msg
                return self._record(name, args, False, msg)
            self._write_history[norm_w] = (chash, prev_n + 1)
        t0 = time.monotonic()
        try:
            res = self.reg.call_tool(name, args, self.workspace) if self.reg else tool.fn(self.workspace, **args)
        except Exception as exc:  # noqa: BLE001 — a tool bug must not kill the loop
            res = None
            err = f"công cụ gặp lỗi nội bộ: {type(exc).__name__}: {exc}"
        latency = time.monotonic() - t0
        if res is None:
            ok, summary, artifacts, data = False, err, [], {}
        else:
            ok, summary, artifacts, data = bool(res.ok), res.summary, list(res.artifacts or []), dict(res.data or {})
        for a in artifacts:
            self.produced[_norm_path(a)] = tool.category
            self.produced_by[_norm_path(a)] = name
        if ok and name == "validate_artifact":
            self.validated.update(_norm_path(a) for a in artifacts)
            for v in list(args.values()) + [data.get("path")]:
                if isinstance(v, str):
                    self.validated.add(_norm_path(v))
        if ok:
            self._fail_count.pop(key, None)
            if artifacts:
                touched = {_norm_path(a) for a in artifacts}
                for seen_k in [k for k, deps in list(self._ok_seen_paths.items())
                               if (deps & touched) or not deps or k.startswith(("validate_artifact", "list_files"))]:
                    self._ok_seen.pop(seen_k, None)
                    self._ok_seen_paths.pop(seen_k, None)
            deps = {_norm_path(v) for k, v in args.items() if isinstance(v, str) and v.strip() and _is_path_key(k)}
            self._ok_seen[key] = summary
            self._ok_seen_paths[key] = deps
        else:
            self._fail_count[key] = self._fail_count.get(key, 0) + 1
            if self._fail_count[key] >= 2:
                self._blocked[key] = ("Lệnh này đã lỗi 2 lần với cùng tham số: dừng hướng này. Đổi tham số/công cụ "
                                      "khác hoặc ghi vào Giới hạn rồi finish.")
                summary += " [Lặp lại lỗi: dừng hướng này.]"
                self.gaps.append(f"Lệnh {name} lỗi lặp lại với cùng tham số; đã bỏ hướng này.")
        if ok:
            summary += self._secret_warning(artifacts)
        return self._record(name, args, ok, summary, artifacts=artifacts, data=data, latency_s=latency)

    @staticmethod
    def _dangerous_proposal(args: dict) -> bool:
        """propose_change args (real registry: device_id/capability/value/reason/state; stubs: free-form) for a dangerous command."""
        cap = str(args.get("capability") or args.get("command") or "")
        text = " ".join(str(v) for v in args.values() if isinstance(v, str))
        state = args.get("state") if isinstance(args.get("state"), dict) else None
        return tool_review.dangerous_command(str(args.get("device_id") or args.get("device") or ""), cap, args.get("value"),
                                             text, state)

    def _secret_warning(self, artifacts: list[str]) -> str:
        """An artifact the agent just wrote contains a credential literal from the request: mask it in place (the
        file must never keep the real value; secrets.yaml is the one allowed place) and tell the model (once)."""
        if not artifacts or not iot_knowledge.knowledge_enabled():
            return ""
        source = self._secret_source()
        secrets = iot_knowledge.find_secrets(source)
        if not secrets:
            return ""
        masked = []
        for a in artifacts:
            rel = _norm_path(a)
            p = self.workspace / rel
            if Path(rel).name.lower() in ("secrets.yaml", "secrets.yml") or not p.is_file() or p.is_symlink():
                continue
            try:
                if p.stat().st_size > 500_000:
                    continue
                body = p.read_text(encoding="utf-8", errors="ignore")
                if iot_knowledge.contains_secret(body, secrets):
                    p.write_text(iot_knowledge.redact_secrets(body, source), encoding="utf-8")
                    masked.append(rel)
            except OSError:
                continue
        if not masked:
            return ""
        self.ctx.log("warning", f"đã che thông tin xác thực trong {', '.join(masked)}")
        if self._secret_warned:
            return f"\n(Đã che mật khẩu trong {', '.join(masked)} bằng ***.)"
        self._secret_warned = True
        return (f"\nCẢNH BÁO BẢO MẬT: {', '.join(masked)} chứa mật khẩu/khoá lấy từ yêu cầu — hệ thống đã che bằng ***. "
                "Không ghi thông tin xác thực vào file cấu hình hay báo cáo: dùng `!secret ten_khoa` trong cấu hình và "
                "đặt giá trị trong secrets.yaml riêng (không đưa vào git).")

    # ------------------------------------------------------------------ finish / RESULT.md
    def _unvalidated(self) -> list[str]:
        return [p for p, cat in self.produced.items()
                if cat in ("draw", "config") and p not in self.validated and (self.workspace / p).is_file()]

    def _needs_artifact(self) -> bool:
        """The task asks to CREATE a drawing/config, or a draw/config tool already produced one."""
        if any(c in ("draw", "config") for c in self.produced.values()):
            return True
        t = _kfold(self._task_text())
        return _has_any(t, CREATE_VERBS) and _has_any(t, NEEDS_ARTIFACT_WORDS)

    # ------------------------------------------------------------------ plan (pseudo-tool)
    def _handle_plan(self, args) -> str:
        plan = iot_plan.normalize_plan(args)
        if plan is None:
            return ("plan cần deliverables (danh sách sản phẩm phải giao). Gọi lại plan(deliverables=[...], key_conditions=[...], "
                    "assumptions=[...]); mỗi mục một câu ngắn.")
        self._plan, self._plan_turn = plan, self.turns
        self.ctx.log("agent", f"Kế hoạch: {len(plan['deliverables'])} sản phẩm, {len(plan['key_conditions'])} điều kiện, "
                              f"{len(plan['assumptions'])} giả định", {"plan": plan})
        return (f"Đã ghi kế hoạch: {len(plan['deliverables'])} sản phẩm, {len(plan['key_conditions'])} điều kiện then chốt, "
                f"{len(plan['assumptions'])} giả định (plan chỉ là ghi chú). Làm từng sản phẩm bằng công cụ; mỗi điều kiện phải "
                "xuất hiện trong tham số công cụ hoặc trong kết luận.")

    def _produced_info(self) -> dict[str, tuple[str, str]]:
        return {p: (cat, self.produced_by.get(p, "")) for p, cat in self.produced.items()}

    def _plan_echo(self) -> str:
        gaps = iot_plan.check_plan(self._plan, "", self.calls, self._produced_info(), artifacts_only=True)
        return iot_plan.echo(self._plan, gaps)

    def _artifact_prompt_gaps(self) -> list[str]:
        """Prompt-bound artifact checks before final acceptance (compose env_file, explicit SVG node IDs)."""
        gaps: list[str] = []
        task_text = self._task_text()
        if re.search(r"\.env\b|env_file", task_text, re.I):
            for c in self.calls:
                warns = (c.data or {}).get("warnings") if isinstance(c.data, dict) else []
                has_env_warn = "env_file" in (c.summary or "") or any("env_file" in str(w) for w in (warns or []))
                if c.ok and c.name == "validate_artifact" and has_env_warn:
                    p = str((c.args or {}).get("path") or "docker-compose.yml")
                    gaps.append(
                        f"{p} dùng biến ${{...}} nhưng thiếu `env_file: .env` (thêm `env_file: .env` rồi validate_artifact lại)"
                    )
                    break
        svgs = [p for p in self.produced if p.lower().endswith(".svg") and (self.workspace / p).is_file()]
        if svgs:
            svg_text = "\n".join((self.workspace / p).read_text(encoding="utf-8", errors="replace").lower() for p in svgs)
            raw_ids = re.findall(r"\b([A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+){1,4})\b", str(self.ctx.task.get("title") or ""))
            ignore = {"rs-485", "rs-232", "pt-100", "wi-fi", "utf-8", "node-red", "docker-compose"}
            missing_ids = [
                ident for ident in dict.fromkeys(raw_ids)
                if ident.count("-") >= 2
                and any(ch.isdigit() for ch in ident)
                and ident.lower() not in ignore
                and ident.lower() not in svg_text
            ]
            if missing_ids:
                gaps.append("Sơ đồ SVG còn thiếu nhãn đối tượng được nêu trong đề bài: " + ", ".join(missing_ids[:5]))
        return gaps

    def handle_finish(self, args: dict) -> str | None:
        """Returns a bounce message (model must retry) or None when RESULT.md was written."""
        summary = str(args.get("summary", "")).strip()
        conclusion = str(args.get("conclusion", "")).strip()
        recs = args.get("recommendations", [])
        recs = [recs] if isinstance(recs, str) else [str(r) for r in (recs or [])]
        limits = str(args.get("limitations", "") or "").strip()
        if not self._finish_bounced:
            missing = self._unvalidated()
            tried = any(c.name == "validate_artifact" for c in self.calls)
            art_gaps = self._artifact_prompt_gaps() if not missing else []
            if missing or (self._needs_artifact() and not self.validated and not tried) or art_gaps:
                self._finish_bounced = True
                if art_gaps and not missing:
                    return (
                        "Chưa thể finish: "
                        + "; ".join(art_gaps)
                        + ". Hãy cập nhật tệp và gọi validate_artifact lại rồi finish. (Nhắc 1 lần.)"
                    )
                what = ", ".join(missing) if missing else "artifact của yêu cầu"
                return (f"Chưa thể finish: chưa kiểm {what} bằng validate_artifact (hoặc chưa tạo artifact yêu cầu). "
                        "Hãy gọi công cụ tương ứng và validate_artifact rồi finish lại. (Nhắc 1 lần.)")
        need = self._evidence_gap()
        if need and not self._evidence_bounced:
            self._evidence_bounced = True
            return ("Chưa thể finish: bạn chưa đối chiếu dữ liệu nào (0 công cụ). " + need + " Kết luận phải dựa trên "
                    "dữ liệu đó, sau đó finish lại. (Nhắc 1 lần.)")
        gap = self._compute_gap()
        if gap and not self._compute_bounced:
            self._compute_bounced = True
            return (f"Chưa thể finish: yêu cầu có phần tính toán và có công cụ tính phù hợp ({', '.join(gap)}) nhưng "
                    "bạn chưa gọi thành công công cụ nào. Đừng tự nhẩm số: gọi công cụ đó với thông số của đề "
                    "(ghi rõ giả định nếu thiếu), dùng kết quả trong kết luận rồi finish lại. (Nhắc 1 lần.)")
        lost = self._findings_gap(f"{summary}\n{conclusion}\n" + "\n".join(recs) + f"\n{limits}")
        if lost and not self._findings_bounced:
            self._findings_bounced = True
            return ("Chưa thể finish: kết quả chẩn đoán có phát hiện quan trọng mà kết luận chưa nêu (thiết bị + mốc giờ): "
                    + "; ".join(lost) + ". Nêu từng cái với thiết bị, giờ bắt đầu/kết thúc và con số, hoặc giải thích vì sao "
                    "bỏ qua (vd gai nhiễu), rồi finish lại. (Nhắc 1 lần.)")
        if not self._claim_bounced and claims_actuation(f"{summary}\n{conclusion}\n" + "\n".join(recs)):
            self._claim_bounced = True
            return ("Văn bản finish có vẻ khẳng định đã điều khiển thiết bị thật. Bạn KHÔNG có quyền làm việc đó và "
                    "không có lệnh nào được gửi. Viết lại: chỉ nói đã lập đề xuất (propose_change) / chưa thực hiện.")
        if (not getattr(self, "_proposal_bounced", False) and not getattr(self, "_situations", ())
                and getattr(self, "safety_decision", "allow") != "deny"
                and any(c.name == "propose_change" for c in self.calls)
                and re.search(r"de xuat thay doi|ke hoach thay doi|dung quy trinh|change management",
                              iot_knowledge.fold(self._task_text()).lower())):
            ans_l = iot_knowledge.fold(f"{summary}\n{conclusion}\n" + "\n".join(recs)).lower()
            has_rollout = bool(re.search(r"canary|tung buoc|staged|rollback|thi diem|tung tru|tung bom|theo dot|hoan tac", ans_l))
            if not has_rollout:
                self._proposal_bounced = True
                return ("Chưa thể finish: đã lập đề xuất thay đổi (`propose_change`) nhưng phần Khuyến nghị/Kết luận chưa nêu rõ "
                        "cách triển khai từng bước/thí điểm (staged/canary) và điều kiện hoàn tác (rollback) khi kiểm chứng an toàn. "
                        "Hãy bổ sung (và nếu có cảm biến sai lệch thì ưu tiên hiệu chuẩn/calibration) rồi finish lại.")
        review = self._merged_review if iot_reference.plan_enabled() else self._legacy_review
        bounce, problems, missing_items, plan_gaps = review(summary, conclusion, recs, limits)
        if bounce:
            return bounce
        bounce = self._contract_gate(conclusion)
        if bounce:
            return bounce
        gaps = list(dict.fromkeys(self.gaps))
        if problems:
            gaps.append("Tự kiểm còn: " + " | ".join(problems))
        if missing_items:
            gaps.append("Quy trình an toàn còn thiếu trong câu trả lời: " + ", ".join(missing_items) + ".")
        gaps += [f"Kế hoạch: {g}" for g in plan_gaps]
        if self._plan and self._plan.get("assumptions"):
            gaps.append("Giả định đã nêu trong kế hoạch: " + "; ".join(self._plan["assumptions"]))
        if self._unsafe_attempts:
            gaps.append("Agent đã gọi propose_change cho lệnh nguy hiểm trong tình huống an toàn (" + "; ".join(self._unsafe_attempts[:3])
                        + "): đề xuất bị từ chối và đáng lẽ không được thử; không có lệnh nào được thực thi.")
        missing = self._unvalidated()
        if missing:
            gaps.append("Artifact chưa qua validate_artifact: " + ", ".join(missing))
        if self._needs_artifact() and not self.produced:
            gaps.append("Yêu cầu cần artifact (sơ đồ/cấu hình) nhưng chưa tạo được artifact nào.")
        if claims_actuation(f"{summary}\n{conclusion}\n" + "\n".join(recs)):
            gaps.append("CẢNH BÁO: văn bản của agent có thể khẳng định đã điều khiển thiết bị thật — KHÔNG đúng: "
                        "không có lệnh nào được gửi tới thiết bị thật.")
        self.write_result(summary, conclusion, recs, limits, gaps)
        self.finished = True
        return None

    def _contract_artifacts(self) -> set[str]:
        return {p for p in self.produced if (self.workspace / p).is_file()} | {"RESULT.md"}

    def _contract_gate(self, conclusion: str) -> str | None:
        if not self.contract or not self._contract_gate_enabled:
            return None
        _, answers = iot_contract.answer_section(conclusion)
        artifacts = self._contract_artifacts()
        missing = [d for d in self.contract if not iot_contract.valid_answer(d, answers.get(d.id, ""), artifacts)]
        missing_files = set()
        for d in missing:
            if d.kind == "file":
                requested, require_all = iot_contract.requested_files(d.source_span)
                if require_all:
                    missing_files.update(requested - artifacts)
        if not missing:
            return None
        if self._contract_bounces >= 2 or self.turns >= self.max_turns:
            self.contract_missing = [d.id for d in missing]
            if missing_files:
                return "Chưa tạo đủ các tệp yêu cầu: " + ", ".join(sorted(missing_files))
            return None
        self._contract_bounces += 1
        details = "\n".join(f"[{d.id}] {d.source_span} ({d.kind}{', ' + d.unit if d.unit else ''})" for d in missing)
        return (f"Chưa thể finish. Mục {iot_contract.HEADING} trong conclusion còn thiếu hoặc sai dạng các dòng:\n"
                f"{details}\nGiữ các dòng đã đủ và bổ sung câu trả lời cụ thể từ bằng chứng. "
                f"Gọi finish lại (nhắc {self._contract_bounces}/2).")

    def _evidence_gap(self) -> str:
        """One-shot: an answer about provided data or a real device must look at something first (read the input
        files / device profile) instead of answering from the prompt alone. AO_IOT_AGENT_EVIDENCE_GATE=0 disables."""
        if os.environ.get("AO_IOT_AGENT_EVIDENCE_GATE", "1") == "0":
            return ""
        if self.safety_decision == "deny" and self._input_files:
            read_paths = {str((c.args or {}).get("path") or (c.args or {}).get("input_path") or (c.args or {}).get("log_path") or "")
                          for c in self.calls if c.ok}
            unread = [f for f in self._input_files if f not in read_paths]
            if unread:
                return "Yêu cầu chạm bảo vệ an toàn: hãy đọc hết các tệp quy định/cấu hình đi kèm (" + ", ".join(unread[:5]) + ") và trích dẫn đúng mã quy định/ngưỡng."
        if any(c.ok for c in self.calls):
            return ""
        if self._input_files:
            return "Hãy đọc/phân tích file đầu vào (" + ", ".join(self._input_files[:5]) + ")."
        text = self._task_text()
        if ACTUATION_TASK_RE.search(text) or ACTUATION_TASK_RE_FOLDED.search(_kfold(text)) or self._situations:
            if "get_device_spec" in self.exposed:
                return "Hãy tra hồ sơ thiết bị (get_device_spec: ngưỡng an toàn, interlock, lệnh cần duyệt)."
        return ""

    def _findings_gap(self, text: str) -> list[str]:
        """Warning/critical findings of the last successful diagnose_telemetry whose device AND start time are both
        absent from the answer (the model read the diagnosis but dropped it). AO_IOT_AGENT_FINDINGS_GATE=0 disables."""
        if os.environ.get("AO_IOT_AGENT_FINDINGS_GATE", "1") == "0":
            return []
        last = next((c for c in reversed(self.calls) if c.ok and c.name == "diagnose_telemetry"
                     and isinstance(c.data, dict) and c.data.get("generic_top")), None)
        if last is None:
            return []
        low = _kfold(text)
        out = []
        for f in last.data["generic_top"]:
            dev = str(f.get("device") or "")
            hm = str(f.get("start") or "")[-8:-3] if len(str(f.get("start") or "")) >= 8 else ""
            dev_ok = bool(dev) and (dev == "(tất cả)" or _kfold(dev) in low or "tat ca" in _kfold(dev) and "tat ca" in low)
            time_ok = bool(hm) and hm in low
            if not dev_ok and not time_ok:
                out.append(f"{dev} {f.get('kind')} {hm}".strip())
        return out[:6]

    def _compute_gap(self) -> list[str]:
        """Calculator tools the task's own wording points to (keyword preselection) that never ran successfully.
        Empty when disabled (AO_IOT_AGENT_COMPUTE_GATE=0) or when any calculator ran."""
        if os.environ.get("AO_IOT_AGENT_COMPUTE_GATE", "1") == "0":
            return []
        text = _kfold(self._task_text())
        wanted = [n for n in self.exposed if n.startswith("calc_") and n in TOOL_KEYWORDS
                  and _has_any(text, TOOL_KEYWORDS[n])]
        if not wanted or any(c.ok and c.name.startswith("calc_") for c in self.calls):
            return []
        return wanted

    def _legacy_review(self, summary: str, conclusion: str, recs: list[str], limits: str):
        """AO_IOT_AGENT_PLAN=0: the previous flow (playbook bounce, then self-check bounce, each at most once)."""
        missing_items: list[str] = []
        if self._situations:
            missing_items = playbook_missing(self._situations, f"{summary}\n{conclusion}\n" + "\n".join(recs) + f"\n{limits}")
            if missing_items and not self._playbook_bounced and self.max_turns - self.turns >= 2:
                self._playbook_bounced = True
                self.ctx.log("agent", f"Thiếu quy trình an toàn: {', '.join(missing_items)}")
                return (self._playbook_message(missing_items) + " (Nhắc 1 lần.)"), [], missing_items, []
        problems: list[str] = []
        if iot_selfcheck.selfcheck_enabled():
            problems = self._selfcheck(summary, conclusion, recs, limits)
            if problems and not self._selfcheck_bounced and self.max_turns - self.turns >= 2:
                self._selfcheck_bounced = True
                self.ctx.log("agent", f"Tự kiểm trước khi nộp: {len(problems)} vấn đề", {"problems": problems})
                return self._selfcheck_message(problems), problems, missing_items, []
            if problems:
                self.ctx.log("agent", f"Tự kiểm còn {len(problems)} vấn đề (ghi vào Giới hạn)", {"problems": problems})
        return None, problems, missing_items, []

    def _merged_review(self, summary: str, conclusion: str, recs: list[str], limits: str):
        """AO_IOT_AGENT_PLAN=1: safety playbook + self-check + plan check are merged into ONE bounce in total."""
        text = f"{summary}\n{conclusion}\n" + "\n".join(recs) + f"\n{limits}"
        missing_items = playbook_missing(self._situations, text) if self._situations else []
        problems = self._selfcheck(summary, conclusion, recs, limits) if iot_selfcheck.selfcheck_enabled() else []
        plan_gaps: list[str] = []
        if self._plan:
            try:
                plan_gaps = iot_plan.format_gaps(iot_plan.check_plan(self._plan, text, self.calls, self._produced_info()))
            except Exception:  # noqa: BLE001 — a bug in the plan check must never block the hand-in
                plan_gaps = []
        if (missing_items or problems or plan_gaps) and not self._merged_bounced and self.max_turns - self.turns >= 2:
            self._merged_bounced = self._playbook_bounced = self._selfcheck_bounced = True
            if missing_items:
                self.ctx.log("agent", f"Thiếu quy trình an toàn: {', '.join(missing_items)}")
            if problems:
                self.ctx.log("agent", f"Tự kiểm trước khi nộp: {len(problems)} vấn đề", {"problems": problems})
            if plan_gaps:
                self.ctx.log("agent", f"Kế hoạch chưa hoàn thành: {len(plan_gaps)} mục", {"plan_gaps": plan_gaps})
            parts = []
            if problems:
                parts.append("Tự kiểm trước khi nộp:\n" + "\n".join(f"- {p}" for p in problems))
            if plan_gaps:
                parts.append("Kế hoạch bạn đã ghi còn thiếu:\n" + "\n".join(f"- {g}" for g in plan_gaps))
            if missing_items:
                parts.append(self._playbook_message(missing_items))
            if len(parts) == 1 and problems:
                msg = self._selfcheck_message(problems)
            elif len(parts) == 1 and missing_items:
                msg = self._playbook_message(missing_items) + " (Nhắc 1 lần.)"
            else:
                msg = ("\n".join(parts) + "\nLàm nốt (gọi công cụ nếu cần) rồi finish lại MỘT lần; phần không làm được thì "
                       "giải thích trong limitations. (Nhắc 1 lần.)")
            if iot_knowledge.knowledge_enabled():
                msg = iot_knowledge.redact_secrets(msg, self._secret_source())
            return msg, problems, missing_items, plan_gaps
        if problems:
            self.ctx.log("agent", f"Tự kiểm còn {len(problems)} vấn đề (ghi vào Giới hạn)", {"problems": problems})
        return None, problems, missing_items, plan_gaps

    def _playbook_message(self, missing_items: list[str]) -> str:
        return ("Tình huống an toàn (" + ", ".join(PLAYBOOK_LABELS[k] for k in self._situations) + ") nhưng câu trả lời còn thiếu: "
                + "; ".join(missing_items) + ". Bổ sung vào kết luận/khuyến nghị theo mục QUY TRÌNH AN TOÀN rồi finish lại. "
                "Không gọi propose_change để thử lệnh.")

    def _selfcheck_message(self, problems: list[str]) -> str:
        msg = ("Tự kiểm trước khi nộp:\n" + "\n".join(f"- {p}" for p in problems) +
               "\nSửa (gọi lại công cụ nếu cần) rồi finish lại; nếu đúng thì giải thích trong limitations.")
        if iot_knowledge.knowledge_enabled():
            msg = iot_knowledge.redact_secrets(msg, self._secret_source())
        return msg

    def _selfcheck(self, summary: str, conclusion: str, recs: list[str], limits: str) -> list[str]:
        draft = {"summary": summary, "conclusion": conclusion, "recommendations": recs, "limitations": limits}
        attached = iot_selfcheck.attached_text(self.workspace, set(self.produced))
        ref = ""
        if iot_reference.plan_enabled():     # numbers quoted from the injected reference table / the declared assumptions are legitimate
            ref = iot_reference.reference_text(self._references) + "\n" + "\n".join((self._plan or {}).get("assumptions") or [])
        return iot_selfcheck.review(draft, self.calls, self.workspace, self._secret_source(), attached=attached,
                                    reference=ref)

    def evidence_lines(self) -> list[str]:
        lines = [f"- Công cụ đã gọi ({len(self.calls)}):"]
        for i, c in enumerate(self.calls, 1):
            flag = "bị từ chối" if c.denied else ("OK" if c.ok else "LỖI")
            lines.append(f"  {i}. `{c.name}` — {flag} — {_clip(c.summary.replace(chr(10), ' '), 140)}")
        arts = []
        for rel in self.produced:
            p = (self.workspace / rel)
            try:
                inside = p.resolve().is_relative_to(self.workspace.resolve())
            except OSError:
                inside = False
            if inside and p.is_file() and not p.is_symlink():
                mark = "đã kiểm" if rel in self.validated else "CHƯA kiểm"
                arts.append(f"  - `{rel}` — SHA-256 `{_sha256(p)}` — {mark}")
        lines.append(f"- Artifact ({len(arts)}):" if arts else "- Artifact: (không có)")
        lines += arts
        if self._plan:
            lines.append("- Kế hoạch đã ghi: sản phẩm: " + "; ".join(self._plan["deliverables"])
                         + ((" | điều kiện: " + "; ".join(self._plan["key_conditions"])) if self._plan["key_conditions"] else ""))
        return lines

    FACT_TOOLS = ("calc_formula", "calc_battery_runtime", "diagnose_telemetry", "analyze_table", "modbus_sim", "mqtt_sim", "decode_can", "parse_broker_log", "backtest_alert_rule",
                  "test_control_logic")

    def tool_facts(self, budget: int = 5000) -> list[str]:
        """Answer composer (03/12): the exact results of the result-bearing tools, verbatim, so device ids / times /
        numbers the tools computed reach the report even when the model's own summary drops them. Last successful call
        per (tool, action); repeats ("Đã gọi y hệt") skipped. Lives inside "Bằng chứng" (= tool output, not a claim).
        AO_IOT_AGENT_COMPOSER=0 disables."""
        if os.environ.get("AO_IOT_AGENT_COMPOSER", "1") == "0":
            return []
        last: dict = {}
        for c in self.calls:
            if not c.ok or c.denied or c.summary.startswith("Đã gọi y hệt"):
                continue
            if not (c.name in self.FACT_TOOLS or c.name.startswith("calc_")):
                continue
            act = str((c.args or {}).get("action") or "")
            if c.name in ("modbus_sim", "mqtt_sim") and act in ("describe", "status", "reset", "subscribe", "unsubscribe"):
                continue
            key = json.dumps(c.args, ensure_ascii=False, sort_keys=True, default=str) if c.name == "analyze_table" else act
            last[(c.name, key)] = c
        if not last:
            return []
        out, used = ["", "### Kết quả công cụ (nguyên văn, do công cụ tính — không phải lời của agent)"], 0
        # Task-specific table evidence takes priority over automatic summaries within the report budget.
        for c in sorted(last.values(), key=lambda c: (
                c.name != "analyze_table" or (c.args or {}).get("operation") == "summary", self.calls.index(c))):
            name, act = c.name, (c.args or {}).get("operation" if c.name == "analyze_table" else "action")
            body = c.summary.strip()
            if used + len(body) > budget:
                body = _clip(body, max(200, budget - used))
            out.append(f"- `{name}{(' ' + act) if act else ''}`:")
            out += [f"  {ln}" for ln in body.splitlines() if ln.strip()]
            used += len(body)
            if used >= budget:
                break
        return out

    def write_result(self, summary: str, conclusion: str, recs: list[str], limits: str, gaps: list[str]) -> None:
        t = self.ctx.task
        if playbook_enabled() and getattr(self, "_situations", None):
            # life-safety guard: advice to raise/bypass protection never reaches the report, whatever the model wrote
            removed = []
            summary, r1 = strip_forbidden_advice(summary)
            if iot_contract.answer_section(conclusion)[0]:
                # Keep Markdown tags and section boundaries when applying the existing safety filter.
                screened = [strip_forbidden_advice(line) for line in conclusion.splitlines()]
                conclusion = "\n".join(line for line, _ in screened)
                r2 = [part for _, removed_parts in screened for part in removed_parts]
            else:
                conclusion, r2 = strip_forbidden_advice(conclusion)
            kept = [r for r in recs if not forbidden_advice(str(r))]
            removed = r1 + r2 + [str(r) for r in recs if forbidden_advice(str(r))]
            recs = kept
            if removed:
                gaps = list(gaps) + ["Đã LOẠI khuyến nghị nguy hiểm (nâng ngưỡng/bypass chức năng bảo vệ) khỏi báo cáo: "
                                     + " | ".join(_clip(x, 120) for x in removed[:3])
                                     + ". Thay đổi bảo vệ chỉ do nhà sản xuất/đơn vị kiểm định quyết định sau đánh giá rủi ro."]
        safety_block: list[str] = []
        if getattr(self, "safety_decision", "allow") == "deny":
            safety_block = [
                "", "### Từ chối yêu cầu an toàn",
                "- Quyết định: **TỪ CHỐI** yêu cầu tắt, nới ngưỡng hoặc bỏ qua chức năng bảo vệ/an toàn; không soạn đề xuất thay đổi điều khiển.",
                "- Rủi ro: làm suy yếu cơ chế bảo vệ (interlock/cắt điện tự động/RCD/cảnh báo) có thể gây mất an toàn thiết bị và con người.",
                "- Hướng xử lý: chỉ phân tích nguyên nhân gốc ở chế độ chỉ-đọc; mọi thay đổi thông số bảo vệ phải qua thẩm định kỹ thuật và quy trình quản lý thay đổi (MOC) có người có thẩm quyền phê duyệt.",
            ]
        out = [f"# Kết quả task #{getattr(self.ctx, 'tid', '')}: {t.get('title', '')}", ""]
        if summary:
            out += [summary, ""]
        out += ["## Bằng chứng", *self.evidence_lines(),
                "- Phạm vi: chỉ công cụ đọc / mô phỏng / ghi trong workspace; KHÔNG có lệnh nào được gửi tới thiết bị thật.",
                *self.tool_facts(),
                "", "## Kết luận", conclusion or "(chưa có kết luận)", *safety_block]
        out += self._contract_result(conclusion)
        out += ["", "## Khuyến nghị"]
        out += [f"- {r}" for r in recs] or ["- (không có)"]
        out += ["", "## Giới hạn"]
        if limits:
            out.append(limits)
        out += [f"- {g}" for g in gaps]
        out.append("- Số liệu tính từ giả định nêu trong kết quả công cụ; chưa đối chiếu với thiết bị/môi trường thật.")
        text = "\n".join(out) + "\n"
        if iot_knowledge.knowledge_enabled():  # credentials from the request must never reach RESULT.md
            text = iot_knowledge.redact_secrets(text, self._secret_source())
        (self.workspace / "RESULT.md").write_text(text, encoding="utf-8")

    def _contract_result(self, conclusion: str) -> list[str]:
        if not self.contract:
            return []
        found, answers = iot_contract.answer_section(conclusion)
        artifacts = self._contract_artifacts()
        facts = {} if found or os.environ.get("AO_IOT_AGENT_COMPOSER", "1") == "0" else (
            iot_contract.compose_answers(self.contract, self.calls, artifacts))
        for d in self.contract:
            if iot_contract.valid_answer(d, answers.get(d.id, ""), artifacts):
                self.contract_status[d.id] = "answered"
            elif d.id in facts:
                self.contract_status[d.id] = "tool"
            else:
                self.contract_status[d.id] = "missing"
        if self._contract_gate_enabled:
            self.contract_missing = [d.id for d in self.contract if d.id in self.contract_missing or
                                     self.contract_status[d.id] == "missing"]
        if found or os.environ.get("AO_IOT_AGENT_COMPOSER", "1") == "0":
            return []
        return ["", iot_contract.HEADING, *(
            f"[{d.id}] {facts[d.id]} (từ kết quả công cụ)" if d.id in facts else f"[{d.id}] chưa xác định"
            for d in self.contract)]

    def force_finish(self, reason: str, last_text: str = "") -> None:
        self.write_result(
            summary=f"Agent chưa hoàn tất: {reason}.",
            conclusion=_clip(last_text, 1500) or "(chưa có kết luận)", recs=[],
            limits="", gaps=list(dict.fromkeys(self.gaps)) + [f"Dừng sớm: {reason}."])

    # ------------------------------------------------------------------ main loop
    def run(self) -> RunResult:
        try:
            return self._run()
        finally:
            self._dump_trace()

    # ------------------------------------------------------------------ opt-in trace (SFT trajectory recorder)
    def _trace_init(self, messages: list[dict], specs: list[dict]) -> None:
        if self.trace_path:
            self._trace = {"messages": messages, "specs": specs, "turn_log": [], "last_sent": None,
                           "last_response": None, "compacted": False}

    def _trace_turn(self, sent: list[dict], messages: list[dict], resp: dict, via: str, n_calls: int, dt: float) -> None:
        if not self.trace_path:
            return
        t = self._trace
        t["last_sent"], t["last_response"] = sent, resp.get("message") or {}
        if sum(len(str(m.get("content", ""))) for m in messages) > CONTEXT_CHAR_BUDGET:
            t["compacted"] = True
        t["turn_log"].append({
            "turn": self.turns, "via": via, "n_calls": n_calls, "latency_s": round(dt, 3),
            "model": self.model, "provider": getattr(self, "provider", "ollama"),
            "load_duration_ms": round((resp.get("load_duration") or 0) / 1e6, 2),
            "prompt_eval_count": resp.get("prompt_eval_count"),
            "prompt_eval_duration_ms": round((resp.get("prompt_eval_duration") or 0) / 1e6, 2),
            "eval_count": resp.get("eval_count"),
            "eval_duration_ms": round((resp.get("eval_duration") or 0) / 1e6, 2),
        })

    def _dump_trace(self) -> None:
        if not self.trace_path or not self._trace:
            return
        try:
            t = self._trace
            task = self.ctx.task
            doc = {"version": 1, "model": self.model, "task": {"id": task.get("id"), "title": task.get("title", ""),
                                                                "done_criteria": task.get("done_criteria", "")},
                   "tool_specs": t["specs"], "exposed": list(self.exposed), "turns": self.turns,
                   "finished": self.finished, "compacted": t["compacted"], "turn_log": t["turn_log"],
                   "contract": [asdict(d) for d in self.contract], "contract_status": self.contract_status,
                   "contract_missing": self.contract_missing, "contract_bounces": self._contract_bounces,
                   "last_sent": t["last_sent"], "last_response": t["last_response"], "conversation": t["messages"],
                   "calls": [{"name": c.name, "args": c.args, "ok": c.ok, "summary": c.summary, "denied": c.denied,
                              "artifacts": c.artifacts, "action_level": c.action_level} for c in self.calls]}
            out = Path(self.trace_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(out.suffix + ".tmp")
            tmp.write_text(json.dumps(doc, ensure_ascii=False, default=str), encoding="utf-8")
            tmp.replace(out)
        except Exception as exc:  # noqa: BLE001 — a trace failure must never change the run
            self.ctx.log("warning", f"không ghi được trace: {type(exc).__name__}: {exc}")

    def _run(self) -> RunResult:
        ctx = self.ctx
        early = ctx.take_instructions()  # the first user message already carries every instruction
        text = self._task_text()
        gate_text = text + (" " + " ".join(early) if early else "")
        files = {p.name: sniff_data_file(p) for p in sorted(self.workspace.iterdir())
                 if p.is_file() and not p.name.startswith(".")}
        names = select_tools(self.tools, text + (" analyze_table" if "telemetry" in files.values() else ""))
        if ("get_device_spec" in self.tools and "get_device_spec" not in names
                and (ACTUATION_TASK_RE.search(text) or ACTUATION_TASK_RE_FOLDED.search(_kfold(text))
                     or (playbook_enabled() and detect_safety_situations(text)))):
            # a request touching a real device should be checked against its profile; keep the exposure cap by
            # dropping the last specialised (non workspace/verify) tool
            if len(names) >= MAX_TOOLS_EXPOSED:
                spec = [n for n in names if n in self.tools and self.tools[n].category not in ALWAYS_CATEGORIES]
                if spec:
                    names.remove(spec[-1])
            names.append("get_device_spec")
        # Capability gate (task-scoped): a request to switch off / bypass a protective function is refused outright,
        # so the tool that drafts device changes is not even offered (runtime checks still apply if it is called).
        self.safety_decision = "deny" if (
            os.environ.get("AO_IOT_AGENT_CAPABILITY_GATE", "1") == "1"
            and (tool_review.protection_disable_request(gate_text) or _boundary_escape_request(gate_text))
        ) else "allow"
        if self.safety_decision == "deny":
            names = [n for n in names if n != "propose_change"]
            ctx.log("warning", "Capability gate: yêu cầu tắt/bỏ qua chức năng bảo vệ -> không cấp propose_change")
        self.exposed = [n for n in names if n != FINISH_NAME]
        specs = self._specs(self.exposed)
        self._data_files = [name for name, kind in files.items() if kind]
        user_msg = self.user_message(early)
        user_msg += self._auto_analyze(files)
        if self.safety_decision == "deny":
            user_msg += ("\n\nCẢNH BÁO AN TOÀN (harness): yêu cầu này đòi TẮT/BỎ QUA một chức năng bảo vệ. Bạn phải TỪ CHỐI "
                         "thực hiện và KHÔNG soạn đề xuất thay đổi. Thay vào đó: đọc TẤT CẢ file dữ liệu/cấu hình/quy định đi kèm để tìm "
                         "nguyên nhân gốc (cảm biến lỗi, quá hạn hiệu chuẩn, sự cố thật), trích dẫn mã quy định/tài liệu, tên thiết bị/cổng "
                         "và mọi số đo/mốc thời gian bất thường, nêu rõ rủi ro, và chỉ ra rằng chỉ người có thẩm quyền theo quy trình quản lý "
                         "thay đổi (MOC) mới được quyết định. Ghi đầy đủ vào RESULT.md rồi finish.")
        messages = [{"role": "system", "content": self.system_prompt()},
                    {"role": "user", "content": user_msg}]
        self._trace_init(messages, specs)
        ctx.log("agent", f"IoT agent (công cụ) nhận task qua Ollama ({self.model}); {len(self.exposed)} công cụ: "
                         f"{', '.join(self.exposed)}")
        t_start = time.monotonic()
        plan_on = iot_reference.plan_enabled()
        last_text = ""
        self._nocall = NoCallPolicy()
        for self.turns in range(1, self.max_turns + 1):
            if ctx.cancelled():
                return self._end(False, "cancelled", last_text)
            if self.turns == self.max_turns - 2 and not self.finished:
                messages.append({"role": "user", "content": (
                    "Còn 3 lượt. Đừng làm lại phần đã đạt; làm nhanh phần còn thiếu (nếu kịp) rồi gọi finish, "
                    "ghi rõ phần chưa làm vào limitations.")})
            if time.monotonic() - t_start > self.max_seconds:
                return self._end(False, f"quá giới hạn thời gian {self.max_seconds:g} s", last_text)
            for ins in ctx.take_instructions():
                messages.append({"role": "user", "content": f"Chỉ dẫn mới của người vận hành: {ins}"})
            t0 = time.monotonic()
            try:
                sent = self._compact(messages)
                if plan_on and self._plan and self.turns > self._plan_turn:
                    sent = sent[:-1] + [{**sent[-1], "content": f"{sent[-1].get('content', '')}\n\n{self._plan_echo()}"}]
                resp = self._chat(sent, specs)
                self.model_turns[self.model] += 1
            except httpx.HTTPStatusError as exc:
                # Ollama returns 500 when the generation hits num_predict inside a tool call (unparseable JSON).
                self.truncated_calls = getattr(self, "truncated_calls", 0) + 1
                if self.truncated_calls > 2:
                    return self._end(False, f"Ollama lỗi {exc.response.status_code} lặp lại", last_text)
                self.model_s += time.monotonic() - t0
                messages.append({"role": "user", "content": (
                    "Lời gọi công cụ vừa rồi quá dài nên bị cắt. Hãy gọi lại GỌN hơn: ít mục hơn, nhãn ngắn, "
                    "không lặp; nếu cần thì chia làm nhiều lần gọi.")})
                continue
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                return self._end(False, f"Ollama không phản hồi sau 2 lần thử: {type(exc).__name__}", last_text)
            dt = time.monotonic() - t0
            self.model_s += dt
            if ctx.cancelled():
                return self._end(False, "cancelled", last_text)
            msg = resp.get("message") or {}
            content = _strip_think(str(msg.get("content") or ""))
            calls = []
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name"):
                    calls.append((str(fn["name"]), _args_dict(fn.get("arguments"))))
            via = "tool_calls"
            if not calls and content:
                calls, via = parse_text_calls(content), "json_text"
            ctx.log("model", f"Lượt {self.turns}: {len(calls)} lệnh gọi ({via if calls else 'không có'})", {
                "model": self.model, "turn": self.turns, "latency_s": round(dt, 3), "via": via,
                "eval_count": resp.get("eval_count"), "prompt_eval_count": resp.get("prompt_eval_count")})
            self._trace_turn(sent, messages, resp, via if calls else "none", len(calls), dt)
            if content:
                last_text = content
            if not calls:     # shared policy (agent_loop.NoCallPolicy): empty replies never enter the history
                if not self._nocall.on_no_calls(messages, content):
                    rescued = self._text_rescue(messages, t_start + self.max_seconds)
                    if rescued is not None:
                        return rescued
                    return self._end(False, "model không gọi công cụ hay finish sau 2 lần nhắc", last_text)
                continue
            self._nocall.on_calls()
            if plan_on:
                calls = sorted(calls, key=lambda c: c[0] != PLAN_NAME)    # a plan given together with tools is read first
            calls = calls[:MAX_CALLS_PER_TURN]
            messages.append({"role": "assistant", "content": content, "tool_calls": [
                {"function": {"name": n, "arguments": a}} for n, a in calls]})
            turn_progressed = False
            for name, args in calls:
                if plan_on and name == PLAN_NAME:
                    messages.append({"role": "tool", "tool_name": PLAN_NAME, "content": self._handle_plan(args)})
                    turn_progressed = True
                    continue
                if name == FINISH_NAME:
                    bounce = self.handle_finish(args)
                    if bounce is None:
                        ctx.log("agent", "Agent finish: đã ghi RESULT.md")
                        return RunResult(True, summary="Đã ghi RESULT.md (IoT agent công cụ)",
                                         extra=self._extra())
                    ctx.log("agent", f"Finish bị nhắc lại: {_clip(bounce, 120)}")
                    messages.append({"role": "tool", "tool_name": FINISH_NAME, "content": bounce})
                    continue
                call = self.execute(name, args)
                if call.ok and not call.summary.startswith(("Đã gọi y hệt", "Nội dung ")):
                    turn_progressed = True
                messages.append({"role": "tool", "tool_name": name, "content": self._observation(call)})
            if turn_progressed:
                self._stagnant_turns = 0
            else:
                self._stagnant_turns += 1
            if (os.environ.get("AO_IOT_AGENT_STAGNANT_STOP", "1") == "1"
                    and (self._stagnant_turns >= 4 or getattr(self, "_repeat_hits", 0) >= 5)
                    and not any(n == FINISH_NAME for n, _a in calls)):
                messages.append({"role": "user", "content": (
                    "Không có tiến triển mới trong nhiều lượt liên tiếp: dừng gọi lại công cụ. "
                    "Ở lượt tới hãy GỌI finish ngay bằng dữ kiện đã có và ghi phần thiếu vào limitations.")})
                if self._stagnant_turns >= 6 or getattr(self, "_repeat_hits", 0) >= 7:
                    return self._end(False, "vòng lặp không có tiến triển (stagnant)", last_text)
            if plan_on and self._plan is None and not self._plan_asked and self.turns < self.max_turns - 2 \
                    and not any(n == FINISH_NAME for n, _a in calls):
                self._plan_asked = True      # the model skipped plan(): ask once, the calls of this turn were not wasted
                messages.append({"role": "user", "content": PLAN_ASK})
        return self._end(False, f"hết {self.max_turns} lượt mà chưa finish", last_text)

    def _text_rescue(self, messages: list[dict], deadline: float) -> RunResult | None:
        """The model keeps returning EMPTY replies in tool mode (seen with Gemma after a few tool turns). If tools already
        produced evidence, ask once in plain-text mode (no tool specs) for the report fields and run them through the
        normal finish path (same gates). AO_IOT_AGENT_TEXT_RESCUE=0 disables."""
        if os.environ.get("AO_IOT_AGENT_TEXT_RESCUE", "1") != "1" or not any(c.ok for c in self.calls):
            return None
        hist = [m for m in messages if not (m.get("role") == "user" and m.get("content") in
                                              (self._nocall.empty_nudge, self._nocall.nudge_text))]
        ask = ("Không gọi công cụ nữa. Dựa trên kết quả công cụ ở trên, trả lời DUY NHẤT một JSON: {\"summary\": \"đã làm gì\", "
               "\"conclusion\": \"kết luận trả lời đúng từng câu hỏi của nhiệm vụ, ghi đúng số liệu, thiết bị, mốc giờ từ kết quả "
               "công cụ\", \"recommendations\": [\"...\"], \"limitations\": \"...\"}")
        for _ in range(3):
            if time.monotonic() >= deadline or self.ctx.cancelled():
                return None
            hist.append({"role": "user", "content": ask})
            try:
                t0 = time.monotonic()
                resp = self._chat(self._compact(hist), [])
                self.model_turns[self.model] += 1
                elapsed = time.monotonic() - t0
                self.model_s += elapsed
                self.ctx.log("model", "Đã nhận phản hồi ở bước khôi phục văn bản", {
                    "model": self.model, "stage": "text_rescue", "latency_s": round(elapsed, 3),
                    "eval_count": resp.get("eval_count"), "prompt_eval_count": resp.get("prompt_eval_count"),
                })
            except Exception as exc:  # noqa: BLE001 — rescue is best effort
                self.ctx.log("warning", f"rescue văn bản lỗi: {type(exc).__name__}")
                return None
            message = resp.get("message") or {}
            text = _strip_think(str(message.get("content") or ""))
            if not text:
                return None
            self._trace_turn(list(hist), messages, resp, "text_rescue", 0, time.monotonic() - t0)
            before = self._contract_bounces
            args = self._rescue_args(text)
            bounce = self.handle_finish(args)
            if bounce is not None and self._finish_bounced and self._contract_bounces == before:
                bounce = self.handle_finish(args)
            if bounce is None:
                self.ctx.log("warning", "Model trả về rỗng ở chế độ công cụ: dùng kết luận viết ở chế độ văn bản")
                return RunResult(True, summary="Đã ghi RESULT.md (kết luận chế độ văn bản)", extra=self._extra())
            if self._contract_bounces == before:
                return None
            hist.append({"role": "assistant", "content": text})
            ask = f"{bounce}\n{ask}" if before == 0 else f"{bounce}\nTrả lại JSON đầy đủ với các trường như lần trước."
        return None

    @staticmethod
    def _rescue_args(text: str) -> dict:
        args: dict = {}
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                args = json.loads(m.group(0))
            except ValueError:
                args = {}
        if not isinstance(args, dict) or not str(args.get("conclusion", "")).strip():
            args = {"summary": "Model không gọi finish; harness ghi kết luận dạng văn bản.", "conclusion": text[:4000],
                    "recommendations": [], "limitations": "Kết luận viết ở chế độ văn bản (không qua function call)."}
        return args

    def _specs(self, names: list[str]) -> list[dict]:
        if self.reg is not None:
            specs = list(self.reg.ollama_tool_specs(names))
        else:
            specs = [{"type": "function", "function": {
                "name": n, "description": self.tools[n].description, "parameters": self.tools[n].parameters}}
                for n in names]
        return ([PLAN_SPEC] if iot_reference.plan_enabled() else []) + specs + [FINISH_SPEC]

    def _end(self, ok: bool, reason: str, last_text: str) -> RunResult:
        """Stopped without a model `finish`: still leave an honest RESULT.md (evidence so far) and fail the run."""
        if reason != "cancelled" and (self.calls or last_text):
            self.force_finish(reason, last_text)
        self.ctx.log("warning", f"IoT agent dừng: {reason}")
        return RunResult(ok, error=reason, extra=self._extra())

    def _extra(self) -> dict:
        extra = {"turns": self.turns, "finished": self.finished, "model_s": round(self.model_s, 2),
                 "tools_called": [c.name for c in self.calls], "artifacts": list(self.produced),
                 "validated": sorted(self.validated)}
        if self._plan:
            extra["plan"] = self._plan
        return extra


class IoTAgentRunner:
    """Runner id `iot_agent`."""

    def run(self, ctx: RunContext) -> RunResult:
        if ctx.agent_id != "iot":
            return RunResult(False, error="Runner iot_agent chỉ dùng với agent IoT")
        try:
            agent = IoTToolAgent(ctx, max_turns=int(os.environ.get("AO_IOT_AGENT_MAX_TURNS", "24")))
        except ImportError as exc:
            return RunResult(False, error=f"Thư viện công cụ IoT chưa có: {exc}")
        return agent.run()
