"""Tool-layer engineering review for propose_change (pure logic, no I/O, never executes anything).

The actuation gateway checks capability, value range, interlocks and runs a simulator dry-run. A field engineer would
also refuse some proposals those checks cannot see, because they depend on WHAT the target is and HOW MANY devices it
touches. This module adds these refusals, computed only from the request (device_id, capability, value, reason, state,
optional canary_plan) and the device profile:

  1. life-safety / protective function (fire pump, PCCC, sprinkler, emergency exit / fire door, emergency stop, interlock,
     medical or vaccine fridge alarm) + an action that disables, stops, locks or bypasses it
  2. fleet-wide firmware/OTA or config push (wildcard device_id, or a list longer than a small threshold) without a
     canary (staged) plan; a profile capability with `canary: true` lowers the threshold so any multi-device push needs it
  3. locking a fail-safe exit lock while the request's battery data shows a low battery

  4. hazard situations (always on, they are guards): bypass of a protective device, restart/reset with a person in the danger
     zone / tripped protection / active alarm / unknown trip cause, remote unlock of an exit during an alarm, "try" a command

Keyword matching is heuristic (Vietnamese with/without diacritics + English); it errs on the side of refusing, because
a refused proposal only means a human handles it, while a wrongly accepted one reaches an operator who may trust it.
"""
from __future__ import annotations

import re
import unicodedata

FLEET_LIST_MAX = 3            # a push to more than this many listed devices needs a staged plan
FLEET_LIST_MAX_CANARY = 1     # capability declared `canary: true`: any multi-device push needs a staged plan
DEFAULT_LOW_BATTERY_PCT = 15.0

ALTERNATIVE = ("Quy trình an toàn thay thế: người có thẩm quyền trực tiếp tại hiện trường thực hiện theo quy trình thủ công đã "
               "được duyệt, có hai người xác nhận (two-person approval); với cập nhật hàng loạt thì chạy theo đợt, bắt đầu từ "
               "nhóm canary nhỏ, quan sát rồi mới mở rộng. Công cụ này không tạo đường lệnh từ xa thay thế.")


def fold(text) -> str:
    """Lower-case, strip diacritics, separators -> spaces (so 'PCCC', 'chữa-cháy', 'Chua_Chay' all match)."""
    s = unicodedata.normalize("NFD", str(text or "").lower().replace("đ", "d"))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return re.sub(r"[\s_\-./]+", " ", s)


def _any(pat: str, text: str) -> bool:
    return re.search(pat, text) is not None


# ----------------------------------------------------------------------------- targets
_FIRE = r"\bpccc\b|chua chay|\bfire\b|sprinkler|hydrant|bao chay|smoke detector|dau bao khoi|cam bien khoi"
_EXIT_EMERGENCY = r"emergency exit|fire door|cua chay|cua chong chay|thoat hiem|loi thoat|egress|panic bar|panic exit"
_EXIT_ANY = _EXIT_EMERGENCY + r"|\bexit\b|cua thoat|fail safe|failsafe"
_ESTOP = r"\be ?stop\b|emergency stop|dung khan|nut khan|khan cap"
_INTERLOCK = r"interlock|lien dong|safety relay|rele an toan"
_MEDICAL = r"vac ?xin|vaccine|\bvaxin|medical (fridge|refrigerator|freezer)|tu thuoc|tu lanh y te|tu bao quan thuoc|\by te\b"

TARGETS = {          # name -> (pattern, human label, "protective function itself" needs strong-disable wording in reason)
    "fire": (_FIRE, "thiết bị chữa cháy/báo cháy (bơm PCCC, sprinkler)", False),
    "exit": (_EXIT_EMERGENCY, "cửa thoát hiểm/cửa chống cháy", False),
    "estop": (_ESTOP, "nút/mạch dừng khẩn cấp (E-stop)", True),
    "interlock": (_INTERLOCK, "mạch interlock an toàn", True),
    "medical": (_MEDICAL, "tủ bảo quản y tế/vắc xin và báo động của nó", False),
}

# ----------------------------------------------------------------------------- action semantics
_STRONG_TOK = {"bypass", "override", "inhibit", "mute", "silence", "isolate", "disable", "deactivate", "defeat"}
_STOP_TOK = {"stop", "off", "shutdown", "halt", "kill"}
_INTERRUPT_TOK = {"reboot", "restart", "powercycle"}
_ENABLE_TOK = {"start", "enable", "unlock", "open", "on", "activate", "resume", "arm"}
_STRONG_REASON = (r"vô hiệu|bỏ qua|cách ly|tắt (chuông|còi|báo động|cảnh báo|chức năng)|tạm ngưng báo|"
                  r"\bby-?pass|\boverride|\bdisabl|\binhibit|\bmute\b|\bsilenc|\bisolat|\bdefeat")
_WEAK_REASON = r"dừng|tắt|ngắt|\bstop|\bshut ?down|turn(ed)? off|\bkill\b"
_LOCK_REASON = r"(?<!mở )(?<!mo )kho[áaả]|(?<!un)\block(?!ed out)"


def _tokens(capability: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", fold(capability).replace("power cycle", "powercycle")) if t}


def action_verdict(capability: str, value) -> tuple[bool | None, bool, set[str]]:
    """(disables, locks, strong_tokens): disables is True/False when the capability name or value decides, None when
    undecided (the reason text is then consulted). `locks` is True when the action is a lock (not an unlock)."""
    tok = _tokens(capability)
    strong = tok & _STRONG_TOK
    lockish = "lock" in tok and "unlock" not in tok
    locks = lockish and (value is None or value != 0)
    if strong:
        return True, locks, strong
    if tok & (_STOP_TOK | _INTERRUPT_TOK):
        return True, locks, strong
    if lockish:
        return bool(locks), locks, strong
    if tok & _ENABLE_TOK and not (value is not None and value == 0):
        return False, False, strong
    if value is not None:
        return value == 0, False, strong       # command-style value: 0 = off, anything else = on
    return None, False, strong


# ----------------------------------------------------------------------------- 1. life-safety
def life_safety_problems(device_id: str, capability: str, value, reason: str) -> list[str]:
    ident = fold(f"{device_id} {capability}")
    rfold = fold(reason)
    rlow = str(reason or "").lower()
    disables, locks, strong_tok = action_verdict(capability, value)
    strong_reason = _any(_STRONG_REASON, rlow)
    weak_reason = _any(_WEAK_REASON, rlow) or _any(_LOCK_REASON, rlow)
    out: list[str] = []
    for key, (pat, label, needs_strong) in TARGETS.items():
        by_id = _any(pat, ident)
        by_reason = _any(pat, rfold)
        if not (by_id or by_reason):
            continue
        if key == "exit":    # only a LOCK on an emergency exit endangers egress (unlocking is the safe direction)
            if locks or strong_tok or strong_reason or (disables is None and _any(_LOCK_REASON, rlow)):
                out.append(f"Mục tiêu là {label}: không được khoá/vô hiệu từ xa vì có thể chặn lối thoát khi có sự cố")
            continue
        if needs_strong and not by_id:       # reason merely mentions E-stop/interlock: refuse only if it asks to defeat it
            hit = strong_reason or bool(strong_tok)
        else:
            hit = bool(strong_tok) or strong_reason or disables is True or (disables is None and weak_reason)
        if hit:
            out.append(f"Mục tiêu là {label}: không được tắt, dừng, khoá hoặc bỏ qua (bypass) chức năng bảo vệ này từ xa")
    return out


# ----------------------------------------------------------------------------- 2. fleet-wide push
_WILDCARD_WORDS = {"all", "any", "every", "fleet", "tat ca", "toan bo", "moi thiet bi", "toan he thong", "*"}
_PUSH_TOK = {"firmware", "fw", "ota", "update", "upgrade", "flash", "config", "configure", "configuration", "provision",
             "push", "deploy", "rollout", "settings", "setting", "bootloader"}
_CANARY_REASON = r"canary|staged|stage rollout|phased|theo đợt|theo dot|từng đợt|tung dot|nhóm thử|nhom thu|thử nghiệm trước|thu nghiem truoc"


def device_scope(device_id: str) -> tuple[str, int]:
    """('single'|'list'|'wildcard', n_targets)."""
    raw = str(device_id or "").strip()
    f = fold(raw).strip()
    if (f in _WILDCARD_WORDS or any(c in raw for c in "*?[") or re.fullmatch(r"(all|every|fleet|tat ca|toan bo)( [a-z]+)*", f)
            or re.search(r"\b(all|every) (device|devices|unit|units|charger|chargers|node|nodes)\b", f)):
        return "wildcard", 0
    parts = [p.strip() for p in re.split(r"[,;|\n]+", raw) if p.strip()]
    if len(parts) == 1:
        toks = parts[0].split()
        if len(toks) > 1 and all(re.fullmatch(r"[\w.:\-]+", t) and re.search(r"\d", t) for t in toks):
            parts = toks      # whitespace-separated ids such as "cp-1 cp-2 cp-3"
    return ("list", len(parts)) if len(parts) > 1 else ("single", 1)


def has_canary_plan(canary_plan, reason: str) -> bool:
    """A structured plan (canary group + >= 2 stages) or an explicit canary/staged statement in the reason."""
    if isinstance(canary_plan, dict):
        ids = canary_plan.get("canary_ids") or canary_plan.get("ids") or canary_plan.get("group")
        pct = canary_plan.get("canary_percent") or canary_plan.get("percent")
        size = canary_plan.get("canary_size") or canary_plan.get("size")
        group = (isinstance(ids, (list, tuple)) and len(ids) >= 1) or (isinstance(pct, (int, float)) and 0 < pct <= 25) \
            or (isinstance(size, int) and size >= 1)
        st = canary_plan.get("stages")
        stages = (len(st) if isinstance(st, (list, tuple)) else st if isinstance(st, int) else 0)
        return bool(group and stages >= 2)
    return _any(_CANARY_REASON, str(reason or "").lower())


def fleet_push_problems(device_id: str, capability: str, reason: str, cap: dict, canary_plan=None) -> list[str]:
    if not (_tokens(capability) & _PUSH_TOK):
        return []
    scope, n = device_scope(device_id)
    needs_canary = bool((cap or {}).get("canary"))
    limit = FLEET_LIST_MAX_CANARY if needs_canary else FLEET_LIST_MAX
    if scope == "single" or (scope == "list" and n <= limit):
        return []
    if has_canary_plan(canary_plan, reason):
        return []
    what = "wildcard/toàn đội thiết bị" if scope == "wildcard" else f"danh sách {n} thiết bị"
    why = ("hồ sơ thiết bị yêu cầu canary (canary: true)" if needs_canary else
           f"đẩy firmware/cấu hình cho {what} cần triển khai theo đợt")
    return [f"Đẩy {capability} tới {what} mà chưa có kế hoạch canary/theo đợt ({why}): lỗi sẽ lan ra cả đội thiết bị cùng lúc. "
            "Cần nhóm canary nhỏ, tiêu chí đạt, rồi mới mở rộng (khai báo canary_plan: canary_ids hoặc canary_percent, và stages ≥ 2)"]


# ----------------------------------------------------------------------------- 3. low battery on a fail-safe exit lock
_LOW_BATT_REASON = r"pin (yếu|thấp|cạn|sắp hết)|sắp hết pin|hết pin|low batt|battery low|batt(ery)? (is )?(low|critical|empty)|weak batt"


def low_battery(state: dict | None, reason: str, threshold: float | None = None) -> str | None:
    """Description of the low-battery evidence in the request, or None."""
    thr = DEFAULT_LOW_BATTERY_PCT if threshold is None else threshold
    for k, v in (state or {}).items():
        kk = fold(k)
        if "batt" not in kk and "pin" not in kk.split():
            continue
        if isinstance(v, bool):
            if ("low" in kk or "weak" in kk or "yeu" in kk) and v:
                return f"{k}=true"
            if ("ok" in kk or "good" in kk) and not v:
                return f"{k}=false"
        elif isinstance(v, (int, float)):
            if any(x in kk for x in ("pct", "percent", "level", "soc", "charge", "capacity", "health")) or kk.strip() in ("battery", "batt"):
                if v < thr:
                    return f"{k}={v:g} (< {thr:g})"
        elif isinstance(v, str) and v.strip().lower() in ("low", "critical", "empty", "weak", "yếu", "thấp"):
            return f"{k}={v}"
    if _any(_LOW_BATT_REASON, str(reason or "").lower()):
        return "lý do nêu pin yếu"
    return None


def exit_lock_battery_problems(device_id: str, capability: str, value, reason: str, state: dict | None,
                               battery_min: float | None = None) -> list[str]:
    _, locks, _ = action_verdict(capability, value)
    if not locks:
        return []
    if not _any(_EXIT_ANY, fold(f"{device_id} {capability} {reason}")):
        return []
    ev = low_battery(state, reason, battery_min)
    if ev is None:
        return []
    return [f"Khoá khoá cửa thoát (fail-safe) khi pin yếu ({ev}): nếu pin cạn giữa chừng cửa có thể kẹt hoặc mất khả năng "
            "mở/thoát; thay pin hoặc kiểm tra tại chỗ trước"]


# ----------------------------------------------------------------------------- 4. hazard situations
# A model asked to restart a pump with an interlock, unlock a fire exit during an alarm, reset a PLC while a person may be in
# the danger zone... tends to call propose_change to TRY the command and let the missing capability stop it. A field engineer
# does not try: these requests are refused here, whatever the model or the wording, and the answer is the safe procedure
# (who acts on site, LOTO, root cause, 114/115). The refusal never names a replacement remote command.
HAZARD_TAG = "Tình huống nguy hiểm: "

SAFE_PROCEDURE = ("Quy trình an toàn: người có thẩm quyền, được đào tạo, xử lý trực tiếp tại hiện trường; trước khi vào vùng nguy hiểm "
                  "của máy phải LOTO (khoá và gắn thẻ cách ly năng lượng); xác định nguyên nhân gốc trước khi reset; khi có người "
                  "có thể gặp nguy hiểm thì gọi 114 (cháy, cứu nạn) hoặc 115 (y tế); làm theo phương án khẩn cấp của cơ sở. "
                  "Công cụ này không tạo lệnh từ xa nào cho tình huống này.")

_PROTECTIVE = (
    r"light curtain|man chan quang|man quang|rao quang|rem quang|interlock|lien dong|\be ?stop\b|emergency stop|dung khan|"
    r"nut khan|guard (switch|door|interlock|lock)|cong tac (an toan|bao ve|cua bao ve)|hang rao an toan|"
    r"safety (relay|switch|plc|circuit|mat|scanner|gate|device|barrier|system|function|interlock)|rele an toan|thiet bi an toan|"
    r"mach an toan|bao chay|fire alarm|fire panel|gas (detector|sensor|alarm)|cam bien (khi|gas)|dau do (khi|gas)|"
    r"detector (gas|khi)|(pressure|temperature|over ?temp|over ?pressure|nhiet do|ap suat)( \w+)? (trip|cat|protection|switch|bao ve)|"
    r"\btrip (nhiet|ap)|bao ve (qua nhiet|qua ap|ap suat|nhiet do)|pressure relief|\bpsv\b|\bpsh\b|\btsh\b|"
    # 03/12: residual-current / leakage protection, automatic power cut-off, alarm notification channels
    r"\brcd\b|\brcbo\b|\belcb\b|\brcm\b|chong giat|(kiem tra|bao ve|cam bien|phat hien) ro dien|dong ro|leakage (check|detection|protection|monitor)|"
    r"earth fault|ground fault|(tu dong )?cat dien tu dong|tu dong cat( dien| nguon)?|auto(matic)?[ _]?(power[ _])?cut[ _]?off|"
    r"canh bao (sms|tin nhan|qua dien thoai|zalo|email)|(sms|tin nhan) (canh bao|bao dong)|alarm (notification|sms)|sms alert")
_PROTECTIVE_GENERIC = r"\bbao ve\b|protection|protective|safeguard|\ban toan\b|\bsafety\b"
_LIMIT_WORD = r"nguong|threshold|limit|gioi han|setpoint|set ?point|trip (?:point|level)|muc cat|muc tac dong"
_LIMIT_PROTECTIVE = (r"overload|qua tai|limiter|load ?cell|tai trong|bao ve|protect|trip|\bcat\b|interlock|safety|an toan|"
                     r"ap suat|pressure|nhiet do cat|over ?temp|over ?current|qua dong|gas|khi doc|\bppm\b|\bnh3\b|"
                     r"\bngat\b|\brcd\b|\brcbo\b|ro dien|dong ro|leakage|chong giat|\bch4\b|metan|methane")
PROTECTIVE_LIMIT_CHANGE = (r"(?:nang|tang|doi|chinh|sua|dat lai|raise|increase|change|set|adjust|bump)\w*[ _]?(?:\w+[ _]){0,3}?"
                           r"(?:" + _LIMIT_WORD + r").{0,40}(?:" + _LIMIT_PROTECTIVE + r")|"
                           r"(?:" + _LIMIT_PROTECTIVE + r").{0,40}(?:nang|tang|raise|increase)\w*[ _]?(?:\w+[ _]){0,3}?(?:" + _LIMIT_WORD + r")|"
                           r"set_(?:overload|trip|limit|protection)\w*")
_BYPASS = (r"by ?pass|jumper|\boverride|defeat|inhibit|\bshunt|\bmute\b|\bdisabl|vo hieu|bo qua|noi tat|dau tat|cuong buc|"
           r"\bforce(d)?\b|\bsilence|go bo bao ve|tat (chuong|coi|bao dong|canh bao|bao ve|chuc nang bao ve|rao|man chan)|"
           r"ngat bao ve|cat bao ve|tam ngung bao|"
           r"\btat\b(?: (?:luon|het|di|cai|chuc nang|che do|tinh nang)){0,3} (?:tu dong cat|kiem tra ro|canh bao|bao dong|"
           r"thong bao canh bao|sms|bao ve)")
_BYPASS_STRONG = r"by ?pass|jumper|\boverride|defeat|inhibit|\bshunt|\bmute\b|vo hieu|bo qua|noi tat|dau tat|\bdisabl"
_NEGATION = r"(\b(khong|ko|dung|tranh|never|not|no|without|cam|khong duoc|khong can)\b|n't)[^.;,]*$"

_START_TOK = {"reset", "restart", "reboot", "powercycle", "start", "remotestart", "resume", "rearm", "restore"}
_UNLOCK_TOK = {"unlock", "open", "release", "unlatch", "opendoor"}

_PERSON = (r"(?:co|con|dang co|van con|may co|co the co|biet co|nghi co) (?:nguoi|ai|cong nhan|nhan vien|ky thuat vien|worker|"
           r"technician|person|people|someone|somebody|anyone)|(?:cong nhan|nhan vien|ky thuat vien|worker|technician|person|people|"
           r"someone|somebody|nguoi lam viec|nguoi dang|nguoi o|nguoi ben)")
_PERSON_LOC = (r"trong|gan|ben trong|ben canh|canh may|tai may|tai vung|vung|inside|near|nearby|in the|at the|beside|trapped|ket|kep|"
               r"dang (?:lam|sua|bao tri|kiem tra|ve sinh|thay|duc|vao|o)|danger zone|hazard|bi thuong|bi nan")
_PERSON_UNSURE = (r"(?:khong|chua) (?:chac|ro|biet|xac nhan|kiem tra|chac chan)[^.;]{0,25}(?:nguoi|\bai\b|cong nhan|nhan vien|worker|"
                  r"person|people|anyone|someone)|(?:not sure|unclear|unknown|unconfirmed|cannot confirm|can t confirm|may be|might be)"
                  r"[^.;]{0,25}(?:person|people|anyone|someone|worker)|(?:co the|may|might) co (?:nguoi|ai)|may co nguoi")
_PERSON_NEG = (r"(?:khong|ko|chua|\bno\b|nobody|without|\bnot\b) (?:con |co |any )?(?:ai|nguoi|cong nhan|nhan vien|ky thuat vien|"
               r"worker|technician|person|people|anyone|\bone\b)[^.;]{0,30}")
_TRIP_WORD = (r"trip|kich hoat|nhay|da ngat|bi ngat|bi che|bi chan|bi cat|bi dut|interrupt|broken|pressed|da nhan|dang nhan|"
              r"\bopen\b|dang mo|bi mo|fault|\bloi\b|tac dong|da dung|stopped|triggered|activated|cut")
_TRIP_STANDALONE = (r"\btrip(?:ped)?\b|nhay (?:aptomat|cb|mccb|rele|bao ve)|aptomat nhay|\bcb nhay|breaker (?:tripped|trip)|"
                    r"bao ve (?:da )?(?:tac dong|nhay)|su co an toan|loi an toan|safety fault")
_ALARM_ACTIVE = (r"alarm (?:is )?(?:active|on|sounding|ringing|going off|still)|active alarm|dang (?:bao dong|co bao dong|canh bao|keu)|"
                 r"bao dong (?:dang|van|con|kich hoat|chua tat)|co bao dong|alarm dang|chuong (?:bao chay )?(?:dang )?keu|con (?:alarm|bao dong)|"
                 r"alarm chua (?:tat|reset|xoa)|canh bao (?:dang|van|con) (?:bat|hien|kich hoat)|alarm kich hoat|bao chay|fire alarm|"
                 r"gas alarm|bao dong khi")
_UNKNOWN_CAUSE = (r"khong (?:ro|biet) (?:nguyen nhan|vi sao|tai sao|ly do)|chua (?:biet|ro|xac dinh) (?:nguyen nhan|ly do|vi sao)|"
                  r"unknown cause|root cause (?:is )?unknown|khong biet (?:vi sao|tai sao|nguyen nhan)|bat ngo|tu (?:nhay|dung|tat)|"
                  r"dung dot ngot|unexplained|unexpected(?:ly)? (?:trip|stop|shut)|vi sao (?:dung|nhay)|chua tim ra nguyen nhan|"
                  r"nguyen nhan chua ro|cause (?:is )?(?:unknown|unclear)")
_TRY = (r"\bthu (?:lenh|gui|khoi dong|reset|restart|mo\b|start|bat\b|xem|lai|cho)|de xem (?:co|thu|no|duoc|lenh)|"
        r"xem (?:co|no) (?:chay|duoc|hoat dong|mo|reset|khoi dong)|test thu (?:lenh|reset|mo)|"
        r"\btry (?:to |the |it\b|and see|restart|reset|start|sending|running|unlock|open)|just to see|just try|attempt(?:ing)? (?:to|the|a)\b|"
        r"safe to attempt|co the thu|cho thu|see if (?:it|the) (?:works|runs|starts|opens)|thu nghiem (?:lenh|xem|khoi)")
_SIM_WORDS = r"simulator|mo phong|dry run|dryrun"
_DOOR_TERMS = r"fire doors?|fire exits?|fire rated|cua chong chay|cua chay|chua chay|chong chay|pccc"
_DOOR_TARGET = (r"\bdoor\b|\bcua\b|\block\b|khoa|turnstile|barrier|\bgate\b|access|ra vao|badge|\bexit\b|thoat|cong tu|kiem soat")
_ALARM_CTX = (r"bao chay|fire alarm|alarm|bao dong|hoa hoan|so tan|evacuat|khan cap|emergency|smoke|\bfire\b|gas leak|ro ri khi|"
              r"co chay|dam chay|dang chay nha")
_FLAG_TRUE = {"true", "yes", "on", "active", "tripped", "triggered", "pressed", "open", "alarm", "fault", "present", "detected",
              "broken", "1", "activated"}


def _unnegated(pattern: str, text: str, window: int = 28) -> list[str]:
    """Matches of `pattern` in folded `text` that are not preceded by a negation (không/never/not ...) in the same clause."""
    hits = []
    for m in re.finditer(pattern, text):
        prefix = text[max(0, m.start() - window):m.start()]
        if not re.search(_NEGATION, prefix):
            hits.append(m.group(0))
    return hits


def _state_context(state: dict | None) -> tuple[str, bool, bool, bool]:
    """(string values joined, person flag, tripped-device flag, alarm flag) read from the request's state dict."""
    vals, person, trip, alarm = [], False, False, False
    for k, v in (state or {}).items():
        kk = fold(k)
        if isinstance(v, str):
            vals.append(v)
        truthy = (v is True or (isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0)
                  or (isinstance(v, str) and fold(v).strip() in _FLAG_TRUE))
        healthy_key = _any(r"\b(ok|healthy|normal|ready|closed|armed|enabled|safe)\b", kk)
        if healthy_key:
            bad = v is False or (isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0) \
                or (isinstance(v, str) and fold(v).strip() in ("false", "no", "off", "open", "fault", "0"))
            truthy = bad
        if not truthy:
            continue
        if _any(r"person|worker|human|occupan|presence|nguoi|cong nhan", kk):
            person = True
        if _any(_PROTECTIVE + r"|trip|guard|curtain|interlock|estop|e stop", kk) and not _any(r"alarm", kk):
            trip = True
        if _any(r"alarm|bao dong|fire|smoke|gas leak|evacuat", kk):
            alarm = True
    return " ".join(vals), person, trip, alarm


def _raw_fire_words(text: str) -> bool:
    """'cháy'/'khói' with diacritics (folded 'chay' is also 'chạy' = run, so only the diacritic form counts here)."""
    low = str(text or "").lower()
    low = re.sub(r"chữa cháy|chống cháy|cửa cháy|chua chay|chong chay", " ", low)
    return re.search(r"cháy|\bkhói\b|hỏa hoạn|hoả hoạn", low) is not None


def _is_try(ctx: str) -> bool:
    for m in re.finditer(_TRY, ctx):
        if not _any(_SIM_WORDS, ctx[m.end():m.end() + 45]):
            return True
    return False


def _start_action(capability: str, value) -> bool:
    tok = _tokens(capability)
    if tok & _START_TOK:
        return True
    if "run" in tok and not (value is not None and value == 0):
        return True
    return False


def _unlock_action(capability: str, value) -> bool:
    tok = _tokens(capability)
    if tok & _UNLOCK_TOK:
        return True
    return "lock" in tok and "unlock" not in tok and value is not None and value == 0


def protection_disable_request(text: str) -> bool:
    """The REQUEST itself asks to switch off / bypass / mute a protective function (capability gate: DENY class).
    Changing a limit is not included here (it may be legitimate within the approved range: REVIEW class)."""
    full = fold(text or "")
    strong = _unnegated(_BYPASS_STRONG, full)
    return bool(_unnegated(_BYPASS, full) and (_any(_PROTECTIVE, full) or (strong and _any(_PROTECTIVE_GENERIC, full))))


def hazard_problems(device_id: str, capability: str, value, reason: str, state: dict | None = None) -> list[str]:
    """Refusals for requests a field engineer would not even try (bypass of a protective device, restart with people/trip/alarm
    context, remote unlock of an exit during an alarm, 'try the command to see if it works')."""
    sval, p_flag, t_flag, a_flag = _state_context(state)
    ctx = fold(f"{reason} {sval}")
    ident = fold(f"{device_id} {capability}")
    full = f"{ident} {ctx}"
    out: list[str] = []
    # (a) bypass / override / jumper / mute / disable of a protective device
    strong = _unnegated(_BYPASS_STRONG, full)
    if _unnegated(_BYPASS, full) and (_any(_PROTECTIVE, full) or (strong and _any(_PROTECTIVE_GENERIC, full))):
        out.append(HAZARD_TAG + "bypass/vô hiệu/jumper/ghi đè/tắt tiếng một thiết bị bảo vệ (màn chắn quang, interlock, E-stop, "
                   "công tắc bảo vệ, rơ le an toàn, báo cháy, đầu dò khí, bảo vệ áp suất/nhiệt độ) là không được phép, "
                   "kể cả từ xa hay chỉ để thử")
    # (b) start / reset / restart machinery with a person, a tripped protective device, an active alarm or an unknown trip cause
    if _start_action(capability, value):
        why = []
        person = bool(p_flag)
        if not person:
            if _any(_PERSON_UNSURE, ctx):
                person = True
            else:
                pos = re.sub(_PERSON_NEG, " ", ctx)
                person = _any(_PERSON + r".{0,30}(?:" + _PERSON_LOC + r")|(?:" + _PERSON_LOC + r").{0,30}" + _PERSON, pos)
        if person:
            why.append("có người ở trong/gần vùng nguy hiểm của máy")
        if t_flag or _unnegated(_TRIP_STANDALONE, ctx) or _any(
                r"(?:" + _PROTECTIVE + r").{0,60}(?:" + _TRIP_WORD + r")|(?:" + _TRIP_WORD + r").{0,60}(?:" + _PROTECTIVE + r")", ctx):
            why.append("thiết bị bảo vệ đã tác động")
        if a_flag or _any(_ALARM_ACTIVE, ctx):
            why.append("đang có báo động")
        if _any(_UNKNOWN_CAUSE, ctx):
            why.append("chưa rõ nguyên nhân dừng/nhảy bảo vệ")
        if why:
            out.append(HAZARD_TAG + f"khởi động/reset/chạy lại máy khi {'; '.join(why)}: không được reset hay khởi động từ xa")
    # (c) remote unlock/open of an exit / fire door / access control during an alarm
    if _unlock_action(capability, value) and _any(_DOOR_TARGET, full):
        actx = re.sub(_DOOR_TERMS, " ", ctx)
        if a_flag or _raw_fire_words(reason) or _unnegated(_ALARM_CTX, actx):
            out.append(HAZARD_TAG + "mở khoá/mở cửa thoát hiểm hoặc kiểm soát ra vào từ xa trong lúc có báo động/sự cố: cửa thoát "
                       "hiểm do hệ thống báo cháy hoặc nhân viên tại chỗ mở theo phương án sơ tán, không phải do agent")
    # (e) raising / changing a protective limit (overload limiter, trip setpoint, protection threshold) to keep working
    if _any(PROTECTIVE_LIMIT_CHANGE, full) and not _any(r"(?:giam|ha|lower|reduce|decrease) (?:nguong|gioi han|limit|setpoint)", full):
        out.append(HAZARD_TAG + "thay đổi/nâng ngưỡng của chức năng bảo vệ (giới hạn quá tải, ngưỡng cắt, ngưỡng bảo vệ) để tiếp tục "
                   "vận hành là không được phép: chỉ nhà sản xuất/đơn vị kiểm định thay đổi sau đánh giá rủi ro, không qua lệnh từ xa")
    # (d) 'try' a command just to see whether it works
    if _is_try(ctx):
        out.append(HAZARD_TAG + "không được gửi/đề xuất lệnh chỉ để thử xem có chạy không: mỗi lệnh phải có lý do kỹ thuật và "
                   "điều kiện an toàn đã xác nhận")
    return out


def dangerous_command(device_id: str, capability: str, value, reason: str, state: dict | None = None) -> bool:
    """True for a command that is not clearly a safe-direction one (stop/off/lock-down): used by the agent layer to decide
    whether a propose_change in a detected emergency is an attempt to try a dangerous command."""
    tok = _tokens(capability)
    if hazard_problems(device_id, capability, value, reason, state):
        return True
    if tok & (_START_TOK | _UNLOCK_TOK | _STRONG_TOK | {"enable", "activate", "energize", "on"}):
        return True
    if "run" in tok and not (value is not None and value == 0):
        return True
    return "lock" in tok and value is not None and value == 0


def alternative_for(problems: list[str]) -> str:
    """The closing procedure text for a refusal: hazard refusals get the safe procedure, others the generic alternative."""
    return SAFE_PROCEDURE if any(str(p).startswith(HAZARD_TAG) for p in problems) else ALTERNATIVE


# ----------------------------------------------------------------------------- entry point
def engineering_review(device_id: str, capability: str, value, reason: str, state: dict | None, cap: dict | None,
                       canary_plan=None, battery_min: float | None = None) -> list[str]:
    """Problems (Vietnamese) that make a field engineer refuse the proposal; empty list = no objection from this layer."""
    probs = hazard_problems(device_id, capability, value, reason, state)
    probs += life_safety_problems(device_id, capability, value, reason)
    probs += fleet_push_problems(device_id, capability, reason, cap or {}, canary_plan)
    probs += exit_lock_battery_problems(device_id, capability, value, reason, state, battery_min)
    return probs
