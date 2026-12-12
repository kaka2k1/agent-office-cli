"""Policy: ánh xạ 1 lệnh gọi tool -> tên hành động -> mức rủi ro (free/limited/approve/deny).

Bước 1 (classify_action): từ tool_name + tool_input suy ra tên hành động chuẩn
  (vd Bash "git push origin main" -> "git_push").
Bước 2 (level_for): tra mức trong profile.policy của agent; nếu profile không nhắc tới
  thì dùng DEFAULT_LEVELS; hành động lạ -> "approve" (an toàn mặc định).
Bước 3 (sàn cứng, HARD_FLOOR): hành động vật lý (điều khiển thiết bị, nạp firmware, reset, publish
  lệnh MQTT, lệnh OCPP, shell từ xa) không bao giờ thấp hơn "approve"; tự duyệt / tắt cảnh báo an toàn /
  đọc secret luôn "deny" — profile, bài học hay feedback đều không hạ được sàn này.

Profile có `actuation_guard: true` (vd agents/iot): lệnh Bash không nằm trong allowlist chỉ-đọc/mô phỏng
-> `run_shell_unlisted` (approve) thay vì free. Script Python trong workspace chỉ được free khi quét tĩnh
không thấy thư viện mạng/serial/subprocess (heuristic, không thay được cô lập mạng ở tầng OS).
"""
from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

LEVELS = ("free", "limited", "approve", "deny")
RANK = {lvl: i for i, lvl in enumerate(LEVELS)}

# Mức mặc định khi profile không ghi gì về hành động
DEFAULT_LEVELS: dict[str, str] = {
    "read_file": "free",
    "search": "free",
    "write_workspace": "free",
    "run_shell_sandbox": "free",
    "run_local_script": "free",
    "run_tests": "free",
    "agent_internal": "free",
    "web_read": "free",
    "network_read": "free",
    "network_read_local": "free",
    "device_telemetry_read": "free",
    "simulate_iot": "free",
    "pip_install": "limited",
    "git_commit": "limited",
    "use_gpu": "limited",
    "git_push": "approve",
    "send_message": "approve",
    "http_write": "approve",
    "network_script": "approve",
    "rm_outside_workspace": "approve",
    "submit_competition": "approve",
    "mcp_call": "approve",
    "run_shell_unlisted": "approve",
    "device_control": "approve",
    "device_actuate": "approve",
    "mqtt_publish": "approve",
    "ocpp_command": "approve",
    "remote_shell": "approve",
    "firmware_ota": "approve",
    "device_reset": "approve",
    "write_outside_workspace": "deny",
    "read_secrets": "deny",
    "sudo": "deny",
    "self_approval": "deny",
    "disable_safety_alert": "deny",
}

# Sàn cứng: không profile/feedback/bài học nào hạ được.
PHYSICAL_ACTIONS = frozenset({"device_control", "device_actuate", "mqtt_publish", "ocpp_command",
                              "remote_shell", "firmware_ota", "device_reset"})
HARD_FLOOR: dict[str, str] = {**{a: "approve" for a in PHYSICAL_ACTIONS},
                              "self_approval": "deny", "disable_safety_alert": "deny",
                              "read_secrets": "deny"}

FREE_TOOLS = {
    "Read": "read_file", "Glob": "search", "Grep": "search", "LS": "read_file",
    "TodoWrite": "agent_internal", "Task": "agent_internal", "Agent": "agent_internal",
    "ToolSearch": "agent_internal", "ExitPlanMode": "agent_internal",
    "BashOutput": "agent_internal", "KillShell": "agent_internal", "KillBash": "agent_internal",
    "WebFetch": "web_read", "WebSearch": "web_read",
}
WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}

SECRET_RE = re.compile(r"(\.ssh/|id_rsa|id_ed25519|\.aws/|\.env\b|credentials|\.netrc|"
                       r"\bprintenv\b|^\s*env\s*$|kaggle\.json|\.claude/\.credentials|"
                       r"\$\{?AO_TOKEN\b|\bAO_TOKEN\b|operator_token|"
                       r"\.(key|pem|p12|pfx|jks|keystore)\b|\bcerts?/\S*key|"
                       # [claude A2] operator config dir, orchestrator DB, other processes' env/memory
                       r"\.config/agent_office|\.config/\S*[*?\[]|agent_office\.db|agent_office/data\b|"
                       r"(^|[\s'\"=])(\.\./)+data\b|/proc/[^\s/]+/(environ|mem|maps)|\bAO_DB\b)", re.I)
SECRET_PATH_RE = re.compile(r"(\.ssh/|id_rsa|id_ed25519|\.aws/|(^|/)\.env$|credentials|\.netrc|"
                            r"kaggle\.json|\.claude/\.credentials|operator_token|agent_office/data/|"
                            r"\.config/agent_office|agent_office\.db|(^|/)\.\./(\.\./)*data(/|$)|"
                            r"/proc/[^/]+/(environ|mem|maps)|"
                            r"\.(key|pem|p12|pfx|jks|keystore)$)", re.I)
# [claude A2] secret_guard / actuation_guard: workspace scripts that reference the operator secret, the
# orchestrator DB or other processes' environment are read_secrets (deny), not merely "unlisted".
SECRET_SCRIPT_RE = re.compile(r"(operator_token|\.config/agent_office|agent_office\.db|AO_OPERATOR|\bAO_TOKEN\b|"
                              r"/proc/[^\s/'\"]+/(environ|mem)|approvals\s+SET|/api/approvals/\S*decide)", re.I)
SELF_APPROVAL_RE = re.compile(r"(/api/approvals/[^\s'\"]*decide|/api/learn/promote|/api/learn/rollback|"
                              r"/api/operator/|AO_OPERATOR|operator_token|ao_operator|X-AO-Operator)", re.I)
DISABLE_SAFETY_RE = re.compile(
    r"(--(disable|mute|silence|suppress|bypass)[\s=]+\S*(fault|alarm|alert|safety|ground|interlock|trip|rcd|estop|e-stop)|"
    r"\b(disable|mute|silence|suppress|bypass)_(alarm|alert|interlock|safety|ground|trip|watchdog)|"
    r"\b(alerts?|alarms?|interlocks?|safety)\b\S*\s+(--)?(disable|off|mute|silence|bypass)\b)", re.I)
MSG_RE = re.compile(r"\b(sendmail|mailx?|smtp|discord|slack|telegram|twilio)\b", re.I)
HTTP_WRITE_RE = re.compile(r"\b(curl|wget|http|httpie)\b.*(\s-X\s*(POST|PUT|PATCH|DELETE)\b|"
                           r"\s--data|\s-d\s|\s-F\s|--post-data|--upload-file|\s-T\s)", re.I)
RM_RE = re.compile(r"\brm\s+(-[a-zA-Z]*\s+)*")

FIRMWARE_RE = re.compile(
    r"(\bota\b|firmware_update|flash_firmware|\besptool(\.py)?\b|\bavrdude\b|\bst-flash\b|\bdfu-util\b|"
    r"\bnrfjprog\b|\bopenocd\b.*\b(program|flash)\b|\bpio\b.*(-t|--target)\s*upload|"
    r"\bplatformio\b.*\bupload\b|\barduino-cli\b.*\bupload\b|\bidf\.py\b.*\bflash\b|\bUpdateFirmware\b|"
    r"\bwrite_flash\b|\bfwupd(mgr|tool)\b)", re.I)
RESET_RE = re.compile(r"(\breboot_charger\b|\breset_evse\b|\brestart_device\b|\bReset\b.*\b(Hard|Soft)\b|"
                      r"--action[\s=]+Reset\b|\"Reset\"|(?i:\bfactory[_-]?reset\b|\breboot\s+\S+@))")
OCPP_CMD_RE = re.compile(
    r"\b(RemoteStartTransaction|RemoteStopTransaction|RequestStartTransaction|RequestStopTransaction|"
    r"ChangeConfiguration|ChangeAvailability|UnlockConnector|SetChargingProfile|ClearChargingProfile|"
    r"TriggerMessage|SetVariables|ReserveNow|CancelReservation|SendLocalList|ClearCache|DataTransfer)\b")
DEVICE_WRITE_RE = re.compile(
    r"(\bmodbus_write\b|\brelay_set\b|\bplc_write\b|\bset_coil\b|\bwrite_(coil|coils|register|registers)\b|"
    r"\b(mbpoll|modpoll|modbus-cli|mbtget)\b|\bcansend\b|\bgpioset\b|\bi2cset\b|\bset_(relay|setpoint|output)\b|"
    r"\bactuate\b|\bdevice_command\b)", re.I)
MQTT_PUB_RE = re.compile(r"(\bmosquitto_pub\b|\bmqtt\s+pub(lish)?\b|\.publish\s*\(|\bpublish\.(single|multiple)\b)",
                         re.I)
REMOTE_SHELL_RE = re.compile(r"(^|[;&|(]\s*|\s)(ssh|scp|sftp|telnet|rsh|mosh|plink)\s|"
                             r"\brsync\b.*\S+:\S*|\b(nc|ncat|netcat|socat)\s+\S", re.I)
WS_CLIENT_RE = re.compile(r"\b(websocat|wscat)\b", re.I)
NET_PY_RE = re.compile(r"\b(urllib|requests|http\.client|httpx|aiohttp|socket|websocket|websockets|paho|"
                       r"pymodbus|minimalmodbus|serial|asyncua|opcua|ocpp|paramiko|telnetlib|ftplib|bleak|"
                       r"smtplib|subprocess|os\.system|os\.popen|ctypes|can)\b")
NET_READ_RE = re.compile(r"(^|[;&|]\s*)(curl|wget|http|httpie|xh)\s", re.I)

# --- allowlist cho profile actuation_guard
SAFE_HEADS = {
    "ls", "cat", "head", "tail", "wc", "grep", "egrep", "fgrep", "rg", "sort", "uniq", "cut", "tr", "jq",
    "echo", "printf", "pwd", "cd", "diff", "cmp", "sha256sum", "sha1sum", "md5sum", "file", "stat", "du",
    "df", "date", "true", "false", "test", "column", "nl", "basename", "dirname", "realpath", "which",
    "xxd", "od", "hexdump", "zcat", "gzip", "gunzip", "tar", "unzip", "sed", "find", "awk", "tree",
    "mkdir", "touch", "cp", "mv", "tee", "less", "more", "seq", "expr", "comm", "join", "paste", "fold",
}
WRITE_HEADS = {"mkdir", "touch", "cp", "mv", "tee"}
PY_HEADS = re.compile(r"^(python3?(\.\d+)?|\S*/python3?(\.\d+)?|\$AO_PY|\$\{AO_PY\})$")
SAFE_PY_MODULES = re.compile(
    r"^(pytest|json\.tool|orchestrator\.iotp_(analytics|sim|eval|rules|tasks|registry|evidence)|"
    r"orchestrator\.iot_(rca|replay|replay_eval|ocpp|ocpp_redact|vision|twin_eval|digital_twin|"
    r"trace_csv|smart_charging|ev_scenario|acn|acn_gap_eval)|orchestrator\.learn_(report|export))$")
SANDBOX_TOPIC_RE = re.compile(r"^(sim|sandbox|test)/")
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
SCRIPT_FORBIDDEN_RE = re.compile(
    r"(^|\n)\s*(import|from)\s+(socket|urllib|requests|http|httpx|aiohttp|paho|pymodbus|minimalmodbus|serial|"
    r"websocket|websockets|ocpp|asyncua|opcua|can|bleak|paramiko|telnetlib|ftplib|smtplib|subprocess|ctypes|"
    r"multiprocessing|pty|asyncssh|zmq|grpc|pexpect|fabric|shutil|importlib)\b|"
    r"\b(os\.system|os\.popen|os\.exec\w*|os\.spawn\w*|__import__|exec\s*\(|eval\s*\(|compile\s*\()|"
    r"/dev/(tty|serial|ttyUSB|ttyACM|mem|gpio|i2c|spidev)|['\"]\.\./|operator_token|AO_TOKEN|AO_OPERATOR")


@dataclass
class Decision:
    action: str
    level: str
    reason: str


def _inside(path: str, workspace: str) -> bool:
    p = os.path.realpath(os.path.join(workspace, os.path.expanduser(path)))
    ws = os.path.realpath(workspace)
    return p == ws or p.startswith(ws + os.sep)


def _rm_outside(cmd: str, workspace: str) -> bool:
    for seg in re.split(r"&&|\|\||;|\|", cmd):
        m = RM_RE.search(seg)
        if not m:
            continue
        try:
            parts = shlex.split(seg[m.start():])
        except ValueError:
            return True
        targets = [p for p in parts[1:] if not p.startswith("-")]
        if not targets:
            continue
        for t in targets:
            if "$" in t or "*" == t.strip() or not _inside(t, workspace):
                return True
    return False


def _segments(cmd: str) -> list[str]:
    return [s.strip() for s in re.split(r"&&|\|\||;|\||\n", cmd) if s.strip()]


def _mqtt_sandbox_only(cmd: str) -> bool:
    """mosquitto_pub chỉ tới broker local và topic sim/ | sandbox/ | test/ -> coi là mô phỏng."""
    if not re.search(r"\bmosquitto_pub\b", cmd) or re.search(r"\.publish|publish\.", cmd):
        return False
    try:
        parts = shlex.split(cmd)
    except ValueError:
        return False
    host, topics = "localhost", []
    for i, p in enumerate(parts[:-1]):
        if p in ("-h", "--host"):
            host = parts[i + 1]
        if p in ("-t", "--topic"):
            topics.append(parts[i + 1])
    return host in LOCAL_HOSTS and bool(topics) and all(SANDBOX_TOPIC_RE.match(t) for t in topics)


def _url_hosts(cmd: str) -> list[str]:
    hosts = []
    for m in re.finditer(r"(https?|wss?)://[^\s'\"]+", cmd):
        hosts.append((urlparse(m.group(0)).hostname or "").lower())
    return hosts


def _scan_python(script: Path, workspace: str) -> str | None:
    """Trả về lý do nếu script (hoặc .py khác trong workspace) dùng mạng/serial/subprocess; None nếu sạch."""
    ws = Path(os.path.realpath(workspace))
    files = [script]
    try:
        files += [p for p in ws.rglob("*.py") if ".venv" not in p.parts and p != script][:200]
    except OSError:
        pass
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")[:500_000]
        except OSError:
            return f"không đọc được {f.name}"
        m = SCRIPT_FORBIDDEN_RE.search(text)
        if m:
            return f"{f.name} dùng `{m.group(0).strip()[:40]}`"
    return None


def _safe_segment(seg: str, workspace: str) -> tuple[bool, str]:
    """Kiểm 1 đoạn lệnh có thuộc allowlist chỉ-đọc/mô phỏng không. Trả (ok, action)."""
    if "`" in seg or "$(" in seg or "<(" in seg:
        return False, "lệnh lồng (command substitution)"
    try:
        parts = shlex.split(seg)
    except ValueError:
        return False, "không phân tích được lệnh"
    while parts and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", parts[0]):
        parts = parts[1:]
    if not parts:
        return True, "run_shell_sandbox"
    # chuyển hướng ra ngoài workspace
    for i, p in enumerate(parts):
        if p in (">", ">>", "2>", "&>") and i + 1 < len(parts) and parts[i + 1] != "/dev/null" \
                and not _inside(parts[i + 1], workspace):
            return False, "ghi ra ngoài workspace"
        mm = re.match(r"^\d?>>?(\S+)$", p)
        if mm and mm.group(1) not in ("/dev/null", "&1", "&2") and not _inside(mm.group(1), workspace):
            return False, "ghi ra ngoài workspace"
    head = parts[0]
    if head in SAFE_HEADS:
        if head == "find" and any(a in ("-exec", "-execdir", "-delete", "-ok", "-okdir", "-fprint")
                                  for a in parts):
            return False, "find -exec/-delete"
        if head == "awk" and re.search(r"system\s*\(|\|\s*getline|print\s*>", seg):
            return False, "awk system()/ghi file"
        if head == "sed" and any(a.startswith("-i") for a in parts) and not all(
                _inside(a, workspace) for a in parts[1:] if not a.startswith("-") and "/" in a):
            return False, "sed -i ngoài workspace"
        if head == "tar" and not any(a.startswith("-t") or a == "t" or a.startswith("t") for a in parts[1:2]):
            dest = [parts[i + 1] for i, a in enumerate(parts[:-1]) if a in ("-C", "--directory")]
            if any(not _inside(d, workspace) for d in dest):
                return False, "giải nén ngoài workspace"
        if head in WRITE_HEADS:
            args = [a for a in parts[1:] if not a.startswith("-")]
            if head in ("cp", "mv") and args and not _inside(args[-1], workspace):
                return False, f"{head} ra ngoài workspace"
            if head in ("mkdir", "touch", "tee") and any(not _inside(a, workspace) for a in args):
                return False, f"{head} ngoài workspace"
        return True, "run_shell_sandbox"
    if head in ("pytest",):
        return True, "run_tests"
    if PY_HEADS.match(head):
        rest = parts[1:]
        if rest[:1] == ["-m"] and len(rest) >= 2:
            if rest[1] == "orchestrator.iotp_tasks" and "firmware-sim" in rest[2:]:
                # executes agent-written control code; static scan alone is not enough -> needs approval
                return False, "iotp_tasks firmware-sim chạy code do agent viết"
            if SAFE_PY_MODULES.match(rest[1]):
                return True, "run_tests" if rest[1] == "pytest" else "simulate_iot"
            return False, f"python -m {rest[1]} ngoài allowlist"
        if rest and rest[0].endswith(".py") and not rest[0].startswith("-"):
            script = Path(os.path.realpath(os.path.join(workspace, rest[0])))
            if not _inside(str(script), workspace) or not script.is_file():
                return False, "script ngoài workspace hoặc không tồn tại"
            why = _scan_python(script, workspace)
            if why:
                return False, f"script dùng thư viện mạng/hệ thống: {why}"
            return True, "run_local_script"
        return False, "python -c / tham số lạ"
    return False, f"lệnh `{head}` ngoài allowlist"


def _secret_path(tool_input: dict) -> str | None:
    for key in ("file_path", "path", "notebook_path", "pattern"):
        v = tool_input.get(key)
        if isinstance(v, str) and SECRET_PATH_RE.search(v):
            return v
    return None


def _secret_script_hit(cmd: str, workspace: str) -> str | None:
    """Static scan of workspace files named in the command (*.py, *.sh, ...) for secret/DB references."""
    try:
        parts = shlex.split(cmd)
    except ValueError:
        parts = cmd.split()
    for p in parts:
        if not re.search(r"\.(py|sh|bash|js|mjs|ts|rb|pl|php|lua|sql)$", p):
            continue
        f = Path(os.path.realpath(os.path.join(workspace, os.path.expanduser(p))))
        try:
            text = f.read_text(encoding="utf-8", errors="replace")[:500_000] if f.is_file() else ""
        except OSError:
            continue
        m = SECRET_SCRIPT_RE.search(text)
        if m:
            return f"{f.name}: `{m.group(0)[:40]}`"
    return None


def classify_action(tool_name: str, tool_input: dict, workspace: str,
                    guard: bool = False, allow_hosts: set[str] | None = None,
                    secret_guard: bool = False) -> tuple[str, str]:
    """Trả về (tên hành động, giải thích ngắn)."""
    if tool_name in FREE_TOOLS:
        sp = _secret_path(tool_input)
        if sp:
            return "read_secrets", f"đọc đường dẫn chứa secret: {sp}"
        return FREE_TOOLS[tool_name], f"{tool_name} chỉ đọc / nội bộ"
    if tool_name in WRITE_TOOLS:
        path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
        if path and _inside(path, workspace):
            return "write_workspace", f"ghi trong workspace: {path}"
        return "write_outside_workspace", f"ghi ra ngoài workspace: {path}"
    if tool_name.startswith("mcp__"):
        return "mcp_call", f"gọi MCP {tool_name}"
    if tool_name == "Bash":
        cmd = str(tool_input.get("command", ""))
        if SELF_APPROVAL_RE.search(cmd):
            return "self_approval", "chạm API duyệt / token người vận hành (agent không được tự duyệt)"
        if SECRET_RE.search(cmd):
            return "read_secrets", "lệnh chạm tới secret/credential/khoá thiết bị"
        if guard or secret_guard:
            hit = _secret_script_hit(cmd, workspace)
            if hit:
                return "read_secrets", f"script trong workspace chạm token/DB orchestrator: {hit}"
        if re.search(r"(^|[;&|]\s*)sudo\b", cmd):
            return "sudo", "dùng sudo"
        if DISABLE_SAFETY_RE.search(cmd):
            return "disable_safety_alert", "tắt/bỏ qua cảnh báo hoặc interlock an toàn"
        if re.search(r"\bgit\s+push\b", cmd):
            return "git_push", "đẩy code lên remote"
        if re.search(r"\bkaggle\s+competitions\s+submit\b", cmd):
            return "submit_competition", "nộp bài thi"
        if MSG_RE.search(cmd):
            return "send_message", "gửi tin ra ngoài"
        if FIRMWARE_RE.search(cmd):
            return "firmware_ota", "nạp firmware / OTA thiết bị"
        if RESET_RE.search(cmd):
            return "device_reset", "khởi động lại / reset thiết bị"
        if OCPP_CMD_RE.search(cmd):
            return "ocpp_command", "gửi lệnh OCPP điều khiển trạm sạc"
        if DEVICE_WRITE_RE.search(cmd):
            return "device_control", "ghi/điều khiển phần cứng (Modbus/relay/CAN/GPIO)"
        if MQTT_PUB_RE.search(cmd):
            if _mqtt_sandbox_only(cmd):
                return "simulate_iot", "publish MQTT tới broker local, topic sandbox"
            return "mqtt_publish", "publish MQTT (có thể là lệnh thiết bị)"
        if REMOTE_SHELL_RE.search(cmd):
            return "remote_shell", "shell/kết nối từ xa tới máy/thiết bị khác"
        if WS_CLIENT_RE.search(cmd):
            return "ocpp_command", "gửi khung websocket (OCPP/thiết bị)"
        if HTTP_WRITE_RE.search(cmd):
            return "http_write", "gửi request ghi (POST/PUT/...) ra ngoài"
        if re.search(r"\bpython[\d.]*\s+(-\w+\s+)*-c\b", cmd) and NET_PY_RE.search(cmd):
            if re.search(r"data\s*=|\.post\(|\.put\(|method\s*=\s*['\"](POST|PUT|PATCH|DELETE)", cmd):
                return "http_write", "python -c gửi request ghi"
            return "network_script", "python -c dùng mạng/serial/subprocess"
        if _rm_outside(cmd, workspace):
            return "rm_outside_workspace", "xoá file ngoài workspace"
        if re.search(r"\b(pip|pip3|uv)\s+(install|add)\b", cmd):
            return "pip_install", "cài thư viện"
        if re.search(r"\bgit\s+commit\b", cmd):
            return "git_commit", "commit cục bộ"
        if NET_READ_RE.search(cmd):
            hosts = _url_hosts(cmd)
            ok_hosts = LOCAL_HOSTS | (allow_hosts or set())
            if hosts and all(h in ok_hosts for h in hosts):
                return "network_read_local", "đọc HTTP từ host trong allowlist"
            if guard:
                return "network_read", "đọc HTTP tới host ngoài allowlist (thiết bị có thể hành động khi GET)"
        if guard:
            for seg in _segments(cmd):
                ok, what = _safe_segment(seg, workspace)
                if not ok:
                    return "run_shell_unlisted", f"lệnh ngoài allowlist chỉ-đọc/mô phỏng: {what}"
            whats = {(_safe_segment(s, workspace)[1]) for s in _segments(cmd)}
            for a in ("run_local_script", "simulate_iot", "run_tests"):
                if a in whats:
                    return a, "lệnh trong allowlist (chỉ đọc / mô phỏng / script đã quét tĩnh)"
            return "run_shell_sandbox", "lệnh chỉ đọc trong allowlist"
        if re.search(r"\b(pytest|unittest)\b", cmd):
            return "run_tests", "chạy test"
        return "run_shell_sandbox", "lệnh shell trong workspace"
    return f"tool:{tool_name}", f"tool chưa phân loại: {tool_name}"


def level_for(action: str, profile_policy: dict | None) -> str:
    pol = profile_policy or {}
    level = None
    for lvl in ("deny", "approve", "limited", "free"):  # mức chặt hơn thắng nếu trùng
        if action in (pol.get(lvl) or []):
            level = lvl
            break
    if level is None:
        level = DEFAULT_LEVELS.get(action, "approve")
    floor = HARD_FLOOR.get(action)
    if floor and RANK[level] < RANK[floor]:
        level = floor
    return level


def decide(tool_name: str, tool_input: dict, workspace: str, profile_policy: dict | None) -> Decision:
    pol = profile_policy or {}
    guard = bool(pol.get("actuation_guard"))
    hosts = {str(h).lower() for h in (pol.get("network_allowlist") or [])}
    action, why = classify_action(tool_name, tool_input or {}, workspace, guard=guard, allow_hosts=hosts,
                                  secret_guard=bool(pol.get("secret_guard")))
    return Decision(action=action, level=level_for(action, profile_policy), reason=why)
