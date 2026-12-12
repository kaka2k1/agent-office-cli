#!/usr/bin/env python3
"""Hook PreToolUse cho Claude Code (chỉ dùng thư viện chuẩn).

Claude Code gọi script này trước MỖI lần dùng tool, đưa JSON qua stdin
({tool_name, tool_input, ...}). Script hỏi orchestrator:
  - free/limited  -> allow
  - deny          -> deny kèm lý do
  - approve       -> orchestrator tạo approval; script poll tới khi người duyệt quyết định
                     (tiến trình claude đứng chờ ở đây), rồi allow (+updatedInput nếu sửa) / deny.
Không liên lạc được orchestrator -> deny (fail closed).
AO_BASH_WRAP (JSON argv, đặt bởi orchestrator/sandbox.py khi AO_SANDBOX bật và profile network none/allowlist):
mọi lệnh Bash được phép sẽ chạy bên trong prefix đó (bwrap --unshare-net), tức là không có mạng ở tầng OS.
"""
import json
import os
import sys
import time
import urllib.request

API = os.environ.get("AO_API_URL", "http://127.0.0.1:8765")
TASK = os.environ.get("AO_TASK_ID", "")
TOKEN = os.environ.get("AO_TOKEN", "")
WAIT_MAX = float(os.environ.get("AO_APPROVAL_WAIT_S", "3500"))
try:
    BASH_WRAP = json.loads(os.environ.get("AO_BASH_WRAP") or "null")
except ValueError:
    BASH_WRAP = ["false"]  # malformed wrap config -> commands fail instead of running unsandboxed
TOOL = ""


def sandboxed(inp):
    """Rewrite an allowed Bash call so it runs in the nested no-network sandbox (if configured)."""
    if TOOL != "Bash" or not BASH_WRAP or not isinstance(inp, dict) or not inp.get("command"):
        return None
    import shlex
    return dict(inp, command=shlex.join([*BASH_WRAP, "bash", "-c", str(inp["command"])]))


def out(decision: str, reason: str, updated=None):
    o = {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                "permissionDecision": decision,
                                "permissionDecisionReason": reason}}
    if updated is not None:
        o["hookSpecificOutput"]["updatedInput"] = updated
    print(json.dumps(o, ensure_ascii=False))
    sys.exit(0)


def call(method, path, body=None):
    req = urllib.request.Request(API + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", "X-AO-Token": TOKEN})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode())


def main():
    global TOOL
    ev = json.load(sys.stdin)
    tool, inp = ev.get("tool_name", ""), ev.get("tool_input") or {}
    TOOL = tool
    try:
        r = call("POST", "/api/internal/policy",
                 {"task_id": int(TASK), "tool_name": tool, "tool_input": inp})
    except Exception as e:  # noqa: BLE001
        out("deny", f"Agent Office: không kiểm được policy ({e}); chặn để an toàn.")
    if r.get("allow"):
        out("allow", f"Agent Office: mức {r['level']} ({r['action']})", sandboxed(inp))
    aid = r.get("approval_id")
    if not aid:
        out("deny", f"Agent Office chặn hành động {r['action']} (mức deny): {r['reason']}. "
                    "Không thử lại cách khác để lách.")
    end = time.time() + WAIT_MAX
    while time.time() < end:
        time.sleep(1.0)
        try:
            a = call("GET", f"/api/approvals/{aid}")
        except Exception:  # noqa: BLE001
            continue
        st = a.get("status")
        if st == "approved":
            out("allow", f"Người duyệt đã đồng ý (approval #{aid}).", sandboxed(inp))
        if st == "edited":
            res = a.get("resolved_input")
            out("allow", f"Người duyệt đồng ý với nội dung đã sửa (approval #{aid}).", sandboxed(res) or res)
        if st in ("rejected", "expired"):
            note = a.get("note") or "không ghi lý do"
            out("deny", f"Người duyệt TỪ CHỐI hành động này (approval #{aid}): {note}. "
                        "Ghi lý do vào RESULT.md, không thử lại.")
    out("deny", f"Hết thời gian chờ duyệt approval #{aid}.")


if __name__ == "__main__":
    main()
