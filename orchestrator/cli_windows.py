"""Commands on native Windows (no bwrap there): a person says yes to each one, PowerShell runs it, and it cannot outlive the run.

There is no sandbox. The boundary is the question on the terminal: everything except a short list of plain "look" commands inside
the project waits for a yes, whatever permission rule or mode is set (a cloned project can bring its own rules). The refused
patterns below only take the clearly destructive commands off the table; they are no protection against a hostile command that a
person approves. The command gets an environment without the keys of the caller, and every process it starts belongs to one job
object that is closed at the end, on a timeout and when the CLI exits.
"""
from __future__ import annotations

import base64
import ntpath
import os
import re
import subprocess
import sys

MAX_CHARS = 4000          # what a person can still read before saying yes
MAX_PROCESSES = 256
ENV_KEEP = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT", "TEMP", "TMP", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "PROGRAMDATA",
            "COMMONPROGRAMFILES", "LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS")
HINT = ("Windows thuần: lệnh chạy bằng PowerShell, không phải bash. Dùng `;` hoặc `if ($?) { … }` thay cho `&&`, đường dẫn trong dự án, không dùng dấu ` "
        "và không gọi lại powershell. Người dùng duyệt từng lệnh, nên hãy gộp việc và viết lệnh ngắn, dễ đọc.")
PROMPT = ("- The commands of this session run in Windows PowerShell, not in bash: no `&&`/`||` (use `;` or `if ($?) { ... }`), no backticks, no nested "
          "powershell, paths inside the project only. The user approves each command, so keep commands few, short and readable; use the file tools to "
          "read, search and edit.")

_DENY: tuple[tuple[re.Pattern[str], str], ...] = tuple((re.compile(p, re.I), why) for p, why in (
    (r"\b(?:format-volume|clear-disk|initialize-disk|remove-partition|set-partition|diskpart|bcdedit|vssadmin|wbadmin|reagentc)\b|\bcipher(?:\.exe)?\s+/w"
     r"|(?:^|[;&|{(\s])format(?:\.com)?\s+[a-z]:", "xóa hoặc định dạng ổ đĩa, bản sao lưu hay phần khởi động"),
    (r"\b(?:invoke-expression|iex|invoke-command|add-type)\b|\[scriptblock\]|frombase64string|download(?:string|file|data)|reflection\.assembly|-enc(?:odedcommand)?\b",
     "chạy mã dựng từ chuỗi hoặc tải về"),
    (r"(?:^|[;&|{(\s\\/\"'])(?:powershell|pwsh)(?:\.exe)?\b", "gọi lại PowerShell (lệnh vốn đã chạy trong PowerShell)"),
    (r"\b(?:mshta|rundll32|regsvr32|certutil|bitsadmin|wmic|cscript|wscript|installutil)\b", "công cụ hệ thống hay bị lợi dụng"),
    (r"\b(?:(?:set|add)-mppreference|set-executionpolicy|(?:new|set|remove)-service|schtasks|register-scheduledtask|new-localuser|add-localgroupmember|netsh|"
     r"new-netfirewallrule|set-netfirewallprofile|regedit|takeown|icacls|set-acl)\b|\bsc(?:\.exe)?\s+(?:create|config|delete)\b|\bnet1?(?:\.exe)?\s+(?:user|localgroup|share|use)\b|"
     r"\breg(?:\.exe)?\s+(?:add|delete|import|save|restore)\b", "đổi cài đặt bảo mật, dịch vụ, tài khoản hay registry của Windows"),
    (r"-verb\s+runas|\brunas\b", "xin quyền quản trị"),
    (r"\b(?:stop-computer|restart-computer|shutdown|logoff)\b", "tắt hoặc khởi động lại máy"),
    (r"\bhk(?:lm|cu|cr|u|cc):|\bregistry::|\bcert:|\bhkey_", "registry hoặc kho chứng chỉ"),
    (r"\.ssh\b|\.aws\b|\.gnupg\b|\.kube\b|\bid_(?:rsa|ed25519|ecdsa)\b|\.git-credentials|\.agent[_-]office\b|\bcmdkey\b|\bvaultcmd\b|\bget-credential\b|\blsass\b|\\login data\b",
     "nơi cất khóa và mật khẩu"),
    (r"\b(?:remove-item|rm|ri|del|erase|rd|rmdir)\b[^;|\n]*[\s\"'](?:\.|\*|\.[\\/]\*?|[\\/]|\*\.\*)(?=[\"'\s;|]|$)", "xóa cả thư mục dự án"),
    (r"~[\\/]|(?:^|\s)~(?:\s|$)|\$home\b|\$\{home\}|\$pshome\b|\$profile\b|\$(?:\{)?env:(?:userprofile|homepath|homedrive|appdata|localappdata|programdata|programfiles|systemroot|windir|systemdrive|temp|tmp|public)\b|%\w+%",
     "đường dẫn ngoài dự án"),
))
_NET = re.compile(r"\b(?:iwr|irm|invoke-webrequest|invoke-restmethod|curl|wget|start-bitstransfer|net\.webclient|httpclient|test-netconnection|ssh|scp|sftp|ftp|telnet)\b", re.I)
_LOOK = re.compile(r"(?:dir|ls|gci|get-childitem|cat|type|gc|get-content|pwd|get-location|select-string|sls|test-path)(?P<args>(?:\s+(?:-\w+|\"[\w.*][\w .\\/*,-]*\"|[\w.*,][\w.\\/*,-]*|\d+))*)\s*", re.I)
_VERSION = re.compile(r"(?:python|py|node|npm|git|pip|uv|go|cargo|dotnet)\s+--version\s*", re.I)
_PRIVATE = re.compile(r"(?i)\.env\b|\.pem\b|\.key\b|\.pfx\b|\.p12\b|\.kdbx\b|secret|credential|password|token")


def active() -> bool:
    return sys.platform == "win32" and not os.environ.get("AO_CLI_EXEC_DOCKER", "").strip()


def _inside(path: str, repo: str) -> bool:
    root = ntpath.normcase(ntpath.normpath(repo))
    full = ntpath.normcase(ntpath.normpath(ntpath.join(repo, path)))
    return full == root or full.startswith(root.rstrip("\\") + "\\")


def judge(cmd: str, repo: str, allow_web: bool = False, modern: bool | None = None) -> tuple[str, str]:
    """('allow' | 'confirm' | 'deny', reason). ``modern``: PowerShell 7, which knows && and ||."""
    if len(cmd) > MAX_CHARS:
        return "deny", f"Lệnh dài hơn {MAX_CHARS} ký tự, người dùng không đọc hết để duyệt được: hãy ghi thành tệp trong dự án rồi chạy tệp đó."
    if any((ord(c) < 32 and c not in "\n\t") or c in "\x7f\u200b\u200e\u200f\ufeff" or "\u202a" <= c <= "\u202e" or "\u2066" <= c <= "\u2069" for c in cmd):
        return "deny", "Lệnh có ký tự ẩn."
    if "`" in cmd or "\u2018" in cmd or "\u2019" in cmd or "\u201c" in cmd or "\u201d" in cmd:
        return "deny", "Lệnh có dấu ` hoặc dấu nháy cong, dễ che mất lệnh thật. " + HINT
    plain = cmd.replace('""', "").replace("''", "").replace("^", "")          # i""ex, w^mic
    for text in {cmd, plain}:
        for rx, why in _DENY:
            if rx.search(text):
                return "deny", f"Lệnh bị chặn trên Windows: {why}."
    if _NET.search(plain) and not allow_web:
        return "deny", "Lệnh dùng mạng bị chặn khi chưa bật --allow-web."
    # a quoted path may hold spaces; an unquoted one ends at the first
    quoted = [m[2] for m in re.finditer(r"([\"'])([A-Za-z]:[\\/][^\"'|<>]*)\1", cmd)]
    for path in quoted:
        if not _inside(path, repo):
            return "deny", f"Đường dẫn ngoài dự án: {path}"
    bare = cmd
    for path in quoted:
        bare = bare.replace(path, "")
    for m in re.finditer(r"(?<![\w$])([A-Za-z]:(?:[\\/][^\s\"';|<>)]*)?)", bare):       # C:\x, d:/x, c: alone
        if not _inside(m[1] if len(m[1]) > 2 else m[1] + "\\", repo):
            return "deny", f"Đường dẫn ngoài dự án: {m[1]}"
    for m in re.finditer(r"(?:^|[\s\"'=(,])((?:[\w.-]+[\\/])*\.\.(?:[\\/][^\s\"';|<>)]*)?)(?=[\s\"';|<>),]|$)", cmd):
        if not _inside(m[1].replace("/", "\\"), repo):
            return "deny", f"Đường dẫn ngoài dự án: {m[1]}"
    if re.search(r"(?:^|[\s\"'=(,])(?:\\\\|//)[\w?.]", cmd):
        return "deny", "Đường dẫn mạng (\\\\máy\\thư mục) bị chặn."
    if re.search(r"&&|\|\|", re.sub(r"'[^']*'|\"[^\"]*\"", "", cmd)) and not (is_modern() if modern is None else modern):
        return "deny", "PowerShell 5 không hiểu && và ||. " + HINT
    if _VERSION.fullmatch(cmd):
        return "allow", "version"
    look = _LOOK.fullmatch(cmd)
    if look and "\n" not in cmd and ".." not in cmd and not _PRIVATE.search(cmd):
        return "allow", "look"
    return "confirm", "Windows không có hộp cát: lệnh chạy với toàn bộ quyền của bạn"


def shell() -> str:
    """PowerShell by its full path (PATH and the project folder are not searched)."""
    modern = ntpath.join(os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles") or r"C:\Program Files", "PowerShell", "7", "pwsh.exe")
    if os.path.isfile(modern):
        return modern
    return ntpath.join(os.environ.get("SystemRoot") or r"C:\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe")


def is_modern() -> bool:
    return shell().lower().endswith("pwsh.exe")


def argv(cmd: str) -> list[str]:
    script = ("$ProgressPreference='SilentlyContinue'\n[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)\n$OutputEncoding=[Console]::OutputEncoding\n"
              + cmd + "\n$ao_ok=$?\nif($ao_ok){exit 0}\nif($LASTEXITCODE){exit $LASTEXITCODE}\nexit 1\n")
    return [shell(), "-NoLogo", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "RemoteSigned", "-OutputFormat", "Text",
            "-EncodedCommand", base64.b64encode(script.encode("utf-16-le")).decode()]


def env() -> dict[str, str]:
    keep = {k: v for k, v in os.environ.items() if k.upper() in ENV_KEEP}
    return {**keep, "PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
            "NoDefaultCurrentDirectoryInExePath": "1"}


class Job:
    """A Windows job object around a started process: closing it ends the process and everything it started."""

    def __init__(self, proc: subprocess.Popen) -> None:
        import ctypes
        from ctypes import wintypes as w

        class Basic(ctypes.Structure):
            _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", w.DWORD), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t),
                        ("processes", w.DWORD), ("e", ctypes.c_size_t), ("f", w.DWORD), ("g", w.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("m", ctypes.c_size_t * 4)]

        k = self._k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = w.HANDLE
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        k.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
        k.CloseHandle.argtypes = [w.HANDLE]
        info = Extended()
        info.basic.flags = 0x2000 | 0x8            # KILL_ON_JOB_CLOSE | ACTIVE_PROCESS
        info.basic.processes = MAX_PROCESSES
        self._h = k.CreateJobObjectW(None, None)
        if not self._h or not k.SetInformationJobObject(self._h, 9, ctypes.byref(info), ctypes.sizeof(info)) \
                or not k.AssignProcessToJobObject(self._h, int(proc._handle)):  # type: ignore[attr-defined]
            code = ctypes.get_last_error()
            if proc.poll() is None:                # it must not run without the job
                proc.kill()
                self.close()
                raise OSError(f"job object: {code}")

    def kill(self) -> None:
        if self._h:
            self._k.TerminateJobObject(self._h, 1)

    def close(self) -> None:
        h, self._h = self._h, None
        if h:
            self._k.CloseHandle(h)


def start(cmd: str, cwd, **kw) -> tuple[subprocess.Popen, Job]:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    proc = subprocess.Popen(argv(cmd), cwd=cwd, env=env(), stdin=subprocess.DEVNULL, creationflags=flags, **kw)
    return proc, Job(proc)
