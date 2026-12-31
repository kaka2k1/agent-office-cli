"""Deterministic, shallow overview for explicit questions about the current folder."""
import json
import os
import re
import stat
from pathlib import Path

_PATTERNS = (
    r"(?:ban )?(?:(?:kiem tra|xem) (?:giup (?:toi|minh) )?)?(?:folder|thu muc) (?:hien tai|nay) (?:co chuc nang gi|dung de lam gi|lam gi)",
    r"(?:what (?:does|is) (?:this|the current) (?:folder|directory) (?:do|for)|describe (?:this|the current) (?:folder|directory))",
)
_ROLES = {
    "src": "mã nguồn", "orchestrator": "điều phối và công cụ",
    "bin": "lệnh khởi chạy", "docs": "tài liệu",
    "tests": "kiểm thử", "bench": "đo hiệu năng",
    "examples": "ví dụ", "scripts": "tiện ích tự động hóa",
}
_MARKERS = {
    "pyproject.toml": "cấu hình dự án Python", "package.json": "cấu hình gói Node.js",
    "agent_office_cli.py": "điểm vào CLI Python", "README.md": "tài liệu giới thiệu",
    "Cargo.toml": "cấu hình gói Rust", "go.mod": "cấu hình mô-đun Go",
}
MAX_ENTRIES = 128

def matches(folded: str) -> bool:
    folded = " ".join(folded.strip().rstrip("?.!").split())
    return any(re.fullmatch(pattern, folded) for pattern in _PATTERNS)

def _description(repo: Path, manifest: str) -> str:
    """Only read a small regular project manifest; never follow a symlink."""
    if not hasattr(os, "O_NOFOLLOW"):
        return ""
    try:
        fd = os.open(repo / manifest, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as fh:
            info = os.fstat(fh.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > 65536:
                return ""
            raw = fh.read(65537)
            if len(raw) > 65536:
                return ""
        if manifest == "pyproject.toml":
            try:
                import tomllib
            except ImportError:  # Python 3.10
                return ""
            data = tomllib.loads(raw.decode("utf-8")).get("project")
        else:
            data = json.loads(raw)
        if not isinstance(data, dict):
            return ""
        text = data.get("description", "")
        if not isinstance(text, str) or not 4 <= len(text) <= 180:
            return ""
        if not all(c.isprintable() for c in text) or "://" in text:
            return ""
        return text
    except (OSError, UnicodeError, ValueError):
        return ""

def overview(repo: Path) -> tuple[str, list[str]]:
    from .cli_redact import redact_obj
    markers, roles = [], []
    truncated = False
    try:
        with os.scandir(repo) as entries:
            for pos, entry in enumerate(entries):
                if pos >= MAX_ENTRIES:
                    truncated = True
                    break
                if entry.name in _MARKERS and entry.is_file(follow_symlinks=False):
                    markers.append(entry.name)
                elif entry.name in _ROLES and entry.is_dir(follow_symlinks=False):
                    roles.append(entry.name)
    except OSError:
        return "Không đọc được cấu trúc thư mục hiện tại.", []
    desc, manifest = "", ""
    for candidate in ("package.json", "pyproject.toml"):
        if candidate in markers:
            desc = _description(repo, candidate)
            if desc:
                manifest = candidate
                break
    bits = []
    if desc:
        bits.append(f"Mô tả trong {manifest}: " + str(redact_obj(desc)))
    if markers:
        bits.append("Tệp chính: " + "; ".join(f"{n} ({_MARKERS[n]})" for n in sorted(markers)) + ".")
    if roles:
        bits.append("Thư mục chính: " + "; ".join(f"{n}/ ({_ROLES[n]})" for n in sorted(roles)) + ".")
    if not bits:
        bits.append("Chưa thấy tệp cấu hình hoặc thư mục chuẩn để xác định chức năng.")
    bits.append("Chỉ xem cấp đầu" + (", đã giới hạn số mục." if truncated else "."))
    return "\n".join(bits), [manifest] if desc else []
