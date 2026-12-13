"""Shared helpers: workspace-confined paths, bounded text IO, number formatting."""
from __future__ import annotations

import os
from pathlib import Path

MAX_WRITE_BYTES = 1_000_000
MAX_READ_BYTES = 32 * 1024 * 1024   # inputs for charts/analysis (analytics itself caps at 50 MiB)
MAX_DATA_WRITE_BYTES = 28 * 1024 * 1024  # simulator telemetry files
TEXT_EXTS = {".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".csv", ".svg", ".py", ".xml", ".toml", ".ini",
             ".conf", ".cfg", ".acl", ".example"}


def safe_path(ws: Path, rel: str, *, must_exist: bool = False, ext: set[str] | None = None) -> Path:
    """Resolve `rel` inside workspace `ws`. Rejects empty, absolute, '..', NUL, backslash tricks and any
    path whose real location (after symlink resolution) is outside the workspace."""
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("đường dẫn rỗng")
    if "\x00" in rel:
        raise PermissionError("đường dẫn chứa ký tự NUL")
    r = rel.strip().replace("\\", "/")
    if r.startswith("/") or (len(r) > 1 and r[1] == ":") or r.startswith("~"):
        raise PermissionError(f"đường dẫn tuyệt đối không được phép: {rel!r} (chỉ dùng đường dẫn tương đối trong workspace)")
    if ".." in Path(r).parts:
        raise PermissionError(f"'..' không được phép trong đường dẫn: {rel!r}")
    root = Path(os.path.realpath(ws))
    p = Path(os.path.realpath(root / r))
    if p != root and root not in p.parents:
        raise PermissionError(f"đường dẫn thoát khỏi workspace: {rel!r}")
    if ext is not None and p.suffix.lower() not in ext:
        raise ValueError(f"đuôi file {p.suffix or '(không có)'} không được phép; cho phép: {', '.join(sorted(ext))}")
    if must_exist and not p.is_file():
        raise FileNotFoundError(f"không tìm thấy file {rel!r} trong workspace")
    return p


def rel(ws: Path, p: Path) -> str:
    return str(Path(os.path.realpath(p)).relative_to(Path(os.path.realpath(ws))))


def write_text(ws: Path, relpath: str, text: str, ext: set[str] | None = None, max_bytes: int = MAX_WRITE_BYTES) -> str:
    """Write text inside the workspace; returns workspace-relative path."""
    p = safe_path(ws, relpath, ext=ext)
    data = text.encode("utf-8")
    if len(data) > max_bytes:
        raise ValueError(f"nội dung {len(data)} byte vượt giới hạn {max_bytes}")
    if p.exists() and p.is_dir():
        raise IsADirectoryError(f"{relpath} là thư mục")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    r = rel(ws, p)
    mark_written(ws, r)
    return r


WRITTEN_LOG = ".agent_written"


def mark_written(ws: Path, relpath: str) -> None:
    """Remember files the agent's tools created, so input files (operator configs) can be told apart."""
    try:
        with open(Path(ws) / WRITTEN_LOG, "a", encoding="utf-8") as f:
            f.write(relpath + "\n")
    except OSError:
        pass


def agent_written(ws: Path, relpath: str) -> bool:
    try:
        return relpath in (Path(ws) / WRITTEN_LOG).read_text(encoding="utf-8").splitlines()
    except OSError:
        return False


def read_text(ws: Path, relpath: str, max_bytes: int = MAX_READ_BYTES) -> str:
    p = safe_path(ws, relpath, must_exist=True)
    if p.stat().st_size > max_bytes:
        raise ValueError(f"file {relpath} lớn hơn {max_bytes // 1024} KiB")
    return p.read_text(encoding="utf-8", errors="replace")


def fnum(x: float, nd: int = 2) -> str:
    """Compact number formatting: 12.50 -> 12.5, 1234567 -> 1234567."""
    s = f"{x:.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


# ----------------------------------------------------------------------------- MQTT topic helpers
def valid_filter(f: str) -> str | None:
    """None if `f` is a valid MQTT 3.1.1/5 topic filter, else the reason (Vietnamese)."""
    if not f:
        return "filter rỗng"
    if len(f.encode("utf-8")) > 65535:
        return "filter dài quá 65535 byte"
    if "\x00" in f:
        return "filter chứa ký tự NUL"
    parts = f.split("/")
    for i, p in enumerate(parts):
        if "#" in p and (p != "#" or i != len(parts) - 1):
            return "'#' chỉ được đứng một mình ở cấp cuối cùng"
        if "+" in p and p != "+":
            return "'+' phải chiếm trọn một cấp"
    return None


def valid_topic_name(t: str) -> str | None:
    """None if `t` is a valid topic NAME for publishing (no wildcards), else the reason."""
    if not t:
        return "topic rỗng"
    if "+" in t or "#" in t:
        return "topic để publish không được chứa wildcard + hoặc #"
    if len(t.encode("utf-8")) > 65535:
        return "topic dài quá 65535 byte"
    if "\x00" in t:
        return "topic chứa ký tự NUL"
    return None


def mqtt_match(flt: str, topic: str) -> bool:
    """MQTT topic-filter match: '+' = exactly one level, '#' = any remaining levels (also the parent level:
    'a/#' matches 'a'). Topics starting with '$' are not matched by filters starting with a wildcard."""
    if valid_filter(flt) is not None or valid_topic_name(topic) is not None:
        return False
    f, t = flt.split("/"), topic.split("/")
    if t[0].startswith("$") and f[0] in ("+", "#"):
        return False
    for i, p in enumerate(f):
        if p == "#":
            return True
        if i >= len(t):
            return False
        if p != "+" and p != t[i]:
            return False
    return len(f) == len(t)


def load_yaml_lenient(text: str):
    """yaml.safe_load that tolerates ESPHome-style custom tags such as `!secret wifi_ssid` (kept as strings)."""
    import yaml

    class _L(yaml.SafeLoader):
        pass

    _L.add_multi_constructor("!", lambda loader, suffix, node: f"!{suffix} {loader.construct_scalar(node)}"
                             if isinstance(node, yaml.ScalarNode) else None)
    return yaml.load(text, Loader=_L)  # noqa: S506 (SafeLoader subclass)
