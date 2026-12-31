"""`/image` and `agent_office_cli image`: the gateway draws a picture, the CLI saves it as a new file."""
from __future__ import annotations

import base64
import binascii
import re
import time
import unicodedata
from pathlib import Path

import httpx

from .cli_auth import LoginError, auth_headers_for, clean, load_credentials

USAGE = 'Cách dùng: /image <tả ảnh bằng tiếng Việt hoặc tiếng Anh>, ví dụ: /image con mèo ngồi bên cửa sổ, trời mưa\nSửa ảnh vừa vẽ: /image sửa đổi mèo thành chó'
_LAST: dict[str, str] = {}   # what the last picture of this session shows, for "/image sửa ..."


def make_picture(text: str, folder: Path, out: str | None = None, before: str = "", timeout: float = 150.0) -> tuple[Path, str, str]:
    """(file, English description, note). Never replaces a file. Raises LoginError with a message for the person."""
    c = load_credentials()
    if not c:
        raise LoginError("Tạo ảnh chạy trên máy chủ Agent Office, nên cần đăng nhập trước: agent_office_cli login")
    if out and (folder / out).exists():
        raise LoginError(f"Tệp {out} đã có, chọn tên khác nhé.")
    url = c["gateway_url"]
    try:
        r = httpx.post(url + "/api/picture", json={"prompt": text, "before": before}, headers=auth_headers_for(url), timeout=timeout)
        d = r.json()
    except httpx.HTTPError as exc:
        raise LoginError(f"Không kết nối được máy chủ: {type(exc).__name__}") from None
    except ValueError:
        d = {}
    if r.status_code == 404:
        raise LoginError("Máy chủ này chưa có phần tạo ảnh.")
    if r.status_code != 200 or not isinstance(d, dict) or not d.get("ok"):
        raise LoginError(clean(d.get("error") if isinstance(d, dict) and d.get("error") else f"Chưa vẽ được ảnh ({r.status_code})."))
    try:
        jpeg = base64.b64decode(str(d.get("jpeg") or ""), validate=True)
    except binascii.Error:
        jpeg = b""
    if not jpeg.startswith(b"\xff\xd8\xff"):
        raise LoginError("Máy chủ trả về dữ liệu không phải ảnh JPEG.")
    plain = unicodedata.normalize("NFD", text.lower().replace("đ", "d")).encode("ascii", "ignore").decode()
    slug = "-".join(re.findall(r"[a-z0-9]+", plain)[:6])[:40] or "anh"
    path = folder / (out or f"anh-{slug}-{time.strftime('%H%M%S')}.jpg")
    try:
        with open(path, "xb") as f:
            f.write(jpeg)
    except OSError as exc:
        raise LoginError(f"Không ghi được tệp {path.name}: {exc.strerror}") from None
    return path, clean(d.get("description") or "", 400), clean(d.get("note") or "")


def command(text: str, folder: Path, out: str | None = None) -> int:
    """Draw, save and say where; 0 when a picture was made."""
    before = ""
    m = re.match(r"(?i)(?:sửa|sua|edit)\b(?!\s+(?:chữa|xe|nhà|máy|điện|ống|giày))[\s:]*(.*)", text, re.S)
    if m and _LAST:
        text, before = m[1].strip(), _LAST["shows"]
    if not text.strip():
        print(USAGE)
        return 2
    if len(text) > 1200:
        print("Mô tả dài quá, tối đa 1200 ký tự.")
        return 2
    print("Đang vẽ, khoảng 5 giây...", flush=True)
    try:
        path, shows, note = make_picture(text, folder, out, before)
    except LoginError as exc:
        print(f"Chưa tạo được ảnh: {exc}")
        return 1
    _LAST["shows"] = shows
    print(f"Đã lưu ảnh: {path}\nẢnh do AI tạo." + (f" {note}" if note else ""))
    return 0
