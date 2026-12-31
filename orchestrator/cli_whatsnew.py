"""What each version brings and how to use it: `/whatsnew`, `agent_office_cli whatsnew` and docs/CHANGELOG.md.

A new feature goes in here together with its code, under the version that will carry it (newest first).
After a change: python -m orchestrator.cli_whatsnew --write
"""
from __future__ import annotations

import sys
from pathlib import Path

# version, "what is new", "how to use it"
NOTES: list[tuple[str, str, str]] = [
    ("0.2.8", """- Tạo ảnh bằng AI, miễn phí, ngay trong CLI. Ảnh 512x512, lưu thành tệp JPG trong thư mục đang làm việc.
- Lệnh `/whatsnew` cho biết phiên bản đang chạy có gì mới và cách dùng.""",
     """- Vẽ ảnh trong phiên CLI: `/image con mèo ngồi bên cửa sổ, trời mưa, tranh màu nước`
- Sửa ảnh vừa vẽ: `/image sửa đổi mèo thành chó`. Ảnh được vẽ lại từ đầu theo mô tả mới, nên các chi tiết khác cũng có thể đổi.
- Vẽ ảnh từ terminal, tự đặt tên tệp: `agent_office_cli image "bãi biển lúc hoàng hôn" --out bien.jpg`
- Cần đăng nhập trước bằng `agent_office_cli login`. Mỗi tài khoản 200 ảnh mỗi ngày.
- Chưa viết được chữ trong ảnh. Khi máy chủ đang dựng video, phần tạo ảnh tạm nghỉ rồi tự mở lại.
- Xem ghi chú: `/whatsnew`, xem mọi phiên bản: `/whatsnew all`"""),
    ("0.2.7", """- Điều khiển trình duyệt: model nhìn được ảnh chụp trang, đợi trang tải xong và làm nhiều thao tác trong một lượt.
- Bản cài bằng npm cập nhật đúng khi chạy `update`.
- Windows: không còn dừng đột ngột khi in tiếng Việt ra tệp; tệp được ghi giữ nguyên kiểu xuống dòng.""",
     """- Bật điều khiển trình duyệt: `/computer on`, rồi giao việc như bình thường.
- Cập nhật: `agent_office_cli update`
- Đã cài bản 0.2.5 trở về trước bằng npm: gỡ bằng `npm uninstall -g @kaka2k1/agent-office-cli`, rồi cài lại theo README."""),
]
GATEWAY = {"0.2.8": "1.3.3", "0.2.7": "1.3.2"}   # number of the same version on the key-protected server
WEB: list[tuple[str, str, str]] = [
    ("31/12/2026", """- Tạo ảnh bằng AI ngay trong trang chat, miễn phí, 200 ảnh mỗi người mỗi ngày.""",
     """- Nhắn thẳng, ví dụ "vẽ con mèo ngồi trên mái ngói", hoặc bấm nút "Tạo ảnh" rồi tả ảnh.
- Sửa ảnh vừa vẽ: nhắn tiếp, ví dụ "đổi mèo thành chó corgi". Ảnh được vẽ lại từ đầu theo mô tả mới, nên các chi tiết khác cũng có thể đổi.
- Bấm "Tải về" dưới ảnh để lưu."""),
]


def key(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in version.split("."))


def _entry(title: str, new: str, how: str) -> str:
    number = f" (trên máy chủ phân phối: {GATEWAY[title]})" if title in GATEWAY else ""
    return f"## {title}{number}\n\n**Có gì mới**\n{new}\n\n**Cách dùng**\n{how}\n"


def text(version: str, everything: bool = False) -> str:
    """The notes of ``version`` (or the newest one before it); all of them up to it with ``everything``."""
    known = [n for n in NOTES if key(n[0]) <= key(version)]
    return "\n".join(_entry(*n) for n in (known if everything else known[:1])) or f"Chưa có ghi chú cho bản {version}."


def changelog() -> str:
    return ("# Có gì mới trong Agent Office\n\nBản mới nhất ở trên. Viết trong `orchestrator/cli_whatsnew.py`, tệp này được tạo tự động.\n\n# CLI\n\n"
            + "\n".join(_entry(*n) for n in NOTES) + "\n# Trang chat\n\n" + "\n".join(_entry(*n) for n in WEB))


if __name__ == "__main__" and "--write" in sys.argv:
    (Path(__file__).resolve().parents[1] / "docs" / "CHANGELOG.md").write_text(changelog(), encoding="utf-8")
