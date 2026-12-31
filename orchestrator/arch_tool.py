"""`draw_architecture`: the diagram of a model as PNG and SVG files. Used by the CLI's model, by `/draw` and `agent_office_cli draw`, and over MCP.

Works without network and without a language model; a model file is only read, never run.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Callable

from . import arch_library, arch_read, archdraw

HELP = ("Có sẵn: {names}.\nHoặc vẽ từ tệp mô hình: ONNX, config.json của Hugging Face, YAML của YOLO, JSON của Keras, kết quả print(model) của PyTorch lưu thành .txt.")


def known() -> str:
    return ", ".join(arch_library.names())


def slug(text: str) -> str:
    plain = unicodedata.normalize("NFD", text.lower().replace("đ", "d")).encode("ascii", "ignore").decode()
    return "-".join(re.findall(r"[a-z0-9]+", plain)[:6])[:48] or "mo-hinh"


def diagram(model: str = "", file: Path | None = None, given: dict | None = None) -> dict:
    """The checked diagram; ArchError says what to give instead."""
    if given is not None:
        return archdraw.clean(given)
    if file is not None:
        return archdraw.clean(arch_read.read_file(file))
    hit = arch_library.find(model)
    if hit and hit[1]:
        return archdraw.clean(hit[1])
    why = f"Chưa có sẵn phiên bản này của {hit[0]}." if hit else f"Chưa có sẵn kiến trúc '{model[:80]}'."
    raise archdraw.ArchError(f"{why} " + HELP.format(names=known()))


def save(spec: dict, folder: Path, out: str = "", allowed: Callable[[Path], str | None] = lambda p: None) -> list[Path]:
    """Write <out>.png and <out>.svg as new files; an existing file is never replaced."""
    stem = re.sub(r"(?i)\.(?:png|svg)$", "", out.strip()) if out.strip() else "kien-truc-" + slug(spec["title"])
    n = 1
    while True:
        base = stem if n == 1 else f"{stem}-{n}"
        paths = [folder / f"{base}.png", folder / f"{base}.svg"]
        if not any(p.exists() or p.is_symlink() for p in paths):
            break
        n += 1
        if n > 999:
            raise archdraw.ArchError("Có quá nhiều tệp cùng tên, hãy đặt tên khác bằng `out`.")
    for p in paths:
        if why := allowed(p):
            raise archdraw.ArchError(why)
    data = [archdraw.png(spec), archdraw.svg(spec).encode("utf-8")]
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    for p, d in zip(paths, data):
        with open(p, "xb") as f:
            f.write(d)
    return paths


def result(spec: dict, files: list[str]) -> dict[str, Any]:
    kinds = [f"{n['name']}" + (f" ({n['out']})" if n.get("out") else "") for n in spec["nodes"]]
    return {"ok": True, "title": spec["title"], "note": spec.get("note") or "", "files": files, "blocks": len(spec["nodes"]), "arrows": len(spec["edges"]), "outline": kinds[:60]}


def command(argv: list[str], folder: Path) -> int:
    """`agent_office_cli draw` and `/draw`."""
    import argparse
    p = argparse.ArgumentParser(prog="agent_office_cli draw", description="Vẽ sơ đồ kiến trúc mô hình thành tệp PNG và SVG. Chạy trên máy bạn, không cần mạng.", exit_on_error=False)
    p.add_argument("model", nargs="*", help="Tên kiến trúc có sẵn, ví dụ: yolo11m, resnet50, transformer")
    p.add_argument("--file", help="Tệp mô hình của bạn: .onnx, config.json, .yaml, .json, .txt")
    p.add_argument("--out", default="", help="Tên tệp để lưu (mặc định tự đặt)")
    p.add_argument("--list", action="store_true", help="Các kiến trúc có sẵn")
    try:
        a = p.parse_args(argv)
    except (argparse.ArgumentError, SystemExit) as exc:
        if isinstance(exc, SystemExit) and not exc.code:
            return 0
        print("Cách dùng: draw yolo11m | draw --file model.onnx | draw --list")
        return 2
    words = " ".join(a.model).strip()
    if a.list or not (words or a.file):
        print("Cách dùng: draw yolo11m | draw --file model.onnx\n" + HELP.format(names=known()))
        return 0 if a.list else 2
    try:
        file = Path(a.file).expanduser() if a.file else None
        if file is None and len(a.model) == 1 and Path(words).suffix.lower() in arch_read.SUFFIXES and (folder / words).is_file():
            file = Path(words)
        spec = diagram(words, folder / file if file else None)
        paths = save(spec, folder, a.out)
    except (archdraw.ArchError, OSError) as exc:
        print(f"Chưa vẽ được: {exc}")
        return 1
    print(f"Đã vẽ {spec['title']} ({len(spec['nodes'])} khối):\n" + "\n".join(f"  {x}" for x in paths) + (f"\n{spec['note']}" if spec.get("note") else ""))
    return 0
