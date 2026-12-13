"""Shared Source Gateway for uploaded documents and images (text, code, notebook, PDF, DOCX, XLSX, PPTX, PNG/JPEG/WebP).

Normalizes untrusted uploads with magic-byte/archive bounds, isolates OCR and
PDF extraction via prlimit, probes Ollama vision support, and exposes clean
extracted metadata + image bytes for Tier 1 direct chat and Tier 2 agents.
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path, PurePath
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import httpx

from .core import ROOT

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_SOURCE_CHARS = 20000
MAX_IMAGE_PIXELS = 12_000_000
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".tsv", ".json", ".yaml", ".yml", ".log"}
CODE_EXTENSIONS = {".py", ".js", ".ts", ".html", ".css", ".sql", ".sh"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
DOC_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".pptx", ".ipynb"}
ALL_EXTENSIONS = TEXT_EXTENSIONS | CODE_EXTENSIONS | IMAGE_EXTENSIONS | DOC_EXTENSIONS

_SLIDE_XML_RE = re.compile(r"^ppt/slides/slide(\d+)\.xml$")
_NOTES_XML_RE = re.compile(r"^ppt/notesSlides/notesSlide(\d+)\.xml$")

_VISION_CACHE: dict[tuple[str, str], tuple[float, bool]] = {}
_VISION_LOCK = threading.Lock()


@dataclass
class ExtractedAttachment:
    name: str
    kind: str               # "text" | "code" | "pdf" | "docx" | "xlsx" | "pptx" | "ipynb" | "image"
    extension: str
    size_bytes: int
    extracted_text: str = ""
    lines: int = 0
    image_b64: str | None = None
    warnings: list[str] = field(default_factory=list)

    def public_summary(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "extension": self.extension,
            "size_bytes": self.size_bytes,
            "lines": self.lines,
            "chars": len(self.extracted_text),
            "has_image": bool(self.image_b64),
            "warnings": list(self.warnings),
        }


def check_source_text(text: str, empty_message: str) -> str:
    from fastapi import HTTPException
    if len(text.encode("utf-16-le")) // 2 > MAX_SOURCE_CHARS:
        raise HTTPException(413, "Văn bản vượt giới hạn 20.000 ký tự.")
    if not text.strip():
        raise HTTPException(422, empty_message)
    return text


class _SourceDocumentBuilder(ElementTree.TreeBuilder):
    def doctype(self, name, pubid, system):
        raise ValueError("DOCTYPE is disabled for source documents")


def _docx_body_text(body: ElementTree.Element, ns: str) -> str:
    blocks: list[tuple[bool, list[list[list[str]]]]] = []
    nodes = [(body, None, None, None)]
    while nodes:
        node, row, cell, tokens = nodes.pop()
        name = node.tag
        if name == f"{ns}tr":
            row, cell, tokens = [], None, None
            blocks.append((True, row))
        elif name == f"{ns}tc" and row is not None:
            cell, tokens = [], None
            row.append(cell)
        elif name == f"{ns}p":
            tokens = []
            if cell is not None:
                cell.append(tokens)
            else:
                blocks.append((False, [[tokens]]))
        elif tokens is not None:
            if name == f"{ns}t":
                tokens.append(node.text or "")
            elif name == f"{ns}tab":
                tokens.append("\t")
            elif name in (f"{ns}br", f"{ns}cr"):
                tokens.append("\n")
        nodes.extend((child, row, cell, tokens) for child in reversed(node))

    lines = []
    for is_table_row, row in blocks:
        if is_table_row:
            cells = [" / ".join(" ".join("".join(p).split()) for p in cell) for cell in row]
            lines.append("\t".join(cells))
        else:
            lines.append("".join(row[0][0]))
    return "\n".join(lines).strip(" \r\n")


def extract_docx_text(data: bytes | bytearray) -> str:
    from fastapi import HTTPException
    xml_limit = 2 * 1024 * 1024
    with BytesIO(data) as package:
        try:
            with ZipFile(package) as archive:
                with archive.open("word/document.xml") as part:
                    xml = part.read(xml_limit + 1)
            if len(xml) > xml_limit:
                raise HTTPException(413, "Nội dung DOCX vượt giới hạn xử lý.")
            root = ElementTree.fromstring(xml, parser=ElementTree.XMLParser(target=_SourceDocumentBuilder()))
            namespace, _, local_name = root.tag.rpartition("}")
            if local_name != "document" or namespace not in (
                "{http://schemas.openxmlformats.org/wordprocessingml/2006/main",
                "{http://purl.oclc.org/ooxml/wordprocessingml/main",
            ):
                raise ValueError("invalid document part")
            ns = namespace + "}"
            body = root.find(f"{ns}body")
            if body is None:
                raise ValueError("missing document body")
            text = _docx_body_text(body, ns)
        except (BadZipFile, KeyError, ValueError, RuntimeError, OSError, ElementTree.ParseError, zlib.error) as exc:
            raise HTTPException(422, "Không đọc được văn bản DOCX. Kiểm tra định dạng hoặc mật khẩu của tệp.") from exc
    return check_source_text(text, "DOCX không có văn bản trong phần nội dung.")


def extract_xlsx_text(data: bytes | bytearray) -> str:
    from fastapi import HTTPException
    try:
        from defusedxml.common import DefusedXmlException
        from openpyxl import DEFUSEDXML, load_workbook
        from openpyxl.utils.exceptions import InvalidFileException
    except ImportError as exc:
        raise HTTPException(503, "Máy chủ chưa hỗ trợ đọc XLSX.") from exc
    if not DEFUSEDXML:
        raise HTTPException(503, "Máy chủ chưa bật bộ đọc XML bảo vệ cho XLSX.")

    output: list[str] = []
    characters = 0
    scanned_rows = 0
    try:
        with BytesIO(data) as stream:
            with ZipFile(stream) as archive:
                if sum(part.file_size for part in archive.infolist()) > 16 * 1024 * 1024:
                    raise HTTPException(413, "Nội dung XLSX vượt giới hạn xử lý.")
            stream.seek(0)
            workbook = load_workbook(stream, read_only=True, data_only=False, keep_links=False)
            try:
                for sheet in workbook.worksheets:
                    if sheet.sheet_state != "visible":
                        continue
                    sheet.reset_dimensions()
                    sheet_lines: list[str] = []
                    for index, row in enumerate(sheet.iter_rows(), start=1):
                        scanned_rows += 1
                        if scanned_rows > 20000:
                            raise HTTPException(413, "XLSX vượt tổng giới hạn 20.000 dòng.")
                        if index > 10000 or len(row) > 256:
                            raise HTTPException(413, "Bảng XLSX vượt giới hạn 10.000 dòng hoặc 256 cột mỗi sheet.")
                        cells = []
                        for cell in row:
                            value = cell.value
                            if cell.data_type == "f" and not isinstance(value, str):
                                value = getattr(value, "text", None) or "[công thức bảng dữ liệu]"
                            cells.append("" if value is None else " ".join(str(value).split()))
                        if not any(cells):
                            continue
                        line = f"{index}\t" + "\t".join(cells)
                        characters += len(line.encode("utf-16-le")) // 2 + 1
                        if characters > MAX_SOURCE_CHARS:
                            raise HTTPException(413, "Văn bản vượt giới hạn 20.000 ký tự.")
                        sheet_lines.append(line)
                    if sheet_lines:
                        title = " ".join(sheet.title.split())
                        output.extend((f"## Sheet: {title} (cột đầu là số dòng Excel)", *sheet_lines, ""))
            finally:
                workbook.close()
    except (
        BadZipFile, DefusedXmlException, ElementTree.ParseError, InvalidFileException,
        KeyError, TypeError, ValueError, OverflowError, RuntimeError, OSError, zlib.error,
    ) as exc:
        raise HTTPException(422, "Không đọc được XLSX. Kiểm tra định dạng hoặc mật khẩu của tệp.") from exc
    return check_source_text("\n".join(output).rstrip("\n"), "XLSX không có dữ liệu trong các sheet hiển thị.")


def _ipynb_join(value: object) -> str:
    if isinstance(value, list):
        return "".join(str(item) for item in value)
    if isinstance(value, str):
        return value
    return ""


def _ipynb_cell_outputs(outputs: object) -> list[str]:
    if not isinstance(outputs, list):
        return []
    rendered: list[str] = []
    for out in outputs:
        if not isinstance(out, dict):
            continue
        out_type = str(out.get("output_type") or "")
        if "text" in out:
            chunk = _ipynb_join(out.get("text")).strip()
        elif isinstance(out.get("data"), dict) and "text/plain" in out["data"]:
            chunk = _ipynb_join(out["data"].get("text/plain")).strip()
        elif out_type == "error":
            ename = str(out.get("ename") or "Error")
            evalue = str(out.get("evalue") or "")
            chunk = f"{ename}: {evalue}".strip(": ")
        else:
            chunk = ""
        if chunk:
            rendered.append(chunk)
    return rendered


def extract_ipynb_text(data: bytes | bytearray) -> str:
    from fastapi import HTTPException
    try:
        raw_text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(422, "Tệp Jupyter Notebook (.ipynb) phải dùng mã hóa UTF-8.") from exc
    if "\x00" in raw_text:
        raise HTTPException(422, "Tệp Jupyter Notebook (.ipynb) chứa dữ liệu nhị phân.")
    try:
        notebook = json.loads(raw_text)
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(422, "Không đọc được Jupyter Notebook (.ipynb). Kiểm tra định dạng JSON.") from exc
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise HTTPException(422, "Jupyter Notebook (.ipynb) không hợp lệ (thiếu danh sách cells).")

    sections: list[str] = []
    for idx, cell in enumerate(notebook["cells"], start=1):
        if not isinstance(cell, dict):
            continue
        cell_type = str(cell.get("cell_type") or "unknown")
        source = _ipynb_join(cell.get("source")).strip("\r\n")
        outputs = _ipynb_cell_outputs(cell.get("outputs")) if cell_type == "code" else []
        if not source and not outputs:
            continue
        parts = [f"## Cell {idx} ({cell_type})"]
        if source:
            parts.append(source)
        if outputs:
            parts.append("[Output]\n" + "\n".join(outputs))
        sections.append("\n".join(parts))

    return check_source_text("\n\n".join(sections), "Jupyter Notebook (.ipynb) không có nội dung trong các cell.")


def _pptx_xml_text(root: ElementTree.Element) -> str:
    lines: list[str] = []

    def _local(tag: str) -> str:
        return tag.rpartition("}")[2]

    def _paragraph_text(p_elem: ElementTree.Element) -> str:
        tokens: list[str] = []
        for elem in p_elem.iter():
            loc = _local(elem.tag)
            if loc == "t" and elem.text:
                tokens.append(elem.text)
            elif loc == "tab":
                tokens.append("\t")
            elif loc in ("br", "cr"):
                tokens.append("\n")
        return "".join(tokens).strip()

    # Walk non-overlapping blocks: handle table rows (<a:tr>) without double-reading nested <a:txBody>/<a:p>.
    stack: list[ElementTree.Element] = [root]
    while stack:
        elem = stack.pop()
        loc = _local(elem.tag)
        if loc == "tr":
            cells: list[str] = []
            for tc in elem:
                if _local(tc.tag) != "tc":
                    continue
                cell_parts = [t for p in tc.iter() if _local(p.tag) == "p" for t in [_paragraph_text(p)] if t]
                cells.append(" / ".join(cell_parts))
            row_line = "\t".join(cells).strip()
            if row_line:
                lines.append(row_line)
        elif loc == "p":
            pt = _paragraph_text(elem)
            if pt:
                lines.append(pt)
        else:
            stack.extend(reversed(list(elem)))
    return "\n".join(lines).strip()


def _parse_xml_part(archive: ZipFile, member_name: str, xml_limit: int) -> ElementTree.Element:
    from fastapi import HTTPException
    with archive.open(member_name) as part:
        xml = part.read(xml_limit + 1)
    if len(xml) > xml_limit:
        raise HTTPException(413, "Nội dung PPTX vượt giới hạn xử lý.")
    return ElementTree.fromstring(xml, parser=ElementTree.XMLParser(target=_SourceDocumentBuilder()))


def extract_pptx_text(data: bytes | bytearray) -> str:
    from fastapi import HTTPException
    xml_limit = 2 * 1024 * 1024
    sections: list[str] = []
    try:
        with BytesIO(data) as package:
            with ZipFile(package) as archive:
                if sum(part.file_size for part in archive.infolist()) > 16 * 1024 * 1024:
                    raise HTTPException(413, "Nội dung PPTX vượt giới hạn xử lý.")
                names = archive.namelist()
                name_set = set(names)
                slides: list[tuple[int, str]] = []
                notes: dict[str, str] = {}
                notes_by_num: dict[int, str] = {}
                for member in names:
                    m_slide = _SLIDE_XML_RE.match(member)
                    if m_slide:
                        slides.append((int(m_slide.group(1)), member))
                        continue
                    m_note = _NOTES_XML_RE.match(member)
                    if m_note:
                        notes[member] = member
                        notes_by_num[int(m_note.group(1))] = member
                slides.sort(key=lambda pair: pair[0])

                used_notes: set[str] = set()
                for slide_num, slide_member in slides:
                    slide_root = _parse_xml_part(archive, slide_member, xml_limit)
                    slide_text = _pptx_xml_text(slide_root)

                    note_member: str | None = None
                    rels_member = f"ppt/slides/_rels/slide{slide_num}.xml.rels"
                    if rels_member in name_set:
                        rels_root = _parse_xml_part(archive, rels_member, xml_limit)
                        for rel in rels_root.iter():
                            if rel.tag.rpartition("}")[2] == "Relationship":
                                target = str(rel.attrib.get("Target") or "")
                                if "notesSlide" in target:
                                    resolved = PurePath("ppt/slides").joinpath(target)
                                    # Normalize relative ../notesSlides/notesSlideN.xml
                                    parts: list[str] = []
                                    for p in resolved.parts:
                                        if p == "..":
                                            if parts:
                                                parts.pop()
                                        elif p != ".":
                                            parts.append(p)
                                    cand = "/".join(parts)
                                    if cand in notes:
                                        note_member = cand
                                        break
                    if note_member is None and slide_num in notes_by_num:
                        note_member = notes_by_num[slide_num]

                    note_text = ""
                    if note_member and note_member not in used_notes:
                        used_notes.add(note_member)
                        note_root = _parse_xml_part(archive, note_member, xml_limit)
                        note_text = _pptx_xml_text(note_root)

                    if slide_text or note_text:
                        block = [f"## Slide {slide_num}"]
                        if slide_text:
                            block.append(slide_text)
                        if note_text:
                            block.append(f"[Notes]\n{note_text}")
                        sections.append("\n".join(block))

                for note_num in sorted(notes_by_num):
                    note_member = notes_by_num[note_num]
                    if note_member in used_notes:
                        continue
                    note_root = _parse_xml_part(archive, note_member, xml_limit)
                    note_text = _pptx_xml_text(note_root)
                    if note_text:
                        sections.append(f"## Notes {note_num}\n{note_text}")
    except (BadZipFile, KeyError, ValueError, RuntimeError, OSError, ElementTree.ParseError, zlib.error) as exc:
        raise HTTPException(422, "Không đọc được văn bản PPTX. Kiểm tra định dạng hoặc mật khẩu của tệp.") from exc
    return check_source_text("\n\n".join(sections), "PPTX không có văn bản trong các slide.")


def normalize_image_for_vision(data: bytes | bytearray, *, max_dim: int = 1600) -> str:
    """Validate PNG/JPEG/WebP image and normalize it to a bounded PNG base64 string for VLMs."""
    from fastapi import HTTPException
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, "Ảnh vượt giới hạn 12 megapixel.")
            if getattr(image, "is_animated", False):
                raise HTTPException(422, "Chỉ hỗ trợ ảnh tĩnh.")
            normalized = ImageOps.exif_transpose(image).convert("RGB")
            if max(normalized.width, normalized.height) > max_dim:
                normalized.thumbnail((max_dim, max_dim))
            buf = BytesIO()
            normalized.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Ảnh vượt giới hạn 12 megapixel.") from exc
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(422, "Không đọc được ảnh PNG, JPEG hoặc WebP.") from exc


def _ocr_lang_arg(executable: str, language_options: list[str]) -> str:
    try:
        res = subprocess.run(
            [executable, *language_options, "--list-langs"],
            capture_output=True, text=True, timeout=5, check=False,
            env={"PATH": os.defpath, "OMP_THREAD_LIMIT": "1"},
        )
        langs = {ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip() and not ln.startswith("List of")}
    except Exception:  # noqa: BLE001
        return "eng"
    if "vie" in langs and "eng" in langs:
        return "vie+eng"
    if "vie" in langs:
        return "vie"
    return "eng"


def extract_image_ocr(data: bytes | bytearray, *, timeout: float = 15, allow_empty: bool = False) -> str:
    from fastapi import HTTPException
    from PIL import Image, ImageOps, UnidentifiedImageError

    bundled = ROOT / ".ocr-runtime" / "usr"
    local_bin = bundled / "bin" / "tesseract"
    if local_bin.is_file():
        executable = str(local_bin)
        language_options = ["--tessdata-dir", str(bundled / "share/tesseract-ocr/5/tessdata")]
    else:
        executable = shutil.which("tesseract")
        language_options = []
    if not executable:
        if allow_empty:
            return ""
        raise HTTPException(503, "Máy chủ chưa cài OCR tiếng Việt và tiếng Anh.")
    lang = _ocr_lang_arg(executable, language_options)

    with tempfile.TemporaryDirectory(prefix="ao-image-text-") as temp:
        root = Path(temp)
        original = root / "input.png"
        extracted = root / "text.txt"
        try:
            with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(413, "Ảnh vượt giới hạn 12 megapixel.")
                if getattr(image, "is_animated", False):
                    raise HTTPException(422, "Chỉ hỗ trợ ảnh tĩnh.")
                ImageOps.exif_transpose(image).convert("L").save(original)
        except Image.DecompressionBombError as exc:
            raise HTTPException(413, "Ảnh vượt giới hạn 12 megapixel.") from exc
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(422, "Không đọc được ảnh PNG, JPEG hoặc WebP.") from exc
        output_limit = 80001
        try:
            result = subprocess.run(
                ["prlimit", "--as=536870912", f"--fsize={output_limit}", "--", executable,
                 str(original), str(root / "text"), *language_options, "-l", lang, "--psm", "3"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout, check=False,
                env={"PATH": os.defpath, "OMP_THREAD_LIMIT": "1"},
            )
        except (FileNotFoundError, PermissionError) as exc:
            if allow_empty:
                return ""
            raise HTTPException(503, "Máy chủ chưa cài OCR tiếng Việt và tiếng Anh.") from exc
        except subprocess.TimeoutExpired as exc:
            if allow_empty:
                return ""
            raise HTTPException(422, "Ảnh mất quá nhiều thời gian để đọc.") from exc
        if result.returncode == 127:
            if allow_empty:
                return ""
            raise HTTPException(503, "Máy chủ chưa cài OCR tiếng Việt và tiếng Anh.")
        if extracted.is_file() and extracted.stat().st_size >= output_limit:
            raise HTTPException(413, "Văn bản vượt giới hạn 20.000 ký tự.")
        if result.returncode or not extracted.is_file():
            if allow_empty:
                return ""
            raise HTTPException(422, "OCR không đọc được ảnh này.")
        text = extracted.read_text(encoding="utf-8", errors="replace").strip()
    if allow_empty and not text:
        return ""
    return check_source_text(text, "OCR không tìm thấy văn bản trong ảnh.")


def _pdf_ocr_pages(original: Path, pages: list[str]) -> str:
    from fastapi import HTTPException
    missing = {number for number, text in enumerate(pages, start=1) if not text.strip()}
    if len(missing) > 6:
        raise HTTPException(413, "PDF có hơn 6 trang cần OCR. Hãy chia PDF thành các tệp nhỏ hơn.")
    deadline = time.monotonic() + 40
    output = []
    has_text = False
    for number, text in enumerate(pages, start=1):
        if number in missing:
            prefix = original.parent / "page"
            image = prefix.with_suffix(".png")
            image.unlink(missing_ok=True)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HTTPException(422, "OCR PDF mất quá nhiều thời gian. Hãy thử ít trang hơn.")
            try:
                render = subprocess.run(
                    ["prlimit", "--as=536870912", "--fsize=16777216", "--", "pdftoppm",
                     "-f", str(number), "-l", str(number), "-scale-to", "2400", "-singlefile", "-png",
                     str(original), str(prefix)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=min(8, remaining), check=False,
                )
            except (FileNotFoundError, PermissionError) as exc:
                raise HTTPException(503, "Máy chủ chưa hỗ trợ chuyển trang PDF sang ảnh.") from exc
            except subprocess.TimeoutExpired as exc:
                raise HTTPException(422, f"Không thể xử lý trang {number} của PDF trong thời gian cho phép.") from exc
            if render.returncode == 127:
                raise HTTPException(503, "Máy chủ chưa hỗ trợ chuyển trang PDF sang ảnh.")
            if render.returncode or not image.is_file():
                raise HTTPException(422, f"Không thể đọc hình ảnh ở trang {number} của PDF.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HTTPException(422, "OCR PDF mất quá nhiều thời gian. Hãy thử ít trang hơn.")
            text = extract_image_ocr(image.read_bytes(), timeout=min(15, remaining), allow_empty=True)
        has_text |= bool(text.strip())
        label = f"[Trang {number} · OCR]" if number in missing else f"[Trang {number}]"
        output.append(f"{label}\n{text.strip() or '(Không tìm thấy chữ)'}")
    if not has_text:
        raise HTTPException(422, "OCR không tìm thấy văn bản trong PDF.")
    return "\n\n".join(output)


def extract_pdf_text(data: bytes | bytearray, *, max_pages: int | None = None) -> str:
    from fastapi import HTTPException
    if not data.startswith(b"%PDF-"):
        raise HTTPException(422, "Tệp không có định dạng PDF hợp lệ.")
    max_output_bytes = MAX_SOURCE_CHARS * 4 + 1
    with tempfile.TemporaryDirectory(prefix="ao-pdf-") as temp:
        original = Path(temp) / "source.pdf"
        extracted = Path(temp) / "source.txt"
        original.write_bytes(data)
        cmd = ["prlimit", "--as=536870912", f"--fsize={max_output_bytes}", "--", "pdftotext", "-enc", "UTF-8"]
        if max_pages is not None:
            cmd.extend(["-l", str(max(1, int(max_pages)) + 1)])
        cmd.extend([str(original), str(extracted)])
        try:
            result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8, check=False)
        except (FileNotFoundError, PermissionError) as exc:
            raise HTTPException(503, "Máy chủ chưa hỗ trợ đọc PDF.") from exc
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(422, "PDF mất quá nhiều thời gian để đọc.") from exc
        if result.returncode == 127:
            raise HTTPException(503, "Máy chủ chưa hỗ trợ đọc PDF.")
        if extracted.is_file() and extracted.stat().st_size >= max_output_bytes:
            raise HTTPException(413, "Văn bản trong PDF vượt giới hạn 20.000 ký tự.")
        if result.returncode or not extracted.is_file():
            raise HTTPException(422, "Không đọc được PDF. Kiểm tra tệp có hỏng hoặc khóa mật khẩu không.")
        text = extracted.read_text(encoding="utf-8", errors="replace")
        pages = text.removesuffix("\f").split("\f")
        if max_pages is not None and len(pages) > int(max_pages):
            raise HTTPException(413, f"PDF vượt giới hạn tối đa {int(max_pages)} trang.")
        if any(not page.strip() for page in pages):
            text = _pdf_ocr_pages(original, pages)
        else:
            text = text.replace("\f", "\n").strip()
    return check_source_text(text, "Không tìm thấy văn bản trong PDF.")


def parse_chat_attachments(
    raw_items: list[dict] | None,
    *,
    max_files: int = 4,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    max_pdf_pages: int | None = None,
    max_images: int | None = None,
) -> list[ExtractedAttachment]:
    """Decode and extract bounded file/image attachments sent to /api/chat."""
    from fastapi import HTTPException
    if not raw_items:
        return []
    if not isinstance(raw_items, list) or len(raw_items) > max_files:
        raise HTTPException(400, f"Chọn tối đa {max_files} tệp hoặc ảnh mỗi lần gửi.")
    parsed: list[ExtractedAttachment] = []
    image_count = 0
    limit_mib = max(1, round(max_upload_bytes / (1024 * 1024)))
    for item in raw_items:
        if not isinstance(item, dict):
            raise HTTPException(400, "Tệp đính kèm không hợp lệ.")
        name = str(item.get("name") or "").strip()
        encoded = item.get("data")
        if not name or not isinstance(encoded, str) or len(name) > 160:
            raise HTTPException(400, "Tên hoặc dữ liệu tệp đính kèm không hợp lệ.")
        if name != PurePath(name).name or any(ord(c) < 32 or c in ("/", "\\") for c in name) or name.startswith("."):
            raise HTTPException(400, "Tên tệp không hợp lệ.")
        ext = PurePath(name).suffix.lower()
        if ext not in ALL_EXTENSIONS:
            raise HTTPException(
                415,
                "Chỉ hỗ trợ TXT, MD, CSV, TSV, JSON, YAML, LOG, PY, JS, TS, HTML, CSS, SQL, SH, IPYNB, PDF, DOCX, XLSX, PPTX, PNG, JPEG và WebP.",
            )
        encoded = encoded.split("base64,", 1)[-1]
        if len(encoded) > ((max_upload_bytes + 2) // 3 * 4):
            raise HTTPException(413, f"Tệp {name} vượt giới hạn {limit_mib} MiB.")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(400, f"Không giải mã được tệp {name}.") from exc
        if not raw or len(raw) > max_upload_bytes:
            raise HTTPException(413, f"Tệp {name} rỗng hoặc vượt giới hạn {limit_mib} MiB.")

        warnings: list[str] = []
        if ext in TEXT_EXTENSIONS or ext in CODE_EXTENSIONS:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise HTTPException(422, f"Tệp văn bản {name} phải dùng mã hóa UTF-8.") from exc
            if "\x00" in text:
                raise HTTPException(422, f"Tệp {name} chứa dữ liệu nhị phân.")
            if len(text) > MAX_SOURCE_CHARS:
                warnings.append(f"Nội dung {name} bị cắt gọn ở {MAX_SOURCE_CHARS} ký tự đầu.")
                text = text[:MAX_SOURCE_CHARS]
            parsed.append(
                ExtractedAttachment(
                    name=name, kind="code" if ext in CODE_EXTENSIONS else "text", extension=ext, size_bytes=len(raw),
                    extracted_text=text, lines=len(text.splitlines()), warnings=warnings,
                )
            )
        elif ext == ".ipynb":
            text = extract_ipynb_text(raw)
            parsed.append(
                ExtractedAttachment(
                    name=name, kind="ipynb", extension=ext, size_bytes=len(raw),
                    extracted_text=text, lines=len(text.splitlines()),
                )
            )
        elif ext == ".pdf":
            text = extract_pdf_text(raw, max_pages=max_pdf_pages)
            parsed.append(
                ExtractedAttachment(
                    name=name, kind="pdf", extension=ext, size_bytes=len(raw),
                    extracted_text=text, lines=len(text.splitlines()),
                )
            )
        elif ext == ".docx":
            text = extract_docx_text(raw)
            parsed.append(
                ExtractedAttachment(
                    name=name, kind="docx", extension=ext, size_bytes=len(raw),
                    extracted_text=text, lines=len(text.splitlines()),
                )
            )
        elif ext == ".xlsx":
            text = extract_xlsx_text(raw)
            parsed.append(
                ExtractedAttachment(
                    name=name, kind="xlsx", extension=ext, size_bytes=len(raw),
                    extracted_text=text, lines=len(text.splitlines()),
                )
            )
        elif ext == ".pptx":
            text = extract_pptx_text(raw)
            parsed.append(
                ExtractedAttachment(
                    name=name, kind="pptx", extension=ext, size_bytes=len(raw),
                    extracted_text=text, lines=len(text.splitlines()),
                )
            )
        else:
            image_count += 1
            if max_images is not None and image_count > max_images:
                raise HTTPException(400, f"Chọn tối đa {max_images} ảnh mỗi lần gửi.")
            img_b64 = normalize_image_for_vision(raw)
            ocr_text = extract_image_ocr(raw, allow_empty=True)
            if not ocr_text:
                warnings.append("Ảnh không có chữ rõ để OCR; dựa vào phân tích thị giác nếu model hỗ trợ.")
            parsed.append(
                ExtractedAttachment(
                    name=name, kind="image", extension=ext, size_bytes=len(raw),
                    extracted_text=ocr_text, lines=len(ocr_text.splitlines()) if ocr_text else 0,
                    image_b64=img_b64, warnings=warnings,
                )
            )
    return parsed


def model_supports_vision(model_name: str, base_url: str | None = None) -> bool:
    """Check whether Ollama advertises `vision` capability for model_name (cached 5 min)."""
    override = os.environ.get("AO_VISION_CAPABLE")
    if override in ("0", "1"):
        return override == "1"
    from .ollama_client import ollama_headers, ollama_url

    url = (base_url or ollama_url()).rstrip("/")
    key = (url, model_name)
    now = time.monotonic()
    with _VISION_LOCK:
        cached = _VISION_CACHE.get(key)
        if cached and now - cached[0] < 300:
            return cached[1]
    capable = False
    try:
        with httpx.Client(timeout=2.5, trust_env=False) as client:
            resp = client.post(f"{url}/api/show", json={"model": model_name}, headers=ollama_headers(url))
            if resp.status_code == 200:
                caps = resp.json().get("capabilities") or []
                capable = isinstance(caps, list) and "vision" in caps
    except httpx.HTTPError:
        capable = "qwen4" in model_name.lower() or "gemma4" in model_name.lower() or "vl" in model_name.lower() or "llava" in model_name.lower()
    with _VISION_LOCK:
        _VISION_CACHE[key] = (now, capable)
    return capable
