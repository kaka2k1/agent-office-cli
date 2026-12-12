"""Fetch bibliographic metadata from the public Crossref works endpoint."""

import json
import re
from urllib.parse import quote, unquote

import httpx
from fastapi import HTTPException

_DOI = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+\Z", re.IGNORECASE | re.ASCII)
_PREFIX = re.compile(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", re.IGNORECASE)


def _doi(value: str) -> str:
    value = unquote(_PREFIX.sub("", value.strip())).strip()
    if not _DOI.fullmatch(value) or len(value) > 256:
        raise HTTPException(422, "Nhập mã DOI hoặc đường dẫn doi.org hợp lệ.")
    return value.lower()


def _first_label(value: object, limit: int) -> str:
    item = value[0] if isinstance(value, list) and value else value
    return " ".join(item.split())[:limit] if isinstance(item, str) else ""


def _record_text(record: dict, doi: str) -> str:
    title = _first_label(record.get("title"), 500)
    if not title:
        raise HTTPException(422, "Bản ghi DOI không có tiêu đề để nhập.")
    authors = []
    for person in (record.get("author") or [])[:8]:
        if isinstance(person, dict):
            name = " ".join(
                value for field in ("given", "family") if (value := _first_label(person.get(field), 80))
            )
            if name:
                authors.append(name)
    if authors and len(record["author"]) > 8:
        authors.append("và cộng sự")
    date_parts = (record.get("published") or record.get("issued") or {}).get("date-parts") or []
    year = date_parts[0][0] if date_parts and date_parts[0] else None
    venue = _first_label(record.get("container-title"), 250)
    lines = [f"## Nguồn Crossref · {doi}", f"Tiêu đề — {title}"]
    if authors:
        lines.append(f"Tác giả — {', '.join(authors)}")
    if isinstance(year, int):
        lines.append(f"Năm xuất bản — {year}")
    if venue:
        lines.append(f"Ấn phẩm — {venue}")
    lines.extend((
        f"DOI — https://doi.org/{quote(doi, safe='/():;')}",
        "Phạm vi — Thông tin thư mục từ Crossref. Bản ghi này không cung cấp nội dung hay kết luận của bài.",
    ))
    return "\n".join(lines)


async def _crossref_message(path: str = "", params: dict | None = None) -> dict:
    url = "https://api.crossref.org/works" + path
    content = bytearray()
    try:
        async with httpx.AsyncClient(timeout=8, follow_redirects=False, trust_env=False) as client:
            async with client.stream("GET", url, params=params, headers={"Accept": "application/json",
                                                         "User-Agent": "Agent-Office/1.0"}) as response:
                if response.status_code == 404:
                    raise HTTPException(404, "Crossref không tìm thấy DOI này.")
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    if len(content) + len(chunk) > 1024 * 1024:
                        raise HTTPException(502, "Bản ghi Crossref vượt giới hạn đọc.")
                    content.extend(chunk)
        record = json.loads(content)["message"]
        if not isinstance(record, dict):
            raise ValueError("unexpected Crossref message")
        return record
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Crossref phản hồi quá chậm. Hãy thử lại.") from exc
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        raise HTTPException(502, "Không đọc được bản ghi Crossref.") from exc


async def crossref_source(value: str) -> str:
    doi = _doi(value)
    record = await _crossref_message("/" + quote(doi, safe="/"))
    if str(record.get("DOI", "")).lower() != doi:
        raise HTTPException(502, "Crossref trả về DOI khác với yêu cầu.")
    return _record_text(record, doi)


async def crossref_search(value: str) -> list[dict]:
    query = " ".join(value.split())
    if len(query) < 3:
        raise HTTPException(422, "Nhập ít nhất 3 ký tự để tìm theo tiêu đề.")
    data = await _crossref_message(params={"query.bibliographic": query, "rows": 5, "select": "DOI,title,issued"})
    items = data.get("items")
    if not isinstance(items, list):
        raise HTTPException(502, "Không đọc được kết quả tìm kiếm Crossref.")
    results = []
    for item in items[:5]:
        if not isinstance(item, dict):
            continue
        title = _first_label(item.get("title"), 500)
        if not title:
            continue
        try:
            doi = _doi(str(item.get("DOI", "")))
            dates = (item.get("issued") or {}).get("date-parts") or []
            year = dates[0][0] if dates and dates[0] else None
        except (HTTPException, AttributeError, KeyError, TypeError, IndexError):
            continue
        results.append({"doi": doi, "title": title, "year": year if isinstance(year, int) else None})
    return results


_TASK_LOOKUP = re.compile(
    r"\b(?:tra(?:\s+cứu)?|kiểm tra|xác minh|look\s*up|verify)\s+(?:mã\s+)?doi\b",
    re.IGNORECASE,
)
_DOI_IN_TEXT = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE | re.ASCII)


def requested_dois(title: str, criteria: str = "") -> list[str]:
    """Only use explicit task instructions. Attached source text is never a lookup trigger."""
    task = f"{title}\n{criteria or ''}"
    if not _TASK_LOOKUP.search(task):
        return []
    ids = {}
    for match in _DOI_IN_TEXT.finditer(task):
        doi = match[0].rstrip(".;:").lower()
        if len(doi) <= 256 and _DOI.fullmatch(doi):
            ids[doi] = None
        if len(ids) == 2:
            break
    return list(ids)


async def lookup_task_dois(dois: list[str]) -> list[tuple[str, str | None, int]]:
    results = []
    for doi in dois:
        try:
            results.append((doi, await crossref_source(doi), 200))
        except HTTPException as exc:
            results.append((doi, None, exc.status_code))
    return results
