"""Pure-Python Tier-2 Machine Learning Engine (deterministic, zero LLM math).

Implements:
- Task intent detection (`detect_ml_task_kind`)
- Multi-format tabular & series extraction (`parse_tabular_data`)
- Ridge / OLS regression + forecasting (`run_regression_forecast`)
- Standardized L2 Softmax / Centroid classification (`run_classification`)
- MAD Z-score + IQR anomaly detection (`run_anomaly_detection`)
- EV/OCPP predictive maintenance risk reusing `orchestrator.iot_ocpp` (`run_maintenance_risk`)
- Deterministic K-Means++ clustering (`run_clustering`)
- Statistical feature extraction & correlations (`extract_statistical_features`)
- Composite tabular risk scoring (`run_tabular_scoring`)
- Unified entry point (`run_ml_engine`)

Uses optional `scikit-learn` when available and seamlessly runs pure Python otherwise.
"""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import random
import re
import statistics
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from .iot_ocpp import analyze_anomalies, predict_maintenance_risk, replay_ocpp_content
from .iot_replay import PartialMeterSample

_HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None

ML_TASK_TYPES = (
    "regression_forecast",
    "classification",
    "anomaly_detection",
    "clustering",
    "tabular_scoring",
    "feature_extraction",
    "maintenance_risk",
)

_CONCEPTUAL_QA_RE = re.compile(
    r"^(?:what is|explain|define|giai thich|dinh nghia|cho hoi)\b|"
    r"(?:\bla gi\b|\bhoat dong nhu the nao\b|\bco y nghia gi\b)[?!.\s]*$"
)

_OCPP_COLUMN_HINTS = {
    "charger_id",
    "connector",
    "connector_id",
    "voltage_v",
    "current_a",
    "energy_wh",
    "metervalue",
    "error_code",
}

_RISK_LABEL_WORDS = {
    "fault", "faulted", "error", "critical", "high", "fail", "failed",
    "overload", "overtemp", "trip", "tripped", "alarm", "lockout", "warning",
}


def _fold_text(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s.lower()).strip()


def _source_fields(src: Any) -> tuple[str, str, str, str]:
    if isinstance(src, dict):
        return (
            str(src.get("name") or "source"),
            str(src.get("kind") or "text"),
            str(src.get("extension") or "").lower(),
            str(src.get("extracted_text") or ""),
        )
    return (
        str(getattr(src, "name", "source") or "source"),
        str(getattr(src, "kind", "text") or "text"),
        str(getattr(src, "extension", "") or "").lower(),
        str(getattr(src, "extracted_text", "") or ""),
    )


def _iter_sources(attachments: Any = (), remembered_sources: Any = ()) -> list[tuple[str, str, str, str]]:
    items: list[tuple[str, str, str, str]] = []
    for src in tuple(attachments or ()) + tuple(remembered_sources or ()):
        name, kind, ext, text = _source_fields(src)
        if text.strip():
            items.append((name, kind, ext, text))
    return items


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip()
    if not s or s.lower() in {"na", "nan", "null", "none", "n/a", "-", "inf", "-inf"}:
        return None
    if s.endswith("%"):
        s = s[:-1].strip()
    try:
        f = float(s)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


def _quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _looks_like_ocpp_lines(raw_text: str) -> bool:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return False
    hits = 0
    for ln in lines[:10]:
        if not ln.startswith("{"):
            return False
        try:
            obj = json.loads(ln)
        except (json.JSONDecodeError, ValueError):
            return False
        if isinstance(obj, dict) and "charger_id" in obj and isinstance(obj.get("frame"), list):
            hits += 1
    return hits >= 1


def _has_inline_numeric_data(text: str) -> bool:
    if "|" in text and "---" in text:
        return True
    if re.search(r"\[(?:\s*-?\d+(?:\.\d+)?\s*,){2,}\s*-?\d+(?:\.\d+)?\s*\]", text):
        return True
    if re.search(r"(?:-?\d+(?:\.\d+)?\s*[,;]\s*){2,}-?\d+(?:\.\d+)?", text):
        return True
    nums = re.findall(r"(?<![A-Za-z0-9_.-])-?\d+(?:\.\d+)?(?![A-Za-z0-9_.-])", text)
    return len(nums) >= 4


def detect_ml_task_kind(
    text: str,
    attachments: Any = (),
    remembered_sources: Any = (),
) -> str | None:
    """Detect one of the 7 Tier-2 ML task kinds, or None if not an ML request."""
    folded = _fold_text(text)
    sources = _iter_sources(attachments, remembered_sources)
    has_data_context = bool(sources) or _has_inline_numeric_data(text or "")

    if not folded:
        return None
    if not has_data_context and _CONCEPTUAL_QA_RE.search(folded):
        return None

    has_ocpp_source = any(
        _looks_like_ocpp_lines(s_text)
        or any(tok in s_text.lower() for tok in ("charger_id", "metervalue", "statusnotification"))
        for _, _, _, s_text in sources
    )

    if re.search(
        r"\b(?:rui ro bao tri|bao tri du doan|predictive maintenance|maintenance risk|"
        r"du bao hong|suc khoe tram sac|ocpp risk|connector risk)\b",
        folded,
    ) or (
        (has_ocpp_source or "ocpp" in folded or "tram sac" in folded or "ev charger" in folded)
        and re.search(r"\b(?:bao tri|maintenance|rui ro|risk|hong hoc|danh gia)\b", folded)
    ):
        return "maintenance_risk"

    if re.search(
        r"\b(?:bat thuong|anomal\w*|outlier\w*|ngoai lai|z-?score|mad|iqr|dot bien|spike)\b",
        folded,
    ):
        return "anomaly_detection"

    if re.search(
        r"\b(?:du bao|forecast\w*|hoi quy|regress\w*|ridge|ols|xu huong|trend|slope|"
        r"du doan gia tri|predict next|next step|buoc tiep theo)\b",
        folded,
    ):
        return "regression_forecast"

    if re.search(
        r"\b(?:phan cum|cluster\w*|k-?means|gom nhom|phan nhom)\b",
        folded,
    ):
        return "clustering"

    if re.search(
        r"\b(?:phan loai|classif\w*|du doan nhan|predict label|softmax|logistic|centroid|gan nhan|phan lop)\b",
        folded,
    ):
        return "classification"

    if re.search(
        r"\b(?:cham diem|risk score|tabular scor\w*|scoring|bang diem|xep hang rui ro|"
        r"composite score|tinh diem rui ro)\b",
        folded,
    ):
        return "tabular_scoring"

    if re.search(
        r"\b(?:trich xuat dac trung|feature extract\w*|thong ke mo ta|descriptive stat\w*|"
        r"tuong quan|correlat\w*|phan vi|percentile\w*|skew\w*|summary stats)\b",
        folded,
    ):
        return "feature_extraction"

    return None


# ---------------------------------------------------------------------------
# Tabular & time-series parsing
# ---------------------------------------------------------------------------

def _build_tabular_result(
    rows: list[dict[str, Any]],
    columns: list[str],
    *,
    source_name: str,
    fmt: str,
    sheets: list[str] | None = None,
    raw_ocpp_content: bytes | None = None,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    if not rows or not columns:
        return {
            "source_name": source_name,
            "format": "empty",
            "columns": [],
            "numeric_columns": {},
            "categorical_columns": {},
            "rows": [],
            "row_count": 0,
            "sheets": sheets or [],
            "raw_ocpp_content": raw_ocpp_content,
            "warnings": warnings or [],
        }

    numeric_columns: dict[str, list[float | None]] = {}
    categorical_columns: dict[str, list[str | None]] = {}

    for col in columns:
        parsed_nums: list[float | None] = []
        parsed_strs: list[str | None] = []
        non_empty = 0
        num_hits = 0
        for row in rows:
            val = row.get(col)
            if val is None or (isinstance(val, str) and not val.strip()):
                parsed_nums.append(None)
                parsed_strs.append(None)
                continue
            non_empty += 1
            num = _to_float(val)
            if num is not None:
                num_hits += 1
                parsed_nums.append(num)
            else:
                parsed_nums.append(None)
            parsed_strs.append(str(val).strip())

        if non_empty > 0 and num_hits >= 1 and (num_hits / non_empty) >= 0.7:
            numeric_columns[col] = parsed_nums
        else:
            categorical_columns[col] = parsed_strs

    return {
        "source_name": source_name,
        "format": fmt,
        "columns": list(columns),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "rows": rows,
        "row_count": len(rows),
        "sheets": sheets or [],
        "raw_ocpp_content": raw_ocpp_content,
        "warnings": warnings or [],
    }


def _rows_from_matrix(matrix: list[list[str]]) -> tuple[list[str], list[dict[str, Any]]]:
    cleaned = [[c.strip() for c in row] for row in matrix if any(c.strip() for c in row)]
    if not cleaned:
        return [], []
    width = max(len(r) for r in cleaned)
    padded = [r + [""] * (width - len(r)) for r in cleaned]

    first_row = padded[0]
    first_all_numeric = all(_to_float(c) is not None for c in first_row if c != "") and any(c != "" for c in first_row)
    if first_all_numeric and len(padded) >= 1:
        headers = [f"col_{i}" for i in range(width)]
        data_rows = padded
    else:
        seen: Counter[str] = Counter()
        headers = []
        for idx, raw_h in enumerate(first_row):
            base = raw_h or f"col_{idx}"
            seen[base] += 1
            headers.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
        data_rows = padded[1:]

    rows = [dict(zip(headers, r)) for r in data_rows]
    return headers, rows


def _parse_xlsx_extracted_text(raw_text: str, source_name: str) -> dict[str, Any] | None:
    lines = raw_text.splitlines()
    sheet_blocks: list[tuple[str, bool, list[list[str]]]] = []
    cur_title: str | None = None
    cur_has_row_col = False
    cur_rows: list[list[str]] = []

    for ln in lines:
        m = re.match(r"^## Sheet:\s*(.+)$", ln.strip())
        if m:
            if cur_title is not None and cur_rows:
                sheet_blocks.append((cur_title, cur_has_row_col, cur_rows))
            title_raw = m.group(1).strip()
            has_row_marker = "(cột đầu là số dòng Excel)" in title_raw or "(cot dau la so dong Excel)" in _fold_text(title_raw)
            cur_title = re.sub(r"\s*\([^)]*số dòng Excel[^)]*\)\s*$", "", title_raw).strip()
            cur_has_row_col = has_row_marker
            cur_rows = []
            continue
        if cur_title is not None and ln.strip():
            cur_rows.append(ln.split("\t"))

    if cur_title is not None and cur_rows:
        sheet_blocks.append((cur_title, cur_has_row_col, cur_rows))

    if not sheet_blocks:
        return None

    sheet_names = [b[0] for b in sheet_blocks]
    chosen_matrix: list[list[str]] | None = None
    for _, has_marker, matrix in sheet_blocks:
        stripped = matrix
        if matrix and all(len(r) >= 2 and r[0].strip().isdigit() for r in matrix):
            first_col_nums = [int(r[0].strip()) for r in matrix]
            is_increasing = all(b > a for a, b in zip(first_col_nums, first_col_nums[1:]))
            if has_marker or (first_col_nums[0] == 1 and is_increasing):
                stripped = [r[1:] for r in matrix]
        if len(stripped) >= 2:
            chosen_matrix = stripped
            break
    if chosen_matrix is None:
        _, has_marker, matrix = sheet_blocks[0]
        if matrix and all(len(r) >= 2 and r[0].strip().isdigit() for r in matrix):
            chosen_matrix = [r[1:] for r in matrix]
        else:
            chosen_matrix = matrix

    headers, rows = _rows_from_matrix(chosen_matrix)
    return _build_tabular_result(rows, headers, source_name=source_name, fmt="xlsx", sheets=sheet_names)


def _parse_json_text(raw_text: str, source_name: str) -> dict[str, Any] | None:
    stripped = raw_text.strip()
    if not stripped:
        return None

    if _looks_like_ocpp_lines(stripped):
        ocpp_bytes = stripped.encode("utf-8")
        try:
            rep = replay_ocpp_content(ocpp_bytes)
            snaps = rep.get("ocpp_connector_snapshots") or []
            if snaps:
                cols = list(snaps[0].keys())
                return _build_tabular_result(
                    snaps, cols, source_name=source_name, fmt="ocpp", raw_ocpp_content=ocpp_bytes
                )
        except Exception:  # noqa: BLE001
            pass
        return _build_tabular_result(
            [{"ocpp_line": i + 1} for i, _ in enumerate(stripped.splitlines())],
            ["ocpp_line"],
            source_name=source_name,
            fmt="ocpp",
            raw_ocpp_content=ocpp_bytes,
        )

    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        # Try JSONL of dicts
        objs: list[dict[str, Any]] = []
        for ln in stripped.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except (json.JSONDecodeError, ValueError):
                return None
            if not isinstance(obj, dict):
                return None
            objs.append(obj)
        if not objs:
            return None
        parsed = objs

    if isinstance(parsed, list):
        if not parsed:
            return None
        if all(isinstance(x, dict) for x in parsed):
            cols: list[str] = []
            seen: set[str] = set()
            for obj in parsed:
                for k in obj:
                    ks = str(k)
                    if ks not in seen:
                        seen.add(ks)
                        cols.append(ks)
            rows = [{c: obj.get(c) for c in cols} for obj in parsed]
            return _build_tabular_result(rows, cols, source_name=source_name, fmt="json")
        if all(_to_float(x) is not None for x in parsed):
            rows = [{"value": _to_float(x)} for x in parsed]
            return _build_tabular_result(rows, ["value"], source_name=source_name, fmt="json")

    if isinstance(parsed, dict):
        list_cols = {str(k): v for k, v in parsed.items() if isinstance(v, list) and len(v) >= 1}
        if list_cols:
            max_len = max(len(v) for v in list_cols.values())
            cols = list(list_cols.keys())
            rows = [
                {c: (list_cols[c][i] if i < len(list_cols[c]) else None) for c in cols}
                for i in range(max_len)
            ]
            return _build_tabular_result(rows, cols, source_name=source_name, fmt="json")
    return None


def _parse_markdown_table(raw_text: str, source_name: str) -> dict[str, Any] | None:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    table_lines: list[list[str]] = []
    for ln in lines:
        if "|" in ln and ln.count("|") >= 2:
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) or not c for c in cells):
                continue
            table_lines.append(cells)
        elif table_lines:
            break
    if len(table_lines) < 2:
        return None
    headers, rows = _rows_from_matrix(table_lines)
    return _build_tabular_result(rows, headers, source_name=source_name, fmt="markdown_table")


def _extract_delimited_block(lines: list[str], delim: str) -> list[str] | None:
    """Find best contiguous delimited table block even when surrounded by prose (DOCX/PPTX/IPYNB)."""
    if not lines:
        return None
    best_block: list[str] | None = None
    best_score = 0
    cur_block: list[str] = []
    cur_cols: int | None = None
    for ln in lines:
        cnt = ln.count(delim)
        if cnt >= 1 and (cur_cols is None or abs(cnt - cur_cols) <= 1):
            if cur_cols is None:
                cur_cols = cnt
            cur_block.append(ln)
        else:
            if len(cur_block) >= 2:
                score = len(cur_block) * sum(line.count(delim) for line in cur_block)
                if score > best_score:
                    best_score = score
                    best_block = cur_block
            cur_block = [ln] if cnt >= 1 else []
            cur_cols = cnt if cnt >= 1 else None
    if len(cur_block) >= 2:
        score = len(cur_block) * sum(line.count(delim) for line in cur_block)
        if score > best_score:
            best_block = cur_block
    return best_block


def _parse_delimited_text(raw_text: str, source_name: str, *, preferred_delim: str | None = None) -> dict[str, Any] | None:
    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    candidates = [preferred_delim] if preferred_delim else ["\t", ",", ";"]
    best_delim = None
    best_lines: list[str] | None = None
    best_score = 0
    for delim in candidates:
        counts = [ln.count(delim) for ln in lines[:20]]
        if counts and min(counts) >= 1 and len(set(counts[:5])) <= 2:
            score = len(lines) * sum(counts)
            if score > best_score:
                best_score = score
                best_delim = delim
                best_lines = lines
        else:
            block = _extract_delimited_block(lines, delim)
            if block:
                score = len(block) * sum(ln.count(delim) for ln in block[:20])
                if score > best_score:
                    best_score = score
                    best_delim = delim
                    best_lines = block
    if best_delim is None or not best_lines:
        return None
    try:
        matrix = list(csv.reader(io.StringIO("\n".join(best_lines)), delimiter=best_delim))
    except csv.Error:
        return None
    if len(matrix) < 2 or max(len(r) for r in matrix) < 2:
        return None
    headers, rows = _rows_from_matrix(matrix)
    fmt = "tsv" if best_delim == "\t" else "csv"
    return _build_tabular_result(rows, headers, source_name=source_name, fmt=fmt)


def _parse_inline_series(raw_text: str, source_name: str) -> dict[str, Any] | None:
    # Named bracketed/list columns: e.g. x=[1,2,3], y=[4,5,6] or temp: 10, 12, 14
    named_cols: dict[str, list[float]] = {}
    for m in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]{0,31})\s*[:=]\s*\[([^\]]+)\]",
        raw_text,
    ):
        col = m.group(1)
        nums = [_to_float(part) for part in re.split(r"[,;\s]+", m.group(2).strip()) if part.strip()]
        valid = [x for x in nums if x is not None]
        if len(valid) >= 2 and len(valid) == len(nums):
            named_cols[col] = valid

    if named_cols:
        n = min(len(v) for v in named_cols.values())
        cols = list(named_cols.keys())
        rows = [{c: named_cols[c][i] for c in cols} for i in range(n)]
        return _build_tabular_result(rows, cols, source_name=source_name, fmt="inline_series")

    # Comma or semicolon separated numeric list (at least 3 numbers)
    for m in re.finditer(r"(-?\d+(?:\.\d+)?(?:\s*[,;]\s*-?\d+(?:\.\d+)?){2,})", raw_text):
        parts = [p.strip() for p in re.split(r"[,;]", m.group(1)) if p.strip()]
        nums = [_to_float(p) for p in parts]
        valid = [x for x in nums if x is not None]
        if len(valid) >= 3:
            rows = [{"value": x} for x in valid]
            return _build_tabular_result(rows, ["value"], source_name=source_name, fmt="inline_series")

    # Whitespace-separated numeric sequence on a line or after colon (excluding step hints like "3 buoc")
    cleaned = re.sub(r"\b(?:k|horizon|step|top)\s*=\s*\d+\b", " ", raw_text, flags=re.IGNORECASE)
    for line in cleaned.splitlines():
        m_seq = re.search(r"(?:^|[:=])\s*((?:-?\d+(?:\.\d+)?\s+){2,}-?\d+(?:\.\d+)?)\s*$", line.strip())
        if m_seq:
            vals = [_to_float(tok) for tok in m_seq.group(1).split()]
            valid = [x for x in vals if x is not None]
            if len(valid) >= 3:
                rows = [{"value": x} for x in valid]
                return _build_tabular_result(rows, ["value"], source_name=source_name, fmt="inline_series")
    return None


def _parse_single_source_text(raw_text: str, *, source_name: str, ext: str = "") -> dict[str, Any] | None:
    if not raw_text or not raw_text.strip():
        return None
    if ext == ".xlsx" or "## Sheet:" in raw_text:
        res = _parse_xlsx_extracted_text(raw_text, source_name)
        if res and res["row_count"] > 0:
            return res
    if ext in (".json", ".jsonl", ".ndjson") or raw_text.lstrip().startswith(("{", "[")):
        res = _parse_json_text(raw_text, source_name)
        if res and res["row_count"] > 0:
            return res
    if "|" in raw_text:
        res = _parse_markdown_table(raw_text, source_name)
        if res and res["row_count"] > 0:
            return res
    pref = "\t" if ext == ".tsv" else ("," if ext == ".csv" else None)
    res = _parse_delimited_text(raw_text, source_name, preferred_delim=pref)
    if res and res["row_count"] > 0:
        return res
    return _parse_inline_series(raw_text, source_name)


def parse_tabular_data(
    text: str,
    attachments: Any = (),
    remembered_sources: Any = (),
) -> dict[str, Any]:
    """Extract numeric and categorical columns from attachments, remembered sources, or inline text."""
    for name, kind, ext, s_text in _iter_sources(attachments, remembered_sources):
        if kind == "image":
            continue
        parsed = _parse_single_source_text(s_text, source_name=name, ext=ext)
        if parsed and parsed["row_count"] > 0:
            return parsed

    parsed_inline = _parse_single_source_text(text or "", source_name="inline", ext="")
    if parsed_inline and parsed_inline["row_count"] > 0:
        return parsed_inline

    return _build_tabular_result([], [], source_name="none", fmt="empty")


# ---------------------------------------------------------------------------
# Pure-Python linear algebra & statistical helpers
# ---------------------------------------------------------------------------

def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("Singular matrix in linear solver")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r == col or aug[r][col] == 0.0:
                continue
            factor = aug[r][col]
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _complete_numeric_matrix(
    data: dict[str, Any],
    cols: list[str],
) -> tuple[list[int], list[list[float]]]:
    num_cols = data.get("numeric_columns") or {}
    n_rows = data.get("row_count") or 0
    valid_indices: list[int] = []
    matrix: list[list[float]] = []
    for i in range(n_rows):
        row_vals: list[float] = []
        ok = True
        for c in cols:
            v = num_cols[c][i]
            if v is None:
                ok = False
                break
            row_vals.append(v)
        if ok:
            valid_indices.append(i)
            matrix.append(row_vals)
    return valid_indices, matrix


def _standardize_matrix(matrix: list[list[float]]) -> tuple[list[list[float]], list[float], list[float]]:
    n = len(matrix)
    d = len(matrix[0]) if n else 0
    means = [sum(matrix[i][j] for i in range(n)) / n for j in range(d)]
    stds: list[float] = []
    for j in range(d):
        var = sum((matrix[i][j] - means[j]) ** 2 for i in range(n)) / n
        sd = math.sqrt(var)
        stds.append(sd if sd > 1e-12 else 1.0)
    scaled = [[(matrix[i][j] - means[j]) / stds[j] for j in range(d)] for i in range(n)]
    return scaled, means, stds


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return None
    return max(-1.0, min(1.0, num / (dx * dy)))


def _column_stats(vals: list[float], missing_count: int) -> dict[str, Any]:
    n = len(vals)
    svals = sorted(vals)
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / (n - 1) if n > 1 else 0.0
    std = math.sqrt(max(0.0, var))
    p25 = _quantile(svals, 0.25)
    med = _quantile(svals, 0.50)
    p75 = _quantile(svals, 0.75)
    pop_std = math.sqrt(sum((x - mean) ** 2 for x in vals) / n)
    if n >= 3 and pop_std > 1e-12:
        skew = sum(((x - mean) / pop_std) ** 3 for x in vals) / n
    else:
        skew = 0.0
    return {
        "count": n,
        "missing": missing_count,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "min": round(svals[0], 6),
        "p25": round(p25, 6),
        "median": round(med, 6),
        "p75": round(p75, 6),
        "max": round(svals[-1], 6),
        "iqr": round(p75 - p25, 6),
        "skew": round(skew, 6),
    }


def _extract_horizon(text: str, default: int = 3) -> int:
    m = re.search(r"\b(?:horizon|steps?|buoc)\s*[:=]?\s*(\d+)\b|\b(\d+)\s*(?:buoc|steps?)\b", _fold_text(text))
    if m:
        val = int(m.group(1) or m.group(2))
        return max(1, min(24, val))
    return default


def _extract_k(text: str) -> int | None:
    m = re.search(r"\bk\s*=\s*(\d+)\b|\b(\d+)\s*(?:cum|clusters?|nhom)\b", _fold_text(text))
    if m:
        val = int(m.group(1) or m.group(2))
        return max(2, min(12, val))
    return None


# ---------------------------------------------------------------------------
# Tier-2 ML algorithms
# ---------------------------------------------------------------------------

def run_regression_forecast(
    data: dict[str, Any],
    *,
    target_col: str | None = None,
    feature_cols: list[str] | None = None,
    horizon: int | None = None,
    alpha: float = 1e-4,
    text: str = "",
) -> dict[str, Any]:
    """Linear / Ridge regression with R2, RMSE, trend slope, and multi-step forecasting."""
    num_cols = data.get("numeric_columns") or {}
    if not num_cols:
        return {"ok": False, "error": "Không có cột dữ liệu số hợp lệ để chạy hồi quy/dự báo."}

    h = horizon if horizon is not None else _extract_horizon(text, default=3)
    all_num_names = list(num_cols.keys())

    if target_col is None:
        folded = _fold_text(text)
        for cname in all_num_names:
            if _fold_text(cname) in folded and re.search(
                rf"\b(?:du bao|predict|target|forecast)\b[^.\n]*\b{re.escape(_fold_text(cname))}\b", folded
            ):
                target_col = cname
                break
        if target_col is None:
            target_col = all_num_names[-1]

    if target_col not in num_cols:
        return {"ok": False, "error": f"Không tìm thấy cột mục tiêu số `{target_col}`."}

    if feature_cols is None:
        feature_cols = [c for c in all_num_names if c != target_col]

    # Case 1: 1D numeric series -> regress y against time step t = 0..n-1
    if not feature_cols:
        y_vals = [v for v in num_cols[target_col] if v is not None]
        if len(y_vals) < 2:
            return {"ok": False, "error": "Cần ít nhất 2 điểm dữ liệu số để hồi quy và dự báo xu hướng."}
        x_matrix = [[float(i)] for i in range(len(y_vals))]
        used_features = ["step_index"]
        row_indices = list(range(len(y_vals)))
    else:
        used_features = list(feature_cols)
        row_indices, full_rows = _complete_numeric_matrix(data, [*used_features, target_col])
        if len(full_rows) < 2:
            return {"ok": False, "error": "Cần ít nhất 2 dòng dữ liệu số đầy đủ để chạy hồi quy."}
        x_matrix = [r[:-1] for r in full_rows]
        y_vals = [r[-1] for r in full_rows]

    n = len(y_vals)
    d = len(x_matrix[0])
    x_scaled, x_means, x_stds = _standardize_matrix(x_matrix)
    y_mean = sum(y_vals) / n

    backend = "pure_python"
    if _HAS_SKLEARN and n >= 4:
        try:
            from sklearn.linear_model import Ridge

            model = Ridge(alpha=alpha)
            model.fit(x_scaled, y_vals)
            w_scaled = [float(c) for c in model.coef_]
            intercept_scaled = float(model.intercept_)
            backend = "sklearn"
        except Exception:  # noqa: BLE001
            w_scaled, intercept_scaled = _fit_ridge_scaled(x_scaled, y_vals, alpha=alpha)
    else:
        w_scaled, intercept_scaled = _fit_ridge_scaled(x_scaled, y_vals, alpha=alpha)

    weights = [w_scaled[j] / x_stds[j] for j in range(d)]
    intercept = intercept_scaled - sum(weights[j] * x_means[j] for j in range(d))

    preds = [intercept + sum(weights[j] * x_matrix[i][j] for j in range(d)) for i in range(n)]
    residuals = [y_vals[i] - preds[i] for i in range(n)]
    ss_res = sum(r * r for r in residuals)
    ss_tot = sum((y - y_mean) ** 2 for y in y_vals)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else (1.0 if ss_res < 1e-12 else 0.0)
    rmse = math.sqrt(ss_res / n)
    mae = sum(abs(r) for r in residuals) / n

    # Multi-step forecast (supported natively for 1D series or monotonic first feature)
    forecasts: list[dict[str, Any]] = []
    if d == 1:
        x_vals = [r[0] for r in x_matrix]
        diffs = [x_vals[i + 1] - x_vals[i] for i in range(n - 1) if x_vals[i + 1] != x_vals[i]]
        step_dx = statistics.median(diffs) if diffs else 1.0
        last_x = x_vals[-1]
        for k in range(1, h + 1):
            fx = last_x + k * step_dx
            fy = intercept + weights[0] * fx
            forecasts.append({
                "step": k,
                used_features[0]: round(fx, 6),
                "predicted": round(fy, 6),
            })
        primary_slope = weights[0]
    else:
        # Also fit auxiliary time-trend on y_vals for multi-step forecast
        t_x = [[float(i)] for i in range(n)]
        tx_scaled, tx_means, tx_stds = _standardize_matrix(t_x)
        tw_s, ti_s = _fit_ridge_scaled(tx_scaled, y_vals, alpha=alpha)
        t_slope = tw_s[0] / tx_stds[0]
        t_intercept = ti_s - t_slope * tx_means[0]
        for k in range(1, h + 1):
            t_next = float(n - 1 + k)
            forecasts.append({
                "step": k,
                "step_index": int(t_next),
                "predicted": round(t_intercept + t_slope * t_next, 6),
            })
        primary_slope = weights[0]

    trend_direction = "flat"
    if primary_slope > 1e-9:
        trend_direction = "increasing"
    elif primary_slope < -1e-9:
        trend_direction = "decreasing"

    metrics = {
        "r2": round(r2, 6),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "slope": round(primary_slope, 6),
        "intercept": round(intercept, 6),
        "trend_direction": trend_direction,
        "n_samples": n,
        "alpha": alpha,
        "backend": backend,
    }
    coefficients = {feat: round(w, 6) for feat, w in zip(used_features, weights)}
    return {
        "ok": True,
        "algorithm": f"ridge_regression ({backend})",
        "target_column": target_col,
        "feature_columns": used_features,
        "coefficients": coefficients,
        "metrics": metrics,
        "fitted_predictions": [
            {"row_index": row_indices[i], "actual": round(y_vals[i], 6), "predicted": round(preds[i], 6)}
            for i in range(n)
        ],
        "forecasts": forecasts,
    }


def _fit_ridge_scaled(x_scaled: list[list[float]], y_vals: list[float], *, alpha: float) -> tuple[list[float], float]:
    n = len(y_vals)
    d = len(x_scaled[0])
    # Center y so intercept is simply mean(y) when x is standardized (zero mean).
    y_mean = sum(y_vals) / n
    yc = [y - y_mean for y in y_vals]
    xtx = [[0.0 for _ in range(d)] for _ in range(d)]
    xty = [0.0 for _ in range(d)]
    for i in range(n):
        xi = x_scaled[i]
        yi = yc[i]
        for a in range(d):
            xty[a] += xi[a] * yi
            for b in range(a, d):
                xtx[a][b] += xi[a] * xi[b]
    for a in range(d):
        xtx[a][a] += max(alpha, 1e-9)
        for b in range(a):
            xtx[a][b] = xtx[b][a]
    w_scaled = _solve_linear_system(xtx, xty)
    return w_scaled, y_mean


def _softmax(logits: list[float]) -> list[float]:
    mx = max(logits)
    exps = [math.exp(max(-50.0, min(50.0, z - mx))) for z in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _fit_softmax_gd(
    x_scaled: list[list[float]],
    y_idx: list[int],
    num_classes: int,
    *,
    l2: float = 1e-2,
    lr: float = 0.25,
    epochs: int = 350,
) -> tuple[list[list[float]], list[float]]:
    n = len(x_scaled)
    d = len(x_scaled[0])
    weights = [[0.0 for _ in range(d)] for _ in range(num_classes)]
    biases = [0.0 for _ in range(num_classes)]
    for _ in range(epochs):
        grad_w = [[0.0 for _ in range(d)] for _ in range(num_classes)]
        grad_b = [0.0 for _ in range(num_classes)]
        for i in range(n):
            xi = x_scaled[i]
            logits = [biases[c] + sum(weights[c][j] * xi[j] for j in range(d)) for c in range(num_classes)]
            probs = _softmax(logits)
            target = y_idx[i]
            for c in range(num_classes):
                err = probs[c] - (1.0 if c == target else 0.0)
                grad_b[c] += err
                for j in range(d):
                    grad_w[c][j] += err * xi[j]
        for c in range(num_classes):
            biases[c] -= lr * (grad_b[c] / n)
            for j in range(d):
                weights[c][j] -= lr * ((grad_w[c][j] / n) + l2 * weights[c][j])
    return weights, biases


def _macro_f1(y_true: list[int], y_pred: list[int], num_classes: int) -> float:
    f1s: list[float] = []
    for c in range(num_classes):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def run_classification(
    data: dict[str, Any],
    *,
    target_col: str | None = None,
    text: str = "",
    l2: float = 1e-2,
) -> dict[str, Any]:
    """Tabular / text classification using standardized L2 softmax or centroid classifier."""
    num_cols = data.get("numeric_columns") or {}
    cat_cols = data.get("categorical_columns") or {}
    rows = data.get("rows") or []
    if not rows:
        return {"ok": False, "error": "Không có dữ liệu bảng để thực hiện phân loại."}

    # Choose target categorical column
    if target_col is None:
        preferred = ("label", "class", "target", "category", "y", "status", "fault", "loai", "nhan")
        for p in preferred:
            for c in cat_cols:
                if _fold_text(c) == p:
                    target_col = c
                    break
            if target_col:
                break
        if target_col is None and cat_cols:
            target_col = list(cat_cols.keys())[-1]

    if target_col is None or target_col not in cat_cols:
        return {"ok": False, "error": "Thiếu cột nhãn phân loại (categorical target column)."}

    raw_labels = cat_cols[target_col]
    labeled_idx = [i for i, lbl in enumerate(raw_labels) if lbl is not None and lbl != ""]
    unlabeled_idx = [i for i, lbl in enumerate(raw_labels) if lbl is None or lbl == ""]

    if len(labeled_idx) < 2:
        return {"ok": False, "error": "Cần ít nhất 2 mẫu có nhãn để huấn luyện bộ phân loại."}

    classes = sorted({str(raw_labels[i]) for i in labeled_idx})
    if len(classes) < 2:
        return {"ok": False, "error": f"Cột `{target_col}` chỉ có 1 lớp ({classes[0]}); cần >= 2 lớp để phân loại."}
    cls_to_idx = {c: idx for idx, c in enumerate(classes)}

    feature_names = list(num_cols.keys())
    use_text_bow = False
    if feature_names:
        # Impute missing numeric values with column mean of labeled rows
        col_means: dict[str, float] = {}
        for c in feature_names:
            vals = [num_cols[c][i] for i in labeled_idx if num_cols[c][i] is not None]
            col_means[c] = (sum(vals) / len(vals)) if vals else 0.0
        full_x = [
            [
                float(num_cols[c][i]) if num_cols[c][i] is not None else col_means[c]
                for c in feature_names
            ]
            for i in range(len(rows))
        ]
    else:
        # Text classification fallback using bag-of-words TF vectors
        text_cols = [c for c in cat_cols if c != target_col]
        if not text_cols:
            return {"ok": False, "error": "Không có đặc trưng số hoặc văn bản để phân loại."}
        use_text_bow = True
        tcol = text_cols[0]
        vocab_counts: Counter[str] = Counter()
        tokenized: list[list[str]] = []
        for i in range(len(rows)):
            toks = re.findall(r"[a-z0-9_]+", _fold_text(str(cat_cols[tcol][i] or "")))
            tokenized.append(toks)
            if i in labeled_idx:
                vocab_counts.update(toks)
        vocab = [tok for tok, _ in vocab_counts.most_common(64)]
        if not vocab:
            return {"ok": False, "error": "Không trích xuất được từ khóa đặc trưng từ cột văn bản."}
        feature_names = vocab
        tok_pos = {tok: idx for idx, tok in enumerate(vocab)}
        full_x = []
        for toks in tokenized:
            vec = [0.0] * len(vocab)
            for t in toks:
                if t in tok_pos:
                    vec[tok_pos[t]] += 1.0
            full_x.append(vec)

    train_x = [full_x[i] for i in labeled_idx]
    train_y = [cls_to_idx[str(raw_labels[i])] for i in labeled_idx]
    x_scaled, x_means, x_stds = _standardize_matrix(train_x)
    all_scaled = [
        [(full_x[i][j] - x_means[j]) / x_stds[j] for j in range(len(feature_names))]
        for i in range(len(rows))
    ]

    backend = "pure_python"
    algo_name = "l2_softmax"
    min_class_count = min(Counter(train_y).values())

    if _HAS_SKLEARN and len(labeled_idx) >= 6 and min_class_count >= 2:
        try:
            from sklearn.linear_model import LogisticRegression

            clf = LogisticRegression(C=1.0 / max(l2, 1e-4), max_iter=500)
            clf.fit(x_scaled, train_y)
            backend = "sklearn"

            def _predict_probs(vec: list[float]) -> list[float]:
                return [float(p) for p in clf.predict_proba([vec])[0]]
        except Exception:  # noqa: BLE001
            weights, biases = _fit_softmax_gd(x_scaled, train_y, len(classes), l2=l2)

            def _predict_probs(vec: list[float]) -> list[float]:
                return _softmax([biases[c] + sum(weights[c][j] * vec[j] for j in range(len(feature_names))) for c in range(len(classes))])
    elif len(labeled_idx) >= 4:
        weights, biases = _fit_softmax_gd(x_scaled, train_y, len(classes), l2=l2)

        def _predict_probs(vec: list[float]) -> list[float]:
            return _softmax([biases[c] + sum(weights[c][j] * vec[j] for j in range(len(feature_names))) for c in range(len(classes))])
    else:
        algo_name = "nearest_centroid"
        centroids: list[list[float]] = []
        for c in range(len(classes)):
            c_vecs = [x_scaled[k] for k, yk in enumerate(train_y) if yk == c]
            centroids.append([sum(v[j] for v in c_vecs) / len(c_vecs) for j in range(len(feature_names))])

        def _predict_probs(vec: list[float]) -> list[float]:
            neg_dists = [-math.sqrt(sum((vec[j] - cent[j]) ** 2 for j in range(len(feature_names)))) for cent in centroids]
            return _softmax(neg_dists)

    train_preds: list[int] = []
    for i in labeled_idx:
        probs = _predict_probs(all_scaled[i])
        train_preds.append(max(range(len(classes)), key=lambda c: probs[c]))

    acc = sum(1 for yt, yp in zip(train_y, train_preds) if yt == yp) / len(train_y)
    f1 = _macro_f1(train_y, train_preds, len(classes))

    target_indices = unlabeled_idx if unlabeled_idx else labeled_idx
    predictions: list[dict[str, Any]] = []
    for i in target_indices:
        probs = _predict_probs(all_scaled[i])
        best_c = max(range(len(classes)), key=lambda c: probs[c])
        predictions.append({
            "row_index": i,
            "actual_label": raw_labels[i],
            "predicted_label": classes[best_c],
            "confidence": round(probs[best_c], 4),
            "probabilities": {classes[c]: round(probs[c], 4) for c in range(len(classes))},
        })

    # Optional inline query vector, e.g. "predict x=2.5, y=1.1"
    if not use_text_bow and text:
        query_vals: dict[str, float] = {}
        for cname in feature_names:
            m_q = re.search(rf"\b{re.escape(cname)}\s*=\s*(-?\d+(?:\.\d+)?)\b", text, flags=re.IGNORECASE)
            if m_q:
                v = _to_float(m_q.group(1))
                if v is not None:
                    query_vals[cname] = v
        if len(query_vals) == len(feature_names):
            q_scaled = [(query_vals[c] - x_means[j]) / x_stds[j] for j, c in enumerate(feature_names)]
            probs = _predict_probs(q_scaled)
            best_c = max(range(len(classes)), key=lambda c: probs[c])
            predictions.append({
                "row_index": "query",
                "actual_label": None,
                "predicted_label": classes[best_c],
                "confidence": round(probs[best_c], 4),
                "probabilities": {classes[c]: round(probs[c], 4) for c in range(len(classes))},
            })

    class_counts = dict(Counter(str(raw_labels[i]) for i in labeled_idx))
    return {
        "ok": True,
        "algorithm": f"{algo_name} ({backend})",
        "target_column": target_col,
        "feature_columns": feature_names,
        "classes": classes,
        "class_counts": class_counts,
        "metrics": {
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "n_labeled": len(labeled_idx),
            "n_unlabeled": len(unlabeled_idx),
            "n_classes": len(classes),
            "backend": backend,
        },
        "predictions": predictions,
    }


def run_anomaly_detection(
    data: dict[str, Any],
    *,
    text: str = "",
    z_thresh: float = 3.0,
    iqr_k: float = 1.5,
) -> dict[str, Any]:
    """Detect statistical outliers using MAD Z-score (with mean-AD fallback) and IQR fences."""
    num_cols = data.get("numeric_columns") or {}
    if not num_cols:
        return {"ok": False, "error": "Không có cột dữ liệu số để phát hiện bất thường."}

    anomalies: list[dict[str, Any]] = []
    scanned_cols: list[str] = []
    col_summaries: dict[str, dict[str, Any]] = {}

    for col, series in num_cols.items():
        indexed = [(i, v) for i, v in enumerate(series) if v is not None]
        if len(indexed) < 3:
            continue
        scanned_cols.append(col)
        vals = [v for _, v in indexed]
        svals = sorted(vals)
        med = _quantile(svals, 0.50)
        q25 = _quantile(svals, 0.25)
        q75 = _quantile(svals, 0.75)
        iqr = q75 - q25
        lower = q25 - iqr_k * iqr
        upper = q75 + iqr_k * iqr

        abs_devs = [abs(v - med) for v in vals]
        mad = _quantile(sorted(abs_devs), 0.50)
        mean_ad = sum(abs_devs) / len(abs_devs)

        col_anomalies = 0
        for row_idx, val in indexed:
            if mad > 1e-12:
                mod_z = 0.6745 * (val - med) / mad
            elif mean_ad > 1e-12:
                # Iglewicz-Hoaglin fallback when >=50% values tie at the median
                mod_z = (val - med) / (1.253314 * mean_ad)
            else:
                mod_z = 0.0

            reasons: list[str] = []
            if abs(mod_z) > z_thresh:
                reasons.append("mad_zscore")
            if iqr > 1e-12 and (val < lower or val > upper):
                reasons.append("iqr")

            if reasons:
                col_anomalies += 1
                anomalies.append({
                    "row_index": row_idx,
                    "column": col,
                    "value": round(val, 6),
                    "median": round(med, 6),
                    "mad_zscore": round(mod_z, 4),
                    "iqr_bounds": [round(lower, 6), round(upper, 6)],
                    "reasons": reasons,
                    "severity": "critical" if abs(mod_z) >= 5.0 else "warning",
                })

        col_summaries[col] = {
            "count": len(vals),
            "median": round(med, 6),
            "mad": round(mad, 6),
            "iqr_lower": round(lower, 6),
            "iqr_upper": round(upper, 6),
            "anomaly_count": col_anomalies,
        }

    if not scanned_cols:
        return {"ok": False, "error": "Cần ít nhất 3 giá trị số hợp lệ trong một cột để phát hiện bất thường."}

    anomalies.sort(key=lambda a: (-abs(a["mad_zscore"]), a["row_index"], a["column"]))
    row_count = data.get("row_count") or 0
    return {
        "ok": True,
        "algorithm": "mad_zscore_iqr",
        "metrics": {
            "total_anomalies": len(anomalies),
            "columns_scanned": len(scanned_cols),
            "row_count": row_count,
            "anomaly_rate": round(len(anomalies) / max(1, row_count * len(scanned_cols)), 4),
            "z_threshold": z_thresh,
            "iqr_multiplier": iqr_k,
        },
        "column_summaries": col_summaries,
        "anomalies": anomalies,
    }


def _normalize_tabular_ocpp_records(
    data: dict[str, Any],
) -> tuple[list[PartialMeterSample], list[int], list[dict[str, Any]]] | None:
    rows = data.get("rows") or []
    if not rows:
        return None
    lower_cols = {c.lower(): c for c in data.get("columns") or []}
    if not (set(lower_cols) & _OCPP_COLUMN_HINTS):
        return None

    def _pick(row: dict[str, Any], *aliases: str) -> Any:
        for al in aliases:
            orig = lower_cols.get(al)
            if orig is not None and row.get(orig) not in (None, ""):
                return row[orig]
        return None

    samples: list[PartialMeterSample] = []
    lines: list[int] = []
    faults: list[dict[str, Any]] = []
    base_ts = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

    for idx, row in enumerate(rows, start=1):
        charger_raw = str(_pick(row, "charger_id", "station", "station_id", "device_id", "device") or "EVSE-01")
        charger_id = re.sub(r"[^A-Za-z0-9_-]", "_", charger_raw)[:48] or "EVSE-01"
        conn_num = _to_float(_pick(row, "connector", "connector_id", "port"))
        connector = int(conn_num) if conn_num is not None and 1 <= int(conn_num) <= 255 else 1

        ts_raw = _pick(row, "timestamp", "time", "ts", "created_at")
        ts_str = None
        if isinstance(ts_raw, str) and ts_raw.strip():
            cand = ts_raw.strip()
            try:
                PartialMeterSample.require_timestamp_with_offset(cand)
                ts_str = cand
            except ValueError:
                pass
        if ts_str is None:
            ts_str = datetime.fromtimestamp(base_ts.timestamp() + idx * 60, tz=timezone.utc).isoformat()

        status_raw = str(_pick(row, "status", "cp_status", "state") or "unknown").strip().lower()
        if status_raw in ("charging", "available", "idle", "faulted"):
            status = "idle" if status_raw == "available" else status_raw
        else:
            status = "unknown"

        error_code = _pick(row, "error_code", "fault", "fault_code")
        if status == "faulted" or (error_code is not None and str(error_code).strip().lower() not in ("", "none", "noerror", "ok", "0")):
            faults.append({
                "charger_id": charger_id,
                "connector": connector,
                "timestamp": ts_str,
                "input_line": idx,
                "error_code": str(error_code or "Faulted"),
            })

        e_val = _to_float(_pick(row, "energy_wh", "energy", "meter_wh"))
        v_val = _to_float(_pick(row, "voltage_v", "voltage", "volt"))
        i_val = _to_float(_pick(row, "current_a", "current", "amp"))
        energy_wh = int(round(e_val)) if e_val is not None and e_val >= 0 else None
        voltage_v = v_val if v_val is not None and v_val >= 0 else None
        current_a = i_val if i_val is not None and i_val >= 0 else None

        try:
            sample = PartialMeterSample.model_validate({
                "charger_id": charger_id,
                "connector": connector,
                "timestamp": ts_str,
                "status": status,
                "energy_wh": energy_wh,
                "voltage_v": voltage_v,
                "current_a": current_a,
            })
            samples.append(sample)
            lines.append(idx)
        except Exception:  # noqa: BLE001
            continue

    if not samples:
        return None
    return samples, lines, faults


def run_maintenance_risk(
    data: dict[str, Any],
    *,
    text: str = "",
) -> dict[str, Any]:
    """Assess EV/OCPP predictive maintenance risk via `orchestrator.iot_ocpp`, or generic telemetry risk."""
    raw_ocpp = data.get("raw_ocpp_content")
    if raw_ocpp:
        try:
            report = replay_ocpp_content(raw_ocpp)
            anomalies_rep = report.get("ocpp_anomalies") or {"anomaly_count": 0, "anomalies": []}
            risk_rows = report.get("ocpp_maintenance_risk") or []
            return {
                "ok": True,
                "algorithm": "iot_ocpp_replay_and_maintenance_risk",
                "ocpp_reused": True,
                "tools_used": ["iot_ocpp.replay_ocpp_content", "iot_ocpp.analyze_anomalies", "iot_ocpp.predict_maintenance_risk"],
                "metrics": {
                    "connectors_evaluated": len(risk_rows),
                    "anomaly_count": anomalies_rep.get("anomaly_count", 0),
                    "fault_count": len(report.get("ocpp_fault_notifications") or []),
                    "max_risk_score": max((r["risk_score"] for r in risk_rows), default=0),
                },
                "predictions": risk_rows,
                "anomalies": anomalies_rep.get("anomalies", []),
            }
        except Exception:  # noqa: BLE001
            pass

    normalized = _normalize_tabular_ocpp_records(data)
    if normalized is not None:
        samples, lines, faults = normalized
        anomalies_rep = analyze_anomalies(samples, lines, [])
        risk_rows = predict_maintenance_risk(anomalies_rep, faults, samples, lines)
        return {
            "ok": True,
            "algorithm": "iot_ocpp_predictive_maintenance",
            "ocpp_reused": True,
            "tools_used": ["iot_ocpp.analyze_anomalies", "iot_ocpp.predict_maintenance_risk"],
            "metrics": {
                "connectors_evaluated": len(risk_rows),
                "sample_count": len(samples),
                "anomaly_count": anomalies_rep.get("anomaly_count", 0),
                "fault_count": len(faults),
                "max_risk_score": max((r["risk_score"] for r in risk_rows), default=0),
            },
            "predictions": risk_rows,
            "anomalies": anomalies_rep.get("anomalies", []),
        }

    # Generic telemetry maintenance risk fallback using anomaly detection + tabular scoring
    anom = run_anomaly_detection(data, text=text)
    if not anom.get("ok"):
        return {
            "ok": False,
            "error": "Không có dữ liệu telemetry OCPP/EV hoặc chuỗi số đủ điều kiện để đánh giá rủi ro bảo trì.",
        }
    scoring = run_tabular_scoring(data, text=text)
    return {
        "ok": True,
        "algorithm": "telemetry_anomaly_risk_fallback",
        "ocpp_reused": False,
        "tools_used": ["ml_engine.detect_anomalies", "ml_engine.tabular_scoring"],
        "metrics": {
            "anomaly_count": anom["metrics"]["total_anomalies"],
            "max_risk_score": scoring["metrics"]["max_score"] if scoring.get("ok") else 0,
            "row_count": data.get("row_count", 0),
        },
        "predictions": scoring.get("predictions", []) if scoring.get("ok") else [],
        "anomalies": anom.get("anomalies", []),
    }


def _kmeans_pp_init(points: list[list[float]], k: int, rng: random.Random) -> list[list[float]]:
    centroids = [points[0][:]]
    for _ in range(1, k):
        dists_sq = [
            min(sum((p[j] - c[j]) ** 2 for j in range(len(p))) for c in centroids)
            for p in points
        ]
        total = sum(dists_sq)
        if total <= 1e-12:
            centroids.append(points[len(centroids) % len(points)][:])
            continue
        thresh = rng.random() * total
        acc = 0.0
        chosen = points[-1]
        for p, d2 in zip(points, dists_sq):
            acc += d2
            if acc >= thresh:
                chosen = p
                break
        centroids.append(chosen[:])
    return centroids


def _silhouette_score(points: list[list[float]], labels: list[int], k: int) -> float:
    n = len(points)
    if n < 3 or k < 2 or len(set(labels)) < 2:
        return 0.0
    by_cluster: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        by_cluster.setdefault(lbl, []).append(idx)

    def _dist(a: list[float], b: list[float]) -> float:
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    scores: list[float] = []
    for i in range(n):
        ci = labels[i]
        same = by_cluster[ci]
        if len(same) <= 1:
            scores.append(0.0)
            continue
        a_i = sum(_dist(points[i], points[j]) for j in same if j != i) / (len(same) - 1)
        b_i = min(
            sum(_dist(points[i], points[j]) for j in members) / len(members)
            for c, members in by_cluster.items()
            if c != ci
        )
        denom = max(a_i, b_i)
        scores.append(((b_i - a_i) / denom) if denom > 1e-12 else 0.0)
    return sum(scores) / len(scores)


def _fit_kmeans_single(points: list[list[float]], k: int, *, seed: int = 42, max_iter: int = 100) -> tuple[list[int], list[list[float]], float, int]:
    rng = random.Random(seed)
    n = len(points)
    d = len(points[0])
    centroids = _kmeans_pp_init(points, k, rng)
    labels = [0] * n
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        new_labels = [
            min(range(k), key=lambda c: sum((points[i][j] - centroids[c][j]) ** 2 for j in range(d)))
            for i in range(n)
        ]
        new_centroids: list[list[float]] = []
        for c in range(k):
            members = [points[i] for i in range(n) if new_labels[i] == c]
            if members:
                new_centroids.append([sum(m[j] for m in members) / len(members) for j in range(d)])
            else:
                # Reassign empty cluster to farthest point from its current centroid
                farthest = max(
                    range(n),
                    key=lambda idx: sum((points[idx][j] - centroids[new_labels[idx]][j]) ** 2 for j in range(d)),
                )
                new_centroids.append(points[farthest][:])
        shift = max(
            math.sqrt(sum((new_centroids[c][j] - centroids[c][j]) ** 2 for j in range(d)))
            for c in range(k)
        )
        labels = new_labels
        centroids = new_centroids
        if shift < 1e-9:
            break

    inertia = sum(
        sum((points[i][j] - centroids[labels[i]][j]) ** 2 for j in range(d))
        for i in range(n)
    )
    return labels, centroids, inertia, iters


def run_clustering(
    data: dict[str, Any],
    *,
    k: int | None = None,
    max_k: int = 6,
    seed: int = 42,
    text: str = "",
) -> dict[str, Any]:
    """Deterministic K-Means++ clustering on standardized numeric columns."""
    num_cols = data.get("numeric_columns") or {}
    if not num_cols:
        return {"ok": False, "error": "Không có cột dữ liệu số để phân cụm K-Means."}

    feat_names = list(num_cols.keys())
    row_indices, matrix = _complete_numeric_matrix(data, feat_names)
    n = len(matrix)
    if n < 2:
        return {"ok": False, "error": "Cần ít nhất 2 dòng dữ liệu số đầy đủ để phân cụm."}
    unique_count = len({tuple(round(v, 9) for v in r) for r in matrix})
    if unique_count < 2:
        return {"ok": False, "error": "Các điểm dữ liệu giống nhau hoàn toàn, không thể phân tách cụm."}

    scaled, means, stds = _standardize_matrix(matrix)
    req_k = k if k is not None else _extract_k(text)

    if req_k is not None:
        chosen_k = max(2, min(req_k, unique_count))
        labels, centroids_s, inertia, iters = _fit_kmeans_single(scaled, chosen_k, seed=seed)
        sil = _silhouette_score(scaled, labels, chosen_k)
    else:
        upper_k = min(max_k, unique_count, max(2, n - 1)) if n >= 3 else 2
        best_pack = None
        for cand_k in range(2, upper_k + 1):
            c_labels, c_cents, c_inertia, c_iters = _fit_kmeans_single(scaled, cand_k, seed=seed)
            c_sil = _silhouette_score(scaled, c_labels, cand_k)
            if best_pack is None or c_sil > best_pack[0] + 1e-9:
                best_pack = (c_sil, cand_k, c_labels, c_cents, c_inertia, c_iters)
        sil, chosen_k, labels, centroids_s, inertia, iters = best_pack

    d = len(feat_names)
    clusters: list[dict[str, Any]] = []
    for c in range(chosen_k):
        members = [row_indices[i] for i, lbl in enumerate(labels) if lbl == c]
        orig_centroid = {
            feat_names[j]: round(centroids_s[c][j] * stds[j] + means[j], 6)
            for j in range(d)
        }
        clusters.append({
            "cluster_id": c,
            "size": len(members),
            "centroid": orig_centroid,
            "row_indices": members,
        })

    assignments = [
        {"row_index": row_indices[i], "cluster_id": labels[i]}
        for i in range(n)
    ]
    return {
        "ok": True,
        "algorithm": "kmeans_plusplus",
        "feature_columns": feat_names,
        "metrics": {
            "k": chosen_k,
            "inertia": round(inertia, 6),
            "silhouette_score": round(sil, 4),
            "iterations": iters,
            "n_samples": n,
        },
        "clusters": clusters,
        "predictions": assignments,
    }


def extract_statistical_features(data: dict[str, Any]) -> dict[str, Any]:
    """Compute descriptive statistics and pairwise Pearson correlations for numeric columns."""
    num_cols = data.get("numeric_columns") or {}
    if not num_cols:
        return {"ok": False, "error": "Không có cột dữ liệu số để trích xuất đặc trưng thống kê."}

    col_features: dict[str, dict[str, Any]] = {}
    for col, series in num_cols.items():
        vals = [v for v in series if v is not None]
        if len(vals) < 2:
            continue
        col_features[col] = _column_stats(vals, len(series) - len(vals))

    if not col_features:
        return {"ok": False, "error": "Cần ít nhất 2 giá trị số hợp lệ để tính thống kê đặc trưng."}

    corr_matrix: dict[str, dict[str, float | None]] = {c: {} for c in col_features}
    top_pairs: list[dict[str, Any]] = []
    names = list(col_features.keys())
    for i, c1 in enumerate(names):
        corr_matrix[c1][c1] = 1.0
        for c2 in names[i + 1:]:
            paired = [
                (a, b) for a, b in zip(num_cols[c1], num_cols[c2])
                if a is not None and b is not None
            ]
            r = _pearson([p[0] for p in paired], [p[1] for p in paired]) if len(paired) >= 2 else None
            r_round = round(r, 4) if r is not None else None
            corr_matrix[c1][c2] = r_round
            corr_matrix[c2][c1] = r_round
            if r_round is not None:
                top_pairs.append({"col_a": c1, "col_b": c2, "pearson_r": r_round})

    top_pairs.sort(key=lambda item: -abs(item["pearson_r"]))
    return {
        "ok": True,
        "algorithm": "statistical_feature_extraction",
        "metrics": {
            "numeric_column_count": len(col_features),
            "categorical_column_count": len(data.get("categorical_columns") or {}),
            "row_count": data.get("row_count") or 0,
        },
        "features": {
            "columns": col_features,
            "correlations": corr_matrix,
            "top_correlations": top_pairs[:10],
        },
    }


def run_tabular_scoring(data: dict[str, Any], *, text: str = "") -> dict[str, Any]:
    """Compute composite 0..100 tabular risk scores per row from standardized deviations and risk flags."""
    num_cols = data.get("numeric_columns") or {}
    cat_cols = data.get("categorical_columns") or {}
    row_count = data.get("row_count") or 0
    if row_count < 2 or not num_cols:
        return {"ok": False, "error": "Cần bảng dữ liệu có ít nhất 2 dòng và 1 cột số để chấm điểm."}

    col_stats: dict[str, tuple[float, float]] = {}
    for col, series in num_cols.items():
        vals = [v for v in series if v is not None]
        if len(vals) < 2:
            continue
        svals = sorted(vals)
        med = _quantile(svals, 0.50)
        abs_devs = [abs(v - med) for v in vals]
        mad = _quantile(sorted(abs_devs), 0.50)
        mean_ad = sum(abs_devs) / len(abs_devs)
        scale = (1.4826 * mad) if mad > 1e-12 else ((1.253314 * mean_ad) if mean_ad > 1e-12 else 0.0)
        col_stats[col] = (med, scale)

    if not col_stats:
        return {"ok": False, "error": "Không đủ cột số hợp lệ để tính điểm tổng hợp."}

    scored_rows: list[dict[str, Any]] = []
    for i in range(row_count):
        contribs: list[tuple[str, float]] = []
        for col, (med, scale) in col_stats.items():
            val = num_cols[col][i]
            if val is None or scale <= 1e-12:
                continue
            z = abs(val - med) / scale
            contribs.append((col, z))

        mean_z = (sum(z for _, z in contribs) / len(contribs)) if contribs else 0.0
        cat_boost = 0.0
        for col, series in cat_cols.items():
            v = series[i]
            if v and any(w in _fold_text(v) for w in _RISK_LABEL_WORDS):
                cat_boost += 20.0

        # Smooth 0..100 mapping from mean robust deviation + categorical risk flag boost
        raw_score = (100.0 * (1.0 - math.exp(-0.45 * mean_z))) + cat_boost
        score = int(round(max(0.0, min(100.0, raw_score))))
        if score >= 75:
            level = "critical"
        elif score >= 45:
            level = "high"
        elif score >= 20:
            level = "medium"
        else:
            level = "low"

        contribs.sort(key=lambda item: -item[1])
        scored_rows.append({
            "row_index": i,
            "risk_score": score,
            "risk_level": level,
            "mean_robust_z": round(mean_z, 4),
            "top_factors": [{"column": c, "robust_z": round(z, 3)} for c, z in contribs[:3]],
        })

    scored_rows.sort(key=lambda r: (-r["risk_score"], r["row_index"]))
    scores = [r["risk_score"] for r in scored_rows]
    return {
        "ok": True,
        "algorithm": "composite_robust_z_tabular_scoring",
        "metrics": {
            "row_count": row_count,
            "columns_scored": len(col_stats),
            "mean_score": round(sum(scores) / len(scores), 2),
            "max_score": max(scores),
            "min_score": min(scores),
            "high_risk_count": sum(1 for r in scored_rows if r["risk_level"] in ("high", "critical")),
        },
        "predictions": scored_rows,
    }


# ---------------------------------------------------------------------------
# Summary formatting & unified entry point
# ---------------------------------------------------------------------------

def _format_summary_markdown(task_type: str, result: dict[str, Any], source_name: str) -> str:
    algo = result.get("algorithm", task_type)
    metrics = result.get("metrics") or {}
    lines = [f"### Kết quả Tier-2 ML Engine (`{task_type}`)", f"- Nguồn dữ liệu: `{source_name}` · Thuật toán: `{algo}`"]

    if task_type == "regression_forecast":
        lines.append(
            f"- Hiệu năng: R² = **{metrics.get('r2')}**, RMSE = **{metrics.get('rmse')}**, "
            f"Slope = **{metrics.get('slope')}** (`{metrics.get('trend_direction')}`)"
        )
        forecasts = result.get("forecasts") or []
        if forecasts:
            preview = ", ".join(f"bước {f['step']}: {f['predicted']}" for f in forecasts[:5])
            lines.append(f"- Dự báo tiếp theo: {preview}")
    elif task_type == "classification":
        lines.append(
            f"- Đánh giá: Accuracy = **{metrics.get('accuracy')}**, Macro-F1 = **{metrics.get('macro_f1')}** "
            f"({metrics.get('n_classes')} lớp, {metrics.get('n_labeled')} mẫu có nhãn)"
        )
    elif task_type == "anomaly_detection":
        lines.append(
            f"- Phát hiện **{metrics.get('total_anomalies')} bất thường** trên "
            f"{metrics.get('columns_scanned')} cột số ({metrics.get('row_count')} dòng)."
        )
        for anom in (result.get("anomalies") or [])[:5]:
            lines.append(
                f"  - Dòng {anom['row_index']} · `{anom['column']}` = {anom['value']} "
                f"(MAD-z={anom['mad_zscore']}, {anom['severity']})"
            )
    elif task_type == "clustering":
        lines.append(
            f"- Phân cụm **K = {metrics.get('k')}** · Silhouette = **{metrics.get('silhouette_score')}** "
            f"· Inertia = **{metrics.get('inertia')}**"
        )
        for cl in (result.get("clusters") or [])[:6]:
            lines.append(f"  - Cụm {cl['cluster_id']}: {cl['size']} mẫu · tâm {cl['centroid']}")
    elif task_type == "tabular_scoring":
        lines.append(
            f"- Chấm điểm {metrics.get('row_count')} dòng: điểm TB = **{metrics.get('mean_score')}**, "
            f"cao nhất = **{metrics.get('max_score')}**, mức high/critical = **{metrics.get('high_risk_count')}**"
        )
    elif task_type == "feature_extraction":
        cols = (result.get("features") or {}).get("columns") or {}
        lines.append(f"- Trích xuất thống kê cho **{len(cols)} cột số**:")
        for cname, st in list(cols.items())[:6]:
            lines.append(
                f"  - `{cname}`: mean={st['mean']}, std={st['std']}, median={st['median']}, "
                f"min={st['min']}, max={st['max']}, skew={st['skew']}"
            )
    elif task_type == "maintenance_risk":
        lines.append(
            f"- Đánh giá rủi ro bảo trì (reused_ocpp={result.get('ocpp_reused')}): "
            f"bất thường = **{metrics.get('anomaly_count', 0)}**, điểm rủi ro tối đa = **{metrics.get('max_risk_score', 0)}**"
        )
        for row in (result.get("predictions") or [])[:5]:
            if "charger_id" in row:
                lines.append(
                    f"  - `{row['charger_id']}:{row['connector']}`: **{row['risk_score']}/100 ({row['risk_level']})** — {row['action']}"
                )
    return "\n".join(lines)


def run_ml_engine(
    message: str,
    *,
    attachments: Any = (),
    remembered_sources: Any = (),
    explicit_task: str | None = None,
) -> dict[str, Any]:
    """Run Tier-2 deterministic ML Engine and return structured predictions, metrics, and summary."""
    task_type = explicit_task if explicit_task in ML_TASK_TYPES else detect_ml_task_kind(
        message, attachments=attachments, remembered_sources=remembered_sources
    )
    if task_type is None:
        return {
            "ok": False,
            "task_type": None,
            "algorithm": None,
            "tools_invoked": [],
            "error": "Không xác định được bài toán ML phù hợp từ yêu cầu đầu vào.",
            "metrics": {},
            "predictions": [],
            "anomalies": [],
            "clusters": [],
            "features": {},
            "summary_markdown": "Không xác định được bài toán ML phù hợp từ yêu cầu đầu vào.",
            "raw_result": {},
        }

    tools_invoked = ["ml_engine.parse_tabular_data"]
    data = parse_tabular_data(message, attachments=attachments, remembered_sources=remembered_sources)

    if task_type == "regression_forecast":
        tools_invoked.append("ml_engine.regression_forecast")
        res = run_regression_forecast(data, text=message)
    elif task_type == "classification":
        tools_invoked.append("ml_engine.classification")
        res = run_classification(data, text=message)
    elif task_type == "anomaly_detection":
        tools_invoked.append("ml_engine.detect_anomalies")
        res = run_anomaly_detection(data, text=message)
    elif task_type == "clustering":
        tools_invoked.append("ml_engine.kmeans_clustering")
        res = run_clustering(data, text=message)
    elif task_type == "tabular_scoring":
        tools_invoked.append("ml_engine.tabular_scoring")
        res = run_tabular_scoring(data, text=message)
    elif task_type == "feature_extraction":
        tools_invoked.append("ml_engine.extract_features")
        res = extract_statistical_features(data)
    else:  # maintenance_risk
        res = run_maintenance_risk(data, text=message)
        tools_invoked.extend(res.get("tools_used") or ["ml_engine.maintenance_risk"])

    if not res.get("ok"):
        err_msg = str(res.get("error") or "Dữ liệu đầu vào chưa đủ để chạy thuật toán ML.")
        return {
            "ok": False,
            "task_type": task_type,
            "algorithm": res.get("algorithm"),
            "tools_invoked": tools_invoked,
            "error": err_msg,
            "metrics": {},
            "predictions": [],
            "anomalies": [],
            "clusters": [],
            "features": {},
            "summary_markdown": f"Không thể chạy `{task_type}`: {err_msg}",
            "raw_result": res,
        }

    predictions = res.get("predictions") or res.get("forecasts") or res.get("fitted_predictions") or []
    anomalies = res.get("anomalies") or []
    clusters = res.get("clusters") or []
    features = res.get("features") or {}
    summary_md = _format_summary_markdown(task_type, res, data.get("source_name", "inline"))

    return {
        "ok": True,
        "task_type": task_type,
        "algorithm": res.get("algorithm"),
        "tools_invoked": tools_invoked,
        "metrics": res.get("metrics") or {},
        "predictions": predictions,
        "anomalies": anomalies,
        "clusters": clusters,
        "features": features,
        "summary_markdown": summary_md,
        "raw_result": res,
    }
