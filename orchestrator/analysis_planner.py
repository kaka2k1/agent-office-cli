"""Deterministic analysis DAG planner for IoT workspaces."""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import iot_knowledge
from .iot_tools.normalize import MAX_TABLE_BYTES, looks_like_table

_BROKER_RE = re.compile(
    r"New client connected|New connection from|Client \S+ (?:disconnected|has exceeded)|mosquitto version|"
    r"Socket error on client|Sending CONNACK|Received PUBLISH from",
    re.I,
)
_CAN_RE = re.compile(r"^\s*\(\d+\.\d+\)\s+\w+\s+[0-9A-Fa-f]{3,8}#|^\s*\w*can\d\s+[0-9A-Fa-f]{3,8}\s+\[\d\]", re.M)
_OCPP_RE = re.compile(
    r'\b(?:RX|TX)\s+\[[234],\s*"[^"]+"\s*,\s*"?(?:BootNotification|StatusNotification|StartTransaction|StopTransaction|Heartbeat)',
)
_MBPOLL_LINE_RE = re.compile(r"^\s*\[\d+\]\s*:\s*-?\d+\b", re.M)
_TABLE_EXTS = {".csv", ".tsv", ".txt", ".jsonl", ".ndjson", ".json", ".log"}


@dataclass(frozen=True)
class AnalysisStep:
    """One deterministic analysis operator node in the workspace DAG."""
    id: str
    operator: str
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    deliverable_id: str = "RESULT.md"
    file_label: str = ""
    arg_builder: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None


def sniff_data_file(path: Path) -> str | None:
    """Classify a workspace file into 'broker', 'ocpp', 'modbus_dump', 'can', 'telemetry', or None."""
    suffix = path.suffix.lower()
    if suffix not in _TABLE_EXTS or path.is_symlink():
        return None
    try:
        if path.stat().st_size > MAX_TABLE_BYTES:
            return None
        with path.open(encoding="utf-8", errors="replace") as source:
            head = source.read(20000)
    except OSError:
        return None
    if _OCPP_RE.search(head):
        return "ocpp"
    if _BROKER_RE.search(head):
        return "broker"
    if len(_CAN_RE.findall(head)) >= 5:
        return "can"
    if "# mbpoll" in head.lower() or len(_MBPOLL_LINE_RE.findall(head)) >= 3:
        return "modbus_dump"
    return "telemetry" if looks_like_table(head, suffix) else None


def _is_modbus_map_csv(path: Path) -> bool:
    """Detect static Modbus CSV register maps so they pair with dumps instead of timeseries analysis."""
    if path.suffix.lower() not in {".csv", ".tsv"}:
        return False
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:2048].lstrip("\ufeff")
    except OSError:
        return False
    first = next((ln for ln in head.splitlines() if ln.strip()), "")
    if not first:
        return False
    delim = max((";", ",", "\t"), key=first.count)
    cols = {re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_") for c in next(csv.reader(io.StringIO(first), delimiter=delim), [])}
    has_addr = any(c.startswith(("dia_chi", "addr", "reg")) for c in cols)
    has_type = any(c in {"kieu", "type", "dtype", "data_type", "he_so", "scale"} for c in cols)
    return has_addr and has_type and not any(c in {"ts", "time", "timestamp", "t_epoch", "thoi_gian"} for c in cols)


def _plan_derived_telemetry(
    path: Path,
    task_text: str,
    summary_id: str,
    available_tools: dict[str, Any] | set[str],
) -> list[AnalysisStep]:
    """Attach conditional follow-up steps (multi-column total threshold / sensor diff) depending on summary."""
    if "analyze_table" not in available_tools:
        return []
    folded = iot_knowledge.fold(task_text or "").lower()
    steps: list[AnalysisStep] = []

    def build_load_sum(results: dict[str, Any]) -> dict[str, Any] | None:
        meta = (results.get(summary_id).data or {}).get("meta", {}) if summary_id in results else {}
        col_types = meta.get("column_types", {})
        kw_cols = [c for c, tp in col_types.items() if tp in {"integer", "number"} and re.search(r"_kw$", c, re.I)]
        if len(kw_cols) < 2:
            return None
        m_lim = re.search(r"(?:vuot|gioi han(?:\s+tong)?|limit|tren)\s+(\d+(?:[.,]\d+)?)\s*kw\b", folded)
        if not m_lim:
            return None
        limit = float(m_lim.group(1).replace(",", "."))
        m_aux = re.search(
            r"(?:\+\s*(\d+(?:[.,]\d+)?)\s*kw\b|(\d+(?:[.,]\d+)?)\s*kw\s*(?:phu tro|dieu hoa|aux))",
            folded,
        )
        expr = "+".join(kw_cols)
        if m_aux:
            aux = (m_aux.group(1) or m_aux.group(2)).replace(",", ".")
            expr = f"{expr}+{aux}"
        extra = {"utc_offset": "+07:00"} if any(k in (meta.get("time_column") or "").lower() for k in ("epoch", "utc")) else {}
        return {"path": path.name, "operation": "threshold_excursions", "column": expr, "upper": limit, **extra}

    def build_sensor_diff(results: dict[str, Any]) -> dict[str, Any] | None:
        if not re.search(r"\b(?:lech|chenh lech|sai so|diff)\b", folded):
            return None
        meta = (results.get(summary_id).data or {}).get("meta", {}) if summary_id in results else {}
        bins = set(meta.get("binary_columns", []))
        nums = [c for c, tp in meta.get("column_types", {}).items() if tp in {"integer", "number"} and c not in bins]
        matched = []
        for col in nums:
            fcol = iot_knowledge.fold(col).lower()
            tok = re.split(r"[_\-\s]", fcol)[0]
            has_id_token = len(tok) >= 2 and any(ch.isdigit() for ch in tok) and re.search(rf"\b{re.escape(tok)}\b", folded)
            if has_id_token or (len(fcol) >= 3 and re.search(rf"\b{re.escape(fcol)}\b", folded)):
                matched.append(col)
        if len(matched) != 2:
            return None
        return {"path": path.name, "operation": "threshold_excursions",
                "column": f"abs({matched[0]}-{matched[1]})", "upper": 0.1}

    steps.append(AnalysisStep(
        id=f"derived_load_{path.name}", operator="analyze_table",
        depends_on=(summary_id,), file_label=path.name, arg_builder=build_load_sum,
    ))
    steps.append(AnalysisStep(
        id=f"derived_diff_{path.name}", operator="analyze_table",
        depends_on=(summary_id,), file_label=path.name, arg_builder=build_sensor_diff,
    ))
    return steps


def build_analysis_plan(
    workspace: Path,
    task_text: str,
    available_tools: dict[str, Any] | set[str],
    infer_thresholds_fn: Callable[[str, list[str]], dict] | None = None,
    file_kinds: dict[str, str | None] | None = None,
    max_file_groups: int = 3,
) -> list[AnalysisStep]:
    """Build a topological DAG of read-only analysis steps for workspace data files."""
    files = [
        p for p in sorted(workspace.iterdir())
        if p.is_file() and not p.name.startswith(".") and p.name != "RESULT.md"
    ]
    signals = next(
        (p.name for p in files if re.search(r"signal|dbc", p.name, re.I)
         and p.suffix.lower() in {".json", ".csv", ".yaml", ".yml"}),
        None,
    )
    modbus_map = next((p.name for p in files if _is_modbus_map_csv(p)), None)
    has_modbus_dump = any(
        (file_kinds.get(p.name) if file_kinds is not None else sniff_data_file(p)) == "modbus_dump"
        for p in files
    )

    steps: list[AnalysisStep] = []
    analyzed = 0
    for p in files:
        kind = file_kinds.get(p.name) if file_kinds is not None else sniff_data_file(p)
        if kind == "broker" and "parse_broker_log" in available_tools:
            steps.append(AnalysisStep(f"broker_{p.name}", "parse_broker_log", {"log_path": p.name}, file_label=p.name))
        elif kind == "ocpp" and "parse_ocpp_log" in available_tools:
            steps.append(AnalysisStep(f"ocpp_{p.name}", "parse_ocpp_log", {"log_path": p.name}, file_label=p.name))
        elif kind == "modbus_dump" and "decode_modbus_dump" in available_tools:
            args = {"dump_path": p.name, **({"map_path": modbus_map} if modbus_map else {})}
            steps.append(AnalysisStep(f"modbus_{p.name}", "decode_modbus_dump", args, file_label=p.name))
        elif kind == "can" and "decode_can" in available_tools:
            args = {"log_path": p.name, **({"signals_path": signals} if signals else {})}
            steps.append(AnalysisStep(f"can_{p.name}", "decode_can", args, file_label=p.name))
        elif kind == "telemetry":
            if has_modbus_dump and p.name == modbus_map:
                continue
            sum_id = f"summary_{p.name}"
            has_sum = "analyze_table" in available_tools
            if has_sum:
                steps.append(AnalysisStep(sum_id, "analyze_table", {"path": p.name, "operation": "summary"}, file_label=p.name))
            if "diagnose_telemetry" in available_tools and p.suffix.lower() in {".csv", ".tsv", ".txt", ".jsonl", ".ndjson", ".json"}:
                def build_diag(results: dict[str, Any], fp: Path = p, sid: str = sum_id, need_sum: bool = has_sum) -> dict[str, Any] | None:
                    meta = (results[sid].data or {}).get("meta", {}) if need_sum and sid in results else {}
                    if meta and not meta.get("time_column"):
                        return None
                    thresholds = {}
                    if infer_thresholds_fn and meta:
                        numeric = [
                            c for c, typ in meta.get("column_types", {}).items()
                            if typ in {"integer", "number"} and c not in meta.get("binary_columns", [])
                        ]
                        thresholds = infer_thresholds_fn(task_text, numeric)
                    return {"input_path": fp.name, **({"thresholds": thresholds} if thresholds else {})}

                steps.append(AnalysisStep(
                    f"diag_{p.name}", "diagnose_telemetry",
                    depends_on=((sum_id,) if has_sum else ()),
                    file_label=p.name, arg_builder=build_diag,
                ))
            if has_sum:
                steps.extend(_plan_derived_telemetry(p, task_text, sum_id, available_tools))
        else:
            continue
        analyzed += 1
        if analyzed >= max_file_groups:
            break
    return steps
