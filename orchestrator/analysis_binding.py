"""Deliverable-linked formatting of executed IoT analysis DAG evidence."""
from __future__ import annotations

from typing import Any

from .analysis_planner import AnalysisStep


def _clip_line(text: str, limit: int) -> str:
    s = " ".join((text or "").split())
    return s if len(s) <= limit else s[:limit - 1] + "…"


def format_workflow_evidence(executed: list[tuple[AnalysisStep, Any]]) -> str:
    """Format DAG step outputs into the agent's initial verified-evidence prompt block."""
    if not executed:
        return ""
    lines: list[str] = []
    has_summary: set[str] = set()
    for step, res in executed:
        if not res.ok and step.operator == "diagnose_telemetry" and step.file_label in has_summary:
            continue
        status = "OK" if res.ok else "LỖI"
        if step.operator == "analyze_table" and step.id.startswith("summary_"):
            has_summary.add(step.file_label)
            lines.extend(("- " + step.file_label + " · " + res.summary).splitlines()[:6])
        elif step.operator == "analyze_table":
            lines.extend((f"- analyze_table({step.file_label}) -> {status}: " + _clip_line(res.summary, 700)).splitlines()[:4])
        elif step.operator == "diagnose_telemetry":
            detail = _clip_line(" · ".join(res.summary.splitlines()[:2]), 600)
            lines.append(f"- diagnose_telemetry({step.file_label}) -> {status}: {detail}")
        else:
            lines.extend((f"- {step.operator}({step.file_label}) -> {status}: " + _clip_line(res.summary, 1400)).splitlines()[:7])
    if not lines:
        return ""
    return (
        "\n\nPHÂN TÍCH TỰ ĐỘNG (các công cụ đã chạy trên dữ liệu đính kèm):\n"
        + "\n".join(lines)
        + "\nDùng các con số và mốc giờ phù hợp trong RESULT.md. Gọi analyze_table với cột và "
        "phép tính cụ thể nếu còn thiếu số đếm, tổng hoặc khoảng thời gian."
    )
