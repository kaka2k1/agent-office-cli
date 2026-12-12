"""IoT Root Cause Analysis (RCA) Engine cho Trạm sạc xe điện & Thiết bị IoT.

Phân tích dữ liệu telemetry và sự kiện giao thức (OCPP 1.6J/2.0.1, CSV) để tự động
chẩn đoán nguyên nhân gốc rễ của sự cố phần cứng, truyền thông và lưới điện,
đồng thời xuất kế hoạch khắc phục chi tiết cho kỹ thuật viên.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from .iot_acn import read_content as read_acn_content, replay_session as replay_acn_session
from .iot_ocpp import replay_ocpp_content
from .iot_replay import MAX_POLICY_BYTES, MAX_UPLOAD_BYTES, ReplayPolicy, parse_policy, replay_content


SeverityLevel = Literal["CRITICAL", "WARNING", "INFO"]


@dataclass
class RemediationPlan:
    immediate_action: str
    field_diagnostic: str
    required_parts: list[str]
    estimated_downtime_minutes: int | None


@dataclass
class FaultDiagnostic:
    fault_type: str
    severity: SeverityLevel
    confidence: float | None
    charger_id: str
    connector: int
    primary_evidence_lines: list[int]
    root_cause_explanation: str
    remediation_plan: RemediationPlan
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScreeningPenalty:
    charger_id: str
    connector: int
    fault_type: str
    error_code: str | None
    points: int
    source_lines: list[int]


@dataclass
class RCAReport:
    status: str
    input_sha256: str
    total_samples: int
    analyzed_stations: list[str]
    health_score: float | None
    diagnosed_faults: list[FaultDiagnostic]
    summary_markdown: str
    multimodal_correlation: dict[str, Any] = field(default_factory=dict)
    input_format: str = "jsonl"
    replay_policy: dict[str, Any] = field(default_factory=dict)
    measurement_connector_count: int = 0
    ocpp_status_notification_count: int = 0
    missing_measurement_samples: dict[str, int] = field(default_factory=dict)
    session_boundary_events: list[dict[str, Any]] = field(default_factory=list)
    screening_penalties: list[ScreeningPenalty] = field(default_factory=list)
    connector_screening: list[dict[str, Any]] = field(default_factory=list)


def is_ocpp_export(raw: bytes):
    try:
        row = json.loads(raw.split(b"\n", 1)[0])
    except (ValueError, RecursionError):
        return False
    return isinstance(row, dict) and "frame" in row


def diagnose_rca(content: str | bytes, is_ocpp: bool = True,
                 policy: ReplayPolicy | dict | None = None, image_bytes: bytes | None = None,
                 *, input_format: Literal["jsonl", "csv", "acn_csv"] = "jsonl") -> RCAReport:
    """Chạy toàn bộ luồng phân tích Root Cause Analysis trên nội dung telemetry."""
    raw_bytes = content if isinstance(content, bytes) else content.encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if not isinstance(policy, ReplayPolicy):
        policy = ReplayPolicy.model_validate(policy if policy is not None else {})

    if input_format == "acn_csv":
        replay_rep = replay_acn_session(raw_bytes, policy)
    elif is_ocpp:
        replay_rep = replay_ocpp_content(raw_bytes, policy)
    else:
        replay_rep = replay_content(raw_bytes, policy=policy, input_format=input_format)

    faults: list[FaultDiagnostic] = []
    stations = {
        row["charger_id"]
        for group in ("meter_coverage", "ocpp_latest_connector_statuses", "ocpp_transactions")
        for row in replay_rep.get(group, [])
    }

    reported_codes = {
        "GroundFailure": ("GROUND_FAULT", "CRITICAL"),
        "ConnectorLockFailure": ("CONNECTOR_LOCK_FAILURE", "WARNING"),
        "HighTemperature": ("OVER_TEMPERATURE_FAULT", "WARNING"),
        "OverCurrentFailure": ("OVERCURRENT_TRIP", "CRITICAL"),
        "OverCurrent": ("OVERCURRENT_TRIP", "CRITICAL"),
    }
    for notification in replay_rep.get("ocpp_fault_notifications", []):
        station = notification["charger_id"]
        stations.add(station)
        code = notification["error_code"]
        if not code or not code.strip() or code == "NoError":
            continue
        fault_type, severity = reported_codes.get(code, ("OCPP_REPORTED_FAULT", "WARNING"))
        line = notification["input_line"]
        evidence = f"Thiết bị báo `{code}`" if code in reported_codes else "Thiết bị gửi mã lỗi OCPP"
        faults.append(FaultDiagnostic(
            fault_type=fault_type,
            severity=severity,
            confidence=None,
            charger_id=station,
            connector=notification["connector"],
            primary_evidence_lines=[line],
            root_cause_explanation=f"{evidence} tại dòng {line}. Nguyên nhân cần được xác minh.",
            remediation_plan=RemediationPlan(
                immediate_action="Chuyển thông báo cho kỹ thuật viên phụ trách theo quy trình của trạm.",
                field_diagnostic="Đối chiếu mã lỗi, thời điểm và nhật ký thiết bị theo tài liệu của nhà sản xuất.",
                required_parts=[],
                estimated_downtime_minutes=None,
            ),
            metadata={**notification, "evidence_kind": "device_reported_fault"},
        ))

    meter_contributions: dict[tuple[int, datetime], set[int]] = {}
    for merge in replay_rep.get("ocpp_meter_normalization", {}).get("merged_samples", []):
        key = merge["kept_line"], datetime.fromisoformat(merge["timestamp"])
        meter_contributions.setdefault(key, set()).add(merge["input_line"])
    status_sources = {
        (row["input_line"], row["timestamp"]): row["status_line"]
        for row in replay_rep.get("ocpp_status_matches", [])
    }

    # 2. Xử lý danh sách findings chuẩn (từ cả iot_replay và iot_ocpp)
    for fd in replay_rep.get("findings", []):
        kind = fd.get("kind")
        st_id = fd.get("charger_id", "unknown")
        conn = fd.get("connector", 1)
        line = fd.get("input_line", 1)
        ev = fd.get("evidence", {})
        stations.add(st_id)

        if kind == "current_while_idle":
            current = ev["current_a"]
            fault_type = "CURRENT_WHILE_IDLE"
            severity = "CRITICAL" if current >= 2.0 else "WARNING"
            observation = f"Dòng {line}: đo {current:.2f} A khi đầu sạc báo rảnh."
            diagnostic = "Đối chiếu thời điểm trạng thái đầu sạc với mẫu dòng và nhật ký thiết bị."
        elif kind == "telemetry_gap":
            elapsed = ev["elapsed_seconds"]
            fault_type = "TELEMETRY_GAP"
            severity = "WARNING" if elapsed < 600 else "CRITICAL"
            observation = f"Dòng {line}: hai mẫu liên tiếp cách nhau {elapsed:g} giây."
            diagnostic = "Đối chiếu lịch lấy mẫu, log truyền nhận và phạm vi bản xuất."
        elif kind == "meter_decrease":
            fault_type = "METER_ANOMALY"
            severity = "WARNING"
            observation = f"Dòng {line}: chỉ số giảm từ {ev['previous_wh']} xuống {ev['observed_wh']} Wh."
            diagnostic = "Đối chiếu lịch sử đồng hồ và ngữ cảnh phiên sạc quanh hai mẫu."
        elif kind in ("voltage_out_of_range", "current_out_of_range"):
            fault_type = kind.upper()
            severity = "WARNING"
            measurement = f"{ev['voltage_v']:g} V" if kind == "voltage_out_of_range" else f"{ev['current_a']:g} A"
            observation = f"Dòng {line}: số đo {measurement} ngoài giới hạn đã cấu hình."
            diagnostic = "Đối chiếu số đo, đơn vị và cấu hình giới hạn của đầu sạc."
        elif kind == "reported_fault":
            fault_type = "STATION_FAULTED_STATE"
            severity = "WARNING"
            observation = f"Dòng {line}: đầu sạc báo trạng thái faulted."
            diagnostic = "Đối chiếu mã lỗi và nhật ký thiết bị tại thời điểm báo trạng thái."
        else:
            continue
        evidence_lines = {line}
        timestamp = fd["timestamp"]
        if meter_contributions:
            evidence_lines.update(meter_contributions.get((line, datetime.fromisoformat(timestamp)), ()))
        previous_line = ev.get("previous_input_line")
        if previous_line is not None:
            evidence_lines.add(previous_line)
            if meter_contributions:
                previous_key = previous_line, datetime.fromisoformat(ev["previous_timestamp"])
                evidence_lines.update(meter_contributions.get(previous_key, ()))
        if kind in ("current_while_idle", "reported_fault"):
            status_line = status_sources.get((line, timestamp))
            if status_line is not None:
                evidence_lines.add(status_line)
        faults.append(FaultDiagnostic(
            fault_type=fault_type,
            severity=severity,
            confidence=None,
            charger_id=st_id,
            connector=conn,
            primary_evidence_lines=sorted(evidence_lines),
            root_cause_explanation=observation,
            remediation_plan=RemediationPlan(
                immediate_action="Chuyển bằng chứng cho kỹ thuật viên phụ trách.",
                field_diagnostic=diagnostic,
                required_parts=[],
                estimated_downtime_minutes=None,
            ),
            metadata={**ev, "evidence_kind": "telemetry_observation", "finding_kind": kind},
        ))

    matched_transactions = {
        (row["charger_id"], row["transaction_id"]): row
        for row in replay_rep.get("ocpp_transactions", []) if row["result"] == "matched"
    }
    mismatch_labels = {
        "connector_mismatch": "khác đầu sạc",
        "outside_transaction_window": "ngoài thời gian giao dịch",
        "outside_meter_bounds": "ngoài biên chỉ số Wh",
    }
    for check in replay_rep.get("ocpp_transaction_meter_checks", []):
        if check["result"] != "mismatch":
            continue
        station, transaction_id = check["charger_id"], check["transaction_id"]
        transaction = matched_transactions[station, transaction_id]
        boundary_lines = set(transaction["start_lines"] + transaction["response_lines"] + transaction["stop_lines"])
        for issue in check["issues"]:
            line = issue["input_line"]
            key = line, datetime.fromisoformat(issue["timestamp"])
            evidence = boundary_lines | {line} | meter_contributions.get(key, set())
            reasons = ", ".join(mismatch_labels[reason] for reason in issue["reasons"])
            faults.append(FaultDiagnostic(
                fault_type="OCPP_TRANSACTION_METER_MISMATCH",
                severity="WARNING",
                confidence=None,
                charger_id=station,
                connector=issue["connector"],
                primary_evidence_lines=sorted(evidence),
                root_cause_explanation=f"Mẫu dòng {line} lệch giao dịch OCPP {transaction_id}: {reasons}.",
                remediation_plan=RemediationPlan(
                    immediate_action="Chuyển bằng chứng cho người phụ trách đối soát giao dịch.",
                    field_diagnostic="Đối chiếu đầu sạc, thời điểm và chỉ số Wh với khung mở và đóng giao dịch.",
                    required_parts=[],
                    estimated_downtime_minutes=None,
                ),
                metadata={
                    **issue, "evidence_kind": "transaction_meter_mismatch", "transaction_id": transaction_id,
                    "expected_connector": transaction["connector"], "start_at": transaction["start_at"],
                    "stop_at": transaction["stop_at"], "meter_start_wh": transaction["meter_start_wh"],
                    "meter_stop_wh": transaction["meter_stop_wh"],
                },
            ))

    # 3. Xử lý ocpp_anomalies (voltage_out_of_range, current_out_of_range, v.v.)
    anom_raw = replay_rep.get("ocpp_anomalies", {})
    if isinstance(anom_raw, dict):
        anomalies_list = anom_raw.get("anomalies", [])
    elif isinstance(anom_raw, list):
        anomalies_list = anom_raw
    else:
        anomalies_list = []

    for anom in anomalies_list:
        if not isinstance(anom, dict):
            continue
        kind = anom.get("kind")
        st_id = anom.get("charger_id", "unknown")
        conn = anom.get("connector", 1)
        line = anom.get("input_line", 1)
        stations.add(st_id)

        if kind not in ("voltage_out_of_range", "current_out_of_range"):
            continue
        timestamp = datetime.fromisoformat(anom["timestamp"])
        evidence = {line} | meter_contributions.get((line, timestamp), set())
        faults.append(FaultDiagnostic(
            fault_type=kind.upper(),
            severity="CRITICAL" if anom["severity"] == "critical" else "WARNING",
            confidence=None,
            charger_id=st_id,
            connector=conn,
            primary_evidence_lines=sorted(evidence),
            root_cause_explanation=anom["message"],
            remediation_plan=RemediationPlan(
                immediate_action="Chuyển bằng chứng cho kỹ thuật viên phụ trách.",
                field_diagnostic="Đối chiếu số đo, đơn vị và cấu hình giới hạn của đầu sạc.",
                required_parts=[],
                estimated_downtime_minutes=None,
            ),
            metadata={**anom, "evidence_kind": "builtin_range_screening"},
        ))

    # 4. Xử lý hình ảnh đính kèm (Ảnh nhiệt / Ảnh kiểm tra thị giác) nếu có
    multimodal_corr: dict[str, Any] = {}
    if image_bytes:
        from .iot_vision import inspect_image
        vision_rep = inspect_image(image_bytes, mode="auto")
        multimodal_corr = {
            "matched": False,
            "status": "needs_association",
            "joint_confidence": None,
            "conclusion": "Cần xác minh ảnh và telemetry thuộc cùng đầu sạc và thời điểm.",
            "image_review": asdict(vision_rep),
        }

    total_samples = replay_rep.get("samples", 0)
    if isinstance(total_samples, list):
        total_samples = len(total_samples)
    elif not isinstance(total_samples, int):
        total_samples = 0

    penalties: dict[tuple[str, int, str, str | None], ScreeningPenalty] = {}
    severity_penalty = {"CRITICAL": 25, "WARNING": 10, "INFO": 3}
    for f in faults:
        if f.fault_type == "OCPP_TRANSACTION_METER_MISMATCH":
            continue
        key = (f.charger_id, f.connector, f.fault_type, f.metadata.get("error_code"))
        penalty = penalties.setdefault(key, ScreeningPenalty(*key, 0, []))
        penalty.points = max(penalty.points, severity_penalty[f.severity])
        penalty.source_lines.extend(f.primary_evidence_lines)
    screening_penalties = list(penalties.values()) if total_samples else []
    for penalty in screening_penalties:
        penalty.source_lines = sorted(set(penalty.source_lines))
    score = 100.0 - sum(penalty.points for penalty in screening_penalties)
    health_score = max(0.0, score) if total_samples else None
    port_samples = {(row["charger_id"], row["connector"]): row["samples"]
                    for row in replay_rep.get("meter_coverage", [])}
    ports = set(port_samples)
    for group in ("ocpp_latest_connector_statuses", "ocpp_fault_notifications", "ocpp_transactions"):
        ports.update((row["charger_id"], row["connector"])
                     for row in replay_rep.get(group, []) if row.get("connector") is not None)
    port_penalties: dict[tuple[str, int], int] = {}
    for penalty in screening_penalties:
        key = penalty.charger_id, penalty.connector
        port_penalties[key] = port_penalties.get(key, 0) + penalty.points
    connector_screening = [
        {"charger_id": station, "connector": port, "measurement_samples": port_samples.get((station, port), 0),
         "score": max(0.0, 100.0 - port_penalties.get((station, port), 0))
         if port_samples.get((station, port), 0) else None}
        for station, port in sorted(ports)
    ]

    md = _generate_markdown_report(digest, stations, total_samples, health_score, faults)
    if multimodal_corr:
        review = multimodal_corr["image_review"]
        md += (
            "\n\n## Sàng lọc ảnh đi kèm\n\n"
            f"- SHA-256: `{review['image_sha256']}`\n"
            f"- Kết quả: {review['overall_verdict']}.\n"
            f"- {multimodal_corr['conclusion']}\n"
        )

    return RCAReport(
        status="ok",
        input_sha256=digest,
        total_samples=total_samples,
        analyzed_stations=sorted(stations),
        health_score=health_score,
        diagnosed_faults=faults,
        summary_markdown=md,
        multimodal_correlation=multimodal_corr,
        input_format=replay_rep["input_format"],
        replay_policy=policy.model_dump(exclude_none=True),
        measurement_connector_count=len(replay_rep.get("meter_coverage", [])),
        ocpp_status_notification_count=replay_rep.get("ocpp_status_notifications", 0),
        missing_measurement_samples=replay_rep.get("missing_measurement_samples", {}),
        session_boundary_events=replay_rep.get("session_boundary_events", []),
        screening_penalties=screening_penalties,
        connector_screening=connector_screening,
    )


def _generate_markdown_report(sha: str, stations: set[str], total_samples: int,
                              health: float | None, faults: list[FaultDiagnostic]) -> str:
    stations_str = ", ".join(sorted(stations)) if stations else "N/A"
    score_label = f"{health:.1f} / 100" if health is not None else "Chưa có mẫu đo"
    lines = [
        "# Báo cáo Chẩn đoán Nguyên nhân Gốc rễ (Root Cause Analysis - RCA)",
        "",
        f"- **Mã băm dữ liệu gốc (SHA-256):** `{sha}`",
        f"- **Trạm phân tích:** `{stations_str}`",
        f"- **Tổng số mẫu đo:** `{total_samples}`",
        f"- **Điểm sàng lọc từ log:** **{score_label}**",
        "- Điểm tính một lần cho mỗi loại dấu hiệu và mã lỗi trên từng đầu sạc.",
        f"- **Số lượng sự cố phát hiện:** `{len(faults)}`",
        "",
        "---",
        "",
        "## Danh sách Sự cố & Khuyến nghị Khắc phục",
        "",
    ]

    if not faults:
        lines.append("> Không có phát hiện trong dữ liệu đầu vào.")
        return "\n".join(lines)

    for idx, f in enumerate(faults, 1):
        sev_icon = "🔴" if f.severity == "CRITICAL" else ("🟡" if f.severity == "WARNING" else "ℹ️")
        confidence = f"{f.confidence * 100:.1f}%" if f.confidence is not None else "Chưa định lượng"
        plan = f.remediation_plan
        downtime = (f"~{plan.estimated_downtime_minutes} phút"
                    if plan.estimated_downtime_minutes is not None else "Chưa ước tính")
        lines.extend([
            f"### {idx}. {sev_icon} [{f.severity}] {f.fault_type} — Trạm `{f.charger_id}` (Cổng {f.connector})",
            "",
            f"- **Độ tin cậy chẩn đoán:** `{confidence}`",
            f"- **Dòng bằng chứng nguồn:** `{f.primary_evidence_lines}`",
            f"- **Nhận định:** {f.root_cause_explanation}",
            "",
            "#### Quy trình Khắc phục (Remediation Plan):",
            f"1. **Xử lý khẩn cấp:** {f.remediation_plan.immediate_action}",
            f"2. **Kiểm tra hiện trường:** {f.remediation_plan.field_diagnostic}",
            f"3. **Linh kiện chuẩn bị:** {', '.join(plan.required_parts) or 'Chưa xác định'}",
            f"4. **Thời gian sửa chữa ước tính:** {downtime}",
            "",
            "---",
            "",
        ])

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chẩn đoán nguyên nhân gốc (RCA) log trạm sạc xe điện")
    parser.add_argument("file", help="Đường dẫn tệp log (.ocpp16, .ndjson, .csv, .jsonl)")
    parser.add_argument("--acn", action="store_true", help="Đọc CSV phiên ACN-Data, hỗ trợ gzip")
    parser.add_argument("--policy", type=Path, help="Tệp JSON cấu hình replay")
    parser.add_argument("--json", action="store_true", help="In kết quả dạng JSON")
    parser.add_argument("--output", "-o", help="Lưu báo cáo vào tệp")
    args = parser.parse_args(argv)

    p = Path(args.file)
    if not p.is_file():
        sys.stderr.write(f"Lỗi: Không tìm thấy tệp {args.file}\n")
        return 1

    try:
        acn = args.acn or p.name.lower().endswith((".acn.csv", ".acn.csv.gz"))
        if acn:
            content = read_acn_content(p)
        else:
            with p.open("rb") as source:
                content = source.read(MAX_UPLOAD_BYTES + 1)
            if len(content) > MAX_UPLOAD_BYTES:
                raise ValueError("Tệp dữ liệu vượt 1 MiB")
        policy = None
        if args.policy is not None:
            with args.policy.open("rb") as config:
                policy = parse_policy(config.read(MAX_POLICY_BYTES + 1))
        suffix = p.suffix.lower()
        input_format = "acn_csv" if acn else "csv" if suffix == ".csv" else "jsonl"
        is_ocpp = suffix == ".ocpp16" or (input_format == "jsonl" and is_ocpp_export(content))
        report = diagnose_rca(content, is_ocpp=is_ocpp, policy=policy, input_format=input_format)
    except (OSError, ValueError, EOFError) as exc:
        parser.exit(2, f"{exc}\n")

    if args.json:
        data = asdict(report)
        out = json.dumps(data, ensure_ascii=False, indent=2)
    else:
        out = report.summary_markdown

    if args.output:
        Path(args.output).write_text(out, encoding="utf-8")
        print(f"Đã ghi báo cáo RCA vào: {args.output}")
    else:
        print(out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
