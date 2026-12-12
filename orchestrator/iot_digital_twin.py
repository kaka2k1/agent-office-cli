"""Digital Twin Simulator cho Trạm sạc xe điện & IoT Edge.

Mô phỏng digital twin của các trạm sạc EVSE và luồng telemetry thời gian thực
theo chuẩn OCPP 1.6J và CSV, hỗ trợ inject các lỗi phần cứng, truyền thông
và điện áp có kiểm soát để kiểm thử tự động hóa agent.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

FaultType = Literal[
    "none",
    "ground_fault",
    "connector_lock_failure",
    "welded_contactor",
    "idle_current_leakage",
    "telemetry_gap",
    "meter_drop",
    "voltage_sag",
    "overcurrent_spike",
]


@dataclass
class SimulationConfig:
    charger_id: str = "twin-evse-01"
    connector_count: int = 2
    duration_minutes: int = 15
    interval_seconds: int = 30
    start_time: str = "2026-03-15T08:00:00Z"
    fault_type: FaultType = "none"
    fault_at_step: int = 10
    fault_connector: int = 1
    format: Literal["ocpp16", "jsonl", "csv"] = "ocpp16"


@dataclass
class SimulationOutput:
    config: SimulationConfig
    total_records: int
    raw_content: str
    ground_truth_faults: list[dict[str, Any]]


def simulate_digital_twin(config: SimulationConfig) -> SimulationOutput:
    """Tạo chuỗi dữ liệu mô phỏng digital twin với lỗi được cấu hình."""
    start_dt = datetime.datetime.fromisoformat(config.start_time.replace("Z", "+00:00"))
    steps = max(1, int((config.duration_minutes * 60) / config.interval_seconds))

    records: list[str] = []
    ground_truth: list[dict[str, Any]] = []

    # Trạng thái từng cổng
    state = {}
    for c in range(1, config.connector_count + 1):
        state[c] = {
            "status": "charging",
            "energy_wh": 1000 * c,
            "voltage_v": 230.0,
            "current_a": 16.0,
            "soc": 30.0,
        }

    gap_resume_step = config.fault_at_step + math.ceil(180 / config.interval_seconds)
    current_dt = start_dt
    msg_id = 1

    # Nếu format là CSV, thêm dòng tiêu đề
    if config.format == "csv":
        records.append("charger_id,connector,timestamp,status,energy_wh,voltage_v,current_a")
    elif config.format == "ocpp16":
        # Khởi tạo trạng thái ban đầu cho các cổng
        for conn in range(1, config.connector_count + 1):
            init_sn = [
                2, f"sn-init-{conn}", "StatusNotification",
                {
                    "connectorId": conn,
                    "status": "Charging",
                    "errorCode": "NoError",
                    "timestamp": current_dt.isoformat(),
                }
            ]
            records.append(json.dumps({"charger_id": config.charger_id, "frame": init_sn}))

    for step in range(1, steps + 1):
        for conn in range(1, config.connector_count + 1):
            s = state[conn]

            # Kiểm tra xem bước này có inject lỗi cho connector này không
            is_fault = (step == config.fault_at_step and conn == config.fault_connector)

            # Cập nhật bình thường
            s["energy_wh"] += int((s["voltage_v"] * s["current_a"] * config.interval_seconds) / 3600.0)

            if config.fault_type == "telemetry_gap" and conn == config.fault_connector:
                if step == config.fault_at_step:
                    ground_truth.append({
                        "step": step, "line": None, "fault_type": "COMMUNICATION_TIMEOUT",
                        "charger_id": config.charger_id, "connector": conn, "gap_seconds": None,
                    })
                if config.fault_at_step <= step < gap_resume_step:
                    continue
                if step == gap_resume_step and ground_truth:
                    ground_truth[-1]["line"] = len(records) + 1
                    if config.fault_at_step > 1:
                        ground_truth[-1]["gap_seconds"] = (
                            gap_resume_step - config.fault_at_step + 1
                        ) * config.interval_seconds

            # Fault injection logic
            if is_fault:
                if config.fault_type == "ground_fault":
                    s["status"] = "faulted"
                    s["current_a"] = 0.0
                    ground_truth.append({
                        "step": step,
                        "line": len(records) + 1,
                        "fault_type": "GROUND_FAULT",
                        "charger_id": config.charger_id,
                        "connector": conn,
                        "error_code": "GroundFailure",
                    })
                    if config.format == "ocpp16":
                        # Bắn StatusNotification lỗi
                        notif_frame = [
                            2, f"sn-{msg_id}", "StatusNotification",
                            {
                                "connectorId": conn,
                                "status": "Faulted",
                                "errorCode": "GroundFailure",
                                "timestamp": current_dt.isoformat(),
                            }
                        ]
                        msg_id += 1
                        records.append(json.dumps({"charger_id": config.charger_id, "frame": notif_frame}))

                elif config.fault_type == "connector_lock_failure":
                    s["status"] = "faulted"
                    ground_truth.append({
                        "step": step,
                        "line": len(records) + 1,
                        "fault_type": "CONNECTOR_LOCK_FAILURE",
                        "charger_id": config.charger_id,
                        "connector": conn,
                        "error_code": "ConnectorLockFailure",
                    })
                    if config.format == "ocpp16":
                        notif_frame = [
                            2, f"sn-{msg_id}", "StatusNotification",
                            {
                                "connectorId": conn,
                                "status": "Faulted",
                                "errorCode": "ConnectorLockFailure",
                                "timestamp": current_dt.isoformat(),
                            }
                        ]
                        msg_id += 1
                        records.append(json.dumps({"charger_id": config.charger_id, "frame": notif_frame}))

                elif config.fault_type == "welded_contactor":
                    s["status"] = "idle"
                    s["current_a"] = 3.5  # Dòng nguy hiểm khi idle
                    ground_truth.append({
                        "step": step,
                        "line": len(records) + 1,
                        "fault_type": "CONTACTOR_WELDED",
                        "charger_id": config.charger_id,
                        "connector": conn,
                        "current_a": 3.5,
                    })
                    if config.format == "ocpp16":
                        sn = [
                            2, f"sn-{msg_id}", "StatusNotification",
                            {
                                "connectorId": conn,
                                "status": "Available",
                                "errorCode": "NoError",
                                "timestamp": current_dt.isoformat(),
                            }
                        ]
                        msg_id += 1
                        records.append(json.dumps({"charger_id": config.charger_id, "frame": sn}))

                elif config.fault_type == "idle_current_leakage":
                    s["status"] = "idle"
                    s["current_a"] = 1.1
                    ground_truth.append({
                        "step": step,
                        "line": len(records) + 1,
                        "fault_type": "IDLE_CURRENT_LEAKAGE",
                        "charger_id": config.charger_id,
                        "connector": conn,
                        "current_a": 1.1,
                    })
                    if config.format == "ocpp16":
                        sn = [
                            2, f"sn-{msg_id}", "StatusNotification",
                            {
                                "connectorId": conn,
                                "status": "Available",
                                "errorCode": "NoError",
                                "timestamp": current_dt.isoformat(),
                            }
                        ]
                        msg_id += 1
                        records.append(json.dumps({"charger_id": config.charger_id, "frame": sn}))

                elif config.fault_type == "meter_drop":
                    s["energy_wh"] = max(0, s["energy_wh"] - 800)
                    ground_truth.append({
                        "step": step,
                        "line": len(records) + 1,
                        "fault_type": "METER_ANOMALY",
                        "charger_id": config.charger_id,
                        "connector": conn,
                        "delta_wh": -800,
                    })

                elif config.fault_type == "voltage_sag":
                    s["voltage_v"] = 182.0  # Sụt áp nặng < 195V
                    ground_truth.append({
                        "step": step,
                        "line": len(records) + 1,
                        "fault_type": "VOLTAGE_OUT_OF_RANGE",
                        "charger_id": config.charger_id,
                        "connector": conn,
                        "voltage_v": 182.0,
                    })

                elif config.fault_type == "overcurrent_spike":
                    s["current_a"] = 42.0  # Quá tải dòng > 35A
                    ground_truth.append({
                        "step": step,
                        "line": len(records) + 1,
                        "fault_type": "OVERCURRENT_TRIP",
                        "charger_id": config.charger_id,
                        "connector": conn,
                        "current_a": 42.0,
                    })

            # Format record
            iso_time = current_dt.isoformat()
            if config.format == "ocpp16":
                sample_frame = [
                    2, f"mv-{msg_id}", "MeterValues",
                    {
                        "connectorId": conn,
                        "meterValue": [
                            {
                                "timestamp": iso_time,
                                "sampledValue": [
                                    {"value": str(s["energy_wh"])},
                                    {"measurand": "Voltage", "value": f"{s['voltage_v']:.1f}", "unit": "V"},
                                    {"measurand": "Current.Import", "value": f"{s['current_a']:.1f}", "unit": "A"},
                                ],
                            }
                        ],
                    }
                ]
                msg_id += 1
                records.append(json.dumps({"charger_id": config.charger_id, "frame": sample_frame}))

            elif config.format == "jsonl":
                rec = {
                    "charger_id": config.charger_id,
                    "connector": conn,
                    "timestamp": iso_time,
                    "status": s["status"],
                    "energy_wh": s["energy_wh"],
                    "voltage_v": round(s["voltage_v"], 1),
                    "current_a": round(s["current_a"], 1),
                }
                records.append(json.dumps(rec))

            elif config.format == "csv":
                records.append(
                    f"{config.charger_id},{conn},{iso_time},{s['status']},{s['energy_wh']},"
                    f"{s['voltage_v']:.1f},{s['current_a']:.1f}"
                )

        current_dt += datetime.timedelta(seconds=config.interval_seconds)

    full_text = "\n".join(records) + "\n"
    return SimulationOutput(
        config=config,
        total_records=len(records) - (1 if config.format == "csv" else 0),
        raw_content=full_text,
        ground_truth_faults=ground_truth,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Digital Twin Simulator trạm sạc & IoT")
    parser.add_argument("--charger-id", default="twin-evse-01")
    parser.add_argument("--duration-min", type=int, default=10)
    parser.add_argument("--interval-sec", type=int, default=30)
    parser.add_argument("--fault", choices=[
        "none", "ground_fault", "connector_lock_failure", "welded_contactor",
        "idle_current_leakage", "telemetry_gap", "meter_drop", "voltage_sag", "overcurrent_spike"
    ], default="none")
    parser.add_argument("--fault-step", type=int, default=8)
    parser.add_argument("--format", choices=["ocpp16", "jsonl", "csv"], default="ocpp16")
    parser.add_argument("--output", "-o", help="Đường dẫn tệp xuất")
    args = parser.parse_args(argv)

    cfg = SimulationConfig(
        charger_id=args.charger_id,
        duration_minutes=args.duration_min,
        interval_seconds=args.interval_sec,
        fault_type=args.fault,
        fault_at_step=args.fault_step,
        format=args.format,
    )
    sim = simulate_digital_twin(cfg)

    if args.output:
        Path(args.output).write_text(sim.raw_content, encoding="utf-8")
        print(f"Đã xuất {sim.total_records} bản ghi mô phỏng vào: {args.output}")
        if sim.ground_truth_faults:
            print("Ground truth faults:", json.dumps(sim.ground_truth_faults, ensure_ascii=False))
    else:
        print(sim.raw_content[:500] + ("\n..." if len(sim.raw_content) > 500 else ""))
        print(f"Tổng số bản ghi: {sim.total_records}")
        if sim.ground_truth_faults:
            print("Ground truth faults:", json.dumps(sim.ground_truth_faults, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    sys.exit(main())
