"""Replay one ACN-Data Static session without inferring connector state."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from types import SimpleNamespace

from .iot_ev_telemetry import session_energy_check
from .iot_replay import PartialMeterSample, replay

MAX_EXPANDED_BYTES = 16 * 1024 * 1024
MEDIA_TYPE = "application/vnd.agent-office.acn+csv"
FIELDS = {"", "Charging Current (A)", "Voltage (V)", "Energy Delivered (kWh)"}


def replay_session(content, policy=None, *, energy_tolerance_kwh=None, max_gap_seconds=90):
    if energy_tolerance_kwh is not None and (
        not math.isfinite(energy_tolerance_kwh) or energy_tolerance_kwh < 0
        or not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0
    ):
        raise ValueError("Cần ngưỡng sai số kWh hữu hạn, không âm và khoảng cách mẫu lớn hơn 0")
    try:
        return _replay_session(content, policy, energy_tolerance_kwh, max_gap_seconds)
    except csv.Error as exc:
        raise ValueError("Cấu trúc CSV ACN không hợp lệ") from exc


def _replay_session(content, policy, energy_tolerance_kwh, max_gap_seconds):
    if policy and any(value is not None for value in
                      (policy.csv_columns, policy.csv_energy_unit, policy.csv_status_map)):
        raise ValueError("ACN sử dụng lược đồ và đơn vị của nguồn")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    header = reader.fieldnames
    if not header or len(header) != len(set(header)) or not FIELDS <= set(header):
        raise ValueError("Cần tiêu đề CSV ACN-Data Static")
    energy_readings = []
    if energy_tolerance_kwh is not None and "Power (kW)" not in header:
        raise ValueError("Cần cột Power (kW) để đối chiếu điện năng")
    terminal_unplug_line = None

    def records():
        nonlocal terminal_unplug_line
        for expected_line, row in enumerate(reader, 2):
            line = reader.line_num
            if line != expected_line or None in row or any(value is None for value in row.values()):
                raise ValueError(f"Dòng {line}: cần một bản ghi đầy đủ trên mỗi dòng")
            try:
                raw_energy = row["Energy Delivered (kWh)"]
                kwh = Decimal(raw_energy) if raw_energy else None
                if kwh is not None and (not kwh.is_finite() or not 0 <= kwh <= 1000000):
                    raise ValueError("Chỉ số kWh không hợp lệ")
                voltage, current = row["Voltage (V)"], row["Charging Current (A)"]
                terminal_unplug_line = line if kwh == 0 and row.get("Charging State") == "UNPLUGGED" else None
                energy_wh = (int((kwh * 1000).to_integral_value(rounding=ROUND_HALF_UP))
                             if kwh is not None else None)
                sample = PartialMeterSample.model_validate({
                    "charger_id": "acn-session", "connector": 1, "timestamp": row[""],
                    "status": "unknown",
                    "energy_wh": energy_wh,
                    "voltage_v": float(voltage) if voltage else None,
                    "current_a": float(current) if current else None,
                })
                if energy_tolerance_kwh is not None:
                    raw_power = row["Power (kW)"]
                    power_w = float(Decimal(raw_power) * 1000) if raw_power.strip() else None
                    if power_w is not None and (not math.isfinite(power_w) or power_w < 0):
                        raise ValueError("Công suất ACN không hợp lệ")
                    energy_readings.append(SimpleNamespace(
                        timestamp=sample.timestamp.isoformat(), power_w=power_w,
                        energy_kwh=float(kwh) if kwh is not None else None,
                    ))
                yield sample
            except (ValueError, InvalidOperation) as exc:
                raise ValueError(f"Dòng {line}: số đo ACN không hợp lệ") from exc

    report = replay(records(), input_format="csv", policy=policy)
    session_boundaries = [
        {**item, "kind": "counter_zero_at_unplug"}
        for item in report["findings"]
        if item["kind"] == "meter_decrease" and item["input_line"] == terminal_unplug_line
    ]
    if session_boundaries:
        reasons = report["meter_coverage"][0]["exclusion_reasons"]
        reasons["meter_decrease"] -= len(session_boundaries)
        reasons["counter_zero_at_unplug"] = len(session_boundaries)
        report["findings"] = [
            item for item in report["findings"]
            if item["kind"] != "meter_decrease" or item["input_line"] != terminal_unplug_line
        ]
    report["missing_measurement_samples"]["energy_wh"] = sum(
        row["energy_wh"] for row in report["missing_measurement_samples_by_connector"]
    )
    if energy_tolerance_kwh is not None:
        energy_check = session_energy_check(
            energy_readings, max_gap_seconds=max_gap_seconds, tolerance_kwh=energy_tolerance_kwh,
        )
        report["session_energy_check"] = {
            **energy_check,
            "missing_power_samples": sum(reading.power_w is None for reading in energy_readings),
            "missing_energy_samples": report["missing_measurement_samples"]["energy_wh"],
        }
    return {**report, "source": "acn_static_session", "input_format": "acn_csv",
            "input_sha256": hashlib.sha256(content).hexdigest(),
            "meter_semantics": "session_cumulative_rounded_wh", "status_source": "unknown",
            "session_boundary_events": session_boundaries}


def read_content(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        content = stream.read(MAX_EXPANDED_BYTES + 1)
    if len(content) > MAX_EXPANDED_BYTES:
        raise ValueError("Tệp CSV giải nén vượt 16 MiB")
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--energy-tolerance-kwh", type=float, help="Đối chiếu điện năng với ngưỡng kWh mỗi khoảng mẫu")
    parser.add_argument("--max-gap-seconds", type=float, default=90, help="Khoảng mẫu tối đa khi đối chiếu (mặc định 90 giây)")
    args = parser.parse_args()
    try:
        result = replay_session(read_content(args.input), energy_tolerance_kwh=args.energy_tolerance_kwh,
                                max_gap_seconds=args.max_gap_seconds)
    except (OSError, ValueError, csv.Error, EOFError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
