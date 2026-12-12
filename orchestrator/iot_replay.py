"""Replay normalized charger telemetry from a local JSONL file."""
import argparse
import csv
import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median
from typing import BinaryIO, Iterable, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

DEMO_TRACE = Path(__file__).resolve().parents[1] / "iot" / "charger_demo.jsonl"
MAX_UPLOAD_BYTES = 1024 * 1024
MAX_POLICY_BYTES = 4096
ChargerStatus = Literal["idle", "charging", "faulted", "unknown"]


class ElectricalLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    min_voltage_v: float | None = Field(default=None, ge=0)
    max_voltage_v: float | None = Field(default=None, gt=0)
    max_current_a: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_voltage_range(self):
        if (self.min_voltage_v is not None and self.max_voltage_v is not None
                and self.min_voltage_v > self.max_voltage_v):
            raise ValueError("Điện áp tối thiểu phải nhỏ hơn hoặc bằng tối đa")
        return self


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    max_gap_seconds: float = Field(default=90, gt=0, le=86400)
    idle_current_a: float = Field(default=0.5, ge=0, le=1000)
    electrical_limits: ElectricalLimits | None = None


class ConnectorThresholds(Thresholds):
    charger_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,48}$")
    connector: int = Field(ge=1, le=255)
    max_gap_seconds: float = Field(gt=0, le=86400)
    idle_current_a: float = Field(ge=0, le=1000)


class ReplayPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    defaults: Thresholds = Field(default_factory=Thresholds)
    connectors: list[ConnectorThresholds] = Field(default_factory=list, max_length=32)
    ocpp_status_max_age_seconds: float | None = Field(default=None, gt=0, le=86400, allow_inf_nan=False)
    csv_columns: dict[str, str] | None = None
    csv_energy_unit: Literal["Wh", "kWh"] | None = None
    csv_status_map: dict[str, ChargerStatus] | None = Field(default=None, max_length=64)

    def electrical_limits_for(self, connector_thresholds):
        return connector_thresholds.electrical_limits or self.defaults.electrical_limits

    @field_validator("csv_status_map")
    @classmethod
    def validate_status_keys(cls, value):
        if value is not None and any(not key.strip() or len(key) > 128 for key in value):
            raise ValueError("Mã trạng thái nguồn phải có từ 1 đến 128 ký tự")
        return value

    @field_validator("csv_columns")
    @classmethod
    def validate_csv_columns(cls, value):
        if value is None:
            return None
        names = Sample.model_fields.keys()
        if value.keys() - names:
            raise ValueError("Ánh xạ chứa trường ngoài lược đồ")
        if any(not name.strip() or len(name) > 128 for name in value.values()):
            raise ValueError("Tên cột nguồn phải có từ 1 đến 128 ký tự")
        effective = [value.get(name, name) for name in names]
        if len(set(effective)) != len(effective):
            raise ValueError("Một cột nguồn không thể ánh xạ tới nhiều trường")
        return value


def parse_policy(raw: str | bytes):
    if len(raw) > MAX_POLICY_BYTES:
        raise ValueError("Cấu hình phân tích vượt quá 4 KiB")
    try:
        return ReplayPolicy.model_validate_json(raw)
    except ValidationError as exc:
        fields = ", ".join(".".join(map(str, error["loc"])) or "JSON" for error in exc.errors())
        raise ValueError(f"Cấu hình phân tích không hợp lệ ({fields})") from exc


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    charger_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,48}$")
    connector: int = Field(ge=1, le=255)
    timestamp: AwareDatetime
    status: ChargerStatus
    energy_wh: int = Field(ge=0)
    voltage_v: float | None = Field(ge=0)
    current_a: float | None = Field(ge=0)

    @field_validator("timestamp", mode="before")
    @classmethod
    def require_timestamp_with_offset(cls, value):
        if not isinstance(value, str) or not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
            r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])", value
        ):
            raise ValueError("Cần mốc thời gian ISO 8601 có múi giờ")
        return datetime.fromisoformat(value)


class PartialMeterSample(Sample):
    energy_wh: int | None = Field(ge=0)


def read_samples(path: Path, *, input_format: Literal["jsonl", "csv"] = "jsonl",
                 policy: ReplayPolicy | None = None) -> Iterable[Sample]:
    with path.open("rb") as source:
        yield from (parse_csv(source, policy) if input_format == "csv" else parse_jsonl(source))


def parse_jsonl(source: BinaryIO) -> Iterable[Sample]:
    for line_no in range(1, 100_002):
        line = source.readline(4097)
        if not line:
            return
        if line_no > 100_000 or len(line) > 4096:
            raise ValueError(f"Dòng {line_no}: vượt giới hạn dữ liệu replay")
        try:
            yield Sample.model_validate_json(line)
        except ValidationError as exc:
            fields = ", ".join(".".join(map(str, error["loc"])) or "JSON" for error in exc.errors())
            raise ValueError(f"Dòng {line_no}: dữ liệu không hợp lệ ({fields})") from exc


def parse_energy_wh(raw: str, unit: str) -> int:
    if unit == "Wh":
        if re.fullmatch(r"[0-9]+", raw):
            return int(raw)
    elif re.fullmatch(r"[0-9]+(?:\.[0-9]{1,3}0*)?", raw):
        whole, _, fraction = raw.partition(".")
        return int(whole) * 1000 + int(fraction[:3].ljust(3, "0"))
    raise ValueError("Chỉ số điện năng phải quy đổi chính xác thành Wh nguyên không âm")


def parse_csv(source: BinaryIO, policy: ReplayPolicy | None = None) -> Iterable[Sample]:
    policy = policy or ReplayPolicy()
    csv_columns = policy.csv_columns
    status_map = policy.csv_status_map or {}
    energy_unit = policy.csv_energy_unit or "Wh"
    names = {field: (csv_columns or {}).get(field, field) for field in Sample.model_fields}
    header = None
    for line_no in range(1, 100_003):
        raw = source.readline(4097)
        if not raw:
            return
        if line_no > 100_001 or len(raw) > 4096:
            raise ValueError(f"Dòng {line_no}: vượt giới hạn dữ liệu replay")
        try:
            encoding = "utf-8-sig" if line_no == 1 else "utf-8"
            row = next(csv.reader([raw.decode(encoding)], strict=True))
            if header is None:
                if len(row) != len(set(row)) or any(not name.strip() for name in row):
                    raise ValueError("Tên cột trùng hoặc rỗng")
                if not set(names.values()) <= set(row) or (csv_columns is None and len(row) != len(names)):
                    raise ValueError("Tên cột CSV không khớp")
                header = row
                continue
            fields = dict(zip(header, row, strict=True))
            data = {name: fields[column] for name, column in names.items()}
            if not re.fullmatch(r"[0-9]+", data["connector"]):
                raise ValueError("connector phải là số nguyên không âm")
            data["connector"] = int(data["connector"])
            data["energy_wh"] = parse_energy_wh(data["energy_wh"], energy_unit)
            data["status"] = status_map.get(data["status"], data["status"])
            for key in ("voltage_v", "current_a"):
                data[key] = float(data[key])
            yield Sample.model_validate(data)
        except (ValueError, csv.Error, StopIteration) as exc:
            if isinstance(exc, ValidationError):
                reason = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors())
            else:
                reason = "kiểm tra tên cột, số cột, UTF-8 và định dạng số"
            raise ValueError(f"Dòng {line_no}: CSV không hợp lệ ({reason})") from exc


def replay_content(content: bytes | bytearray, policy: ReplayPolicy | None = None,
                   input_format: Literal["jsonl", "csv"] = "jsonl"):
    source = io.BytesIO(content)
    return {
        **replay(parse_csv(source, policy) if input_format == "csv" else parse_jsonl(source),
                 policy=policy, input_format=input_format),
        "input_sha256": hashlib.sha256(content).hexdigest(),
    }


@dataclass
class MeterCoverage:
    samples: int = 0
    included_intervals: int = 0
    excluded_intervals: int = 0
    included_meter_delta_wh: int | None = None
    included_seconds: float = 0
    excluded_seconds: float = 0
    exclusion_reasons: dict[str, int] = field(default_factory=lambda: {
        "telemetry_gap": 0, "meter_decrease": 0, "missing_energy": 0,
    })

    def add_interval(self, seconds: float, delta_wh: int | None, *, gap: bool, decreased: bool):
        self.exclusion_reasons["telemetry_gap"] += gap
        self.exclusion_reasons["meter_decrease"] += decreased
        self.exclusion_reasons["missing_energy"] += delta_wh is None
        if gap or decreased or delta_wh is None:
            self.excluded_intervals += 1
            self.excluded_seconds += seconds
        else:
            self.included_intervals += 1
            self.included_seconds += seconds
            self.included_meter_delta_wh = (self.included_meter_delta_wh or 0) + delta_wh


@dataclass
class ChargingWindow:
    charger_id: str
    connector: int
    first_line: int
    first_at: datetime
    start_boundary: str
    last_line: int
    last_at: datetime
    charging_samples: int = 1

    def extend(self, sample: Sample, line: int):
        self.last_at = sample.timestamp
        self.last_line = line
        self.charging_samples += 1

    def finish(self, boundary: str, next_line: int | None = None):
        return {
            **asdict(self),
            "first_at": self.first_at.isoformat(),
            "last_at": self.last_at.isoformat(),
            "observed_span_seconds": (self.last_at - self.first_at).total_seconds(),
            "end_boundary": boundary,
            "next_line": next_line,
        }


def replay(samples: Iterable[Sample], *, policy: ReplayPolicy | None = None,
           input_format: Literal["jsonl", "csv", "ocpp16"] = "jsonl",
           source_lines: Iterable[int] | None = None,
           charging_breaks: set[int] | frozenset[int] = frozenset(),
           allow_empty: bool = False):
    policy = policy or ReplayPolicy()
    if input_format != "csv" and any(value is not None for value in
                                    (policy.csv_columns, policy.csv_energy_unit, policy.csv_status_map)):
        raise ValueError("Cấu hình chuẩn hóa chỉ áp dụng cho CSV")
    overrides = {(row.charger_id, row.connector): row for row in policy.connectors}
    if len(overrides) != len(policy.connectors):
        raise ValueError("Cấu hình lặp đầu sạc")
    last: dict[tuple[str, int], tuple[Sample, int]] = {}
    first_missing_energy: dict[tuple[str, int], dict] = {}
    coverage: dict[tuple[str, int], MeterCoverage] = {}
    sample_intervals: dict[tuple[str, int], list[tuple[float, int, int]]] = {}
    open_windows: dict[tuple[str, int], ChargingWindow] = {}
    charging_windows = []
    findings = []
    sample_count = 0
    measurement_fields = ("voltage_v", "current_a", "energy_wh")
    missing_by_port: dict[tuple[str, int], dict[str, int]] = {}
    source_line = 1 if input_format == "csv" else 0

    def record(kind, sample, **evidence):
        findings.append({
            "kind": kind,
            "charger_id": sample.charger_id,
            "connector": sample.connector,
            "timestamp": sample.timestamp.isoformat(),
            "input_line": source_line,
            "evidence": evidence,
        })

    numbered = enumerate(samples, start=source_line + 1) if source_lines is None else zip(
        source_lines, samples, strict=True
    )
    for source_line, sample in numbered:
        sample_count += 1
        key = sample.charger_id, sample.connector
        if key not in coverage:
            coverage[key] = MeterCoverage()
            sample_intervals[key] = []
            missing_by_port[key] = dict.fromkeys(measurement_fields, 0)
        for field in measurement_fields:
            if getattr(sample, field) is None:
                missing_by_port[key][field] += 1
        meter = coverage[key]
        meter.samples += 1
        thresholds = overrides.get(key, policy.defaults)
        previous, previous_line = last.get(key, (None, None))
        gap = False
        if previous is not None:
            interval = sample.timestamp - previous.timestamp
            if interval <= timedelta(0):
                raise ValueError(f"Dòng {source_line}: Mốc thời gian phải tăng cho {key[0]} / {key[1]}")
            seconds = interval.total_seconds()
            sample_intervals[key].append((seconds, source_line, previous_line))
            delta_wh = (sample.energy_wh - previous.energy_wh
                        if sample.energy_wh is not None and previous.energy_wh is not None else None)
            if delta_wh is None and key not in first_missing_energy:
                first_missing_energy[key] = {
                    "previous_line": previous_line, "input_line": source_line,
                    "previous_missing": previous.energy_wh is None, "current_missing": sample.energy_wh is None,
                }
            gap = seconds > thresholds.max_gap_seconds
            decreased = delta_wh is not None and delta_wh < 0
            meter.add_interval(seconds, delta_wh, gap=gap, decreased=decreased)
            if gap:
                record("telemetry_gap", sample, previous_timestamp=previous.timestamp.isoformat(),
                       previous_input_line=previous_line,
                       elapsed_seconds=seconds, limit_seconds=thresholds.max_gap_seconds)
            if decreased:
                record("meter_decrease", sample, previous_timestamp=previous.timestamp.isoformat(),
                       previous_input_line=previous_line,
                       previous_wh=previous.energy_wh, observed_wh=sample.energy_wh)
        limits = policy.electrical_limits_for(thresholds)
        if limits is not None:
            voltage = sample.voltage_v
            if voltage is not None and (
                (limits.min_voltage_v is not None and voltage < limits.min_voltage_v)
                or (limits.max_voltage_v is not None and voltage > limits.max_voltage_v)
            ):
                record("voltage_out_of_range", sample, voltage_v=voltage,
                       min_voltage_v=limits.min_voltage_v, max_voltage_v=limits.max_voltage_v)
            current = sample.current_a
            if current is not None and limits.max_current_a is not None and current > limits.max_current_a:
                record("current_out_of_range", sample, current_a=current, max_current_a=limits.max_current_a)
        status_break = sample_count in charging_breaks
        if key in open_windows and (gap or status_break or sample.status != "charging"):
            boundary = "gap" if gap else "status_event" if status_break else sample.status
            charging_windows.append(open_windows.pop(key).finish(boundary, source_line))
        if sample.status == "charging":
            if key in open_windows:
                open_windows[key].extend(sample, source_line)
            else:
                boundary = ("first_sample" if previous is None else "gap" if gap
                            else "status_event" if status_break else previous.status)
                open_windows[key] = ChargingWindow(
                    *key, source_line, sample.timestamp, boundary, source_line, sample.timestamp
                )
        if (sample.status == "idle" and sample.current_a is not None
                and sample.current_a > thresholds.idle_current_a):
            record("current_while_idle", sample, current_a=sample.current_a, voltage_v=sample.voltage_v,
                   limit_a=thresholds.idle_current_a)
        if sample.status == "faulted" and (previous is None or previous.status != "faulted"):
            record("reported_fault", sample, previous_status=previous.status if previous else None)
        last[key] = sample, source_line

    if sample_count == 0 and not allow_empty:
        raise ValueError("Tệp replay không có mẫu")
    charging_windows.extend(window.finish("end_of_input") for window in open_windows.values())
    return {
        "schema_version": 1,
        "mode": "local_replay",
        "input_format": input_format,
        **({"csv_energy_unit": policy.csv_energy_unit or "Wh", "csv_status_map": policy.csv_status_map or {}}
           if input_format == "csv" else {}),
        **({"csv_columns": {name: policy.csv_columns.get(name, name) for name in Sample.model_fields}}
           if policy.csv_columns is not None else {}),
        "samples": sample_count,
        "missing_measurement_samples": {
            field: sum(counts[field] for counts in missing_by_port.values())
            for field in (measurement_fields if input_format == "ocpp16" else measurement_fields[:2])
        },
        "missing_measurement_samples_by_connector": [
            {"charger_id": station, "connector": port, **missing_by_port[station, port]}
            for station, port in sorted(missing_by_port)
        ],
        "connectors": len(last),
        "charging_windows": sorted(charging_windows, key=lambda window: window["first_line"]),
        "meter_coverage": [
            {"charger_id": station, "connector": port, **asdict(coverage[station, port]),
             **({"first_missing_energy_interval": first_missing_energy[station, port]}
                if (station, port) in first_missing_energy else {})}
            for station, port in sorted(coverage)
        ],
        "sampling_cadence": [
            describe_cadence(station, port, sample_intervals[station, port],
                             overrides.get((station, port), policy.defaults).max_gap_seconds)
            for station, port in sorted(sample_intervals)
        ],
        "thresholds": policy.defaults.model_dump(exclude_none=True),
        "connector_thresholds": [overrides[key].model_dump(exclude_none=True) for key in sorted(overrides)],
        "unmatched_connector_thresholds": [
            {"charger_id": station, "connector": port} for station, port in sorted(overrides.keys() - last.keys())
        ],
        "findings": findings,
    }


def describe_cadence(station, port, intervals, limit):
    ordered = sorted(intervals)
    observed = [seconds for seconds, _, _ in ordered]
    within = [seconds for seconds in observed if seconds <= limit]
    return {
        "charger_id": station, "connector": port, "intervals": len(observed),
        "max_gap_seconds": limit, "over_limit_intervals": len(observed) - len(within),
        "median_seconds": median(observed) if observed else None,
        "p95_seconds": observed[(95 * len(observed) + 99) // 100 - 1] if observed else None,
        "median_within_limit_seconds": median(within) if within else None,
        "longest_interval": (
            {"seconds": ordered[-1][0], "input_line": ordered[-1][1], "previous_input_line": ordered[-1][2]}
            if ordered else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--policy", type=Path)
    args = parser.parse_args()
    try:
        policy = None
        if args.policy:
            with args.policy.open("rb") as config:
                policy = parse_policy(config.read(MAX_POLICY_BYTES + 1))
        input_format = "csv" if args.input.suffix.lower() == ".csv" else "jsonl"
        samples = read_samples(args.input, input_format=input_format, policy=policy)
        report = replay(samples, policy=policy, input_format=input_format)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
