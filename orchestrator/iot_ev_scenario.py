"""Run and verify EV charger simulation scenarios."""

import argparse
import hashlib
import json
import sqlite3
from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .iot_ev_charger import ChargerSimulator, Limits, Measurement, demo_scenario
from .iot_ev_telemetry import FaultReason, Telemetry, read_capture_window, read_recorded_samples


class MeasurementExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    value: float
    abs_tolerance: float = Field(ge=0)


NumericExpectation = float | MeasurementExpectation | None


class EVExpected(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    charging_status: Literal["STANDBY", "CHARGING", "LOCKOUT"] | None = None
    contactor_command: Literal["ON", "OFF"] | None = None
    fault_reason: FaultReason | None = None
    dashboard_status: Literal["ONLINE", "OFFLINE"] | None = None
    reset_result: Literal["accepted", "rejected", "ignored"] | None = None
    voltage_v: NumericExpectation = None
    current_a: NumericExpectation = None
    power_w: NumericExpectation = None
    energy_kwh: NumericExpectation = None
    temperature_c: NumericExpectation = None


class EVSimulationStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp: str = Field(max_length=64)
    measurement: Measurement | None = None
    allow_charge: bool = False
    reset: bool = False
    wifi_connected: bool = True
    mqtt_connected: bool = True
    expect_no_telemetry: bool = False
    expected: EVExpected | None = None

    @field_validator("measurement", mode="before")
    @classmethod
    def reject_invalid_sensor_values(cls, value):
        if isinstance(value, dict):
            return {key: reading if type(reading) in (int, float) else None for key, reading in value.items()}
        return value


class EVSimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,48}$")
    limits: Limits
    steps: list[EVSimulationStep] = Field(min_length=1, max_length=500)


class RecordedOutput(BaseModel):
    samples: list[Telemetry] = Field(max_length=10000)


def scenario_windows(body, tolerance_ms):
    if tolerance_ms < 0:
        raise ValueError("Time tolerance must be nonnegative")
    delta = timedelta(milliseconds=tolerance_ms)
    windows = []
    for step in body.steps:
        stamp = Telemetry.normalize_timestamp(step.timestamp)
        instant = datetime.fromisoformat(stamp)
        lower, upper = ((instant - delta).isoformat(timespec="microseconds"),
                        (instant + delta).isoformat(timespec="microseconds"))
        if windows and lower <= windows[-1][2]:
            raise ValueError("Scenario time windows must be ordered and must not overlap")
        windows.append((stamp, lower, upper))
    return windows


def index_recorded(recorded, device_id):
    indexed = {}
    for row in recorded.samples if recorded is not None else []:
        if row.device_id != device_id:
            continue
        if row.timestamp in indexed:
            raise ValueError("Recorded samples contain a duplicate device and timestamp")
        indexed[row.timestamp] = row.model_dump(exclude_unset=True)
    return indexed, sorted(indexed)


def match_recorded(index, window):
    indexed, timestamps = index
    stamp, lower, upper = window
    left, right = bisect_left(timestamps, lower), bisect_right(timestamps, upper)
    count = right - left
    if count != 1:
        return None, count, {}
    sample = indexed[timestamps[left]]
    offset = datetime.fromisoformat(sample["timestamp"]) - datetime.fromisoformat(stamp)
    return sample, count, {
        "observed_timestamp": sample["timestamp"],
        "timestamp_offset_ms": offset / timedelta(milliseconds=1),
    }


def expected_differences(sample, expected):
    actual = {**sample, "reset_result": (sample.get("reset_event") or {}).get("result")}
    differences = []
    for field, value in expected.items():
        observed = actual[field]
        if isinstance(value, dict):
            target, tolerance = value["value"], value["abs_tolerance"]
            if (observed is None
                    or abs(Decimal(str(target)) - Decimal(str(observed))) > Decimal(str(tolerance))):
                differences.append({"field": field, "expected": target, "actual": observed, "abs_tolerance": tolerance})
        elif observed != value:
            differences.append({"field": field, "expected": value, "actual": observed})
    return differences


def run_scenario(body: EVSimulationRequest, *, require_expectations=False, recorded=None,
                 tolerance_ms=0, local_recorded=None, capture_window=None):
    if local_recorded is not None and recorded is None:
        raise ValueError("Local observations require a remote telemetry source")
    if capture_window is not None:
        if recorded is None:
            raise ValueError("Capture boundaries require a remote telemetry source")
        capture_start, capture_end = (Telemetry.normalize_timestamp(value) for value in capture_window)
        if capture_start > capture_end:
            raise ValueError("Capture start must precede capture end")
    windows = scenario_windows(body, tolerance_ms)
    remote_index = index_recorded(recorded, body.device_id)
    local_index = index_recorded(local_recorded, body.device_id)
    charger = ChargerSimulator(body.device_id, body.limits)
    samples = []
    checks = []
    missing = []
    ambiguous = []
    unchecked = []
    local_samples = []
    for number, (step, window) in enumerate(zip(body.steps, windows), 1):
        stamp = window[0]
        match = {}
        candidates = 0
        if recorded is not None:
            sample, candidates, match = match_recorded(remote_index, window)
        else:
            sample = charger.step(stamp, step.measurement, allow_charge=step.allow_charge,
                                  reset=step.reset, wifi_connected=step.wifi_connected,
                                  mqtt_connected=step.mqtt_connected)
        expected = step.expected.model_dump(exclude_unset=True) if step.expected else {}
        if recorded is not None and step.expect_no_telemetry:
            differences = []
            if sample is not None:
                samples.append(sample)
            if candidates:
                differences.append({"field": "telemetry_present", "expected": False, "actual": True})
            check = {"step": number, "timestamp": stamp, **match,
                     "unverified_local_fields": sorted(expected)}
            if capture_window is None:
                check["capture_coverage"] = "not_declared"
            elif capture_start <= window[1] and window[2] <= capture_end:
                check["capture_coverage"] = "within_declared_window"
            else:
                check["capture_coverage"] = "outside_declared_window"
                differences.append({"field": "capture_coverage", "expected": "within_declared_window",
                                    "actual": "outside_declared_window"})
            if local_recorded is not None and expected:
                local, local_count, local_match = match_recorded(local_index, window)
                if local is not None:
                    local_samples.append(local)
                    differences.extend(expected_differences(local, expected))
                    check["local_evidence"] = local_match
                    check["unverified_local_fields"] = []
                else:
                    differences.append({"field": "local_sample_match", "expected": "unique",
                                        "actual": "ambiguous" if local_count else "missing"})
            checks.append({**check, "passed": not differences, "differences": differences})
            continue
        if not expected:
            unchecked.append(number)
        if candidates > 1:
            ambiguous.append(number)
            continue
        if sample is None:
            missing.append(number)
            continue
        samples.append(sample)
        if expected:
            differences = expected_differences(sample, expected)
            checks.append({"step": number, "timestamp": stamp, "passed": not differences,
                           "differences": differences, **match})
    inputs = body.model_dump(mode="json")
    canonical = json.dumps(inputs, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    report = {
        "simulated": True, "samples": samples,
        "scenario_sha256": hashlib.sha256(canonical).hexdigest(),
        "limits": inputs["limits"],
    }
    if recorded is not None:
        report["source"] = "recorded"
        if capture_window is not None:
            report["declared_capture_window"] = {"start": capture_start, "end": capture_end}
        report["time_tolerance_ms"] = tolerance_ms
        if local_recorded is not None:
            report["local_samples"] = local_samples
        source_flags = {row["simulated"] for row in (*samples, *local_samples)}
        report["simulated"] = next(iter(source_flags)) if len(source_flags) == 1 else None
    if checks or require_expectations or recorded is not None:
        report["verification"] = {
            "passed": not missing and not ambiguous and all(row["passed"] for row in checks)
            and (not require_expectations or not unchecked),
            "checks": checks,
            "unchecked_steps": unchecked,
        }
        if recorded is not None:
            report["verification"]["missing_sample_steps"] = missing
            report["verification"]["ambiguous_sample_steps"] = ambiguous
    return report


def load_recorded_file(path):
    content = path.read_bytes()
    return RecordedOutput.model_validate_json(content), {
        "format": "json", "scope": "file_bytes", "sha256": hashlib.sha256(content).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="Scenario JSON; defaults to the built-in demo")
    parser.add_argument("--strict", action="store_true", help="Require expectations for every step")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--observed", type=Path, help="Recorded telemetry JSON to compare by device and timestamp")
    sources.add_argument("--observed-db", type=Path, help="Read observations from an existing EV SQLite database")
    parser.add_argument("--time-tolerance-ms", type=int, default=0, help="Allow timestamp offset when matching recorded data")
    parser.add_argument("--local-observed", type=Path, help="Local telemetry JSON to verify offline steps")
    parser.add_argument("--capture-start", help="Declared remote capture start (ISO 8601 with offset)")
    parser.add_argument("--capture-end", help="Declared remote capture end (ISO 8601 with offset)")
    parser.add_argument("--capture-id", type=int, help="Use a normally closed capture from the receiver SQLite database")
    args = parser.parse_args()
    if args.time_tolerance_ms and not (args.observed or args.observed_db):
        parser.error("--time-tolerance-ms requires a recorded telemetry source")
    if (args.capture_start is None) != (args.capture_end is None):
        parser.error("--capture-start and --capture-end must be used together")
    if args.capture_id is not None and (not args.observed_db or args.capture_start is not None):
        parser.error("--capture-id requires --observed-db and cannot be combined with manual boundaries")
    try:
        body = (EVSimulationRequest.model_validate_json(args.input.read_bytes()) if args.input
                else EVSimulationRequest.model_validate(demo_scenario()))
        evidence_sources = {}
        observed = None
        if args.observed:
            observed, evidence_sources["remote"] = load_recorded_file(args.observed)
        elif args.observed_db:
            windows = [(lower, upper) for _, lower, upper in scenario_windows(body, args.time_tolerance_ms)]
            samples = read_recorded_samples(args.observed_db, body.device_id, windows, capture_id=args.capture_id)
            observed = RecordedOutput.model_validate({"samples": samples})
            encoded = json.dumps(samples, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
            evidence_sources["remote"] = {
                "format": "sqlite", "scope": "candidate_rows", "rows": len(samples),
                "sha256": hashlib.sha256(encoded).hexdigest(),
            }
        local = None
        if args.local_observed:
            local, evidence_sources["local"] = load_recorded_file(args.local_observed)
        capture_window = ((args.capture_start, args.capture_end) if args.capture_start is not None else None)
        if args.capture_id is not None:
            capture_window = read_capture_window(args.observed_db, args.capture_id)
        report = run_scenario(body, require_expectations=args.strict, recorded=observed,
                              tolerance_ms=args.time_tolerance_ms, local_recorded=local,
                              capture_window=capture_window)
        if args.capture_id is not None:
            report["capture_id"] = args.capture_id
        if evidence_sources:
            report["evidence_sources"] = evidence_sources
    except (OSError, ValueError, OverflowError, sqlite3.Error) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(not report.get("verification", {}).get("passed", True))


if __name__ == "__main__":
    raise SystemExit(main())
