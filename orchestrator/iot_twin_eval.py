"""Check whether RCA detects observable evidence in synthetic Digital Twin logs."""
import argparse
import datetime
import json
from typing import get_args

from .iot_digital_twin import FaultType, SimulationConfig, simulate_digital_twin
from .iot_ocpp import check_freshness, replay_ocpp_content
from .iot_replay import ReplayPolicy
from .iot_rca import diagnose_rca
from .iot_triage import build_triage

OBSERVATIONS = {
    "ground_fault": "GROUND_FAULT",
    "connector_lock_failure": "CONNECTOR_LOCK_FAILURE",
    "welded_contactor": "CURRENT_WHILE_IDLE",
    "idle_current_leakage": "CURRENT_WHILE_IDLE",
    "telemetry_gap": "TELEMETRY_GAP",
    "meter_drop": "METER_ANOMALY",
    "voltage_sag": "VOLTAGE_OUT_OF_RANGE",
    "overcurrent_spike": "CURRENT_OUT_OF_RANGE",
}
POLICY = {"defaults": {"electrical_limits": {
    "min_voltage_v": 200, "max_voltage_v": 260, "max_current_a": 35,
}}}


PROFILES = {
    "baseline": {"interval_seconds": 30, "connector_count": 2, "fault_connector": 1, "fault_at_step": 6},
    "early_third_connector": {"interval_seconds": 20, "connector_count": 3, "fault_connector": 3, "fault_at_step": 2},
    "late_second_connector": {"interval_seconds": 45, "connector_count": 2, "fault_connector": 2, "fault_at_step": 12},
    "at_gap_threshold": {"interval_seconds": 90, "connector_count": 4, "fault_connector": 4, "fault_at_step": 5},
}


def evaluate_case(fmt, scenario, profile_name):
    profile = PROFILES[profile_name]
    simulation = simulate_digital_twin(SimulationConfig(format=fmt, fault_type=scenario, **profile))
    report = diagnose_rca(simulation.raw_content, is_ocpp=fmt == "ocpp16", policy=POLICY,
                          input_format="csv" if fmt == "csv" else "jsonl")
    expected = OBSERVATIONS.get(scenario)
    if fmt != "ocpp16" and scenario in ("ground_fault", "connector_lock_failure"):
        expected = "STATION_FAULTED_STATE"
    truth = next(iter(simulation.ground_truth_faults), {})
    line = truth.get("line")
    port = profile["fault_connector"] if expected else None
    matching = [
        fault for fault in report.diagnosed_faults if fault.fault_type == expected
        and fault.connector == port and line in fault.primary_evidence_lines
    ]
    unexpected_ports = sorted({fault.connector for fault in report.diagnosed_faults if fault.connector != port})
    observed_kinds = {fault.fault_type for fault in report.diagnosed_faults}
    allowed_kinds = {expected} if expected else set()
    if fmt == "ocpp16" and scenario in ("ground_fault", "connector_lock_failure"):
        allowed_kinds.add("STATION_FAULTED_STATE")
    unexpected_kinds = sorted(observed_kinds - allowed_kinds)
    return {
        "format": fmt, "scenario": scenario, "profile": profile_name, "configuration": profile,
        "expected_observation": expected, "expected_connector": port, "expected_source_line": line,
        "input_sha256": report.input_sha256, "observed_kinds": sorted(observed_kinds),
        "unexpected_kinds": unexpected_kinds, "matched_evidence": [fault.primary_evidence_lines for fault in matching],
        "unexpected_connectors": unexpected_ports,
        "passed": not unexpected_kinds and not unexpected_ports and (expected is None or bool(matching)),
    }


def evaluate(matrix=False):
    profiles = PROFILES if matrix else ("baseline",)
    cases = [
        evaluate_case(fmt, scenario, profile)
        for profile in profiles for fmt in ("ocpp16", "jsonl", "csv") for scenario in get_args(FaultType)
    ]
    freshness_cases = [_evaluate_freshness(), _evaluate_missing_meter_stream()]
    cadence_case = _evaluate_cadence_case()
    passed = (all(row["passed"] for row in cases) and all(row["passed"] for row in freshness_cases)
              and cadence_case["passed"])
    return {
        "synthetic": True,
        "policy": POLICY,
        "passed": passed,
        "cases": cases,
        "freshness_cases": freshness_cases,
        "cadence_case": cadence_case,
    }


def _evaluate_freshness():
    """Deterministic OCPP freshness case: telemetry_gap on port 2, step 28 of 30, cadence 30s."""
    profile = {"interval_seconds": 30, "connector_count": 2, "fault_connector": 2, "fault_at_step": 28}
    config = SimulationConfig(format="ocpp16", fault_type="telemetry_gap", **profile)
    simulation = simulate_digital_twin(config)

    replay = replay_ocpp_content(simulation.raw_content.encode())
    start = datetime.datetime.fromisoformat(config.start_time.replace("Z", "+00:00"))
    cutoff = start + datetime.timedelta(minutes=config.duration_minutes)
    expected = [(config.charger_id, port) for port in (1, 2)]
    before = check_freshness(replay, cutoff, 119, expected)
    at_limit = check_freshness(replay, cutoff, 120, expected)
    return {
        "scenario": "ocpp_tail_silence",
        "configuration": profile,
        "input_sha256": replay["input_sha256"],
        "below_age": before,
        "at_age": at_limit,
        "passed": (
            len(simulation.ground_truth_faults) == 1
            and simulation.ground_truth_faults[0]["line"] is None
            and not before["passed"]
            and not before["missing_connectors"]
            and [(row["connector"], row["age_seconds"], row["status"])
                 for row in before["connectors"]] == [(1, 30, "fresh"), (2, 120, "stale")]
            and at_limit["passed"]
        ),
    }


def _evaluate_missing_meter_stream():
    config = SimulationConfig(duration_minutes=2, fault_type="telemetry_gap",
                              fault_at_step=1, fault_connector=2)
    simulation = simulate_digital_twin(config)
    replay = replay_ocpp_content(simulation.raw_content.encode())
    start = datetime.datetime.fromisoformat(config.start_time.replace("Z", "+00:00"))
    cutoff = start + datetime.timedelta(minutes=config.duration_minutes)
    expected = [(config.charger_id, port) for port in (1, 2)]
    freshness = check_freshness(replay, cutoff, 30, expected)
    triage = build_triage({**replay, "freshness": freshness})
    missing_items = [item for item in triage if item["kind"] == "missing_meter"]
    status_ports = [(row["charger_id"], row["connector"]) for row in replay["ocpp_latest_connector_statuses"]]
    meters = [(row["connector"], row["age_seconds"], row["status"]) for row in freshness["connectors"]]
    return {
        "scenario": "ocpp_missing_meter_stream",
        "input_sha256": replay["input_sha256"],
        "status_connectors": replay["ocpp_latest_connector_statuses"],
        "freshness": freshness,
        "missing_meter_triage": missing_items,
        "passed": (
            not freshness["passed"]
            and (config.charger_id, 2) in status_ports
            and freshness["missing_connectors"] == [{"charger_id": config.charger_id, "connector": 2}]
            and meters == [(1, 30, "fresh")]
            and [(item["charger_id"], item["connector"], item["source_lines"])
                 for item in missing_items] == [(config.charger_id, 2, [2])]
            and missing_items[0].get("status_evidence", {}).get("resolved_ocpp_status") == "Charging"
        ),
    }


def _evaluate_cadence_case():
    """Cadence case: twin-fast (30s, telemetry_gap, step 6) vs twin-slow (120s, no fault).

    With policy: twin-slow connector 1 gets max_gap_seconds=120 so its natural 120s cadence
    is not flagged.  Without policy (default 90s limit) twin-slow would produce a false alarm,
    demonstrating that the policy override is necessary.
    """
    fast = simulate_digital_twin(SimulationConfig(
        charger_id="twin-fast", connector_count=1, fault_type="telemetry_gap", fault_at_step=6,
    ))
    slow = simulate_digital_twin(SimulationConfig(
        charger_id="twin-slow", connector_count=1, interval_seconds=120,
    ))
    content = "\n".join((fast.raw_content.rstrip("\n"), slow.raw_content)).encode()
    policy = ReplayPolicy.model_validate({
        "connectors": [{
            "charger_id": slow.config.charger_id, "connector": 1,
            "max_gap_seconds": 120, "idle_current_a": 0.5,
        }],
    })
    baseline = replay_ocpp_content(content)
    tuned = replay_ocpp_content(content, policy=policy)
    gaps = [row for row in tuned["findings"] if row["kind"] == "telemetry_gap"]
    baseline_slow = [row for row in baseline["findings"]
                     if row["kind"] == "telemetry_gap" and row["charger_id"] == slow.config.charger_id]
    expected_line = fast.ground_truth_faults[0]["line"]
    return {
        "scenario": "mixed_station_cadence",
        "input_sha256": tuned["input_sha256"],
        "policy": policy.model_dump(exclude_none=True),
        "expected_source_line": expected_line,
        "gap_findings_with_policy": gaps,
        "slow_gaps_without_override": len(baseline_slow),
        "passed": (
            bool(baseline_slow)
            and [(row["charger_id"], row["connector"], row["input_line"]) for row in gaps]
            == [(fast.config.charger_id, 1, expected_line)]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", action="store_true", help="Include cadence, fault position and connector variants")
    args = parser.parse_args()
    report = evaluate(matrix=args.matrix)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
