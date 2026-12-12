"""Offline EV charger state machine for workbook UC01–UC10."""

import math
from copy import deepcopy
from dataclasses import asdict, dataclass

FAULT_FIELDS = {
    "OVER_VOLTAGE": ("voltage_v", "max_voltage_v"),
    "OVER_CURRENT": ("current_a", "max_current_a"),
    "OVER_TEMPERATURE": ("temperature_c", "max_temperature_c"),
}
MEASUREMENT_FIELDS = ("voltage_v", "current_a", "power_w", "energy_kwh", "temperature_c")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class Limits:
    max_voltage_v: float
    max_current_a: float
    max_temperature_c: float

    def __post_init__(self):
        for value in (self.max_voltage_v, self.max_current_a, self.max_temperature_c):
            if not finite(value) or value <= 0:
                raise ValueError("Test limits must be finite positive numbers")


@dataclass(frozen=True)
class Measurement:
    voltage_v: float | None = None
    current_a: float | None = None
    power_w: float | None = None
    energy_kwh: float | None = None
    temperature_c: float | None = None


class ChargerSimulator:
    """Simulate commands and local protection independently of connectivity."""

    def __init__(self, device_id: str, limits: Limits):
        self.device_id = device_id
        self.limits = limits
        self.state = "STANDBY"
        self.fault = None
        self.fault_evidence = None
        self.session_id = None
        self.session_count = 0
        self.awaiting_charge_release = False

    def detect_fault(self, readings):
        if any(value is None for value in readings.values()):
            return "SENSOR_ERROR"
        for fault, (field, limit) in FAULT_FIELDS.items():
            if readings[field] > getattr(self.limits, limit):
                return fault
        return None

    def step(self, timestamp, measurement=None, *, allow_charge=False, reset=False,
             wifi_connected=True, mqtt_connected=True):
        readings = {}
        for field in MEASUREMENT_FIELDS:
            value = getattr(measurement, field, None)
            readings[field] = value if finite(value) and (field == "temperature_c" or value >= 0) else None
        fault = self.detect_fault(readings)
        reset_event = None
        if reset:
            if self.state != "LOCKOUT":
                reset_event = {"result": "ignored"}
            elif fault is not None:
                reset_event = {"result": "rejected", "blocking_fault": fault}
            else:
                reset_event = {"result": "accepted"}
        if not allow_charge:
            self.awaiting_charge_release = False
        if self.state == "LOCKOUT":
            if reset and fault is None:
                self.state = "STANDBY"
                self.fault = None
                self.fault_evidence = None
                self.awaiting_charge_release = allow_charge
        elif fault:
            self.state = "LOCKOUT"
            self.fault = fault
            if fault == "SENSOR_ERROR":
                self.fault_evidence = {"invalid_fields": [field for field in readings if readings[field] is None],
                                       "timestamp": timestamp}
            else:
                field, limit = FAULT_FIELDS[fault]
                self.fault_evidence = {
                    "field": field, "observed": getattr(measurement, field),
                    "limit": getattr(self.limits, limit), "timestamp": timestamp,
                }
        elif allow_charge and not self.awaiting_charge_release:
            if self.state != "CHARGING":
                self.session_count += 1
                self.session_id = f"SESSION_{self.device_id}_{timestamp}_{self.session_count}"
            self.state = "CHARGING"
        else:
            self.state = "STANDBY"

        charging = self.state == "CHARGING"
        if not charging:
            self.session_id = None

        if not charging:
            readings.update(current_a=0.0, power_w=0.0)

        return {
            "device_id": self.device_id,
            "session_id": self.session_id,
            "timestamp": timestamp,
            **readings,
            "charging_status": self.state,
            "fault_reason": self.fault,
            **({"fault_evidence": deepcopy(self.fault_evidence)} if self.fault_evidence else {}),
            **({"reset_event": reset_event} if reset_event else {}),
            "contactor_command": "ON" if charging else "OFF",
            "dashboard_status": "ONLINE" if wifi_connected and mqtt_connected else "OFFLINE",
            "simulated": True,
        }


def demo_scenario():
    """Inputs for the repeatable charging, protection and recovery sequence."""
    standby = Measurement(230, 0, 0, 0, 32)
    charging = Measurement(230, 10, 2300, 0.04, 34)
    hot = Measurement(230, 10, 2300, 0.05, 65)
    steps = [
        (standby, {}),
        (charging, {"allow_charge": True}),
        (charging, {"allow_charge": True, "mqtt_connected": False, "expect_no_telemetry": True}),
        (hot, {"allow_charge": True, "mqtt_connected": False, "expect_no_telemetry": True}),
        (hot, {"reset": True}),
        (standby, {"reset": True, "allow_charge": True}),
        (standby, {}),
        (charging, {"allow_charge": True}),
    ]
    expected = [
        {"charging_status": "STANDBY", "contactor_command": "OFF"},
        {"charging_status": "CHARGING", "contactor_command": "ON"},
        {"charging_status": "CHARGING", "dashboard_status": "OFFLINE"},
        {"charging_status": "LOCKOUT", "fault_reason": "OVER_TEMPERATURE", "contactor_command": "OFF"},
        {"charging_status": "LOCKOUT", "reset_result": "rejected"},
        {"charging_status": "STANDBY", "reset_result": "accepted", "fault_reason": None, "contactor_command": "OFF"},
        {"charging_status": "STANDBY", "contactor_command": "OFF"},
        {"charging_status": "CHARGING", "contactor_command": "ON"},
    ]
    return {
        "device_id": "EVSE_DEMO",
        "limits": asdict(Limits(250, 16, 60)),
        "steps": [
            {"timestamp": f"2026-01-01T00:{minute:02d}:00+00:00",
             "measurement": asdict(measurement), "expected": expected[minute], **options}
            for minute, (measurement, options) in enumerate(steps)
        ],
    }
