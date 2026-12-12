"""Receive EV charger telemetry and query local SQLite history."""
import argparse
import json
import logging
import signal
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FaultEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    field: Literal["voltage_v", "current_a", "temperature_c"]
    observed: float
    limit: float
    timestamp: str = Field(max_length=64)

class SensorEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    invalid_fields: list[Literal["voltage_v", "current_a", "power_w", "energy_kwh", "temperature_c"]] = Field(
        min_length=1, max_length=5,
    )
    timestamp: str = Field(max_length=64)

FaultReason = Literal["OVER_VOLTAGE", "OVER_CURRENT", "OVER_TEMPERATURE", "SENSOR_ERROR"]


class ResetEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    result: Literal["accepted", "rejected", "ignored"]
    blocking_fault: FaultReason | None = None


class Telemetry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    device_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,48}$")
    session_id: str | None = Field(max_length=100)
    timestamp: str
    voltage_v: float | None = Field(ge=0)
    current_a: float | None = Field(ge=0)
    power_w: float | None = Field(ge=0)
    energy_kwh: float | None = Field(ge=0)
    temperature_c: float | None
    charging_status: Literal["STANDBY", "CHARGING", "LOCKOUT"]
    fault_reason: FaultReason | None
    contactor_command: Literal["ON", "OFF"]
    dashboard_status: Literal["STANDBY", "CHARGING", "LOCKOUT", "ONLINE", "OFFLINE"]
    simulated: bool
    fault_evidence: FaultEvidence | SensorEvidence | None = None
    reset_event: ResetEvent | None = None

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value):
        timestamp = datetime.fromisoformat(value)
        if timestamp.utcoffset() is None:
            raise ValueError("Timestamp requires a UTC offset")
        return timestamp.astimezone(timezone.utc).isoformat(timespec="microseconds")


class TelemetryStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS ev_telemetry (
                    device_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    session_id TEXT,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (device_id, timestamp)
                ) WITHOUT ROWID
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS ev_telemetry_session
                ON ev_telemetry (device_id, session_id, timestamp)
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS ev_receiver_capture (
                    id INTEGER PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    end_reason TEXT,
                    tracks_receipts INTEGER NOT NULL DEFAULT 0
                )
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(ev_receiver_capture)")}
            if "tracks_receipts" not in columns:
                db.execute("ALTER TABLE ev_receiver_capture ADD COLUMN tracks_receipts INTEGER NOT NULL DEFAULT 0")
            db.execute("""
                CREATE TABLE IF NOT EXISTS ev_capture_receipts (
                    capture_id INTEGER NOT NULL,
                    device_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    PRIMARY KEY (capture_id, device_id, timestamp)
                ) WITHOUT ROWID
            """)

    def begin_capture(self, instant):
        start = Telemetry.normalize_timestamp(instant.isoformat())
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("INSERT INTO ev_receiver_capture (started_at, tracks_receipts) VALUES (?, 1)",
                              (start,)).lastrowid

    def end_capture(self, capture_id, instant, reason):
        end = Telemetry.normalize_timestamp(instant.isoformat())
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE ev_receiver_capture SET ended_at=?, end_reason=? WHERE id=? AND ended_at IS NULL",
                       (end, reason, capture_id))

    def receive(self, topic: str, payload: bytes, *, capture_id: int | None = None) -> bool:
        if len(payload) > 16384:
            raise ValueError("Telemetry payload exceeds 16 KiB")
        sample = Telemetry.model_validate_json(payload)
        if sample.dashboard_status == "OFFLINE":
            raise ValueError("Offline simulation samples cannot be received as live telemetry")
        if topic != f"evcharger/{sample.device_id}/telemetry":
            raise ValueError("MQTT topic does not match device_id")
        encoded = sample.model_dump_json(exclude_unset=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            result = db.execute("INSERT OR IGNORE INTO ev_telemetry VALUES (?, ?, ?, ?)",
                                (sample.device_id, sample.timestamp, sample.session_id, encoded))
            inserted = bool(result.rowcount)
            if not inserted:
                existing, = db.execute("SELECT payload FROM ev_telemetry WHERE device_id=? AND timestamp=?",
                                       (sample.device_id, sample.timestamp)).fetchone()
                if existing != encoded:
                    raise ValueError("Conflicting telemetry for same device and timestamp")
            if capture_id is not None:
                active = db.execute(
                    "SELECT 1 FROM ev_receiver_capture WHERE id=? AND ended_at IS NULL AND tracks_receipts=1",
                    (capture_id,),
                ).fetchone()
                if active is None:
                    raise ValueError("Capture is not open for receipt tracking")
                db.execute("INSERT OR IGNORE INTO ev_capture_receipts VALUES (?, ?, ?)",
                           (capture_id, sample.device_id, sample.timestamp))
            return inserted

    def history(self, device_id: str, session_id: str | None = None, limit: int = 500, *, before=None):
        filters, params = "device_id=?", [device_id]
        if session_id is not None:
            filters += " AND session_id=?"
            params.append(session_id)
        if before is not None:
            filters += " AND timestamp<?"
            params.append(before)
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                f"SELECT payload FROM ev_telemetry WHERE {filters} ORDER BY timestamp DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [Telemetry.model_validate_json(payload).model_dump(exclude_unset=True) for (payload,) in reversed(rows)]

    def sessions(self, device_id: str, limit: int):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("""
                SELECT session_id, MIN(timestamp) AS first_sample_at, MAX(timestamp) AS last_sample_at,
                       COUNT(*) AS sample_count
                FROM ev_telemetry WHERE device_id=? AND session_id IS NOT NULL
                GROUP BY session_id ORDER BY last_sample_at DESC, session_id LIMIT ?
            """, (device_id, limit)).fetchall()
        return [dict(row) for row in rows]

    def session_samples(self, device_id: str, session_id: str):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT payload FROM ev_telemetry WHERE device_id=? AND session_id=? ORDER BY timestamp",
                (device_id, session_id),
            )
            for (payload,) in rows:
                yield Telemetry.model_validate_json(payload)


def session_energy_check(samples, *, max_gap_seconds, tolerance_kwh):
    previous = None
    counts = {"compared": 0, "gap": 0, "missing_measurement": 0, "counter_decrease": 0, "outside_tolerance": 0}
    examples = {}
    sample_count = 0
    interval_microseconds = dict.fromkeys(("compared", "gap", "missing_measurement", "counter_decrease"), 0)
    metered_kwh = estimated_kwh = Fraction()
    tolerance = Fraction(str(tolerance_kwh))
    for current in samples:
        sample_count += 1
        if previous is not None:
            elapsed = datetime.fromisoformat(current.timestamp) - datetime.fromisoformat(previous.timestamp)
            microseconds = elapsed // timedelta(microseconds=1)
            seconds = elapsed.total_seconds()
            evidence = {"from_timestamp": previous.timestamp, "to_timestamp": current.timestamp,
                        "elapsed_seconds": seconds}
            if seconds > max_gap_seconds:
                kind = "gap"
            elif None in (previous.power_w, current.power_w, previous.energy_kwh, current.energy_kwh):
                kind = "missing_measurement"
            elif current.energy_kwh < previous.energy_kwh:
                kind = "counter_decrease"
                evidence.update(previous_kwh=previous.energy_kwh, current_kwh=current.energy_kwh)
            else:
                kind = "compared"
                metered = Fraction(str(current.energy_kwh)) - Fraction(str(previous.energy_kwh))
                integrated_watts = Fraction(str(previous.power_w)) + Fraction(str(current.power_w))
                estimated = integrated_watts * microseconds / (2 * 1_000_000 * 3_600_000)
                metered_kwh += metered
                estimated_kwh += estimated
                if abs(metered - estimated) > tolerance:
                    counts["outside_tolerance"] += 1
                    if "outside_tolerance" not in examples:
                        examples["outside_tolerance"] = {
                            **evidence, "metered_delta_kwh": float(metered), "estimated_kwh": float(estimated),
                            "absolute_difference_kwh": float(abs(metered - estimated)),
                            "from_reading": {"power_w": previous.power_w, "energy_kwh": previous.energy_kwh},
                            "to_reading": {"power_w": current.power_w, "energy_kwh": current.energy_kwh},
                        }
            counts[kind] += 1
            interval_microseconds[kind] += microseconds
            if kind != "compared":
                examples.setdefault(kind, evidence)
        previous = current
    observed_microseconds = sum(interval_microseconds.values())
    compared_microseconds = interval_microseconds["compared"]
    difference_kwh = estimated_kwh - metered_kwh
    difference_percent = None
    if metered_kwh:
        try:
            difference_percent = float(100 * difference_kwh / metered_kwh)
        except OverflowError:
            # Keep the energy totals usable when a tiny meter delta makes the ratio unrepresentable.
            pass
    return {
        "samples": sample_count, "interval_counts": counts, "first_examples": examples,
        "compared_seconds": compared_microseconds / 1_000_000, "max_gap_seconds": max_gap_seconds,
        "observed_span_seconds": observed_microseconds / 1_000_000,
        "coverage_percent": 100 * compared_microseconds / observed_microseconds if observed_microseconds else None,
        "interval_seconds": {kind: value / 1_000_000 for kind, value in interval_microseconds.items()},
        "tolerance_kwh_per_interval": tolerance_kwh,
        "metered_delta_kwh": float(metered_kwh) if counts["compared"] else None,
        "estimated_kwh": float(estimated_kwh) if counts["compared"] else None,
        "estimated_minus_metered_kwh": float(difference_kwh) if counts["compared"] else None,
        "estimated_minus_metered_percent": difference_percent,
        "method": "trapezoidal_power_integration",
    }


def capture_status(started_at, ended_at, end_reason, tracks_receipts):
    if ended_at is None:
        return "unclosed"
    if ended_at < started_at:
        return "invalid_window"
    if end_reason != "operator_stop":
        return "interrupted"
    if not tracks_receipts:
        return "legacy"
    return "eligible"


def list_captures(path: Path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""
            SELECT c.id, c.started_at, c.ended_at, c.end_reason, c.tracks_receipts,
                   (SELECT COUNT(*) FROM ev_capture_receipts r WHERE r.capture_id=c.id)
            FROM ev_receiver_capture c ORDER BY c.id DESC
        """).fetchall()
    return [
        {"capture_id": capture, "started_at": start, "ended_at": end,
         "end_reason": reason, "unique_receipts": count if tracked else None,
         "status": capture_status(start, end, reason, tracked)}
        for capture, start, end, reason, tracked, count in rows
    ]


def read_capture_window(path: Path, capture_id: int):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT started_at, ended_at, end_reason, tracks_receipts FROM ev_receiver_capture WHERE id=?",
                         (capture_id,)).fetchone()
    status = capture_status(*row) if row else "missing"
    if status == "legacy":
        raise ValueError("Capture predates per-capture receipt tracking; collect a new capture")
    if status != "eligible":
        raise ValueError("Capture must be closed normally and have a valid time window")
    return row[0], row[1]


def read_recorded_samples(path: Path, device_id: str, windows: list[tuple[str, str]], *, capture_id=None):
    """Read up to two candidates per time window from one read-only snapshot."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        rows = []
        if capture_id is None:
            query = ("SELECT payload FROM ev_telemetry WHERE device_id=? AND timestamp BETWEEN ? AND ? "
                     "ORDER BY timestamp LIMIT 2")
            prefix = ()
        else:
            query = ("SELECT t.payload FROM ev_capture_receipts r JOIN ev_telemetry t USING (device_id, timestamp) "
                     "WHERE r.capture_id=? AND r.device_id=? AND r.timestamp BETWEEN ? AND ? "
                     "ORDER BY r.timestamp LIMIT 2")
            prefix = (capture_id,)
        for lower, upper in windows:
            rows.extend(db.execute(query, (*prefix, device_id, lower, upper)).fetchall())
    return [json.loads(payload) for (payload,) in rows]


def telemetry_warnings(sample):
    warnings = []
    state = sample.get("charging_status")
    command = sample.get("contactor_command")
    if state in ("STANDBY", "LOCKOUT") and command == "ON":
        warnings.append("contactor_on_outside_charging")
    if state == "CHARGING" and command == "OFF":
        warnings.append("contactor_off_while_charging")
    if state == "LOCKOUT" and not sample.get("fault_reason"):
        warnings.append("lockout_without_fault_reason")
    return warnings


def annotate_history(samples, *, max_gap_seconds=None):
    previous = None
    for sample in samples:
        warnings = telemetry_warnings(sample)
        if (max_gap_seconds is not None and previous is not None
                and sample["session_id"] and sample["session_id"] == previous["session_id"]):
            elapsed = (datetime.fromisoformat(sample["timestamp"])
                       - datetime.fromisoformat(previous["timestamp"])).total_seconds()
            if elapsed > max_gap_seconds:
                warnings.append("session_telemetry_gap")
                sample["gap_evidence"] = {
                    "previous_timestamp": previous["timestamp"],
                    "elapsed_seconds": elapsed, "max_gap_seconds": max_gap_seconds,
                }
        energy = sample["energy_kwh"]
        if (previous is not None and sample["session_id"]
                and sample["session_id"] == previous["session_id"]
                and previous["energy_kwh"] is not None and energy is not None
                and energy < previous["energy_kwh"]):
            warnings.append("session_energy_decreased")
            sample["energy_decrease_evidence"] = {
                "previous_timestamp": previous["timestamp"],
                "previous_energy_kwh": previous["energy_kwh"],
            }
        if warnings:
            sample["telemetry_warnings"] = warnings
        previous = sample


def latest_status(sample, checked_at, max_age_seconds):
    age = ((checked_at - datetime.fromisoformat(sample["timestamp"])).total_seconds()
           if sample is not None else None)
    if age is None:
        reason = "no_sample"
    elif age < 0:
        reason = "future_timestamp"
    elif age > max_age_seconds:
        reason = "stale"
    else:
        reason = "fresh"
    return {
        "communication": "ONLINE" if reason == "fresh" else "OFFLINE",
        "freshness_reason": reason, "age_seconds": age,
        "max_age_seconds": max_age_seconds, "checked_at": checked_at.isoformat(),
        "sample": sample,
        "telemetry_warnings": (
            sample["telemetry_warnings"] if sample and "telemetry_warnings" in sample
            else telemetry_warnings(sample) if sample is not None else []
        ),
    }


def publish_simulation(client, samples):
    if not isinstance(samples, list):
        raise ValueError("Simulation samples must be a list")
    queued = {}
    for raw in samples:
        sample = Telemetry.model_validate(raw)
        if not sample.simulated:
            raise ValueError("Publisher accepts simulated samples only")
        if sample.dashboard_status == "OFFLINE":
            continue
        key = (sample.device_id, sample.timestamp)
        payload = sample.model_dump_json(exclude_unset=True)
        if queued.setdefault(key, payload) != payload:
            raise ValueError("Conflicting telemetry for same device and timestamp")
    for (device_id, _), payload in queued.items():
        result = client.publish(f"evcharger/{device_id}/telemetry", payload, qos=1)
        result.wait_for_publish(timeout=5)
        if not result.is_published():
            raise RuntimeError("MQTT publish acknowledgement timeout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/ev_charger.db"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=1883)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", type=Path, help="Publish online samples from a simulator response JSON")
    mode.add_argument("--list-captures", action="store_true", help="List receiver captures in an existing database")
    args = parser.parse_args()
    if args.list_captures:
        try:
            print(json.dumps({"captures": list_captures(args.db)}, ensure_ascii=False, indent=2))
        except sqlite3.Error as exc:
            parser.exit(2, f"{exc}\n")
        return
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        parser.error("MQTT receiver requires paho-mqtt 2.x")
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if args.publish is not None:
        samples = json.loads(args.publish.read_text(encoding="utf-8"))["samples"]
        client.connect(args.host, args.port)
        client.loop_start()
        try:
            publish_simulation(client, samples)
        finally:
            client.disconnect()
            client.loop_stop()
        return

    store = TelemetryStore(args.db)
    logging.basicConfig(level=logging.INFO)
    active_capture = None

    def close_capture(reason):
        nonlocal active_capture
        if active_capture is not None:
            store.end_capture(active_capture, datetime.now(timezone.utc), reason)
            logging.info("Capture %s closed: %s", active_capture, reason)
            active_capture = None

    def connected(client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            logging.error("MQTT connection rejected: %s", reason_code)
        else:
            client.subscribe("evcharger/+/telemetry", qos=1)

    def received(client, userdata, message):
        try:
            if not message.retain and message.qos < 1:
                close_capture("message_qos_below_one")
            store.receive(message.topic, message.payload, capture_id=None if message.retain else active_capture)
        except KeyboardInterrupt:
            close_capture("interrupted_message")
            raise
        except sqlite3.Error as exc:
            close_capture("storage_error")
            logging.error("Telemetry storage failed: %s", exc)
        except ValueError as exc:
            close_capture("rejected_message")
            logging.warning("Telemetry rejected on %s: %s", message.topic, exc)

    def subscribed(client, userdata, mid, reasons, properties):
        nonlocal active_capture
        close_capture("resubscribed")
        if len(reasons) != 1 or reasons[0].value != 1:
            logging.warning("Capture not started: broker did not grant MQTT QoS 1 (%s)", reasons)
            return
        active_capture = store.begin_capture(datetime.now(timezone.utc))
        logging.info("Capture %s started after MQTT SUBACK at QoS 1", active_capture)

    def disconnected(client, userdata, flags, reason_code, properties):
        close_capture("disconnected")

    client.on_connect = connected
    client.on_subscribe = subscribed
    client.on_disconnect = disconnected
    client.on_message = received
    client.connect(args.host, args.port)
    previous_sigterm = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        close_capture("operator_stop")
    finally:
        try:
            close_capture("loop_exit")
            client.disconnect()
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    main()
