"""Read-only adapter for exported OCPP 1.6J frames."""
import argparse
import gzip
import hashlib
import io
import json
import math as _math
import math
import os
import re
import sys
import zlib
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from .iot_replay import (
    MAX_POLICY_BYTES, MAX_UPLOAD_BYTES, PartialMeterSample, ReplayPolicy, Sample,
    parse_energy_wh, parse_policy, replay,
)
from .iot_triage import build_triage

MEDIA_TYPE = "application/vnd.agent-office.ocpp16+ndjson"
ENERGY = "Energy.Active.Import.Register"
VOLTAGE = "Voltage"
CURRENT = "Current.Import"
MEASURANDS = {ENERGY, VOLTAGE, CURRENT}
STATUS_MAP = {
    "Available": "idle", "Charging": "charging", "Faulted": "faulted",
    "Preparing": "unknown", "SuspendedEVSE": "unknown", "SuspendedEV": "unknown",
    "Finishing": "unknown", "Reserved": "unknown", "Unavailable": "unknown",
}
SUPPORTED_CALLS = {"MeterValues", "StatusNotification", "StartTransaction", "StopTransaction"}


def optional_measurement(values, measurand, unit):
    reading = values.get(measurand)
    if reading is None:
        return None
    if reading.get("unit") != unit:
        raise ValueError(f"{measurand} phải dùng đơn vị {unit}")
    return float(reading["value"])


# ---------------------------------------------------------------------------
# AI predictive maintenance scoring
# ---------------------------------------------------------------------------

#: Weight table for each anomaly kind when computing the raw risk score.
_ANOMALY_WEIGHT = {
    "implausible_charge_rate":  12,
    "voltage_out_of_range":     10,
    "current_out_of_range":     18,
    "statistical_energy_spike":  6,
    "energy_regression":         8,
}
#: Additional points added per fault notification on the connector.
_FAULT_WEIGHT = 20
#: Maximum raw score before clamping to [0, 100].
_RAW_SCORE_CAP = 200
#: Thresholds that map a clamped score to a risk level and recommended action.
_RISK_LEVELS = [
    (75, "critical",  "Ngừng hoạt động và kiểm tra ngay",
     "Trạm sạc này có nguy cơ cao. Cần dừng ngay và kiểm tra kỹ thuật."),
    (45, "high",      "Lên lịch bảo trì trong vòng 24 giờ",
     "Phát hiện nhiều dấu hiệu bất thường. Nên kiểm tra trong 24 giờ tới."),
    (20, "medium",    "Theo dõi sát trong 7 ngày tới",
     "Có một số bất thường nhỏ. Tiếp tục theo dõi và lên lịch bảo trì định kỳ."),
    ( 0, "low",       "Không cần hành động ngay",
     "Trạm sạc hoạt động bình thường. Duy trì lịch bảo trì định kỳ."),
]


def _score_to_level(score):
    """Map *score* in [0, 100] to (level, action_short, action_detail)."""
    for threshold, level, action, detail in _RISK_LEVELS:
        if score >= threshold:
            return level, action, detail
    return _RISK_LEVELS[-1][1], _RISK_LEVELS[-1][2], _RISK_LEVELS[-1][3]


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def predict_maintenance_risk(anomalies_report, faults, samples, lines):
    """Produce a per-connector predictive maintenance risk assessment.

    Parameters
    ----------
    anomalies_report : dict
        The ``"ocpp_anomalies"`` sub-report produced by :func:`analyze_anomalies`.
    faults : list[dict]
        The ``"ocpp_fault_notifications"`` list from :func:`replay_ocpp_content`.
    samples : list[PartialMeterSample]
        Ordered meter samples (after normalization).
    lines : list[int]
        Source line numbers corresponding to *samples*.

    Returns
    -------
    list[dict]
        One entry per (charger_id, connector) pair, sorted by risk score
        descending then by charger_id / connector ascending::

            {
                "charger_id": str,
                "connector": int,
                "risk_score": int,          # 0–100
                "risk_level": str,          # "low" | "medium" | "high" | "critical"
                "action": str,              # short recommended action (Vietnamese)
                "detail": str,             # longer explanation (Vietnamese)
                "fault_count": int,
                "anomaly_count": int,
                "anomaly_breakdown": dict,  # kind -> count
            }
    """
    # --- accumulate per-connector fault counts ---
    fault_counts = {}  # (charger_id, connector) -> int
    for fault in faults:
        key = (fault["charger_id"], fault["connector"])
        fault_counts[key] = fault_counts.get(key, 0) + 1

    # --- accumulate per-connector anomaly counts by kind ---
    anomaly_counts = {}  # key -> {kind: count}
    for anomaly in anomalies_report.get("anomalies", []):
        key = (anomaly["charger_id"], anomaly["connector"])
        breakdown = anomaly_counts.setdefault(key, {})
        breakdown[anomaly["kind"]] = breakdown.get(anomaly["kind"], 0) + 1

    # --- union of all connectors seen in either dataset ---
    all_keys = set(fault_counts) | set(anomaly_counts)
    # Also include connectors that appear in samples but have no issues (score 0).
    for sample in samples:
        all_keys.add((sample.charger_id, sample.connector))

    rows = []
    for key in all_keys:
        charger_id, connector = key
        n_faults = fault_counts.get(key, 0)
        breakdown = anomaly_counts.get(key, {})
        n_anomalies = sum(breakdown.values())

        raw = n_faults * _FAULT_WEIGHT + sum(
            cnt * _ANOMALY_WEIGHT.get(kind, 5)
            for kind, cnt in breakdown.items()
        )
        score = int(_clamp(raw * 100 / _RAW_SCORE_CAP, 0, 100))
        level, action, detail = _score_to_level(score)
        rows.append({
            "charger_id": charger_id,
            "connector": connector,
            "risk_score": score,
            "risk_level": level,
            "action": action,
            "detail": detail,
            "fault_count": n_faults,
            "anomaly_count": n_anomalies,
            "anomaly_breakdown": dict(sorted(breakdown.items())),
        })

    rows.sort(key=lambda r: (-r["risk_score"], r["charger_id"], r["connector"]))
    return rows


# ---------------------------------------------------------------------------
# AI anomaly detection
# ---------------------------------------------------------------------------
_CHARGE_RATE_MAX_W = 350_000   # 350 kW – upper physical limit for DC fast-charge
_CHARGE_RATE_MIN_W = -500      # small negative allowed for calibration drift
_VOLTAGE_LOW_V = 170.0         # below this is a sag worth flagging
_VOLTAGE_HIGH_V = 270.0        # above this is a surge worth flagging
_CURRENT_HIGH_A = 500.0        # implausible current for a single connector
_ZSCORE_THRESHOLD = 3.5        # flag if |z-score| exceeds this for energy delta
_MIN_SAMPLES_FOR_STATS = 4     # need at least this many intervals for z-score


def _mean_std(values):
    """Return (mean, population std-dev) for a non-empty sequence of floats."""
    n = len(values)
    mu = sum(values) / n
    variance = sum((v - mu) ** 2 for v in values) / n
    return mu, math.sqrt(variance)


def analyze_anomalies(samples, lines, transactions, policy=None):
    """Detect statistical and physical anomalies across all recorded samples.

    Returns a dict:
        {
            "anomaly_count": int,
            "anomalies": [
                {
                    "kind": str,          # anomaly category
                    "severity": str,      # "warning" | "critical"
                    "charger_id": str,
                    "connector": int,
                    "input_line": int,
                    "timestamp": str,
                    "detail": dict,       # kind-specific numeric evidence
                    "message": str,       # human-readable description
                }
            ]
        }

    Categories
    ----------
    implausible_charge_rate   – energy delta between consecutive samples implies
                                a charge rate outside the physical range.
    voltage_out_of_range      – reported voltage is below 170 V or above 270 V.
    current_out_of_range      – reported current exceeds 500 A.
    statistical_energy_spike  – energy delta is an outlier (|z| > 3.5) among all
                                intervals for the same connector.
    energy_regression         – energy counter decreased (excluding NaN gaps).
    """
    anomalies = []
    policy = policy or ReplayPolicy()
    overrides = {(item.charger_id, item.connector): item for item in policy.connectors}

    # Group consecutive samples by connector
    by_connector = {}
    for sample, line in zip(samples, lines):
        key = (sample.charger_id, sample.connector)
        by_connector.setdefault(key, []).append((sample, line))

    for (charger_id, connector), pairs in sorted(by_connector.items()):
        configured_limits = policy.electrical_limits_for(overrides.get((charger_id, connector), policy.defaults))
        # --- built-in fallback for runs without site-specific electrical limits ---
        for sample, line in pairs:
            ts = sample.timestamp.isoformat()
            if configured_limits is None and sample.voltage_v is not None:
                v = sample.voltage_v
                if v < _VOLTAGE_LOW_V or v > _VOLTAGE_HIGH_V:
                    severity = "critical" if v < 100 or v > 300 else "warning"
                    anomalies.append({
                        "kind": "voltage_out_of_range",
                        "severity": severity,
                        "charger_id": charger_id,
                        "connector": connector,
                        "input_line": line,
                        "timestamp": ts,
                        "detail": {"voltage_v": v,
                                   "low_threshold_v": _VOLTAGE_LOW_V,
                                   "high_threshold_v": _VOLTAGE_HIGH_V},
                        "message": (
                            f"Điện áp {v:.1f} V ngoài dải [{_VOLTAGE_LOW_V}, "
                            f"{_VOLTAGE_HIGH_V}] V tại {charger_id}:{connector}"
                        ),
                    })
            if configured_limits is None and sample.current_a is not None and sample.current_a > _CURRENT_HIGH_A:
                anomalies.append({
                    "kind": "current_out_of_range",
                    "severity": "critical",
                    "charger_id": charger_id,
                    "connector": connector,
                    "input_line": line,
                    "timestamp": ts,
                    "detail": {"current_a": sample.current_a,
                               "threshold_a": _CURRENT_HIGH_A},
                    "message": (
                        f"Dòng điện {sample.current_a:.1f} A vượt ngưỡng "
                        f"{_CURRENT_HIGH_A} A tại {charger_id}:{connector}"
                    ),
                })

        # --- inter-sample checks (charge rate, regression, statistical spike) ---
        energy_deltas = []   # (wh_delta, seconds, sample_b, line_b)
        for (sa, la), (sb, lb) in zip(pairs, pairs[1:]):
            if sa.energy_wh is None or sb.energy_wh is None:
                continue
            delta_wh = sb.energy_wh - sa.energy_wh
            dt = (sb.timestamp - sa.timestamp).total_seconds()
            ts_b = sb.timestamp.isoformat()

            if delta_wh < 0:
                anomalies.append({
                    "kind": "energy_regression",
                    "severity": "warning",
                    "charger_id": charger_id,
                    "connector": connector,
                    "input_line": lb,
                    "timestamp": ts_b,
                    "detail": {"prev_energy_wh": sa.energy_wh,
                               "curr_energy_wh": sb.energy_wh,
                               "delta_wh": delta_wh},
                    "message": (
                        f"Chỉ số điện năng giảm {delta_wh:.1f} Wh "
                        f"tại {charger_id}:{connector} (dòng {lb})"
                    ),
                })

            if dt > 0:
                rate_w = delta_wh / dt * 3600
                if rate_w < _CHARGE_RATE_MIN_W or rate_w > _CHARGE_RATE_MAX_W:
                    severity = "critical" if rate_w > _CHARGE_RATE_MAX_W * 1.5 else "warning"
                    anomalies.append({
                        "kind": "implausible_charge_rate",
                        "severity": severity,
                        "charger_id": charger_id,
                        "connector": connector,
                        "input_line": lb,
                        "timestamp": ts_b,
                        "detail": {"rate_w": round(rate_w, 2),
                                   "delta_wh": delta_wh,
                                   "interval_seconds": dt,
                                   "max_rate_w": _CHARGE_RATE_MAX_W,
                                   "min_rate_w": _CHARGE_RATE_MIN_W},
                        "message": (
                            f"Tốc độ sạc {rate_w:.0f} W ngoài phạm vi vật lý "
                            f"[{_CHARGE_RATE_MIN_W}, {_CHARGE_RATE_MAX_W}] W "
                            f"tại {charger_id}:{connector}"
                        ),
                    })
                energy_deltas.append((delta_wh, dt, sb, lb))

        # Statistical z-score spike detection across all intervals for connector
        if len(energy_deltas) >= _MIN_SAMPLES_FOR_STATS:
            rates = [dw / dt * 3600 for dw, dt, _, _ in energy_deltas]
            mu, sigma = _mean_std(rates)
            if sigma > 0:
                for (dw, dt, sb, lb), rate in zip(energy_deltas, rates):
                    z = (rate - mu) / sigma
                    if abs(z) > _ZSCORE_THRESHOLD:
                        anomalies.append({
                            "kind": "statistical_energy_spike",
                            "severity": "warning",
                            "charger_id": charger_id,
                            "connector": connector,
                            "input_line": lb,
                            "timestamp": sb.timestamp.isoformat(),
                            "detail": {"rate_w": round(rate, 2),
                                       "mean_rate_w": round(mu, 2),
                                       "std_rate_w": round(sigma, 2),
                                       "z_score": round(z, 3),
                                       "threshold": _ZSCORE_THRESHOLD},
                            "message": (
                                f"Tốc độ sạc {rate:.0f} W bất thường "
                                f"(z={z:.2f}) so với trung bình "
                                f"{mu:.0f} W ± {sigma:.0f} W tại "
                                f"{charger_id}:{connector}"
                            ),
                        })

    anomalies.sort(key=lambda a: (a["input_line"], a["kind"]))
    return {"anomaly_count": len(anomalies), "anomalies": anomalies}


def normalize_meter_value(meter, station, connector):
    values = {}
    for reading in meter["sampledValue"]:
        measurand = reading.get("measurand", ENERGY)
        if measurand not in MEASURANDS or "phase" in reading or reading.get("location", "Outlet") != "Outlet":
            continue
        if reading.get("format", "Raw") != "Raw" or measurand in values:
            raise ValueError("Số đo Outlet phải là Raw và duy nhất cho mỗi đại lượng")
        values[measurand] = reading

    if not values:
        raise ValueError("Thiếu số đo Outlet không phân pha được hỗ trợ")
    if any(not isinstance(reading["value"], str) for reading in values.values()):
        raise ValueError("Giá trị SampledValue phải là chuỗi")
    energy_wh = None
    if ENERGY in values:
        energy = values[ENERGY]
        unit = energy.get("unit", "Wh")
        if unit not in ("Wh", "kWh"):
            raise ValueError("Chỉ số điện năng phải dùng Wh hoặc kWh")
        energy_wh = parse_energy_wh(energy["value"], unit)
    return PartialMeterSample.model_validate({
        "charger_id": station, "connector": connector, "timestamp": meter["timestamp"],
        "status": "unknown", "energy_wh": energy_wh,
        "voltage_v": optional_measurement(values, VOLTAGE, "V"),
        "current_a": optional_measurement(values, CURRENT, "A"),
    })


def replay_ocpp_content(content, policy=None, *, source_first_lines=()):
    policy = policy or ReplayPolicy()
    meter_records = []
    statuses = defaultdict(dict)
    untimed_statuses = defaultdict(list)
    faults = []
    status_count = 0
    transaction_frames = []
    skipped = Counter()
    other_call_ids = set()
    source = io.BytesIO(content)
    for line_no, raw in enumerate(source, 1):
        if len(raw) > 16384:
            raise ValueError(f"Dòng {line_no}: khung OCPP vượt 16 KiB")
        try:
            envelope = json.loads(raw)
            frame = envelope["frame"]
            station = envelope["charger_id"]
            if not isinstance(station, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", station):
                raise ValueError("Mã trạm không hợp lệ")
            if (not isinstance(frame, list) or len(frame) < 2 or type(frame[0]) is not int
                    or not isinstance(frame[1], str) or not frame[1]):
                raise ValueError("Cấu trúc khung OCPP không hợp lệ")
            kind, uid = frame[:2]
            if kind == 3 and len(frame) == 3 and isinstance(frame[2], dict):
                if "transactionId" in frame[2]:
                    append_transaction(transaction_frames, station, "response", frame, line_no)
                else:
                    skipped["CALLRESULT"] += 1
                continue
            if (kind == 4 and len(frame) == 5 and isinstance(frame[2], str)
                    and isinstance(frame[3], str) and isinstance(frame[4], dict)):
                skipped["CALLERROR"] += 1
                continue
            if (kind != 2 or len(frame) != 4 or not isinstance(frame[2], str)
                    or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,63}", frame[2]) or not isinstance(frame[3], dict)):
                raise ValueError("Cấu trúc khung OCPP không hợp lệ")
            action, payload = frame[2:]
            if action != "StartTransaction":
                other_call_ids.add((station, uid))
            if action not in SUPPORTED_CALLS:
                skipped[action] += 1
                continue
            if action in ("StartTransaction", "StopTransaction"):
                append_transaction(transaction_frames, station, action, frame, line_no)
                continue
            connector = payload["connectorId"]
            if action == "StatusNotification":
                if type(connector) is not int or not 0 <= connector <= 255:
                    raise ValueError("Mã đầu sạc không hợp lệ")
                raw_timestamp = payload.get("timestamp")
                stamp = (Sample.require_timestamp_with_offset(raw_timestamp)
                         if raw_timestamp is not None else None)
                status = payload["status"]
                if status not in STATUS_MAP:
                    raise ValueError("Mã trạng thái OCPP 1.6J không hợp lệ")
                error_code = payload.get("errorCode")
                if error_code is not None and not isinstance(error_code, str):
                    raise ValueError("errorCode phải là chuỗi")
                status_count += 1
                if status == "Faulted":
                    faults.append({
                        "charger_id": station, "connector": connector,
                        "timestamp": stamp.isoformat() if stamp else None,
                        "input_line": line_no, "error_code": error_code,
                    })
                if stamp is None:
                    untimed_statuses[station, connector].append(line_no)
                if connector == 0 or stamp is None:
                    continue
                bucket = statuses[station, connector].setdefault(stamp, {})
                bucket.setdefault(status, line_no)
                continue
            meter_values = payload["meterValue"]
            if not isinstance(meter_values, list) or not meter_values:
                raise ValueError("meterValue phải là danh sách có dữ liệu")
            tx_id = payload.get("transactionId")
            if "transactionId" in payload and type(tx_id) is not int:
                raise ValueError("transactionId của MeterValues phải là số nguyên")
            for meter in meter_values:
                sample = normalize_meter_value(meter, station, connector)
                meter_records.append((line_no, sample, tx_id))
        except (KeyError, TypeError, AttributeError, RecursionError) as exc:
            raise ValueError(f"Dòng {line_no}: cấu trúc bản ghi OCPP không hợp lệ") from exc
        except ValueError as exc:
            reason = str(exc).splitlines()[0]
            raise ValueError(f"Dòng {line_no}: {reason}") from exc

    records, normalization = normalize_meter_order(meter_records)
    samples = [sample for _, sample, _ in records]
    lines = [line for line, _, _ in records]
    # Anomaly detection and predictive maintenance scoring run before status
    # enrichment so status is still "unknown"; physical and statistical checks
    # do not depend on resolved status.
    anomalies = analyze_anomalies(samples, lines, [], policy)
    transaction_samples = defaultdict(list)
    latest_samples = {}
    for line, sample, tx_id in records:
        latest_samples[sample.charger_id, sample.connector] = (line, sample)
        if tx_id is not None:
            transaction_samples[sample.charger_id, tx_id].append((line, sample))
    joined, breaks, status_coverage = match_statuses(samples, lines, statuses, untimed_statuses, policy)
    status_evidence = {(row["input_line"], row["timestamp"]): row for row in joined}
    latest_meter_samples = []
    connector_snapshots = []
    for (station, connector), (line, sample) in sorted(latest_samples.items()):
        timestamp = sample.timestamp.isoformat()
        identity = {"charger_id": station, "connector": connector, "input_line": line, "timestamp": timestamp}
        latest_meter_samples.append(identity)
        connector_snapshots.append({
            **identity, "energy_wh": sample.energy_wh, "voltage_v": sample.voltage_v,
            "current_a": sample.current_a, "status_at_sample": sample.status,
            "status_evidence": status_evidence.get((line, timestamp)),
        })
    transaction_duplicates = []
    if source_first_lines:
        transaction_frames, transaction_duplicates = deduplicate_cross_export_transactions(
            transaction_frames, source_first_lines
        )
    transactions = reconcile_transactions(transaction_frames, other_call_ids)
    starts = {(station, uid) for kind, station, uid, _ in transaction_frames if kind == "StartTransaction"}
    for kind, station, uid, _ in transaction_frames:
        if kind == "response" and (station, uid) not in starts:
            skipped["CALLRESULT"] += 1
    return {
        **replay(samples, policy=policy, input_format="ocpp16", source_lines=lines,
                 charging_breaks=breaks, allow_empty=bool(status_count or transactions or skipped)),
        "input_sha256": hashlib.sha256(content).hexdigest(),
        "ocpp_latest_meter_samples": latest_meter_samples,
        "ocpp_connector_snapshots": connector_snapshots,
        "ocpp_latest_connector_statuses": latest_connector_statuses(statuses, untimed_statuses),
        "ocpp_status_matches": joined,
        "ocpp_status_notifications": status_count,
        "ocpp_status_coverage": status_coverage,
        "ocpp_status_max_age_seconds": policy.ocpp_status_max_age_seconds,
        "ocpp_untimed_status_notifications": [
            {"charger_id": station, "connector": port, "source_lines": untimed_statuses[station, port]}
            for station, port in sorted(untimed_statuses)
        ],
        "ocpp_fault_notifications": faults,
        "ocpp_transactions": transactions,
        "ocpp_cross_export_transaction_duplicates": transaction_duplicates,
        "ocpp_transaction_meter_checks": check_transaction_meters(transactions, transaction_samples),
        "ocpp_skipped_frames": dict(sorted(skipped.items())),
        "ocpp_meter_normalization": normalization,
        "ocpp_anomalies": anomalies,
        "ocpp_maintenance_risk": predict_maintenance_risk(anomalies, faults, samples, lines),
    }


def normalize_meter_order(records):
    seen = {}
    latest = {}
    unique = []
    duplicates = []
    merged = []
    out_of_order = []
    for line, sample, tx_id in records:
        connector = sample.charger_id, sample.connector
        key = (*connector, sample.timestamp)
        if key in seen:
            index = seen[key]
            first_line, original, original_tx_id = unique[index]
            additions = {}
            conflict = original_tx_id != tx_id
            for field in ("energy_wh", "voltage_v", "current_a"):
                prior, incoming = getattr(original, field), getattr(sample, field)
                if prior is None and incoming is not None:
                    additions[field] = incoming
                elif prior is not None and incoming is not None and prior != incoming:
                    conflict = True
            if conflict:
                raise ValueError(f"Dòng {line}: mẫu trùng thời điểm mâu thuẫn với nhóm từ dòng {first_line}")
            evidence = {"input_line": line, "kept_line": first_line, "timestamp": sample.timestamp.isoformat()}
            if additions:
                unique[index] = (first_line, original.model_copy(update=additions), tx_id)
                merged.append({**evidence, "added_fields": list(additions)})
            else:
                duplicates.append(evidence)
            continue
        if connector in latest and sample.timestamp < latest[connector]:
            out_of_order.append({"input_line": line, "timestamp": sample.timestamp.isoformat()})
        else:
            latest[connector] = sample.timestamp
        item = (line, sample, tx_id)
        seen[key] = len(unique)
        unique.append(item)
    if out_of_order:
        unique.sort(key=lambda item: item[1].timestamp)
    return unique, {
        "input_samples": len(records), "duplicate_samples": duplicates,
        "merged_samples": merged,
        "out_of_order_samples": out_of_order,
    }


def check_transaction_meters(transactions, tagged):
    matched = {(row["charger_id"], row["transaction_id"]): row
               for row in transactions if row["result"] == "matched"}
    checks = []
    for station, tx_id in sorted(matched.keys() | tagged.keys()):
        key = station, tx_id
        transaction = matched.get(key)
        records = tagged.get(key, [])
        issues = []
        consistent = 0
        missing_energy = sum(sample.energy_wh is None for _, sample in records)
        if transaction:
            start = Sample.require_timestamp_with_offset(transaction["start_at"])
            end = Sample.require_timestamp_with_offset(transaction["stop_at"])
            for line, sample in records:
                reasons = []
                if sample.connector != transaction["connector"]:
                    reasons.append("connector_mismatch")
                if not start <= sample.timestamp <= end:
                    reasons.append("outside_transaction_window")
                if sample.energy_wh is not None and not (
                    transaction["meter_start_wh"] <= sample.energy_wh <= transaction["meter_stop_wh"]
                ):
                    reasons.append("outside_meter_bounds")
                if not reasons:
                    consistent += sample.energy_wh is not None
                    continue
                issues.append({"input_line": line, "connector": sample.connector,
                               "timestamp": sample.timestamp.isoformat(),
                               "energy_wh": sample.energy_wh, "reasons": reasons})
        checks.append({
            "charger_id": station, "transaction_id": tx_id,
            "result": ("missing_matched_transaction" if transaction is None else
                       "missing_meter_samples" if not records else
                       "mismatch" if issues else
                       "missing_energy" if missing_energy else "within_bounds"),
            "tagged_samples": len(records), "consistent_samples": consistent,
            "missing_energy_samples": missing_energy,
            "meter_lines": sorted({line for line, _ in records}), "issues": issues,
        })
    return checks


def append_transaction(frames, station, kind, frame, line):
    payload = frame[-1]
    row = {"charger_id": station, "input_line": line}
    if kind != "response":
        stamp = Sample.require_timestamp_with_offset(payload["timestamp"])
        row["timestamp"] = stamp.isoformat()
        row["meter_wh"] = payload["meterStart" if kind == "StartTransaction" else "meterStop"]
        if type(row["meter_wh"]) is not int or row["meter_wh"] < 0:
            raise ValueError("Chỉ số đồng hồ giao dịch phải là số Wh nguyên không âm")
    if kind == "StartTransaction":
        port = payload["connectorId"]
        if type(port) is not int or not 1 <= port <= 255:
            raise ValueError("Đầu sạc giao dịch không hợp lệ")
        row["connector"] = port
    else:
        tx_id = payload["transactionId"]
        if type(tx_id) is not int:
            raise ValueError("transactionId phải là số nguyên")
        row["transaction_id"] = tx_id
    frames.append((kind, station, frame[1], row))


def deduplicate_cross_export_transactions(frames, source_first_lines):
    seen = {}
    kept = []
    duplicates = []
    earliest_start = {}  # (station, uid) -> earliest StartTransaction input_line
    kept_index = {}      # identity -> index of the canonical frame
    replacements = {}
    for frame in frames:
        kind, station, uid, row = frame
        line = row["input_line"]
        source = bisect_right(source_first_lines, line) - 1
        identity = kind, station, uid, tuple(sorted((k, v) for k, v in row.items() if k != "input_line"))
        if kind == "StartTransaction":
            key = station, uid
            if key not in earliest_start or line < earliest_start[key]:
                earliest_start[key] = line
        prior = seen.get(identity)
        if prior is not None and prior[1] != source:
            replace = False
            if kind == "response":
                start_line = earliest_start.get((station, uid))
                if start_line is not None and prior[0] < start_line < line:
                    replace = True
            if replace:
                kept[kept_index[identity]] = frame
                replacements[prior[0]] = line
                duplicates.append({"input_line": prior[0], "kept_line": line, "kind": kind, "charger_id": station})
                seen[identity] = line, source
            else:
                duplicates.append({"input_line": line, "kept_line": prior[0], "kind": kind, "charger_id": station})
                seen[identity] = prior[0], source
            continue
        if prior is None:
            kept_index[identity] = len(kept)
            seen[identity] = line, source
        kept.append(frame)
    if replacements:
        kept.sort(key=lambda frame: frame[3]["input_line"])
        for duplicate in duplicates:
            line = duplicate["kept_line"]
            duplicate["kept_line"] = replacements.get(line, line)
    return kept, duplicates


def reconcile_transactions(frames, other_call_ids):
    replies = defaultdict(list)
    starts = defaultdict(list)
    stops = defaultdict(list)
    rows = []
    for kind, station, uid, row in frames:
        table = {"response": replies, "StartTransaction": starts, "StopTransaction": stops}[kind]
        key = row["transaction_id"] if kind == "StopTransaction" else uid
        table[station, key].append(row)

    assigned = defaultdict(list)
    for key, requests in starts.items():
        responses = replies.get(key, [])
        if (key not in other_call_ids and len(requests) == len(responses) == 1
                and responses[0]["input_line"] > requests[0]["input_line"]):
            response = responses[0]
            assigned[key[0], response["transaction_id"]].append((requests[0], response))
        else:
            issue = ("ambiguous_start" if key in other_call_ids or len(requests) > 1 or responses
                     else "missing_start_response")
            rows.extend({**request, "result": issue} for request in requests)

    for station, tx_id in assigned.keys() | stops.keys():
        candidates = assigned.get((station, tx_id), [])
        ends = stops.get((station, tx_id), [])
        row = {"charger_id": station, "transaction_id": tx_id,
               "start_lines": [start["input_line"] for start, _ in candidates],
               "response_lines": [response["input_line"] for _, response in candidates],
               "stop_lines": [end["input_line"] for end in ends]}
        if len(candidates) > 1 or len(ends) > 1:
            row["result"] = "ambiguous_transaction"
        elif not candidates or not ends:
            row["result"] = "missing_start" if not candidates else "missing_stop"
        else:
            start, _ = candidates[0]
            end = ends[0]
            seconds = (Sample.require_timestamp_with_offset(end["timestamp"])
                       - Sample.require_timestamp_with_offset(start["timestamp"])).total_seconds()
            delta = end["meter_wh"] - start["meter_wh"]
            result = "matched" if seconds >= 0 and delta >= 0 else "inconsistent"
            row.update(result=result, connector=start["connector"],
                       start_at=start["timestamp"], stop_at=end["timestamp"],
                       meter_start_wh=start["meter_wh"], meter_stop_wh=end["meter_wh"],
                       delta_wh=delta if result == "matched" else None)
        rows.append(row)
    return sorted(rows, key=lambda row: (row["charger_id"], row.get("transaction_id", 0),
                                        row.get("input_line", 0)))


def latest_connector_statuses(statuses, untimed):
    rows = []
    for station, port in sorted(statuses.keys() | untimed.keys()):
        if port == 0:
            continue
        events = statuses.get((station, port), {})
        stamp = max(events, default=None)
        candidates = events.get(stamp, {})
        untimed_lines = untimed.get((station, port), [])
        resolved = len(candidates) == 1 and not untimed_lines
        rows.append({
            "charger_id": station, "connector": port,
            "latest_timed_timestamp": stamp.isoformat() if stamp is not None else None,
            "latest_timed_candidates": [
                {"ocpp_status": status, "input_line": line} for status, line in sorted(candidates.items())
            ],
            "untimed_source_lines": untimed_lines,
            "resolved_ocpp_status": next(iter(candidates)) if resolved else None,
        })
    return rows


def match_statuses(samples, lines, statuses, untimed_statuses, policy):
    limits = {(item.charger_id, item.connector): item.max_gap_seconds for item in policy.connectors}
    timeline = {key: sorted(events) for key, events in statuses.items()}
    interruption = {key: [stamp for stamp in stamps if set(statuses[key][stamp]) != {"Charging"}]
                    for key, stamps in timeline.items()}
    previous = {}
    matches = []
    breaks = set()
    coverage = Counter()
    for number, (sample, line) in enumerate(zip(samples, lines, strict=True), 1):
        key = sample.charger_id, sample.connector
        if key in untimed_statuses:
            coverage["untimed_notification"] += 1
            continue
        cuts = interruption.get(key, ())
        if key in previous and bisect_right(cuts, previous[key]) < bisect_right(cuts, sample.timestamp):
            breaks.add(number)
        previous[key] = sample.timestamp
        stamps = timeline.get(key, ())
        index = bisect_right(stamps, sample.timestamp) - 1
        if index < 0:
            coverage["no_prior_notification"] += 1
            continue
        stamp = stamps[index]
        seconds = (sample.timestamp - stamp).total_seconds()
        limit = policy.ocpp_status_max_age_seconds or limits.get(key, policy.defaults.max_gap_seconds)
        events = statuses[key][stamp]
        if seconds > limit:
            coverage["stale_notification"] += 1
            continue
        if len(events) != 1:
            coverage["conflicting_notifications"] += 1
            continue
        raw_status, event_line = next(iter(events.items()))
        sample.status = STATUS_MAP[raw_status]
        coverage["matched_notification"] += 1
        matches.append({
            "input_line": line, "timestamp": sample.timestamp.isoformat(),
            "status_line": event_line, "event_timestamp": stamp.isoformat(),
            "ocpp_status": raw_status, "status": sample.status,
            "age_seconds": seconds, "max_age_seconds": limit,
        })
    return matches, breaks, dict(sorted(coverage.items()))



def publish_report(destination, payload):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def connector_arg(value):
    match = re.fullmatch(r"([A-Za-z0-9_-]{1,48}):([1-9][0-9]{0,2})", value)
    if not match or int(match[2]) > 255:
        raise argparse.ArgumentTypeError("Dùng MÃ_TRẠM:SỐ_ĐẦU_SẠC (1–255)")
    return match[1], int(match[2])


def check_freshness(report, now, limit, expected=()):
    rows = []
    for sample in report["ocpp_latest_meter_samples"]:
        age = (now - datetime.fromisoformat(sample["timestamp"])).total_seconds()
        status = "future_timestamp" if age < 0 else "stale" if age > limit else "fresh"
        rows.append({**sample, "age_seconds": age, "status": status, "fresh": status == "fresh"})
    observed = {(row["charger_id"], row["connector"]) for row in rows}
    missing = sorted(set(expected) - observed)
    return {
        "missing_connectors": [{"charger_id": station, "connector": port} for station, port in missing],
        "checked_at": now.isoformat(), "max_age_seconds": limit,
        "connectors": rows, "passed": bool(rows) and not missing and all(row["fresh"] for row in rows),
    }


def read_export(stream, *, compressed):
    limit = 2 * MAX_UPLOAD_BYTES if compressed else MAX_UPLOAD_BYTES
    content = stream.read(limit + 1)
    if len(content) > limit:
        raise ValueError("Tệp gzip vượt quá 2 MiB" if compressed else "Tệp dữ liệu vượt quá 1 MiB")
    if compressed:
        with gzip.GzipFile(fileobj=io.BytesIO(content)) as archive:
            content = archive.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise ValueError("Nội dung giải nén vượt quá 1 MiB")
    return content


def read_exports(paths, *, force_gzip):
    combined = bytearray()
    sources = []
    next_line = 1
    for path in paths:
        with path.open("rb") as stream:
            content = read_export(stream, compressed=force_gzip or path.suffix.lower() == ".gz")
        if not content:
            raise ValueError(f"Tệp OCPP rỗng: {path}")
        separator = bool(combined and combined[-1] != 10)
        if len(combined) + separator + len(content) > MAX_UPLOAD_BYTES:
            raise ValueError("Tổng nội dung OCPP vượt quá 1 MiB")
        if separator:
            combined.extend(b"\n")
        combined.extend(content)
        lines = content.count(b"\n") + (not content.endswith(b"\n"))
        sources.append({
            "path": str(path), "sha256": hashlib.sha256(content).hexdigest(),
            "first_line": next_line, "last_line": next_line + lines - 1,
        })
        next_line += lines
    return combined, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="+", metavar="INPUT", help="OCPP exports in order, or - to read stdin")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--gzip", action="store_true", help="Read gzip input, including from stdin")
    parser.add_argument("--expect-sha256", metavar="HEX", help="Require the source digest supplied by the exporter")
    parser.add_argument("--output", type=Path, help="Replace the report after successful replay")
    parser.add_argument("--max-age-seconds", type=int, help="Require recent MeterValues for every observed port")
    parser.add_argument("--expect-connector", type=connector_arg, action="append", default=[],
                        metavar="STATION:PORT", help="Require this connector in the export (repeatable)")
    parser.add_argument("--as-of", metavar="TIMESTAMP",
                        help="Reference timestamp (ISO 8601 with explicit timezone) for freshness checks; requires --max-age-seconds")
    args = parser.parse_args()
    expected_sha = args.expect_sha256.lower() if args.expect_sha256 is not None else None
    if expected_sha is not None and not re.fullmatch(r"[a-f0-9]{64}", expected_sha):
        parser.error("--expect-sha256 cần đúng 64 ký tự hex")
    if args.expect_connector and args.max_age_seconds is None:
        parser.error("--expect-connector cần đi cùng --max-age-seconds")
    if args.max_age_seconds is not None and args.max_age_seconds <= 0:
        parser.error("--max-age-seconds cần là số nguyên dương")
    if args.as_of is not None and args.max_age_seconds is None:
        parser.error("--as-of cần đi cùng --max-age-seconds")
    if args.as_of is not None:
        try:
            reference_time = Sample.require_timestamp_with_offset(args.as_of)
        except (ValueError, TypeError) as exc:
            parser.error(f"--as-of: {exc}")
    else:
        reference_time = None
    if "-" in args.input and args.input != ["-"]:
        parser.error("stdin chỉ dùng làm nguồn duy nhất")
    try:
        input_paths = [] if args.input == ["-"] else [Path(path) for path in args.input]
        policy = None
        policy_sha256 = None
        if args.output is not None and args.output.resolve() in {
            path.resolve() for path in (*input_paths, args.policy) if path is not None
        }:
            raise ValueError("Đường dẫn báo cáo phải khác tệp nguồn và cấu hình")
        if args.policy is not None:
            with args.policy.open("rb") as stream:
                raw_policy = stream.read(MAX_POLICY_BYTES + 1)
                policy = parse_policy(raw_policy)
                policy_sha256 = hashlib.sha256(raw_policy).hexdigest()
        sources = []
        if not input_paths:
            content = read_export(sys.stdin.buffer, compressed=args.gzip)
        elif len(input_paths) == 1:
            path = input_paths[0]
            with path.open("rb") as stream:
                content = read_export(stream, compressed=args.gzip or path.suffix.lower() == ".gz")
        else:
            content, sources = read_exports(input_paths, force_gzip=args.gzip)
        if expected_sha is not None:
            actual_sha = hashlib.sha256(content).hexdigest()
            if actual_sha != expected_sha:
                diagnostic = {"error": "input_sha256_mismatch", "expected_sha256": expected_sha,
                              "input_sha256": actual_sha}
                parser.exit(4, json.dumps(diagnostic) + "\n")
        report = replay_ocpp_content(content, policy, source_first_lines=[row["first_line"] for row in sources])
        if sources:
            report["input_sources"] = sources
        if expected_sha is not None:
            report["expected_input_sha256"] = expected_sha
        if args.max_age_seconds is not None:
            freshness = check_freshness(
                report, reference_time or datetime.now(timezone.utc), args.max_age_seconds, args.expect_connector
            )
            if not freshness["passed"]:
                diagnostic = {
                    "error": "meter_freshness_failed",
                    "input_sha256": report["input_sha256"],
                    "policy_sha256": policy_sha256,
                    "checked_at": freshness["checked_at"],
                    "max_age_seconds": freshness["max_age_seconds"],
                    "no_meter_samples": not freshness["connectors"],
                    "missing_connectors": freshness["missing_connectors"],
                    "failed_connectors": [row for row in freshness["connectors"] if not row["fresh"]],
                }
                if sources:
                    diagnostic["input_sources"] = sources
                parser.exit(3, json.dumps(diagnostic, ensure_ascii=False) + "\n")
            report["freshness"] = freshness
        report["triage"] = build_triage(report)
        if policy_sha256 is not None:
            report["policy_sha256"] = policy_sha256
        payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output is not None:
            publish_report(args.output, payload)
        else:
            print(payload, end="")
    except (OSError, ValueError, EOFError, zlib.error) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
