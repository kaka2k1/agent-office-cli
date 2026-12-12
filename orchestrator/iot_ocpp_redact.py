"""Produce a pseudonymized OCPP 1.6 replay file for local review."""
import argparse
import hashlib
import hmac
import json
import sys
from pathlib import Path

from .iot_ocpp import CURRENT, ENERGY, VOLTAGE, normalize_meter_value, replay_ocpp_content
from .iot_replay import MAX_POLICY_BYTES, MAX_UPLOAD_BYTES, ReplayPolicy, parse_policy

ERROR_CODES = {
    "ConnectorLockFailure", "EVCommunicationError", "GroundFailure", "HighTemperature",
    "InternalError", "LocalListConflict", "NoError", "OtherError", "OverCurrentFailure",
    "OverVoltage", "PowerMeterFailure", "PowerSwitchFailure", "ReaderFailure", "ResetFailure",
    "UnderVoltage", "WeakSignal",
}


def validate_key(key):
    if len(key) < 32:
        raise ValueError("Cần ít nhất 32 byte khóa bí mật")


def token(key, domain, *parts):
    data = json.dumps([domain, *parts], ensure_ascii=True, separators=(",", ":")).encode()
    return hmac.new(key, data, hashlib.sha256).hexdigest()


def station_alias(key, station):
    return "cp-" + token(key, "station", station)[:24]


def pseudonymize_policy(policy: ReplayPolicy, key) -> ReplayPolicy:
    validate_key(key)
    connectors = [
        item.model_copy(update={"charger_id": station_alias(key, item.charger_id)})
        for item in policy.connectors
    ]
    return policy.model_copy(update={"connectors": connectors})


def pseudonymize(content, key, policy: ReplayPolicy | None = None):
    validate_key(key)
    replay_ocpp_content(content, policy)

    def transaction(station, value):
        return int(token(key, "transaction", station, value)[:13], 16)

    def meter_value(meter, station, port):
        sample = normalize_meter_value(meter, station, port)
        readings = []
        for measurand, unit, value in (
            (ENERGY, "Wh", sample.energy_wh),
            (VOLTAGE, "V", sample.voltage_v), (CURRENT, "A", sample.current_a),
        ):
            if value is not None:
                readings.append({"measurand": measurand, "unit": unit, "value": str(value)})
        return {"timestamp": sample.timestamp.isoformat(), "sampledValue": readings}

    sanitized = []
    for raw in content.split(b"\n"):
        if not raw:
            continue
        envelope = json.loads(raw)
        station = envelope["charger_id"]
        kind, uid, *rest = envelope["frame"]
        alias = token(key, "message", station, uid)[:32]
        if kind == 3:
            payload = rest[0]
            retained = {"transactionId": transaction(station, payload["transactionId"])} if "transactionId" in payload else {}
            frame = [3, alias, retained]
        elif kind == 4:
            frame = [4, alias, "OtherError", "", {}]
        else:
            action, payload = rest
            retained = {}
            if action == "MeterValues":
                port = payload["connectorId"]
                retained = {"connectorId": port, "meterValue": [
                    meter_value(meter, station, port) for meter in payload["meterValue"]
                ]}
            elif action == "StatusNotification":
                retained = {name: payload[name] for name in ("connectorId", "status", "timestamp") if name in payload}
                if "errorCode" in payload:
                    code = payload["errorCode"]
                    retained["errorCode"] = code if code in ERROR_CODES else "OtherError"
            elif action == "StartTransaction":
                retained = {name: payload[name] for name in ("connectorId", "meterStart", "timestamp")}
            elif action == "StopTransaction":
                retained = {name: payload[name] for name in ("meterStop", "timestamp")}
            else:
                action = "UnsupportedCall"
            if action in ("MeterValues", "StopTransaction") and "transactionId" in payload:
                retained["transactionId"] = transaction(station, payload["transactionId"])
            frame = [2, alias, action, retained]
        row = {"charger_id": station_alias(key, station), "frame": frame}
        sanitized.append(json.dumps(row, ensure_ascii=True, separators=(",", ":")))
    output = ("\n".join(sanitized) + "\n").encode()
    if len(output) > MAX_UPLOAD_BYTES:
        raise ValueError("Bản xuất vượt giới hạn 1 MiB")
    replay_ocpp_content(output, pseudonymize_policy(policy, key) if policy else None)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--policy-in", type=Path)
    parser.add_argument("--policy-out", type=Path)
    args = parser.parse_args()
    if (args.policy_in is None) != (args.policy_out is None):
        parser.error("Cần truyền cả --policy-in và --policy-out")
    try:
        with args.input.open("rb") as stream:
            raw = stream.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise ValueError("Tệp đầu vào vượt giới hạn 1 MiB")
        with args.key_file.open("rb") as stream:
            key = stream.read(4097)
        if len(key) > 4096:
            raise ValueError("Tệp khóa vượt quá 4 KiB")
        policy = None
        if args.policy_in:
            with args.policy_in.open("rb") as stream:
                policy = parse_policy(stream.read(MAX_POLICY_BYTES + 1))
        output = pseudonymize(raw, key, policy)
        if policy:
            encoded = pseudonymize_policy(policy, key).model_dump_json(exclude_none=True)
            if len(encoded.encode()) > MAX_POLICY_BYTES:
                raise ValueError("Cấu hình bản xuất vượt quá 4 KiB")
            with args.policy_out.open("x", encoding="utf-8") as stream:
                stream.write(encoded)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    sys.stdout.buffer.write(output)


if __name__ == "__main__":
    main()
