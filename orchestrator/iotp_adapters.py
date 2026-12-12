"""Protocol adapters behind one read-only interface.

  SimAdapter            in-memory digital twin state (tests, dry-runs)           read + write (sim only)
  MqttSubscribeAdapter  paho-mqtt: subscribe, collect one JSON payload            read only
  ModbusTcpReadAdapter  pymodbus if installed (read_holding_registers), decoding   read only
  HttpPollAdapter       httpx GET to an allowlisted host                          read only
  OpcUaAdapter          stub (asyncua not installed)                              NotImplemented

No real-device write path exists in this release: `write()` on every non-simulator adapter raises.
Physical commands must go through iotp_actuation.ActuationGateway (typed, interlocked, rate-limited,
dry-run on the twin, operator approval) and are executed ONLY against SimAdapter here.
"""
from __future__ import annotations

import json
import time
from urllib.parse import urlparse


class Adapter:
    protocol = "abstract"
    writable = False

    def read(self, fields: list[str] | None = None) -> dict:
        raise NotImplementedError

    def write(self, field: str, value) -> None:  # noqa: ARG002
        raise PermissionError(f"{self.protocol}: ghi thiết bị thật chưa được hỗ trợ; chỉ SimAdapter được ghi "
                              "(qua ActuationGateway sau khi người vận hành duyệt)")


class SimAdapter(Adapter):
    protocol = "sim"
    writable = True

    def __init__(self, state: dict | None = None):
        self.state = dict(state or {})
        self.writes: list[tuple[str, object, float]] = []

    def read(self, fields=None):
        return {k: v for k, v in self.state.items() if fields is None or k in fields}

    def write(self, field, value):
        self.state[field] = value
        self.writes.append((field, value, time.time()))


def decode_registers(raw: list[int], spec: dict) -> float:
    """Decode a holding-register value: spec {address, scale=1, signed=False, words=1 (big-endian)}."""
    words = int(spec.get("words", 1))
    val = 0
    for w in raw[:words]:
        val = (val << 16) | (int(w) & 0xFFFF)
    bits = 16 * words
    if spec.get("signed") and val >= 1 << (bits - 1):
        val -= 1 << bits
    return val * float(spec.get("scale", 1.0))


class ModbusTcpReadAdapter(Adapter):
    protocol = "modbus_tcp"

    def __init__(self, host: str, port: int = 502, unit: int = 1, registers: dict | None = None, client=None):
        self.host, self.port, self.unit, self.registers = host, port, unit, registers or {}
        self._client = client

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            from pymodbus.client import ModbusTcpClient  # type: ignore
        except ImportError as exc:  # honest: not installed in this venv
            raise RuntimeError("pymodbus chưa được cài; dùng SimAdapter hoặc cài pymodbus") from exc
        self._client = ModbusTcpClient(self.host, port=self.port)
        return self._client

    def read(self, fields=None):
        c = self._get_client()
        out = {}
        for name, spec in self.registers.items():
            if fields is not None and name not in fields:
                continue
            rr = c.read_holding_registers(int(spec["address"]), count=int(spec.get("words", 1)), slave=self.unit)
            if getattr(rr, "isError", lambda: False)():
                raise RuntimeError(f"Modbus lỗi khi đọc {name}@{spec['address']}")
            out[name] = decode_registers(list(rr.registers), spec)
        return out


class MqttSubscribeAdapter(Adapter):
    protocol = "mqtt"

    def __init__(self, host: str, topic: str, port: int = 1883, timeout_s: float = 10.0):
        self.host, self.topic, self.port, self.timeout_s = host, topic, port, timeout_s

    def read(self, fields=None):
        import paho.mqtt.subscribe as sub  # read-only helper: subscribes, never publishes
        msg = sub.simple(self.topic, hostname=self.host, port=self.port, qos=1, msg_count=1,
                         keepalive=int(max(5, self.timeout_s)))
        data = json.loads(msg.payload.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("payload MQTT không phải object JSON")
        return {k: v for k, v in data.items() if fields is None or k in fields}


class HttpPollAdapter(Adapter):
    protocol = "http"

    def __init__(self, url: str, allow_hosts: set[str] | None = None, timeout_s: float = 5.0):
        host = (urlparse(url).hostname or "").lower()
        if host not in (allow_hosts or {"localhost", "127.0.0.1"}):
            raise PermissionError(f"host {host!r} không nằm trong allowlist đọc HTTP")
        self.url, self.timeout_s = url, timeout_s

    def read(self, fields=None):
        import httpx
        r = httpx.get(self.url, timeout=self.timeout_s)
        r.raise_for_status()
        data = r.json()
        return {k: v for k, v in data.items() if fields is None or k in fields}


class OpcUaAdapter(Adapter):
    protocol = "opcua"

    def __init__(self, endpoint: str, nodes: dict | None = None):
        self.endpoint, self.nodes = endpoint, nodes or {}

    def read(self, fields=None):
        raise NotImplementedError("OPC UA: mới là stub (asyncua chưa cài, chưa có test với server thật)")


def make_adapter(binding: dict) -> Adapter:
    proto = binding.get("protocol")
    if proto == "sim":
        return SimAdapter(binding.get("state"))
    if proto == "modbus_tcp":
        return ModbusTcpReadAdapter(binding["host"], int(binding.get("port", 502)), int(binding.get("unit", 1)),
                                    binding.get("registers"))
    if proto == "mqtt":
        return MqttSubscribeAdapter(binding["host"], binding["topic"], int(binding.get("port", 1883)))
    if proto == "http":
        return HttpPollAdapter(binding["url"], set(binding.get("allow_hosts") or []) or None)
    if proto == "opcua":
        return OpcUaAdapter(binding["endpoint"], binding.get("nodes"))
    raise ValueError(f"protocol không hỗ trợ: {proto!r}")
