"""Config generators (text artifacts only; nothing is flashed, deployed or sent anywhere):
ESPHome YAML, Node-RED flow JSON, Modbus register map CSV, alert-rule YAML (loadable by iotp_rules.load_rule)."""
from __future__ import annotations

import hashlib
import json
import re

import yaml

from . import modbus
from .registry import ToolResult, obj, tool
from .util import fnum, load_yaml_lenient, write_text


def _q(s: str) -> str:
    """YAML-safe double-quoted scalar."""
    return json.dumps(str(s), ensure_ascii=False)


@tool("generate_mqtt_read_acl",
      "Tạo tệp ACL Mosquitto chỉ đọc một topic MQTT chính xác, không dùng wildcard. "
      "Chỉ ghi tệp trong workspace, không thay đổi broker.",
      obj({
          "topic": {"type": "string", "minLength": 1, "maxLength": 128},
          "user": {"type": "string", "minLength": 1, "maxLength": 64,
                   "description": "Tên người dùng nếu cần giới hạn theo tài khoản"},
          "out_path": {"type": "string", "default": "mosquitto-read.acl"},
      }, ["topic"]), "write_workspace", "config")
def generate_mqtt_read_acl(ws, topic, user=None, out_path="mosquitto-read.acl"):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", topic):
        raise ValueError("topic phải là đường dẫn MQTT cụ thể không có wildcard hoặc khoảng trắng")
    if user is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", user):
        raise ValueError("user chỉ nhận chữ, số, dấu chấm, gạch ngang và gạch dưới")
    rules = f"user {user}\n" if user is not None else ""
    rules += f"topic read {topic}\n"
    artifact = write_text(ws, out_path, rules, ext={".acl"})
    return ToolResult(True, f"Đã ghi ACL chỉ đọc topic {topic} vào {artifact}.", [artifact],
                      {"access": "read", "topic": topic, "user": user})


# ============================================================================= ESPHome
BOARDS = {"esp32dev": ("esp32", "GPIO21", "GPIO22"), "esp32-s3-devkitc-1": ("esp32", "GPIO8", "GPIO9"),
          "esp32-c3-devkitm-1": ("esp32", "GPIO8", "GPIO9"), "nodemcuv2": ("esp8266", "GPIO4", "GPIO5"),
          "d1_mini": ("esp8266", "GPIO4", "GPIO5")}
_FLASH32 = {6, 7, 8, 9, 10, 11}
_INPUT_ONLY32 = {34, 35, 36, 39}
_STRAP32 = {0, 2, 5, 12, 15}
_ADC2_32 = {0, 2, 4, 12, 13, 14, 15, 25, 26, 27}
OUTPUT_KINDS = {"relay_switch"}


def _pin_num(pin: str) -> int:
    m = re.fullmatch(r"(?:GPIO|IO|D)?(\d+)", pin.strip().upper())
    if not m:
        raise ValueError(f"pin '{pin}' không đúng dạng GPIOn")
    return int(m.group(1))


def _check_pin(board: str, kind: str, pin: str, warns: list[str]) -> str:
    plat = BOARDS[board][0]
    n = _pin_num(pin)
    if plat == "esp32" and board == "esp32dev":
        if n in _FLASH32:
            raise ValueError(f"GPIO{n} dùng cho flash SPI của ESP32: không được dùng")
        if n > 39 or n in (20, 24, 28, 29, 30, 31):
            raise ValueError(f"GPIO{n} không tồn tại trên {board}")
        if n in _INPUT_ONLY32 and kind in OUTPUT_KINDS:
            raise ValueError(f"GPIO{n} chỉ là ngõ vào trên ESP32, không điều khiển được ngõ ra")
        if n in _STRAP32:
            warns.append(f"GPIO{n} là chân strapping (ảnh hưởng khi khởi động); tránh nếu có thể")
        if kind == "adc" and n in _ADC2_32:
            warns.append(f"GPIO{n} thuộc ADC2: không đọc được khi WiFi bật; dùng ADC1 (GPIO32–39)")
        if kind == "adc" and n not in {32, 33, 34, 35, 36, 39} | _ADC2_32:
            raise ValueError(f"GPIO{n} không có ADC")
    elif plat == "esp32":
        if 26 <= n <= 32 and board == "esp32-s3-devkitc-1":
            raise ValueError(f"GPIO{n} dùng cho flash/PSRAM trên ESP32-S3 (26–32): không được dùng")
        if n in (0, 3, 45, 46):
            warns.append(f"GPIO{n} là chân strapping trên {board}")
    else:   # esp8266
        if n in (6, 7, 8, 9, 10, 11):
            raise ValueError(f"GPIO{n} dùng cho flash của ESP8266")
        if n in (0, 2, 15):
            warns.append(f"GPIO{n} là chân strapping của ESP8266 (boot mode)")
        if kind == "adc" and pin.strip().upper() not in ("A0",):
            raise ValueError("ESP8266 chỉ có ADC ở chân A0")
    return pin.strip().upper() if pin.strip().upper() == "A0" else f"GPIO{n}"


def _i2c_claim(addrs: dict, address: str, name: str) -> None:
    key = str(address).strip().lower()
    if key in addrs:
        raise ValueError(f"địa chỉ I2C {address} đã dùng cho '{addrs[key]}' — '{name}' trùng địa chỉ trên cùng bus I2C")
    addrs[key] = name


@tool("generate_esphome_yaml",
      "Sinh file cấu hình ESPHome YAML cho ESP32/ESP8266 từ danh sách cảm biến (DHT, DS18B20, BME280, ADC, INA219, pulse "
      "counter, công tắc GPIO, relay), kiểm tra chân GPIO hợp lệ. Dùng !secret cho WiFi/khoá. Generate ESPHome YAML.",
      obj({"device_name": {"type": "string", "minLength": 1, "maxLength": 31, "description": "chữ thường, số, dấu gạch ngang"},
           "board": {"type": "string", "enum": list(BOARDS), "default": "esp32dev"},
           "mqtt_broker": {"type": "string", "maxLength": 100, "description": "host broker (tuỳ chọn); bỏ trống = dùng API Home Assistant"},
           "sensors": {"type": "array", "minItems": 1, "maxItems": 20, "items": obj({
               "kind": {"type": "string", "enum": ["dht", "ds18b20", "bme280", "adc", "ina219", "pulse_counter", "binary_gpio", "relay_switch"]},
               "name": {"type": "string", "minLength": 1, "maxLength": 60},
               "pin": {"type": "string", "description": "vd GPIO4 (không cần cho bme280/ina219: dùng I2C)"},
               "address": {"type": "string", "description": "địa chỉ I2C vd 0x76"},
               "model": {"type": "string", "enum": ["DHT22", "DHT11", "AM2302"]},
               "update_interval": {"type": "string", "default": "60s"},
               "inverted": {"type": "boolean", "description": "relay/ngõ ra kích mức thấp (active low)"}}, ["kind", "name"])},
           "switches": {"type": "array", "maxItems": 10, "description": "relay/ngõ ra GPIO (= sensors kind relay_switch)",
                        "items": obj({"name": {"type": "string", "minLength": 1, "maxLength": 60}, "pin": {"type": "string"},
                                      "inverted": {"type": "boolean"}}, ["name", "pin"])},
           "mqtt_username": {"type": "string", "maxLength": 64, "description": "user MQTT (mật khẩu luôn !secret)"},
           "topic_prefix": {"type": "string", "maxLength": 100, "description": "MQTT topic_prefix"},
           "i2c_sda": {"type": "string"}, "i2c_scl": {"type": "string"},
           "out_path": {"type": "string", "default": "esphome.yaml"}}, ["device_name", "sensors"]),
      "write_workspace", "config")
def generate_esphome_yaml(ws, device_name, sensors, board="esp32dev", mqtt_broker=None, i2c_sda=None, i2c_scl=None,
                          out_path="esphome.yaml", switches=None, mqtt_username=None, topic_prefix=None):
    sensors = list(sensors) + [{"kind": "relay_switch", **sw} for sw in (switches or [])]
    seen_dht: dict = {}
    merged = []
    for s_ in sensors:     # one DHT entry already gives temperature AND humidity: merge duplicates on the same pin
        if s_.get("kind") == "dht" and s_.get("pin") and s_["pin"].upper() in seen_dht:
            continue
        if s_.get("kind") == "dht" and s_.get("pin"):
            seen_dht[s_["pin"].upper()] = s_
        merged.append(s_)
    sensors = merged
    if not re.fullmatch(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?", device_name):
        raise ValueError("device_name chỉ gồm chữ thường, số, dấu '-', không bắt đầu/kết thúc bằng '-'")
    plat, sda, scl = BOARDS[board]
    sda, scl = i2c_sda or sda, i2c_scl or scl
    warns: list[str] = []
    used: dict[str, str] = {}          # pin -> sensor name(s)
    used_kind: dict[str, str] = {}     # pin -> kind (1-Wire is a bus: sensors of kind ds18b20 may share a pin)
    sec: dict[str, list[str]] = {"sensor": [], "binary_sensor": [], "switch": []}
    top: list[str] = []
    need_i2c = False
    ow_pins: list[str] = []            # one 1-Wire bus per distinct pin
    ow_count: dict[str, int] = {}
    i2c_addrs: dict[str, str] = {}
    names = set()
    for s in sensors:
        k, nm = s["kind"], s["name"]
        if nm in names:
            raise ValueError(f"tên '{nm}' bị trùng")
        names.add(nm)
        every = s.get("update_interval") or "60s"
        if not re.fullmatch(r"\d+(\.\d+)?(ms|s|min|h)", every):
            raise ValueError(f"update_interval '{every}' không hợp lệ (vd 30s, 5min)")
        pin = None
        if k in ("dht", "ds18b20", "adc", "pulse_counter", "binary_gpio", "relay_switch"):
            if not s.get("pin"):
                raise ValueError(f"cảm biến '{nm}' ({k}) cần pin")
            pin = _check_pin(board, k, s["pin"], warns)
            if pin in used and not (k == "ds18b20" and used_kind[pin] == "ds18b20"):
                raise ValueError(f"{pin} đã dùng cho '{used[pin]}' — không dùng chung cho '{nm}'")
            used[pin] = f"{used[pin]}, {nm}" if pin in used else nm
            used_kind[pin] = k
        if k == "dht":
            sec["sensor"].append(f"  - platform: dht\n    pin: {pin}\n    model: {s.get('model') or 'DHT22'}\n"
                                 f"    temperature:\n      name: {_q(nm + ' nhiệt độ')}\n    humidity:\n      name: {_q(nm + ' độ ẩm')}\n"
                                 f"    update_interval: {every}")
        elif k == "ds18b20":
            if pin not in ow_pins:
                ow_pins.append(pin)
            idx = ow_count[pin] = ow_count.get(pin, 0) + 1
            sec["sensor"].append((pin, nm, every, idx))   # rendered after the loop (needs the final bus layout)
        elif k == "bme280":
            need_i2c = True
            _i2c_claim(i2c_addrs, s.get("address") or "0x76", nm)
            sec["sensor"].append(f"  - platform: bme280_i2c\n    address: {s.get('address') or '0x76'}\n"
                                 f"    temperature:\n      name: {_q(nm + ' nhiệt độ')}\n    pressure:\n      name: {_q(nm + ' áp suất')}\n"
                                 f"    humidity:\n      name: {_q(nm + ' độ ẩm')}\n    update_interval: {every}")
        elif k == "ina219":
            need_i2c = True
            _i2c_claim(i2c_addrs, s.get("address") or "0x40", nm)
            sec["sensor"].append(f"  - platform: ina219\n    address: {s.get('address') or '0x40'}\n    shunt_resistance: 0.1 ohm\n"
                                 f"    max_voltage: 32V\n    max_current: 3.2A\n    current:\n      name: {_q(nm + ' dòng')}\n"
                                 f"    power:\n      name: {_q(nm + ' công suất')}\n    bus_voltage:\n      name: {_q(nm + ' điện áp')}\n"
                                 f"    update_interval: {every}")
            warns.append("INA219: shunt 0.1 Ω/32 V/3.2 A là mặc định module phổ biến — chỉnh theo phần cứng thật")
        elif k == "adc":
            sec["sensor"].append(f"  - platform: adc\n    pin: {pin}\n    name: {_q(nm)}\n"
                                 + ("    attenuation: 12db\n" if plat == "esp32" else "") + f"    update_interval: {every}")
            warns.append(f"ADC '{nm}': giá trị là điện áp thô (V); cần filter/hiệu chuẩn theo cảm biến thật")
        elif k == "pulse_counter":
            sec["sensor"].append(f"  - platform: pulse_counter\n    pin: {pin}\n    name: {_q(nm)}\n    unit_of_measurement: \"xung/phút\"\n"
                                 f"    update_interval: {every}")
        elif k == "binary_gpio":
            sec["binary_sensor"].append(f"  - platform: gpio\n    pin:\n      number: {pin}\n      mode: INPUT_PULLUP\n      inverted: true\n"
                                        f"    name: {_q(nm)}\n    filters:\n      - delayed_on_off: 50ms")
        elif k == "relay_switch":
            pin_y = f"\n      number: {pin}\n      inverted: true" if s.get("inverted") else f" {pin}"
            sec["switch"].append(f"  - platform: gpio\n    pin:{pin_y}\n    name: {_q(nm)}\n    restore_mode: ALWAYS_OFF")
            warns.append(f"Relay '{nm}': mặc định ALWAYS_OFF (an toàn khi mất điện/khởi động lại); không nên bật từ xa cho tải nguy hiểm khi chưa có interlock")
    multi_bus = len(ow_pins) > 1
    ow_id = {p_: f"onewire_{p_.lower()}" for p_ in ow_pins}
    if ow_pins:
        top.append("one_wire:\n" + "\n".join(f"  - platform: gpio\n    pin: {p_}" + (f"\n    id: {ow_id[p_]}" if multi_bus else "")
                                             for p_ in ow_pins) + "\n")
    owsens = [x for x in sec["sensor"] if isinstance(x, tuple)]
    sec["sensor"] = [x for x in sec["sensor"] if not isinstance(x, tuple)]
    ow_multi = [p_ for p_ in ow_pins if ow_count[p_] > 1]
    for p_, nm_, every_, idx_ in owsens:
        body = f"  - platform: dallas_temp\n    name: {_q(nm_)}\n    update_interval: {every_}"
        if multi_bus:
            body += f"\n    one_wire_id: {ow_id[p_]}"
        if p_ in ow_multi:   # several sensors on one bus: index is a placeholder until the real addresses are known
            body += (f"\n    # TODO: lần boot đầu đọc địa chỉ 1-Wire trong log rồi thay index bằng address: 0x<16 hex>\n"
                     f"    index: {idx_ - 1}")
        sec["sensor"].append(body)
    if ow_multi:
        warns.insert(0, "1-Wire dùng chung chân " + ", ".join(ow_multi) + ": mỗi DS18B20 đang gán theo index; địa chỉ thật phải đọc "
                     "từ log ESPHome ở lần boot đầu tiên rồi điền address: 0x... cho từng cảm biến (index có thể đổi khi thêm/bớt cảm biến)")
    head = [f"# Sinh bởi iot_tools.generate_esphome_yaml — chưa chạy `esphome compile`; cú pháp theo ESPHome ≥ 2024.6",
            f"esphome:\n  name: {device_name}\n"]
    if plat == "esp32":
        head.append(f"esp32:\n  board: {board}\n  framework:\n    type: arduino\n")
    else:
        head.append(f"esp8266:\n  board: {board}\n")
    head.append("wifi:\n  ssid: !secret wifi_ssid\n  password: !secret wifi_password\n\nlogger:\n")
    if mqtt_broker:
        head.append(f"mqtt:\n  broker: {_q(mqtt_broker)}\n  username: {_q(mqtt_username) if mqtt_username else '!secret mqtt_user'}\n"
                    f"  password: !secret mqtt_password\n" + (f"  topic_prefix: {_q(topic_prefix)}\n" if topic_prefix else ""))
    else:
        head.append("api:\n  encryption:\n    key: !secret api_key\n")
    head.append("ota:\n  - platform: esphome\n    password: !secret ota_password\n")
    if need_i2c:
        head.append(f"i2c:\n  sda: {sda}\n  scl: {scl}\n  scan: true\n")
        if sda in used or scl in used:
            raise ValueError(f"chân I2C {sda}/{scl} trùng chân đã dùng; đặt i2c_sda/i2c_scl khác")
    out = "\n".join(head + top)
    for key, items in sec.items():
        if items:
            out += f"\n{key}:\n" + "\n".join(items) + "\n"
    doc = load_yaml_lenient(out)
    assert doc["esphome"]["name"] == device_name
    path = write_text(ws, out_path, out, ext={".yaml", ".yml"})
    summ = (f"Đã sinh ESPHome YAML cho '{device_name}' ({board}), {len(sensors)} thành phần → {path}. "
            "WiFi/MQTT/khoá dùng !secret (cần tạo secrets.yaml, KHÔNG ghi mật khẩu vào đây). Chưa biên dịch/nạp: nạp thật là firmware_ota cần duyệt."
            + (" 1-Wire: nhiều DS18B20 chung 1 bus — địa chỉ phải đọc từ log ở lần boot đầu tiên, rồi thay index bằng address." if ow_multi else "")
            + (" Lưu ý: " + "; ".join(warns[:4]) + "." if warns else ""))
    return ToolResult(True, summ, [path], {"device_name": device_name, "board": board, "components": len(sensors),
                                           "pins": used, "warnings": warns})


# ============================================================================= Node-RED
def _nid(seed: str, i: int) -> str:
    return hashlib.sha1(f"{seed}:{i}".encode()).hexdigest()[:16]


@tool("generate_nodered_flow",
      "Sinh flow Node-RED (mảng JSON có id/wires, import được qua Menu → Import): 'threshold_alert' (MQTT in → kiểm ngưỡng "
      "→ giới hạn tần suất → MQTT out cảnh báo) hoặc 'forward_scale' (đổi tỉ lệ/offset rồi chuyển tiếp topic). "
      "Chỉ tạo file, không triển khai. Generate Node-RED flow JSON.",
      obj({"flow": {"type": "string", "enum": ["threshold_alert", "forward_scale"]},
           "flow_name": {"type": "string", "maxLength": 60, "default": "IoT flow"},
           "topic_in": {"type": "string", "minLength": 1, "description": "topic đầu vào (có thể có + hoặc #)"},
           "field": {"type": "string", "minLength": 1, "description": "khoá trong payload JSON, vd temperature"},
           "op": {"type": "string", "enum": ["gt", "lt"], "default": "gt"},
           "threshold": {"type": "number"},
           "topic_out": {"type": "string", "description": "topic cảnh báo / topic đã chuyển đổi"},
           "scale": {"type": "number", "default": 1}, "offset": {"type": "number", "default": 0},
           "rate_limit_s": {"type": "integer", "minimum": 1, "maximum": 86400, "default": 60},
           "broker_host": {"type": "string", "default": "localhost"},
           "broker_port": {"type": "integer", "minimum": 1, "maximum": 65535, "default": 1883},
           "out_path": {"type": "string", "default": "nodered_flow.json"}}, ["flow", "topic_in", "field", "topic_out"]),
      "write_workspace", "config")
def generate_nodered_flow(ws, flow, topic_in, field, topic_out, flow_name="IoT flow", op="gt", threshold=None,
                          scale=1.0, offset=0.0, rate_limit_s=60, broker_host="localhost", broker_port=1883,
                          out_path="nodered_flow.json"):
    from .util import valid_filter, valid_topic_name
    why = valid_filter(topic_in)
    if why:
        raise ValueError(f"topic_in không hợp lệ: {why}")
    why = valid_topic_name(topic_out)
    if why:
        raise ValueError(f"topic_out không hợp lệ: {why}")
    if flow == "threshold_alert" and threshold is None:
        raise ValueError("flow threshold_alert cần threshold")
    seed = f"{flow}:{flow_name}:{topic_in}:{field}"
    ids = [_nid(seed, i) for i in range(12)]
    tab, brk = ids[0], ids[1]
    fq = json.dumps(field, ensure_ascii=False)
    nodes = [
        {"id": tab, "type": "tab", "label": flow_name, "disabled": False, "info": "Sinh bởi iot_tools.generate_nodered_flow"},
        {"id": brk, "type": "mqtt-broker", "name": f"{broker_host}:{broker_port}", "broker": broker_host, "port": str(broker_port),
         "clientid": "", "autoConnect": True, "usetls": False, "protocolVersion": "4", "keepalive": "60", "cleansession": True},
        {"id": ids[2], "type": "mqtt in", "z": tab, "name": "", "topic": topic_in, "qos": "1", "datatype": "auto-detect",
         "broker": brk, "nl": False, "rap": True, "rh": 0, "inputs": 0, "x": 150, "y": 100, "wires": [[ids[3]]]},
        {"id": ids[3], "type": "json", "z": tab, "name": "", "property": "payload", "action": "", "pretty": False,
         "x": 310, "y": 100, "wires": [[ids[4]]]},
    ]
    if flow == "threshold_alert":
        nodes += [
            {"id": ids[4], "type": "function", "z": tab, "name": f"lấy {field}", "func":
                f"const v = Number(msg.payload && msg.payload[{fq}]);\nif (!Number.isFinite(v)) return null;\nmsg.value = v;\nreturn msg;",
             "outputs": 1, "timeout": 0, "noerr": 0, "initialize": "", "finalize": "", "libs": [], "x": 470, "y": 100, "wires": [[ids[5]]]},
            {"id": ids[5], "type": "switch", "z": tab, "name": f"{field} {'>' if op == 'gt' else '<'} {fnum(threshold, 6)}",
             "property": "value", "propertyType": "msg", "rules": [{"t": op, "v": str(threshold), "vt": "num"}],
             "checkall": "true", "repair": False, "outputs": 1, "x": 640, "y": 100, "wires": [[ids[6]]]},
            {"id": ids[6], "type": "function", "z": tab, "name": "tạo cảnh báo", "func":
                f"msg.payload = {{alert: {json.dumps(f'{field} {op} {threshold}')}, value: msg.value, source_topic: msg.topic, ts: Date.now()}};\n"
                f"msg.topic = {json.dumps(topic_out)};\nreturn msg;",
             "outputs": 1, "timeout": 0, "noerr": 0, "initialize": "", "finalize": "", "libs": [], "x": 820, "y": 100, "wires": [[ids[7]]]},
            {"id": ids[7], "type": "delay", "z": tab, "name": f"tối đa 1 cảnh báo / {rate_limit_s}s", "pauseType": "rate", "timeout": "5",
             "timeoutUnits": "seconds", "rate": "1", "nbRateUnits": str(rate_limit_s), "rateUnits": "second", "randomFirst": "1",
             "randomLast": "5", "randomUnits": "seconds", "drop": True, "allowrate": False, "outputs": 1, "x": 1020, "y": 100,
             "wires": [[ids[8], ids[9]]]},
            {"id": ids[8], "type": "mqtt out", "z": tab, "name": "", "topic": topic_out, "qos": "1", "retain": "false", "respTopic": "",
             "contentType": "", "userProps": "", "correl": "", "expiry": "", "broker": brk, "x": 1230, "y": 80, "wires": []},
            {"id": ids[9], "type": "debug", "z": tab, "name": "cảnh báo", "active": True, "tosidebar": True, "console": False,
             "tostatus": False, "complete": "payload", "targetType": "msg", "x": 1220, "y": 130, "wires": []},
        ]
        what = f"cảnh báo khi {field} {'>' if op == 'gt' else '<'} {fnum(threshold, 6)}, tối đa 1 cảnh báo/{rate_limit_s}s, publish lên '{topic_out}'"
    else:
        nodes += [
            {"id": ids[4], "type": "function", "z": tab, "name": f"{field} × {fnum(scale, 6)} + {fnum(offset, 6)}", "func":
                f"const v = Number(msg.payload && msg.payload[{fq}]);\nif (!Number.isFinite(v)) return null;\n"
                f"msg.payload[{fq}] = v * {json.dumps(scale)} + {json.dumps(offset)};\nmsg.topic = {json.dumps(topic_out)};\nreturn msg;",
             "outputs": 1, "timeout": 0, "noerr": 0, "initialize": "", "finalize": "", "libs": [], "x": 500, "y": 100, "wires": [[ids[5], ids[6]]]},
            {"id": ids[5], "type": "json", "z": tab, "name": "", "property": "payload", "action": "str", "pretty": False,
             "x": 690, "y": 80, "wires": [[ids[7]]]},
            {"id": ids[6], "type": "debug", "z": tab, "name": "đã chuyển đổi", "active": True, "tosidebar": True, "console": False,
             "tostatus": False, "complete": "payload", "targetType": "msg", "x": 700, "y": 140, "wires": []},
            {"id": ids[7], "type": "mqtt out", "z": tab, "name": "", "topic": topic_out, "qos": "1", "retain": "false", "respTopic": "",
             "contentType": "", "userProps": "", "correl": "", "expiry": "", "broker": brk, "x": 900, "y": 80, "wires": []},
        ]
        what = f"đổi {field} = giá trị×{fnum(scale, 6)}+{fnum(offset, 6)} rồi chuyển tiếp sang '{topic_out}'"
    path = write_text(ws, out_path, json.dumps(nodes, ensure_ascii=False, indent=1), ext={".json"})
    summ = (f"Đã sinh flow Node-RED '{flow_name}' ({len(nodes)} nút): MQTT in '{topic_in}' → {what}. File: {path}. "
            f"Broker cấu hình {broker_host}:{broker_port}, chưa có thông tin đăng nhập. Chỉ là file JSON để import thủ công; "
            "công cụ không triển khai, và khi chạy thật flow này sẽ publish lên broker (cần phê duyệt).")
    return ToolResult(True, summ, [path], {"nodes": len(nodes), "flow": flow, "topic_in": topic_in, "topic_out": topic_out})


# ============================================================================= Modbus map
def _auto_scale(maxabs: float, signed: bool) -> float:
    lim = 32000 if signed else 64000
    for s in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        if maxabs / s <= lim:
            return s
    return 1000.0


@tool("generate_modbus_map",
      "Sinh bản đồ thanh ghi Modbus dạng CSV (địa chỉ, tên, loại holding/input/coil/discrete, kiểu dữ liệu, scale, đơn vị, quyền) "
      "từ danh sách thanh ghi hoặc tự động từ hồ sơ loại thiết bị; kiểm tra chồng địa chỉ. Generate Modbus register map CSV.",
      obj({"registers": {"type": "array", "maxItems": 200, "items": obj({
          "name": {"type": "string", "minLength": 1, "maxLength": 50},
          "address": {"type": "integer", "minimum": 0, "maximum": 65535},
          "type": {"type": "string", "enum": ["holding", "input", "coil", "discrete"]},
          "datatype": {"type": "string", "enum": list(modbus.DATATYPES)},
          "scale": {"type": "number"}, "unit": {"type": "string", "maxLength": 12},
          "access": {"type": "string", "enum": ["r", "rw"]}, "nominal": {"type": "number"},
          "amplitude": {"type": "number"}, "period_s": {"type": "number", "exclusiveMinimum": 0},
          "description": {"type": "string", "maxLength": 100}}, ["name", "address", "type"])},
           "from_device_type": {"type": "string", "description": "tự sinh từ hồ sơ thiết bị (iotp_registry) nếu không có registers"},
           "base_address": {"type": "integer", "minimum": 0, "maximum": 60000, "default": 0},
           "out_path": {"type": "string", "default": "modbus_map.csv"}}, []),
      "write_workspace", "config")
def generate_modbus_map(ws, registers=None, from_device_type=None, base_address=0, out_path="modbus_map.csv"):
    assumptions = ""
    if registers:
        regs = []
        for r in registers:
            t = r["type"]
            regs.append(modbus.Reg(r["address"], r["name"], t, r.get("datatype") or ("bool" if t in modbus.BIT_TYPES else "uint16"),
                                   r.get("scale", 1.0), r.get("unit", ""), r.get("access") or ("rw" if t in ("holding", "coil") else "r"),
                                   r.get("nominal", 0.0), r.get("amplitude", 0.0), r.get("period_s", 3600.0), r.get("description", "")))
    elif from_device_type:
        from ..iotp_registry import get_type
        dt = get_type(from_device_type)
        regs, ia, ha, ca, da = [], base_address, base_address, base_address, base_address
        for f in dt.fields.values():
            if f.kind in ("analog", "response", "counter"):
                hi = max(abs(f.safe_max or 0), abs(f.nominal) * 2 + abs(f.daily_amp), 1.0)
                signed = (f.safe_min is not None and f.safe_min < 0) or (f.phys_min is not None and f.phys_min < 0)
                sc = _auto_scale(hi, signed)
                if f.kind == "counter":
                    regs.append(modbus.Reg(ia, f.name, "input", "uint32", sc, f.unit, "r", f.nominal, 0, 86400, "bộ đếm tích luỹ"))
                    ia += 2
                else:
                    regs.append(modbus.Reg(ia, f.name, "input", "int16" if signed else "uint16", sc, f.unit, "r", f.nominal,
                                           f.daily_amp, 86400, f"{f.kind} (an toàn {f.safe_min}..{f.safe_max})"))
                    ia += 1
            elif f.kind == "command":
                regs.append(modbus.Reg(ca, f.name, "coil", "bool", 1, "", "rw", 0, 0, 3600, "lệnh 0/1 (ghi cần duyệt)"))
                ca += 1
            elif f.kind == "setpoint":
                sc = _auto_scale(max(abs(f.nominal) * 2, 1.0), False)
                regs.append(modbus.Reg(ha, f.name, "holding", "uint16", sc, f.unit, "rw", f.nominal, 0, 3600, "setpoint"))
                ha += 1
            elif f.kind == "flag":
                regs.append(modbus.Reg(da, f.name, "discrete", "bool", 1, "", "r", 1, 0, 3600, "cờ trạng thái"))
                da += 1
            elif f.kind == "enum":
                regs.append(modbus.Reg(ha, f.name, "holding", "uint16", 1, "", "r", 0, 0, 3600, "mã trạng thái/lỗi (enum): " + ",".join(map(str, f.values or []))[:60]))
                ha += 1
        if not regs:
            raise ValueError(f"{from_device_type} không có trường để ánh xạ")
        assumptions = " Ánh xạ tự động: analog/response→input int16/uint16 với scale tự chọn, counter→input uint32, command→coil, setpoint/enum→holding; địa chỉ là đề xuất, không phải của thiết bị thật."
    else:
        raise ValueError("cần registers hoặc from_device_type")
    for r in regs:   # access consistency
        if r.type in ("input", "discrete") and r.access != "r":
            r.access = "r"
    modbus.validate_regs(regs)
    text = modbus.to_csv(regs)
    modbus.parse_map(text)   # round trip must load
    path = write_text(ws, out_path, text, ext={".csv"})
    counts = {t: n for t in modbus.FUNC_CODE if (n := sum(r.type == t for r in regs))}
    summ = (f"Đã sinh bản đồ Modbus {len(regs)} thanh ghi ({', '.join(f'{k} {v}' for k, v in counts.items())}) → {path}. "
            "Kiểu 32-bit/float dùng 2 thanh ghi, thứ tự từ ABCD (big-endian); giá trị = raw × scale." + assumptions)
    return ToolResult(True, summ, [path], {"registers": len(regs), "by_type": counts})


# ============================================================================= alert rule
@tool("write_alert_rule",
      "Viết luật cảnh báo YAML (tương thích iotp_rules.load_rule): gt/lt/outside/rate_gt/stuck_for/missing_for, for_samples "
      "(duy trì), cooldown, mức nghiêm trọng; kiểm tra với hồ sơ thiết bị. Write an alert rule YAML.",
      obj({"id": {"type": "string", "minLength": 1, "maxLength": 60, "description": "snake_case, vd pump_vibration_high"},
           "field": {"type": "string", "minLength": 1},
           "op": {"type": "string", "enum": ["gt", "lt", "outside", "rate_gt", "stuck_for", "missing_for"]},
           "value": {"type": "number", "description": "gt/lt/rate_gt (đơn vị/phút)/missing_for (giây)"},
           "low": {"type": "number"}, "high": {"type": "number"},
           "for_samples": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 1},
           "severity": {"type": "string", "enum": ["info", "warning", "critical"], "default": "warning"},
           "device_type": {"type": "string"},
           "cooldown_samples": {"type": "integer", "minimum": 0, "maximum": 100000, "default": 30},
           "out_path": {"type": "string", "description": "mặc định rules/<id>.yaml"}}, ["id", "field", "op"]),
      "write_workspace", "config")
def write_alert_rule(ws, id, field, op, value=None, low=None, high=None, for_samples=1, severity="warning",
                     device_type=None, cooldown_samples=30, out_path=None):
    from ..iotp_rules import load_rule
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,59}", id):
        raise ValueError("id phải là snake_case (chữ thường, số, '_'), bắt đầu bằng chữ cái")
    d = {"id": id, "field": field, "op": op, "for_samples": for_samples, "severity": severity,
         "cooldown_samples": cooldown_samples}
    if device_type:
        d["device_type"] = device_type
    for k, v in (("value", value), ("low", low), ("high", high)):
        if v is not None:
            d[k] = v
    if op == "outside" and low is not None and high is not None and low >= high:
        raise ValueError("outside cần low < high")
    rule = load_rule(d)       # raises ValueError on a malformed rule (same validator the backtester uses)
    warns = []
    if device_type:
        from ..iotp_registry import get_type
        dt = get_type(device_type)
        if field not in dt.fields:
            raise ValueError(f"{device_type} không có trường '{field}'; có: {', '.join(dt.fields)}")
        f = dt.fields[field]
        if f.kind in ("command", "enum", "flag") and op in ("gt", "lt", "outside", "rate_gt"):
            warns.append(f"'{field}' là {f.kind} (rời rạc): luật ngưỡng số có thể không có nghĩa")
        if op == "gt" and value is not None:
            if f.safe_max is not None and value > f.safe_max:
                warns.append(f"ngưỡng {value:g} > safe_max {f.safe_max:g}: chỉ bắn khi đã vượt giới hạn an toàn")
            if f.nominal and value <= f.nominal:
                warns.append(f"ngưỡng {value:g} ≤ giá trị danh định {f.nominal:g}: sẽ bắn liên tục")
        if op == "lt" and value is not None and f.nominal and value >= f.nominal:
            warns.append(f"ngưỡng {value:g} ≥ giá trị danh định {f.nominal:g}: sẽ bắn liên tục")
    if severity == "critical" and for_samples < 3:
        warns.append("critical với for_samples < 3: dễ báo giả do nhiễu; cân nhắc ≥ 3")
    path = write_text(ws, out_path or f"rules/{id}.yaml", yaml.safe_dump(d, allow_unicode=True, sort_keys=False),
                      ext={".yaml", ".yml"})
    cond = {"gt": f"> {value}", "lt": f"< {value}", "outside": f"ngoài [{low}, {high}]", "rate_gt": f"đổi nhanh > {value}/phút",
            "stuck_for": "giá trị lặp lại không đổi", "missing_for": f"mất dữ liệu > {value}s"}[op]
    summ = (f"Đã ghi luật '{id}': {field} {cond}, duy trì {for_samples} mẫu liên tiếp, nghỉ {cooldown_samples} mẫu giữa 2 cảnh báo, "
            f"mức {severity} → {path}. Đã nạp thử bằng iotp_rules.load_rule (hợp lệ). Chưa backtest: dùng backtest_alert_rule để đo số cảnh báo/ngày."
            + (" Lưu ý: " + "; ".join(warns) + "." if warns else ""))
    return ToolResult(True, summ, [path], {"rule": d, "warnings": warns})
