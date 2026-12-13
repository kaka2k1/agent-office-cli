"""Modbus register-map model shared by generate_modbus_map (writes CSV) and modbus_sim (reads it).
Simulation only: no sockets, no serial. Word order for 32-bit values is big-endian (ABCD)."""
from __future__ import annotations

import csv
import io
import math
import struct
from dataclasses import dataclass

COLUMNS = ["address", "name", "type", "datatype", "scale", "unit", "access", "nominal", "amplitude", "period_s", "description"]
TYPE_ALIAS = {"holding": "holding", "holding_register": "holding", "input": "input", "input_register": "input",
              "coil": "coil", "discrete": "discrete", "discrete_input": "discrete"}
DATATYPES = {"uint16": 1, "int16": 1, "uint32": 2, "int32": 2, "float32": 2, "bool": 1}
BIT_TYPES = {"coil", "discrete"}
FUNC_CODE = {"coil": 1, "discrete": 2, "holding": 3, "input": 4}


@dataclass
class Reg:
    address: int
    name: str
    type: str
    datatype: str = "uint16"
    scale: float = 1.0
    unit: str = ""
    access: str = "r"
    nominal: float = 0.0
    amplitude: float = 0.0
    period_s: float = 3600.0
    description: str = ""

    @property
    def words(self) -> int:
        return DATATYPES[self.datatype]


def validate_regs(regs: list[Reg]) -> None:
    seen: dict[tuple[str, int], str] = {}
    names = set()
    for r in regs:
        if r.type not in FUNC_CODE:
            raise ValueError(f"{r.name}: type '{r.type}' không hợp lệ (holding|input|coil|discrete)")
        if r.datatype not in DATATYPES:
            raise ValueError(f"{r.name}: datatype '{r.datatype}' không hợp lệ ({', '.join(DATATYPES)})")
        if r.type in BIT_TYPES and r.datatype != "bool":
            raise ValueError(f"{r.name}: coil/discrete phải có datatype bool")
        if r.type not in BIT_TYPES and r.datatype == "bool":
            raise ValueError(f"{r.name}: datatype bool chỉ dùng cho coil/discrete")
        if not (0 <= r.address <= 65535) or r.address + r.words - 1 > 65535:
            raise ValueError(f"{r.name}: địa chỉ {r.address} ngoài 0..65535")
        if r.type in ("input", "discrete") and r.access != "r":
            raise ValueError(f"{r.name}: {r.type} là chỉ-đọc (access=r)")
        if r.access not in ("r", "rw"):
            raise ValueError(f"{r.name}: access phải là r hoặc rw")
        if r.scale == 0 or not math.isfinite(r.scale):
            raise ValueError(f"{r.name}: scale phải khác 0")
        if r.name in names:
            raise ValueError(f"tên thanh ghi bị trùng: {r.name}")
        names.add(r.name)
        for k in range(r.words):
            key = (r.type, r.address + k)
            if key in seen:
                raise ValueError(f"địa chỉ {r.type}:{r.address + k} bị chồng giữa '{seen[key]}' và '{r.name}'")
            seen[key] = r.name
    if not regs:
        raise ValueError("bản đồ thanh ghi rỗng")


def _f(v, default=0.0):
    v = (v or "").strip()
    return float(v) if v != "" else default


def parse_map(text: str) -> list[Reg]:
    rd = csv.DictReader(io.StringIO(text))
    need = {"address", "name", "type"}
    if not rd.fieldnames or not need <= {c.strip() for c in rd.fieldnames}:
        raise ValueError(f"CSV thiếu cột bắt buộc {sorted(need)}; có: {rd.fieldnames}")
    regs = []
    for i, row in enumerate(rd, 2):
        row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
        if not row.get("name"):
            continue
        try:
            t = TYPE_ALIAS[row["type"].lower()]
            dt = (row.get("datatype") or ("bool" if t in BIT_TYPES else "uint16")).lower()
            regs.append(Reg(int(row["address"], 0), row["name"], t, dt, _f(row.get("scale"), 1.0), row.get("unit", ""),
                            (row.get("access") or "r").lower(), _f(row.get("nominal")), _f(row.get("amplitude")),
                            _f(row.get("period_s"), 3600.0) or 3600.0, row.get("description", "")))
        except (KeyError, ValueError) as e:
            raise ValueError(f"dòng {i}: {e}")
    validate_regs(regs)
    return regs


def to_csv(regs: list[Reg]) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(COLUMNS)
    for r in sorted(regs, key=lambda r: (FUNC_CODE[r.type], r.address)):
        w.writerow([r.address, r.name, r.type, r.datatype, f"{r.scale:g}", r.unit, r.access, f"{r.nominal:g}",
                    f"{r.amplitude:g}", f"{r.period_s:g}", r.description])
    return out.getvalue()


def eng_value(r: Reg, t_s: float) -> float:
    """Deterministic simulated engineering value at simulated time t_s."""
    if r.datatype == "bool":
        return 1.0 if (r.nominal if not r.amplitude else r.nominal + r.amplitude * math.sin(2 * math.pi * t_s / r.period_s)) >= 0.5 else 0.0
    return r.nominal + r.amplitude * math.sin(2 * math.pi * t_s / r.period_s)


def encode(r: Reg, eng: float) -> list[int]:
    """Raw 16-bit words for an engineering value (clamped to the datatype range)."""
    if r.datatype == "bool":
        return [1 if eng >= 0.5 else 0]
    if r.datatype == "float32":
        b = struct.pack(">f", eng)
        return [int.from_bytes(b[:2], "big"), int.from_bytes(b[2:], "big")]
    raw = int(round(eng / r.scale))
    if r.datatype == "uint16":
        return [min(max(raw, 0), 0xFFFF)]
    if r.datatype == "int16":
        raw = min(max(raw, -32768), 32767)
        return [raw & 0xFFFF]
    if r.datatype == "uint32":
        raw = min(max(raw, 0), 0xFFFFFFFF)
    else:
        raw = min(max(raw, -2 ** 31), 2 ** 31 - 1) & 0xFFFFFFFF
    return [(raw >> 16) & 0xFFFF, raw & 0xFFFF]


def decode(r: Reg, words: list[int]) -> float:
    if r.datatype == "bool":
        return float(words[0])
    if r.datatype == "float32":
        return struct.unpack(">f", words[0].to_bytes(2, "big") + words[1].to_bytes(2, "big"))[0]
    if r.datatype == "uint16":
        return words[0] * r.scale
    if r.datatype == "int16":
        v = words[0] - 65536 if words[0] >= 32768 else words[0]
        return v * r.scale
    v = (words[0] << 16) | words[1]
    if r.datatype == "int32" and v >= 2 ** 31:
        v -= 2 ** 32
    return v * r.scale


def read_range(regs: list[Reg], func: str, address: int, count: int, t_s: float) -> list[dict]:
    """Simulated read of `count` addresses. Raises LookupError (Modbus exception 02) for unmapped/partial ranges."""
    by_addr = {(r.type, r.address): r for r in regs}
    out, a, end = [], address, address + count
    while a < end:
        r = by_addr.get((func, a))
        if r is None:
            raise LookupError(f"Modbus exception 02 ILLEGAL DATA ADDRESS: {func}:{a} chưa có trong bản đồ "
                              f"(hoặc là nửa sau của thanh ghi 32-bit)")
        if a + r.words > end:
            raise LookupError(f"Modbus exception 02: '{r.name}' dùng {r.words} thanh ghi từ {a} nhưng chỉ đọc đến {end - 1}")
        words = encode(r, eng_value(r, t_s))
        out.append({"address": a, "name": r.name, "words": words, "value": round(decode(r, words), 6), "unit": r.unit,
                    "datatype": r.datatype, "scale": r.scale})
        a += r.words
    return out


# ----------------------------------------------------------------------------- decoding a real register dump
def _loose_rows(text: str) -> list[dict]:
    rows = []
    for r in csv.DictReader(io.StringIO(text.lstrip("﻿"))):
        rows.append({(k or "").strip().lower(): (v or "").strip() for k, v in r.items()})
    return rows


def parse_loose_map(text: str) -> list[dict]:
    """Field maps come in many shapes ("40003-40004", type=int16 or datatype=float32, scale/gain, note with limits and
    bit meanings). Returns entries {start, words, name, datatype, scale, unit, note, bits{n: meaning}, limits[(op, v)]}."""
    import re
    out = []
    for r in _loose_rows(text):
        addr = r.get("address") or r.get("addr") or r.get("register") or r.get("reg") or ""
        m = re.match(r"^\s*(\d+)\s*(?:[-–]\s*(\d+))?\s*$", addr)
        if not m:
            continue
        start = int(m.group(1))
        dt = (r.get("datatype") or r.get("data_type") or r.get("type") or "uint16").lower().replace(" ", "")
        dt = {"int": "int16", "uint": "uint16", "word": "uint16", "float": "float32", "real": "float32", "dint": "int32",
              "udint": "uint32", "bits": "bitfield", "bitmask": "bitfield", "flags": "bitfield", "boolean": "bool"}.get(dt, dt)
        if dt not in DATATYPES and dt != "bitfield":
            dt = "uint16"
        words = int(m.group(2)) - start + 1 if m.group(2) else (DATATYPES.get(dt, 1))
        note = r.get("note") or r.get("description") or r.get("notes") or r.get("ghi_chu") or ""
        order = "ABCD"
        mo = re.search(r"\b(ABCD|CDAB|BADC|DCBA)\b", note.upper())
        if mo:
            order = mo.group(1)
        elif re.search(r"word thap truoc|word thấp trước|low word first|little[- ]endian word", note, re.I):
            order = "CDAB"
        bits = {int(b): meaning.strip() for b, meaning in re.findall(r"bit\s*(\d+)\s*[=:]\s*([^;,]+)", note, re.I)}
        limits = []
        for word, num in re.findall(r"(gioi han|giới hạn|max|toi da|tối đa|limit|nguong|ngưỡng)[^0-9\-]*(-?\d+(?:[.,]\d+)?)", note, re.I):
            limits.append(("max", float(num.replace(",", "."))))
        for word, num in re.findall(r"(min|toi thieu|tối thiểu)[^0-9\-]*(-?\d+(?:[.,]\d+)?)", note, re.I):
            limits.append(("min", float(num.replace(",", "."))))
        try:
            scale = float((r.get("scale") or r.get("gain") or r.get("factor") or "1").replace(",", ".") or 1)
        except ValueError:
            scale = 1.0
        out.append({"start": start, "words": words, "name": r.get("name") or r.get("tag") or f"reg{start}", "datatype": dt,
                    "scale": scale, "unit": r.get("unit") or "", "note": note, "bits": bits, "limits": limits, "order": order})
    return out


def decode_words(entry: dict, words: list[int]) -> dict:
    dt = entry["datatype"]
    if dt == "bitfield":
        v = words[0]
        on = {b: m for b, m in entry["bits"].items() if v >> b & 1}
        off = {b: m for b, m in entry["bits"].items() if not v >> b & 1}
        return {"raw": v, "binary": bin(v), "bits_on": on, "bits_off": off, "value": v}
    if dt == "float32" or entry["words"] == 2:
        hi, lo = words[0], words[1] if len(words) > 1 else 0
        b = hi.to_bytes(2, "big") + lo.to_bytes(2, "big")
        b = {"ABCD": b, "CDAB": b[2:] + b[:2], "BADC": bytes([b[1], b[0], b[3], b[2]]), "DCBA": b[::-1]}[entry["order"]]
        if dt == "float32":
            val = struct.unpack(">f", b)[0]
        else:
            val = int.from_bytes(b, "big", signed=(dt == "int32"))
        return {"raw": words[:2], "hex": " ".join(f"0x{w:04X}" for w in words[:2]), "order": entry["order"],
                "value": val * entry["scale"]}
    w = words[0]
    if dt == "int16":
        signed = w - 65536 if w >= 32768 else w
        return {"raw": w, "signed": signed, "value": signed * entry["scale"],
                "note": f"int16 có dấu: {w} -> {signed}" + (f" (nếu đọc nhầm uint16 sẽ ra {w * entry['scale']:g})" if w >= 32768 else "")}
    if dt == "bool":
        return {"raw": w, "value": float(bool(w))}
    return {"raw": w, "value": w * entry["scale"]}
