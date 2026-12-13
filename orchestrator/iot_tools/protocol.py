"""Protocol log decoders (read-only, workspace files only): CAN bus dumps, MQTT broker logs, OCPP 1.6J logs, and Modbus dumps.

decode_can         candump (`(ts) can0 1A0#0102..`, `can0 1A0 [8] 01 02 ..`) or CSV time,id,data + a signal table
                   (CSV/JSON: id, name, start_byte|start_bit, length_bytes|length, endian little/intel|big/motorola,
                   signed, scale, offset, unit). Per signal: min/max with UTC & local times, flag changes, threshold crossings.
parse_broker_log   mosquitto-style broker log analysis (connects, disconnects, takeovers, auth failures, QoS, LWT).
parse_ocpp_log     OCPP 1.6J ChargePoint RX/TX log parser (StatusNotification faults, BootNotification reboots,
                   Start/StopTransaction delivered kWh).
decode_modbus_dump mbpoll / register dump + CSV register map decoder (handles 0/1-based addressing, signed/unsigned,
                   32-bit word pairs, scale factors, and units).

No sockets, no devices: these only read text files already in the workspace.
"""
from __future__ import annotations

import csv
import io
import json
import re
import struct
from datetime import datetime, timezone
from statistics import median

from .generic_diag import _site_tz, parse_time
from .registry import ToolResult, obj, tool
from .util import read_text, write_text

MAX_TEXT = 8_000_000


def _fmt_t(sec: float | None, with_local: bool = True) -> str:
    if sec is None:
        return "?"
    u = datetime.fromtimestamp(sec, timezone.utc)
    s = u.strftime("%H:%M:%S") + (f".{int(round((sec % 1) * 10)) % 10}" if sec % 1 else "") + " UTC"
    if with_local:
        s += " (" + datetime.fromtimestamp(sec, _site_tz()).strftime("%H:%M:%S") + " giờ địa phương)"
    return s


# ============================================================================= CAN
_CANDUMP_A = re.compile(r"^\(\s*([\d.]+)\s*\)\s+\S+\s+([0-9A-Fa-f]{1,8})#([0-9A-Fa-f]*)")
_CANDUMP_B = re.compile(r"^(?:\(\s*([\d.]+)\s*\)\s+)?\S+\s+([0-9A-Fa-f]{1,8})\s+\[(\d)\]\s+((?:[0-9A-Fa-f]{2}\s*)*)")


def _parse_frames(text: str) -> list[tuple[float | None, int, bytes, int]]:
    out = []
    lines = text.splitlines()
    if lines and "," in lines[0] and not _CANDUMP_A.match(lines[0]):
        for i, r in enumerate(csv.DictReader(io.StringIO(text)), 2):
            r = {(k or "").strip().lower(): (v or "").strip() for k, v in r.items()}
            tk = next((k for k in r if k in ("ts", "time", "timestamp", "t", "time_s")), None)
            ik = next((k for k in r if k in ("id", "can_id", "arbitration_id", "canid")), None)
            dk = next((k for k in r if k in ("data", "payload", "bytes", "hex")), None)
            if not (ik and dk):
                continue
            t = parse_time(r.get(tk)) if tk else None
            try:
                out.append((t[0] if t else None, int(r[ik], 16), bytes.fromhex(r[dk].replace(" ", "")), i))
            except ValueError:
                continue
        return out
    for i, ln in enumerate(lines, 1):
        ln = ln.strip()
        m = _CANDUMP_A.match(ln)
        if m:
            out.append((float(m.group(1)), int(m.group(2), 16), bytes.fromhex(m.group(3)), i))
            continue
        m = _CANDUMP_B.match(ln)
        if m:
            data = bytes.fromhex(m.group(4).replace(" ", ""))
            out.append((float(m.group(1)) if m.group(1) else None, int(m.group(2), 16), data, i))
    return out


def _load_signals(ws, signals_path, signals) -> list[dict]:
    rows = list(signals or [])
    if signals_path:
        text = read_text(ws, signals_path, 1_000_000).lstrip("﻿")
        if text.lstrip().startswith(("[", "{")):
            doc = json.loads(text)
            if isinstance(doc, list):
                rows += doc
            elif isinstance(doc, dict) and isinstance(doc.get("signals"), list):
                rows += doc["signals"]
            elif isinstance(doc, dict):
                for key_id, items in doc.items():
                    if isinstance(items, list):
                        for item in items:
                            if isinstance(item, dict):
                                rows.append({**item, "id": item.get("id") or item.get("can_id") or key_id})
        else:
            rows += [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(io.StringIO(text))]
    out = []
    for r in rows:
        r = {str(k).lower(): v for k, v in r.items()}
        try:
            cid = r.get("id") or r.get("can_id") or r.get("frame_id")
            cid = int(str(cid), 16) if isinstance(cid, str) else int(cid)
            endian = str(r.get("endian") or r.get("byte_order") or "little").lower()
            big = endian in ("big", "motorola", "be", "msb", "big_endian", "0")
            if r.get("start_byte") not in (None, ""):
                nbytes = int(r.get("length_bytes") or r.get("bytes") or 1)
                start, length, mode = int(r["start_byte"]), nbytes * 8, "bytes"
            else:
                start, length, mode = int(r.get("start_bit") or r.get("start") or 0), int(r.get("length") or r.get("bits") or 8), "bits"
            out.append({"id": cid, "name": str(r.get("name") or r.get("signal") or f"sig_{cid:X}_{start}"), "mode": mode,
                        "start": start, "length": length, "big": big,
                        "signed": str(r.get("signed") or "").lower() in ("1", "true", "yes", "signed", "s"),
                        "scale": float(r.get("scale") or r.get("factor") or 1), "offset": float(r.get("offset") or 0),
                        "unit": str(r.get("unit") or "")})
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"dòng bảng tín hiệu không hợp lệ {r}: {e}") from e
    return out


def extract(sig: dict, data: bytes) -> float | None:
    """Raw -> physical value. bytes mode: whole bytes in the given byte order. bits mode: Intel = little-endian bit
    numbering (start = LSB); Motorola = DBC convention (start = MSB bit, counting down within a byte, then next byte)."""
    if sig["mode"] == "bytes":
        n = sig["length"] // 8
        chunk = data[sig["start"]:sig["start"] + n]
        if len(chunk) < n:
            return None
        raw = int.from_bytes(chunk, "big" if sig["big"] else "little")
    elif not sig["big"]:
        val = int.from_bytes(data, "little")
        if sig["start"] + sig["length"] > len(data) * 8:
            return None
        raw = (val >> sig["start"]) & ((1 << sig["length"]) - 1)
    else:
        raw, pos = 0, sig["start"]
        for _ in range(sig["length"]):
            byte, bit = divmod(pos, 8)
            if byte >= len(data):
                return None
            raw = (raw << 1) | ((data[byte] >> bit) & 1)
            pos = pos - 1 if bit > 0 else (byte + 1) * 8 + 7
    if sig["signed"] and raw >> (sig["length"] - 1) & 1:
        raw -= 1 << sig["length"]
    return raw * sig["scale"] + sig["offset"]


@tool("decode_can",
      "Giải mã log CAN (candump hoặc CSV time,id,data) theo bảng tín hiệu (CSV/JSON: id, name, start_byte|start_bit, "
      "length_bytes|length, endian little/big, signed, scale, offset, unit): min/max kèm giờ UTC & địa phương, "
      "đổi trạng thái cờ/enum, vượt ngưỡng, chu kỳ/khoảng trống từng ID. Chỉ đọc file, không mở bus CAN. Decode a CAN dump.",
      obj({"log_path": {"type": "string"}, "signals_path": {"type": "string", "description": "bảng tín hiệu CSV/JSON trong workspace"},
           "signals": {"type": "array", "maxItems": 64, "items": {"type": "object"},
                       "description": "khai trực tiếp theo byte [{id:'1A0', name, start_byte, length_bytes, endian:'little'|'big', signed, scale, offset, unit}] hoặc theo bit [start_bit, length]"},
           "thresholds": {"type": "object", "description": "{tên tín hiệu: ngưỡng trên} hoặc {tên: [dưới, trên]}"}},
          ["log_path"]),
      "device_telemetry_read", "sim")
def decode_can(ws, log_path, signals_path=None, signals=None, thresholds=None):
    frames = _parse_frames(read_text(ws, log_path, MAX_TEXT))
    if not frames:
        raise ValueError(f"{log_path}: không nhận ra khung CAN nào (cần candump '(ts) can0 1A0#0102' hoặc CSV time,id,data)")
    sigs = _load_signals(ws, signals_path, signals)
    min_bytes_by_id: dict[int, int] = {}
    for s in sigs:
        if s["mode"] == "bytes":
            req_b = s["start"] + (s["length"] // 8)
        elif not s["big"]:
            req_b = (s["start"] + s["length"] + 7) // 8
        else:
            pos, max_b = s["start"], 0
            for _ in range(s["length"]):
                b, bit = divmod(pos, 8)
                max_b = max(max_b, b)
                pos = pos - 1 if bit > 0 else (b + 1) * 8 + 7
            req_b = max_b + 1
        min_bytes_by_id[s["id"]] = max(min_bytes_by_id.get(s["id"], 0), req_b)
    by_id: dict[int, list] = {}
    for t, cid, data, ln in frames:
        by_id.setdefault(cid, []).append((t, data, ln))
    lines, res = [], {"ids": {}, "signals": {}}
    for cid, fr in sorted(by_id.items()):
        ts = [f[0] for f in fr if f[0] is not None]
        per = median([b - a for a, b in zip(ts, ts[1:]) if b > a]) if len(ts) > 2 else None
        gaps = [(a, b) for a, b in zip(ts, ts[1:]) if per and b - a > 3 * per]
        req_b = min_bytes_by_id.get(cid, 0)
        short_cnt = sum(1 for _, d, _ in fr if len(d) < req_b)
        res["ids"][f"{cid:X}"] = {"frames": len(fr), "period_s": per, "gaps": len(gaps), "short_skipped": short_cnt}
        if short_cnt:
            lines.append(f"ID {cid:X}: bỏ {short_cnt} khung ngắn (<{req_b}B)")
        if gaps:
            a, b = max(gaps, key=lambda g: g[1] - g[0])
            lines.append(f"ID {cid:X}: {len(fr)} khung, chu kỳ ~{per:.3g} s, {len(gaps)} khoảng trống (lớn nhất {b - a:.3g} s từ {_fmt_t(a, False)})")
    for s in sigs:
        req_b = min_bytes_by_id.get(s["id"], 0)
        fr = [f for f in by_id.get(s["id"], []) if len(f[1]) >= req_b]
        vals = [(t, extract(s, d), ln) for t, d, ln in fr]
        vals = [v for v in vals if v[1] is not None]
        if not vals:
            lines.append(f"{s['name']} (ID {s['id']:X}): không có khung/khung quá ngắn")
            continue
        u = f" {s['unit']}" if s["unit"] else ""
        vmin = min(vals, key=lambda v: v[1])
        vmax = max(vals, key=lambda v: v[1])
        distinct = sorted({round(v[1], 6) for v in vals})
        info = {"n": len(vals), "min": vmin[1], "max": vmax[1], "first": vals[0][1], "last": vals[-1][1]}
        txt = (f"{s['name']}: min {vmin[1]:.4g}{u} lúc {_fmt_t(vmin[0])}, max {vmax[1]:.4g}{u} lúc {_fmt_t(vmax[0])}, "
               f"đầu {vals[0][1]:.4g} → cuối {vals[-1][1]:.4g}")
        if len(distinct) <= 8:      # flag / enum: list the changes
            ch = [(b[0], a[1], b[1]) for a, b in zip(vals, vals[1:]) if b[1] != a[1]]
            info["changes"] = [{"t": c[0], "from": c[1], "to": c[2]} for c in ch[:20]]
            if ch:
                txt += "; đổi trạng thái: " + ", ".join(f"{c[1]:g}→{c[2]:g} lúc {_fmt_t(c[0])}" for c in ch[:5]) + (
                    f" (+{len(ch) - 5})" if len(ch) > 5 else "")
        th = (thresholds or {}).get(s["name"])
        if th is not None:
            lo, hi = (None, float(th)) if isinstance(th, (int, float)) else (th[0], th[1])
            over = [v for v in vals if (hi is not None and v[1] > hi) or (lo is not None and v[1] < lo)]
            if over:
                txt += (f"; VƯỢT ngưỡng {('>' + format(hi, 'g')) if hi is not None else ''}{(' <' + format(lo, 'g')) if lo is not None else ''}: "
                        f"lần đầu {_fmt_t(over[0][0])} ({over[0][1]:.4g}{u}), lần cuối {_fmt_t(over[-1][0], False)}, {len(over)} khung")
                info["first_over_t"] = over[0][0]
        res["signals"][s["name"]] = info
        lines.append(txt)
    if not sigs:
        lines.append("Không có bảng tín hiệu: chỉ thống kê khung; truyền signals_path để giải mã giá trị.")
    art = write_text(ws, "can_decoded.json", json.dumps(res, ensure_ascii=False, indent=1), ext={".json"})
    t0 = min((f[0] for f in frames if f[0] is not None), default=None)
    t1 = max((f[0] for f in frames if f[0] is not None), default=None)
    summ = (f"Giải mã {log_path}: {len(frames)} khung, {len(by_id)} ID, {_fmt_t(t0, False)} → {_fmt_t(t1, False)}. "
            + " | ".join(lines))
    return ToolResult(True, summ[:1500], [art], {"frames": len(frames), "signals": res["signals"]})


# ============================================================================= MQTT broker log
_TS = re.compile(r"^\s*(\d{9,13}(?:\.\d+)?|\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s*:?\s+(.*)$")
_NEWCLIENT = re.compile(r"New client connected from ([\d.:a-fA-F\[\]]+?)(?::\d+)? as (\S+) \(([^)]*)\)")
_FLAGS_K = re.compile(r"\bk(\d+)\b")


_NEWCONN = re.compile(r"New connection from ([\d.:a-fA-F\[\]]+?)(?::(\d+))? on port \d+")
_NOT_AUTH = re.compile(r"(?:Client (\S+) disconnected,\s*not authori[sz]ed|Connection Refused:\s*not authori[sz]ed|not authori[sz]ed)", re.I)


@tool("parse_broker_log",
      "Phân tích log broker MQTT (kiểu mosquitto): theo client — kết nối (IP, keepalive), ngắt (sạch / quá keepalive / lỗi "
      "socket / bị chiếm client-id), từ chối xác thực (not authorised theo IP), hoạt động cuối, subscribe, publish retained, "
      "hạ QoS; ước tính lúc LWT phát = hoạt động cuối + 1,5×keepalive. Chỉ đọc file. Parse an MQTT broker log.",
      obj({"log_path": {"type": "string"}}, ["log_path"]),
      "device_telemetry_read", "sim")
def parse_broker_log(ws, log_path):
    text = read_text(ws, log_path, MAX_TEXT)
    clients: dict[str, dict] = {}
    takeovers, downgrades, retained, auth_failures = [], [], [], []
    takeover_counts: dict[str, int] = {}
    auth_by_ip: dict[str, dict] = {}
    last_pub_qos: dict[tuple, int] = {}
    last_new_conn: tuple[int, float, str] | None = None
    n = 0
    for ln_no, raw in enumerate(text.splitlines(), 1):
        m = _TS.match(raw)
        if not m:
            continue
        pt = parse_time(m.group(1))
        if pt is None:
            continue
        t, msg = pt[0], m.group(2).strip()
        n += 1

        def C(cid):
            return clients.setdefault(cid, {"connects": [], "disconnects": [], "last_activity": None, "subs": [],
                                            "keepalive": None, "ips": [], "acts": []})
        nc = _NEWCONN.search(msg)
        if nc:
            last_new_conn = (ln_no, t, nc.group(1))
            continue
        mm = _NEWCLIENT.search(msg)
        if mm:
            ip, cid, flags = mm.group(1), mm.group(2), mm.group(3)
            c = C(cid)
            k = _FLAGS_K.search(flags)
            c["keepalive"] = int(k.group(1)) if k else c["keepalive"]
            c["connects"].append({"t": t, "ip": ip, "line": ln_no})
            if ip not in c["ips"]:
                c["ips"].append(ip)
            c["last_activity"] = t
            c["acts"].append(t)
            last_new_conn = None
            continue
        na = _NOT_AUTH.search(msg)
        if na:
            cid_na = na.group(1) if na.lastindex and na.group(1) else None
            src_ip = None
            if last_new_conn and (ln_no - last_new_conn[0]) <= 2 and abs(t - last_new_conn[1]) <= 2.0:
                src_ip = last_new_conn[2]
            elif cid_na and cid_na in clients and clients[cid_na]["ips"]:
                src_ip = clients[cid_na]["ips"][-1]
            auth_failures.append({"t": t, "ip": src_ip, "client": cid_na, "line": ln_no,
                                  "correlation": "matched" if src_ip else "ambiguous"})
            key_ip = src_ip or "(ambiguous)"
            rec = auth_by_ip.setdefault(key_ip, {"count": 0, "first_t": t, "last_t": t})
            rec["count"] += 1
            rec["first_t"] = min(rec["first_t"], t)
            rec["last_t"] = max(rec["last_t"], t)
            last_new_conn = None
            continue
        mm = re.search(r"Client (\S+) already connected, closing old connection", msg)
        if mm:
            cid_to = mm.group(1)
            takeovers.append({"t": t, "client": cid_to, "line": ln_no})
            takeover_counts[cid_to] = takeover_counts.get(cid_to, 0) + 1
            continue
        mm = re.search(r"Client (\S+) has exceeded timeout, disconnecting", msg)
        if mm:
            c = C(mm.group(1))
            c["disconnects"].append({"t": t, "why": "quá keepalive (mất kết nối bất thường → LWT nếu có)", "line": ln_no})
            continue
        mm = re.search(r"Socket error on client (\S+), disconnecting", msg)
        if mm:
            C(mm.group(1))["disconnects"].append({"t": t, "why": "lỗi socket (bất thường → LWT nếu có)", "line": ln_no})
            continue
        mm = re.search(r"Client (\S+) (?:closed its connection|disconnected)", msg)
        if mm:
            C(mm.group(1))["disconnects"].append({"t": t, "why": "DISCONNECT sạch (LWT bị huỷ)", "line": ln_no})
            continue
        mm = re.search(r"Received (PINGREQ|PUBLISH|SUBSCRIBE|UNSUBSCRIBE|PUBACK|PUBREC|PUBREL|PUBCOMP) from (\S+)", msg)
        if mm:
            c = C(mm.group(2))
            c["last_activity"] = t
            c["acts"].append(t)
            if mm.group(1) == "PUBLISH":
                p = re.search(r"\(d\d, q(\d), r(\d), m\d+, '([^']*)'", msg)
                if p:
                    last_pub_qos[(p.group(3),)] = int(p.group(1))
                    if p.group(2) == "1":
                        retained.append({"t": t, "client": mm.group(2), "topic": p.group(3)})
            if mm.group(1) == "SUBSCRIBE":
                c["_sub_pending"] = True
            continue
        mm = re.search(r"Sending PUBLISH to (\S+) \(d\d, q(\d), r(\d), m\d+, '([^']*)'", msg)
        if mm:
            q_in = last_pub_qos.get((mm.group(4),))
            if q_in is not None and int(mm.group(2)) < q_in:
                downgrades.append({"t": t, "to": mm.group(1), "topic": mm.group(4), "from_q": q_in, "to_q": int(mm.group(2))})
            continue
        mm = re.match(r"(\S+) \(QoS (\d)\)$", msg)
        if mm:
            for cid, c in clients.items():
                if c.pop("_sub_pending", False):
                    c["subs"].append({"filter": mm.group(1), "qos": int(mm.group(2)), "t": t})
                    break
    if not n:
        raise ValueError(f"{log_path}: không nhận ra dòng log broker nào (cần '<epoch|ISO>: <thông điệp>')")
    lines = []
    for cid_to, cnt in sorted(takeover_counts.items(), key=lambda x: -x[1]):
        c = clients.get(cid_to, {})
        first_to = next((to["t"] for to in takeovers if to["client"] == cid_to), None)
        lines.append(f"CLIENT-ID TRÙNG: {cid_to} bị chiếm kết nối (closing old connection) {cnt} lần "
                     f"(lần đầu {_fmt_t(first_to, True)}); IP đã thấy: {', '.join(c.get('ips', [])) or '?'}")
    for ip_na, info in sorted(auth_by_ip.items(), key=lambda x: -x[1]["count"])[:5]:
        lines.append(f"TỪ CHỐI XÁC THỰC (not authorised): IP {ip_na} {info['count']} lần "
                     f"(lần đầu {_fmt_t(info['first_t'], True)}, cuối {_fmt_t(info['last_t'], True)})")
    for cid, c in sorted(clients.items()):
        k = c["keepalive"]
        for d in c["disconnects"][:6]:
            if "keepalive" in d["why"] and k:
                prev = [x for x in c["acts"] if x <= d["t"]]
                lines.append(f"{cid}: {d['why']} lúc {_fmt_t(d['t'], False)}" + (
                    f"; hoạt động cuối {_fmt_t(prev[-1], False)} + 1,5×{k}s = {_fmt_t(prev[-1] + 1.5 * k, False)} (lúc LWT phát)"
                    if prev else f"; keepalive {k}s"))
            else:
                lines.append(f"{cid}: {d['why']} lúc {_fmt_t(d['t'], True)}")
        if c["subs"]:
            lines.append(f"{cid} subscribe: " + ", ".join(f"{s['filter']} QoS{s['qos']} lúc {_fmt_t(s['t'], False)}" for s in c["subs"][:4]))
    for d in downgrades[:4]:
        lines.append(f"Hạ QoS: '{d['topic']}' publish QoS{d['from_q']} → giao cho {d['to']} QoS{d['to_q']} lúc {_fmt_t(d['t'], False)} "
                     "(QoS giao = min(QoS publish, QoS subscribe))")
    if retained:
        lines.append("Publish retained: " + ", ".join(f"{r['topic']} ({r['client']}, {_fmt_t(r['t'], False)})" for r in retained[:5]))
    lines.append("Client: " + ", ".join(f"{cid}[{','.join(c['ips'])}{' k' + str(c['keepalive']) if c['keepalive'] else ''}]"
                                        for cid, c in sorted(clients.items())[:12]))
    clean = {cid: {k: v for k, v in c.items() if not k.startswith("_") and k != "acts"} for cid, c in clients.items()}
    structured_auth = {ip: {"count": v["count"], "first_utc": _fmt_t(v["first_t"], True), "last_utc": _fmt_t(v["last_t"], True)}
                       for ip, v in auth_by_ip.items()}
    art = write_text(ws, "broker_log_analysis.json", json.dumps({
        "clients": clean, "takeovers": takeovers, "takeover_counts": takeover_counts,
        "auth_failures": auth_failures, "auth_failures_by_ip": structured_auth,
        "qos_downgrades": downgrades, "retained": retained,
    }, ensure_ascii=False, indent=1), ext={".json"})
    summ = f"Log broker {log_path}: {n} dòng, {len(clients)} client. " + " | ".join(lines)
    return ToolResult(True, summ[:1500], [art], {
        "clients": len(clients), "takeovers": len(takeovers), "takeover_counts": takeover_counts,
        "auth_failures": len(auth_failures), "auth_failures_by_ip": structured_auth,
        "qos_downgrades": len(downgrades),
    })


# ============================================================================= OCPP 1.6J log
_OCPP_LINE = re.compile(
    r"^\s*(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+"
    r"(?:\w+\s+)?(?:\[([^\]]+)\]\s+)?(RX|TX)\s+(\[.*\])\s*$"
)
_OCPP_COMM_CODES = {"WeakSignal", "NoError"}


@tool("parse_ocpp_log",
      "Phân tích log OCPP 1.6J (BootNotification/lần khởi động lại, StatusNotification/errorCode lỗi trụ sạc theo thời gian, "
      "StartTransaction/StopTransaction và kWh đã giao). Chỉ đọc file workspace. Parse an OCPP 1.6J log.",
      obj({"log_path": {"type": "string", "description": "tệp log OCPP 1.6J trong workspace"},
           "charge_point": {"type": "string", "description": "tùy chọn: lọc một trụ sạc cụ thể (vd CP-HN-01)"},
           "transaction_id": {"type": "integer", "description": "tùy chọn: tra chi tiết một phiên sạc (vd 7104)"}},
          ["log_path"]),
      "device_telemetry_read", "sim")
def parse_ocpp_log(ws, log_path, charge_point=None, transaction_id=None):
    """Parse OCPP 1.6J RX/TX JSON frame logs into fault timelines, reboots, and energy sessions."""
    text = read_text(ws, log_path, MAX_TEXT)
    lines = text.splitlines()
    cps: set[str] = set()
    boots: dict[str, list[str]] = {}
    errors: dict[tuple[str, str], dict] = {}
    pending_start: dict[tuple[str, str], dict] = {}
    transactions: dict[int, dict] = {}
    parsed_frames = 0

    for ln in lines:
        m = _OCPP_LINE.match(ln)
        if not m:
            continue
        ts, cp, direction, raw_json = m.group(1), (m.group(2) or "CP"), m.group(3).upper(), m.group(4)
        try:
            frame = json.loads(raw_json)
        except ValueError:
            continue
        if not isinstance(frame, list) or len(frame) < 3:
            continue
        parsed_frames += 1
        cps.add(cp)
        msg_type = frame[0]
        msg_id = str(frame[1])
        if msg_type == 2 and len(frame) >= 4:
            action = str(frame[2])
            payload = frame[3] if isinstance(frame[3], dict) else {}
            if direction == "RX":
                if action == "BootNotification":
                    boots.setdefault(cp, []).append(ts)
                elif action == "StatusNotification":
                    err_code = str(payload.get("errorCode") or "NoError")
                    status = str(payload.get("status") or "")
                    info = str(payload.get("info") or "")
                    vendor = str(payload.get("vendorErrorCode") or "")
                    if err_code != "NoError" or status in {"Faulted", "Unavailable"}:
                        key = (cp, err_code)
                        rec = errors.setdefault(key, {
                            "charge_point": cp, "errorCode": err_code, "statuses": set(),
                            "infos": set(), "connectors": set(), "count": 0,
                            "first_t": ts, "last_t": ts,
                        })
                        rec["count"] += 1
                        rec["last_t"] = ts
                        if status:
                            rec["statuses"].add(status)
                        if info:
                            rec["infos"].add(info)
                        if vendor:
                            rec["infos"].add(f"vendor={vendor}")
                        if payload.get("connectorId") is not None:
                            rec["connectors"].add(payload.get("connectorId"))
                elif action == "StartTransaction":
                    pending_start[(cp, msg_id)] = {
                        "charge_point": cp,
                        "connectorId": payload.get("connectorId"),
                        "meterStart": payload.get("meterStart"),
                        "start_t": str(payload.get("timestamp") or ts),
                        "log_start_t": ts,
                        "idTag": payload.get("idTag"),
                    }
                elif action == "StopTransaction":
                    tid = payload.get("transactionId")
                    if tid is not None:
                        tx = transactions.setdefault(int(tid), {"transactionId": int(tid), "charge_point": cp})
                        tx["meterStop"] = payload.get("meterStop")
                        tx["stop_t"] = str(payload.get("timestamp") or ts)
                        tx["log_stop_t"] = ts
                        tx["reason"] = payload.get("reason")
        elif msg_type == 3 and direction == "TX":
            payload = frame[2] if isinstance(frame[2], dict) else {}
            tid = payload.get("transactionId")
            st = pending_start.pop((cp, msg_id), None)
            if tid is not None and st is not None:
                tx = transactions.setdefault(int(tid), {"transactionId": int(tid)})
                tx.update(st)

    if parsed_frames == 0:
        raise ValueError(f"{log_path}: không nhận ra bản tin OCPP 1.6J hợp lệ nào (cần '... [CP] RX/TX [2|3,...]')")

    for tx in transactions.values():
        ms, me = tx.get("meterStart"), tx.get("meterStop")
        if isinstance(ms, (int, float)) and isinstance(me, (int, float)):
            tx["energy_wh"] = me - ms
            tx["energy_kwh"] = round((me - ms) / 1000.0, 6)

    error_list = []
    for (cp, err_code), rec in sorted(errors.items(), key=lambda kv: kv[1]["first_t"]):
        if charge_point and cp != charge_point:
            continue
        cp_boots = boots.get(cp, [])
        first_err_sec = _ts_sort_key(rec["first_t"])
        reboots_after_err = [b for b in cp_boots if _ts_sort_key(b) > first_err_sec]
        error_list.append({
            "charge_point": cp, "errorCode": err_code, "count": rec["count"],
            "first_t": rec["first_t"], "last_t": rec["last_t"],
            "statuses": sorted(rec["statuses"]), "infos": sorted(rec["infos"]),
            "connectors": sorted(rec["connectors"]),
            "boots_total": len(cp_boots),
            "reboots_after_initial": max(0, len(cp_boots) - 1),
            "reboots_after_first_error": len(reboots_after_err),
            "boot_times": cp_boots,
        })

    tx_list = sorted(transactions.values(), key=lambda x: x["transactionId"])
    if charge_point:
        tx_list = [x for x in tx_list if x.get("charge_point") == charge_point]
    if transaction_id is not None:
        tx_list = [x for x in tx_list if x.get("transactionId") == transaction_id]

    summary_parts = [f"OCPP {log_path}: {len(lines)} dòng, {parsed_frames} frame, {len(cps)} trụ ({', '.join(sorted(cps))})."]
    for e in error_list:
        tag = "lỗi thiết bị/điện" if e["errorCode"] not in _OCPP_COMM_CODES and "Faulted" in e["statuses"] else "trạng thái"
        info_txt = f" [{', '.join(e['infos'][:2])}]" if e["infos"] else ""
        summary_parts.append(
            f"{e['charge_point']} {e['errorCode']} ({tag}, {', '.join(e['statuses']) or '-'}){info_txt}: "
            f"{e['count']} lần, đầu lúc {e['first_t']}, cuối {e['last_t']}; "
            f"BootNotification={e['boots_total']} (tự khởi động lại sau lỗi={e['reboots_after_first_error']} lần)"
        )
    if not error_list:
        summary_parts.append("Không có StatusNotification lỗi.")
    boot_only = [f"{cp}:{len(ts)}boot" for cp, ts in sorted(boots.items()) if not any(e["charge_point"] == cp for e in error_list)]
    if boot_only:
        summary_parts.append("Boot các trụ khác: " + ", ".join(boot_only))
    if tx_list:
        tx_strs = []
        shown = tx_list if transaction_id is not None else tx_list[:10]
        for tx in shown:
            if "energy_kwh" in tx:
                tx_strs.append(
                    f"tx {tx['transactionId']} ({tx.get('charge_point', '?')}): "
                    f"meter {tx['meterStart']}->{tx['meterStop']} Wh = {tx['energy_kwh']:g} kWh ({tx.get('reason') or '-'})"
                )
            else:
                tx_strs.append(f"tx {tx['transactionId']} ({tx.get('charge_point', '?')}): open start={tx.get('meterStart')}")
        summary_parts.append("Phiên sạc: " + "; ".join(tx_strs))

    out_data = {
        "charge_points": sorted(cps),
        "boots": boots,
        "errors": error_list,
        "transactions": tx_list,
    }
    art = write_text(ws, "ocpp_log_analysis.json", json.dumps(out_data, ensure_ascii=False, indent=1), ext={".json"})
    return ToolResult(True, " | ".join(summary_parts)[:1500], [art], {
        "charge_points": len(cps), "errors": error_list, "transactions": len(transactions),
        "transaction_sample": tx_list[:20],
    })


def _ts_sort_key(ts: str) -> float:
    parsed = parse_time(ts)
    return parsed[0] if parsed else 0.0


# ============================================================================= Modbus dump + register map
_MBPOLL_ROW = re.compile(r"^\s*\[(\d+)\]\s*[:=]\s*(-?\d+|0x[0-9A-Fa-f]+)\b")
_PLAIN_ROW = re.compile(r"^\s*(\d+)\s*[:=]\s*(-?\d+|0x[0-9A-Fa-f]+)\b")


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")


def _parse_int_word(tok: str) -> int:
    val = int(tok, 16) if tok.lower().startswith("0x") else int(tok)
    return val & 0xFFFF


@tool("decode_modbus_dump",
      "Giải mã tệp dump thanh ghi Modbus (mbpoll `[1]: 2314`) theo bản đồ thanh ghi CSV (0/1-based, uint16/int16/uint32/"
      "int32/float32, high/low word order, hệ số scale, đơn vị). Chỉ đọc file workspace. Decode Modbus register dump.",
      obj({"dump_path": {"type": "string", "description": "tệp dump mbpoll / thanh ghi trong workspace"},
           "map_path": {"type": "string", "description": "bản đồ thanh ghi CSV (tùy chọn)"},
           "base_index": {"type": "integer", "description": "địa chỉ gốc trong dump (0 hoặc 1); bỏ trống để tự suy luận"},
           "word_order": {"type": "string", "enum": ["big", "little"],
                          "description": "thứ tự 2 word cho thanh ghi 32-bit mặc định (big=word cao trước)"}},
          ["dump_path"]),
      "device_telemetry_read", "sim")
def decode_modbus_dump(ws, dump_path, map_path=None, base_index=None, word_order="big"):
    """Decode an mbpoll or addr:value Modbus register dump against an optional CSV register map."""
    dump_text = read_text(ws, dump_path, MAX_TEXT)
    raw_by_idx: dict[int, int] = {}
    mbpoll_start: int | None = None
    for ln in dump_text.splitlines():
        if mbpoll_start is None and "mbpoll" in ln.lower():
            m_r = re.search(r"(?:^|\s)-r\s+(\d+)\b", ln)
            if m_r:
                mbpoll_start = int(m_r.group(1))
        m = _MBPOLL_ROW.match(ln) or _PLAIN_ROW.match(ln)
        if m:
            raw_by_idx[int(m.group(1))] = _parse_int_word(m.group(2))
    if not raw_by_idx:
        raise ValueError(f"{dump_path}: không nhận ra dòng thanh ghi '[idx]: value' hoặc 'addr: value' nào")

    if not map_path:
        preview = ", ".join(f"[{k}]={v}" for k, v in sorted(raw_by_idx.items())[:24])
        art = write_text(ws, "modbus_dump_decoded.json", json.dumps({"raw": raw_by_idx}, indent=1), ext={".json"})
        return ToolResult(True, f"Dump {dump_path}: {len(raw_by_idx)} thanh ghi thô: {preview}"[:1500],
                          [art], {"count": len(raw_by_idx), "raw": raw_by_idx})

    map_text = read_text(ws, map_path, 1_000_000).lstrip("\ufeff")
    first_line = next((ln for ln in map_text.splitlines() if ln.strip()), "")
    delim = max((";", ",", "\t"), key=first_line.count)
    reader = csv.DictReader(io.StringIO(map_text), delimiter=delim)
    fieldnames = reader.fieldnames or []
    col_map = {_norm_key(c): c for c in fieldnames}

    def pick_col(*cands: str) -> str | None:
        for cand in cands:
            for nk, orig in col_map.items():
                if nk == cand or nk.startswith(cand + "_"):
                    return orig
        return None

    addr_col = pick_col("dia_chi_0", "dia_chi", "addr_0", "addr", "address", "reg", "register")
    name_col = pick_col("ten", "name", "signal", "field")
    type_col = pick_col("kieu", "type", "dtype", "data_type")
    scale_col = pick_col("he_so", "scale", "factor", "multiplier")
    unit_col = pick_col("don_vi", "unit")
    note_col = pick_col("ghi_chu", "note", "notes", "comment", "mo_ta")
    if not addr_col or not name_col:
        raise ValueError(f"{map_path}: cần cột địa chỉ và tên thanh ghi (cột hiện có: {', '.join(fieldnames)})")

    entries = []
    for row in reader:
        a_str = str(row.get(addr_col) or "").strip()
        if not a_str:
            continue
        addr = int(a_str, 16) if a_str.lower().startswith("0x") else int(a_str)
        entries.append({
            "addr": addr,
            "name": str(row.get(name_col) or f"reg_{addr}").strip(),
            "dtype": str(row.get(type_col) or "uint16").strip().lower(),
            "scale": float(str(row.get(scale_col) or "1").strip().replace(",", ".")),
            "unit": str(row.get(unit_col) or "").strip(),
            "note": str(row.get(note_col) or "").strip(),
        })
    if not entries:
        raise ValueError(f"{map_path}: bản đồ thanh ghi rỗng")

    map_addrs = [e["addr"] for e in entries]
    dump_min, dump_max = min(raw_by_idx), max(raw_by_idx)
    map_min, map_max = min(map_addrs), max(map_addrs)
    if base_index is not None:
        shift = base_index - map_min
    else:
        shift = 1 if (dump_min == 1 and map_min == 0 and (
            "0" in _norm_key(addr_col) or mbpoll_start == 1 or dump_max > map_max
        )) else 0

    reg_by_addr = {idx - shift: val for idx, val in raw_by_idx.items()}
    decoded: dict[str, dict] = {}
    lines: list[str] = []
    for e in entries:
        a, dt = e["addr"], e["dtype"]
        note_l = e["note"].lower()
        need_2 = dt in {"uint32", "int32", "float32", "u32", "i32", "f32"}
        if a not in reg_by_addr or (need_2 and (a + 1) not in reg_by_addr):
            lines.append(f"{e['name']} (@{a}): thiếu thanh ghi")
            continue
        w0 = reg_by_addr[a]
        if need_2:
            w1 = reg_by_addr[a + 1]
            little_w = (
                "word thap" in note_l or "low" in note_l or "little" in note_l or "cdab" in note_l
                or (word_order == "little" and "word cao" not in note_l and "high" not in note_l and "abcd" not in note_l)
            )
            hi, lo = (w1, w0) if little_w else (w0, w1)
            raw = (hi << 16) | lo
            if dt in {"int32", "i32"} and (raw & 0x80000000):
                raw -= 0x100000000
            elif dt in {"float32", "f32"}:
                raw = struct.unpack(">f", struct.pack(">HH", hi, lo))[0]
        else:
            raw = w0 - 0x10000 if (dt in {"int16", "i16"} and (w0 & 0x8000)) else w0
        val = round(raw * e["scale"], 6)
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        decoded[e["name"]] = {"addr": a, "raw": raw, "value": val, "unit": e["unit"], "dtype": dt}
        u = f" {e['unit']}" if e["unit"] else ""
        lines.append(f"{e['name']}: {val}{u} (raw={raw}, @{a}{'..' + str(a + 1) if need_2 else ''})")

    three_phase: dict[str, Any] = {}
    by_norm = {_norm_key(k): (k, v) for k, v in decoded.items()}
    u_keys = [by_norm.get(k) for k in ("ua", "ub", "uc") if k in by_norm]
    if len(u_keys) == 3:
        u_vals = [float(item[1]["value"]) for item in u_keys]
        u_avg = sum(u_vals) / 3.0
        if u_avg > 0:
            u_imb = (max(u_vals) - min(u_vals)) / u_avg * 100.0
            three_phase["u_avg"] = round(u_avg, 4)
            three_phase["u_unbalance_pct"] = round(u_imb, 2)
            lines.append(f"3-pha Utb=(Ua+Ub+Uc)/3={u_avg:.4g} V, độ lệch áp={u_imb:.2f}%")
    i_map = [("ia", "pha A"), ("ib", "pha B"), ("ic", "pha C")]
    i_keys = [(label, by_norm[k][0], float(by_norm[k][1]["value"]), by_norm[k][1].get("unit") or "A")
              for k, label in i_map if k in by_norm]
    if i_keys:
        pk_label, pk_name, pk_val, pk_unit = max(i_keys, key=lambda x: x[2])
        three_phase["i_max"] = {"name": pk_name, "phase": pk_label, "value": pk_val}
        lines.append(f"Dòng lớn nhất: {pk_name} ({pk_label}) = {pk_val:g} {pk_unit}")

    art = write_text(ws, "modbus_dump_decoded.json", json.dumps({
        "shift_applied": shift, "registers": decoded, **({"three_phase": three_phase} if three_phase else {}),
    }, ensure_ascii=False, indent=1), ext={".json"})
    summ = f"Modbus {dump_path} + {map_path} (dịch chỉ số -{shift}): " + " | ".join(lines)
    return ToolResult(True, summ[:1500], [art], {"shift": shift, "registers": decoded, "three_phase": three_phase})
