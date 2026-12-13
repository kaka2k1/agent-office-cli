"""Drawing tools (pure-Python SVG): system architecture, wiring, MQTT topic tree, sequence, telemetry chart,
sensor placement. All outputs are workspace files; nothing touches a device."""
from __future__ import annotations

import csv
import io
import json
import math
from datetime import datetime, timezone

from . import svg
from .registry import ToolResult, fail, obj, tool
from .svg import INK, MUTED, SERIES, Canvas, Placer, text_w, wrap
from .util import fnum, mqtt_match, read_text, safe_path, valid_filter, valid_topic_name, write_text

SVG_EXT = {".svg"}
MARGIN = 24


def _save(ws, cv: Canvas, w: float, h: float, out_path: str) -> str:
    return write_text(ws, out_path, cv.render(w, h), ext=SVG_EXT)


def _title(cv: Canvas, title: str, sub: str = "") -> None:
    cv.text(MARGIN, 30, title, 17, weight="bold")
    if sub:
        cv.text(MARGIN, 48, sub, 11, fill=MUTED)


def _tint(hex_color: str, k: float = 0.82) -> str:
    """Blend a #rrggbb colour towards white by k (0..1)."""
    c = hex_color.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % tuple(int(v + (255 - v) * k) for v in (r, g, b))


# ============================================================================= system architecture
LAYERS = [("device", "Thiết bị (device)", "#2b6cb0"), ("edge", "Biên (edge)", "#2f855a"),
          ("gateway", "Gateway", "#c05621"), ("cloud", "Đám mây (cloud)", "#6b46c1"),
          ("app", "Ứng dụng (app)", "#b83280")]
LAYER_IDX = {k: i for i, (k, _, _) in enumerate(LAYERS)}


def _arch_layout(nodes: list[dict], links: list[dict], y0: float):
    """Layered left-to-right layout. Returns (geometry dict) for drawing; deterministic."""
    used = [k for k, _, _ in LAYERS if any(n["layer"] == k for n in nodes)]
    col_of = {k: i for i, k in enumerate(used)}
    ncol = len(used)
    cols: list[list[dict]] = [[] for _ in used]
    for n in nodes:
        cols[col_of[n["layer"]]].append(n)
    # node geometry (size)
    for n in nodes:
        n["_l"] = wrap(n["label"], 150, 12.5, True)
        n["_d"] = wrap(n.get("detail", ""), 165, 10.5)[:3] if n.get("detail") else []
        n["_w"] = min(210, max(112, max([text_w(x, 12.5, True) for x in n["_l"]] +
                                         [text_w(x, 10.5) for x in n["_d"]]) + 26))
        n["_h"] = 14 + len(n["_l"]) * 15.5 + len(n["_d"]) * 13 + 4
    idx = {n["id"]: n for n in nodes}
    # barycentre ordering to reduce crossings
    nbrs: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    for lk in links:
        nbrs[lk["from"]].append(lk["to"])
        nbrs[lk["to"]].append(lk["from"])
    for _ in range(3):
        pos = {n["id"]: i for c in cols for i, n in enumerate(c)}
        for c in cols:
            def key(n, c=c):
                ns = [pos[m] / max(1, len(cols[col_of[idx[m]["layer"]]]) - 1 or 1) for m in nbrs[n["id"]]
                      if idx[m]["layer"] != n["layer"]]
                return sum(ns) / len(ns) if ns else pos[n["id"]] / max(1, len(c) - 1 or 1)
            c.sort(key=key)
    col_w = [max(n["_w"] for n in c) for c in cols]
    # which gap does each edge use (gap g sits left of column g; gap ncol = right margin)
    for lk in links:
        a, b = idx[lk["from"]], idx[lk["to"]]
        ca, cb = col_of[a["layer"]], col_of[b["layer"]]
        if ca < cb:
            lk["_ag"], lk["_bg"], lk["_as"], lk["_bs"] = ca + 1, cb, "r", "l"
        elif ca > cb:
            lk["_ag"], lk["_bg"], lk["_as"], lk["_bs"] = ca, cb + 1, "l", "r"
        else:
            lk["_ag"] = lk["_bg"] = ca + 1
            lk["_as"] = lk["_bs"] = "r"
        lk["_txt"] = " · ".join(x for x in (lk.get("protocol"), lk.get("label")) if x)
    slots = [0] * (ncol + 1)
    maxlab = [0.0] * (ncol + 1)
    for lk in links:
        slots[lk["_ag"]] += 1
        if lk["_bg"] != lk["_ag"]:
            slots[lk["_bg"]] += 1
        elif lk["_txt"]:
            maxlab[lk["_ag"]] = max(maxlab[lk["_ag"]], text_w(lk["_txt"], 10.5) + 8)
    gap_w = [max(56 if g in (0, ncol) else 92, slots[g] * 7 + 30, maxlab[g] + 36) for g in range(ncol + 1)]
    x = float(MARGIN)
    gaps_x, col_x = [], []
    for g in range(ncol + 1):
        gaps_x.append(x + gap_w[g] / 2)
        x += gap_w[g]
        if g < ncol:
            col_x.append(x)
            x += col_w[g]
    total_w = x + MARGIN
    # vertical placement
    node_top = y0 + 36
    vgap = 28
    heights = [sum(n["_h"] for n in c) + vgap * (len(c) - 1) for c in cols]
    maxh = max(heights)
    for ci, c in enumerate(cols):
        y = node_top + (maxh - heights[ci]) / 2
        for n in c:
            n["_x"], n["_y"], n["_w"] = col_x[ci], y, col_w[ci]
            y += n["_h"] + vgap
    # ports
    side_edges: dict[tuple[str, str], list[tuple[dict, str]]] = {}
    for lk in links:
        side_edges.setdefault((lk["from"], lk["_as"]), []).append((lk, "a"))
        side_edges.setdefault((lk["to"], lk["_bs"]), []).append((lk, "b"))
    for (nid, side), lst in side_edges.items():
        n = idx[nid]
        def other_y(item):
            lk, end = item
            o = idx[lk["to"] if end == "a" else lk["from"]]
            return o["_y"] + o["_h"] / 2
        lst.sort(key=other_y)
        for i, (lk, end) in enumerate(lst):
            py = n["_y"] + n["_h"] * (i + 1) / (len(lst) + 1)
            px = n["_x"] + (n["_w"] if side == "r" else 0)
            lk[f"_{end}x"], lk[f"_{end}y"] = px, py
    return {"used": used, "cols": cols, "col_x": col_x, "col_w": col_w, "gaps_x": gaps_x, "total_w": total_w,
            "node_top": node_top, "maxh": maxh, "y0": y0}


@tool("draw_system_architecture",
      "Vẽ sơ đồ kiến trúc hệ thống IoT theo lớp device/edge/gateway/cloud/app, nút + liên kết có nhãn giao thức "
      "(MQTT, Modbus, HTTP...). Draw IoT system architecture SVG.",
      obj({"title": {"type": "string", "maxLength": 120},
           "nodes": {"type": "array", "minItems": 1, "maxItems": 40, "items": obj({
               "id": {"type": "string", "minLength": 1, "maxLength": 40},
               "label": {"type": "string", "minLength": 1, "maxLength": 80},
               "layer": {"type": "string", "enum": [k for k, _, _ in LAYERS]},
               "detail": {"type": "string", "maxLength": 120}}, ["id", "label", "layer"]),
               "description": "Nút: id duy nhất, label, layer"},
           "links": {"type": "array", "maxItems": 80, "items": obj({
               "from": {"type": "string"}, "to": {"type": "string"},
               "protocol": {"type": "string", "maxLength": 40, "description": "vd MQTT, Modbus TCP, HTTPS"},
               "label": {"type": "string", "maxLength": 60}, "dashed": {"type": "boolean"}}, ["from", "to"])},
           "out_path": {"type": "string", "default": "architecture.svg"}},
          ["nodes"]),
      "write_workspace", "draw")
def draw_system_architecture(ws, nodes, links=None, title="Kiến trúc hệ thống IoT", out_path="architecture.svg"):
    links = [dict(x) for x in (links or [])]
    nodes = [dict(n) for n in nodes]
    ids = [n["id"] for n in nodes]
    if len(set(ids)) != len(ids):
        raise ValueError("id nút bị trùng: " + ", ".join(sorted({i for i in ids if ids.count(i) > 1})))
    bad = [f"{lk['from']}->{lk['to']}" for lk in links if lk["from"] not in ids or lk["to"] not in ids]
    if bad:
        raise ValueError(f"liên kết trỏ tới nút không có: {', '.join(bad[:5])}; nút có: {', '.join(ids)}")
    if any(lk["from"] == lk["to"] for lk in links):
        raise ValueError("liên kết nối một nút với chính nó")
    warnings: list[str] = []
    layer_of = {n["id"]: n["layer"] for n in nodes}
    has_mid = any(n["layer"] in ("edge", "gateway") for n in nodes)
    linked = {x for lk in links for x in (lk["from"], lk["to"])}
    for n in nodes:
        if n["id"] not in linked and len(nodes) > 1:
            warnings.append(f"nút '{n['label']}' không có liên kết nào")
    for lk in links:
        la, lb = layer_of[lk["from"]], layer_of[lk["to"]]
        if has_mid and {la, lb} <= {"device", "cloud", "app"} and "device" in (la, lb) and \
                ({la, lb} & {"cloud", "app"}):
            warnings.append(f"{lk['from']}→{lk['to']}: thiết bị nối thẳng lên cloud/app, bỏ qua lớp edge/gateway "
                            "(kiểm tra bảo mật, NAT, băng thông)")
    for lk in links:
        if not lk.get("protocol") and not lk.get("label"):
            warnings.append(f"liên kết {lk['from']}→{lk['to']} chưa ghi giao thức")
            break
    # protocol colours
    protos: dict[str, str] = {}
    proto_name: dict[str, str] = {}
    for lk in links:
        p = (lk.get("protocol") or "").strip()
        if p and p.lower() not in protos:
            protos[p.lower()] = SERIES[len(protos) % len(SERIES)]
            proto_name[p.lower()] = p
    y0 = 64.0
    for attempt in range(2):
        g = _arch_layout(nodes, links, y0)
        edges = [{"ax": lk["_ax"], "ay": lk["_ay"], "ag": lk["_ag"], "bx": lk["_bx"], "by": lk["_by"], "bg": lk["_bg"]}
                 for lk in links]
        lane_top, lane_bot = y0 - 6, g["node_top"] + g["maxh"] + 14
        routes = svg.route_edges(edges, g["gaps_x"], lane_top, lane_bot) if edges else []
        miny = min([p[1] for r in routes for p in r] + [lane_top])
        if miny < 56 and attempt == 0:
            y0 += 62 - miny
            continue
        break
    cv = Canvas(title, f"{len(nodes)} nút, {len(links)} liên kết")
    _title(cv, title, "Lớp từ trái sang phải: " + " → ".join(dict((k, n) for k, n, _ in LAYERS)[u] for u in g["used"]))
    placer = Placer()
    placer.block((0, 0, max(g["total_w"], 560), 54))
    layer_color = {k: c for k, _, c in LAYERS}
    layer_name = {k: n for k, n, _ in LAYERS}
    band_bot = g["node_top"] + g["maxh"] + 12
    for ci, k in enumerate(g["used"]):
        x, w = g["col_x"][ci], g["col_w"][ci]
        cv.rect(x - 12, y0, w + 24, band_bot - y0, _tint(layer_color[k], 0.93), "none", 0, rx=10)
        cv.text(x + w / 2, y0 + 22, layer_name[k], 13, "middle", "bold", layer_color[k])
        placer.block((x - 12, y0 + 6, x + w + 12, y0 + 30))
    for lk, r in zip(links, routes):
        col = protos.get((lk.get("protocol") or "").lower(), MUTED)
        cv.poly(r, col, 1.8, "6 4" if lk.get("dashed") else None, arrow=True, round_corners=6)
    for n in nodes:
        col = layer_color[n["layer"]]
        cv.rect(n["_x"], n["_y"], n["_w"], n["_h"], "#ffffff", col, 1.6, rx=7)
        cv.rect(n["_x"], n["_y"], 5, n["_h"], col, "none", 0, rx=2)
        ty = n["_y"] + 8
        cv.lines(n["_x"] + n["_w"] / 2 + 2, ty, n["_l"], 12.5, "middle", "bold", INK, lh=15.5)
        cv.lines(n["_x"] + n["_w"] / 2 + 2, ty + len(n["_l"]) * 15.5 + 1, n["_d"], 10.5, "middle", "normal", MUTED, lh=13)
        placer.block((n["_x"], n["_y"], n["_x"] + n["_w"], n["_y"] + n["_h"]))
    for i, (lk, r) in enumerate(zip(links, routes)):
        if not lk["_txt"]:
            continue
        w, h = text_w(lk["_txt"], 10.5) + 8, 17
        box = placer.place_on_path(r, w, h, [x for j, x in enumerate(routes) if j != i])
        placer.block(box)
        col = protos.get((lk.get("protocol") or "").lower(), MUTED)
        cv.label((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, lk["_txt"], 10.5, fill=col, pad=2)
    leg = [{"kind": "box", "color": layer_color[k], "fill": _tint(layer_color[k], 0.85), "label": layer_name[k]}
           for k in g["used"]]
    leg += [{"kind": "line", "color": c, "label": proto_name[p]} for p, c in protos.items()]
    leg += [{"kind": "dash", "color": MUTED, "label": "liên kết chập chờn/tuỳ chọn"}] if any(lk.get("dashed") for lk in links) else []
    ly = lane_bot + 18 if routes else band_bot + 18
    ly = max(ly, band_bot + 10) + 10 * (1 if any(lane for lane in routes) else 0)
    total_w = max(g["total_w"], 560)
    lh = svg.legend(cv, MARGIN, ly, leg, total_w - 2 * MARGIN)
    fy = ly + lh + 8
    cv.text(MARGIN, fy + 10, "Sơ đồ khái niệm do công cụ vẽ từ danh sách nút/liên kết; không phản ánh cấu hình mạng thực.", 10, fill=MUTED, italic=True)
    path = _save(ws, cv, total_w, fy + 26, out_path)
    summ = (f"Đã vẽ kiến trúc: {len(nodes)} nút, {len(links)} liên kết, {len(g['used'])} lớp → {path}. "
            "Giả định: lớp lấy từ trường layer; hướng mũi tên = from→to.")
    if warnings:
        summ += " Cảnh báo: " + "; ".join(warnings[:5]) + "."
    return ToolResult(True, summ, [path], {"nodes": len(nodes), "links": len(links), "layers": g["used"],
                                           "warnings": warnings, "width": round(total_w), "height": round(fy + 26)})


# ============================================================================= wiring diagram
from . import wiring_check as wc  # noqa: E402

_SIG_VI = {"power": "nguồn", "gnd": "GND", "digital": "tín hiệu số", "analog": "analog", "i2c": "I2C", "spi": "SPI",
           "uart": "UART", "pwm": "PWM", "onewire": "1-Wire"}
_TYPE_VI = {"mcu": "vi điều khiển", "power": "nguồn", "sensor": "cảm biến", "actuator": "cơ cấu chấp hành",
            "module": "module", "load": "tải"}
_PIN_FILL = {"power": "#d62828", "gnd": "#1a202c", "signal": "#2b6cb0"}
_ROW, _HEAD = 22, 46


@tool("draw_wiring_diagram",
      "Vẽ sơ đồ đấu dây: MCU/board, nguồn, cảm biến/cơ cấu chấp hành, chân (pin), màu dây, mức điện áp; tự kiểm tra "
      "lỗi điện (cảm biến 5 V vào GPIO 3.3 V, thiếu GND chung, quá dòng chân GPIO, quá áp, ngắn mạch). "
      "Draw wiring diagram with electrical warnings.",
      obj({"title": {"type": "string", "maxLength": 120},
           "components": {"type": "array", "minItems": 2, "maxItems": 30, "items": obj({
               "id": {"type": "string", "minLength": 1, "maxLength": 30},
               "name": {"type": "string", "maxLength": 60},
               "type": {"type": "string", "enum": list(wc.TYPES)},
               "voltage_v": {"type": "number", "description": "điện áp cấp (nguồn: điện áp ra)"},
               "logic_v": {"type": "number", "description": "mức logic I/O (mặc định = voltage_v)"},
               "supply_min_v": {"type": "number"}, "supply_max_v": {"type": "number"},
               "five_v_tolerant": {"type": "boolean"},
               "pin_max_ma": {"type": "number", "description": "dòng tối đa mỗi GPIO của MCU (mặc định 20)"},
               "draw_ma": {"type": "number", "description": "dòng tiêu thụ"},
               "max_ma": {"type": "number", "description": "dòng tối đa nguồn cấp được"},
               "pins": {"type": "array", "minItems": 1, "maxItems": 40,
                        "description": "tên chân (chuỗi) hoặc {name, v, max_ma, dir: in|out|io}; vd '3V3','GND','GPIO4'"}},
               ["id", "type", "pins"])},
           "wires": {"type": "array", "minItems": 1, "maxItems": 80, "items": obj({
               "from": {"type": "string", "description": "id.pin, vd esp.GPIO4"}, "to": {"type": "string"},
               "signal": {"type": "string", "enum": list(wc.SIGNALS)},
               "color": {"type": "string", "enum": list(wc.COLORS)}, "note": {"type": "string", "maxLength": 40},
               "direction": {"type": "string", "enum": list(wc.WIRE_DIRS),
                             "description": "chiều tín hiệu: from_to (from phát, to nhận), to_from, bidirectional; "
                                            "bỏ trống = suy từ tên chân (TRIG/IN/RX vs ECHO/OUT/TX)"},
               "current_ma": {"type": "number"}}, ["from", "to"])},
           "out_path": {"type": "string", "default": "wiring_diagram.svg"}},
          ["components", "wires"]),
      "write_workspace", "draw")
def draw_wiring_diagram(ws, components, wires, title="Sơ đồ đấu dây", out_path="wiring_diagram.svg"):
    comps, wl = wc.build_model(components, wires)
    issues = wc.check(comps, wl)
    colkey = {"power": 0, "mcu": 1}
    used = sorted({colkey.get(c.type, 2) for c in comps.values()})
    ccol = {cid: used.index(colkey.get(c.type, 2)) for cid, c in comps.items()}
    ncol = len(used)
    # pin side = towards the partner column
    partners: dict[tuple[str, str], list[int]] = {}
    for w in wl:
        partners.setdefault(w.a, []).append(ccol[w.b[0]])
        partners.setdefault(w.b, []).append(ccol[w.a[0]])
    side: dict[tuple[str, str], str] = {}
    for cid, c in comps.items():
        for pn in c.pins:
            ps = partners.get((cid, pn))
            mine = ccol[cid]
            if ps:
                left = sum(1 for x in ps if x < mine)
                right = len(ps) - left
                side[(cid, pn)] = "l" if left > right else "r"
            else:
                side[(cid, pn)] = "r" if mine == 0 or (0 < mine < ncol - 1) else ("l" if mine == ncol - 1 and ncol > 1 else "r")
    order = {(cid, s): [pn for pn in c.pins if side[(cid, pn)] == s] for cid, c in comps.items() for s in "lr"}
    sub = {}
    for cid, c in comps.items():
        bits = [_TYPE_VI.get(c.type, c.type)]
        if c.voltage_v is not None:
            bits.append(f"{fnum(c.voltage_v)} V")
        if c.logic_v is not None and c.logic_v != c.voltage_v:
            bits.append(f"logic {fnum(c.logic_v)} V")
        sub[cid] = " · ".join(bits)
    # sizes
    geo: dict[str, dict] = {}
    for cid, c in comps.items():
        wl_ = max([text_w(p, 11) for p in order[(cid, "l")]] or [0])
        wr_ = max([text_w(p, 11) for p in order[(cid, "r")]] or [0])
        hw = max(text_w(c.name, 13, True), text_w(sub[cid], 10))
        geo[cid] = {"w": max(hw + 28, wl_ + wr_ + 46, 130),
                    "h": _HEAD + max(len(order[(cid, "l")]), len(order[(cid, "r")]), 1) * _ROW + 6}
    cols: list[list[str]] = [[] for _ in used]
    for cid in comps:
        cols[ccol[cid]].append(cid)
    col_w = [max(geo[c]["w"] for c in col) for col in cols]
    slots = [0] * (ncol + 1)
    for w in wl:
        sa, sb = side[w.a], side[w.b]
        ga = ccol[w.a[0]] + (1 if sa == "r" else 0)
        gb = ccol[w.b[0]] + (1 if sb == "r" else 0)
        slots[ga] += 1
        if gb != ga:
            slots[gb] += 1
    gap_w = [max(70 if g in (0, ncol) else 130, slots[g] * 8 + 60) for g in range(ncol + 1)]
    x = float(MARGIN)
    gaps_x, col_x = [], []
    for g in range(ncol + 1):
        gaps_x.append(x + gap_w[g] / 2)
        x += gap_w[g]
        if g < ncol:
            col_x.append(x)
            x += col_w[g]
    total_w = max(x + MARGIN, 700)
    vgap = 34

    def place_y(y0):
        node_top = y0
        hs = [sum(geo[c]["h"] for c in col) + vgap * (len(col) - 1) for col in cols]
        maxh = max(hs)
        for ci, col in enumerate(cols):
            y = node_top + (maxh - hs[ci]) / 2
            for cid in col:
                geo[cid].update(x=col_x[ci], y=y, w=col_w[ci])
                y += geo[cid]["h"] + vgap
        return node_top, maxh

    def ports():
        out = {}
        for (cid, s), pins in order.items():
            gx = geo[cid]
            for i, pn in enumerate(pins):
                out[(cid, pn)] = (gx["x"] + (gx["w"] if s == "r" else 0), gx["y"] + _HEAD + i * _ROW + _ROW / 2)
        return out

    y0 = 70.0
    for attempt in range(2):
        node_top, maxh = place_y(y0 + 8)
        pp = ports()
        for _ in range(2):  # reorder pins by the mean y of their partners, then recompute ports
            for (cid, s), pins in order.items():
                def key(pn, cid=cid, s=s):
                    ys = [pp[w.b if w.a == (cid, pn) else w.a][1] for w in wl if (cid, pn) in (w.a, w.b)]
                    return sum(ys) / len(ys) if ys else pp[(cid, pn)][1]
                pins.sort(key=key)
            pp = ports()
        edges = []
        for w in wl:
            sa, sb = side[w.a], side[w.b]
            edges.append({"ax": pp[w.a][0], "ay": pp[w.a][1], "ag": ccol[w.a[0]] + (1 if sa == "r" else 0),
                          "bx": pp[w.b][0], "by": pp[w.b][1], "bg": ccol[w.b[0]] + (1 if sb == "r" else 0)})
        lane_top, lane_bot = node_top - 8, node_top + maxh + 12
        routes = svg.route_edges(edges, gaps_x, lane_top, lane_bot, spacing=8)
        miny = min([p[1] for r in routes for p in r] + [lane_top])
        if miny < 58 and attempt == 0:
            y0 += 64 - miny
            continue
        break
    cv = Canvas(title, f"{len(comps)} linh kiện, {len(wl)} dây, {sum(i.sev == 'error' for i in issues)} lỗi điện")
    _title(cv, title, "Điện áp/mức logic ghi trên dây; số trong vòng tròn tham chiếu mục kiểm tra điện bên dưới")
    placer = Placer()
    placer.block((0, 0, total_w, 54))
    # voltage per wire
    uf, groups = wc.nets(comps, wl)
    net_v = {}
    for root, mem in groups.items():
        vs = sorted({round(v, 1) for _, _, v in wc.net_sources(comps, mem)})
        net_v[root] = vs[0] if len(vs) == 1 else None
    bad: dict[int, str] = {}
    for it in issues:
        for wi in it.wires:
            if it.sev == "error" or (it.sev == "warn" and bad.get(wi) != "error"):
                bad[wi] = it.sev
    for i, (w, r) in enumerate(zip(wl, routes)):
        halo = {"error": "#e53e3e", "warn": "#dd6b20"}.get(bad.get(i), "#1a202c")
        cv.poly(r, halo, 5.4, None, round_corners=5, opacity=0.9 if i in bad else 0.55)
    for i, (w, r) in enumerate(zip(wl, routes)):
        cv.poly(r, wc.COLORS.get(w.color, "#888"), 2.8, None, round_corners=5)
    for cid, c in comps.items():
        g = geo[cid]
        accent = {"mcu": "#2b6cb0", "power": "#c53030", "sensor": "#2f855a", "actuator": "#b7791f",
                  "module": "#6b46c1", "load": "#b7791f"}.get(c.type, MUTED)
        cv.rect(g["x"], g["y"], g["w"], g["h"], "#ffffff", accent, 1.8, rx=8)
        cv.rect(g["x"], g["y"], g["w"], _HEAD - 6, _tint(accent, 0.88), "none", 0, rx=8)
        cv.text(g["x"] + g["w"] / 2, g["y"] + 18, c.name, 13, "middle", "bold")
        cv.text(g["x"] + g["w"] / 2, g["y"] + 33, sub[cid], 10, "middle", fill=MUTED)
        placer.block((g["x"], g["y"], g["x"] + g["w"], g["y"] + g["h"]))
        for s in "lr":
            for pn in order[(cid, s)]:
                px, py = pp[(cid, pn)]
                tx = px + 9 if s == "l" else px - 9
                wired_ = (cid, pn) in partners
                cv.text(tx, py + 4, pn, 11, "start" if s == "l" else "end", fill=INK if wired_ else MUTED)
                cv.circle(px, py, 4.6, _PIN_FILL[c.pins[pn].kind] if wired_ else "#ffffff", _PIN_FILL[c.pins[pn].kind], 1.6)
    for i, (w, r) in enumerate(zip(wl, routes)):
        v = net_v.get(uf.find(w.a)) if w.signal in ("power",) else (None if w.signal == "gnd" else
            (comps[w.a[0]].level if comps[w.a[0]].level is not None else comps[w.b[0]].level))
        txt = " ".join(x for x in ((f"{fnum(v)} V" if v is not None else ""), w.note) if x)
        if not txt:
            continue
        box = placer.place_on_path(r, text_w(txt, 10) + 8, 16, [x for j, x in enumerate(routes) if j != i])
        placer.block(box)
        cv.label((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, txt, 10, color_border="#a0aec0", pad=2)
    colors = {"error": "#e53e3e", "warn": "#dd6b20", "info": "#718096"}
    for n, it in enumerate(issues, 1):
        if it.sev == "info" or not it.wires:
            continue
        r = routes[it.wires[0]]
        box = placer.place_on_path(r, 18, 18, [x for j, x in enumerate(routes) if j != it.wires[0]])
        placer.block(box)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        cv.circle(cx, cy, 8.5, colors[it.sev], "#ffffff", 1.5)
        cv.text(cx, cy + 3.8, str(n), 10.5, "middle", "bold", "#ffffff")
    # legend + issue list
    seen, leg = set(), []
    for w in wl:
        k = (w.color, w.signal)
        if k not in seen:
            seen.add(k)
            leg.append({"kind": "line", "color": wc.COLORS.get(w.color, "#888"),
                        "label": f"dây {wc.VI['vi'].get(w.color, w.color)}: {_SIG_VI.get(w.signal, w.signal)}"})
    kinds = {p.kind for c in comps.values() for p in c.pins.values()}
    leg += [{"kind": "dot", "color": _PIN_FILL[k], "fill": _PIN_FILL[k], "label": lab}
            for k, lab in (("power", "chân nguồn"), ("gnd", "chân GND"), ("signal", "chân tín hiệu")) if k in kinds]
    leg += [{"kind": "dot", "color": "#e53e3e", "fill": "#e53e3e", "label": "lỗi điện"}] if any(i.sev == "error" for i in issues) else []
    leg += [{"kind": "dot", "color": "#dd6b20", "fill": "#dd6b20", "label": "cảnh báo"}] if any(i.sev == "warn" for i in issues) else []
    ly = lane_bot + 16 + (12 * max(0, len(routes) and 1))
    lh = svg.legend(cv, MARGIN, ly, leg, total_w - 2 * MARGIN)
    y = ly + lh + 14
    ne, nw = sum(i.sev == "error" for i in issues), sum(i.sev == "warn" for i in issues)
    cv.text(MARGIN, y + 12, f"Kiểm tra điện: {ne} lỗi, {nw} cảnh báo" if issues else "Kiểm tra điện: không phát hiện lỗi theo các quy tắc đã kiểm", 13, weight="bold",
            fill="#c53030" if ne else (INK if issues else "#2f855a"))
    y += 24
    for n, it in enumerate(issues, 1):
        lines_ = wrap(it.msg, total_w - 2 * MARGIN - 34, 11.5)
        cv.circle(MARGIN + 9, y + 8, 8.5, colors[it.sev], "#ffffff", 1.5)
        cv.text(MARGIN + 9, y + 11.8, str(n), 10.5, "middle", "bold", "#ffffff")
        cv.lines(MARGIN + 28, y + 1, lines_, 11.5, lh=14.5)
        y += max(1, len(lines_)) * 14.5 + 7
    cv.text(MARGIN, y + 12, "Kiểm tra theo dữ liệu khai báo (heuristic); không thay thế rà soát sơ đồ nguyên lý và datasheet.", 10, fill=MUTED, italic=True)
    path = _save(ws, cv, total_w, y + 30, out_path)
    top = "; ".join((i.msg if len(i.msg) <= 170 else i.msg[:167] + "…") for i in [x for x in issues if x.sev != "info"][:4])
    summ = (f"Đã vẽ sơ đồ đấu dây: {len(comps)} linh kiện, {len(wl)} dây → {path}. Kiểm tra điện: {ne} lỗi, {nw} cảnh báo."
            + (f" {top}." if top else "")
            + f" Giả định: mức logic = logic_v hoặc voltage_v; giới hạn GPIO mặc định {wc.DEFAULT_PIN_MAX_MA:g} mA nếu không khai báo pin_max_ma.")
    return ToolResult(True, summ, [path], {"components": len(comps), "wires": len(wl), "errors": ne, "warnings": nw,
                                           "issues": [{"severity": i.sev, "message": i.msg} for i in issues]})


# ============================================================================= MQTT topic tree
class _TNode:
    def __init__(self, name: str, depth: int):
        self.name, self.depth = name, depth
        self.children: dict[str, "_TNode"] = {}
        self.entry: dict | None = None
        self.path = ""
        self.y = 0.0
        self.w = 0.0


def lint_topic(t: str) -> list[str]:
    out = []
    if t.startswith("/"):
        out.append("bắt đầu bằng '/' tạo cấp rỗng đầu tiên")
    if t.endswith("/"):
        out.append("kết thúc bằng '/' tạo cấp rỗng cuối")
    if "//" in t:
        out.append("chứa cấp rỗng '//'")
    if " " in t:
        out.append("chứa khoảng trắng")
    if "+" in t or "#" in t:
        out.append("chứa wildcard (+/#) — không hợp lệ cho topic publish")
    if any(c.isupper() for c in t):
        out.append("có chữ hoa (topic phân biệt hoa/thường, nên dùng chữ thường)")
    if t.count("/") + 1 > 7:
        out.append(f"quá sâu ({t.count('/') + 1} cấp, nên ≤ 7)")
    if t.startswith("$"):
        out.append("bắt đầu bằng '$' (dành cho broker, vd $SYS)")
    if any(ord(c) > 127 for c in t):
        out.append("chứa ký tự không phải ASCII")
    return out


@tool("draw_mqtt_topic_tree",
      "Vẽ cây topic MQTT từ danh sách topic (có thể kèm QoS/retained/ghi chú) và tô sáng topic khớp các subscription "
      "(wildcard + #); lint thiết kế topic. Draw MQTT topic tree SVG.",
      obj({"title": {"type": "string", "maxLength": 120},
           "topics": {"type": "array", "minItems": 1, "maxItems": 200, "items": {},
                      "description": "chuỗi 'a/b/c' hoặc {topic, qos, retained, note}"},
           "subscriptions": {"type": "array", "maxItems": 6, "items": {"type": "string"},
                             "description": "filter có + hoặc #, vd site1/+/temperature"},
           "out_path": {"type": "string", "default": "mqtt_topic_tree.svg"}}, ["topics"]),
      "write_workspace", "draw")
def draw_mqtt_topic_tree(ws, topics, subscriptions=None, title="Cây topic MQTT", out_path="mqtt_topic_tree.svg"):
    entries = []
    for t in topics:
        e = {"topic": t} if isinstance(t, str) else dict(t)
        if not isinstance(e.get("topic"), str):
            raise ValueError("mỗi topic cần là chuỗi hoặc object có khoá 'topic'")
        e["topic"] = e["topic"].strip()
        entries.append(e)
    subs = list(subscriptions or [])
    for f in subs:
        why = valid_filter(f)
        if why:
            raise ValueError(f"subscription '{f}' không hợp lệ: {why}")
    lints: list[str] = []
    root = _TNode("broker", 0)
    n_end = 0
    for e in entries:
        t = e["topic"]
        if not t:
            raise ValueError("có topic rỗng")
        for msg in lint_topic(t):
            lints.append(f"{t}: {msg}")
        cur = root
        for i, part in enumerate(t.split("/")):
            nm = part if part else "(rỗng)"
            cur = cur.children.setdefault(nm, _TNode(nm, i + 1))
        if cur.entry is None:
            n_end += 1
        cur.entry = e
        cur.path = t
    # layout
    slot = [0]

    def assign(n: _TNode) -> None:
        if not n.children:
            n.y = slot[0] * 30 + 15
            slot[0] += 1
            return
        for c in n.children.values():
            assign(c)
        ys = [c.y for c in n.children.values()]
        n.y = (ys[0] + ys[-1]) / 2
    assign(root)
    nodes: list[_TNode] = []

    def walk(n: _TNode) -> None:
        nodes.append(n)
        for c in n.children.values():
            walk(c)
    walk(root)
    maxd = max(n.depth for n in nodes)
    for n in nodes:
        n.w = text_w(n.name, 11.5, bool(n.entry)) + 20
    cw = [max(n.w for n in nodes if n.depth == d) for d in range(maxd + 1)]
    cx = []
    x = float(MARGIN)
    for d in range(maxd + 1):
        cx.append(x)
        x += cw[d] + 38
    def ann(n):
        e = n.entry or {}
        bits = []
        if e.get("qos") is not None:
            bits.append(f"QoS {e['qos']}")
        if e.get("retained"):
            bits.append("retained")
        if e.get("note"):
            bits.append(str(e["note"]))
        return " · ".join(bits)
    matches = {n.path: [k for k, f in enumerate(subs) if mqtt_match(f, n.path)] for n in nodes if n.entry}
    ann_w = 0.0
    for n in nodes:
        if n.entry and not n.children:
            a = ann(n)
            ann_w = max(ann_w, min(text_w(a, 10), 300) + 8 + 10 * len(matches.get(n.path, [])))
    top = 70.0
    total_w = max(x - 38 + ann_w + MARGIN + 14, 560)
    cv = Canvas(title, f"{len(entries)} topic")
    _title(cv, title, f"{n_end} topic, tối đa {maxd} cấp" + (f"; {len(subs)} subscription được tô sáng" if subs else ""))
    # connectors
    def edge_pts(p: _TNode, c: _TNode):
        px, cxx = cx[p.depth] + cw[p.depth], cx[c.depth]
        mx = px + 19
        return [(px, top + p.y), (mx, top + p.y), (mx, top + c.y), (cxx, top + c.y)]
    for n in nodes:
        for c in n.children.values():
            cv.poly(edge_pts(n, c), "#a0aec0", 1.4, round_corners=5)
    for k, f in enumerate(subs):
        col = SERIES[k % len(SERIES)]
        hit = {p for p, ks in matches.items() if k in ks}
        def paint(n: _TNode, prefix=()):
            on = False
            for c in n.children.values():
                if paint(c):
                    cv.poly(edge_pts(n, c), col, 2.6, opacity=0.85, round_corners=5)
                    on = True
            return on or (n.entry is not None and n.path in hit)
        paint(root)
    for n in nodes:
        bx, by, bh = cx[n.depth], top + n.y - 11, 22
        ms = matches.get(n.path, [])
        stroke = SERIES[ms[0] % len(SERIES)] if ms else ("#2d3748" if n.depth == 0 else ("#2b6cb0" if n.entry else "#a0aec0"))
        fill = "#2d3748" if n.depth == 0 else (_tint(stroke, 0.88) if n.entry else "#f7fafc")
        cv.rect(bx, by, cw[n.depth], bh, fill, stroke, 2.0 if ms else 1.3, rx=6)
        cv.text(bx + cw[n.depth] / 2, by + 15, n.name, 11.5, "middle", "bold" if n.entry else "normal",
                "#ffffff" if n.depth == 0 else INK)
        if n.entry and not n.children:
            ax = bx + cw[n.depth] + 8
            for k in ms:
                cv.circle(ax + 4, by + 11, 4, SERIES[k % len(SERIES)], "#ffffff", 1)
                ax += 10
            a = ann(n)
            while a and text_w(a, 10) > 300:
                a = a[:-2]
            if a:
                cv.text(ax, by + 15, a + ("…" if a != ann(n) else ""), 10, fill=MUTED)
    ly = top + slot[0] * 30 + 10
    leg = [{"kind": "box", "color": "#2b6cb0", "fill": _tint("#2b6cb0", 0.88), "label": "topic (có thể publish)"},
           {"kind": "box", "color": "#a0aec0", "fill": "#f7fafc", "label": "cấp trung gian"}]
    leg += [{"kind": "line", "color": SERIES[k % len(SERIES)],
             "label": f"subscribe {f} → {sum(k in v for v in matches.values())} topic"} for k, f in enumerate(subs)]
    lh = svg.legend(cv, MARGIN, ly, leg, total_w - 2 * MARGIN)
    y = ly + lh + 10
    if lints:
        cv.text(MARGIN, y + 12, f"Lint thiết kế topic ({len(lints)})", 12, weight="bold", fill="#c05621")
        y += 20
        for ln in lints[:6]:
            for w_ in wrap(ln, total_w - 2 * MARGIN - 12, 11):
                cv.text(MARGIN + 8, y + 10, w_, 11, fill=INK)
                y += 14
        if len(lints) > 6:
            cv.text(MARGIN + 8, y + 10, f"… và {len(lints) - 6} cảnh báo khác", 11, fill=MUTED)
            y += 14
    path = _save(ws, cv, total_w, y + 24, out_path)
    unmatched = [subs[k] for k in range(len(subs)) if not any(k in v for v in matches.values())]
    summ = (f"Đã vẽ cây topic: {n_end} topic, {maxd} cấp → {path}." +
            "".join(f" Filter '{f}' khớp {sum(k in v for v in matches.values())} topic." for k, f in enumerate(subs)) +
            (f" Không khớp topic nào: {', '.join(unmatched)}." if unmatched else "") +
            (f" Lint: {len(lints)} cảnh báo, ví dụ: {lints[0]}." if lints else " Lint: không có cảnh báo."))
    return ToolResult(True, summ, [path], {"topics": n_end, "depth": maxd, "lint": lints,
                                           "matches": {f: sum(k in v for v in matches.values()) for k, f in enumerate(subs)}})


# ============================================================================= sequence diagram
@tool("draw_sequence_diagram",
      "Vẽ sơ đồ trình tự (sequence) giữa các thành phần: thiết bị, broker, CSMS, app... (vd luồng OCPP/MQTT). "
      "Draw sequence/timing diagram SVG.",
      obj({"title": {"type": "string", "maxLength": 120},
           "participants": {"type": "array", "minItems": 2, "maxItems": 10, "items": {},
                            "description": "chuỗi hoặc {id, label}"},
           "messages": {"type": "array", "minItems": 1, "maxItems": 60, "items": obj({
               "from": {"type": "string"}, "to": {"type": "string"}, "text": {"type": "string", "maxLength": 200},
               "style": {"type": "string", "enum": ["sync", "reply", "async"]},
               "note": {"type": "string", "maxLength": 200, "description": "ghi chú (cần 'over' = id)"},
               "over": {"type": "string"}}),
               "description": "thông điệp {from,to,text,style} hoặc ghi chú {note, over}"},
           "numbered": {"type": "boolean", "default": True},
           "out_path": {"type": "string", "default": "sequence_diagram.svg"}}, ["participants", "messages"]),
      "write_workspace", "draw")
def draw_sequence_diagram(ws, participants, messages, title="Sơ đồ trình tự", numbered=True,
                          out_path="sequence_diagram.svg"):
    parts = []
    for p in participants:
        d = {"id": p, "label": p} if isinstance(p, str) else dict(p)
        if not d.get("id"):
            raise ValueError("participant cần id")
        d.setdefault("label", d["id"])
        parts.append(d)
    ids = [p["id"] for p in parts]
    if len(set(ids)) != len(ids):
        raise ValueError("id participant bị trùng")
    pw = [text_w(p["label"], 12, True) + 26 for p in parts]
    items = []
    num = 0
    for k, m in enumerate(messages):
        if m.get("note"):
            if m.get("over") not in ids:
                raise ValueError(f"ghi chú #{k + 1}: 'over' phải là một trong {ids}")
            items.append({"kind": "note", "i": ids.index(m["over"]), "lines": wrap(m["note"], 220, 11)})
            continue
        if m.get("from") not in ids or m.get("to") not in ids:
            raise ValueError(f"thông điệp #{k + 1}: from/to phải thuộc {ids} (nhận {m.get('from')!r}→{m.get('to')!r})")
        if not m.get("text"):
            raise ValueError(f"thông điệp #{k + 1} thiếu text")
        num += 1
        txt = f"{num}. {m['text']}" if numbered else m["text"]
        i, j = ids.index(m["from"]), ids.index(m["to"])
        items.append({"kind": "msg", "i": i, "j": j, "style": m.get("style") or "sync",
                      "lines": wrap(txt, 200 if i == j else 270, 11.5)})
    D = [(pw[i] + pw[i + 1]) / 2 + 26 for i in range(len(parts) - 1)]
    msgs = [it for it in items if it["kind"] == "msg"]
    for it in sorted(msgs, key=lambda it: abs(it["i"] - it["j"])):
        lw = max(text_w(l, 11.5) for l in it["lines"])
        a, b = sorted((it["i"], it["j"]))
        if a == b:
            if a < len(D):
                D[a] = max(D[a], lw + 64)
            continue
        need = lw + 30
        have = sum(D[a:b])
        if have < need:
            for k in range(a, b):
                D[k] += (need - have) / (b - a)
    xs = [MARGIN + pw[0] / 2]
    for d in D:
        xs.append(xs[-1] + d)
    selfw = max([text_w(l, 11.5) + 50 for it in msgs if it["i"] == it["j"] and it["i"] == len(parts) - 1 for l in it["lines"]] + [0])
    total_w = max(xs[-1] + max(pw[-1] / 2, selfw) + MARGIN, 520)
    cv = Canvas(title, f"{len(parts)} thành phần, {len(msgs)} thông điệp")
    _title(cv, title, "Thời gian đi từ trên xuống dưới")
    top = 62.0
    row = top + 30 + 20
    body_start = top + 30
    styles = {"sync": ("#2b6cb0", None, 1.8), "reply": ("#4a5568", "6 4", 1.6), "async": ("#c05621", None, 1.8)}
    rows_y = []
    for it in items:
        if it["kind"] == "note":
            h = len(it["lines"]) * 13.5 + 12
            rows_y.append((row, h))
            row += h + 14
        else:
            nl = len(it["lines"])
            if it["i"] == it["j"]:
                h = max(nl * 14, 22) + 18
            else:
                h = nl * 14 + 24
            rows_y.append((row, h))
            row += h + 4
    bottom = row + 6
    for i, p in enumerate(parts):  # lifelines
        cv.line(xs[i], body_start, xs[i], bottom, "#a0aec0", 1.2, "5 4")
    for (y, h), it in zip(rows_y, items):
        if it["kind"] == "note":
            w = max(text_w(l, 11) for l in it["lines"]) + 16
            nx = min(max(xs[it["i"]], MARGIN + w / 2), total_w - MARGIN - w / 2)
            cv.rect(nx - w / 2, y, w, h, "#fffbe6", "#d69e2e", 1.2, rx=3)
            cv.lines(nx, y + 6, it["lines"], 11, "middle", lh=13.5)
            continue
        col, dash, sw = styles[it["style"]]
        nl = len(it["lines"])
        if it["i"] == it["j"]:
            x0, ay = xs[it["i"]], y + 8
            cv.poly([(x0, ay), (x0 + 34, ay), (x0 + 34, ay + 18), (x0 + 3, ay + 18)], col, sw, dash, arrow=True, round_corners=4)
            cv.lines(x0 + 44, ay - 2 + (max(nl * 14, 22) - nl * 14) / 2, it["lines"], 11.5, lh=14)
        else:
            ay = y + nl * 14 + 10
            xa, xb = xs[it["i"]], xs[it["j"]]
            cv.line(xa, ay, xb - (6 if xb > xa else -6), ay, col, sw, dash)
            cv.poly([(xb - (10 if xb > xa else -10), ay), (xb, ay)], col, sw, None, arrow=True)
            lw_ = max(text_w(l, 11.5) for l in it["lines"]) + 8
            cv.rect((xa + xb) / 2 - lw_ / 2, y + 1, lw_, nl * 14 + 2, "#ffffff", "none", 0, opacity=0.92)
            cv.lines((xa + xb) / 2, y + 2, it["lines"], 11.5, "middle", lh=14)
    for y0_ in (top, bottom):
        for i, p in enumerate(parts):
            cv.rect(xs[i] - pw[i] / 2, y0_, pw[i], 30, "#ebf4ff", "#2b6cb0", 1.5, rx=6)
            cv.text(xs[i], y0_ + 19.5, p["label"], 12, "middle", "bold")
    used = {it["style"] for it in msgs}
    leg = [{"kind": k2, "color": styles[s][0], "label": lab} for s, k2, lab in
           (("sync", "line", "yêu cầu / gọi (sync)"), ("reply", "dash", "phản hồi"), ("async", "line", "bất đồng bộ / sự kiện")) if s in used]
    lh = svg.legend(cv, MARGIN, bottom + 44, leg, total_w - 2 * MARGIN) if leg else 0
    path = _save(ws, cv, total_w, bottom + 44 + lh + 14, out_path)
    return ToolResult(True, f"Đã vẽ sơ đồ trình tự: {len(parts)} thành phần, {len(msgs)} thông điệp → {path}. "
                            "Hướng mũi tên = from→to; thứ tự từ trên xuống là thứ tự thời gian (không phản ánh độ trễ thật).",
                      [path], {"participants": len(parts), "messages": len(msgs)})


# ============================================================================= telemetry chart
def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    try:
        f = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _epoch(v):
    """Epoch seconds from ISO-8601 string / number; None if unparsable. Naive timestamps are taken as UTC."""
    f = _num(v)
    if f is not None:
        return f
    try:
        d = datetime.fromisoformat(str(v).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


def load_table(ws, path: str) -> list[dict]:
    text = read_text(ws, path)
    rows: list[dict] = []
    if text.lstrip().startswith(("{", "[")):
        for i, ln in enumerate(text.splitlines(), 1):
            if ln.strip():
                try:
                    r = json.loads(ln)
                except ValueError as e:
                    raise ValueError(f"{path} dòng {i}: JSON lỗi ({e})")
                if isinstance(r, dict):
                    rows.append(r)
    else:
        rows = [dict(r) for r in csv.DictReader(io.StringIO(text))]
    if not rows:
        raise ValueError(f"{path}: không có dòng dữ liệu")
    return rows


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / max(1, n)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    t = math.ceil(lo / step - 1e-9) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


_TSTEPS = [60, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 172800, 604800, 2592000]


def _time_ticks(t0: float, t1: float, n: int = 6) -> tuple[list[float], str]:
    span = max(t1 - t0, 1.0)
    step = next((s for s in _TSTEPS if span / s <= n), _TSTEPS[-1])
    t = math.ceil(t0 / step) * step
    out = []
    while t <= t1 + 1e-6:
        out.append(t)
        t += step
    fmt_ = "%H:%M" if step < 86400 else "%m-%d"
    return out, fmt_ if span <= 2 * 86400 or step >= 86400 else "%m-%d %H:%M"


def _robust_flags(ys: list[float], z: float = 6.0) -> set[int]:
    n = len(ys)
    if n < 20:
        return set()
    s = sorted(ys)
    med = s[n // 2]
    mad = sorted(abs(y - med) for y in ys)[n // 2]
    sd = 1.4826 * mad
    if sd <= 1e-12:
        return set()
    return {i for i, y in enumerate(ys) if abs(y - med) / sd > z}


@tool("draw_telemetry_chart",
      "Vẽ biểu đồ đường từ telemetry CSV/JSONL trong workspace (mỗi trường một khung), ngưỡng là đường đứt nét, "
      "điểm bất thường (robust-z>6 hoặc vượt ngưỡng) đánh dấu đỏ. Draw telemetry line chart SVG.",
      obj({"input_path": {"type": "string", "description": "CSV/JSONL trong workspace, có cột thời gian"},
           "y_fields": {"type": "array", "minItems": 1, "maxItems": 4, "items": {"type": "string"}},
           "x_field": {"type": "string", "description": "cột thời gian (mặc định tự tìm ts/timestamp/time)"},
           "device_id": {"type": "string", "description": "chỉ vẽ 1 thiết bị"},
           "thresholds": {"type": "array", "maxItems": 8, "items": obj({
               "field": {"type": "string"}, "value": {"type": "number"}, "label": {"type": "string", "maxLength": 40},
               "kind": {"type": "string", "enum": ["max", "min"], "default": "max"}}, ["field", "value"])},
           "mark_anomalies": {"type": "boolean", "default": True},
           "max_points": {"type": "integer", "minimum": 50, "maximum": 5000, "default": 800},
           "title": {"type": "string", "maxLength": 120},
           "out_path": {"type": "string", "default": "telemetry_chart.svg"}}, ["input_path", "y_fields"]),
      "read_file", "draw")
def draw_telemetry_chart(ws, input_path, y_fields, x_field=None, device_id=None, thresholds=None,
                         mark_anomalies=True, max_points=800, title="", out_path="telemetry_chart.svg"):
    rows = load_table(ws, input_path)
    cols = list(rows[0].keys())
    for cand in ([x_field] if x_field else ["ts", "timestamp", "time", "datetime", "t", "date"]):
        if cand and cand in cols:
            x_field = cand
            break
    else:
        if x_field:
            raise ValueError(f"không có cột thời gian '{x_field}'; cột có: {', '.join(cols[:20])}")
        x_field = None
    numeric = [c for c in cols if sum(_num(r.get(c)) is not None for r in rows[:200]) >= 0.5 * min(len(rows), 200)]
    for f in y_fields:
        if f not in cols:
            raise ValueError(f"không có cột '{f}'; cột số có: {', '.join(numeric[:20])}")
        if f not in numeric:
            raise ValueError(f"cột '{f}' không phải số")
    if device_id is not None:
        rows = [r for r in rows if str(r.get("device_id")) == device_id]
        if not rows:
            raise ValueError(f"không có dòng nào của device_id '{device_id}'")
    thr = [dict(t) for t in (thresholds or [])]
    for t in thr:
        if t["field"] not in y_fields:
            raise ValueError(f"ngưỡng cho '{t['field']}' không nằm trong y_fields {y_fields}")
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(str(r.get("device_id", "")) if "device_id" in r else "", []).append(r)
    note = ""
    gkeys = sorted(groups)
    if len(gkeys) > 6:
        note = f"Chỉ vẽ 6/{len(gkeys)} thiết bị đầu tiên."
        gkeys = gkeys[:6]
    time_axis = x_field is not None and all(_epoch(rows[k].get(x_field)) is not None for k in range(min(5, len(rows))))
    series: dict[tuple[str, str], list[tuple[float, float, bool]]] = {}
    stats: dict[str, dict] = {}
    for f in y_fields:
        stats[f] = {"n": 0, "anomalies": 0, "threshold_exceed": 0}
    xmin, xmax = 1e30, -1e30
    for g in gkeys:
        for f in y_fields:
            pts = []
            for i, r in enumerate(groups[g]):
                y = _num(r.get(f))
                x = _epoch(r.get(x_field)) if time_axis else float(i)
                if y is None or x is None:
                    continue
                pts.append((x, y))
            pts.sort()
            flags = _robust_flags([p[1] for p in pts]) if mark_anomalies else set()
            out = []
            for i, (x, y) in enumerate(pts):
                bad = i in flags
                for t in thr:
                    if t["field"] == f and ((t.get("kind", "max") == "max" and y > t["value"]) or
                                            (t.get("kind") == "min" and y < t["value"])):
                        bad = bad or mark_anomalies
                        stats[f]["threshold_exceed"] += 1
                out.append((x, y, bad))
                stats[f]["anomalies"] += bad
            stats[f]["n"] += len(out)
            if len(out) > max_points:  # min/max bucket downsampling keeps spikes
                bsz = len(out) / max_points * 2
                keep, i = [], 0.0
                while int(i) < len(out):
                    b = out[int(i): max(int(i) + 1, int(i + bsz))]
                    mn, mx = min(b, key=lambda p: p[1]), max(b, key=lambda p: p[1])
                    keep += sorted({id(p): p for p in (b[0], mn, mx, b[-1], *[p for p in b if p[2]])}.values(), key=lambda p: p[0])
                    i += bsz
                out = keep
            series[(g, f)] = out
            if out:
                xmin, xmax = min(xmin, out[0][0]), max(xmax, out[-1][0])
    if xmin >= xmax:
        raise ValueError("không có điểm dữ liệu số hợp lệ để vẽ")
    PW, PH, LM, RM, GAP = 780, 150, 74, 28, 56
    top = 74.0
    total_w = LM + PW + RM
    total_h = top + len(y_fields) * (PH + GAP) + 50
    multi = len(gkeys) > 1
    cv = Canvas(title or "Biểu đồ telemetry", f"{input_path}: {', '.join(y_fields)}")
    _title(cv, title or f"Telemetry: {', '.join(y_fields)}",
           f"Nguồn: {input_path}" + (f" · thiết bị: {device_id}" if device_id else "") + (" · trục thời gian UTC (ts không có múi giờ coi là UTC)" if time_axis else " · trục x = số thứ tự mẫu"))
    xt, xfmt = _time_ticks(xmin, xmax) if time_axis else ([v for v in _nice_ticks(xmin, xmax, 6)], "")
    for pi, f in enumerate(y_fields):
        py = top + pi * (PH + GAP)
        allv = [p[1] for g in gkeys for p in series[(g, f)]] or [0.0]
        tvals = [t["value"] for t in thr if t["field"] == f]
        lo, hi = min(allv + tvals), max(allv + tvals)
        pad = (hi - lo) * 0.08 or 1.0
        lo, hi = lo - pad, hi + pad
        yt = _nice_ticks(lo, hi, 4)
        def X(x): return LM + (x - xmin) / (xmax - xmin) * PW
        def Y(y): return py + PH - (y - lo) / (hi - lo) * PH
        cv.rect(LM, py, PW, PH, "#fbfdff", "#cbd5e0", 1)
        for v in yt:
            cv.line(LM, Y(v), LM + PW, Y(v), "#e2e8f0", 1)
            cv.text(LM - 6, Y(v) + 3.5, fnum(v, 3), 10, "end", fill=MUTED)
        for v in xt:
            cv.line(X(v), py, X(v), py + PH, "#edf2f7", 1)
            lab = datetime.fromtimestamp(v, timezone.utc).strftime(xfmt) if time_axis else fnum(v)
            cv.text(X(v), py + PH + 14, lab, 10, "middle", fill=MUTED)
        allf = [p for g in gkeys for p in series[(g, f)]]
        mean = sum(p[1] for p in allf) / len(allf) if allf else float("nan")
        st = stats[f]
        cv.text(LM, py - 10, f, 13, weight="bold")
        cv.text(LM + PW, py - 10, f"n={st['n']} · min {fnum(min(allv), 3)} · TB {fnum(mean, 3)} · max {fnum(max(allv), 3)}"
                + (f" · bất thường {st['anomalies']}" if mark_anomalies else ""), 10.5, "end", fill=MUTED)
        placer = Placer()
        for ti, t in enumerate([t for t in thr if t["field"] == f]):
            ty = Y(t["value"])
            col = "#c53030" if t.get("kind", "max") == "max" else "#b7791f"
            cv.line(LM, ty, LM + PW, ty, col, 1.5, "7 4")
            lab = t.get("label") or f"{'ngưỡng trên' if t.get('kind', 'max') == 'max' else 'ngưỡng dưới'} {fnum(t['value'], 3)}"
            w_ = text_w(lab, 10) + 8
            cand = [(LM + PW - 4 - w_ / 2, ty + dy) for dy in (-9, 9, -22, 22)]
            for cxp, cyp in cand:
                r_ = (cxp - w_ / 2, cyp - 8, cxp + w_ / 2, cyp + 8)
                if placer.free(r_) and py <= cyp - 8 and cyp + 8 <= py + PH:
                    placer.block(r_)
                    cv.label(cxp, cyp, lab, 10, fill=col, pad=2)
                    break
        for gi, g in enumerate(gkeys):
            col = SERIES[(gi if multi else pi) % len(SERIES)]
            pts = series[(g, f)]
            if pts:
                cv.poly([(X(p[0]), Y(p[1])) for p in pts], col, 1.3)
        for gi, g in enumerate(gkeys):
            for x, y, bad in series[(g, f)]:
                if bad:
                    cv.circle(X(x), Y(y), 3.6, "#e53e3e", "#ffffff", 1)
    ly = top + len(y_fields) * (PH + GAP) - 22
    leg = ([{"kind": "line", "color": SERIES[gi % len(SERIES)], "label": g or "dữ liệu"} for gi, g in enumerate(gkeys)] if multi
           else [{"kind": "line", "color": SERIES[pi % len(SERIES)], "label": f} for pi, f in enumerate(y_fields)])
    if thr:
        leg.append({"kind": "dash", "color": "#c53030", "label": "ngưỡng"})
    if mark_anomalies:
        leg.append({"kind": "dot", "color": "#e53e3e", "fill": "#e53e3e", "label": "bất thường (robust-z > 6 hoặc vượt ngưỡng)"})
    lh = svg.legend(cv, MARGIN, ly, leg, total_w - 2 * MARGIN)
    if note:
        cv.text(MARGIN, ly + lh + 14, note, 10.5, fill=MUTED, italic=True)
    path = _save(ws, cv, total_w, ly + lh + 30, out_path)
    parts = []
    for f in y_fields:
        st = stats[f]
        vals = [p[1] for g in gkeys for p in series[(g, f)]]
        parts.append(f"{f}: n={st['n']}, min {fnum(min(vals), 3)}, max {fnum(max(vals), 3)}, bất thường {st['anomalies']}"
                     + (f", vượt ngưỡng {st['threshold_exceed']}" if thr else ""))
    summ = (f"Đã vẽ {len(y_fields)} khung từ {input_path} → {path}. " + "; ".join(parts) + ". "
            "Điểm bất thường = robust z (MAD) > 6 trên ≥ 20 mẫu hoặc vượt ngưỡng; đây là gợi ý, chưa phải chẩn đoán. "
            + (f"Đã giảm mẫu còn ≤ {max_points} điểm/đường (giữ min/max). " if any(len(v) > 0 for v in series.values()) and
               any(stats[f]['n'] > max_points for f in y_fields) else "") + note)
    return ToolResult(True, summ, [path], {"fields": stats, "devices": gkeys, "time_axis": time_axis})


# ============================================================================= sensor placement
def _coverage(w: float, l: float, sensors: list[dict], obstacles: list[dict], step: float):
    nx, ny = max(1, int(w / step)), max(1, int(l / step))
    total = cov = multi = 0
    for iy in range(ny):
        y = (iy + 0.5) * step
        for ix in range(nx):
            x = (ix + 0.5) * step
            if any(o["x_m"] <= x <= o["x_m"] + o["w_m"] and o["y_m"] <= y <= o["y_m"] + o["h_m"] for o in obstacles):
                continue
            total += 1
            k = sum(1 for s in sensors if (x - s["x_m"]) ** 2 + (y - s["y_m"]) ** 2 <= s["radius_m"] ** 2)
            cov += k >= 1
            multi += k >= 2
    return total, cov, multi


def _auto_place(w: float, l: float, radius: float, target: float, obstacles: list[dict]) -> list[dict]:
    step = max(0.25, max(w, l) / 70)
    cells = []
    for iy in range(max(1, int(l / step))):
        for ix in range(max(1, int(w / step))):
            x, y = (ix + 0.5) * step, (iy + 0.5) * step
            if not any(o["x_m"] <= x <= o["x_m"] + o["w_m"] and o["y_m"] <= y <= o["y_m"] + o["h_m"] for o in obstacles):
                cells.append((x, y))
    cstep = max(step * 2, radius / 2)
    cands = [((ix + 0.5) * cstep, (iy + 0.5) * cstep) for iy in range(max(1, int(l / cstep))) for ix in range(max(1, int(w / cstep)))]
    cover = {c: {i for i, (x, y) in enumerate(cells) if (x - c[0]) ** 2 + (y - c[1]) ** 2 <= radius ** 2} for c in cands}
    left, out = set(range(len(cells))), []
    while len(left) > (1 - target / 100) * len(cells) and len(out) < 60:
        best = max(cands, key=lambda c: len(cover[c] & left))
        if not cover[best] & left:
            break
        out.append({"id": f"S{len(out) + 1}", "kind": "sensor", "x_m": round(best[0], 2), "y_m": round(best[1], 2), "radius_m": radius})
        left -= cover[best]
    return out


@tool("draw_sensor_placement",
      "Vẽ sơ đồ bố trí cảm biến trong phòng (lưới mét, vùng phủ theo bán kính), tính % diện tích được phủ, vùng chưa phủ, "
      "chồng phủ; hoặc tự đề xuất vị trí đạt % phủ mục tiêu. Draw sensor placement/coverage SVG.",
      obj({"title": {"type": "string", "maxLength": 120},
           "room_w_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 500, "description": "chiều rộng (trục x), mét"},
           "room_l_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 500, "description": "chiều dài (trục y), mét"},
           "sensors": {"type": "array", "maxItems": 60, "items": obj({
               "id": {"type": "string", "maxLength": 20}, "kind": {"type": "string", "maxLength": 30},
               "x_m": {"type": "number"}, "y_m": {"type": "number"},
               "radius_m": {"type": "number", "exclusiveMinimum": 0}}, ["x_m", "y_m"]),
               "description": "gốc toạ độ ở góc trên-trái; bỏ trống nếu dùng auto_radius_m"},
           "default_radius_m": {"type": "number", "exclusiveMinimum": 0, "description": "bán kính phủ mặc định"},
           "auto_radius_m": {"type": "number", "exclusiveMinimum": 0, "description": "tự đặt cảm biến với bán kính này"},
           "target_coverage_pct": {"type": "number", "minimum": 50, "maximum": 100, "default": 95},
           "obstacles": {"type": "array", "maxItems": 20, "items": obj({
               "x_m": {"type": "number"}, "y_m": {"type": "number"}, "w_m": {"type": "number", "exclusiveMinimum": 0},
               "h_m": {"type": "number", "exclusiveMinimum": 0}, "label": {"type": "string", "maxLength": 30}},
               ["x_m", "y_m", "w_m", "h_m"])},
           "out_path": {"type": "string", "default": "sensor_placement.svg"}}, ["room_w_m", "room_l_m"]),
      "write_workspace", "draw")
def draw_sensor_placement(ws, room_w_m, room_l_m, sensors=None, default_radius_m=None, auto_radius_m=None,
                          target_coverage_pct=95, obstacles=None, title="Bố trí cảm biến", out_path="sensor_placement.svg"):
    obstacles = [dict(o) for o in (obstacles or [])]
    sens = [dict(s) for s in (sensors or [])]
    warnings: list[str] = []
    auto = False
    if not sens:
        if not auto_radius_m:
            raise ValueError("cần danh sách sensors hoặc auto_radius_m để tự đề xuất vị trí")
        sens = _auto_place(room_w_m, room_l_m, auto_radius_m, target_coverage_pct, obstacles)
        auto = True
    for i, s in enumerate(sens):
        s.setdefault("id", f"S{i + 1}")
        s.setdefault("kind", "sensor")
        if s.get("radius_m") is None:
            if default_radius_m is None:
                raise ValueError(f"cảm biến {s['id']} thiếu radius_m (hoặc đặt default_radius_m)")
            s["radius_m"] = default_radius_m
        if not (0 <= s["x_m"] <= room_w_m and 0 <= s["y_m"] <= room_l_m):
            warnings.append(f"{s['id']} ({s['x_m']:g}, {s['y_m']:g}) nằm ngoài phòng {room_w_m:g}×{room_l_m:g} m")
        for o in obstacles:
            if o["x_m"] <= s["x_m"] <= o["x_m"] + o["w_m"] and o["y_m"] <= s["y_m"] <= o["y_m"] + o["h_m"]:
                warnings.append(f"{s['id']} đặt trong vật cản {o.get('label', '')}".strip())
    ids = [s["id"] for s in sens]
    if len(set(ids)) != len(ids):
        raise ValueError("id cảm biến bị trùng")
    step = max(0.05, max(room_w_m, room_l_m) / 250)
    total, cov, multi = _coverage(room_w_m, room_l_m, sens, obstacles, step)
    pct = 100 * cov / total if total else 0.0
    mpct = 100 * multi / total if total else 0.0
    if pct < target_coverage_pct and not auto:
        warnings.append(f"phủ {pct:.1f}% < mục tiêu {target_coverage_pct:g}%")
    if mpct > 40 and not auto:
        warnings.append(f"{mpct:.0f}% diện tích bị ≥ 2 cảm biến phủ chồng (có thể dư cảm biến)")
    for i in range(len(sens)):
        for j in range(i + 1, len(sens)):
            a, b = sens[i], sens[j]
            if math.hypot(a["x_m"] - b["x_m"], a["y_m"] - b["y_m"]) < 0.3 * min(a["radius_m"], b["radius_m"]):
                warnings.append(f"{a['id']} và {b['id']} gần như trùng vị trí")
    sc = min(880 / room_w_m, 520 / room_l_m, 90)
    sc = max(sc, 4.0)
    ox, oy = MARGIN + 38, 74.0
    rw, rl = room_w_m * sc, room_l_m * sc
    kinds = list(dict.fromkeys(s["kind"] for s in sens))
    kcol = {k: SERIES[i % len(SERIES)] for i, k in enumerate(kinds)}
    total_w = max(ox + rw + MARGIN + 20, 560)
    cv = Canvas(title, f"phòng {room_w_m:g}x{room_l_m:g} m, {len(sens)} cảm biến")
    cv.defs.append('<pattern id="unc" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                   '<rect width="8" height="8" fill="#fff5f5"/><line x1="0" y1="0" x2="0" y2="8" stroke="#fc8181" stroke-width="2"/></pattern>')
    cv.defs.append('<pattern id="obs" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">'
                   '<rect width="6" height="6" fill="#edf2f7"/><line x1="0" y1="0" x2="0" y2="6" stroke="#a0aec0" stroke-width="1.5"/></pattern>')
    cv.defs.append(f'<clipPath id="room"><rect x="{svg.fmt(ox)}" y="{svg.fmt(oy)}" width="{svg.fmt(rw)}" height="{svg.fmt(rl)}"/></clipPath>')
    _title(cv, title, f"Phòng {room_w_m:g} × {room_l_m:g} m (gốc toạ độ góc trên-trái) · phủ {pct:.1f}%" + (" · vị trí do công cụ đề xuất" if auto else ""))
    cv.rect(ox, oy, rw, rl, "url(#unc)", "none", 0)
    gstep = next((s for s in (1, 2, 5, 10, 20, 50) if s * sc >= 28), 100)
    g = 0.0
    while g <= room_w_m + 1e-9:
        cv.line(ox + g * sc, oy, ox + g * sc, oy + rl, "#cbd5e0", 0.6, opacity=0.8)
        cv.text(ox + g * sc, oy + rl + 14, fnum(g), 10, "middle", fill=MUTED)
        g += gstep
    g = 0.0
    while g <= room_l_m + 1e-9:
        cv.line(ox, oy + g * sc, ox + rw, oy + g * sc, "#cbd5e0", 0.6, opacity=0.8)
        cv.text(ox - 6, oy + g * sc + 3.5, fnum(g), 10, "end", fill=MUTED)
        g += gstep
    cv.raw('<g clip-path="url(#room)">')
    for s in sens:
        c = kcol[s["kind"]]
        cv.circle(ox + s["x_m"] * sc, oy + s["y_m"] * sc, s["radius_m"] * sc, _tint(c, 0.78), c, 1.2, extra='stroke-dasharray="5 3"')
    cv.raw("</g>")
    cv.rect(ox, oy, rw, rl, "none", "#2d3748", 2.2)
    placer = Placer()
    placer.block((0, 0, total_w, 54))
    for o in obstacles:
        cv.rect(ox + o["x_m"] * sc, oy + o["y_m"] * sc, o["w_m"] * sc, o["h_m"] * sc, "url(#obs)", "#718096", 1.2)
        if o.get("label"):
            cx_, cy_ = ox + (o["x_m"] + o["w_m"] / 2) * sc, oy + (o["y_m"] + o["h_m"] / 2) * sc
            r_ = cv.label(cx_, cy_, o["label"], 10, pad=2)
            placer.block(r_)
    for s in sens:
        placer.block((ox + s["x_m"] * sc - 7, oy + s["y_m"] * sc - 7, ox + s["x_m"] * sc + 7, oy + s["y_m"] * sc + 7))
    for s in sens:
        c = kcol[s["kind"]]
        px, py = ox + s["x_m"] * sc, oy + s["y_m"] * sc
        cv.circle(px, py, 5.5, c, "#ffffff", 1.8)
        lab = f"{s['id']} ({fnum(s['x_m'])}, {fnum(s['y_m'])})"
        w_, h_ = text_w(lab, 10) + 6, 14
        for dx, dy in ((w_ / 2 + 8, -9), (-(w_ / 2 + 8), -9), (w_ / 2 + 8, 11), (-(w_ / 2 + 8), 11), (0, -16), (0, 18)):
            r_ = (px + dx - w_ / 2, py + dy - h_ / 2, px + dx + w_ / 2, py + dy + h_ / 2)
            if placer.free(r_):
                break
        placer.block(r_)
        cv.label((r_[0] + r_[2]) / 2, (r_[1] + r_[3]) / 2, lab, 10, pad=1.5)
    ly = oy + rl + 26
    leg = [{"kind": "dot", "color": kcol[k], "fill": kcol[k], "label": f"{k} (vùng phủ theo bán kính)"} for k in kinds]
    leg += [{"kind": "box", "color": "#fc8181", "fill": "#fff5f5", "label": "chưa được phủ"}]
    if obstacles:
        leg.append({"kind": "box", "color": "#718096", "fill": "#edf2f7", "label": "vật cản (không tính vào diện tích)"})
    lh = svg.legend(cv, MARGIN, ly, leg, total_w - 2 * MARGIN)
    y = ly + lh + 12
    cv.text(MARGIN, y + 12, f"Phủ {pct:.1f}% · chồng phủ ≥2 cảm biến {mpct:.1f}% · {len(sens)} cảm biến · lưới lấy mẫu {step:.2f} m", 12, weight="bold")
    y += 22
    for wmsg in warnings[:6]:
        for ln in wrap("⚠ " + wmsg, total_w - 2 * MARGIN, 11):
            cv.text(MARGIN, y + 11, ln, 11, fill="#c05621")
            y += 14
    cv.text(MARGIN, y + 14, "Mô hình phủ hình tròn lý tưởng (không xét tường chắn, nhiễu sóng, độ cao); bán kính thực cần kiểm bằng đo.", 10, fill=MUTED, italic=True)
    path = _save(ws, cv, total_w, y + 32, out_path)
    summ = (f"Đã vẽ bố trí {len(sens)} cảm biến trong phòng {room_w_m:g}×{room_l_m:g} m → {path}. Phủ {pct:.1f}% "
            f"(chồng phủ {mpct:.1f}%), lấy mẫu lưới {step:.2f} m, mô hình vùng phủ hình tròn lý tưởng."
            + (f" Vị trí do công cụ đề xuất (tham lam, mục tiêu {target_coverage_pct:g}%)." if auto else "")
            + (" Cảnh báo: " + "; ".join(warnings[:4]) + "." if warnings else ""))
    return ToolResult(True, summ, [path], {"coverage_pct": round(pct, 2), "overlap_pct": round(mpct, 2), "sensors": sens,
                                           "auto_placed": auto, "warnings": warnings})
