"""Electrical sanity checks for wiring diagrams (pure logic, no drawing).

Model: components (mcu | power | sensor | actuator | module | load) with named pins, wires between `comp.pin`
endpoints. Checks (heuristics from declared data only; they never replace a schematic review):
  * unknown component/pin references                (ValueError -> tool error)
  * short circuit: a supply pin and a GND pin on the same net
  * net voltage conflicts (3.3 V and 5 V rails tied together) and supply over/under-voltage vs component rating
  * missing common GND between wired components / GND pin left unconnected
  * logic-level mismatch, direction-aware: a 5 V OUTPUT into a non-tolerant 3.3 V input is an overvoltage ERROR; a
    3.3 V output into a 5 V input is only a WARNING about the logic-high threshold (Vih ~ 0.7 Vdd). Direction comes from
    an explicit pin `dir` ("in"/"out"/"io") or wire `direction` ("from_to"/"to_from"/"bidirectional"), else from pin
    names (TRIG/IN/RX/EN... are inputs, ECHO/OUT/TX/INT... are outputs); unknown direction stays conservative
  * current: load or supply wired straight to a GPIO above its pin limit; rail budget over/near capacity
  * GPIO shared between devices without a bus; wire colour conventions (info)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

TYPES = ("mcu", "power", "sensor", "actuator", "module", "load")
SIGNALS = ("power", "gnd", "digital", "analog", "i2c", "spi", "uart", "pwm", "onewire")
BUS_SIGNALS = {"i2c", "spi", "onewire"}            # may legitimately share one pin between devices
BIDIR_SIGNALS = {"i2c", "onewire"}
COLORS = {"red": "#d62828", "black": "#1a1a1a", "yellow": "#e0a800", "green": "#2a9d3a", "blue": "#1f6fd1",
          "white": "#e2e8f0", "orange": "#ed7d1a", "brown": "#8b5a2b", "purple": "#7e3fb2", "grey": "#8a94a3"}
SIGNAL_COLORS = ["yellow", "green", "blue", "orange", "purple", "white", "brown", "grey"]
VI = {"vi": {"red": "đỏ", "black": "đen", "yellow": "vàng", "green": "lục", "blue": "lam", "white": "trắng",
             "orange": "cam", "brown": "nâu", "purple": "tím", "grey": "xám"}}
DEFAULT_PIN_MAX_MA = 20.0
# pin-name direction hints, seen from the component that owns the pin (trailing digits/underscores are stripped)
IN_PIN_NAMES = {"IN", "INPUT", "TRIG", "TRIGGER", "RX", "RXD", "SIN", "DIN", "DI", "MOSI", "SDI", "COPI", "CS", "SS", "CSN",
                "SCK", "SCLK", "CLK", "EN", "ENA", "ENB", "ENABLE", "RST", "RESET", "PWM", "CTRL", "CONTROL", "SET"}
OUT_PIN_NAMES = {"OUT", "OUTPUT", "ECHO", "TX", "TXD", "MISO", "SDO", "DOUT", "DO", "AOUT", "AO", "SO", "INT", "IRQ",
                 "ALERT", "DRDY", "READY", "BUSY", "FAULT", "STATUS"}
WIRE_DIRS = {"from_to": "a", "to_from": "b", "bidirectional": "io"}

_GND = re.compile(r"^(GND|AGND|DGND|PGND|VSS|0V|COM|GROUND|-|V-)\d*$", re.I)
_PWR = re.compile(r"^(VCC|VDD|VIN|VBUS|VBAT|VOUT|VS|V\+|\+V|\+|AVDD|DVDD|VDDIO|VCC\d*|\d+(\.\d+)?V\d*)$", re.I)
_NV = re.compile(r"^(\d+)V(\d+)?$", re.I)
_NV2 = re.compile(r"^[+-]?(\d+(?:\.\d+)?)V\+?$", re.I)
# output pins of a power-supply component that carry its rail (e.g. "OUT", "+24V", "DC+", "V_OUT")
_PSU_OUT = re.compile(r"^(OUT|OUTPUT|DC|DC\+|V_?OUT|\+V|POS|VO|\+?\d+(\.\d+)?V\d*|\+?\d+V\d+)\d*$", re.I)


def name_voltage(pin: str) -> float | None:
    m = _NV.match(pin)
    if m:
        return float(f"{m.group(1)}.{m.group(2) or 0}")
    m = _NV2.match(pin)
    return float(m.group(1)) if m else None


@dataclass
class Pin:
    name: str
    kind: str                       # gnd | power | signal
    v: float | None = None
    max_ma: float | None = None
    dir: str | None = None          # explicit direction seen from the owning component: in | out | io


@dataclass
class Comp:
    id: str
    name: str
    type: str
    voltage_v: float | None = None
    logic_v: float | None = None
    supply_min_v: float | None = None
    supply_max_v: float | None = None
    five_v_tolerant: bool = False
    pin_max_ma: float = DEFAULT_PIN_MAX_MA
    draw_ma: float | None = None
    max_ma: float | None = None
    pins: dict[str, Pin] = field(default_factory=dict)

    @property
    def level(self) -> float | None:
        return self.logic_v if self.logic_v is not None else self.voltage_v


@dataclass
class Wire:
    a: tuple[str, str]
    b: tuple[str, str]
    signal: str
    color: str
    note: str = ""
    current_ma: float | None = None
    auto_color: bool = False
    direction: str | None = None    # explicit: a (from drives to) | b (to drives from) | io


@dataclass
class Issue:
    sev: str            # error | warn | info
    msg: str
    wires: list[int] = field(default_factory=list)


def _norm_dir(v, where: str) -> str | None:
    if v is None:
        return None
    k = str(v).strip().lower()
    m = {"in": "in", "input": "in", "out": "out", "output": "out", "io": "io", "inout": "io", "bidir": "io",
         "bidirectional": "io"}
    if k not in m:
        raise ValueError(f"{where}: dir '{v}' không hợp lệ (in/out/io)")
    return m[k]


def pin_direction(comp: Comp, pin: Pin, signal: str | None = None) -> str | None:
    """in | out | io | None (unknown) for a signal pin, seen from its component: explicit `dir` first, then bus type,
    then the pin name."""
    if pin.dir:
        return pin.dir
    if signal in BIDIR_SIGNALS:
        return "io"
    key = re.sub(r"[\d_]+$", "", pin.name.strip().upper())
    if key in IN_PIN_NAMES:
        return "in"
    if key in OUT_PIN_NAMES:
        return "out"
    return None


def wire_driver(comps: dict, w: "Wire") -> str | None:
    """Which end drives the signal: 'a' | 'b' | None (unknown or bidirectional)."""
    if w.direction in ("a", "b"):
        return w.direction
    if w.direction == "io" or w.signal in BIDIR_SIGNALS:
        return None
    da = pin_direction(comps[w.a[0]], comps[w.a[0]].pins[w.a[1]], w.signal)
    db = pin_direction(comps[w.b[0]], comps[w.b[0]].pins[w.b[1]], w.signal)
    a_drv, b_drv = da == "out" or db == "in", db == "out" or da == "in"
    if a_drv and not b_drv:
        return "a"
    if b_drv and not a_drv:
        return "b"
    return None


def classify(name: str, comp: Comp, explicit_v: float | None) -> str:
    if _GND.match(name.strip()):
        return "gnd"
    if explicit_v is not None or _PWR.match(name.strip()) or name_voltage(name) is not None:
        return "power"
    if comp.type == "power" and _PSU_OUT.match(name.strip()):
        return "power"
    return "signal"


def build_model(components: list[dict], wires: list[dict]) -> tuple[dict[str, Comp], list[Wire]]:
    comps: dict[str, Comp] = {}
    for c in components:
        cid = str(c["id"])
        if cid in comps:
            raise ValueError(f"id linh kiện bị trùng: {cid}")
        if "." in cid:
            raise ValueError(f"id linh kiện '{cid}' không được chứa dấu '.'")
        kw = {k: c[k] for k in ("voltage_v", "logic_v", "supply_min_v", "supply_max_v", "draw_ma", "max_ma") if c.get(k) is not None}
        comp = Comp(cid, c.get("name") or cid, c.get("type", "module"), five_v_tolerant=bool(c.get("five_v_tolerant")),
                    pin_max_ma=float(c.get("pin_max_ma") or DEFAULT_PIN_MAX_MA), **kw)
        for p in c.get("pins") or []:
            if isinstance(p, str):
                p = {"name": p}
            nm = str(p["name"]).strip()
            if nm in comp.pins:
                raise ValueError(f"{cid}: pin '{nm}' bị trùng")
            v = p.get("v")
            if v is None and comp.type == "power" and classify(nm, comp, None) == "power":
                v = name_voltage(nm) or comp.voltage_v     # supply output pins carry the supply's rated voltage
            comp.pins[nm] = Pin(nm, classify(nm, comp, p.get("v")), v if v is not None else name_voltage(nm)
                                if classify(nm, comp, p.get("v")) == "power" else None, p.get("max_ma"),
                                _norm_dir(p.get("dir", p.get("direction")), f"{cid}.{nm}"))
        comps[cid] = comp
    out: list[Wire] = []
    ci = 0
    for i, w in enumerate(wires):
        ends = []
        for key in ("from", "to"):
            ref = str(w[key])
            cid, _, pn = ref.partition(".")
            if cid not in comps:
                raise ValueError(f"dây {i + 1}: '{ref}' — không có linh kiện '{cid}' (có: {', '.join(comps)})")
            comp = comps[cid]
            pn_real = next((p for p in comp.pins if p == pn), next((p for p in comp.pins if p.lower() == pn.lower()), None))
            if pn_real is None:
                raise ValueError(f"dây {i + 1}: '{ref}' — {cid} không có pin '{pn}' (có: {', '.join(comp.pins) or 'chưa khai báo pin'})")
            ends.append((cid, pn_real))
        kinds = {comps[c].pins[p].kind for c, p in ends}
        sig = w.get("signal") or ("gnd" if "gnd" in kinds else "power" if "power" in kinds else "digital")
        auto = not w.get("color")
        if auto:
            if sig == "gnd":
                col = "black"
            elif sig == "power":
                col = "red"
            else:
                col = SIGNAL_COLORS[ci % len(SIGNAL_COLORS)]
                ci += 1
        else:
            col = w["color"]
        wd = w.get("direction")
        if wd is not None and wd not in WIRE_DIRS:
            raise ValueError(f"dây {i + 1}: direction '{wd}' không hợp lệ ({', '.join(WIRE_DIRS)})")
        out.append(Wire(ends[0], ends[1], sig, col, w.get("note", ""), w.get("current_ma"), auto, WIRE_DIRS.get(wd)))
    return comps, out


class _UF:
    def __init__(self):
        self.p: dict = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def nets(comps: dict[str, Comp], wires: list[Wire]) -> tuple[_UF, dict]:
    uf = _UF()
    for w in wires:
        uf.union(w.a, w.b)
    groups: dict = {}
    for c in comps.values():
        for p in c.pins:
            groups.setdefault(uf.find((c.id, p)), []).append((c.id, p))
    return uf, groups


def net_sources(comps, members) -> list[tuple[str, str, float]]:
    """Voltage sources on a net: power-component outputs, else MCU rail pins named like 3V3/5V."""
    src = [(c, p, comps[c].pins[p].v) for c, p in members
           if comps[c].type == "power" and comps[c].pins[p].kind == "power" and comps[c].pins[p].v is not None]
    if src:
        return src
    return [(c, p, comps[c].pins[p].v) for c, p in members
            if comps[c].type == "mcu" and comps[c].pins[p].kind == "power" and comps[c].pins[p].v is not None]


def check(comps: dict[str, Comp], wires: list[Wire]) -> list[Issue]:
    issues: list[Issue] = []
    uf, groups = nets(comps, wires)
    wired = {e for w in wires for e in (w.a, w.b)}
    wires_of_net: dict = {}
    for i, w in enumerate(wires):
        wires_of_net.setdefault(uf.find(w.a), []).append(i)

    def wl(root):
        return wires_of_net.get(root, [])

    def nm(c, p=None):
        return f"{comps[c].name}.{p}" if p else comps[c].name

    # --- supply nets: short, conflict, over/under voltage, rail budget
    for root, members in groups.items():
        if not any(m in wired for m in members):
            continue
        gnd = [m for m in members if comps[m[0]].pins[m[1]].kind == "gnd"]
        srcs = net_sources(comps, members)
        if gnd and srcs:
            issues.append(Issue("error", f"NGẮN MẠCH: {nm(*srcs[0][:2])} ({srcs[0][2]:g} V) nối cùng net với GND "
                                         f"{nm(*gnd[0])}", wl(root)))
            continue
        volts = sorted({round(v, 1) for _, _, v in srcs})
        if len(volts) > 1:
            issues.append(Issue("error", "Net nối các mức nguồn khác nhau: " + " & ".join(f"{v:g} V" for v in volts)
                                + " (" + ", ".join(nm(c, p) for c, p, _ in srcs) + ")", wl(root)))
            continue
        nv = volts[0] if volts else None
        src_set = {(c, p) for c, p, _ in srcs}
        if nv is not None:     # a known rail wired straight to an MCU GPIO: overvoltage if above the pin's I/O level
            for c, p in members:
                comp, pin = comps[c], comps[c].pins[p]
                if comp.type != "mcu" or pin.kind != "signal" or (c, p) not in wired or comp.level is None:
                    continue
                tol = 5.5 if comp.five_v_tolerant else comp.level * 1.1
                if nv > tol + 1e-9:
                    issues.append(Issue("error", f"QUÁ ÁP: {nm(*srcs[0][:2])} ({nv:g} V) nối thẳng vào {nm(c, p)} (GPIO {comp.level:g} V "
                                                 f"không chịu {nv:g} V). Dùng chia áp/opto/bộ chuyển mức", wl(root)))
        consumers = [m for m in members if comps[m[0]].pins[m[1]].kind == "power" and m not in src_set
                     and comps[m[0]].type != "power"]
        for c, p in consumers:
            comp, pin = comps[c], comps[c].pins[p]
            m_wired = (c, p) in wired
            if nv is None:
                if m_wired:
                    issues.append(Issue("warn", f"Chân nguồn {nm(c, p)} không nối tới nguồn nào có điện áp xác định", wl(root)))
                continue
            expect = pin.v
            if comp.type == "mcu":   # board input pins (VIN/VBUS) accept what the board declares; 3V3/5V pins are fixed
                if expect is not None:
                    lo, hi = expect * 0.9, expect * 1.1
                elif comp.supply_min_v is not None and comp.supply_max_v is not None:
                    lo, hi = comp.supply_min_v, comp.supply_max_v
                else:
                    continue
            elif comp.supply_min_v is not None or comp.supply_max_v is not None or comp.voltage_v is not None:
                lo = comp.supply_min_v if comp.supply_min_v is not None else (comp.voltage_v or nv) * 0.9
                hi = comp.supply_max_v if comp.supply_max_v is not None else (comp.voltage_v or nv) * 1.1
            elif expect is not None:
                lo, hi = expect * 0.9, expect * 1.1
            else:
                continue
            if nv > hi + 1e-9:
                issues.append(Issue("error", f"QUÁ ÁP: {nm(c, p)} cần {lo:g}–{hi:g} V nhưng nối vào {nv:g} V", wl(root)))
            elif nv < lo - 1e-9:
                issues.append(Issue("warn", f"THIẾU ÁP: {nm(c, p)} cần {lo:g}–{hi:g} V nhưng chỉ có {nv:g} V", wl(root)))
        # rail budget
        caps = [comps[c].pins[p].max_ma if comps[c].pins[p].max_ma is not None else comps[c].max_ma for c, p, _ in srcs]
        caps = [x for x in caps if x]
        if caps:
            cap = min(caps)
            load = sum(comps[c].draw_ma or 0 for c in {c for c, _ in consumers})
            if load > cap:
                issues.append(Issue("error", f"QUÁ TẢI nguồn {nv:g} V: tải {load:g} mA > khả năng {cap:g} mA", wl(root)))
            elif load > 0.8 * cap:
                issues.append(Issue("warn", f"Nguồn {nv:g} V đã dùng {load / cap * 100:.0f}% ({load:g}/{cap:g} mA); nên chừa dư ≥ 20%", wl(root)))

    # --- GND: unconnected GND pins, common ground among connected components
    uf_c = _UF()
    for w in wires:
        uf_c.union(w.a[0], w.b[0])
    group_gnd: dict = {}
    for c in comps.values():
        if not any(e[0] == c.id for e in wired):
            continue
        gpins = [p for p in c.pins.values() if p.kind == "gnd"]
        if not gpins:
            issues.append(Issue("warn", f"{c.name} không có chân GND được khai báo/nối: không kiểm được GND chung",
                                [i for i, w in enumerate(wires) if c.id in (w.a[0], w.b[0])]))
            continue
        wired_g = [p for p in gpins if (c.id, p.name) in wired]
        if not wired_g:
            issues.append(Issue("error", f"THIẾU GND: {c.name} chưa nối chân GND nào", [i for i, w in enumerate(wires) if c.id in (w.a[0], w.b[0])]))
            continue
        group_gnd.setdefault(uf_c.find(c.id), {}).setdefault(uf.find((c.id, wired_g[0].name)), []).append(c.name)
    for g, nets_ in group_gnd.items():
        if len(nets_) > 1:
            parts = " | ".join(", ".join(v) for v in nets_.values())
            ids = [i for i, w in enumerate(wires) if uf_c.find(w.a[0]) == g and w.signal == "gnd"] or \
                [i for i, w in enumerate(wires) if uf_c.find(w.a[0]) == g][:1]
            issues.append(Issue("error", f"THIẾU GND CHUNG: các nhóm không chung GND: {parts}. Nối GND của chúng với nhau", ids))
    for c in comps.values():   # declared supply pins left floating (GND is covered by THIẾU GND above)
        if c.type in ("mcu", "power") or not any(e[0] == c.id for e in wired):
            continue
        for p in c.pins.values():
            if p.kind == "power" and (c.id, p.name) not in wired:
                issues.append(Issue("warn", f"Chân nguồn {nm(c.id, p.name)} đã khai báo nhưng chưa nối"))

    # --- signal levels and current
    mcu_pin_users: dict = {}
    for i, w in enumerate(wires):
        pa, pb = comps[w.a[0]].pins[w.a[1]], comps[w.b[0]].pins[w.b[1]]
        ca, cb = comps[w.a[0]], comps[w.b[0]]
        if pa.kind == "signal" and pb.kind == "signal":
            la, lb = ca.level, cb.level
            if la is not None and lb is not None and abs(la - lb) > 0.4:
                hi_c, lo_c = (ca, cb) if la > lb else (cb, ca)
                hi_p, lo_p = (w.a, w.b) if la > lb else (w.b, w.a)
                hv, lv = max(la, lb), min(la, lb)
                tol = 5.5 if lo_c.five_v_tolerant else lv * 1.1
                drv = wire_driver(comps, w)
                if drv is not None:        # direction known: only the high-level side DRIVING the low-level input is an error
                    drives = (w.a if drv == "a" else w.b) == hi_p
                else:                      # unknown direction: keep the conservative guess
                    drives = (hi_p == w.a) or w.signal in BIDIR_SIGNALS or \
                        (hi_c.type in ("sensor", "module") and lo_c.type == "mcu")
                if hv > tol and drives:
                    issues.append(Issue("error", f"MỨC LOGIC: {nm(*hi_p)} ({hv:g} V) → {nm(*lo_p)} (GPIO {lv:g} V không chịu "
                                                 f"{hv:g} V). Dùng bộ chuyển mức hoặc chia áp", [i]))
                elif lv < 0.7 * hv:
                    why = "" if drv is None else (f" (chiều tín hiệu {nm(*lo_p)} → {nm(*hi_p)}: chỉ là vấn đề ngưỡng Vih, "
                                                  "không phải quá áp)")
                    issues.append(Issue("warn", f"MỨC LOGIC: {nm(*lo_p)} xuất {lv:g} V có thể không đủ mức HIGH cho {nm(*hi_p)} "
                                                f"(Vih ≈ {0.7 * hv:.1f} V ở {hv:g} V). Cân nhắc bộ chuyển mức{why}", [i]))
            for end in (w.a, w.b):
                if comps[end[0]].type == "mcu":
                    other = w.b if end == w.a else w.a
                    mcu_pin_users.setdefault(end, []).append((other, w.signal, i))
        # current drawn through a GPIO
        for src, dst, sp, dp in ((ca, cb, pa, pb), (cb, ca, pb, pa)):
            if src.type == "mcu" and sp.kind == "signal" and dp.kind in ("power", "signal") and dst.type != "mcu":
                cur = w.current_ma
                if cur is None and (dp.kind == "power" or dst.type == "load"):
                    cur = dst.draw_ma
                if cur and cur > src.pin_max_ma:
                    why = "cấp nguồn" if dp.kind == "power" else "điều khiển tải"
                    issues.append(Issue("error", f"QUÁ DÒNG GPIO: {nm(src.id, sp.name)} {why} cho {dst.name} cần {cur:g} mA > giới hạn "
                                                 f"{src.pin_max_ma:g} mA/chân. Dùng transistor/MOSFET/relay driver hoặc nguồn riêng", [i]))
                elif cur and cur > 0.6 * src.pin_max_ma:
                    issues.append(Issue("warn", f"{nm(src.id, sp.name)} cấp {cur:g} mA (> 60% giới hạn {src.pin_max_ma:g} mA/chân)", [i]))
        # colour conventions
        if not w.auto_color:
            if w.signal == "gnd" and w.color not in ("black", "brown"):
                issues.append(Issue("info", f"Quy ước màu: dây GND ({nm(*w.a)}–{nm(*w.b)}) nên màu đen, đang là {VI['vi'].get(w.color, w.color)}", [i]))
            if w.signal == "power" and w.color in ("black",):
                issues.append(Issue("info", f"Quy ước màu: dây nguồn ({nm(*w.a)}–{nm(*w.b)}) không nên màu đen (dễ nhầm GND)", [i]))
    for pin, users in mcu_pin_users.items():
        partners = {u[0][0] for u in users}
        if len(partners) > 1 and not all(u[1] in BUS_SIGNALS for u in users):
            issues.append(Issue("warn", f"{nm(*pin)} dùng chung cho {len(partners)} linh kiện ("
                                        + ", ".join(sorted(comps[p].name for p in partners)) + ") mà không phải bus I2C/SPI/1-Wire",
                                [u[2] for u in users]))
    seen = set()
    uniq = []
    for it in issues:
        k = (it.sev, it.msg)
        if k not in seen:
            seen.add(k)
            uniq.append(it)
    order = {"error": 0, "warn": 1, "info": 2}
    return sorted(uniq, key=lambda x: order[x.sev])
