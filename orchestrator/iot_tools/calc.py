"""Engineering calculators: power/battery budget, LoRa link budget, voltage drop / wire gauge, data volume.
Each tool returns the numbers in `data`, a short Vietnamese summary that states the assumptions, and writes a JSON
result file (evidence) into the workspace."""
from __future__ import annotations

import json
from pathlib import PurePosixPath
import math
import re

from .registry import ToolResult, obj, tool
from .util import fnum, write_text

JSON_EXT = {".json"}
HOURS_PER_YEAR = 8766.0


def provenance_path(out_path: str, tool_name: str) -> str:
    """Computed records always carry the producing tool's name (``calc_x*.json``) so a reader -- or the review
    gate -- can tell a tool-computed result from JSON the model typed itself. A custom name is kept as a suffix."""
    p = PurePosixPath(str(out_path or f"{tool_name}.json"))
    if p.suffix.lower() != ".json":     # the record is JSON; a requested .csv/.md name keeps its stem
        p = p.with_suffix(".json")
    if p.stem.startswith(tool_name):
        return str(p)
    return str(p.with_name(f"{tool_name}_{p.stem}{p.suffix or '.json'}"))


def _emit(ws, out_path: str, tool_name: str, inputs: dict, result: dict) -> str:
    out_path = provenance_path(out_path, tool_name)
    return write_text(ws, out_path, json.dumps({"tool": tool_name, "inputs": inputs, "result": result},
                                               ensure_ascii=False, indent=1), ext=JSON_EXT)


# ============================================================================= power budget
@tool("calc_power_budget",
      "Tính dòng trung bình và tuổi thọ pin từ danh sách linh kiện (dòng active/sleep, duty cycle), có tính bộ "
      "ổn áp (LDO/buck), tự xả pin. Compute average current and battery life.",
      obj({"components": {"type": "array", "minItems": 1, "maxItems": 40, "items": obj({
          "name": {"type": "string", "minLength": 1, "maxLength": 50},
          "active_ma": {"type": "number", "minimum": 0, "description": "dòng khi hoạt động, mA"},
          "sleep_ma": {"type": "number", "minimum": 0, "description": "dòng khi ngủ, mA (mặc định 0)"},
          "duty_pct": {"type": "number", "minimum": 0, "maximum": 100, "description": "% thời gian active"},
          "active_s": {"type": "number", "minimum": 0, "description": "giây active mỗi chu kỳ (kèm period_s)"},
          "period_s": {"type": "number", "exclusiveMinimum": 0, "description": "chu kỳ, giây"}},
          ["name", "active_ma"])},
          "battery_capacity_mah": {"type": "number", "exclusiveMinimum": 0},
          "battery_v": {"type": "number", "exclusiveMinimum": 0, "description": "điện áp pin danh định (cần cho buck)"},
          "system_v": {"type": "number", "exclusiveMinimum": 0, "description": "điện áp ray hệ thống (cần cho buck)"},
          "regulator": {"type": "string", "enum": ["none", "ldo", "buck"], "default": "none"},
          "regulator_iq_ua": {"type": "number", "minimum": 0, "default": 0, "description": "dòng tĩnh bộ ổn áp, µA"},
          "buck_efficiency_pct": {"type": "number", "minimum": 30, "maximum": 100, "default": 85},
          "usable_pct": {"type": "number", "minimum": 10, "maximum": 100, "default": 80,
                         "description": "% dung lượng dùng được (nhiệt độ, cutoff, lão hoá)"},
          "self_discharge_pct_per_year": {"type": "number", "minimum": 0, "maximum": 100, "default": 2},
          "battery_max_ma": {"type": "number", "exclusiveMinimum": 0, "description": "dòng xả tối đa của pin (kiểm tra đỉnh)"},
          "out_path": {"type": "string", "default": "calc_power_budget.json"}},
          ["components", "battery_capacity_mah"]),
      "write_workspace", "calc")
def calc_power_budget(ws, components, battery_capacity_mah, battery_v=None, system_v=None, regulator="none",
                      regulator_iq_ua=0.0, buck_efficiency_pct=85.0, usable_pct=80.0,
                      self_discharge_pct_per_year=2.0, battery_max_ma=None, out_path="calc_power_budget.json"):
    rows, load, peak = [], 0.0, 0.0
    duty_notes: list[str] = []
    for c in components:
        sleep = c.get("sleep_ma") or 0.0
        if c.get("active_s") is not None and c.get("period_s"):     # measured times win over a typed percentage
            if c["active_s"] > c["period_s"]:
                raise ValueError(f"{c['name']}: active_s > period_s")
            d = c["active_s"] / c["period_s"]
            if c.get("duty_pct") is not None and abs(c["duty_pct"] / 100.0 - d) > 0.05 * d + 1e-12:
                duty_notes.append(f"{c['name']}: duty_pct={c['duty_pct']:g} (%) mâu thuẫn active_s/period_s = "
                                  f"{100 * d:.4g}% -> dùng active_s/period_s (duty_pct là PHẦN TRĂM, không phải phân số)")
        elif c.get("duty_pct") is not None:
            d = c["duty_pct"] / 100.0
        elif c.get("active_s") is not None:
            raise ValueError(f"{c['name']}: active_s cần kèm period_s")
        else:
            raise ValueError(f"{c['name']}: cần duty_pct hoặc (active_s + period_s)")
        avg = c["active_ma"] * d + sleep * (1 - d)
        rows.append({"name": c["name"], "duty_pct": round(d * 100, 4), "avg_ma": avg})
        load += avg
        peak += c["active_ma"]
    iq_ma = regulator_iq_ua / 1000.0
    if regulator == "buck":
        if not battery_v or not system_v:
            raise ValueError("regulator=buck cần battery_v và system_v")
        bat = load * system_v / battery_v / (buck_efficiency_pct / 100.0) + iq_ma
        peak_bat = peak * system_v / battery_v / (buck_efficiency_pct / 100.0) + iq_ma
    elif regulator == "ldo":
        bat, peak_bat = load + iq_ma, peak + iq_ma
    else:
        bat, peak_bat = load, peak
    sd_ma = battery_capacity_mah * self_discharge_pct_per_year / 100.0 / HOURS_PER_YEAR
    total = bat + sd_ma
    if total <= 0:
        raise ValueError("dòng tổng = 0: không tính được tuổi thọ")
    usable = battery_capacity_mah * usable_pct / 100.0
    hours = usable / total
    for r in rows:
        r["share_pct"] = round(100 * r["avg_ma"] / load, 2) if load else 0.0
    warns = []
    warns += duty_notes
    if battery_max_ma and peak_bat > battery_max_ma:
        warns.append(f"dòng đỉnh {peak_bat:.1f} mA > giới hạn xả pin {battery_max_ma:g} mA")
    if hours / 24 < 30:
        warns.append("tuổi thọ < 30 ngày")
    for c in components:   # an engineer's sanity check: deep-sleep currents are µA, a value >= 1 "mA" is usually a unit slip
        if (c.get("sleep_ma") or 0) >= 1 and (c.get("sleep_ma") or 0) < c["active_ma"]:
            warns.append(f"{c['name']}: sleep_ma={c['sleep_ma']:g} mA rất cao cho chế độ ngủ — nếu đề bài ghi µA thì "
                         f"phải đổi sang mA ({c['sleep_ma']:g} µA = {c['sleep_ma'] / 1000:g} mA) rồi tính lại")
    res = {"avg_load_ma": load, "avg_battery_ma": bat, "self_discharge_ma": sd_ma, "total_battery_ma": total,
           "peak_ma_all_active": peak_bat, "usable_mah": usable, "life_hours": hours, "life_days": hours / 24,
           "life_years": hours / HOURS_PER_YEAR, "components": rows, "warnings": warns}
    art = _emit(ws, out_path, "calc_power_budget", {"regulator": regulator, "usable_pct": usable_pct}, res)
    top = max(rows, key=lambda r: r["avg_ma"])
    summ = (f"Dòng TB tải {load:.4g} mA; phía pin {total:.4g} mA (gồm tự xả {sd_ma:.3g} mA"
            + (f", bộ ổn áp {regulator}" if regulator != "none" else "") + f"). Dung lượng dùng {usable:.0f} mAh → tuổi thọ "
            f"{hours:.0f} h = {hours / 24:.1f} ngày = {hours / HOURS_PER_YEAR:.2f} năm. Tiêu thụ nhiều nhất: {top['name']} "
            f"({top['share_pct']:.0f}%). Giả định: dòng không đổi theo điện áp pin, duty tuyến tính, dung lượng dùng {usable_pct:g}%, "
            f"tự xả {self_discharge_pct_per_year:g}%/năm."
            + (" Cảnh báo: " + "; ".join(warns) + "." if warns else ""))
    return ToolResult(True, summ, [art], {k: res[k] for k in ("avg_load_ma", "total_battery_ma", "life_hours", "life_days",
                                                                "life_years", "peak_ma_all_active")} | {"warnings": warns})


# ============================================================================= constant-load runtime
@tool("calc_battery_runtime",
      "Ước tính thời gian dự phòng của pin/ac quy cấp tải công suất W không đổi qua inverter. "
      "Nhập dung lượng Ah, điện áp V, DoD và hiệu suất dưới dạng phần trăm. "
      "Estimate backup runtime from Wh and constant load, without contacting equipment.",
      obj({
          "battery_voltage_v": {"type": "number", "exclusiveMinimum": 0},
          "battery_capacity_ah": {"type": "number", "exclusiveMinimum": 0},
          "depth_of_discharge_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
          "inverter_efficiency_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
          "load_w": {"type": "number", "exclusiveMinimum": 0},
          "out_path": {"type": "string", "default": "calc_battery_runtime.json"},
      }, ["battery_voltage_v", "battery_capacity_ah", "depth_of_discharge_pct",
          "inverter_efficiency_pct", "load_w"]),
      "write_workspace", "calc")
def calc_battery_runtime(ws, battery_voltage_v, battery_capacity_ah, depth_of_discharge_pct,
                         inverter_efficiency_pct, load_w, out_path="calc_battery_runtime.json"):
    inputs = {
        "battery_voltage_v": battery_voltage_v, "battery_capacity_ah": battery_capacity_ah,
        "depth_of_discharge_pct": depth_of_discharge_pct, "inverter_efficiency_pct": inverter_efficiency_pct,
        "load_w": load_w,
    }
    nominal_wh = battery_voltage_v * battery_capacity_ah
    usable_dc_wh = nominal_wh * depth_of_discharge_pct / 100
    usable_ac_wh = usable_dc_wh * inverter_efficiency_pct / 100
    hours = usable_ac_wh / load_w
    data = {"nominal_wh": nominal_wh, "usable_dc_wh": usable_dc_wh,
            "usable_ac_wh": usable_ac_wh, "runtime_hours": hours}
    if not all(math.isfinite(value) and value > 0 for value in data.values()):
        raise ValueError("Không tính được thời gian dự phòng hữu hạn từ các tham số đã nhập")
    art = _emit(ws, out_path, "calc_battery_runtime", inputs, data)
    summary = (f"Dung lượng danh định {nominal_wh:.6g} Wh; sau DoD còn {usable_dc_wh:.6g} Wh DC; "
               f"sau inverter còn {usable_ac_wh:.6g} Wh AC. Tải {load_w:.6g} W chạy được khoảng {hours:.6g} h. "
               "Ước tính với điện áp, tải và hiệu suất không đổi; chưa tính lão hoá, nhiệt độ hoặc dòng khởi động.")
    return ToolResult(True, summary, [art], data)


# ============================================================================= LoRa link budget
SNR_LIMIT_DB = {7: -7.5, 8: -10.0, 9: -12.5, 10: -15.0, 11: -17.5, 12: -20.0}


def fspl_db(distance_km: float, freq_mhz: float) -> float:
    return 32.44 + 20 * math.log10(distance_km) + 20 * math.log10(freq_mhz)


def hata_db(distance_km: float, freq_mhz: float, hb_m: float, hm_m: float, env: str) -> float:
    lf, lhb = math.log10(freq_mhz), math.log10(hb_m)
    a_hm = (1.1 * lf - 0.7) * hm_m - (1.56 * lf - 0.8)
    urban = 69.55 + 26.16 * lf - 13.82 * lhb - a_hm + (44.9 - 6.55 * lhb) * math.log10(distance_km)
    if env == "suburban":
        return urban - 2 * math.log10(freq_mhz / 28) ** 2 - 5.4
    if env == "open":
        return urban - 4.78 * lf ** 2 + 18.33 * lf - 40.94
    return urban


def lora_airtime_ms(payload_bytes: int, sf: int, bw_khz: float = 125, cr: int = 1, preamble: int = 8,
                    explicit_header: bool = True, crc: bool = True) -> float:
    """Semtech SX127x airtime (AN1200.13): symbol time, preamble, payload symbols with LDRO when Tsym > 16 ms."""
    tsym = (2 ** sf) / (bw_khz * 1000.0) * 1000.0
    de = 1 if tsym > 16 else 0
    ih = 0 if explicit_header else 1
    num = 8 * payload_bytes - 4 * sf + 28 + (16 if crc else 0) - 20 * ih
    nsym = 8 + max(math.ceil(num / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (preamble + 4.25 + nsym) * tsym


@tool("calc_lora_link_budget",
      "Tính ngân sách đường truyền LoRa: tổn hao đường truyền (free-space / log-distance / Okumura-Hata), RSSI, "
      "độ nhạy theo SF, lề (margin), SF khuyến nghị, tầm xa tối đa, airtime và số bản tin/giờ theo duty cycle. "
      "Compute LoRa link budget.",
      obj({"tx_power_dbm": {"type": "number", "minimum": -10, "maximum": 30},
           "tx_gain_dbi": {"type": "number", "default": 0}, "rx_gain_dbi": {"type": "number", "default": 0},
           "cable_loss_db": {"type": "number", "minimum": 0, "default": 0, "description": "tổng suy hao cáp/đầu nối cả hai phía"},
           "frequency_mhz": {"type": "number", "minimum": 137, "maximum": 1020},
           "distance_km": {"type": "number", "exclusiveMinimum": 0, "maximum": 200},
           "model": {"type": "string", "enum": ["free_space", "log_distance", "okumura_hata"], "default": "log_distance"},
           "path_loss_exponent": {"type": "number", "minimum": 1.6, "maximum": 6, "default": 2.7,
                                  "description": "log_distance: n (2=free space, 2.7–3.5 đô thị)"},
           "environment": {"type": "string", "enum": ["urban", "suburban", "open"], "default": "urban"},
           "tx_height_m": {"type": "number", "minimum": 1, "default": 30, "description": "Hata: độ cao anten gateway"},
           "rx_height_m": {"type": "number", "minimum": 0.5, "default": 1.5, "description": "Hata: độ cao anten thiết bị"},
           "bandwidth_khz": {"type": "number", "enum": [125, 250, 500], "default": 125},
           "noise_figure_db": {"type": "number", "minimum": 0, "default": 6},
           "fade_margin_db": {"type": "number", "minimum": 0, "default": 10, "description": "lề dự phòng tối thiểu"},
           "spreading_factor": {"type": "integer", "minimum": 7, "maximum": 12, "description": "bỏ trống = tự chọn SF thấp nhất đạt lề"},
           "payload_bytes": {"type": "integer", "minimum": 1, "maximum": 255, "default": 20, "description": "payload ứng dụng"},
           "lorawan_overhead_bytes": {"type": "integer", "minimum": 0, "maximum": 60, "default": 13, "description": "LoRaWAN MHDR+FHDR+MIC (13) hoặc 0 nếu LoRa thuần"},
           "duty_cycle_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 100, "default": 1},
           "out_path": {"type": "string", "default": "calc_lora_link_budget.json"}},
          ["tx_power_dbm", "frequency_mhz", "distance_km"]),
      "write_workspace", "calc")
def calc_lora_link_budget(ws, tx_power_dbm, frequency_mhz, distance_km, tx_gain_dbi=0.0, rx_gain_dbi=0.0,
                          cable_loss_db=0.0, model="log_distance", path_loss_exponent=2.7, environment="urban",
                          tx_height_m=30.0, rx_height_m=1.5, bandwidth_khz=125, noise_figure_db=6.0,
                          fade_margin_db=10.0, spreading_factor=None, payload_bytes=20, lorawan_overhead_bytes=13,
                          duty_cycle_pct=1.0, out_path="calc_lora_link_budget.json"):
    warns: list[str] = []

    def pl(d_km: float) -> float:
        if model == "free_space":
            return fspl_db(d_km, frequency_mhz)
        if model == "log_distance":   # reference: free space at 1 m (d0 = 0.001 km)
            return fspl_db(0.001, frequency_mhz) + 10 * path_loss_exponent * math.log10(d_km / 0.001)
        return hata_db(d_km, frequency_mhz, tx_height_m, rx_height_m, environment)

    if model == "okumura_hata":
        if not (150 <= frequency_mhz <= 1500):
            warns.append("Hata hợp lệ 150–1500 MHz")
        if not (30 <= tx_height_m <= 200) or not (1 <= rx_height_m <= 10):
            warns.append("Hata hợp lệ với anten gateway 30–200 m, thiết bị 1–10 m")
        if not (1 <= distance_km <= 20):
            warns.append("Hata hợp lệ 1–20 km")
    eirp_net = tx_power_dbm + tx_gain_dbi + rx_gain_dbi - cable_loss_db
    loss = pl(distance_km)
    rssi = eirp_net - loss
    noise_floor = -174 + 10 * math.log10(bandwidth_khz * 1000) + noise_figure_db
    table = []
    for sf in range(7, 13):
        sens = noise_floor + SNR_LIMIT_DB[sf]
        allowed = eirp_net - sens - fade_margin_db
        lo, hi = 0.001, 400.0
        if pl(lo) > allowed:
            rng = 0.0
        elif pl(hi) <= allowed:
            rng = hi
        else:
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if pl(mid) <= allowed else (lo, mid)
            rng = lo
        table.append({"sf": sf, "sensitivity_dbm": round(sens, 2), "margin_db": round(rssi - sens, 2),
                      "max_range_km_with_fade_margin": round(rng, 3),
                      "airtime_ms": round(lora_airtime_ms(payload_bytes + lorawan_overhead_bytes, sf, bandwidth_khz), 1)})
    feasible = [t for t in table if t["margin_db"] >= fade_margin_db]
    rec = feasible[0]["sf"] if feasible else None
    sf_used = spreading_factor or rec or 12
    row = next(t for t in table if t["sf"] == sf_used)
    air_s = row["airtime_ms"] / 1000.0
    msgs_h = 3600 * duty_cycle_pct / 100.0 / air_s
    link_ok = row["margin_db"] >= fade_margin_db
    if rec is None:
        warns.append(f"không SF nào đạt lề {fade_margin_db:g} dB ở {distance_km:g} km: tăng độ cao/độ lợi anten, giảm khoảng cách hoặc thêm gateway")
    elif spreading_factor and not link_ok:
        warns.append(f"SF{spreading_factor} chỉ còn lề {row['margin_db']:.1f} dB < {fade_margin_db:g} dB")
    if row["airtime_ms"] > 400 and duty_cycle_pct <= 1:
        warns.append(f"airtime {row['airtime_ms']:.0f} ms: chỉ ≈ {msgs_h:.0f} bản tin/giờ với duty cycle {duty_cycle_pct:g}%")
    res = {"path_loss_db": loss, "rssi_dbm": rssi, "noise_floor_dbm": noise_floor, "table": table, "recommended_sf": rec,
           "sf_used": sf_used, "airtime_ms": row["airtime_ms"], "max_msgs_per_hour": msgs_h, "warnings": warns,
           "model": model}
    art = _emit(ws, out_path, "calc_lora_link_budget",
                {"model": model, "distance_km": distance_km, "frequency_mhz": frequency_mhz}, res)
    best = max(table, key=lambda t: t["sf"])
    summ = (f"Mô hình {model}: tổn hao {loss:.1f} dB ở {distance_km:g} km → RSSI {rssi:.1f} dBm "
            f"(EIRP ròng {eirp_net:.1f} dBm). Sàn nhiễu {noise_floor:.1f} dBm (BW {bandwidth_khz:g} kHz, NF {noise_figure_db:g} dB). "
            f"Độ nhạy SF7 {table[0]['sensitivity_dbm']:.1f} → SF12 {best['sensitivity_dbm']:.1f} dBm. "
            + (f"SF khuyến nghị: SF{rec} (lề {next(t for t in table if t['sf'] == rec)['margin_db']:.1f} dB ≥ {fade_margin_db:g} dB). " if rec
               else "Không có SF đạt lề yêu cầu. ")
            + f"Airtime SF{sf_used} payload {payload_bytes}+{lorawan_overhead_bytes} B = {row['airtime_ms']:.0f} ms → tối đa ≈ "
              f"{msgs_h:.0f} bản tin/giờ (duty {duty_cycle_pct:g}%). Tầm xa SF{sf_used} với lề {fade_margin_db:g} dB: "
              f"{row['max_range_km_with_fade_margin']:.2f} km. Giả định: mô hình truyền sóng lý tưởng, không tính che chắn/nhiễu; độ nhạy = −174+10log10(BW)+NF+SNR_min(SF)."
            + (" Cảnh báo: " + "; ".join(warns) + "." if warns else ""))
    return ToolResult(True, summ, [art], {"path_loss_db": round(loss, 3), "rssi_dbm": round(rssi, 3),
                                          "recommended_sf": rec, "airtime_ms": row["airtime_ms"],
                                          "margin_db": row["margin_db"], "max_msgs_per_hour": round(msgs_h, 1),
                                          "warnings": warns})


# ============================================================================= voltage drop
RHO20 = {"copper": 0.01724, "aluminium": 0.0282}       # ohm*mm^2/m at 20 C
ALPHA = {"copper": 0.00393, "aluminium": 0.00403}
STD_MM2 = [0.5, 0.75, 1.0, 1.5, 2.5, 4, 6, 10, 16, 25, 35, 50, 70, 95, 120, 150, 185, 240]
# Conservative reference ampacity (A), copper, PVC 70 C, 2 loaded conductors, in conduit (IEC 60364-5-52 method B1-like);
# sub-1.5 mm2 values are flexible-cord figures. Aluminium x 0.78. Reference only: verify per local code/installation.
AMPACITY_CU = {0.5: 3, 0.75: 6, 1.0: 10, 1.5: 15.5, 2.5: 21, 4: 28, 6: 36, 10: 50, 16: 68, 25: 89, 35: 110, 50: 134,
               70: 171, 95: 207, 120: 239, 150: 275, 185: 314, 240: 369}


def awg_to_mm2(awg: float) -> float:
    d_mm = 0.127 * 92 ** ((36 - awg) / 39)
    return math.pi / 4 * d_mm ** 2


@tool("calc_voltage_drop",
      "Tính sụt áp trên dây (DC, AC 1 pha, AC 3 pha), công suất tổn hao và đề xuất tiết diện dây tiêu chuẩn thoả "
      "sụt áp tối đa và dòng cho phép. Compute voltage drop and recommend wire gauge.",
      obj({"current_a": {"type": "number", "exclusiveMinimum": 0},
           "length_m": {"type": "number", "exclusiveMinimum": 0, "description": "chiều dài MỘT chiều, mét"},
           "area_mm2": {"type": "number", "exclusiveMinimum": 0, "description": "tiết diện dây hiện có (hoặc dùng awg)"},
           "awg": {"type": "number", "minimum": 0, "maximum": 40},
           "material": {"type": "string", "enum": ["copper", "aluminium"], "default": "copper"},
           "supply_voltage_v": {"type": "number", "exclusiveMinimum": 0},
           "system": {"type": "string", "enum": ["dc", "ac_1ph", "ac_3ph"], "default": "dc",
                      "description": "dc/ac_1ph: 2 chiều đi-về; ac_3ph: √3, điện áp dây"},
           "temp_c": {"type": "number", "minimum": -40, "maximum": 150, "default": 70, "description": "nhiệt độ dây khi vận hành"},
           "rho_ohm_mm2_per_m": {"type": "number", "exclusiveMinimum": 0,
                                "description": "ρ (rho) do đề bài cung cấp, Ω·mm²/m. Dùng trực tiếp, không hiệu chỉnh nhiệt độ."},
           "max_drop_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 50, "default": 3},
           "out_path": {"type": "string", "default": "calc_voltage_drop.json"}},
          ["current_a", "length_m", "supply_voltage_v"]),
      "write_workspace", "calc")
def calc_voltage_drop(ws, current_a, length_m, supply_voltage_v, area_mm2=None, awg=None, material="copper",
                      system="dc", temp_c=70.0, max_drop_pct=3.0, out_path="calc_voltage_drop.json", *,
                      rho_ohm_mm2_per_m=None):
    if rho_ohm_mm2_per_m is not None:
        rho = rho_ohm_mm2_per_m
        if not math.isfinite(rho) or rho <= 0:
            raise ValueError("ρ phải là số hữu hạn lớn hơn 0")
        rho_basis = f"ρ={rho:.6g} Ω·mm²/m theo giá trị đầu vào, không hiệu chỉnh nhiệt độ"
    else:
        rho = RHO20[material] * (1 + ALPHA[material] * (temp_c - 20))
        rho_basis = f"ρ({material}) = {RHO20[material]} Ω·mm²/m ở 20 °C hiệu chỉnh {temp_c:g} °C (ρ={rho:.5f})"
    k = math.sqrt(3) if system == "ac_3ph" else 2.0

    def drop(area):
        r_one_way = rho * length_m / area
        dv = k * current_a * r_one_way
        loss = (3 if system == "ac_3ph" else 2) * current_a ** 2 * r_one_way   # total conductor loss
        return dv, dv / supply_voltage_v * 100.0, loss

    amp_f = 1.0 if material == "copper" else 0.78

    def ok(area):
        return drop(area)[1] <= max_drop_pct and AMPACITY_CU[area] * amp_f >= current_a

    rec = next((a for a in STD_MM2 if ok(a)), None)
    cand = {}
    for a in ([area_mm2] if area_mm2 else []) + ([round(awg_to_mm2(awg), 4)] if awg is not None else []):
        cand = {"area_mm2": a}
        break
    given = cand.get("area_mm2")
    warns = []
    res: dict = {"rho_ohm_mm2_per_m": rho, "recommended_mm2": rec, "max_drop_pct": max_drop_pct}
    rows = []
    for a in STD_MM2:
        dv, pct, loss = drop(a)
        rows.append({"area_mm2": a, "drop_v": round(dv, 4), "drop_pct": round(pct, 3), "loss_w": round(loss, 3),
                     "ampacity_a": round(AMPACITY_CU[a] * amp_f, 1)})
    res["table"] = [r for r in rows if rec is None or r["area_mm2"] >= (rec / 2.5)][:6]
    if given:
        dv, pct, loss = drop(given)
        res.update({"given_area_mm2": given, "drop_v": dv, "drop_pct": pct, "loss_w": loss,
                    "ok": pct <= max_drop_pct})
        if pct > max_drop_pct:
            warns.append(f"sụt áp {pct:.2f}% > {max_drop_pct:g}%")
        nearest = min(STD_MM2, key=lambda s: abs(s - given))
        if AMPACITY_CU[nearest] * amp_f < current_a and abs(nearest - given) / given < 0.2:
            warns.append(f"dòng {current_a:g} A vượt dòng cho phép tham khảo ≈ {AMPACITY_CU[nearest] * amp_f:g} A của tiết diện ~{nearest:g} mm²")
    if rec is None:
        warns.append("không có tiết diện tiêu chuẩn ≤ 240 mm² đạt yêu cầu: chia nhiều dây song song hoặc tăng điện áp")
    res["warnings"] = warns
    inputs = {"system": system, "material": material}
    if rho_ohm_mm2_per_m is None:
        inputs["temp_c"] = temp_c
    else:
        inputs["rho_ohm_mm2_per_m"] = rho_ohm_mm2_per_m
    art = _emit(ws, out_path, "calc_voltage_drop", inputs, res)
    loop = (f"chiều dài MỘT chiều {length_m:g} m → mạch đi-về {2 * length_m:g} m (nếu {length_m:g} m đã là tổng đi-về "
            f"thì gọi lại với length_m={length_m / 2:g})" if system in ("dc", "ac_1ph") else f"chiều dài tuyến {length_m:g} m")
    head = (f"[{loop}] Dây {material} {given:.3g} mm² dài {length_m:g} m, {current_a:g} A, {system}: sụt áp {res['drop_v']:.3f} V = "
            f"{res['drop_pct']:.2f}% của {supply_voltage_v:g} V, tổn hao {res['loss_w']:.2f} W. " if given else
            f"[{loop}] Dây {material} dài {length_m:g} m, {current_a:g} A, {system}. ")
    summ = (head + (f"Khuyến nghị: tiết diện tiêu chuẩn nhỏ nhất đạt sụt áp ≤ {max_drop_pct:g}% và dòng cho phép = {rec:g} mm² "
                    f"(sụt áp {next(r for r in rows if r['area_mm2'] == rec)['drop_pct']:.2f}%). " if rec else "Không có tiết diện đạt yêu cầu. ")
            + f"Giả định: {rho_basis}; "
              "chỉ tính điện trở (bỏ qua điện kháng, cosφ=1); dòng cho phép là số tham khảo bảo thủ (PVC 70 °C, đi trong ống), "
              "cần kiểm theo tiêu chuẩn/điều kiện lắp đặt thực tế."
            + (" Cảnh báo: " + "; ".join(warns) + "." if warns else ""))
    data = {"recommended_mm2": rec, "rho": rho} | ({k_: res[k_] for k_ in ("drop_v", "drop_pct", "loss_w", "ok")} if given else {})
    data["warnings"] = warns
    return ToolResult(True, summ, [art], data)


# ============================================================================= data volume
@tool("calc_data_volume",
      "Ước lượng lưu lượng dữ liệu IoT: số bản tin/ngày, MB/tháng (payload + overhead MQTT/TCP), thông lượng broker "
      "(TB, đỉnh), dung lượng lưu trữ. Compute IoT data volume.",
      obj({"devices": {"type": "integer", "minimum": 1, "maximum": 10000000},
           "interval_s": {"type": "number", "exclusiveMinimum": 0, "description": "chu kỳ gửi mỗi thiết bị, giây"},
           "payload_bytes": {"type": "integer", "minimum": 1, "description": "kích thước payload; hoặc dùng fields"},
           "fields": {"type": "integer", "minimum": 1, "maximum": 500, "description": "số trường/bản tin (nếu không có payload_bytes)"},
           "bytes_per_field": {"type": "number", "minimum": 1, "default": 14, "description": "JSON ≈ 14 B/trường; nhị phân ≈ 2–4"},
           "topic_bytes": {"type": "integer", "minimum": 1, "default": 30},
           "qos": {"type": "integer", "enum": [0, 1, 2], "default": 0},
           "transport_overhead_bytes": {"type": "integer", "minimum": 0, "default": 40,
                                        "description": "TCP+IP mỗi gói (40); thêm ~29 nếu TLS record"},
           "peak_factor": {"type": "number", "minimum": 1, "default": 3, "description": "đỉnh/TB khi thiết bị gửi lệch pha"},
           "storage_bytes_per_row": {"type": "integer", "minimum": 1, "description": "mỗi bản tin trong CSDL (mặc định payload+32)"},
           "retention_days": {"type": "integer", "minimum": 0, "default": 365, "description": "0 = không tính lưu trữ"},
           "overhead_bytes": {"type": "integer", "minimum": 0, "description": "TỔNG overhead mỗi bản tin do đề bài cho "
                                                                           "(thay cho ước tính MQTT+TCP/IP của công cụ)"},
           "out_path": {"type": "string", "default": "calc_data_volume.json"}},
          ["devices", "interval_s"]),
      "write_workspace", "calc")
def calc_data_volume(ws, devices, interval_s, payload_bytes=None, fields=None, bytes_per_field=14.0, topic_bytes=30,
                     qos=0, transport_overhead_bytes=40, peak_factor=3.0, storage_bytes_per_row=None,
                     retention_days=365, out_path="calc_data_volume.json", overhead_bytes=None):
    if payload_bytes is None:
        if not fields:
            raise ValueError("cần payload_bytes hoặc fields")
        payload_bytes = int(round(2 + fields * bytes_per_field))   # braces + fields
    mqtt = 2 + 2 + topic_bytes + (2 if qos > 0 else 0)          # fixed header + topic length + topic (+ packet id)
    ack = {0: 0, 1: 4, 2: 12}[qos]                             # PUBACK / PUBREC+PUBREL+PUBCOMP (counted both ways)
    wire = payload_bytes + mqtt + transport_overhead_bytes
    if overhead_bytes is not None:          # the request states the per-message overhead: use exactly that
        mqtt, transport_overhead_bytes, ack = overhead_bytes, 0, 0
        wire = payload_bytes + overhead_bytes
    msgs_s = devices / interval_s
    per_day = msgs_s * 86400
    bytes_day = per_day * (wire + ack)
    mb_month_wire = bytes_day * 30 / 1e6
    mb_month_payload = per_day * payload_bytes * 30 / 1e6
    row = storage_bytes_per_row or payload_bytes + 32
    gb_ret = per_day * row * retention_days / 1e9
    res = {"payload_bytes": payload_bytes, "mqtt_overhead_bytes": mqtt, "wire_bytes_per_msg": wire + ack,
           "msgs_per_s": msgs_s, "peak_msgs_per_s": msgs_s * peak_factor, "synchronized_burst_msgs": devices,
           "msgs_per_day": per_day, "mb_per_month_wire": mb_month_wire, "mb_per_month_payload": mb_month_payload,
           "storage_gb_retention": gb_ret, "retention_days": retention_days,
           "uplink_kbps_avg": msgs_s * (wire + ack) * 8 / 1000}
    warns = []
    if msgs_s * peak_factor > 5000:
        warns.append("đỉnh > 5000 bản tin/s: cần broker cụm/bridge, kiểm tra giới hạn kết nối")
    if devices > 50000:
        warns.append("> 50k kết nối: kiểm tra giới hạn file descriptor/kết nối của broker")
    res["warnings"] = warns
    per_dev = mb_month_wire / devices
    res["mb_per_device_month_wire"] = per_dev
    res["gb_per_month_wire"] = mb_month_wire / 1000
    art = _emit(ws, out_path, "calc_data_volume", {"devices": devices, "interval_s": interval_s, "qos": qos,
                                                   "overhead_bytes": overhead_bytes}, res)
    over = (f"{overhead_bytes} B overhead (theo đề)" if overhead_bytes is not None else
            f"{mqtt} B MQTT + {transport_overhead_bytes} B TCP/IP{f' + {ack} B ack' if ack else ''}")
    summ = (f"{devices} thiết bị gửi mỗi {interval_s:g} s → {msgs_s:.4g} bản tin/s TB (đỉnh ≈ {msgs_s * peak_factor:.4g}/s với hệ số {peak_factor:g}; "
            f"nếu cùng đồng bộ tối đa {devices} bản tin trong 1 s), {per_day:,.0f} bản tin/ngày. Mỗi bản tin {payload_bytes} B payload + "
            f"{over} = {wire + ack} B. "
            f"Lưu lượng ≈ {per_dev:,.4g} MB/thiết bị/tháng; tổng {mb_month_wire:,.1f} MB/tháng = {mb_month_wire / 1000:,.3g} GB/tháng "
            f"(chỉ payload {mb_month_payload:,.1f} MB), ≈ {res['uplink_kbps_avg']:.3g} kbit/s TB. "
            + (f"Lưu trữ {retention_days} ngày ≈ {gb_ret:,.2f} GB ({row} B/dòng, chưa tính chỉ mục/nén). " if retention_days else "")
            + "Giả định: 1 tháng = 30 ngày, 1 MB = 10^6 B, không giữ phiên TCP mới mỗi bản tin, không tính TLS handshake/keepalive."
            + (" Cảnh báo: " + "; ".join(warns) + "." if warns else ""))
    return ToolResult(True, summ, [art], {k: res[k] for k in ("msgs_per_s", "msgs_per_day", "mb_per_month_wire",
                                                               "mb_per_device_month_wire", "gb_per_month_wire",
                                                               "mb_per_month_payload", "wire_bytes_per_msg",
                                                               "peak_msgs_per_s", "storage_gb_retention")} | {"warnings": warns})


# ============================================================================= generic step-by-step formula
_SAFE_FUNCS = {n: getattr(math, n) for n in ("sqrt", "log", "log10", "exp", "sin", "cos", "tan", "atan", "pi", "e",
                                             "floor", "ceil")}
_SAFE_FUNCS.update({"abs": abs, "min": min, "max": max, "round": round})


def _safe_eval(expr: str, env: dict) -> float:
    import ast
    tree = ast.parse(re.sub(r"(?<=\d),(?=\d)", ".", str(expr)).replace("^", "**").replace("×", "*"), mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
               ast.Name, ast.Load, ast.Call, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
               ast.USub, ast.UAdd)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"biểu thức không được phép: {type(node).__name__} trong {expr!r}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS):
            raise ValueError(f"hàm không được phép trong {expr!r} (chỉ: {', '.join(sorted(_SAFE_FUNCS))})")
        if isinstance(node, ast.Name) and node.id not in env and node.id not in _SAFE_FUNCS:
            raise ValueError(f"biến chưa định nghĩa '{node.id}' trong {expr!r} (khai báo ở inputs hoặc bước trước)")
    try:
        return float(eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, {**_SAFE_FUNCS, **env}))  # noqa: S307 — AST-whitelisted
    except (ZeroDivisionError, OverflowError, ValueError, TypeError) as exc:
        raise ValueError(f"không tính được {expr!r}: {type(exc).__name__}: {exc}")


_SAME_DIM_SCALES = {
    "W": ("kW", 1e-3, 1000.0),
    "kW": ("W", 1000.0, 0.0),
    "Wh": ("kWh", 1e-3, 1000.0),
    "kWh": ("Wh", 1000.0, 0.0),
    "ms": ("s", 1e-3, 1000.0),
    "s": ("ms", 1000.0, 0.0),
}


def _unit_equivalents(val: float, unit: str) -> dict[str, float]:
    spec = _SAME_DIM_SCALES.get((unit or "").strip())
    if not spec:
        return {}
    alt_unit, factor, min_abs = spec
    if min_abs > 0 and abs(val) >= min_abs:
        return {alt_unit: val * factor}
    if min_abs == 0 and 0 < abs(val) < 1:
        return {alt_unit: val * factor}
    return {}


@tool("calc_serial_timing",
      "Tính thời gian truyền khung và chu kỳ quét bus nối tiếp (RS-485/UART/Modbus RTU) từ baud_rate, bits_per_character "
      "(vd 8E1/8N2 = 11 bit; 8N1 = 10 bit), byte request/response, trễ slave, khoảng im lặng (3,5 ký tự) và retry thiết bị offline. "
      "Compute serial bus transaction and scan cycle timing.",
      obj({"baud_rate": {"type": "number", "exclusiveMinimum": 0},
           "bits_per_character": {"type": "integer", "minimum": 8, "maximum": 13, "description": "8E1/8O1/8N2=11, 8N1=10"},
           "request_bytes": {"type": "integer", "minimum": 1},
           "response_bytes": {"type": "integer", "minimum": 1},
           "slave_delay_ms": {"type": "number", "minimum": 0, "default": 0},
           "silence_chars": {"type": "number", "minimum": 0, "default": 3.5},
           "online_devices": {"type": "integer", "minimum": 0, "default": 1},
           "offline_devices": {"type": "integer", "minimum": 0, "default": 0},
           "offline_timeout_ms": {"type": "number", "minimum": 0, "default": 0},
           "offline_attempts": {"type": "integer", "minimum": 1, "default": 1},
           "out_path": {"type": "string", "default": "calc_serial_timing.json"}},
          ["baud_rate", "bits_per_character", "request_bytes", "response_bytes"]),
      "write_workspace", "calc")
def calc_serial_timing(ws, baud_rate, bits_per_character, request_bytes, response_bytes,
                       slave_delay_ms=0.0, silence_chars=3.5, online_devices=1,
                       offline_devices=0, offline_timeout_ms=0.0, offline_attempts=1,
                       out_path="calc_serial_timing.json"):
    char_ms = (bits_per_character / float(baud_rate)) * 1000.0
    tx_ms = request_bytes * char_ms
    rx_ms = response_bytes * char_ms
    silence_ms = silence_chars * char_ms
    normal_tx_ms = tx_ms + float(slave_delay_ms) + rx_ms + silence_ms
    offline_one_try_ms = tx_ms + float(offline_timeout_ms)
    total_ms = online_devices * normal_tx_ms + offline_devices * offline_attempts * offline_one_try_ms
    total_s = total_ms / 1000.0
    res = {
        "char_ms": char_ms, "request_ms": tx_ms, "response_ms": rx_ms, "silence_ms": silence_ms,
        "normal_transaction_ms": normal_tx_ms, "offline_attempt_ms": offline_one_try_ms,
        "total_cycle_ms": total_ms, "total_cycle_s": total_s,
    }
    art = _emit(ws, out_path, "calc_serial_timing",
                {"baud_rate": baud_rate, "bits_per_character": bits_per_character,
                 "request_bytes": request_bytes, "response_bytes": response_bytes,
                 "online_devices": online_devices, "offline_devices": offline_devices}, res)
    summ = (f"1 giao dịch bình thường = {fnum(normal_tx_ms)} ms (request {fnum(tx_ms)} ms + trễ slave {fnum(slave_delay_ms)} ms + "
            f"response {fnum(rx_ms)} ms + im lặng {fnum(silence_ms)} ms ở {fnum(baud_rate)} baud, {bits_per_character} bit/ký tự). "
            f"Tổng chu kỳ ({online_devices} online, {offline_devices} offline × {offline_attempts} lần thử) = "
            f"{fnum(total_s)} s ({fnum(total_ms)} ms). Ghi {art}.")
    return ToolResult(True, summ, [art], res)


@tool("calc_formula",
      "Tính theo CÔNG THỨC TỪNG BƯỚC (mọi bài tính không có công cụ chuyên dụng: công suất bơm, điện năng, tiền điện, "
      "chuỗi PV, COP, thời gian chạy...). Khai báo inputs (tên biến -> số, kèm đơn vị trong units) và steps theo thứ tự "
      "[{name, expr, unit}], expr dùng + - * / ** ( ) và sqrt/log/exp/min/max/round/floor/ceil. Mọi bước trung gian được "
      "ghi lại để báo cáo. Step-by-step formula calculator.",
      obj({"inputs": {"type": "object", "description": "vd {\"Q_m3h\": 85, \"H_m\": 42, \"eta_pump\": 0.68}"},
           "units": {"type": "object", "description": "đơn vị của inputs, vd {\"Q_m3h\": \"m3/h\"}"},
           "steps": {"type": "array", "minItems": 1, "maxItems": 30, "items": obj({
               "name": {"type": "string", "minLength": 1, "maxLength": 40},
               "expr": {"type": "string", "minLength": 1, "maxLength": 300},
               "unit": {"type": "string", "maxLength": 20},
               "label": {"type": "string", "maxLength": 160}}, ["name", "expr"])},
           "out_path": {"type": "string", "default": "calc_formula.json"}},
          ["inputs", "steps"]),
      "write_workspace", "calc")
def calc_formula(ws, inputs, steps, units=None, out_path="calc_formula.json"):
    env: dict = {}
    for k, v in (inputs or {}).items():
        if not str(k).isidentifier():
            raise ValueError(f"tên biến không hợp lệ: {k!r} (dùng chữ, số, _)")
        try:
            env[k] = float(str(v).replace(",", ".")) if not isinstance(v, (int, float)) else float(v)
        except ValueError:
            raise ValueError(f"input {k}={v!r} không phải số")
    rows = []
    for st in steps:
        name = str(st["name"])
        if not name.isidentifier():
            raise ValueError(f"tên bước không hợp lệ: {name!r}")
        val = _safe_eval(st["expr"], env)
        if math.isnan(val) or math.isinf(val):
            raise ValueError(f"bước {name} = {val} (chia cho 0 / ngoài miền)")
        env[name] = val
        eq = _unit_equivalents(val, st.get("unit", ""))
        rows.append({"name": name, "expr": st["expr"], "value": val, "unit": st.get("unit", ""),
                     "label": st.get("label", ""), "equivalents": eq})
    path = _emit(ws, out_path, "calc_formula", {"inputs": inputs, "units": units or {}}, {"steps": rows})
    lines = []
    for r in rows:
        alt = ", ".join(f"{fnum(v)} {u}" for u, v in r["equivalents"].items())
        alt_txt = f" (= {alt})" if alt else ""
        lines.append(f"{r['label'] or r['name']}: {r['name']} = {r['expr']} = {fnum(r['value'])} {r['unit']}{alt_txt}".rstrip())
    return ToolResult(True, "Các bước tính (đúng theo công thức đã khai): " + "; ".join(lines) + f". Ghi {path}.", [path],
                      data={"steps": rows, "result": {r["name"]: r["value"] for r in rows}})
