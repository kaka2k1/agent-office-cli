"""Smart Charging & Dynamic Load Balancing (DLB) Optimizer.

Bộ tối ưu hóa sạc thông minh và cân bằng tải động theo chuẩn OCPP 1.6J / 2.0.1
và tiêu chuẩn an toàn lưới điện IEC 61851.

Thuật toán giải bài toán phân bổ dòng sạc thời gian thực:
- Tuân thủ nghiêm ngặt giới hạn phụ tải trạm / máy biến áp (P_grid, I_grid).
- Tích hợp phụ tải tòa nhà (Building Base Load) và điện mặt trời mái nhà (Solar PV).
- Phân bổ công bằng (Fair-Share) hoặc theo độ khẩn cấp (Earliest Deadline First - EDF).
- Chống lệch pha 3 pha (3-Phase Load Balancing) bảo vệ dây trung tính.
- Xuất ChargingProfile chuẩn OCPP sẵn sàng gửi xuống thiết bị.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

PriorityLevel = Literal["VIP", "HIGH", "NORMAL", "LOW"]
PRIORITY_WEIGHTS: dict[PriorityLevel, float] = {
    "VIP": 3.0,
    "HIGH": 2.0,
    "NORMAL": 1.0,
    "LOW": 0.5,
}

IEC_MIN_CHARGING_CURRENT = 6.0  # Chuẩn IEC 61851: Dưới 6A súng sạc phải tạm dừng (0A)


@dataclass
class EVSession:
    session_id: str
    charger_id: str
    connector_id: int
    phases: int = 3  # 1 hoặc 3 pha
    connected_phase: str = "L1-L2-L3"  # "L1", "L2", "L3" hoặc "L1-L2-L3"
    current_soc_percent: float = 20.0
    target_soc_percent: float = 80.0
    battery_capacity_kwh: float = 60.0
    max_current_a: float = 32.0
    min_current_a: float = IEC_MIN_CHARGING_CURRENT
    minutes_remaining: float = 120.0  # Thời gian dự kiến rời trạm
    priority: PriorityLevel = "NORMAL"
    minutes_waiting: float = 0.0  # Consecutive time without charging, supplied by the caller.

    @property
    def energy_needed_kwh(self) -> float:
        deficit = max(0.0, self.target_soc_percent - self.current_soc_percent)
        return round((deficit / 100.0) * self.battery_capacity_kwh, 2)


@dataclass
class AllocationResult:
    session_id: str
    charger_id: str
    connector_id: int
    phases: int
    allocated_current_a: float
    allocated_power_kw: float
    charging_status: Literal["CHARGING", "PAUSED", "COMPLETED"]
    urgency_score: float
    ocpp_charging_profile: dict[str, Any]
    energy_needed_kwh: float
    energy_available_before_departure_kwh: float
    energy_shortfall_kwh: float
    pause_reason: Literal["departure_elapsed", "insufficient_current"] | None


@dataclass
class SmartChargingPlan:
    status: str
    mode: str
    site_limit_amps_per_phase: float
    grid_power_limit_kw: float
    solar_generation_kw: float
    building_load_kw: float
    net_available_power_kw: float
    total_allocated_power_kw: float
    phase_currents_a: dict[str, float]  # L1, L2, L3
    phase_unbalance_percent: float
    allocations: list[AllocationResult]
    summary_markdown: str


def calculate_power_kw(current_a: float, phases: int, voltage_v: float = 230.0) -> float:
    """Tính công suất kW từ dòng và số pha (230V pha-trung tính, cos phi ~ 1.0)."""
    if current_a <= 0.0:
        return 0.0
    if phases == 1:
        return round((current_a * voltage_v) / 1000.0, 2)
    # 3 pha: P = sqrt(3) * V_LL * I = 3 * V_LN * I
    return round((3.0 * voltage_v * current_a) / 1000.0, 2)


def generate_ocpp_profile(session: EVSession, allocated_current_a: float,
                          profile_id: int = 1) -> dict[str, Any]:
    """Sinh ChargingProfile chuẩn OCPP 1.6J / 2.0.1 để gửi lệnh SetChargingProfile."""
    return {
        "connectorId": session.connector_id,
        "csChargingProfiles": {
            "chargingProfileId": profile_id,
            "stackLevel": 1,
            "chargingProfilePurpose": "TxDefaultProfile",
            "chargingProfileKind": "Absolute",
            "chargingSchedule": {
                "chargingRateUnit": "A",
                "chargingSchedulePeriod": [
                    {
                        "startPeriod": 0,
                        "limit": round(allocated_current_a, 1),
                        "numberPhases": session.phases,
                    }
                ],
                "minChargingRate": IEC_MIN_CHARGING_CURRENT,
            },
        },
    }


def optimize_charging_depot(
    sessions: list[EVSession],
    site_limit_amps_per_phase: float = 100.0,
    grid_power_limit_kw: float | None = None,
    solar_generation_kw: float = 0.0,
    building_load_kw: float = 0.0,
    mode: Literal["fair_share", "priority_deadline", "phase_balanced"] = "priority_deadline",
    voltage_v: float = 230.0,
) -> SmartChargingPlan:
    """Thuật toán phân bổ công suất trạm sạc tối ưu bảo vệ lưới điện."""
    if mode not in ("fair_share", "priority_deadline", "phase_balanced"):
        raise ValueError("Chế độ phân bổ không hợp lệ")
    if not math.isfinite(voltage_v) or voltage_v <= 0:
        raise ValueError("Điện áp pha phải là số hữu hạn, lớn hơn 0")
    for label, value in (
        ("Giới hạn dòng mỗi pha", site_limit_amps_per_phase),
        ("Công suất mặt trời", solar_generation_kw),
        ("Phụ tải tòa nhà", building_load_kw),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{label} phải là số hữu hạn, không âm")
    # Quy đổi giới hạn trạm
    if grid_power_limit_kw is None:
        # 3 pha 230V/400V: P_max = 3 * 230V * I_max
        grid_power_limit_kw = (3.0 * voltage_v * site_limit_amps_per_phase) / 1000.0
    if not math.isfinite(grid_power_limit_kw) or grid_power_limit_kw < 0:
        raise ValueError("Giới hạn công suất lưới phải là số hữu hạn, không âm")

    net_available_kw = max(0.0, grid_power_limit_kw + solar_generation_kw - building_load_kw)
    if not math.isfinite(net_available_kw):
        raise ValueError("Công suất khả dụng vượt dải biểu diễn")
    # Dòng khả dụng mỗi pha
    phases = ("L1", "L2", "L3")
    site_capacity = Fraction(str(site_limit_amps_per_phase))
    net_capacity = Fraction(str(net_available_kw)) * 1000 / (3 * Fraction(str(voltage_v)))
    capacity = max(0, min(site_capacity, net_capacity) * 10 // 1)

    if not sessions:
        return SmartChargingPlan(
            status="ok",
            mode=mode,
            site_limit_amps_per_phase=site_limit_amps_per_phase,
            grid_power_limit_kw=round(grid_power_limit_kw, 2),
            solar_generation_kw=round(solar_generation_kw, 2),
            building_load_kw=round(building_load_kw, 2),
            net_available_power_kw=round(net_available_kw, 2),
            total_allocated_power_kw=0.0,
            phase_currents_a={"L1": 0.0, "L2": 0.0, "L3": 0.0},
            phase_unbalance_percent=0.0,
            allocations=[],
            summary_markdown="# Kế hoạch Sạc Thông minh (Smart Charging)\n\nKhông có phiên sạc nào đang hoạt động.",
        )

    # 1. Tính toán điểm khẩn cấp (Urgency Score)
    scored_sessions: list[tuple[EVSession, float]] = []
    for s in sessions:
        if not (0 <= s.current_soc_percent <= 100 and 0 <= s.target_soc_percent <= 100):
            raise ValueError("SoC hiện tại và mục tiêu phải nằm trong 0–100%")
        if not math.isfinite(s.battery_capacity_kwh) or s.battery_capacity_kwh <= 0:
            raise ValueError("Dung lượng pin phải là số hữu hạn, lớn hơn 0")
        if any(not math.isfinite(value) or value < 0 for value in (s.min_current_a, s.max_current_a)):
            raise ValueError("Giới hạn dòng của phiên phải là số hữu hạn, không âm")
        if not math.isfinite(s.minutes_remaining):
            raise ValueError("Thời gian còn lại phải là số hữu hạn")
        if not math.isfinite(s.minutes_waiting) or s.minutes_waiting < 0:
            raise ValueError("Thời gian chờ phải là số hữu hạn, không âm")
        if s.energy_needed_kwh <= 0.001 or s.minutes_remaining <= 0:
            score = 0.0
        else:
            hours = max(0.1, s.minutes_remaining / 60.0)
            p_mult = PRIORITY_WEIGHTS.get(s.priority, 1.0)
            score = round(p_mult * (s.energy_needed_kwh / hours), 2)
            if not math.isfinite(score):
                raise ValueError("Điểm khẩn cấp vượt dải biểu diễn")
        scored_sessions.append((s, score))

    allocations: list[AllocationResult] = []

    # Use integer tenths of an amp so the emitted profile cannot round above a constraint.
    active = []
    session_ids = set()
    connectors = set()
    for session, score in scored_sessions:
        if session.session_id in session_ids:
            raise ValueError("Mã phiên sạc bị trùng")
        session_ids.add(session.session_id)
        if type(session.connector_id) is not int or session.connector_id <= 0:
            raise ValueError("Mã đầu sạc phải là số nguyên dương")
        connector = session.charger_id, session.connector_id
        if connector in connectors:
            raise ValueError(f"Đầu sạc {session.charger_id} / {session.connector_id} có nhiều phiên")
        connectors.add(connector)
        if session.phases not in (1, 3):
            raise ValueError("Phiên sạc phải dùng một hoặc ba pha")
        if session.phases == 1 and session.connected_phase not in phases:
            raise ValueError("Phiên một pha cần khai báo L1, L2 hoặc L3")
        connected = phases if session.phases == 3 else (session.connected_phase,)
        if session.energy_needed_kwh > 0 and session.minutes_remaining > 0:
            max_units = Fraction(str(session.max_current_a)) * 10 // 1
            minimum = max(Fraction(str(session.min_current_a)), Fraction(str(IEC_MIN_CHARGING_CURRENT)))
            min_units = math.ceil(minimum * 10)
            required_units = math.ceil(
                Fraction(str(session.energy_needed_kwh)) * 600_000
                / (session.phases * Fraction(str(voltage_v)) * Fraction(str(session.minutes_remaining)))
            )
            useful_limit = min(max_units, max(min_units, required_units))
            active.append((session, score, connected, useful_limit, min_units))

    remaining = dict.fromkeys(phases, capacity)
    allocation_units = {}
    if mode == "fair_share":
        active.sort(key=lambda item: item[0].minutes_waiting, reverse=True)
    else:
        active.sort(key=lambda item: (item[1], item[0].phases if mode == "phase_balanced" else 0), reverse=True)
    for session, _, connected, max_units, min_units in active:
        headroom = min(remaining[phase] for phase in connected)
        if min(max_units, headroom) >= min_units:
            initial = min_units if mode == "fair_share" else min(max_units, headroom)
            allocation_units[session.session_id] = initial
            for phase in connected:
                remaining[phase] -= initial

    if mode == "fair_share":
        # Reserve operating minimums before sharing the leftover capacity.
        admitted = [(session.session_id, connected, maximum)
                    for session, _, connected, maximum, _ in active if session.session_id in allocation_units]
        while admitted:
            admitted = [(key, connected, maximum) for key, connected, maximum in admitted
                        if allocation_units[key] < maximum and all(remaining[phase] for phase in connected)]
            shares = {phase: max(1, remaining[phase] // count) for phase in phases
                      if (count := sum(phase in connected for _, connected, _ in admitted))}
            for key, connected, maximum in admitted:
                increment = min(maximum - allocation_units[key],
                                *(min(shares[phase], remaining[phase]) for phase in connected))
                allocation_units[key] += increment
                for phase in connected:
                    remaining[phase] -= increment

    phase_currents = {phase: (capacity - remaining[phase]) / 10 for phase in phases}
    total_power = sum(phase_currents.values()) * voltage_v / 1000

    for idx, (s, score) in enumerate(scored_sessions, 1):
        alloc_cur = allocation_units.get(s.session_id, 0) / 10
        alloc_kw = calculate_power_kw(alloc_cur, s.phases, voltage_v)
        # Use the allocated current rather than the rounded power shown in the table.
        energy_available = alloc_cur * s.phases * voltage_v * max(0, s.minutes_remaining) / 60_000
        status = "CHARGING" if alloc_cur else "COMPLETED" if s.energy_needed_kwh <= 0 else "PAUSED"
        pause_reason = None
        if status == "PAUSED":
            pause_reason = "departure_elapsed" if s.minutes_remaining <= 0 else "insufficient_current"
        prof = generate_ocpp_profile(s, alloc_cur, profile_id=idx)
        allocations.append(AllocationResult(
            session_id=s.session_id,
            charger_id=s.charger_id,
            connector_id=s.connector_id,
            phases=s.phases,
            allocated_current_a=alloc_cur,
            allocated_power_kw=alloc_kw,
            charging_status=status,
            urgency_score=score,
            ocpp_charging_profile=prof,
            energy_needed_kwh=s.energy_needed_kwh,
            energy_available_before_departure_kwh=round(energy_available, 3),
            energy_shortfall_kwh=round(max(0.0, s.energy_needed_kwh - energy_available), 3),
            pause_reason=pause_reason,
        ))

    # Tính độ lệch pha: (max - min) / avg * 100
    p_vals = list(phase_currents.values())
    p_avg = sum(p_vals) / 3.0
    if p_avg > 0.0:
        unbalance = round(((max(p_vals) - min(p_vals)) / p_avg) * 100.0, 1)
    else:
        unbalance = 0.0

    summary_md = _generate_smart_charging_markdown(
        mode, site_limit_amps_per_phase, grid_power_limit_kw,
        solar_generation_kw, building_load_kw, net_available_kw,
        total_power, phase_currents, unbalance, allocations
    )

    return SmartChargingPlan(
        status="ok",
        mode=mode,
        site_limit_amps_per_phase=site_limit_amps_per_phase,
        grid_power_limit_kw=round(grid_power_limit_kw, 2),
        solar_generation_kw=round(solar_generation_kw, 2),
        building_load_kw=round(building_load_kw, 2),
        net_available_power_kw=round(net_available_kw, 2),
        total_allocated_power_kw=round(total_power, 2),
        phase_currents_a={k: round(v, 1) for k, v in phase_currents.items()},
        phase_unbalance_percent=unbalance,
        allocations=allocations,
        summary_markdown=summary_md,
    )


def _generate_smart_charging_markdown(
    mode: str, site_amps: float, grid_kw: float, solar_kw: float,
    building_kw: float, net_kw: float, total_kw: float,
    phases: dict[str, float], unbalance: float, allocations: list[AllocationResult]
) -> str:
    lines = [
        "# Kế hoạch Tối ưu Sạc Thông minh & Cân bằng Tải (Smart Charging & DLB)",
        "",
        f"- **Thuật toán điều phối:** `{mode.upper()}`",
        f"- **Giới hạn máy biến áp trạm:** `{site_amps} A/pha` (~ `{grid_kw:.1f} kW`)",
        f"- **Năng lượng mặt trời phát:** `{solar_kw:.1f} kW` | **Phụ tải tòa nhà:** `{building_kw:.1f} kW`",
        f"- **Công suất khả dụng cho EV:** **{net_kw:.1f} kW**",
        f"- **Tổng công suất cấp phát thực tế:** **{total_kw:.1f} kW** (Tải: `{round((total_kw / max(0.1, net_kw)) * 100, 1)}%`)",
        f"- **Dòng các pha:** `L1: {phases['L1']:.1f}A`, `L2: {phases['L2']:.1f}A`, `L3: {phases['L3']:.1f}A`",
        f"- **Độ lệch pha (Phase Unbalance):** **{unbalance}%**" + (" *(Cảnh báo > 15%)*" if unbalance > 15 else " *(Tốt < 15%)*"),
        "",
        "---",
        "",
        "## Bảng Phân bổ Dòng sạc & Trạng thái Phiên (OCPP SetChargingProfile)",
        "",
        "| STT | Mã Phiên | Trụ & Cổng | Số pha | Dòng cấp (A) | Công suất (kW) | Dự kiến thiếu (kWh) | Điểm khẩn cấp | Trạng thái |",
        "|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for idx, a in enumerate(allocations, 1):
        st_badge = "🟢 SẠC" if a.charging_status == "CHARGING" else ("🟡 TẠM DỪNG (0A)" if a.charging_status == "PAUSED" else "✅ ĐẦY PIN")
        if a.pause_reason == "departure_elapsed":
            st_badge += " · Đã tới giờ rời"
        lines.append(
            f"| {idx} | `{a.session_id}` | `{a.charger_id}:{a.connector_id}` | {a.phases}P | "
            f"**{a.allocated_current_a} A** | {a.allocated_power_kw} kW | "
            f"{a.energy_shortfall_kwh:g} | {a.urgency_score} | {st_badge} |"
        )

    lines.extend([
        "",
        "Dự báo thiếu điện năng giả định dòng cấp giữ nguyên đến giờ rời trạm và chưa tính tổn hao.",
        "",
        "> [!NOTE]",
        "> Thuật toán đảm bảo 100% tuân thủ tiêu chuẩn IEC 61851: nếu dòng khả dụng dưới 6.0A, phiên sạc tự động chuyển sang tạm dừng an toàn (0A) thay vì cấp phát dòng không hợp lệ.",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tối ưu sạc thông minh & cân bằng tải trạm sạc xe điện")
    parser.add_argument("--site-amps", type=float, default=100.0, help="Giới hạn dòng mỗi pha (A)")
    parser.add_argument("--solar-kw", type=float, default=15.0, help="Công suất điện mặt trời (kW)")
    parser.add_argument("--building-kw", type=float, default=20.0, help="Phụ tải tòa nhà (kW)")
    parser.add_argument("--mode", choices=["fair_share", "priority_deadline", "phase_balanced"],
                        default="priority_deadline", help="Chế độ phân bổ")
    parser.add_argument("--scenario", help="Tệp kịch bản JSON chứa danh sách xe")
    parser.add_argument("--json", action="store_true", help="Xuất kết quả JSON")
    args = parser.parse_args(argv)

    sessions: list[EVSession] = []
    if args.scenario:
        p = Path(args.scenario)
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            for item in data.get("sessions", []):
                sessions.append(EVSession(**item))
    else:
        # Kịch bản mặc định 4 xe: 1 xe cứu thương VIP, 1 xe văn phòng sắp về, 2 xe bình thường
        sessions = [
            EVSession(session_id="tx-vip-01", charger_id="evse-01", connector_id=1, phases=3,
                      current_soc_percent=15, target_soc_percent=90, minutes_remaining=30, priority="VIP"),
            EVSession(session_id="tx-fleet-02", charger_id="evse-01", connector_id=2, phases=3,
                      current_soc_percent=40, target_soc_percent=80, minutes_remaining=60, priority="HIGH"),
            EVSession(session_id="tx-staff-03", charger_id="evse-02", connector_id=1, phases=1,
                      connected_phase="L1", current_soc_percent=50, target_soc_percent=80,
                      minutes_remaining=180, priority="NORMAL"),
            EVSession(session_id="tx-guest-04", charger_id="evse-02", connector_id=2, phases=1,
                      connected_phase="L2", current_soc_percent=65, target_soc_percent=80,
                      minutes_remaining=240, priority="LOW"),
        ]

    plan = optimize_charging_depot(
        sessions=sessions,
        site_limit_amps_per_phase=args.site_amps,
        solar_generation_kw=args.solar_kw,
        building_load_kw=args.building_kw,
        mode=args.mode,
    )

    if args.json:
        data = asdict(plan)
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(plan.summary_markdown)

    return 0


if __name__ == "__main__":
    sys.exit(main())
