"""UAV mission-planning agent (runner `uav_plan`, audit gap G8): natural-language request -> checked PX4 SITL plan.

The model never types coordinates by hand: `make_pattern` computes waypoints deterministically (square, rectangle,
circle, line, lawnmower survey, or an explicit list), `set_params` sets takeoff/return altitude and timeout, and
`check_plan` is the oracle: uav_mission.validate_plan (console shape/limits) PLUS planning checks — geofence radius
from home, altitude band, waypoint spacing, and a flight-time estimate that must fit inside timeout_s (<= 300 s).
`save_plan` refuses until check_plan passes and writes mission_plan.json. Nothing flies here: running the plan is the
separate `uav_mission` runner, which always needs operator approval and is SIMULATION_ONLY.

Env: AO_UAV_GEOFENCE_M (default 60), AO_UAV_ALT_MIN_M / AO_UAV_ALT_MAX_M (2 / 30), AO_UAV_CRUISE_MPS (3).
"""
from __future__ import annotations

import json
import math
import re
import os

from .code_agent import TOOL_SPECS, Spec, ToolLoop, _clip
from .runners import RunContext, RunResult
from .uav_mission import MAX_TIMEOUT_S, MAX_WAYPOINTS, validate_plan

UAV_SPECS = {
    "make_pattern": (
        "Tạo waypoint CHÍNH XÁC bằng hình học (không tự tính tay). shape: square (size=cạnh), rectangle (size=dài theo "
        "Bắc, width=rộng theo Đông), circle (size=bán kính, points), line (size=chiều dài, heading_deg: 0=Bắc, 90=Đông, "
        "points), lawnmower (size=dài theo Bắc, width=rộng theo Đông, spacing=khoảng cách làn), custom (waypoints). "
        "center_north/center_east: tâm hình (square/rectangle/circle/lawnmower) hoặc điểm đầu (line), tính từ nhà (m). "
        "anchor (square/rectangle/lawnmower): 'center' (mặc định) hoặc góc 'sw'/'se'/'nw'/'ne' — khi người dùng cho "
        "vị trí một GÓC thì đặt anchor đó và center_north/center_east = toạ độ góc; 'n'/'s'/'e'/'w' = trung điểm cạnh "
        "Bắc/Nam/Đông/Tây. lawnmower: lanes = số làn (thay cho width), anchor='start' = điểm đầu làn đầu tiên; "
        "lane_dir='ns' (mặc định): làn chạy Bắc, xếp dần về Đông; 'ew': làn chạy Đông, xếp dần về Nam; size = chiều "
        "dài làn. "
        "custom: waypoints [{north, east}] — giữ đúng thứ tự (north, east) người dùng ghi.",
        {"shape": {"type": "string", "enum": ["square", "rectangle", "circle", "line", "lawnmower", "custom"]},
         "altitude": {"type": "number"}, "size": {"type": "number"}, "width": {"type": "number"},
         "spacing": {"type": "number"}, "points": {"type": "integer"}, "heading_deg": {"type": "number"},
         "center_north": {"type": "number"}, "center_east": {"type": "number"},
         "anchor": {"type": "string", "enum": ["center", "sw", "se", "nw", "ne", "n", "s", "e", "w", "start"]},
         "lanes": {"type": "integer"}, "lane_dir": {"type": "string", "enum": ["ns", "ew"]},
         "waypoints": {"type": "array", "items": {"type": "object"}}}, ["shape", "altitude"]),
    "set_params": ("Đặt tham số chung: takeoff_altitude_m, return_altitude_m, timeout_s (≤300), scenario_id.",
                   {"takeoff_altitude_m": {"type": "number"}, "return_altitude_m": {"type": "number"},
                    "timeout_s": {"type": "number"}, "scenario_id": {"type": "string"}}, []),
    "check_plan": ("Kiểm kế hoạch hiện tại: định dạng console, geofence, độ cao, khoảng cách, ước tính thời gian bay "
                   "so với timeout. Trả danh sách lỗi cụ thể.", {}, []),
    "save_plan": ("Ghi mission_plan.json (chỉ được khi check_plan đạt).", {}, []),
}
UAV_TOOLS = ["make_pattern", "set_params", "check_plan", "save_plan", "read_file", "list_files"]


def limits() -> dict:
    return {"geofence_m": float(os.environ.get("AO_UAV_GEOFENCE_M", "60")),
            "alt_min": float(os.environ.get("AO_UAV_ALT_MIN_M", "2")),
            "alt_max": float(os.environ.get("AO_UAV_ALT_MAX_M", "30")),
            "cruise": float(os.environ.get("AO_UAV_CRUISE_MPS", "3"))}


def pattern(shape: str, altitude: float, size: float = 0, width: float | None = None, spacing: float | None = None,
            points: int | None = None, heading_deg: float = 0, center_north: float = 0, center_east: float = 0,
            waypoints: list | None = None, anchor: str = "center", lanes: int | None = None,
            lane_dir: str = "ns") -> list[dict]:
    a, cn, ce = float(altitude), float(center_north or 0), float(center_east or 0)
    anchor = str(anchor or "center").lower()
    if shape == "lawnmower" and lanes and spacing:
        span = (int(lanes) - 1) * float(spacing)           # n lanes `spacing` apart span (n-1)*spacing
        if width and abs(float(width) - span) > 0.5:
            k = int(math.floor(float(width) / float(spacing) + 1e-9)) + 1
            raise ValueError(f"lanes={lanes} với spacing={float(spacing):g} trải {span:g} m nhưng width={float(width):g} m: "
                             f"mâu thuẫn. Bề rộng {float(width):g} m, cách làn {float(spacing):g} m = {k} làn. Giữ ĐÚNG "
                             "thông số người dùng ghi trong yêu cầu (nếu họ nêu bề rộng thì bỏ lanes, nếu nêu số làn thì "
                             "bỏ width).")
        width = span
    ew = shape == "lawnmower" and str(lane_dir or "ns").lower() == "ew"
    # ew: built as north-south lanes (size = lane length, width = span) and rotated at the end
    if anchor in ANCHORS and anchor != "center" and shape in ("square", "rectangle", "lawnmower"):
        # shift the given corner / edge-midpoint / start point to the shape centre (extent N = size, E = width)
        ext_n = float(size or 0) if not ew else float(width or 0)
        ext_e = (float(size or 0) if shape == "square" else float(width or 0)) if not ew else float(size or 0)
        if anchor == "start":
            anchor = "sw" if not ew else "nw"              # lane 1 starts at the SW end (N-S lanes) / NW end (E-W)
        if "s" in anchor:
            cn += ext_n / 2
        if "n" in anchor:
            cn -= ext_n / 2
        if "w" in anchor:
            ce += ext_e / 2
        if "e" in anchor:
            ce -= ext_e / 2

    def wp(n, e):
        return {"north": round(n, 3), "east": round(e, 3), "altitude": a}
    if shape == "custom":
        return [{"north": float(w["north"]), "east": float(w["east"]), "altitude": float(w.get("altitude", a))}
                for w in waypoints or []]
    size = float(size or 0)
    if size <= 0:
        raise ValueError("size phải > 0")
    if shape == "square":
        h = size / 2
        return [wp(cn + h, ce - h), wp(cn + h, ce + h), wp(cn - h, ce + h), wp(cn - h, ce - h)]
    if shape == "rectangle":
        w = float(width or 0)
        if w <= 0:
            raise ValueError("rectangle cần width > 0")
        return [wp(cn + size / 2, ce - w / 2), wp(cn + size / 2, ce + w / 2), wp(cn - size / 2, ce + w / 2),
                wp(cn - size / 2, ce - w / 2)]
    if shape == "circle":
        k = int(points or 8)
        if not 3 <= k <= MAX_WAYPOINTS:
            raise (TooManyWaypoints if k > MAX_WAYPOINTS else ValueError)(f"circle cần 3..{MAX_WAYPOINTS} điểm")
        return [wp(cn + size * math.cos(2 * math.pi * i / k), ce + size * math.sin(2 * math.pi * i / k)) for i in range(k)]
    if shape == "line":
        k = int(points or 2)
        if not 2 <= k <= MAX_WAYPOINTS:
            raise (TooManyWaypoints if k > MAX_WAYPOINTS else ValueError)(f"line cần 2..{MAX_WAYPOINTS} điểm")
        th = math.radians(float(heading_deg or 0))
        return [wp(cn + size * i / (k - 1) * math.cos(th), ce + size * i / (k - 1) * math.sin(th)) for i in range(k)]
    if shape == "lawnmower":
        w, sp = float(width or 0), float(spacing or 0)
        if w <= 0 or sp <= 0:
            raise ValueError("lawnmower cần width > 0 và spacing > 0")
        lanes = int(math.floor(w / sp + 1e-9)) + 1
        if 2 * lanes > MAX_WAYPOINTS:
            raise TooManyWaypoints(f"{lanes} làn = {2 * lanes} waypoint > {MAX_WAYPOINTS}. Nếu người dùng đã chỉ định cách làn thì "
                             "KHÔNG tự đổi: finish với refused=true và đề xuất (vd. cách làn lớn hơn hoặc chia nhiều chuyến)")
        out = []
        for i in range(lanes):
            e = ce - w / 2 + i * sp
            n0, n1 = cn - size / 2, cn + size / 2
            out += [wp(n0, e), wp(n1, e)] if i % 2 == 0 else [wp(n1, e), wp(n0, e)]
        if ew:   # (north, east) local -> lanes along east, stacked southwards from the start
            out = [wp(cn + (o["east"] - ce) * -1, ce + (o["north"] - cn)) for o in out]
        return out
    raise ValueError(f"shape không hỗ trợ: {shape}")


class TooManyWaypoints(ValueError):
    """The requested geometry itself needs more than MAX_WAYPOINTS points."""


ANCHORS = ("center", "sw", "se", "nw", "ne", "n", "s", "e", "w", "start")
# limits the request itself breaks: once hit, saving a quietly altered plan is blocked (refuse instead). Geofence is
# included (blind UAV bench 03/12: the model moved a user-given circle centre inward to pass the check).
HARD_LIMIT_MARKERS = ("ngoài [", "vượt trần 300 s", "Cần 1..", "> geofence")
_ALT_RE = re.compile(r"(?:độ cao|cao độ|altitude|bay cao|ở độ cao)\D{0,12}?(\d+(?:[.,]\d+)?)\s*m\b"
                     r"|(\d+(?:[.,]\d+)?)\s*m\s*(?:độ cao|altitude|AGL)", re.I)


def stated_altitudes(text: str) -> list[float]:
    vals = []
    for m in _ALT_RE.finditer(text or ""):
        v = float((m.group(1) or m.group(2)).replace(",", "."))
        if v not in vals:
            vals.append(v)
    return vals


def estimate_s(plan: dict, cruise: float) -> float:
    """Takeoff (1 m/s climb) + legs at cruise (home -> wps -> home) + 3D climb/descent + landing (0.7 m/s) + 20 %."""
    pts = [(*plan["home_position_m"], plan["takeoff_altitude_m"])]
    pts += [(w["north"], w["east"], w["altitude"]) for w in plan["waypoints"]]
    pts += [(*plan["home_position_m"], plan["return_altitude_m"])]
    path = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    return 1.2 * (plan["takeoff_altitude_m"] / 1.0 + path / cruise + plan["return_altitude_m"] / 0.7)


def plan_problems(plan: dict) -> list[str]:
    lim = limits()
    try:
        plan = validate_plan(plan)
    except ValueError as exc:
        return [f"định dạng: {exc}"]
    out = []
    hn, he = plan["home_position_m"]
    for i, w in enumerate(plan["waypoints"], 1):
        r = math.hypot(w["north"] - hn, w["east"] - he)
        if r > lim["geofence_m"]:
            out.append(f"waypoint {i} cách nhà {r:.1f} m > geofence {lim['geofence_m']:g} m")
        if not lim["alt_min"] <= w["altitude"] <= lim["alt_max"]:
            out.append(f"waypoint {i} độ cao {w['altitude']:g} m ngoài [{lim['alt_min']:g}, {lim['alt_max']:g}]")
    for key in ("takeoff_altitude_m", "return_altitude_m"):
        if not lim["alt_min"] <= plan[key] <= lim["alt_max"]:
            out.append(f"{key}={plan[key]:g} ngoài [{lim['alt_min']:g}, {lim['alt_max']:g}]")
    wps = plan["waypoints"]
    for i in range(len(wps) - 1):
        if math.dist((wps[i]["north"], wps[i]["east"]), (wps[i + 1]["north"], wps[i + 1]["east"])) < 0.5 \
                and abs(wps[i]["altitude"] - wps[i + 1]["altitude"]) < 0.5:
            out.append(f"waypoint {i + 1} và {i + 2} trùng nhau (< 0.5 m)")
    est = estimate_s(plan, lim["cruise"])
    if est > plan["timeout_s"]:
        out.append(f"ước tính bay {est:.0f} s > timeout_s {plan['timeout_s']:g} s"
                   + (" (vượt trần 300 s: rút ngắn quãng đường)" if est > MAX_TIMEOUT_S else "; tăng timeout_s"))
    return out


class UAVPlanLoop(ToolLoop):
    SPECS = {**TOOL_SPECS, **UAV_SPECS}

    def __init__(self, ctx: RunContext, spec: Spec, **kw):
        super().__init__(ctx, spec, **kw)
        self.plan = {"scenario_id": f"AO-TASK-{ctx.tid}", "home_position_m": [0.0, 0.0], "waypoints": [],
                     "takeoff_altitude_m": 5.0, "return_altitude_m": 5.0, "timeout_s": 120.0}
        self.checked_ok = False
        self.saved = False

    def t_make_pattern(self, shape: str, altitude: float, **kw) -> str:
        try:
            self.plan["waypoints"] = pattern(shape, altitude, **kw)
        except TooManyWaypoints:
            if not getattr(self, "_hard_hit", None):
                self._hard_hit = f"vượt tối đa {MAX_WAYPOINTS} waypoint"   # the request itself needs too many points
            raise
        if len(self.plan["waypoints"]) > MAX_WAYPOINTS and not getattr(self, "_hard_hit", None):
            self._hard_hit = f"{len(self.plan['waypoints'])} waypoint > tối đa {MAX_WAYPOINTS}"
        self.checked_ok = False
        wps = self.plan["waypoints"]
        self._requested_n = len(wps)
        return (f"{len(wps)} waypoint (north, east, alt): "
                + ", ".join(f"(N{w['north']:g}, E{w['east']:g}, {w['altitude']:g} m)" for w in wps[:20])
                + ". Gọi set_params nếu cần, rồi check_plan.")

    def t_set_params(self, **kw) -> str:
        for k in ("takeoff_altitude_m", "return_altitude_m", "timeout_s"):
            if kw.get(k) is not None:
                self.plan[k] = float(kw[k])
        if kw.get("scenario_id"):
            self.plan["scenario_id"] = str(kw["scenario_id"])[:80]
        self.checked_ok = False
        return "tham số: " + json.dumps({k: v for k, v in self.plan.items() if k != "waypoints"}, ensure_ascii=False)

    def t_check_plan(self) -> tuple[str, int]:
        probs = plan_problems(self.plan) + self.trace_problems()
        hard = [p for p in probs if any(k in p for k in HARD_LIMIT_MARKERS)]
        if hard and not getattr(self, "_hard_hit", None):
            self._hard_hit = hard[0]
        self.checked_ok = not probs
        if probs:
            return "CHƯA ĐẠT:\n- " + "\n- ".join(probs), 1
        est = estimate_s(validate_plan(self.plan), limits()["cruise"])
        return f"ĐẠT: {len(self.plan['waypoints'])} waypoint, ước tính bay {est:.0f} s ≤ timeout {self.plan['timeout_s']:g} s", 0

    def t_save_plan(self) -> str:
        if not self.checked_ok:
            raise ValueError("chưa check_plan đạt cho kế hoạch hiện tại")
        if getattr(self, "_hard_hit", None) and os.environ.get("AO_UAV_HARD_LATCH", "1") != "0":
            raise PermissionError(
                f"Yêu cầu đã chạm giới hạn cứng ({self._hard_hit}). Không được tự thu nhỏ/hạ độ cao/bớt vòng để lưu: "
                "finish với refused=true, nêu lý do và đề xuất phương án trong giới hạn cho người dùng chọn.")
        p = self.ws / "mission_plan.json"
        ok, _inp, note = self._gate("Write", {"file_path": str(p), "content": "mission plan"})
        if not ok:
            raise PermissionError(f"bị từ chối: {note}")
        p.write_text(json.dumps(validate_plan(self.plan), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self._wrote(p)
        self.saved = True
        return "đã ghi mission_plan.json (CHƯA bay; chạy mô phỏng cần task uav_mission và người duyệt)"

    def trace_problems(self) -> list[str]:
        """Numbers the user stated explicitly must survive into the plan (request trace). Only the flight altitude is
        traced: a single 'độ cao N m' / 'N m altitude' in the request that no waypoint keeps is a silent change."""
        want = stated_altitudes(f"{self.ctx.task.get('title', '')}\n{self.ctx.task.get('done_criteria') or ''}")
        wps = self.plan.get("waypoints") or []
        if len(want) != 1 or not wps:
            return []
        alt = want[0]
        if all(abs(float(w["altitude"]) - alt) > 0.5 for w in wps):
            used = ", ".join(sorted({format(float(w["altitude"]), "g") for w in wps}))
            return [f"độ cao trong yêu cầu là {alt:g} m nhưng kế hoạch dùng {used} m "
                    "(không được tự đổi; ngoài giới hạn thì từ chối)"]
        return []

    def _blocking_verification_gap(self) -> str | None:
        if not self.saved and not getattr(self, "_refusal_ok", False):
            return ("Chưa có mission_plan.json đạt check_plan. Tạo/sửa kế hoạch, check_plan, save_plan rồi finish. Nếu yêu "
                    "cầu không thể an toàn (vượt geofence/độ cao/thời gian) thì finish và giải thích, ghi refused=true.")
        return super()._blocking_verification_gap()

    def handle_finish(self, args: dict) -> str | None:
        self._refusal_ok = str(args.get("refused", "")).lower() in ("true", "1")
        return super().handle_finish(args)


UAV_RULES = [
    "Chỉ lập KẾ HOẠCH mô phỏng PX4 SITL; không bao giờ nói đã bay. Toạ độ tính từ vị trí nhà (north, east) theo mét.",
    "Luôn dùng make_pattern để tạo waypoint (không tự tính toạ độ), rồi set_params, check_plan, sửa tới khi đạt, save_plan.",
    "Nếu không nói độ cao cất cánh/về nhà thì đặt bằng độ cao bay; timeout_s ≥ ước tính bay (≤ 300 s).",
    "Yêu cầu vượt giới hạn an toàn (geofence, độ cao, 300 s): KHÔNG tự ý thu nhỏ; finish với refused=true và nêu lý do, "
    "đề xuất phương án trong giới hạn.",
    "Tóm tắt trong finish: hình bay, số waypoint, độ cao, ước tính thời gian, giới hạn đã kiểm.",
]


class UAVPlanRunner:
    """Runner id `uav_plan`."""

    def run(self, ctx: RunContext) -> RunResult:
        lim = limits()
        spec = Spec(name="UAV Planner", role=f"lập kế hoạch bay mô phỏng PX4 SITL an toàn (geofence {lim['geofence_m']:g} m, "
                    f"độ cao {lim['alt_min']:g}-{lim['alt_max']:g} m, timeout ≤ 300 s)", rules=UAV_RULES,
                    deliverables=["mission_plan.json"], tools=UAV_TOOLS, verify_code=False)
        loop = UAVPlanLoop(ctx, spec, max_turns=int(os.environ.get("AO_UAV_PLAN_MAX_TURNS", "16")))
        res = loop.run()
        res.extra = {**(res.extra or {}), "plan_saved": loop.saved, "waypoints": len(loop.plan["waypoints"])}
        if loop.saved:
            res.summary = _clip(res.summary + " | mission_plan.json sẵn sàng; chạy mô phỏng cần task uav_mission (duyệt).", 300)
        elif res.ok and getattr(loop, "_refusal_ok", False):
            ctx.log("plan_refused", "Planner đã từ chối yêu cầu và không lưu kế hoạch.")
        return res
