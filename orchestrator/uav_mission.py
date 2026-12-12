"""Run a PX4 SITL mission on the Remote UAV Mission Console — SIMULATION ONLY, operator-approved.

Upstream: github.com/wisdombrainscience/auv-aigent (tools/step37a_console.py, orchestration/web_mission.py):
  POST /api/mission/start  {scenario_id, home_position_m:[N,E], takeoff_altitude_m, return_altitude_m,
                            timeout_s, waypoints:[{north,east,altitude}] (1..20), tolerances...}
                           -> {run_id: MISSIONUI-…, status: QUEUED, scope: SIMULATION_ONLY}
  GET  /api/mission/<run_id>/status?compact=1 -> {status, phase, result:{overall}}
  The console validates the permitted simulation region itself and is localhost-only.
The console has NO abort endpoint for a running mission: a mission always ends with Return Home + Land or at its
own timeout_s. So this runner (1) never starts anything before an operator approves the exact plan (action
`uav_mission_run`, unclassified -> policy level approve), (2) refuses unless the console answers scope
SIMULATION_ONLY, and (3) on cancel only stops waiting and says so.
"""
from __future__ import annotations

import json
import math
import os
import re
import time

import httpx

from .runners import RunContext, RunResult

RUN_ID_RE = re.compile(r"MISSIONUI-[0-9]{8}T[0-9]{6}-[0-9]{6}Z")
MAX_WAYPOINTS = 20
MAX_TIMEOUT_S = 300.0  # Mission Builder UI cap (config.max_timeout_s default)
TERMINAL = {"PASS", "FAIL", "FAILED"}
OPTIONAL_POSITIVE = ("position_tolerance_m", "altitude_tolerance_m", "horizontal_tolerance_m",
                     "ground_altitude_tolerance_m", "continuity_tolerance_m", "terminal_home_tolerance_m")


def _num(value, name: str) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} phải là số")
    if not math.isfinite(x):
        raise ValueError(f"{name} phải hữu hạn")
    return x


def validate_plan(raw) -> dict:
    """Same shape and basic limits as the console's validate_request (region limits stay with the console)."""
    if not isinstance(raw, dict):
        raise ValueError("Kế hoạch bay phải là object JSON")
    scenario = str(raw.get("scenario_id") or "AGENT-OFFICE").strip()
    if not 1 <= len(scenario) <= 80:
        raise ValueError("scenario_id dài 1..80 ký tự")
    home = raw.get("home_position_m", [0.0, 0.0])
    if not isinstance(home, list) or len(home) != 2:
        raise ValueError("home_position_m phải là [north, east]")
    wps = raw.get("waypoints")
    if not isinstance(wps, list) or not 1 <= len(wps) <= MAX_WAYPOINTS:
        raise ValueError(f"Cần 1..{MAX_WAYPOINTS} waypoint")
    waypoints = []
    for i, w in enumerate(wps, 1):
        if not isinstance(w, dict):
            raise ValueError(f"waypoint {i} phải là object")
        alt = _num(w.get("altitude"), f"waypoint {i} altitude")
        if alt <= 0:
            raise ValueError(f"waypoint {i} altitude phải > 0")
        waypoints.append({"north": _num(w.get("north"), f"waypoint {i} north"),
                          "east": _num(w.get("east"), f"waypoint {i} east"), "altitude": alt})
    plan = {"scenario_id": scenario, "home_position_m": [_num(home[0], "home north"), _num(home[1], "home east")],
            "waypoints": waypoints}
    for key, default in (("takeoff_altitude_m", 3.0), ("return_altitude_m", 3.0), ("timeout_s", 60.0)):
        v = _num(raw.get(key, default), key)
        if v <= 0:
            raise ValueError(f"{key} phải > 0")
        plan[key] = v
    if plan["timeout_s"] > MAX_TIMEOUT_S:
        raise ValueError(f"timeout_s tối đa {MAX_TIMEOUT_S:g} s")
    for key in OPTIONAL_POSITIVE:
        if key in raw:
            v = _num(raw[key], key)
            if v <= 0:
                raise ValueError(f"{key} phải > 0")
            plan[key] = v
    return plan


def _report(run_id: str, mission: dict, plan: dict) -> tuple[bool, str, str]:
    status = mission.get("status")
    result = mission.get("result")
    verdict = result.get("overall") if isinstance(result, dict) else None
    verified = mission.get("phase") == "VERIFIED" and status in {"PASS", "FAIL"} and verdict == status
    steps = []
    for step in (result or {}).get("steps", []) if isinstance(result, dict) else []:
        if isinstance(step, dict):
            steps.append(f"  - {step.get('capability_id') or step.get('name') or '?'}: "
                         f"{step.get('verdict') or step.get('status') or '?'}")
    text = (f"# Nhiệm vụ mô phỏng UAV (PX4 SITL)\n\n- Phiên: {run_id}\n- Kịch bản: {plan['scenario_id']}\n"
            f"- Waypoint: {len(plan['waypoints'])}; cất cánh {plan['takeoff_altitude_m']:g} m, "
            f"về nhà {plan['return_altitude_m']:g} m, timeout {plan['timeout_s']:g} s\n"
            f"- Trạng thái runtime: {status}\n"
            f"- Kết luận của MissionVerifier: {verdict if verified else 'chưa xác minh'}\n"
            + ("- Các bước:\n" + "\n".join(steps) + "\n" if steps else "")
            + "- Phạm vi: chỉ mô phỏng (SIMULATION_ONLY). Kết luận do bộ kiểm định độc lập của Console quyết định.\n"
            "- Chi tiết: `uav_mission_status.json`, kế hoạch: `mission_plan.json`.\n")
    return verified, str(verdict), text


class UAVMissionRunner:
    def run(self, ctx: RunContext) -> RunResult:
        base = os.environ.get("AO_UAV_CONSOLE_URL", "http://127.0.0.1:8370")
        poll = float(os.environ.get("AO_UAV_POLL_S", "2"))
        grace = float(os.environ.get("AO_UAV_START_GRACE_S", "240"))  # simulator start-up before timeout_s counts
        try:
            plan = validate_plan(json.loads((ctx.workspace / "mission_plan.json").read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            return RunResult(False, error=f"Kế hoạch bay không hợp lệ: {exc}")
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as client:
            try:
                client.get("/api/config").raise_for_status()
                sim = client.get("/api/simulation").json()
            except (httpx.HTTPError, ValueError) as exc:
                return RunResult(False, error=f"Không kết nối được UAV Mission Console ({base}): {exc}")
            ctx.log("agent", f"UAV Console sẵn sàng; simulator: {sim.get('status', '?')}. Chờ người vận hành duyệt.")
            ok, approved, note = ctx.tool("uav_mission_run", {"console": base, "scope": "SIMULATION_ONLY",
                                                              "plan": plan})
            if not ok:
                return RunResult(False, error=f"Nhiệm vụ không được duyệt: {note}")
            try:
                plan = validate_plan(approved.get("plan", plan) if isinstance(approved, dict) else plan)
            except ValueError as exc:
                return RunResult(False, error=f"Kế hoạch sau khi sửa không hợp lệ: {exc}")
            (ctx.workspace / "mission_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                                                            encoding="utf-8")
            try:
                r = client.post("/api/mission/start", json=plan)
                body = r.json()
            except (httpx.HTTPError, ValueError) as exc:
                return RunResult(False, error=f"Gửi nhiệm vụ lỗi: {exc}")
            if r.status_code != 200:
                return RunResult(False, error=f"Console từ chối nhiệm vụ: {body.get('error', r.status_code)}")
            run_id = str(body.get("run_id", ""))
            if body.get("scope") != "SIMULATION_ONLY":
                return RunResult(False, error=f"Console không xác nhận chế độ mô phỏng (scope={body.get('scope')})")
            if not RUN_ID_RE.fullmatch(run_id):
                return RunResult(False, error="Mã phiên từ Console không hợp lệ")
            (ctx.workspace / "UAV_RUN_ID").write_text(run_id, encoding="utf-8")
            ctx.log("agent", f"Đã gửi nhiệm vụ mô phỏng {run_id}; đang theo dõi.")
            deadline = time.monotonic() + plan["timeout_s"] + grace
            mission: dict = {}
            while True:
                if ctx.cancelled():
                    ctx.log("warning", f"Task bị huỷ: ngừng theo dõi {run_id}. Console không có lệnh huỷ; "
                                       "nhiệm vụ mô phỏng tự kết thúc (Return Home + Land hoặc hết timeout).")
                    return RunResult(False, error="cancelled")
                try:
                    mission = client.get(f"/api/mission/{run_id}/status", params={"compact": "1"}).json()
                except (httpx.HTTPError, ValueError) as exc:
                    ctx.log("warning", f"Đọc trạng thái lỗi: {exc}")
                    mission = {}
                if mission.get("run_id") not in (None, run_id):
                    return RunResult(False, error="Mã phiên từ Console không khớp")
                if mission.get("status") in TERMINAL:
                    break
                if time.monotonic() > deadline:
                    (ctx.workspace / "uav_mission_status.json").write_text(
                        json.dumps(mission, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    return RunResult(False, error=f"Quá giờ chờ kết quả {run_id} "
                                                  f"(trạng thái cuối: {mission.get('status')})")
                time.sleep(poll)
        (ctx.workspace / "uav_mission_status.json").write_text(json.dumps(mission, ensure_ascii=False, indent=2)
                                                              + "\n", encoding="utf-8")
        verified, verdict, text = _report(run_id, mission, plan)
        (ctx.workspace / "RESULT.md").write_text(text, encoding="utf-8")
        if not verified:
            return RunResult(False, error="Chưa có kết luận nhất quán từ MissionVerifier")
        return RunResult(True, summary=f"Nhiệm vụ mô phỏng {run_id}: {verdict}")
