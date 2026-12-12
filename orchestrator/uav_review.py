"""Import the independent verifier result of an existing PX4 SITL mission."""
import json
import re

import httpx

from .runners import RunContext, RunResult


class UAVReviewRunner:
    def run(self, ctx: RunContext) -> RunResult:
        run_id = (ctx.workspace / "UAV_RUN_ID").read_text(encoding="utf-8")
        if not re.fullmatch(r"MISSIONUI-[0-9]{8}T[0-9]{6}-[0-9]{6}Z", run_id):
            return RunResult(False, error="Mã phiên mô phỏng UAV không hợp lệ")
        with httpx.Client(base_url="http://127.0.0.1:8370", trust_env=False, timeout=8) as client:
            response = client.get(f"/api/mission/{run_id}/status", params={"compact": "1"})
            response.raise_for_status()
            mission = response.json()
        if ctx.cancelled():
            return RunResult(False, error="cancelled")
        status = mission.get("status")
        verification = mission.get("result")
        verdict = verification.get("overall") if isinstance(verification, dict) else None
        if mission.get("run_id") != run_id:
            return RunResult(False, error="Mã phiên từ UAV Console không khớp")
        (ctx.workspace / "uav_mission_status.json").write_text(
            json.dumps(mission, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        verified = mission.get("phase") == "VERIFIED" and status in {"PASS", "FAIL"} and verdict == status
        report = (
            f"# Kết quả mô phỏng UAV\n\n- Phiên: {run_id}\n"
            f"- Trạng thái runtime: {status}\n"
            f"- Kết luận của MissionVerifier: {verdict if verified else 'chưa xác minh'}\n"
            "- Nguồn: Remote UAV Mission Console (PX4 SITL).\n"
            "- Chi tiết: `uav_mission_status.json`.\n"
        )
        (ctx.workspace / "RESULT.md").write_text(report, encoding="utf-8")
        if not verified:
            return RunResult(False, error="Chưa có kết luận nhất quán từ MissionVerifier")
        return RunResult(True, summary=f"Đã nhập kết luận mô phỏng {verdict}")
