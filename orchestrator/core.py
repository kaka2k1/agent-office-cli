"""Lõi orchestrator: vòng đời task, coordinator đơn giản, cổng policy + duyệt.

Vòng đời 7 trạng thái (+ failed):
  inbox -> planned -> queued -> running <-> waiting_approval -> review -> done | failed
"""
from __future__ import annotations

import base64
import binascii
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import safety
from .db import DB
from .policy import PHYSICAL_ACTIONS, RANK, decide

ROOT = Path(__file__).resolve().parent.parent

STATUSES = ["inbox", "planned", "queued", "running", "waiting_approval", "review", "done", "failed"]
STATUS_VI = {
    "inbox": "Inbox", "planned": "Lên kế hoạch", "queued": "Xếp hàng", "running": "Đang chạy",
    "waiting_approval": "Chờ duyệt", "review": "Kiểm tra", "done": "Xong", "failed": "Thất bại",
}
ACTIVE = {"running", "waiting_approval"}

# Routing keywords: whole-word matches only (\b), so "test" never hits "st" and "pháp" never hits "áp".
IOT_KW = re.compile(
    r"\b(iot|iiot|trạm sạc|sạc xe|ocpp|plc|evse|charger|modbus|mqtt|telemetry|matiec|structured text|"
    r"smart meter|energy meter|đồng hồ điện|công tơ|smart charging|load balancing|rca|chập điện|điện áp|"
    r"dòng điện|ảnh nhiệt|thermal|súng sạc|cosse|aptomat|breaker|sensor|cảm biến|gateway|firmware|"
    r"esp32|esp8266|arduino|stm32|hvac|thermostat|điều hoà|điều hòa|chiller|bơm|pump|motor|động cơ|"
    r"vibration|độ rung|smart lock|khoá thông minh|khóa thông minh|scada|opc ua|opc-ua|zigbee|lora|lorawan|"
    r"ble|bacnet|can bus|digital twin|thiết bị|device|fleet|đội thiết bị)\b", re.I)
CODE_KW = re.compile(r"\b(code|file|script|bug|test|unit test|viết hàm|lập trình|lap trinh|viet ham|coding|refactor|python|api|commit|push)\b",
                     re.I)

GENERIC_EDIT_KW = re.compile(r"\b(sửa|tạo)\b", re.I)

SPECIALIST_DOMAINS = {"uav": "uav", "iot": "iot", "software": "software", "learning": "learning",
                      "coding": "coder", "medical": "medical"}
LEARNING_KW = re.compile(r"\b(học tập|học sinh|giáo án|bài giảng|ôn tập|lộ trình học|lesson plan|study plan|"
                         r"hoc tap|hoc sinh|giao an|bai giang|on tap|lo trinh hoc)\b", re.I)
SOFTWARE_KW = re.compile(r"\b(software|phần mềm|kiến trúc ứng dụng|kiến trúc hệ thống|kiến trúc phần mềm|"
                         r"tiêu chí nghiệm thu|yêu cầu sản phẩm|release plan|phan mem|kien truc he thong|"
                         r"kien truc phan mem|tieu chi nghiem thu)\b", re.I)
# 30/11: routing scores keyword evidence instead of taking the first pattern that matches; ties keep this order.
# 02/12: research words route to researcher; a task with NO keyword evidence goes to `dynamic` (the main agent designs
# a sub-agent for it, orchestrator/code_agent.py) when that profile exists, else researcher as before.
RESEARCH_KW = re.compile(r"\b(tổng hợp|báo cáo|nghiên cứu|tra cứu|so sánh|khảo sát|tóm tắt|tìm hiểu|điểm lại|"
                         r"research|survey|tong hop|bao cao|nghien cuu|tra cuu|so sanh|tom tat|tim hieu)\b", re.I)
# UAV/flight titles never fall to `dynamic` (UAV runners need mission arguments; old default kept for them)
UAV_HINT_KW = re.compile(r"\b(uav|px4|sitl|drone|máy bay|nhiệm vụ bay|bay mô phỏng|quỹ đạo|waypoint)\b", re.I)
ROUTE_PATTERNS = (("iot", IOT_KW), ("learning", LEARNING_KW), ("software", SOFTWARE_KW), ("coder", CODE_KW),
                  ("researcher", RESEARCH_KW))

ACTION_TITLE = {
    "iot_review": "Duyệt kết quả mô phỏng PLC",
    "git_push": "Push code lên remote",
    "send_message": "Gửi tin ra ngoài",
    "http_write": "Gửi request ghi ra ngoài",
    "rm_outside_workspace": "Xoá file ngoài workspace",
    "submit_competition": "Nộp bài thi",
    "mcp_call": "Gọi hệ thống ngoài (MCP)",
}


@dataclass
class GateResult:
    allow: bool
    action: str
    level: str
    reason: str
    tool_input: dict
    approval_id: int | None = None


def _task_image(encoded: str, filename: str | None) -> tuple[str, bytes]:
    name = filename or "input_image.png"
    extension = Path(name).suffix.lower()
    if (len(name) > 180 or name.startswith(".") or "/" in name or "\\" in name
            or not name.isprintable() or extension not in {
                ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".heif"
            }):
        raise ValueError("Tên tệp ảnh đính kèm không hợp lệ.")
    limit = 5 * 1024 * 1024
    encoded = encoded.split("base64,", 1)[-1]
    if len(encoded) > (limit + 2) // 3 * 4:
        raise ValueError("Ảnh đính kèm vượt giới hạn 5 MiB.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Không giải mã được ảnh đính kèm.") from exc
    if not data or len(data) > limit:
        raise ValueError("Ảnh đính kèm rỗng hoặc vượt giới hạn 5 MiB.")
    return name, data


def keyword_route(profiles: dict[str, dict], title: str, source_answer: str = "") -> tuple[str, str, dict]:
    """Keyword coordinator without explicit-domain handling: (agent_id, reason, scores)."""
    scores = {}
    for agent, pattern in ROUTE_PATTERNS:
        if agent in profiles:
            hits = 2 * len(pattern.findall(title)) + len(pattern.findall(source_answer or ""))
            if hits:
                scores[agent] = hits
    if scores:
        order = [a for a, _ in ROUTE_PATTERNS]
        best = max(scores, key=lambda a: (scores[a], -order.index(a)))
        if (
            scores.get("iot")
            and scores.get("coder")
            and scores["iot"] == scores["coder"]
            and max(scores.values()) == scores["coder"]
            and re.search(r"\b[\w*]+\.py\b", title)
        ):
            best = "coder"
        detail = ", ".join(f"{a}={v}" for a, v in sorted(scores.items(), key=lambda kv: -kv[1]))
        return best, f"điểm từ khoá: {detail}", scores
    if "coder" in profiles and GENERIC_EDIT_KW.search(title):
        return "coder", "động từ sửa/tạo chung", scores
    if "uav" in profiles and UAV_HINT_KW.search(title):     # 02/12: uav_plan runner needs no mission arguments
        return "uav", "từ khoá bay/UAV", scores
    if "dynamic" in profiles and not UAV_HINT_KW.search(title):
        return "dynamic", "không agent chuyên biệt nào khớp: agent chính tạo agent con", scores
    if "researcher" in profiles:
        return "researcher", "mặc định", scores
    return next(iter(profiles)), "mặc định", scores


class Office:
    def __init__(self, db_path: str | Path | None = None, root: Path = ROOT,
                 default_runner: str | None = None):
        self.root = Path(root)
        self.db = DB(db_path or os.environ.get("AO_DB", self.root / "data" / "agent_office.db"))
        self.workspaces = Path(os.environ.get("AO_WORKSPACES", self.root / "workspaces"))
        self.default_runner = default_runner or os.environ.get("AO_RUNNER", "mock")
        self.profiles: dict[str, dict] = {}
        self._migrate()
        self.load_agents()
        self._recover()

    def _migrate(self) -> None:
        from .chat_store import migrate_legacy_tasks

        cols = {r["name"] for r in self.db.q("PRAGMA table_info(approvals)")}
        if "decided_by" not in cols:
            self.db.x("ALTER TABLE approvals ADD COLUMN decided_by TEXT")
        if "decided_credential" not in cols:  # [claude A2] credential behind decided_by (two-person checks)
            self.db.x("ALTER TABLE approvals ADD COLUMN decided_credential TEXT")
        safety.ensure_schema(self.db)
        migrate_legacy_tasks(self.db)

    # ------------------------------------------------------------ agents
    def load_agents(self, agents_root: Path | None = None) -> None:
        base = Path(agents_root) if agents_root is not None else self.root
        for p in sorted((base / "agents").glob("*/profile.yaml")):
            prof = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            aid = p.parent.name
            prof["_dir"] = str(p.parent)
            self.profiles[aid] = prof
            model = (prof.get("model") or {}).get("default", "")
            exists = self.db.one("SELECT id FROM agents WHERE id=?", (aid,))
            vals = (prof.get("name", aid), prof.get("domain", "ai"), prof.get("role", ""), model,
                    str(p.relative_to(base)), json.dumps(prof, ensure_ascii=False))
            if exists:
                self.db.x("UPDATE agents SET name=?, domain=?, role=?, model=?, profile_path=?, "
                          "profile_json=? WHERE id=?", (*vals, aid))
            else:
                self.db.x("INSERT INTO agents(name, domain, role, model, profile_path, profile_json, id) "
                          "VALUES (?,?,?,?,?,?,?)", (*vals, aid))

    def _recover(self) -> None:
        """Khi khởi động lại: task đang chạy dở coi như thất bại (không resume tự động)."""
        for t in self.db.q("SELECT * FROM tasks WHERE status IN ('running','waiting_approval','review')"):
            if t["runner"] == "iot_local":
                row = self.db.one(
                    "SELECT a.id FROM approvals a WHERE a.task_id=? AND a.action='iot_review' "
                    "AND EXISTS (SELECT 1 FROM iot_review_files f WHERE f.task_id=a.task_id) "
                    "ORDER BY a.id DESC LIMIT 1", (t["id"],),
                )
                if row:
                    if t["status"] != "waiting_approval":
                        self.set_status(t["id"], "waiting_approval", "Khôi phục yêu cầu duyệt PLC")
                    approval = self.get_approval(row["id"])
                    if approval["status"] != "pending":
                        self.finish_iot_review(approval)
                    continue
            self.db.x("UPDATE approvals SET status='expired', decided_at=? WHERE task_id=? AND status='pending'",
                      (time.time(), t["id"]))
            self.set_status(t["id"], "failed", "Orchestrator khởi động lại khi task đang chạy",
                            error="interrupted")

    def list_agents(self, *, owner_ids: tuple[str, ...] | None = None) -> list[dict]:
        from .code_agent import cfg
        from .specialist_runner import configured_model

        owner_clause = ""
        owner_args: tuple = ()
        if owner_ids is not None:
            if not owner_ids:
                owner_clause = " AND 1=0"
            else:
                marks = ",".join("?" for _ in owner_ids)
                owner_clause = f" AND owner_id IN ({marks})"
                owner_args = owner_ids

        rows = self.db.q("SELECT id, name, domain, role, model, profile_path FROM agents ORDER BY id")
        for a in rows:
            cur = self.db.one(
                f"SELECT id, title, status FROM tasks WHERE agent_id=?{owner_clause} "
                "AND status IN ('running','waiting_approval','review') ORDER BY id DESC LIMIT 1",
                (a["id"], *owner_args),
            )
            a["current_task"] = cur
            a["status"] = cur["status"] if cur else "idle"
            st = self.db.one(
                f"SELECT SUM(status='done') d, SUM(status='failed') f, SUM(cost_usd) c "
                f"FROM tasks WHERE agent_id=?{owner_clause}",
                (a["id"], *owner_args),
            )
            fin = (st["d"] or 0) + (st["f"] or 0)
            a["done"], a["failed"], a["cost_usd"] = st["d"] or 0, st["f"] or 0, st["c"] or 0.0
            a["pass_rate"] = (st["d"] / fin) if fin else None
            prof = self.profiles.get(a["id"], {})
            a["policy"] = prof.get("policy", {})
            a["budget"] = prof.get("budget", {})
            models = {"specialist_local": configured_model(a["id"], prof)}
            if not prof.get("loopback_only") and a["model"]:
                models["claude"] = a["model"]
            tool_runner = {"coder": "code_agent", "dynamic": "dynamic_agent", "uav": "uav_plan"}.get(a["id"])
            if tool_runner:
                models[tool_runner] = cfg("MODEL", "qwen4-unsloth:35b-a3b-iq4xs")
            if a["id"] == "iot":
                models["iot_agent"] = os.environ.get("AO_IOT_AGENT_MODEL", "qwen4-unsloth:35b-a3b-iq4xs")
            a["configured_models"] = models
        return rows

    # ------------------------------------------------------------ tasks
    def get_task(self, tid: int, *, owner_ids: tuple[str, ...] | None = None) -> dict | None:
        t = self.db.one("SELECT * FROM tasks WHERE id=?", (tid,))
        if t and owner_ids is not None and t.get("owner_id") not in owner_ids:
            return None
        return t

    def list_tasks(self, *, owner_ids: tuple[str, ...] | None = None) -> list[dict]:
        if owner_ids is None:
            return self.db.q("SELECT * FROM tasks ORDER BY id DESC")
        if not owner_ids:
            return []
        marks = ",".join("?" for _ in owner_ids)
        return self.db.q(f"SELECT * FROM tasks WHERE owner_id IN ({marks}) ORDER BY id DESC", owner_ids)

    def set_status(self, tid: int, status: str, message: str | None = None, **fields: Any) -> None:
        assert status in STATUSES, status
        t = self.get_task(tid)
        self.db.update("tasks", tid, status=status, **fields)
        self.db.add_event(tid, t["agent_id"] if t else None, "status",
                          message or f"Chuyển sang {STATUS_VI[status]}",
                          {"from": t["status"] if t else None, "to": status})

    def create_task(self, title: str, domain: str = "ai", done_criteria: str = "",
                    budget_usd: float = 1.0, agent_id: str | None = None,
                    runner: str | None = None, iot_request: dict | None = None,
                    image_base64: str | None = None, image_filename: str | None = None,
                    source_answer: str = "", uav_run_id: str | None = None, uav_plan: dict | None = None,
                    owner_id: str | None = None, chat_id: str | None = None,
                    origin_message_id: str | None = None) -> dict:
        from .chat_store import DEFAULT_OPERATOR_ID, ensure_owner

        title = title.strip()
        if not title:
            raise ValueError("title rỗng")
        runner = runner or self.default_runner
        if domain == "medical" or agent_id == "medical":
            if agent_id not in (None, "medical") or "medical" not in self.profiles:
                raise ValueError("Nghiệp vụ Y tế cần Agent Y tế")
            if image_base64:
                raise ValueError("Agent Y tế hiện chỉ nhận văn bản đã khử định danh hoặc dữ liệu giả lập")
            if iot_request is not None:
                raise ValueError("Yêu cầu mô phỏng IoT chỉ dùng cho nghiệp vụ IoT")
            domain, runner = "medical", "specialist_local"
        if runner not in ("mock", "claude", "iot_local", "iot_agent", "specialist_local", "uav_review", "uav_mission",
                          "code_agent", "dynamic_agent", "uav_plan"):
            raise ValueError("Runner không hợp lệ")
        if runner == "iot_agent" and (domain != "iot" or agent_id not in (None, "iot")):
            raise ValueError("IoT agent (công cụ) cần nghiệp vụ và agent IoT")
        if runner == "iot_local" and (domain != "iot" or not iot_request):
            raise ValueError("IoT Local cần nghiệp vụ IoT và yêu cầu mô phỏng")
        if source_answer.strip() and runner not in ("claude", "specialist_local", "code_agent", "dynamic_agent"):
            raise ValueError("Chế độ chạy đã chọn chưa hỗ trợ tài liệu nguồn.")
        if runner == "uav_review":
            if domain != "uav" or agent_id not in (None, "uav"):
                raise ValueError("UAV Review cần nghiệp vụ và agent UAV")
            if not re.fullmatch(r"MISSIONUI-[0-9]{8}T[0-9]{6}-[0-9]{6}Z", uav_run_id or ""):
                raise ValueError("Mã phiên mô phỏng UAV không hợp lệ")
        elif uav_run_id is not None:
            raise ValueError("Mã phiên UAV chỉ dùng với UAV Review")
        if runner == "uav_mission":
            from .uav_mission import validate_plan
            if domain != "uav" or agent_id not in (None, "uav"):
                raise ValueError("Nhiệm vụ UAV cần nghiệp vụ và agent UAV")
            uav_plan = validate_plan(uav_plan)
        elif uav_plan is not None:
            raise ValueError("Kế hoạch bay chỉ dùng với runner uav_mission")
        if agent_id and agent_id not in self.profiles:
            raise ValueError(f"không có agent {agent_id}")
        if runner == "iot_local":
            from .iot import prepare_iot_request

            iot_request = prepare_iot_request(iot_request)
        image_attachment = _task_image(image_base64, image_filename) if image_base64 else None
        eff_owner = owner_id or DEFAULT_OPERATOR_ID
        eff_type = "operator" if eff_owner.startswith(("operator", "op_")) else "visitor"
        ensure_owner(self.db, eff_owner, eff_type)
        tid = self.db.x(
            "INSERT INTO tasks(title, domain, done_criteria, budget_usd, status, runner, owner_id, chat_id, origin_message_id, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (title, domain, done_criteria, float(budget_usd), "inbox", runner,
             eff_owner, chat_id, origin_message_id, time.time()))
        self.db.add_event(tid, None, "status", f"Task mới vào Inbox: {title}", {"to": "inbox"})
        self.plan(tid, agent_id, iot_request if runner == "iot_local" else None,
                  image_attachment=image_attachment, source_answer=source_answer,
                  uav_run_id=uav_run_id, uav_plan=uav_plan)
        return self.get_task(tid)

    def choose_agent(self, title: str, domain: str, source_answer: str = "") -> str:
        return self.choose_agent_with_reason(title, domain, source_answer)[0]

    def choose_agent_with_reason(self, title: str, domain: str, source_answer: str = "") -> tuple[str, str]:
        """Coordinator: explicit domain wins; otherwise the agent with the most keyword evidence (title hits count
        double, the draft answer once); ties follow ROUTE_PATTERNS order. Returns (agent_id, reason).
        AO_ROUTER=llm|hybrid (default keyword) swaps in orchestrator.routing; see route_decision."""
        decision = self.route_decision(title, domain, source_answer)
        return decision.agent, decision.reason

    def route_decision(self, title: str, domain: str, source_answer: str = "", *, done_criteria: str = ""):
        from . import routing

        specialist = SPECIALIST_DOMAINS.get(domain)
        if specialist in self.profiles:
            return routing.RouteDecision(specialist, f"nghiệp vụ được chọn: {domain}", via="domain")
        strategy = routing.configured_router()
        routing_title = title
        criteria = done_criteria.strip()
        if criteria:
            routing_title = f"Yêu cầu: {title[:950]}\nTiêu chí hoàn thành: {criteria[:975]}"
        keyword = keyword_route(self.profiles, routing_title, source_answer)
        if strategy == "keyword":
            return routing.RouteDecision(keyword[0], keyword[1], scores=keyword[2])
        return routing.decide(strategy, self.profiles, routing_title, source_answer, keyword)

    def plan(self, tid: int, agent_id: str | None = None, iot_request: dict | None = None,
             image_attachment: tuple[str, bytes] | None = None, source_answer: str = "",
             uav_run_id: str | None = None, uav_plan: dict | None = None) -> None:
        t = self.get_task(tid)
        if agent_id:
            aid, why = agent_id, "người giao chọn agent"
            route_data = {"agent": aid, "reason": why, "router": "manual", "via": "manual"}
        else:
            decision = self.route_decision(
                t["title"], t["domain"], source_answer, done_criteria=t.get("done_criteria") or ""
            )
            aid, why, route_data = decision.agent, decision.reason, decision.event_data()
        self.db.add_event(tid, aid, "routing", f"Điều phối chọn {aid}: {why}", route_data)
        ws = self.workspaces / f"task-{tid}"
        ws.mkdir(parents=True, exist_ok=True)
        if iot_request is not None:
            (ws / "iot_request.json").write_text(json.dumps(iot_request, ensure_ascii=False), encoding="utf-8")
        if image_attachment:
            fname, data = image_attachment
            try:
                with (ws / fname).open("xb") as image:
                    image.write(data)
                self.db.add_event(tid, aid, "image_attached", f"Đã lưu hình ảnh đính kèm: {fname}", {"file": fname})
            except OSError as exc:
                self.db.add_event(tid, aid, "error", "Không lưu được ảnh đính kèm.", {"error": type(exc).__name__})
        if uav_run_id:
            (ws / "UAV_RUN_ID").write_text(uav_run_id, encoding="utf-8")
        if uav_plan is not None:
            (ws / "mission_plan.json").write_text(json.dumps(uav_plan, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
        if source_answer.strip():
            (ws / "SOURCE_ANSWER.md").write_text(source_answer, encoding="utf-8")
        name = self.profiles[aid].get("name", aid)
        runner = t["runner"]
        upgrade = {"coder": "code_agent", "dynamic": "dynamic_agent", "uav": "uav_plan"}.get(aid)
        if runner == "specialist_local" and upgrade and not source_answer.strip() \
                and os.environ.get("AO_AUTO_TOOL_AGENTS", "1") != "0":   # 02/12: agents with a real tool loop
            runner = upgrade
            self.db.update("tasks", tid, runner=runner)
            self.db.add_event(tid, aid, "routing", f"Dùng runner {runner} (agent có công cụ) cho {aid}", {"runner": runner})
        self.set_status(tid, "planned", f"Coordinator giao cho {name}", agent_id=aid, workspace=str(ws))
        self.set_status(tid, "queued", f"Vào hàng đợi (runner: {runner})")

    def add_instruction(self, tid: int, text: str) -> dict:
        from .safeguard import inspect_input

        t = self.get_task(tid)
        if not t:
            raise KeyError(tid)
        text = text.strip()
        if not text:
            raise ValueError("chỉ dẫn rỗng")
        guard = inspect_input(text, action_requested=True)
        if not guard.can_continue:
            safety.audit_append(
                self.db,
                "safeguard_blocked",
                task_id=tid,
                detail={"channel": "core_instruction", "category": guard.category, "verdict": guard.verdict.value},
            )
            raise ValueError(guard.user_message)
        self.db.add_event(tid, t["agent_id"], "instruction", text, {"consumed": False})
        requeued = False
        if t["runner"] != "iot_local" and t["status"] in ("done", "failed"):
            # Task đã xong mà có chỉ dẫn mới -> chạy tiếp (claude: --resume session cũ)
            self.set_status(tid, "queued", "Có chỉ dẫn mới, xếp hàng chạy tiếp", error=None)
            requeued = True
        return {"ok": True, "requeued": requeued}

    def take_instructions(self, tid: int) -> list[str]:
        rows = self.db.q("SELECT id, message, data FROM events WHERE task_id=? AND kind='instruction' "
                         "ORDER BY id", (tid,))
        out = []
        for r in rows:
            d = json.loads(r["data"] or "{}")
            if not d.get("consumed"):
                d["consumed"] = True
                self.db.update("events", r["id"], data=json.dumps(d))
                out.append(r["message"])
        return out

    def cancel(self, tid: int) -> None:
        t = self.get_task(tid)
        if t and t["status"] not in ("done", "failed"):
            if t["runner"] == "iot_local":
                applied = self.db.one(
                    "UPDATE tasks SET status='failed', error='cancelled', finished_at=? "
                    "WHERE id=? AND status NOT IN ('done', 'failed') RETURNING id",
                    (time.time(), tid),
                )
                if not applied:
                    return
                self.db.add_event(tid, t["agent_id"], "status", "Người dùng huỷ task",
                                  {"from": t["status"], "to": "failed"})
            self.db.x("UPDATE approvals SET status='expired', decided_at=? WHERE task_id=? AND status='pending'",
                      (time.time(), tid))
            if t["runner"] != "iot_local":
                self.set_status(tid, "failed", "Người dùng huỷ task", error="cancelled", finished_at=time.time())

    def events(self, task_id: int | None = None, since_id: int = 0, limit: int = 500,
               *, owner_ids: tuple[str, ...] | None = None) -> list[dict]:
        if task_id is not None:
            if owner_ids is not None and self.get_task(task_id, owner_ids=owner_ids) is None:
                return []
            rows = self.db.q("SELECT * FROM events WHERE task_id=? AND id>? ORDER BY id LIMIT ?",
                             (task_id, since_id, limit))
        elif owner_ids is None:
            rows = self.db.q("SELECT * FROM (SELECT * FROM events WHERE id>? ORDER BY id DESC LIMIT ?) "
                             "ORDER BY id", (since_id, limit))
        elif not owner_ids:
            rows = []
        else:
            marks = ",".join("?" for _ in owner_ids)
            rows = self.db.q(
                f"""SELECT * FROM (
                      SELECT e.* FROM events e
                      JOIN tasks t ON t.id = e.task_id
                      WHERE e.id>? AND t.owner_id IN ({marks})
                      ORDER BY e.id DESC LIMIT ?
                    ) ORDER BY id""",
                (since_id, *owner_ids, limit),
            )
        for r in rows:
            r["data"] = json.loads(r["data"]) if r["data"] else None
        return rows

    # ------------------------------------------------------------ policy + duyệt
    def policy_gate(self, tid: int, tool_name: str, tool_input: dict) -> GateResult:
        """Kiểm 1 lệnh gọi tool. Không chặn luồng: nếu cần duyệt thì tạo approval và trả về id."""
        t = self.get_task(tid)
        prof = self.profiles.get(t["agent_id"], {})
        d = decide(tool_name, tool_input, t["workspace"], prof.get("policy"))
        if d.level == "limited":
            d = self._enforce_limited(t, prof, d)
        brief = _brief(tool_name, tool_input)
        data = {"tool": tool_name, "action": d.action, "level": d.level, "input": brief}
        if d.level == "deny":
            self.db.add_event(tid, t["agent_id"], "policy_deny",
                              f"Chặn [{d.action}]: {d.reason}. Đã báo quản lý.", data)
            return GateResult(False, d.action, d.level, d.reason, tool_input)
        if d.level == "approve":
            aid = self.create_approval(t, d.action, d.reason, tool_name, tool_input)
            return GateResult(False, d.action, d.level, d.reason, tool_input, approval_id=aid)
        kind = "tool" if d.level == "free" else "tool_limited"
        self.db.add_event(tid, t["agent_id"], kind, f"{tool_name}: {brief}", data)
        return GateResult(True, d.action, d.level, d.reason, tool_input)

    def _enforce_limited(self, t: dict, prof: dict, d):
        """`limited` = free up to a per-task count (profile.limits[action] or limits.default, default 3);
        beyond that the call escalates to `approve`."""
        limits = prof.get("limits") or {}
        cap = int(limits.get(d.action, limits.get("default", 3)))
        used = self.db.one("SELECT COUNT(*) n FROM events WHERE task_id=? AND kind='tool_limited' "
                           "AND json_extract(data, '$.action')=?", (t["id"], d.action))["n"]
        if used >= cap:
            d.level = "approve"
            d.reason = f"{d.reason}; đã dùng {used}/{cap} lần mức limited trong task -> cần duyệt"
        return d

    def create_approval(self, t: dict, action: str, why: str, tool_name: str, tool_input: dict) -> int:
        edit_field, body = None, json.dumps(tool_input, ensure_ascii=False, indent=2)
        if tool_name == "Bash":
            edit_field, body = "command", tool_input.get("command", "")
        elif tool_name in ("Write",):
            edit_field, body = "content", tool_input.get("content", "")
        title = f"{ACTION_TITLE.get(action, action)} (task #{t['id']})"
        aid = self.db.x(
            "INSERT INTO approvals(task_id, agent_id, ts, action, tool_name, tool_input, edit_field, title, why, body) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (t["id"], t["agent_id"], time.time(), action, tool_name,
             json.dumps(tool_input, ensure_ascii=False), edit_field, title, why, body))
        self.db.add_event(t["id"], t["agent_id"], "approval_request",
                          f"Dừng chờ duyệt #{aid}: {title}", {"approval_id": aid, "action": action})
        if action == "iot_review":
            changed = self.db.one(
                "UPDATE tasks SET status='waiting_approval' WHERE id=? AND status='running' RETURNING id",
                (t["id"],),
            )
            if changed:
                self.db.add_event(t["id"], t["agent_id"], "status", "Chờ người duyệt kết quả PLC",
                                  {"from": "running", "to": "waiting_approval"})
            else:
                self.db.x("UPDATE approvals SET status='expired', decided_at=? WHERE id=? AND status='pending'",
                          (time.time(), aid))
        else:
            self.set_status(t["id"], "waiting_approval", f"Chờ người duyệt hành động {action}")
        return aid

    def get_approval(self, aid: int) -> dict | None:
        a = self.db.one("SELECT * FROM approvals WHERE id=?", (aid,))
        if a:
            a["tool_input"] = json.loads(a["tool_input"] or "{}")
            a["votes"] = safety.votes(self.db, aid)
        return a

    def list_approvals(self, status: str | None = "pending", *, owner_ids: tuple[str, ...] | None = None) -> list[dict]:
        where, args = [], []
        if status:
            where.append("a.status=?")
            args.append(status)
        if owner_ids is not None:
            if not owner_ids:
                return []
            marks = ",".join("?" for _ in owner_ids)
            where.append(f"t.owner_id IN ({marks})")
            args.extend(owner_ids)
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        order = "a.id" if status else "a.id DESC"
        rows = self.db.q(
            f"SELECT a.*, t.title AS task_title FROM approvals a JOIN tasks t ON t.id=a.task_id {clause} ORDER BY {order}",
            tuple(args),
        )
        for r in rows:
            r["tool_input"] = json.loads(r["tool_input"] or "{}")
        return rows

    def submit_iot_review(self, task: dict, artifacts: dict[str, bytes], evidence: dict) -> int | None:
        with self.db.write_transaction():
            current = self.get_task(task["id"])
            if not current or current["status"] != "running":
                return None
            self._save_iot_review_files(task["id"], artifacts)
            return self.create_approval(task, "iot_review", "Xác nhận Vi đã duyệt đúng bộ kết quả",
                                        "IoTReview", evidence)

    def _save_iot_review_files(self, tid: int, artifacts: dict[str, bytes]) -> None:
        placeholders = ", ".join("(?,?,?)" for _ in artifacts)
        values = tuple(value for name, content in artifacts.items() for value in (tid, name, content))
        self.db.x("INSERT INTO iot_review_files(task_id, name, content) VALUES " + placeholders, values)

    def iot_review_file(self, tid: int, name: str):
        return self.db.one(
            "SELECT f.content, a.tool_input FROM iot_review_files AS f "
            "JOIN approvals AS a ON a.task_id=f.task_id AND a.action='iot_review' "
            "WHERE f.task_id=? AND f.name=? ORDER BY a.id DESC LIMIT 1",
            (tid, name),
        )

    def _check_iot_review_artifacts(self, task, evidence):
        from .iot import ARTIFACTS, artifact_hashes, check_approval_artifacts

        expected = evidence.get("files")
        check_approval_artifacts(task["workspace"], expected)
        snapshot = {row["name"]: row["content"] for row in self.db.q(
            "SELECT name, content FROM iot_review_files WHERE task_id=?", (task["id"],)
        )}
        if snapshot.keys() != ARTIFACTS or artifact_hashes(snapshot) != expected:
            raise ValueError("Bản chụp PLC thiếu tệp hoặc không khớp SHA-256 đã trình")

    def decide_approval(self, aid: int, approve: bool, note: str = "", edited_body: str | None = None,
                        decided_by: str | None = None) -> dict:
        a = self.get_approval(aid)
        if not a:
            raise KeyError(aid)
        if a["action"] == "iot_review":
            with self.db.write_transaction():
                out = self._apply_approval(self.get_approval(aid), approve, note, edited_body, decided_by)
        else:
            out = self._apply_approval(a, approve, note, edited_body, decided_by)
        if out.get("status") != "pending":  # a first vote of a two-person approval is not a decision yet
            self._record_learning_signal(out, decided_by)
        refused = out.pop("_safety_refused", None)
        if refused:
            raise SafetyRefused(refused)
        return out

    def _record_learning_signal(self, approval: dict, decided_by: str | None) -> None:
        """Every human decision is a next-state signal for the learning loop (never affects policy)."""
        try:
            from .learn_store import record_approval_signal
        except ImportError:  # learning module not installed yet
            return
        try:
            record_approval_signal(self, approval, decided_by)
        except Exception as exc:  # noqa: BLE001 — learning must never break approvals
            self.db.add_event(approval.get("task_id"), approval.get("agent_id"), "learn_error",
                              f"Không ghi được feedback từ approval: {type(exc).__name__}")

    def _check_edited_body(self, a: dict, edited_body: str) -> None:
        """An operator edit is re-classified: it may not escalate to a deny-level action, and an edit that
        changes the action class is refused (approve the original or reject instead)."""
        if a["tool_name"] != "Bash" or a["edit_field"] != "command":
            return
        t = self.get_task(a["task_id"])
        prof = self.profiles.get(t["agent_id"], {}) if t else {}
        d = decide("Bash", {"command": edited_body}, t["workspace"] if t else ".", prof.get("policy"))
        if d.level == "deny":
            raise ValueError(f"Nội dung sửa bị policy chặn ({d.action}): {d.reason}")
        if RANK[d.level] >= RANK["approve"] and d.action != a["action"]:
            raise ValueError(f"Nội dung sửa đổi loại hành động ({a['action']} -> {d.action}); "
                             "hãy từ chối và yêu cầu agent đề xuất lại")

    def _apply_approval(self, a: dict, approve: bool, note: str, edited_body: str | None,
                        decided_by: str | None = None) -> dict:
        aid = a["id"]
        if a["status"] != "pending":
            raise ValueError(f"approval #{aid} đã ở trạng thái {a['status']}")
        if a["action"] == "iot_review":
            task = self.get_task(a["task_id"])
            if not task or task["status"] != "waiting_approval":
                raise ValueError("Task PLC chưa sẵn sàng duyệt")
        status = "rejected"
        pol = self._policy_for(a)
        auto_reject: list[str] = []
        if approve:
            status = "edited" if (edited_body is not None and edited_body != a["body"]) else "approved"
            if status == "edited":
                self._check_edited_body(a, edited_body)
            if a["action"] != "iot_review" and safety.two_person_required(a["action"], pol):
                if status == "edited":
                    raise ValueError("Hành động cần 2 người duyệt không cho sửa nội dung; hãy từ chối và "
                                     "yêu cầu agent đề xuất lại")
                vs = safety.add_vote(self.db, aid, decided_by)
                safety.audit_append(self.db, "approve_vote", decided_by, aid, a["task_id"], a["action"],
                                    {"votes": len(vs), "needed": 2})
                if len(vs) < 2:
                    self.db.add_event(a["task_id"], a["agent_id"], "approval_vote",
                                      f"Duyệt 1/2 #{aid} bởi {decided_by or 'unknown'}: cần thêm 1 người vận hành khác",
                                      {"approval_id": aid, "votes": len(vs)})
                    return self.get_approval(aid)
            if a["action"] == "iot_review":
                if status != "approved":
                    raise ValueError("Duyệt mô phỏng PLC phải dùng đúng bộ tệp đã trình")
                self._check_iot_review_artifacts(task, a["tool_input"])
        with safety._lock:
            act = None
            if status in ("approved", "edited") and a["action"] != "iot_review":
                act = self._actuation_gate(a, pol, edited_body if status == "edited" else None)
                if act and act["reasons"]:
                    auto_reject = act["reasons"]
                    status = "rejected"
                    note = ("[tự động từ chối] " + "; ".join(auto_reject) + (f" | {note}" if note else ""))
            applied = self.db.one(
                "UPDATE approvals SET status=?, decided_at=?, note=?, edited_body=?, decided_by=?, "
                "decided_credential=? WHERE id=? AND status='pending' RETURNING id",
                (status, time.time(), note, edited_body if status == "edited" else None, decided_by,
                 safety.credential_of(decided_by) if decided_by is not None else None, aid),
            )
            if not applied:
                raise ValueError(f"approval #{aid} đã được xử lý")
            if act and not auto_reject:
                safety.record_actuation(self.db, act["device"], a["action"], act["ref"], aid, a["task_id"],
                                        decided_by)
        safety.audit_append(self.db, "auto_rejected" if auto_reject else status, decided_by, aid, a["task_id"],
                            a["action"], {"note": note, "tool_name": a["tool_name"], "title": a["title"],
                                          "body_sha256": _sha(a["body"]),
                                          "edited_sha256": _sha(edited_body) if status == "edited" else None,
                                          **({"actuation": act} if act else {})})
        verb = {"approved": "Đã duyệt", "edited": "Đã duyệt (có sửa nội dung)", "rejected": "Từ chối"}[status]
        self.db.add_event(a["task_id"], a["agent_id"], "approval_decision",
                          f"{verb} #{aid}" + (f": {note}" if note else ""), {"approval_id": aid, "status": status})
        if a["action"] == "iot_review":
            outcome = self.get_approval(aid)
            self.finish_iot_review(outcome)
            return outcome
        t = self.get_task(a["task_id"])
        still = self.db.one("SELECT COUNT(*) n FROM approvals WHERE task_id=? AND status='pending'", (t["id"],))["n"]
        if t["status"] == "waiting_approval" and not still:
            self.set_status(t["id"], "running", "Tiếp tục chạy sau quyết định duyệt")
        out = self.get_approval(aid)
        if auto_reject:
            self.db.add_event(a["task_id"], a["agent_id"], "safety_refused",
                              f"Approval #{aid} bị tự động từ chối: " + "; ".join(auto_reject),
                              {"approval_id": aid, "reasons": auto_reject})
            out["_safety_refused"] = "Không thực thi: " + "; ".join(auto_reject)
        return out

    def _policy_for(self, a: dict) -> dict:
        t = self.get_task(a["task_id"])
        return (self.profiles.get(t["agent_id"], {}) if t else {}).get("policy") or {}

    def _actuation_gate(self, a: dict, pol: dict, edited_body: str | None) -> dict | None:
        """Interlock + rate limit for physical actions at approval execution (see orchestrator/safety.py).
        Returns None for non-physical actions, else {device, ref, reasons, interlock_checked, recent, limit}."""
        limit = safety.rate_limit_for(a["action"], pol)
        if a["action"] not in PHYSICAL_ACTIONS and limit is None:
            return None
        inp = dict(a["tool_input"] or {})
        if edited_body is not None and a.get("edit_field"):
            inp[a["edit_field"]] = edited_body
        device = safety.device_key(a["tool_name"], inp)
        ref = str(inp.get("proposal_id") or f"approval-{a['id']}")
        reasons = []
        has_provider, state = safety.device_state(device)
        if has_provider:
            il = safety.check_interlocks(safety.ActuationRequest(device, a["action"], state, ref=ref,
                                                                 approval_id=a["id"], task_id=a["task_id"]))
            if not il.allowed:
                reasons.append(f"interlock[{il.source}]: {il.reason}")
        recent = safety.recent_actuations(self.db, device, a["action"])
        already = bool(self.db.one("SELECT 1 FROM actuation_log WHERE device_id=? AND action=? AND ref=? "
                                   "AND ts>?", (device, a["action"], ref, time.time() - safety.WINDOW_S)))
        if limit is not None and not already and recent >= limit:
            reasons.append(f"rate limit: {recent} lần {a['action']} cho thiết bị {device} trong 1 giờ "
                           f"(tối đa {limit})")
        return {"device": device, "ref": ref, "reasons": reasons, "interlock_checked": has_provider,
                "recent": recent, "limit": limit}

    def finish_iot_review(self, approval):
        task = self.get_task(approval["task_id"])
        if not task or task["status"] != "waiting_approval":
            return
        error = None
        if approval["status"] == "approved":
            try:
                self._check_iot_review_artifacts(task, approval["tool_input"])
            except ValueError as exc:
                error = str(exc)
        else:
            error = "Chưa được Vi duyệt: " + approval["status"]
        status = "failed" if error else "done"
        summary = None if error else "Mô phỏng đạt và đã duyệt bộ kết quả"
        changed = self.db.one(
            "UPDATE tasks SET status=?, error=?, result=?, finished_at=? "
            "WHERE id=? AND status='waiting_approval' RETURNING id",
            (status, error, summary, time.time(), task["id"]),
        )
        if changed:
            self.db.add_event(task["id"], task["agent_id"], "status", error or summary,
                              {"from": "waiting_approval", "to": status})

    def resolved_input(self, a: dict) -> dict:
        """Input cuối cùng của tool sau khi người duyệt (có thể đã sửa)."""
        inp = dict(a["tool_input"])
        if a["status"] == "edited" and a["edit_field"]:
            inp[a["edit_field"]] = a["edited_body"]
        return inp

    def wait_approval(self, aid: int, timeout: float = 3600, poll: float = 0.2,
                      should_stop=None) -> dict:
        end = time.time() + timeout
        while time.time() < end:
            a = self.get_approval(aid)
            if a["status"] != "pending":
                return a
            if should_stop and should_stop():
                break
            time.sleep(poll)
        self.db.x("UPDATE approvals SET status='expired', decided_at=? WHERE id=? AND status='pending'",
                  (time.time(), aid))
        return self.get_approval(aid)

    # ------------------------------------------------------------ tổng hợp cho UI
    def summary(self, *, owner_ids: tuple[str, ...] | None = None) -> dict:
        tasks = self.list_tasks(owner_ids=owner_ids)
        return {
            "now": time.time(),
            "tasks": tasks,
            "agents": self.list_agents(owner_ids=owner_ids),
            "approvals": self.list_approvals("pending", owner_ids=owner_ids),
            "counts": {s: sum(1 for t in tasks if t["status"] == s) for s in STATUSES},
            "default_runner": self.default_runner,
        }


class SafetyRefused(ValueError):
    """The operator approved, but a safety gate (interlock / rate limit) refused; approval is now rejected."""


def _sha(s: str | None) -> str | None:
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest() if s is not None else None


def _brief(tool_name: str, tool_input: dict) -> str:
    if tool_name == "Bash":
        s = tool_input.get("command", "")
    elif "file_path" in tool_input:
        s = tool_input["file_path"]
    else:
        s = json.dumps(tool_input, ensure_ascii=False)
    s = str(s).replace("\n", " ")
    return s if len(s) <= 160 else s[:157] + "..."
