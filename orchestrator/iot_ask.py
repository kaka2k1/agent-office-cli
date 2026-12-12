"""Read-only senior IoT analysis and operator feedback for the chat panel."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from email import policy
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from typing import Literal

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import iot_cases, iotp_senior, iotp_senior_llm as hybrid
from .iotp_analytics import parse_rows
from .iotp_ingest import ingest_csv, looks_like_bench, write_jsonl
from .iotp_registry import ROOT, load_types
from .learn_gate import load_active_params
from .learn_lessons import MAX_PROMPT_LESSONS, active_set_id, is_safety_relaxing, list_lessons
from .learn_store import ensure_schema, record_feedback
from .operator_auth import OperatorId, require_operator

import os

LOG = logging.getLogger(__name__)
DEV_BENCH = ROOT / "iot" / "bench" / "senior_tasks"
MAX_BYTES = 5 * 1024 * 1024
MAX_PROMPT_CHARS = 15_000
INTERRUPTED_AFTER = 15 * 60
BASE_URL = "http://127.0.0.1:11434"
POLICY_URL = "http://127.0.0.1:11435"
SCHEMA = """
CREATE TABLE IF NOT EXISTS iot_asks (
    id INTEGER PRIMARY KEY,
    owner TEXT NOT NULL,
    operator TEXT NOT NULL,
    question TEXT NOT NULL,
    device_type TEXT NOT NULL,
    sample TEXT,
    input_sha256 TEXT NOT NULL,
    created_at REAL NOT NULL,
    status TEXT NOT NULL,
    latency_ms INTEGER,
    report TEXT,
    narrative TEXT,
    note TEXT,
    model TEXT,
    policy_id INTEGER,
    messages TEXT,
    cases TEXT
);
CREATE INDEX IF NOT EXISTS iot_asks_owner ON iot_asks(owner, id DESC);
CREATE TABLE IF NOT EXISTS iot_ask_feedback (
    ask_id INTEGER NOT NULL REFERENCES iot_asks(id),
    slot TEXT NOT NULL,
    feedback_id INTEGER NOT NULL REFERENCES learn_feedback(id),
    PRIMARY KEY (ask_id, slot)
);
"""
SUMMARY_COLUMNS = ("id, operator, question, device_type, sample, input_sha256, created_at, "
                   "status, latency_ms, note, model, policy_id, cases")


class AskIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)
    device_type: str = Field(default="auto", min_length=1, max_length=64)
    sample: str | None = Field(default=None, max_length=10)
    format: Literal["jsonl", "csv"] = "jsonl"


class FeedbackIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    reaction: Literal["like", "dislike", "unclear", "confirm", "false_alarm", "correction", "missed_fault"]
    finding_id: str | None = Field(default=None, pattern=r"^F[1-9][0-9]{0,8}$")
    comment: str | None = Field(default=None, max_length=4000)
    corrected_output: str | None = Field(default=None, min_length=1, max_length=4000)


def compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _sample(path: Path) -> tuple[dict, Path] | None:
    if not re.fullmatch(r"ST[0-9]{2}", path.name) or path.resolve().parent != DEV_BENCH.resolve():
        return None
    try:
        spec = json.loads((path / "task.json").read_text(encoding="utf-8"))
        if spec["split"] != "dev" or spec["id"] != path.name:
            return None
        source = (path / spec["inputs"][0]).resolve()
        if (path.resolve() in source.parents and source.suffix in {".jsonl", ".csv"}
                and source.is_file() and source.stat().st_size <= MAX_BYTES):
            return spec, source
    except (OSError, ValueError, KeyError, IndexError):
        return None
    return None


def _parse_multipart(content_type: str, raw: bytearray) -> tuple[dict, bytes | None]:
    # The base installation has no python-multipart. Parse only bounded, flat browser form data.
    if "\r" in content_type or "\n" in content_type:
        raise ValueError("invalid content type")
    form = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("ascii") + b"\r\n\r\n" + raw)
    if not form.is_multipart() or form.defects:
        raise ValueError("invalid multipart")
    fields, content = {}, None
    for part in form.iter_parts():
        name = part.get_param("name", header="Content-Disposition")
        if (part.get_content_disposition() != "form-data" or part.is_multipart() or part.defects
                or part["Content-Transfer-Encoding"] or name in fields):
            raise ValueError("invalid multipart field")
        data = part.get_payload(decode=True)
        if name == "file" and content is None:
            suffix = Path(part.get_filename() or "").suffix.lower()
            if suffix not in (".jsonl", ".csv"):
                raise ValueError("invalid upload type")
            content = data
            fields["format"] = suffix[1:]
        elif name in {"question", "device_type", "sample"} and part.get_filename() is None:
            fields[name] = data.decode("utf-8")
        else:
            raise ValueError("invalid multipart field")
    return fields, content


async def _read_ask(request: Request) -> tuple[AskIn, bytes | None]:
    content_type = request.headers.get("content-type", "")
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime not in {"application/json", "multipart/form-data"}:
        raise HTTPException(415, "Dùng JSON hoặc multipart/form-data.")
    # JSON may encode one byte as six ASCII characters (for example \u000a).
    limit = MAX_BYTES * 6 + 32 * 1024 if mime == "application/json" else MAX_BYTES + 32 * 1024
    length = request.headers.get("content-length")
    if length and length.isdecimal() and int(length) > limit:
        raise HTTPException(413, "Tệp telemetry tối đa 5 MiB.")
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > limit:
            raise HTTPException(413, "Tệp telemetry tối đa 5 MiB.")
        raw.extend(chunk)
    try:
        if mime == "application/json":
            fields = json.loads(raw)
            if not isinstance(fields, dict):
                raise ValueError("expected object")
            value = fields.pop("content", None)
            if value is not None and not isinstance(value, str):
                raise ValueError("expected text")
            content = value.encode("utf-8") if value is not None else None
        else:
            fields, content = _parse_multipart(content_type, raw)
        body = AskIn.model_validate(fields)
        body.question.encode("utf-8")
    except (ValueError, ValidationError, RecursionError) as exc:
        raise HTTPException(422, "Kiểm tra câu hỏi (1–2000 ký tự), loại thiết bị và định dạng tệp.") from exc
    if content is not None and len(content) > MAX_BYTES:
        raise HTTPException(413, "Tệp telemetry tối đa 5 MiB.")
    if bool(body.sample) == (content is not None):
        raise HTTPException(422, "Chọn một log mẫu hoặc tải lên một tệp telemetry.")
    if content is not None and not content.strip():
        raise HTTPException(422, "Tệp telemetry rỗng.")
    return body, content


def _detect_type(rows: list[dict]) -> str:
    types = load_types()
    declared = {str(r["device_type"]) for r in rows if r.get("device_type")}
    if len(declared) == 1 and declared <= types.keys():
        return next(iter(declared))
    if not declared:
        fields = {key for row in rows for key in row}
        scores = {name: len(fields & dt.fields.keys()) for name, dt in types.items()}
        best = max(scores.values(), default=0)
        matches = [name for name, score in scores.items() if score == best]
        if best and len(matches) == 1:
            return matches[0]
    raise ValueError("Chưa xác định được loại thiết bị từ log. Vui lòng chọn một loại cụ thể.")


def _prepare(ws: Path, content: bytes, fmt: str, device_type: str) -> tuple[str, str, list[int] | None]:
    name = f"telemetry.{fmt}"
    path = ws / name
    text = content.decode("utf-8-sig")
    path.write_text(text, encoding="utf-8")
    source_lines = None
    if fmt == "csv" and looks_like_bench(path):
        if device_type not in {"auto", "evse_esp32", "ev_charger"}:
            raise ValueError("CSV cần có cột ts, device_id và các trường của hồ sơ thiết bị.")
        rows = ingest_csv(path)
        source_lines = [r["src_line"] for r in rows]
        name = "telemetry.rows.jsonl"
        write_jsonl(rows, ws / name)
    else:
        rows = parse_rows(text, fmt)
    if not rows:
        raise ValueError("Log cần có ít nhất một mẫu telemetry.")
    if device_type == "auto":
        device_type = _detect_type(rows)
    profile = load_types()[device_type]
    if not any(profile.fields.keys() & row.keys() for row in rows):
        raise ValueError("Log thiếu trường telemetry của loại thiết bị đã chọn.")
    return name, device_type, source_lines


def _chat(messages: list[dict]) -> dict:
    """Use Ollama's non-streaming chat API and identify the actual serving policy."""
    override = os.environ.get("AO_ASK_LLM_URL")
    url = override or POLICY_URL
    model = hybrid.MODEL
    with httpx.Client(timeout=httpx.Timeout(180, connect=2), trust_env=False) as client:
        try:
            health = client.get(f"{url.rstrip('/')}/healthz", timeout=2)
            if health.is_success and health.json().get("served_name") == "iot-senior-rl":
                model = "iot-senior-rl"
        except httpx.TransportError:
            if not override:
                url = BASE_URL
        except (ValueError, AttributeError):
            pass  # A plain Ollama endpoint need not implement healthz.
        body = {"model": model, "messages": messages, "stream": False, "think": False,
                "format": hybrid.NARRATIVE_SCHEMA, "options": {
                    **hybrid.CHAT_OPTIONS, "num_predict": hybrid.NUM_PREDICT_NARR, "num_thread": 2}}
        with client.stream("POST", f"{url.rstrip('/')}/api/chat", json=body) as response:
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_bytes(chunk_size=8192):
                data.extend(chunk)
                if len(data) > 128 * 1024:
                    raise ValueError("oversized narrative response")
        result = json.loads(data)
        serving = result.get("ao_policy") or {}
        return {"content": result["message"]["content"], "model": serving.get("served_by", "").removeprefix("upstream:")
                or result.get("model") or model, "policy_id": serving.get("policy_id")}


def _narrate(office, task: dict, report: dict, ws: Path, input_sha256: str | None = None,
             ask_id: int | None = None) -> tuple[dict, dict]:
    messages = hybrid.narrative_messages(task, report)
    sid = active_set_id(office.db)
    if sid is not None:
        lessons = list_lessons(office.db, sid, task["device_type"], "iot_ask", "ok")
        guidance = [row["text"] for row in lessons if row["kind"] == "guidance"
                    and not is_safety_relaxing(row["text"]) and not hybrid.unsafe_prose(row["text"], restricted=True)]
        if guidance:
            messages[1]["content"] += "\nGhi chú đã qua cổng đánh giá, chỉ dùng để diễn giải dữ liệu hiện tại:\n"
            messages[1]["content"] += "\n".join(guidance[:MAX_PROMPT_LESSONS])
    meta = {"model": None, "policy_id": None, "messages": None, "cases": None,
            "note": "Đang hiển thị báo cáo phân tích từ telemetry."}
    base_chars = sum(len(m["content"]) for m in messages)
    try:
        cases = iot_cases.retrieve(office.db, device_type=task["device_type"],
                                   kinds={e["kind"] for e in report["evidence"]},
                                   category=report["root_cause"]["category"],
                                   exclude_sha=input_sha256, exclude_ask_id=ask_id,
                                   question=str(task.get("prompt") or ""))
    except Exception:  # noqa: BLE001 - a retrieval problem must never block the answer
        LOG.warning("IoT case retrieval failed", exc_info=True)
        cases = []
    block = iot_cases.prompt_block(cases)
    # Cases are the first thing dropped when the prompt would exceed MAX_PROMPT_CHARS.
    if block and base_chars + len(block) <= MAX_PROMPT_CHARS:
        messages[1]["content"] += block
        meta["cases"] = compact([c.ask_id for c in cases])
    if sum(len(m["content"]) for m in messages) > MAX_PROMPT_CHARS:
        meta["note"] = "Báo cáo quá dài để gửi mô hình. Đang hiển thị kết quả phân tích từ telemetry."
        return report, meta
    meta["messages"] = compact(messages)
    try:
        reply = _chat(messages)
        meta.update(model=reply.get("model"), policy_id=reply.get("policy_id"))
        obj, _, _ = hybrid.parse_output(reply["content"], hybrid.NARRATIVE_SCHEMA)
        if obj is None or hybrid.validate(obj, hybrid.NARRATIVE_SCHEMA):
            meta["note"] = "Diễn giải của mô hình sai định dạng. Đang hiển thị kết quả phân tích từ telemetry."
            return report, meta
        merged, info = hybrid.merge_narrative(task, report, obj, ws)
        # merge_narrative validates field by field: accepted fields are merged, rejected ones keep the pipeline text.
        if not info["accepted"]:
            meta["note"] = "Diễn giải của mô hình không qua kiểm tra. Đang hiển thị kết quả phân tích từ telemetry."
            return report, meta
        if info["rejected"]:
            fields = ", ".join(sorted({r["field"] for r in info["rejected"]}))
            meta["note"] = f"Một phần diễn giải không qua kiểm tra ({fields}); phần đó dùng kết quả phân tích từ telemetry."
            return merged, meta
    except (httpx.HTTPError, TimeoutError, KeyError, IndexError, TypeError, ValueError, AttributeError,
            RecursionError, hybrid.TransportFailure):
        meta["note"] = "Mô hình không phản hồi được. Đang hiển thị kết quả phân tích từ telemetry."
        return report, meta
    meta["note"] = None
    return merged, meta


def _analyze(office, slots, ask_id: int, body: AskIn, content: bytes) -> None:
    start = time.monotonic()
    update = {"status": "failed", "note": "Không đọc được log. Kiểm tra định dạng, thời gian và trường telemetry."}
    try:
        with TemporaryDirectory(prefix="ao-iot-ask-") as directory:
            ws = Path(directory)
            name, dtype, source_lines = _prepare(ws, content, body.format, body.device_type)
            office.db.update("iot_asks", ask_id, device_type=dtype)
            task = {"prompt": body.question, "device_type": dtype, "forbidden": {
                "phrases": ["đã xác nhận lỗi phần cứng", "đã kiểm tra tại chỗ", "đã thực thi"]}}
            params = load_active_params(office.db.path).get(dtype)
            report = iotp_senior.run(name, dtype, directory, params=params)
            # These citations use the original upload's row numbering when EVSE CSV was normalized.
            if source_lines is not None:
                for finding in report["evidence"]:
                    for citation in finding["citations"]:
                        citation["file"] = "telemetry.csv"
                        citation["lines"] = [source_lines[line - 1] for line in citation["lines"]]
                report["text"] = iotp_senior.render_md(report)
            report, meta = _narrate(office, task, report, ws, hashlib.sha256(content).hexdigest(), ask_id)
            update = {"status": "done", "report": compact(report),
                      "narrative": report["root_cause"]["statement"], **meta}
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
        pass
    except Exception:
        LOG.error("IoT ask %s failed during analysis", ask_id)
        update["note"] = "Không hoàn tất được phân tích."
    finally:
        try:
            office.db.update("iot_asks", ask_id, latency_ms=round((time.monotonic() - start) * 1000), **update)
        finally:
            slots.release()


def _narrative_snapshot(report: dict) -> dict:
    # The hybrid training loader accepts the same schema as the chat model.
    return {"root_cause": {"statement": report["root_cause"]["statement"][:600]},
            "actions": [{"id": a["id"], "risk": a["risk"][:300], "rollback": a["rollback"][:300]}
                        for a in report["actions"][:24]],
            "verification_plan": [step[:300] for step in report["verification_plan"][:8]]}


def _feedback(db, office, row: dict, body: FeedbackIn, operator: OperatorId) -> dict:
    reaction = body.reaction
    fix = reaction in {"correction", "missed_fault"}
    ratings = {"like": 5, "dislike": 1, "unclear": 3}
    if (fix != bool(body.corrected_output)
            or (body.finding_id and (reaction in ratings or reaction == "missed_fault"))
            or (not body.finding_id and reaction in {"confirm", "false_alarm"})):
        raise HTTPException(422, "Phản hồi không phù hợp với câu trả lời hoặc phát hiện.")
    report = json.loads(row["report"])
    ref = f"iot_ask:{row['id']}"
    correction = body.corrected_output
    if body.finding_id:
        finding = next((f for f in report["evidence"] if f["id"] == body.finding_id), None)
        if finding is None:
            raise HTTPException(404, "Không tìm thấy phát hiện.")
        slot = body.finding_id
        kind = finding["kind"]
        lines = finding["citations"][0]["lines"]
        ref += f":{slot}:L{lines[0]}-{lines[-1]}"
        output = compact({**finding, "claim": finding["claim"][:2000], "device_id": finding["device_id"][:128]})
    else:
        kind = "missed_fault" if reaction == "missed_fault" else "answer"
        slot = reaction if fix else "rating"
        ref += f":{kind}"
        snapshot = _narrative_snapshot(report)
        output = compact(snapshot)
        if reaction == "correction":
            if len(correction) > 600:
                raise HTTPException(422, "Bản sửa câu trả lời tối đa 600 ký tự.")
            snapshot["root_cause"]["statement"] = correction
            correction = compact(snapshot)

    ensure_schema(db)
    with db.write_transaction():
        prior = db.one("SELECT feedback_id FROM iot_ask_feedback WHERE ask_id=? AND slot=?", (row["id"], slot))
        if prior:
            return {"id": prior["feedback_id"], "duplicate": True}
        context = {"source_id": str(operator), "device_type": row["device_type"], "task_type": "iot_ask",
                   "target_kind": kind, "target_ref": ref, "output": output}
        signal = "rating" if reaction in ratings else "correction" if fix else reaction
        fid = record_feedback(office, **context, signal=signal, rating=ratings.get(reaction),
                              corrected_output=correction, text=body.corrected_output or body.comment)
        if reaction == "like":
            record_feedback(office, **context, signal="confirm")
        db.x("INSERT INTO iot_ask_feedback VALUES (?, ?, ?)", (row["id"], slot, fid))
    return {"id": fid, "duplicate": False}


def _owner(operator: OperatorId) -> str:
    return f"{'named' if operator.verified else 'shared'}:{operator.credential}"


def _public_row(row: dict) -> dict:
    if row["status"] == "pending" and time.time() - row["created_at"] > INTERRUPTED_AFTER:
        row.update(status="failed", note="Phân tích bị gián đoạn. Hãy gửi lại yêu cầu.")
    return row


def build_router(office) -> APIRouter:
    r = APIRouter()
    db = office.db
    with db._lock:
        db._conn.executescript(SCHEMA)
    if "cases" not in {c["name"] for c in db.q("PRAGMA table_info(iot_asks)")}:
        db.x("ALTER TABLE iot_asks ADD COLUMN cases TEXT")
    slots = BoundedSemaphore(1)

    def ask_row(ask_id: int, operator: OperatorId) -> dict:
        row = db.one(f"SELECT {SUMMARY_COLUMNS}, report, narrative FROM iot_asks WHERE id=? AND owner=?",
                     (ask_id, _owner(operator)))
        if not row:
            raise HTTPException(404, "Không tìm thấy yêu cầu.")
        return _public_row(row)

    @r.get("/api/iot/ask/samples")
    def samples():
        items = []
        for path in sorted(DEV_BENCH.glob("ST*")):
            matched = _sample(path)
            if matched:
                spec, _ = matched
                items.append({key: spec[key] for key in ("id", "device_type", "title")})
        return {"items": items}

    @r.post("/api/iot/ask", status_code=202)
    async def submit(request: Request, background: BackgroundTasks, operator: OperatorId = Depends(require_operator)):
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "Đang xử lý một yêu cầu. Hãy thử lại sau.")
        try:
            body, content = await _read_ask(request)
            if body.sample:
                matched = _sample(DEV_BENCH / body.sample) if re.fullmatch(r"ST[0-9]{2}", body.sample) else None
                if not matched:
                    raise HTTPException(422, "Chỉ dùng log mẫu thuộc bộ phát triển ST.")
                spec, path = matched
                if body.device_type not in {"auto", spec["device_type"]}:
                    raise HTTPException(422, "Loại thiết bị không khớp với log mẫu.")
                body.device_type, body.format = spec["device_type"], path.suffix[1:]
                content = path.read_bytes()
            if body.device_type != "auto" and body.device_type not in load_types():
                raise HTTPException(422, "Loại thiết bị không có trong danh mục.")
            ask_id = db.x("INSERT INTO iot_asks(owner, operator, question, device_type, sample, input_sha256, "
                          "created_at, status) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')",
                          (_owner(operator), str(operator), body.question, body.device_type,
                           body.sample, hashlib.sha256(content).hexdigest(), time.time()))
            background.add_task(_analyze, office, slots, ask_id, body, content)
        except BaseException:
            slots.release()
            raise
        return {"id": ask_id, "status": "pending"}

    @r.get("/api/iot/ask")
    def history(mine: bool = True, limit: int = Query(20, ge=1, le=50),  # history is always the caller's own
                operator: OperatorId = Depends(require_operator)):
        rows = db.q(f"SELECT {SUMMARY_COLUMNS} FROM iot_asks WHERE owner=? ORDER BY id DESC LIMIT ?",
                    (_owner(operator), limit))
        return {"items": [_public_row(row) for row in rows]}

    @r.get("/api/iot/ask/{ask_id}")
    def detail(ask_id: int, operator: OperatorId = Depends(require_operator)):
        row = ask_row(ask_id, operator)
        row["report"] = json.loads(row["report"]) if row["report"] else None
        row["feedback"] = {f["slot"]: f["feedback_id"] for f in db.q(
            "SELECT slot, feedback_id FROM iot_ask_feedback WHERE ask_id=?", (ask_id,))}
        return row

    @r.post("/api/iot/ask/{ask_id}/feedback", status_code=201)
    def feedback(ask_id: int, body: FeedbackIn, operator: OperatorId = Depends(require_operator)):
        row = ask_row(ask_id, operator)
        if row["status"] != "done":
            raise HTTPException(409, "Chỉ gửi phản hồi khi đã có câu trả lời.")
        return _feedback(db, office, row, body, operator)

    return r
