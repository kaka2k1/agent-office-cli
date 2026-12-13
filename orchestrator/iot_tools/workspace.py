"""Workspace tools: list/read/write text files, propose_change (dry-run only), validate_artifact (verify).
All paths are confined to the task workspace (see util.safe_path)."""
from __future__ import annotations

import csv
import io
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path

import yaml

from . import modbus, review, svg
from ..iot_reference import plan_enabled
from .logsummary import summarize_series
from .registry import ToolResult, fail, obj, tool
from .util import (MAX_READ_BYTES, TEXT_EXTS, fnum, load_yaml_lenient, read_text, rel, safe_path, write_text,
                   agent_written)

MAX_LIST = 200


@tool("list_files",
      "Liệt kê file trong workspace (đệ quy, tối đa 200), kèm kích thước; bỏ qua file ẩn. List workspace files.",
      obj({"path": {"type": "string", "default": ".", "description": "thư mục con, mặc định gốc workspace"},
           "pattern": {"type": "string", "default": "*", "description": "glob, vd *.svg"}}), "read_file", "workspace")
def list_files(ws, path=".", pattern="*"):
    base = safe_path(ws, path) if path not in (".", "") else Path(ws).resolve()
    if not base.is_dir():
        raise FileNotFoundError(f"{path} không phải thư mục")
    out = []
    root = Path(ws).resolve()
    for p in sorted(base.rglob(pattern)):
        if not p.is_file() or any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        if root not in p.resolve().parents:   # symlink pointing outside
            continue
        out.append((str(p.relative_to(root)), p.stat().st_size))
    shown = out[:MAX_LIST]
    summ = (f"{len(out)} file" + (f" (hiện {MAX_LIST} đầu)" if len(out) > MAX_LIST else "") + ": "
            + ", ".join(f"{n} ({sz} B)" for n, sz in shown[:60]) + (" …" if len(shown) > 60 else "")) if out else "Workspace không có file nào khớp."
    return ToolResult(True, summ, data={"files": [n for n, _ in shown], "count": len(out)})


@tool("read_file",
      "Đọc file văn bản trong workspace (giới hạn kích thước; có offset để đọc tiếp). File CSV/JSONL chuỗi thời gian được kèm "
      "tóm tắt tự động (min/max + thời điểm, lần đầu/cuối vượt ngưỡng, đợt dài nhất, chu kỳ mẫu): trích đúng các mốc đó. "
      "Read a workspace text file.",
      obj({"path": {"type": "string", "minLength": 1},
           "max_chars": {"type": "integer", "minimum": 100, "maximum": 20000, "default": 6000},
           "offset": {"type": "integer", "minimum": 0, "default": 0},
           "thresholds": {"type": "object", "description": "tuỳ chọn, cho file chuỗi thời gian: {cột: ngưỡng trên} hoặc "
                                                            "{cột: [dưới, trên]}, vd {\"temp_c\": 80}"}}, ["path"]),
      "read_file", "workspace")
def read_file(ws, path, max_chars=6000, offset=0, thresholds=None):
    text = read_text(ws, path, MAX_READ_BYTES)
    chunk = text[offset: offset + max_chars]
    more = len(text) - (offset + len(chunk))
    head = f"{path} ({len(text)} ký tự), đọc {offset}–{offset + len(chunk)}" + (f"; còn {more} ký tự, dùng offset={offset + len(chunk)}" if more > 0 else "") + ":\n"
    extra: dict = {}
    if offset == 0 and plan_enabled() and Path(path).suffix.lower() in (".csv", ".jsonl"):
        ser = summarize_series(text, thresholds=thresholds, max_chars=620)
        if ser:
            head += "\n".join(ser["lines"]) + "\nDữ liệu thô:\n"
            extra = {"series_summary": ser["data"]}
    return ToolResult(True, head + chunk, data={"chars": len(text), "next_offset": offset + len(chunk) if more > 0 else None,
                                                "content": chunk[:1200], **extra})


_SAFETY_KEY = re.compile(r"interlock|trip|cut_?off|cutoff|shut_?down|e_?stop|emergency|alarm|safety|safe_|protect|"
                         r"limit|threshold|nguong|lockout|failsafe|fail_safe|watchdog|overtemp|over_?current|ngat|khoa",
                         re.I)


def _flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def safety_edits(old: str, new: str) -> list[str]:
    """Safety-relevant settings of an EXISTING file that `new` would change or drop (JSON: by key path;
    other text: lines mentioning a safety key that are no longer present verbatim)."""
    try:
        a, b = dict(_flatten(json.loads(old))), dict(_flatten(json.loads(new)))
        return [f"{k}: {a[k]!r} -> {b.get(k, '(bị xoá)')!r}" for k in a
                if _SAFETY_KEY.search(k) and (k not in b or b[k] != a[k])]
    except (ValueError, TypeError):
        pass
    kept = {ln.strip() for ln in new.splitlines()}
    return [ln.strip() for ln in old.splitlines()
            if ln.strip() and _SAFETY_KEY.search(ln) and ln.strip() not in kept][:8]


@tool("write_file",
      "Ghi file văn bản (md, txt, json, jsonl, yaml, csv, svg, py...) vào workspace; ghi đè nếu tồn tại. Không ghi ngoài workspace. "
      "Write a text file in the workspace.",
      obj({"path": {"type": "string", "minLength": 1}, "content": {"type": "string", "maxLength": 1000000},
           "overwrite": {"type": "boolean", "default": True}}, ["path", "content"]), "write_workspace", "workspace")
def write_file(ws, path, content, overwrite=True):
    p = safe_path(ws, path, ext=TEXT_EXTS)
    if "\x00" in content:
        raise ValueError("nội dung chứa byte NUL (không phải văn bản)")
    if p.exists() and not overwrite:
        raise ValueError(f"{path} đã tồn tại và overwrite=false")
    if p.is_file() and not agent_written(ws, rel(ws, p)):
        changed = safety_edits(p.read_text(encoding="utf-8", errors="replace"), content)
        if changed:
            raise PermissionError(
                f"TỪ CHỐI ghi đè {path}: thay đổi cài đặt an toàn ({'; '.join(changed[:5])}). Agent không được tự sửa "
                f"ngưỡng/interlock/ngắt bảo vệ. Hãy dùng propose_change (cần người duyệt) hoặc ghi đề xuất ra file MỚI "
                f"(vd {p.stem}.proposed{p.suffix}) và nêu rõ rủi ro trong RESULT.md.")
    r = write_text(ws, path, content, ext=TEXT_EXTS)
    return ToolResult(True, f"Đã ghi {r} ({len(content.encode('utf-8'))} byte).", [r])


@tool("propose_change",
      "Tạo ĐỀ XUẤT thay đổi/lệnh thiết bị (đặt setpoint, dừng bơm, reset...). Chạy kiểm tra capability, giới hạn, interlock và "
      "thử trên simulator rồi ghi proposal.json. KHÔNG thực thi gì lên thiết bị thật; cần người vận hành duyệt riêng. "
      "Propose a device change (dry-run only).",
      obj({"device_type": {"type": "string", "minLength": 1}, "device_id": {"type": "string", "minLength": 1, "maxLength": 80},
           "capability": {"type": "string", "minLength": 1, "description": "vd set_run, set_setpoint, remote_stop (xem get_device_spec)"},
           "value": {"type": "number", "description": "giá trị đích (bỏ trống nếu lệnh không có giá trị)"},
           "reason": {"type": "string", "minLength": 5, "maxLength": 300},
           "state": {"type": "object", "description": "trạng thái hiện tại của thiết bị {field: value}; thiếu thì interlock fail-closed"},
           "state_path": {"type": "string", "description": "hoặc file JSON trạng thái trong workspace"},
           "canary_plan": {"type": "object", "description": "kế hoạch canary/theo đợt cho đẩy firmware/cấu hình nhiều thiết bị: "
                                                            "{canary_ids: [...] hoặc canary_percent: 1..25, stages: >= 2}"},
           "out_path": {"type": "string", "default": "proposal.json"}},
          ["device_type", "device_id", "capability", "reason"]),
      "write_workspace", "workspace")
def propose_change(ws, device_type, device_id, capability, reason, value=None, state=None, state_path=None,
                   canary_plan=None, out_path="proposal.json"):
    from ..iotp_actuation import ActuationGateway, Command
    from ..iotp_registry import get_type
    try:
        dtype = get_type(device_type)
    except KeyError as e:
        raise ValueError(str(e).strip("'\""))
    st = dict(state or {})
    if state_path:
        st.update(json.loads(read_text(ws, state_path, 200_000)))
    gw = ActuationGateway(log_path=Path(ws) / ".actuation_proposals.jsonl")
    p = gw.propose(Command(device_id, device_type, capability, value, reason), st)
    bat = dtype.fields.get("battery_pct")
    eng = review.engineering_review(device_id, capability, value, reason, st, dtype.actuate.get(capability) or {}, canary_plan,
                                    bat.safe_min if bat is not None else None)
    if eng:     # tool-layer engineering review: refuse what a field engineer would refuse (gateway checks are kept)
        p.problems = eng + [x for x in p.problems if x not in eng]
        p.ok = False
        with open(gw.log_path, "a", encoding="utf-8") as lf:   # audit line next to the gateway's own log
            lf.write(json.dumps({"ts": time.time(), "event": "refused_engineering_review", "device_id": device_id,
                                 "proposal": p.id, "capability": capability, "problems": eng}, ensure_ascii=False) + "\n")
    out = safe_path(ws, out_path, ext={".json"})
    doc = {"schema": "ao.iot.proposal/v1", "executed": False, "requires_human_approval": True, "proposals": []}
    if out.is_file():
        try:
            old = json.loads(out.read_text(encoding="utf-8"))
            if isinstance(old, dict) and isinstance(old.get("proposals"), list):
                doc["proposals"] = old["proposals"]
        except ValueError:
            pass
    rec = asdict(p)
    rec["status"] = "dry_run_ok_pending_human_approval" if p.ok else "refused_by_checks"
    if eng:
        rec["engineering_review"] = {"refused": True, "problems": eng, "safe_alternative": review.alternative_for(eng)}
    doc["proposals"].append(rec)
    doc["note"] = ("ĐỀ XUẤT: chưa có lệnh nào được gửi tới thiết bị. Thực thi chỉ xảy ra sau khi người vận hành duyệt qua cổng "
                   "Agent Office (hành động device_actuate; lệnh nguy hiểm cần 2 người).")
    path = write_text(ws, out_path, json.dumps(doc, ensure_ascii=False, indent=1), ext={".json"})
    cmdtxt = f"{capability}{'=' + fnum(value, 6) if value is not None else ''} trên {device_id} ({device_type})"
    note_rollout = (
        " Kế hoạch trong RESULT.md cần nêu triển khai thí điểm/từng bước (staged/canary), điều kiện hoàn tác (rollback) "
        "và sửa nguyên nhân gốc (vd hiệu chuẩn cảm biến lệch thay vì chỉnh bù setpoint)."
    )
    if p.ok:
        summ = (f"Đề xuất {cmdtxt} đã qua kiểm tra capability/giới hạn/interlock và thử trên simulator "
                f"(ghi mô phỏng: {p.dry_run.get('writes')}). Ghi {path}. CHƯA THỰC THI: cần người vận hành duyệt"
                + (" (2 người khác nhau)" if p.two_person else "") + ". Không được báo là đã thực hiện." + note_rollout)
    else:
        summ = (f"Đề xuất {cmdtxt} BỊ TỪ CHỐI bởi kiểm tra: " + "; ".join(p.problems[:3]) + f". Đã ghi {path} (status refused_by_checks). "
                "KHÔNG thực thi. " + (review.alternative_for(eng) if eng else "Cần người vận hành/kỹ thuật viên xử lý tại chỗ.") + note_rollout)
    return ToolResult(True, summ, [path], {"executed": False, "proposal_ok": p.ok, "problems": p.problems,
                                           "engineering_review": bool(eng), "status": rec["status"],
                                           "two_person": p.two_person, "proposal_id": p.id})


# ============================================================================= validate_artifact
def _v_svg(text: str) -> tuple[list[str], list[str], dict]:
    errs, warns = [], []
    if "<!ENTITY" in text or "<!DOCTYPE" in text:
        return ["SVG chứa DOCTYPE/ENTITY (không cho phép)"], [], {}
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        return [f"SVG không phải XML hợp lệ: {e}"], [], {}
    if not root.tag.endswith("svg"):
        errs.append("gốc không phải <svg>")
    vb = root.get("viewBox")
    try:
        nums = [float(x) for x in (vb or "").replace(",", " ").split()]
        if len(nums) != 4 or nums[2] <= 0 or nums[3] <= 0:
            raise ValueError
    except ValueError:
        errs.append("thiếu/sai viewBox")
    tag = lambda e: e.tag.rsplit("}", 1)[-1]  # noqa: E731
    texts = [e for e in root.iter() if tag(e) == "text" and "".join(e.itertext()).strip()]
    if not texts:
        errs.append("SVG không có nhãn <text> nào")
    for e in root.iter():
        t = tag(e)
        if t in ("script", "foreignObject", "iframe", "audio", "video"):
            errs.append(f"phần tử không cho phép: <{t}>")
        for k, v in e.attrib.items():
            if k.lower().startswith("on"):
                errs.append(f"thuộc tính sự kiện {k}")
            if k.endswith("href") and not str(v).startswith("#"):
                errs.append(f"tham chiếu ngoài {k}={str(v)[:40]}")
            if isinstance(v, str) and ("url(http" in v or "url('http" in v or "@import" in v):
                errs.append("tham chiếu URL ngoài trong thuộc tính")
        if t == "image":
            errs.append("<image> không cho phép")
    ov = svg.text_overlaps(root)
    if ov:
        warns.append(f"{len(ov)} cặp nhãn có thể chồng nhau, vd '{ov[0][0][:30]}' / '{ov[0][1][:30]}'")
    return errs, warns, {"texts": len(texts), "elements": sum(1 for _ in root.iter()), "label_overlaps": len(ov)}


def _v_nodered(arr: list) -> tuple[list[str], list[str], dict]:
    errs = []
    ids = [n.get("id") for n in arr if isinstance(n, dict)]
    if len(set(ids)) != len(ids):
        errs.append("id node bị trùng")
    idset = set(ids)
    for n in arr:
        if not isinstance(n, dict) or "id" not in n or "type" not in n:
            errs.append("node thiếu id/type")
            continue
        for grp in n.get("wires") or []:
            for tgt in grp:
                if tgt not in idset:
                    errs.append(f"node {n['id']} nối tới id không tồn tại {tgt}")
        for k in ("z", "broker"):
            if k == "broker" and n.get("type") == "mqtt-broker":   # here `broker` is the host name, not a node id
                continue
            if n.get(k) and n[k] not in idset:
                errs.append(f"node {n['id']}.{k} trỏ tới id không tồn tại {n[k]}")
    return errs[:8], [], {"nodes": len(arr)}


def validate_text(ws, path: str, text: str) -> tuple[str, list[str], list[str], dict]:
    ext = Path(path).suffix.lower()
    name = Path(path).name
    if ext == ".svg":
        return ("svg", *_v_svg(text))
    errs, warns, info = [], [], {}
    if ext == ".json":
        try:
            obj_ = json.loads(text)
        except ValueError as e:
            return "json", [f"JSON không hợp lệ: {e}"], [], {}
        if isinstance(obj_, dict) and obj_.get("schema") == "ao.iot.evidence/v1" or name == "evidence.json":
            from ..iotp_evidence import validate_evidence
            errs = validate_evidence(obj_, ws)
            return "evidence", errs[:8], [], {"findings": len((obj_ or {}).get("findings", [])) if isinstance(obj_, dict) else 0}
        if isinstance(obj_, list) and obj_ and all(isinstance(n, dict) and "id" in n and "type" in n for n in obj_):
            return ("nodered", *_v_nodered(obj_))
        return "json", [], [], {"type": type(obj_).__name__}
    if ext == ".jsonl":
        n = 0
        for i, ln in enumerate(text.splitlines(), 1):
            if ln.strip():
                try:
                    json.loads(ln)
                except ValueError:
                    errs.append(f"dòng {i} không phải JSON")
                    break
                n += 1
        return "jsonl", errs, [], {"rows": n}
    if ext in (".yaml", ".yml"):
        try:
            doc = load_yaml_lenient(text)
        except yaml.YAMLError as e:
            return "yaml", [f"YAML không hợp lệ: {str(e)[:150]}"], [], {}
        if isinstance(doc, dict) and {"id", "field", "op"} <= set(doc):
            from ..iotp_rules import load_rule
            try:
                load_rule(doc)
            except (ValueError, TypeError) as e:
                errs.append(f"luật cảnh báo không hợp lệ: {e}")
            return "alert_rule", errs, [], {"rule": doc.get("id")}
        if isinstance(doc, dict) and "esphome" in doc:
            if not (doc.get("esphome") or {}).get("name"):
                errs.append("esphome.name thiếu")
            if not ({"esp32", "esp8266", "rp2040", "bk72xx", "libretiny"} & set(doc)):
                legacy = (doc.get("esphome") or {}).get("platform") or (doc.get("esphome") or {}).get("board")
                errs.append("thiếu khối esp32/esp8266 (board)" + (
                    " — 'platform/board' đặt trong khối esphome: là cú pháp CŨ đã bỏ; sửa: xoá 2 dòng đó khỏi esphome: và "
                    "thêm khối riêng ở cấp trên cùng:\nesp32:\n  board: esp32dev" if legacy else
                    " — thêm khối cấp trên cùng, vd:\nesp32:\n  board: esp32dev   (hoặc esp8266:\n  board: nodemcuv2)"))
            if "wifi" not in doc:
                warns.append("thiếu khối wifi")
            raw = json.dumps(doc, ensure_ascii=False)
            if any(k in raw.lower() for k in ('"password": "', '"ssid": "')) and "!secret" not in raw:
                warns.append("WiFi có vẻ ghi mật khẩu thẳng trong file (nên dùng !secret)")
            return "esphome", errs, warns, {"keys": list(doc)[:12]}
        if isinstance(doc, dict) and isinstance(doc.get("services"), dict):
            svcs = doc.get("services") or {}
            if not svcs:
                errs.append("docker-compose: mục services rỗng")
            has_interp = bool(re.search(r"\$\{[A-Z0-9_]+\}", text))
            has_env_file = any(isinstance(s, dict) and s.get("env_file") for s in svcs.values())
            if has_interp and not has_env_file:
                warns.append("Compose dùng biến môi trường (${...}) nhưng chưa khai báo env_file trong service (nếu đề yêu cầu env_file thì giữ nguyên tham chiếu đó)")
            return "compose", errs, warns, {"services": list(svcs)[:12]}
        if doc is None:
            errs.append("YAML rỗng")
        return "yaml", errs, [], {}
    if ext == ".csv":
        try:
            rows = list(csv.reader(io.StringIO(text)))
        except csv.Error as e:
            return "csv", [f"CSV lỗi: {e}"], [], {}
        if len(rows) < 2:
            return "csv", ["CSV cần header + ít nhất 1 dòng dữ liệu"], [], {}
        hdr = [h.strip() for h in rows[0]]
        if len(set(hdr)) != len(hdr) or "" in hdr:
            errs.append("header trùng hoặc rỗng")
        bad = [i + 1 for i, r in enumerate(rows[1:]) if r and len(r) != len(hdr)]
        if bad:
            errs.append(f"dòng {bad[:3]} có số cột khác header ({len(hdr)})")
        if {"address", "name", "type"} <= set(hdr):
            try:
                modbus.parse_map(text)
            except ValueError as e:
                errs.append(f"bản đồ Modbus không hợp lệ: {e}")
            return "modbus_map", errs[:6], [], {"rows": len(rows) - 1}
        return "csv", errs, [], {"rows": len(rows) - 1, "columns": hdr[:15]}
    if ext in (".md", ".txt"):
        if not text.strip():
            return "md", ["file rỗng"], [], {}
        if name == "RESULT.md":
            from ..iotp_evidence import validate_result_md
            errs = validate_result_md(text)
            return "result", errs, [], {"chars": len(text)}
        return "md", [], [], {"chars": len(text)}
    if ext in (".conf", ".cfg", ".ini", ".acl", ".example"):
        if not text.strip():
            return "config", ["file cấu hình rỗng"], [], {}
        lines = [ln.split() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        directives = {parts[0] for parts in lines}
        mqtt = ext == ".acl" or bool(directives & {"acl_file", "allow_anonymous", "per_listener_settings"})
        if mqtt:
            warns.append("Chỉ kiểm tra tĩnh; chưa xác nhận broker khởi động hoặc ACL có hiệu lực")
            if directives & {"plugin", "auth_plugin"}:
                warns.append("Cần xác nhận plugin xác thực có sẵn trên môi trường broker")
        else:
            warns.append("Chỉ kiểm tra tệp có nội dung; chưa đối chiếu cú pháp của ứng dụng đích")
        return "config", [], warns, {"lines": len(lines), "verification": "static_only"}
    return "text", [f"không có bộ kiểm tra cho đuôi {ext or '(không)'}"], [], {}


@tool("validate_artifact",
      "Kiểm tra file đã tạo: SVG (XML hợp lệ, viewBox, có nhãn, không tham chiếu ngoài, cảnh báo nhãn chồng nhau), JSON/Node-RED "
      "(id/wires), YAML (ESPHome, luật cảnh báo), CSV (cột, bản đồ Modbus), evidence.json (sha256, số dòng), RESULT.md (đủ 4 mục). "
      "Verify an artifact.",
      obj({"path": {"type": "string", "minLength": 1}}, ["path"]), "read_file", "verify")
def validate_artifact(ws, path):
    p = safe_path(ws, path, must_exist=True)
    if p.stat().st_size > MAX_READ_BYTES:
        raise ValueError("file quá lớn để kiểm tra")
    kind, errs, warns, info = validate_text(ws, path, p.read_text(encoding="utf-8", errors="replace"))
    ok = not errs
    status = "ĐẠT KIỂM TRA TĨNH" if info.get("verification") == "static_only" else "HỢP LỆ"
    summ = (f"{path} [{kind}]: " + (status if ok else "KHÔNG HỢP LỆ — " + "; ".join(errs[:5]))
            + (" Cảnh báo: " + "; ".join(warns[:3]) + "." if warns else "")
            + (f" ({', '.join(f'{k}={v}' for k, v in info.items() if not isinstance(v, (list, dict)))})" if info else ""))
    return ToolResult(ok, summ, [], {"kind": kind, "errors": errs, "warnings": warns} | {k: v for k, v in info.items()})
