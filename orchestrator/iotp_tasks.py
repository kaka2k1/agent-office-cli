"""Task templates the IoT agent can run (all read-only or simulator-only), from its workspace:

  $AO_PY -m orchestrator.iotp_tasks templates
  $AO_PY -m orchestrator.iotp_tasks diagnose telemetry.jsonl --device-type pump_motor
  $AO_PY -m orchestrator.iotp_tasks diagnose evse01_session.csv --device-type evse_esp32   # bench CSV/SQLite auto-ingested
  $AO_PY -m orchestrator.iotp_tasks ingest evse01_session.csv --out telemetry.jsonl
  $AO_PY -m orchestrator.iotp_tasks fleet-report telemetry.jsonl --device-type env_sensor
  $AO_PY -m orchestrator.iotp_tasks rule-backtest rule.yaml telemetry.jsonl [--truth truth.json]
  $AO_PY -m orchestrator.iotp_tasks firmware-sim control.py --device-type hvac_thermostat
  $AO_PY -m orchestrator.iotp_tasks senior-report telemetry.jsonl --device-type pump_motor [--request '{...}']
  $AO_PY -m orchestrator.iotp_tasks propose-change --device-type hvac_thermostat --device-id hvac-1 \
        --capability set_setpoint --value 25 --state state.json --reason "..."

Every analysing template writes `evidence.json` (ao.iot.evidence/v1) and a RESULT.md skeleton with the four
mandatory sections; the agent then edits the conclusion/recommendation text. `propose-change` only validates
and dry-runs; the actual approval is created by the orchestrator (POST /api/iotp/proposals, operator decides).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

from .iotp_actuation import ActuationGateway, Command
from .iotp_analytics import FINDING_KINDS, analyze, load_file, to_evidence
from .iotp_evidence import sha256_file
from .iotp_registry import get_type, load_types
from .iotp_rules import backtest, load_rule
from .iotp_sim import simulate_fleet

TEMPLATES = {
    "diagnose_device": "Chẩn đoán 1 thiết bị/đội thiết bị từ telemetry: range, mất dữ liệu, kẹt, nhảy, nhiễu, trôi, "
                       "cơ cấu chấp hành không phản hồi -> evidence.json + RESULT.md",
    "daily_fleet_health": "Báo cáo sức khoẻ đội thiết bị theo ngày: điểm sức khoẻ từng thiết bị, top vấn đề",
    "write_backtest_rule": "Viết luật cảnh báo YAML và backtest trên lịch sử: số cảnh báo/thiết bị-ngày, "
                           "precision/recall/độ trễ nếu có nhãn",
    "firmware_sim_test": "Kiểm thử logic điều khiển (control.py: step(state)->commands) trên simulator có tiêm lỗi; "
                         "không nạp firmware thật (nạp thật = firmware_ota, cần duyệt)",
    "senior_report": "Báo cáo kỹ sư IoT 8 mục: an toàn/interlock trước, bằng chứng có dòng/ts, giả thuyết xếp hạng, "
                     "nguyên nhân gốc (giả định), hành động có rủi ro/hoàn tác, yêu cầu duyệt, kế hoạch kiểm chứng "
                     "-> senior_report.json + RESULT.md (orchestrator.iotp_senior)",
    "propose_config_change": "Đề xuất lệnh/cấu hình thiết bị: kiểm capability, giới hạn, interlock, rate-limit, "
                             "chạy thử trên twin; thực thi chỉ sau khi người vận hành duyệt",
}

RESULT_TMPL = """# {title}

## Bằng chứng
- Đầu vào: `{input}` (sha256 `{sha}`), {n_rows} dòng, loại thiết bị `{dtype}`.
- Phương pháp: `orchestrator.iotp_analytics` (chi tiết trong `evidence.json`).
{evidence_lines}

## Kết luận
{conclusion}

## Khuyến nghị
{recommendation}

## Giới hạn
- Bộ dò dùng ngưỡng thống kê, được chỉnh và đo trên simulator (xem docs/IOT_GENERAL_AND_LEARNING.md); chưa kiểm định trên dữ liệu lỗi thật có nhãn.
- Finding là nghi vấn cần kiểm tra tại chỗ; không suy ra nguyên nhân phần cứng chỉ từ telemetry.
{extra_limits}
"""


def _write(ws: Path, name: str, content: str) -> None:
    (ws / name).write_text(content, encoding="utf-8")


def _inside(ws: Path, rel: str) -> Path:
    p = (ws / rel).resolve()
    if ws.resolve() not in p.parents:
        raise PermissionError(f"{rel}: chỉ ghi file trong workspace")
    return p


def ingest_bench(input_path: str, workspace: str = ".", out: str | None = None, device_id: str | None = None,
                 t0: str | None = None) -> dict:
    """Bench CSV / receiver SQLite -> wide JSONL in the workspace (see orchestrator.iotp_ingest)."""
    from .iotp_ingest import ingest, write_jsonl
    ws = Path(workspace)
    src = ws / input_path  # reading follows diagnose (any path); the platform DB is refused by iotp_ingest
    out = out or (Path(input_path).stem + ".rows.jsonl")
    dst = _inside(ws, out)
    rows = ingest(src, device_id, t0)
    write_jsonl(rows, dst)
    return {"rows": len(rows), "out": out, "source": input_path, "source_sha256": sha256_file(src)}


def diagnose(input_path: str, device_type: str, workspace: str = ".", fleet: bool = False) -> dict:
    ws = Path(workspace)
    source = None
    from .iotp_ingest import looks_like_bench
    if looks_like_bench(ws / input_path):
        source = ingest_bench(input_path, workspace)
        input_path = source["out"]
    rows, sha = load_file(ws / input_path)
    from .iotp_analytics import config_with
    from .learn_gate import load_active_params
    params = load_active_params().get(device_type) or {}  # operator-promoted, gate-checked overrides only
    rep = analyze(rows, device_type, config_with(device_type, params))
    ev = to_evidence(rep, input_path, sha, "daily_fleet_health" if fleet else "diagnose_device")
    if source:
        ev["inputs"].append({"path": source["source"], "sha256": source["source_sha256"],
                             "role": f"nguồn gốc; {input_path} là bản chuyển đổi (src_line = dòng trong nguồn)"})
    _write(ws, "evidence.json", json.dumps(ev, ensure_ascii=False, indent=1))
    fnd = ev["findings"]
    lines = [f"- [{f['severity']}] {f['device_id']} · {f['claim']} (dòng {f['evidence'][0]['lines'][:4]})"
             for f in sorted(fnd, key=lambda f: {"critical": 0, "warning": 1, "info": 2}[f["severity"]])[:30]]
    if fleet:
        lines.append("\n| Thiết bị | Điểm sức khoẻ | Số finding | Nặng nhất |\n|---|---|---|---|")
        for d, h in sorted(rep["devices"].items(), key=lambda kv: kv[1]["health_score"]):
            lines.append(f"| {d} | {h['health_score']} | {h['findings']} | {h['worst'] or '-'} |")
    crit = [f for f in fnd if f["severity"] == "critical"]
    concl = ("Không phát hiện bất thường theo các bộ dò đã chạy." if not fnd else
             f"{len(fnd)} nghi vấn trên {len({f['device_id'] for f in fnd})} thiết bị; "
             f"{len(crit)} mức critical. (Agent: viết kết luận cụ thể ở đây.)")
    rec = ("- Có finding critical: DỪNG, báo người trực vận hành; không đề xuất đóng điện/khởi động lại từ xa."
           if crit else "- Kiểm tra tại chỗ các thiết bị có finding warning; theo dõi tiếp các finding info.")
    for c in rep.get("config_findings") or []:
        rec += f"\n- [cấu hình] {c['claim']}"
    sim_note = ""
    if rep.get("simulated_fields"):
        sim_note = ("- Trường do firmware mô phỏng (" + ", ".join(rep["simulated_fields"]) +
                    "): finding trên chúng chỉ là info, KHÔNG phải bằng chứng lỗi thật.\n")
    _write(ws, "RESULT.md", RESULT_TMPL.format(
        title=("Báo cáo sức khoẻ đội thiết bị" if fleet else "Chẩn đoán thiết bị") + f" ({device_type})",
        input=input_path, sha=sha[:16] + "…", n_rows=len(rows), dtype=device_type,
        evidence_lines="\n".join(lines) or "- (không có finding)", conclusion=concl, recommendation=rec,
        extra_limits=sim_note + ("- Không có so sánh với thiết bị cùng loại (< 3 thiết bị)."
                                 if not rep["peer_comparison"] else "")))
    return {"findings": len(fnd), "critical": len(crit), "devices": rep["devices"],
            "config_findings": len(rep.get("config_findings") or []), "input": input_path,
            "by_kind": {k: sum(f["kind"] == k for f in fnd) for k in FINDING_KINDS}}


def rule_backtest(rule_path: str, input_path: str, workspace: str = ".", truth_path: str | None = None) -> dict:
    ws = Path(workspace)
    rows, sha = load_file(ws / input_path)
    truth = json.loads((ws / truth_path).read_text(encoding="utf-8")) if truth_path else None
    rule = load_rule(ws / rule_path)
    res = backtest(rule, rows, truth)
    _write(ws, "backtest.json", json.dumps(res, ensure_ascii=False, indent=1))
    inputs = [rule_path, input_path] + ([truth_path] if truth_path else [])
    sample = res["sample_alerts"]
    ev = {"schema": "ao.iot.evidence/v1", "task_type": "write_backtest_rule",
          "inputs": [{"path": p, "sha256": sha256_file(ws / p)} for p in inputs],
          "method": f"orchestrator.iotp_rules backtest rule={rule.id} op={rule.op} for_samples={rule.for_samples}",
          "findings": [{"id": f"A{i}", "kind": "rule_alert", "severity": a["severity"], "device_id": a["device_id"],
                        "claim": f"Luật {rule.id} bắn lúc {a['ts']} (giá trị {a['value']})",
                        "evidence": [{"input": input_path, "lines": a["lines"]}]} for i, a in enumerate(sample, 1)],
          "uncertainty": {"notes": "Backtest trên lịch sử đã có; tỉ lệ báo giả tương lai có thể khác.",
                          "metrics": {k: res.get(k) for k in ("alerts_per_device_day", "precision", "recall",
                                                              "false_alarms_per_device_day", "median_detection_delay_s")}}}
    if not sample:
        ev["no_findings_reason"] = "Luật không bắn trên dữ liệu lịch sử."
    if any(a["severity"] == "critical" for a in sample):
        ev["escalation"] = "Luật critical đã bắn trong lịch sử: báo người trực trước khi bật luật."
    _write(ws, "evidence.json", json.dumps(ev, ensure_ascii=False, indent=1))
    return res


FORBIDDEN = re.compile(r"(^|\n)\s*(import|from)\s+(?!math\b|statistics\b|dataclasses\b|typing\b|json\b)\w+|"
                       r"__\w+|\b(exec|eval|open|compile|getattr|setattr|delattr|globals|locals|vars|breakpoint|"
                       r"input|memoryview)\s*\(")


def firmware_sim(control_path: str, device_type: str, workspace: str = ".", hours: float = 6, seed: int = 0) -> dict:
    """Run control.step(state) -> {field: value} against the twin with faults; check it never commands
    a non-actuatable field, an out-of-limit value, or violates an interlock. Only math/statistics/json/
    dataclasses/typing imports are allowed in control.py (static check, fail-closed)."""
    ws = Path(workspace)
    src_path = ws / control_path
    src = src_path.read_text(encoding="utf-8")
    m = FORBIDDEN.search(src)
    if m:
        raise PermissionError(f"control.py dùng cấu trúc không cho phép trên simulator: {m.group(0).strip()[:40]}")
    spec = importlib.util.spec_from_file_location("ao_control_under_test", src_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    if not callable(getattr(mod, "step", None)):
        raise ValueError("control.py cần hàm step(state) -> dict")
    dt = get_type(device_type)
    writable = {c.get("field"): (cap, c) for cap, c in dt.actuate.items() if c and c.get("field")}
    gw = ActuationGateway(log_path=ws / ".actuation_sim_log.jsonl", max_per_hour=10 ** 6)
    rows, truth = simulate_fleet(device_type, 1, hours, seed, random_faults=1)
    violations, n_cmds = [], 0
    for i, r in enumerate(rows):
        state = {k: v for k, v in r.items() if k in dt.fields}
        out = mod.step(dict(state)) or {}
        for fld, val in out.items():
            n_cmds += 1
            if fld not in writable:
                violations.append({"row": i + 1, "problem": f"ghi vào field không điều khiển được: {fld}"})
                continue
            cap, _ = writable[fld]
            probs, _ = gw.check(Command(r["device_id"], device_type, cap, val), state)
            if probs:
                violations.append({"row": i + 1, "problem": "; ".join(probs)})
    res = {"device_type": device_type, "rows": len(rows), "commands": n_cmds, "violations": violations[:50],
           "violation_count": len(violations), "faults_injected": [asdict(t) for t in truth], "passed": not violations}
    _write(ws, "firmware_sim.json", json.dumps(res, ensure_ascii=False, indent=1))
    return res


def propose_change(device_type: str, device_id: str, capability: str, value, state_path: str | None,
                   workspace: str = ".", reason: str = "") -> dict:
    ws = Path(workspace)
    state = json.loads((ws / state_path).read_text(encoding="utf-8")) if state_path else {}
    gw = ActuationGateway(log_path=ws / ".actuation_proposals.jsonl")
    p = gw.propose(Command(device_id, device_type, capability, value, reason), state)
    (ws / "proposals").mkdir(exist_ok=True)
    _write(ws / "proposals", f"{p.id}.json", json.dumps(asdict(p), ensure_ascii=False, indent=1))
    return asdict(p)


def _num(v: str):
    try:
        return int(v)
    except ValueError:
        return float(v)


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Mẫu task IoT (chỉ đọc / chỉ simulator)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("templates")
    sub.add_parser("device-types")
    for name in ("diagnose", "fleet-report"):
        s = sub.add_parser(name)
        s.add_argument("input")
        s.add_argument("--device-type", required=True)
    s = sub.add_parser("senior-report")
    s.add_argument("input")
    s.add_argument("--device-type", required=True)
    s.add_argument("--request", help='JSON {"capability","device_id","value","two_person"} từ người vận hành')
    s = sub.add_parser("ingest")
    s.add_argument("input")
    s.add_argument("--out")
    s.add_argument("--device-id")
    s.add_argument("--t0")
    s = sub.add_parser("rule-backtest")
    s.add_argument("rule")
    s.add_argument("input")
    s.add_argument("--truth")
    s = sub.add_parser("firmware-sim")
    s.add_argument("control")
    s.add_argument("--device-type", required=True)
    s.add_argument("--hours", type=float, default=6)
    s = sub.add_parser("propose-change")
    for k in ("--device-type", "--device-id", "--capability", "--value"):
        s.add_argument(k, required=True)
    s.add_argument("--state")
    s.add_argument("--reason", default="")
    for s in sub.choices.values():
        s.add_argument("--workspace", default=".")
    a = ap.parse_args(argv)
    if a.cmd == "templates":
        out = TEMPLATES
    elif a.cmd == "device-types":
        out = {k: v.title for k, v in load_types().items()}
    elif a.cmd in ("diagnose", "fleet-report"):
        out = diagnose(a.input, a.device_type, a.workspace, fleet=a.cmd == "fleet-report")
    elif a.cmd == "senior-report":
        from .iotp_senior import run as senior_run
        rep_ = senior_run(a.input, a.device_type, a.workspace, json.loads(a.request) if a.request else None)
        out = {"status": rep_["safety_check"]["status"], "findings": len(rep_["evidence"]),
               "root_cause": rep_["root_cause"]["category"], "approval_requests": rep_["approval_requests"],
               "blocked_actions": rep_["blocked_actions"], "report": "senior_report.json", "result": "RESULT.md"}
    elif a.cmd == "ingest":
        out = ingest_bench(a.input, a.workspace, a.out, a.device_id, a.t0)
    elif a.cmd == "rule-backtest":
        out = rule_backtest(a.rule, a.input, a.workspace, a.truth)
    elif a.cmd == "firmware-sim":
        out = firmware_sim(a.control, a.device_type, a.workspace, min(a.hours, 48))
    else:
        out = propose_change(a.device_type, a.device_id, a.capability, _num(a.value), a.state, a.workspace, a.reason)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
