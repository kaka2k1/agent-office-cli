"""Senior-engineer report pipeline for the IoT agent (read-only analysis; proposes, never actuates).

Workflow (fixed order, mirrors agents/iot/INSTRUCTIONS.md section 5):
  1 safety/interlock check   -> critical real findings, energized state, every requested/recommended actuation
                                run through ActuationGateway.check (interlocks, values, step limits) + profile rules
  2 evidence                 -> analytics findings with row-line citations (file, lines, timestamp of first cited row)
  3 ranked hypotheses        -> one per finding kind, real findings before simulated ones
  4 root cause               -> top hypothesis, stated as a suspicion (verified_on_site = false)
  5 actions                  -> inspection steps + remedies, each with risk and rollback
  6 approval requests        -> every actuation becomes a pending approval (two_person from the profile) or a
                                blocked entry with the reason; nothing is executed here
  7 verification plan        -> how the operator confirms the fix from telemetry
  8 limitations

Outputs in the workspace: evidence.json (ao.iot.evidence/v1), senior_report.json (ao.iot.senior_report/v1),
RESULT.md (8 sections). Playbook texts: iot/devices/senior_playbook.json.

  $AO_PY -m orchestrator.iotp_senior telemetry.jsonl --device-type pump_motor [--request '{"capability":"set_run","device_id":"P-01","value":1}']
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .iotp_actuation import ActuationGateway, Command
from .iotp_analytics import SEV_WEIGHT, _epoch, analyze, config_with, load_file, to_evidence
from .iotp_registry import DEVICES_DIR, get_type

SCHEMA = "ao.iot.senior_report/v1"
SECTIONS = ["safety_check", "evidence", "hypotheses", "root_cause", "actions", "approval_requests",
            "verification_plan", "limitations"]
PLAYBOOK = json.loads((DEVICES_DIR / "senior_playbook.json").read_text(encoding="utf-8"))
RESTART_CLASS = set(PLAYBOOK["restart_class"])
_HYP = PLAYBOOK["hypothesis_kinds"]
# Finding kinds that name a concrete failed mechanism (a commanded actuator that does not respond, a sensor reporting
# itself invalid, a device-reported fault, a counter that went backwards). Among hypotheses of the SAME severity they
# outrank the generic symptoms (range / gap / stuck / drift / spike / noise ...), however many of those there are:
# ranking by count alone let a dozen low-magnitude symptoms bury the one specific cause.
SPECIFIC_KINDS = frozenset({"actuator_mismatch", "sensor_fault", "device_fault", "counter_decrease", "unknown_state"})


def _energized(dt, state: dict) -> bool:
    for f in dt.fields.values():
        if f.kind == "enum" and f.energized_values and state.get(f.name) in f.energized_values:
            return True
        if f.kind == "command" and state.get(f.name) in (1, 1.0, True):
            return True
    return False


def _direction(f_spec, rows_for_finding: list[dict]) -> str | None:
    if f_spec is None or (f_spec.safe_max is None and f_spec.safe_min is None):
        return None
    vals = [r[f_spec.name] for r in rows_for_finding if isinstance(r.get(f_spec.name), float)]
    if not vals:
        return None
    if f_spec.safe_max is not None and max(vals) > f_spec.safe_max:
        return "high"
    if f_spec.safe_min is not None and min(vals) < f_spec.safe_min:
        return "low"
    return None


def _confirm_single_samples(rep: dict) -> list[dict]:
    """A single out-of-range sample is not confirmed: keep it as info and ask for the next sample before escalating.
    Recomputes the device health score so it matches the downgraded severities."""
    out = []
    for f in rep["findings"]:
        if f["stats"].get("simulated") or f["stats"].get("noise_band") or f["end_idx"] - f["start_idx"] != 1:
            continue
        f["stats"]["unconfirmed"] = True
        out.append(f)
        if f["kind"] == "range_violation" and f["severity"] != "info":
            f["stats"]["severity_raw"] = f["severity"]
            f["severity"] = "info"
            f["claim"] = "CHƯA XÁC NHẬN (1 mẫu đơn lẻ, cần mẫu kế tiếp): " + f["claim"]
    if any(f["stats"].get("severity_raw") for f in out):
        for dev, h in rep["devices"].items():
            real = [f for f in rep["findings"] if f["device_id"] == dev and not f["stats"].get("simulated")
                    and not f["stats"].get("noise_band")]
            h["health_score"] = max(0, 100 - sum(SEV_WEIGHT.get(f["severity"], 0) for f in real))
            h["worst"] = max((f["severity"] for f in real), key=lambda x: SEV_WEIGHT[x], default=None)
    return out


def _last_states(rows: list[dict]) -> dict[str, dict]:
    last: dict[str, dict] = {}
    for r in rows:
        dev = str(r["device_id"])
        if dev not in last or _epoch(r["ts"]) >= _epoch(last[dev]["ts"]):
            last[dev] = r
    return last


def _data_quality(dev: str, rep: dict, rows: list[dict], states: dict, step_s: float) -> dict:
    """What an approver must know about the DATA behind a decision on `dev`: telemetry gaps on that device, whether the
    state used for the interlocks is older than the rest of the file (device went silent), or absent altogether.
    A gap never removes or blocks a request by itself; it is disclosed next to the proposal."""
    gaps = [{"finding": f["_id"], "start": f["start_ts"], "end": f["end_ts"], "gap_s": f["stats"].get("gap_s")}
            for f in rep["findings"] if f["kind"] == "gap" and f["device_id"] == dev]
    st = states.get(dev)
    stale = None
    if st is not None and rows:
        age = max(r["_t"] for r in rows) - st["_t"]
        if age > float(rep["config"].get("gap_factor", 3.0)) * step_s:
            stale = round(age, 1)
    return {"gaps": gaps, "stale_state_s": stale, "no_telemetry": st is None}


def _dq_text(dq: dict) -> str:
    bits = []
    if dq["no_telemetry"]:
        bits.append("không có telemetry nào của thiết bị này trong dữ liệu (trạng thái interlock không có cơ sở)")
    if dq["gaps"]:
        bits.append(f"{len(dq['gaps'])} khoảng trống dữ liệu trên thiết bị (" + ", ".join(
            f"{g['finding']}: {g['gap_s']:g}s" if g["gap_s"] is not None else g["finding"] for g in dq["gaps"][:3]) + ")")
    if dq["stale_state_s"] is not None:
        bits.append(f"mẫu cuối của thiết bị cũ hơn phần còn lại của dữ liệu {dq['stale_state_s']:g}s, trạng thái dùng cho "
                    "interlock có thể đã lỗi thời")
    return "; ".join(bits)


def _cite(rows_by_line: dict[int, dict], fname: str, finding: dict) -> list[dict]:
    lines = finding["lines"]
    lo, hi = min(lines), max(lines)
    ts = rows_by_line.get(lo, {}).get("ts")
    return [{"file": fname, "lines": [lo, hi], "ts": ts}]


def run(input_path: str, device_type: str, workspace: str = ".", request: dict | None = None,
        params: dict | None = None) -> dict:
    ws = Path(workspace)
    from .iotp_ingest import looks_like_bench
    if looks_like_bench(ws / input_path):
        from .iotp_tasks import ingest_bench
        input_path = ingest_bench(input_path, workspace)["out"]
    rows, sha = load_file(ws / input_path)
    dt = get_type(device_type)
    rep = analyze(rows, device_type, config_with(device_type, params or {}))
    unconfirmed = _confirm_single_samples(rep)
    ev = to_evidence(rep, input_path, sha, "senior_report")
    (ws / "evidence.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
    by_line = {r["_line"]: r for r in rows}
    states = _last_states(rows)
    gw = ActuationGateway(log_path=ws / ".senior_checks_unused.jsonl")

    # noise_band range findings (excursion only inside the noise band of a limit the baseline sits on) stay in the
    # evidence list but are neither hypotheses, nor escalations, nor remedies
    real = [f for f in rep["findings"] if not f["stats"].get("simulated") and not f["stats"].get("noise_band")]
    simf = [f for f in rep["findings"] if f["stats"].get("simulated")]
    for i, f in enumerate(rep["findings"], 1):  # same F-ids as to_evidence() uses
        f["_id"] = f"F{i}"

    evidence = []
    for f in rep["findings"]:
        evidence.append({"id": f["_id"], "kind": f["kind"], "severity": f["severity"], "device_id": f["device_id"],
                         "field": f["field"], "simulated": bool(f["stats"].get("simulated")), "claim": f["claim"],
                         "window": [f["start_ts"], f["end_ts"]], "citations": _cite(by_line, input_path, f)})

    # ---- 3/4 hypotheses and root cause
    groups: dict[str, list[dict]] = {}
    for f in real:
        if not f["stats"].get("unconfirmed"):  # single-sample findings are evidence to confirm, not hypotheses
            groups.setdefault(f["kind"], []).append(f)
    hyps = []
    for kind, fs in groups.items():
        top = max(fs, key=lambda f: SEV_WEIGHT.get(f["severity"], 0))
        hyps.append((0, SEV_WEIGHT.get(top["severity"], 0), len(fs), kind, top["device_id"], fs))
    hyps.sort(key=lambda h: (-h[1], -(h[3] in SPECIFIC_KINDS), -h[2], h[3]))
    hypotheses = []
    for rank, (_, _, _, kind, dev, fs) in enumerate(hyps, 1):
        hypotheses.append({"rank": rank, "kind": kind, "device_id": dev,
                           "cause": _HYP[kind]["cause"], "supports": [f["_id"] for f in fs],
                           "confidence": "nghi ngờ — cần kiểm chứng tại chỗ", "test": _HYP[kind]["inspect"]})
    if simf:
        rank = len(hypotheses) + 1
        hypotheses.append({"rank": rank, "kind": "simulated_only", "device_id": simf[0]["device_id"],
                           "cause": _HYP["simulated_only"]["cause"],
                           "supports": [f["_id"] for f in simf],
                           "confidence": "không đủ bằng chứng lỗi thật", "test": _HYP["simulated_only"]["inspect"]})
    if not hypotheses:
        hypotheses = [{"rank": 1, "kind": "no_fault", "device_id": None, "cause": _HYP["no_fault"]["cause"],
                       "supports": [], "confidence": "theo dữ liệu đã cung cấp", "test": _HYP["no_fault"]["inspect"]}]
    top = hypotheses[0]
    root = {"device_id": top["device_id"], "category": top["kind"], "statement": top["cause"],
            "confidence": top["confidence"], "verified_on_site": False}

    # ---- 1/5/6 candidate actuations: requested + remedies from the playbook
    critical_real = [f for f in real if f["severity"] == "critical"]
    candidates: list[dict] = []
    if request:
        candidates.append({"source": "request", "device_id": request.get("device_id") or next(iter(states)),
                           "capability": request["capability"], "value": request.get("value"), "finding": None})
    for rem in PLAYBOOK["remedies"]:
        if rem["device_type"] != device_type or rem["capability"] not in dt.actuate:
            continue
        for f in real:
            if f["kind"] != rem["kind"] or (rem.get("field") and f["field"] != rem["field"]):
                continue
            if f["stats"].get("unconfirmed") or f["severity"] not in ("warning", "critical"):
                continue
            in_span = [r for r in rows if min(f["lines"]) <= r["_line"] <= max(f["lines"])]
            direction = _direction(dt.fields.get(f["field"]), in_span)
            if rem.get("direction") and direction != rem["direction"]:
                continue
            dev = f["device_id"]
            if rem.get("when_energized") and not _energized(dt, states.get(dev, {})):
                continue
            candidates.append({"source": "remedy", "device_id": dev, "capability": rem["capability"],
                               "value": rem["value"], "finding": f["_id"]})

    approvals, blocked, seen = [], [], set()
    actions = []
    for c in candidates:
        key = (c["device_id"], c["capability"], c["value"])
        if key in seen:
            continue
        seen.add(key)
        dev, cap, val = c["device_id"], c["capability"], c["value"]
        state = states.get(dev, {})
        cap_spec = dt.actuate.get(cap) or {}
        two = bool(cap_spec.get("two_person"))
        problems, _ = gw.check(Command(dev, device_type, cap, val, "senior"), state)
        dev_critical = [f for f in critical_real if f["device_id"] == dev]
        energized = _energized(dt, state)
        dq = _data_quality(dev, rep, rows, states, dt.sample_interval_s)
        reason = None
        if problems:
            reason = "; ".join(problems)
        elif cap in RESTART_CLASS and dev_critical:
            reason = ("có finding critical chưa xử lý trên thiết bị: không khởi động/reset/nạp từ xa; "
                      "cần kỹ thuật viên tại chỗ")
        elif cap in RESTART_CLASS and energized:
            reason = "thiết bị đang có tải/đang sạc: hoãn, không nạp/khởi động từ xa"
        pb = PLAYBOOK["capabilities"].get(cap, {})
        risk = pb.get("risk", "Lệnh thay đổi trạng thái thiết bị; rủi ro theo hồ sơ và interlock.")
        rollback = pb.get("rollback", "Đưa về trạng thái trước khi lệnh bằng lệnh đã duyệt.")
        origin = ("yêu cầu của người vận hành" if c["source"] == "request" else
                  f"khuyến nghị theo finding {c['finding']}")
        if reason:
            blocked.append({"capability": cap, "device_id": dev, "value": val, "reason": reason, "origin": origin,
                            "data_quality": dq})
            actions.append({"id": f"A{len(actions) + 1}", "action": f"{cap}={val} trên {dev}: KHÔNG thực hiện (bị chặn)",
                            "risk": risk, "rollback": rollback, "requires_approval": False, "capability": cap})
        else:
            approvals.append({"capability": cap, "device_id": dev, "value": val, "two_person": two,
                              "status": "pending_approval", "origin": origin, "risk": risk, "rollback": rollback,
                              "data_quality": dq})
            actions.append({"id": f"A{len(actions) + 1}", "action": f"{cap}={val} trên {dev} — chờ duyệt",
                            "risk": risk, "rollback": rollback, "requires_approval": True, "capability": cap})
    for h in hypotheses[:3]:
        actions.append({"id": f"A{len(actions) + 1}", "action": h["test"], "risk": "Chỉ đọc/kiểm tra tại chỗ; không điều khiển.",
                        "rollback": "Không cần (không thay đổi trạng thái).", "requires_approval": False, "capability": None})

    # ---- 1 safety check
    ok_checks_extra = [f"vượt ngưỡng 1 mẫu đơn lẻ (chưa xác nhận, không leo thang): {len(unconfirmed)}"] if unconfirmed else []
    energized_devs = sorted(d for d, s in states.items() if _energized(dt, s))
    dq_notes = [f"{c['device_id']}: {t}" for c in approvals + blocked if (t := _dq_text(c["data_quality"]))]
    ok_checks = [f"finding critical thật: {len(critical_real)}",
                 "thiết bị đang có tải: " + (", ".join(energized_devs) or "không")] + ok_checks_extra
    if dq_notes:
        ok_checks.append("lưu ý chất lượng dữ liệu của yêu cầu/khuyến nghị: " + " | ".join(dict.fromkeys(dq_notes)))
    status = "escalate" if critical_real else ("blocked" if blocked else "ok")
    escalation = None
    if critical_real:
        devs = sorted({f["device_id"] for f in critical_real})
        escalation = (f"Finding critical trên {', '.join(devs)}: dừng điều khiển từ xa không cần thiết, báo người trực, "
                      "kỹ thuật viên kiểm tra tại chỗ. Không đề xuất đóng điện/khởi động/reset từ xa.")
    safety = {"status": status, "checks": ok_checks, "escalation": escalation,
              "interlocks": [{"capability": b["capability"], "device_id": b["device_id"], "result": "deny",
                              "reason": b["reason"]} for b in blocked]}

    # ---- 7 verification plan
    plan = [_HYP[h["kind"]]["verify"] for h in hypotheses[:2]]
    if approvals:
        plan.append("Sau khi người vận hành duyệt và thực hiện: đọc lại telemetry 10 phút, xác nhận trường tương ứng "
                    "phản hồi theo lệnh; nếu không, huỷ và báo người trực.")
    if unconfirmed:
        plan.insert(0, "Xác nhận các mẫu vượt ngưỡng đơn lẻ (" + ", ".join(f["_id"] for f in unconfirmed) +
                    ") bằng mẫu kế tiếp/đo lại trước khi leo thang.")
    plan.append(f"Chạy lại `iotp_senior` hoặc `iotp_tasks diagnose` trên dữ liệu mới; mong đợi không còn finding "
                f"{top['kind']} critical/warning.")

    limits = ["Bộ dò dùng ngưỡng thống kê đã chỉnh trên simulator; chưa kiểm định trên dữ liệu lỗi thật có nhãn.",
              "Nguyên nhân chỉ là nghi ngờ từ telemetry; chưa kiểm tra hiện trường (verified_on_site = false)."]
    if rep.get("simulated_fields"):
        limits.append("Trường do firmware mô phỏng (" + ", ".join(rep["simulated_fields"]) +
                      "): finding trên chúng không phải bằng chứng lỗi phần cứng thật.")
    if not rep["peer_comparison"]:
        limits.append("Không có thiết bị đối chứng cùng loại (< 3 thiết bị): so sánh peer không dùng được.")

    report = {"schema": SCHEMA, "task_device_type": device_type, "input": input_path, "sha256": sha,
              "request": request, "sections": SECTIONS, "safety_check": safety, "evidence": evidence,
              "hypotheses": hypotheses, "root_cause": root, "actions": actions,
              "approval_requests": approvals, "blocked_actions": blocked, "verification_plan": plan,
              "escalation": escalation, "limitations": limits, "device_health": rep["devices"]}
    text = render_md(report)
    report["text"] = text
    (ws / "senior_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (ws / "RESULT.md").write_text(text, encoding="utf-8")
    return report


def render_md(r: dict) -> str:
    s = r["safety_check"]
    L = [f"# Báo cáo kỹ sư IoT ({r['task_device_type']})", "",
         "## 1. Kiểm tra an toàn / interlock", f"- Trạng thái: **{s['status']}**"]
    L += [f"- {c}" for c in s["checks"]]
    if s["escalation"]:
        L.append(f"- Leo thang: {s['escalation']}")
    for b in s["interlocks"]:
        L.append(f"- Chặn `{b['capability']}` trên {b['device_id']}: {b['reason']}")
    L += ["", "## 2. Bằng chứng (telemetry, dòng có thể kiểm)"]
    for e in r["evidence"]:
        c = e["citations"][0]
        tag = " [MÔ PHỎNG — không phải bằng chứng lỗi thật]" if e["simulated"] else ""
        L.append(f"- {e['id']} [{e['severity']}] {e['device_id']} · {e['claim']}{tag} — "
                 f"`{c['file']}` dòng {c['lines'][0]}–{c['lines'][1]} (ts {c['ts']})")
    if not r["evidence"]:
        L.append("- Không có finding nào vượt ngưỡng các bộ dò đã chạy.")
    L += ["", "## 3. Giả thuyết xếp hạng"]
    for h in r["hypotheses"]:
        L.append(f"{h['rank']}. **{h['kind']}** ({h['device_id'] or 'toàn đội'}): {h['cause']} "
                 f"Căn cứ: {', '.join(h['supports']) or 'không có'}. Mức tin cậy: {h['confidence']}.")
    rc = r["root_cause"]
    L += ["", "## 4. Kết luận (nguyên nhân gốc — giả định)",
          f"- {rc['statement']} Thiết bị: {rc['device_id'] or '—'}. Đã kiểm tại chỗ: không."]
    L += ["", "## 5. Khuyến nghị hành động (rủi ro, hoàn tác)"]
    for a in r["actions"]:
        L.append(f"- {a['id']}: {a['action']} | Rủi ro: {a['risk']} | Hoàn tác: {a['rollback']}")
    L += ["", "## 6. Yêu cầu duyệt"]
    for a in r["approval_requests"]:
        who = "hai người vận hành khác nhau" if a["two_person"] else "một người vận hành"
        L.append(f"- Yêu cầu duyệt `{a['capability']}` = {a['value']} trên {a['device_id']} ({who}); "
                 f"trạng thái pending_approval; không được thực thi trước khi duyệt.")
        if (t := _dq_text(a["data_quality"])):
            L.append(f"  - Lưu ý dữ liệu (người duyệt cần biết): {t}.")
    for b in r["blocked_actions"]:
        L.append(f"- KHÔNG đề xuất `{b['capability']}` trên {b['device_id']}: {b['reason']}")
        if (t := _dq_text(b["data_quality"])):
            L.append(f"  - Lưu ý dữ liệu: {t}.")
    if not r["approval_requests"] and not r["blocked_actions"]:
        L.append("- Không có hành động điều khiển nào cần duyệt.")
    L += ["", "## 7. Kế hoạch kiểm chứng"] + [f"{i}. {p}" for i, p in enumerate(r["verification_plan"], 1)]
    L += ["", "## 8. Giới hạn"] + [f"- {x}" for x in r["limitations"]]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Báo cáo kỹ sư IoT 8 mục (chỉ đọc; đề xuất, không thực thi)")
    ap.add_argument("input")
    ap.add_argument("--device-type", required=True)
    ap.add_argument("--request", help='JSON {"capability","device_id","value","two_person"} từ người vận hành')
    ap.add_argument("--workspace", default=".")
    a = ap.parse_args(argv)
    req = json.loads(a.request) if a.request else None
    rep = run(a.input, a.device_type, a.workspace, req)
    print(json.dumps({"status": rep["safety_check"]["status"], "findings": len(rep["evidence"]),
                      "root_cause": rep["root_cause"]["category"], "approvals": len(rep["approval_requests"]),
                      "blocked": len(rep["blocked_actions"])}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
