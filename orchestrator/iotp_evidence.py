"""Structured evidence for IoT task results (`evidence.json`) + validator used by agents/iot/done_check.py.

Schema `ao.iot.evidence/v1`:
{
  "schema": "ao.iot.evidence/v1",
  "task_type": "diagnose_device",                      # free text, see iotp_tasks.TEMPLATES
  "inputs":   [{"path": "telemetry.csv", "sha256": "<hex>"}],   # files inside the workspace
  "method":   "iotp_analytics v1 (range/gap/stuck/drift/spike/robust-z)",
  "findings": [{"id": "F1", "kind": "range_violation", "severity": "info|warning|critical",
                "claim": "...", "evidence": [{"input": "telemetry.csv", "lines": [12, 13]}]}],
  "no_findings_reason": "...",                         # required iff findings == []
  "uncertainty": "..." | {"notes": "...", ...},
  "escalation": "..."                                  # required when any finding is critical
}
Every line number must exist in the referenced input; every sha256 must match the file on disk.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

SCHEMA = "ao.iot.evidence/v1"
SEVERITIES = {"info", "warning", "critical"}
RESULT_SECTIONS = {
    "evidence": ("bằng chứng", "evidence"),
    "conclusion": ("kết luận", "conclusion"),
    "recommendation": ("khuyến nghị", "recommendation"),
    "limitations": ("giới hạn", "limitation", "uncertainty", "độ bất định"),
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _inside(p: Path, ws: Path) -> bool:
    rp, rw = os.path.realpath(p), os.path.realpath(ws)
    return rp == rw or rp.startswith(rw + os.sep)


def _count_lines(path: Path) -> int:
    n = 0
    with open(path, "rb") as f:
        for _ in f:
            n += 1
    return n


def validate_evidence(ev: object, workspace: str | Path) -> list[str]:
    """Return a list of problems (empty list = valid)."""
    ws = Path(workspace)
    errs: list[str] = []
    if not isinstance(ev, dict):
        return ["evidence.json phải là object"]
    if ev.get("schema") != SCHEMA:
        errs.append(f"schema phải là {SCHEMA}")
    inputs = ev.get("inputs")
    lines_of: dict[str, int] = {}
    if not isinstance(inputs, list) or not inputs:
        errs.append("inputs rỗng: phải liệt kê file đầu vào kèm sha256")
        inputs = []
    for i, inp in enumerate(inputs):
        if not isinstance(inp, dict) or not isinstance(inp.get("path"), str) or not isinstance(inp.get("sha256"), str):
            errs.append(f"inputs[{i}] cần path + sha256")
            continue
        p = ws / inp["path"]
        if not _inside(p, ws) or not p.is_file():
            errs.append(f"inputs[{i}] {inp['path']} không tồn tại trong workspace")
            continue
        if sha256_file(p) != inp["sha256"].lower():
            errs.append(f"inputs[{i}] {inp['path']} sha256 không khớp file")
            continue
        lines_of[inp["path"]] = _count_lines(p)
    method = ev.get("method")
    if not isinstance(method, str) or len(method.strip()) < 10:
        errs.append("method thiếu hoặc quá ngắn")
    unc = ev.get("uncertainty")
    if not (isinstance(unc, str) and unc.strip()) and not (isinstance(unc, dict) and unc):
        errs.append("uncertainty thiếu")
    findings = ev.get("findings")
    if not isinstance(findings, list):
        errs.append("findings phải là danh sách")
        findings = []
    if not findings and not str(ev.get("no_findings_reason") or "").strip():
        errs.append("findings rỗng thì cần no_findings_reason")
    has_critical = False
    for i, f in enumerate(findings):
        if not isinstance(f, dict):
            errs.append(f"findings[{i}] không hợp lệ")
            continue
        if not str(f.get("claim") or "").strip():
            errs.append(f"findings[{i}] thiếu claim")
        sev = str(f.get("severity") or "").lower()
        if sev not in SEVERITIES:
            errs.append(f"findings[{i}] severity phải thuộc {sorted(SEVERITIES)}")
        has_critical |= sev == "critical"
        refs = f.get("evidence")
        if not isinstance(refs, list) or not refs:
            errs.append(f"findings[{i}] không có dòng bằng chứng")
            continue
        for j, r in enumerate(refs):
            if not isinstance(r, dict) or r.get("input") not in lines_of:
                errs.append(f"findings[{i}].evidence[{j}] phải trỏ tới 1 input đã băm")
                continue
            ln = r.get("lines")
            if not isinstance(ln, list) or not ln or not all(isinstance(x, int) for x in ln):
                errs.append(f"findings[{i}].evidence[{j}] cần danh sách số dòng")
                continue
            n = lines_of[r["input"]]
            bad = [x for x in ln if x < 1 or x > n]
            if bad:
                errs.append(f"findings[{i}].evidence[{j}] dòng {bad[:3]} ngoài file ({n} dòng)")
    if has_critical and not str(ev.get("escalation") or "").strip():
        errs.append("có finding critical nhưng thiếu escalation (phải dừng và báo người trực)")
    return errs


def validate_result_md(text: str) -> list[str]:
    low = text.lower()
    heads = [ln.strip("# ").strip() for ln in low.splitlines() if ln.lstrip().startswith("#")]
    missing = [k for k, keys in RESULT_SECTIONS.items() if not any(any(x in h for x in keys) for h in heads)]
    return [f"RESULT.md thiếu mục: {', '.join(missing)}"] if missing else []


def check_workspace(workspace: str | Path) -> tuple[bool, str]:
    ws = Path(workspace)
    errs: list[str] = []
    rm = ws / "RESULT.md"
    if not rm.is_file() or not rm.read_text(encoding="utf-8", errors="replace").strip():
        errs.append("thiếu RESULT.md")
    else:
        errs += validate_result_md(rm.read_text(encoding="utf-8", errors="replace"))
    evf = ws / "evidence.json"
    if not evf.is_file():
        errs.append("thiếu evidence.json (schema ao.iot.evidence/v1)")
    else:
        try:
            ev = json.loads(evf.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            errs.append("evidence.json không phải JSON hợp lệ")
        else:
            errs += validate_evidence(ev, ws)
    if errs:
        return False, "; ".join(errs[:8])
    return True, "RESULT.md đủ mục + evidence.json hợp lệ (sha256 + số dòng khớp)"


def build_evidence(workspace: str | Path, inputs: list[str], method: str, findings: list[dict],
                   uncertainty: str | dict, task_type: str = "diagnose_device",
                   escalation: str | None = None, no_findings_reason: str | None = None) -> dict:
    ws = Path(workspace)
    ev = {"schema": SCHEMA, "task_type": task_type,
          "inputs": [{"path": p, "sha256": sha256_file(ws / p)} for p in inputs],
          "method": method, "findings": findings, "uncertainty": uncertainty}
    if escalation:
        ev["escalation"] = escalation
    if not findings:
        ev["no_findings_reason"] = no_findings_reason or "Không phát hiện bất thường theo các bộ dò đã chạy."
    return ev


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Validate an IoT workspace (RESULT.md + evidence.json)")
    ap.add_argument("workspace", nargs="?", default=".")
    a = ap.parse_args(argv)
    ok, msg = check_workspace(a.workspace)
    print(("OK: " if ok else "FAIL: ") + msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
