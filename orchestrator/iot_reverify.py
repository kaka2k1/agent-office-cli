"""Re-run a PLC simulation from its review snapshot."""
import argparse
import csv
import io
import json
import os
import sqlite3
import subprocess
import sys
import zipfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .iot import ARTIFACTS, REQUIRED_CHECKS, SIGNALS, UserTrace, artifact_hashes, resolve_verifier_image, verify

from .iot_trace_csv import MAX_TRACE_CSV_BYTES, parse_trace_csv

BUNDLE_MANIFEST = "review_manifest.json"


def review_snapshot(db_path, task_id, *, pending=False):
    approval_status, task_status = ("pending", "waiting_approval") if pending else ("approved", "done")
    uri = Path(db_path).expanduser().resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        review = db.execute(
            "SELECT a.id, a.tool_input FROM approvals AS a JOIN tasks AS t ON t.id=a.task_id "
            "WHERE a.task_id=? AND a.action='iot_review' AND a.status=? "
            "AND t.runner='iot_local' AND t.status=? ORDER BY a.id DESC LIMIT 1",
            (task_id, approval_status, task_status),
        ).fetchone()
        if not review:
            raise ValueError("Không có bản ghi PLC đang chờ duyệt" if pending
                             else "Task chưa hoàn tất với bản ghi duyệt PLC")
        files = dict(db.execute("SELECT name, content FROM iot_review_files WHERE task_id=?", (task_id,)))
    evidence = json.loads(review[1])
    if files.keys() != ARTIFACTS or artifact_hashes(files) != evidence.get("files"):
        raise ValueError("Bản chụp thiếu tệp hoặc không khớp SHA-256 trong bản ghi duyệt")
    return review[0], evidence, files


def scan_traces(checks):
    traces = []
    for name, result in checks.items():
        if not name.startswith("user_"):
            continue
        if (any(type(value) is not int or value not in (0, 1)
                for scan in result["inputs"] for value in scan)
                or any(type(value) is not int or value not in (0, 1) for value in result["expected"])):
            raise ValueError("Trace lưu trữ chứa giá trị khác BOOL")
        trace = UserTrace.model_validate({
            "name": name[5:],
            "inputs": [[bool(value) for value in scan] for scan in result["inputs"]],
            "expected": [bool(value) for value in result["expected"]],
        })
        traces.append(trace.model_dump())
    if len(traces) > 8:
        raise ValueError("Bản chụp vượt quá tám ca mô phỏng bổ sung")
    return traces


def reverify(db_path, task_id, *, pending=False, compare_current_image=False):
    approval_id, evidence, files = review_snapshot(db_path, task_id, pending=pending)
    candidate = resolve_verifier_image() if compare_current_image else None
    result = reverify_artifacts(task_id, approval_id, evidence, files, candidate_image=candidate)
    if pending:
        result["review_status"] = "pending"
    return result


def reverify_artifacts(task_id, approval_id, evidence, files, *, candidate_image=None):
    design = json.loads(files["design.json"])
    image_id = design.get("verifier_image_id")
    if not image_id or image_id != (evidence.get("case") or {}).get("verifier_image_id"):
        raise ValueError("Bản chụp thiếu mã image MatIEC đã duyệt")
    if design.get("template_sha256") != evidence["files"]["lamp.st"]:
        raise ValueError("Mã băm mẫu ST trong thiết kế không khớp bản đã duyệt")
    expected = json.loads(files["test_results.json"])
    if not REQUIRED_CHECKS <= expected.keys():
        raise ValueError("Bản chụp thiếu ca mô phỏng chuẩn")
    if any(result.get("passed") is not True for result in expected.values()):
        raise ValueError("Bản chụp chứa ca mô phỏng chưa đạt")
    with TemporaryDirectory(prefix="iot-reverify-") as directory:
        workspace = Path(directory)
        (workspace / "lamp.st").write_bytes(files["lamp.st"])
        (workspace / "iot_request.json").write_text(json.dumps({"traces": scan_traces(expected)}))
        actual = verify(workspace, candidate_image or image_id)
    checks = {name: name in actual and name in expected and actual[name] == expected[name]
              for name in sorted(expected.keys() | actual.keys())}
    report = {"task_id": task_id, "approval_id": approval_id, "verifier_image_id": image_id,
              "artifact_sha256": evidence["files"], "checks_match": checks,
              "reproduced": all(checks.values()) and candidate_image in (None, image_id)}
    if candidate_image is not None:
        report.update(candidate_image_id=candidate_image, same_image=candidate_image == image_id,
                      candidate_results_match=all(checks.values()))
    return report


def reference_worksheet(db_path, task_id, name, *, pending=False):
    _, _, files = review_snapshot(db_path, task_id, pending=pending)
    checks = json.loads(files["test_results.json"])
    result = checks.get(f"user_{name}")
    if result is None:
        raise ValueError("Không tìm thấy ca mô phỏng bổ sung trong bản chụp")
    trace, = scan_traces({f"user_{name}": result})
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["scan", *SIGNALS])
    for scan, inputs in enumerate(trace["inputs"], 1):
        writer.writerow([scan, *map(int, inputs), ""])
    return output.getvalue()


def compare_reference(db_path, task_id, name, path, *, pending=False):
    with path.open("rb") as source:
        reference = parse_trace_csv(source.read(MAX_TRACE_CSV_BYTES + 1), name)
    approval_id, evidence, files = review_snapshot(db_path, task_id, pending=pending)
    result = json.loads(files["test_results.json"]).get(f"user_{name}")
    if result is None:
        raise ValueError("Không tìm thấy ca mô phỏng bổ sung trong bản chụp")
    design = json.loads(files["design.json"])
    pinned_sha = next((trace.get("source_sha256") for trace in design.get("user_traces", [])
                       if trace["name"] == name), None)
    source_matches = reference.source_sha256 == pinned_sha if pinned_sha else None
    if reference.inputs != result["inputs"]:
        raise ValueError("CSV và mô phỏng cần có cùng chuỗi đầu vào theo từng chu kỳ")
    actual = result["actual"]
    if len(actual) != len(reference.expected) or any(type(value) is not int or value not in (0, 1) for value in actual):
        raise ValueError("Bản chụp thiếu đầu ra BOOL cho từng chu kỳ")
    rows = [
        {"scan": scan, "expected": int(expected), "actual": observed, "matches": expected == observed}
        for scan, (expected, observed) in enumerate(zip(reference.expected, actual), 1)
    ]
    matched = sum(row["matches"] for row in rows)
    return {
        "task_id": task_id, "approval_id": approval_id, "review_status": "pending" if pending else "approved",
        "trace": name, "reference_sha256": reference.source_sha256, "pinned_reference_sha256": pinned_sha,
        "source_matches": source_matches, "simulation_sha256": evidence["files"]["test_results.json"],
        "matched_scans": matched, "total_scans": len(rows), "rows": rows,
        "passed": matched == len(rows) and source_matches is not False,
    }


def export_bundle(db_path, task_id, destination):
    manifest, files = bundle_contents(db_path, task_id)
    with zipfile.ZipFile(destination, "x") as archive:
        write_bundle(archive, manifest, files)
    return manifest


def bundle_contents(db_path, task_id):
    approval_id, evidence, files = review_snapshot(db_path, task_id)
    image_id = (evidence.get("case") or {}).get("verifier_image_id")
    if not image_id:
        raise ValueError("Bản chụp thiếu mã image MatIEC đã duyệt")
    manifest = {"schema_version": 1, "task_id": task_id, "approval_id": approval_id,
                "verifier_image_id": image_id, "files": evidence["files"]}
    return manifest, files


def write_bundle(archive, manifest, files):
    archive.writestr(BUNDLE_MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
    for name in sorted(files):
        archive.writestr(name, files[name])


def bundle_bytes(db_path, task_id):
    manifest, files = bundle_contents(db_path, task_id)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        write_bundle(archive, manifest, files)
    return output.getvalue()


def reverify_bundle(path):
    if path.stat().st_size > 5 * 1024 * 1024:
        raise ValueError("Gói nghiệm thu vượt 5 MiB")
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) != len(ARTIFACTS) + 1 or {entry.filename for entry in entries} != ARTIFACTS | {BUNDLE_MANIFEST}:
            raise ValueError("Gói nghiệm thu có danh sách tệp không hợp lệ")
        if any(entry.file_size > 1048576 for entry in entries) or archive.getinfo(BUNDLE_MANIFEST).file_size > 16384:
            raise ValueError("Tệp trong gói nghiệm thu vượt giới hạn")
        manifest = json.loads(archive.read(BUNDLE_MANIFEST))
        files = {name: archive.read(name) for name in ARTIFACTS}
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Phiên bản gói nghiệm thu không hợp lệ")
    if artifact_hashes(files) != manifest.get("files"):
        raise ValueError("Tệp trong gói nghiệm thu không khớp SHA-256")
    image_id = manifest.get("verifier_image_id")
    if image_id != resolve_verifier_image():
        raise ValueError("Mã image trong gói không khớp image MatIEC local đã cấu hình")
    return reverify_artifacts(
        manifest.get("task_id"), manifest.get("approval_id"),
        {"files": manifest["files"], "case": {"verifier_image_id": image_id}},
        files,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_db = Path(__file__).resolve().parents[1] / "data" / "agent_office.db"
    parser.add_argument("task_id", type=int, nargs="?")
    parser.add_argument("--db", type=Path, default=os.environ.get("AO_DB", default_db))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path, help="Export the approved task as a ZIP")
    mode.add_argument("--bundle", type=Path, help="Verify a ZIP without using SQLite")
    parser.add_argument("--pending", action="store_true", help="Verify a task waiting for review")
    mode.add_argument("--reference", nargs=2, metavar=("TRACE", "CSV"),
                        help="Compare a reference CSV with a saved simulation trace")
    mode.add_argument("--worksheet", metavar="TRACE", help="Write a blank reference CSV to stdout")
    parser.add_argument("--compare-current-image", action="store_true",
                        help="Compare the configured image against the saved results")
    args = parser.parse_args()
    if args.compare_current_image and (args.bundle or args.export or args.reference or args.worksheet):
        parser.error("--compare-current-image chỉ dùng khi kiểm chứng trực tiếp task")
    if args.pending and (args.bundle or args.export):
        parser.error("--pending chỉ dùng khi kiểm chứng trực tiếp task")
    if args.bundle and args.task_id is not None:
        parser.error("--bundle dùng riêng")
    if not args.bundle and args.task_id is None:
        parser.error("Cần task_id hoặc --bundle")
    try:
        if args.worksheet is not None:
            sys.stdout.write(reference_worksheet(args.db, args.task_id, args.worksheet, pending=args.pending))
            return 0
        if args.export:
            result = export_bundle(args.db, args.task_id, args.export)
        elif args.bundle:
            result = reverify_bundle(args.bundle)
        elif args.reference:
            name, path = args.reference
            result = compare_reference(args.db, args.task_id, name, Path(path), pending=args.pending)
        else:
            result = reverify(args.db, args.task_id, pending=args.pending,
                              compare_current_image=args.compare_current_image)
    except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError, zipfile.BadZipFile,
            KeyError, TypeError, AttributeError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    passed = result["passed"] if args.reference else args.export or result["reproduced"]
    if args.compare_current_image:
        passed = result["candidate_results_match"]
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
