"""Export local IoT review decisions as JSONL for manual evaluation curation."""
import argparse
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path


from .iot import ARTIFACTS, artifact_hashes
from .iot_reverify import scan_traces


def regression_evidence(files, expected_hashes):
    if not files:
        return {"status": "unavailable", "traces": []}
    if files.keys() != ARTIFACTS or artifact_hashes(files) != expected_hashes:
        return {"status": "hash_mismatch", "traces": []}
    try:
        results = json.loads(files["test_results.json"])
        traces = scan_traces(results)
    except (ValueError, KeyError, TypeError, AttributeError):
        return {"status": "invalid_trace", "traces": []}
    return {"status": "verified", "traces": traces}


def export_reviews(path):
    uri = Path(path).expanduser().resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        has_snapshots = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='iot_review_files'"
        ).fetchone()
        rows = db.execute(
            "SELECT a.id, a.task_id, a.status, a.decided_at, a.note, a.tool_input, "
            "t.status AS task_status FROM approvals AS a JOIN tasks AS t ON t.id=a.task_id "
            "WHERE a.action='iot_review' AND t.runner='iot_local' "
            "AND a.status IN ('approved', 'rejected') AND t.status IN ('done', 'failed') "
            "ORDER BY a.id"
        )
        for row in rows:
            evidence = json.loads(row["tool_input"])
            files = dict(db.execute(
                "SELECT name, content FROM iot_review_files WHERE task_id=?", (row["task_id"],)
            )) if has_snapshots else {}
            hashes = evidence.get("files", {})
            yield {
                "schema_version": 1,
                "approval_id": row["id"],
                "task_id": row["task_id"],
                "decision": row["status"],
                "task_status": row["task_status"],
                "decided_at": row["decided_at"],
                "note": row["note"],
                "artifact_sha256": hashes,
                "regression_evidence": regression_evidence(files, hashes),
                "case": evidence.get("case"),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_db = Path(__file__).resolve().parents[1] / "data" / "agent_office.db"
    parser.add_argument("--db", type=Path, default=os.environ.get("AO_DB", default_db))
    args = parser.parse_args()
    for review in export_reviews(args.db):
        print(json.dumps(review, ensure_ascii=False))


if __name__ == "__main__":
    main()
