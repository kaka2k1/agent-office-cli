"""Paired code + conversation checkpoint timeline (Rewind) for Agent Office CLI."""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class TurnCheckpoint:
    checkpoint_id: str
    turn: int
    label: str
    ts: float
    message_count: int
    files_snapshot_dir: str


class RewindManager:
    """Stores lightweight workspace file snapshots paired with conversation message counts."""

    def __init__(self, repo: Path, session_id: str = "default") -> None:
        self.repo = repo.resolve()
        self.root = self.repo / ".ao_checkpoints" / "rewind" / (session_id or "default")
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"

    def _load_index(self) -> list[dict[str, Any]]:
        if not self.index_path.is_file():
            return []
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def _save_index(self, rows: list[dict[str, Any]]) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    def record(self, turn: int, label: str, message_count: int, tracked_files: list[str]) -> TurnCheckpoint:
        cid = f"cp-{turn:03d}-{int(time.time())}"
        snap_dir = self.root / cid
        snap_dir.mkdir(parents=True, exist_ok=True)
        manifest: dict[str, bool] = {}
        for rel in tracked_files:
            src = (self.repo / rel).resolve()
            if self.repo not in src.parents:
                continue
            if src.is_file():
                dst = snap_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                manifest[rel] = True
            else:
                manifest[rel] = False
        (snap_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        cp = TurnCheckpoint(
            checkpoint_id=cid,
            turn=turn,
            label=label[:120],
            ts=time.time(),
            message_count=message_count,
            files_snapshot_dir=str(snap_dir),
        )
        rows = self._load_index()
        rows.append(asdict(cp))
        self._save_index(rows)
        return cp

    def list_checkpoints(self) -> list[dict[str, Any]]:
        return self._load_index()

    def rewind_to(self, checkpoint_id: str, messages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        rows = self._load_index()
        hit = next((r for r in rows if r["checkpoint_id"] == checkpoint_id or str(r["turn"]) == str(checkpoint_id)), None)
        if not hit:
            return {"ok": False, "error": f"Checkpoint not found: {checkpoint_id}"}
        snap_dir = Path(hit["files_snapshot_dir"])
        manifest_path = snap_dir / "_manifest.json"
        restored, deleted = [], []
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for rel, existed in manifest.items():
                target = (self.repo / rel).resolve()
                if self.repo not in target.parents:
                    continue
                if existed and (snap_dir / rel).is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(snap_dir / rel, target)
                    restored.append(rel)
                elif not existed and target.is_file():
                    target.unlink()
                    deleted.append(rel)
        trimmed_messages = None
        if messages is not None:
            trimmed_messages = list(messages[: int(hit["message_count"])])
        return {
            "ok": True,
            "checkpoint_id": hit["checkpoint_id"],
            "turn": hit["turn"],
            "restored_files": restored,
            "deleted_files": deleted,
            "message_count": hit["message_count"],
            "messages": trimmed_messages,
        }
