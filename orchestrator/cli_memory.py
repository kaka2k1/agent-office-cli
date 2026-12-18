"""Persistent cross-session Auto-Memory store for Agent Office CLI (/remember, /memories, /forget)."""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any


class MemoryStore:
    """Stores concise user/project learnings in JSONL across sessions."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_repo(cls, repo: Path) -> "MemoryStore":
        return cls(Path(repo).resolve() / ".agent_office" / "memory.jsonl")

    def list_memories(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return rows[-limit:]

    def remember(self, text: str, *, scope: str = "project", tags: list[str] | None = None) -> dict[str, Any]:
        note = " ".join((text or "").split()).strip()
        if not note:
            raise ValueError("Memory note cannot be empty.")
        rec = {
            "id": uuid.uuid4().hex[:8],
            "scope": scope,
            "text": note[:500],
            "tags": list(tags or []),
            "ts": round(time.time(), 1),
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def forget(self, mem_id: str) -> bool:
        rows = self.list_memories(limit=10000)
        kept = [r for r in rows if r.get("id") != mem_id]
        if len(kept) == len(rows):
            return False
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + ("\n" if kept else ""), encoding="utf-8")
        tmp.replace(self.path)
        return True

    def prompt_block(self, limit: int = 20) -> str:
        rows = self.list_memories(limit=limit)
        if not rows:
            return ""
        lines = [f"- [{r.get('id')}] {r.get('text')}" for r in rows]
        return "<persistent_memory>\n" + "\n".join(lines) + "\n</persistent_memory>"
