"""Isolated Git worktree management for parallel sub-agents in Agent Office CLI."""
from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class WorktreeHandle:
    name: str
    branch: str
    path: Path
    base_commit: str


def _git(repo: Path, args: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=False,
        check=False,
    )


def create_worktree(repo: Path, name: str, base_ref: str = "HEAD") -> WorktreeHandle:
    """Create an isolated git worktree under <repo>/.ao_worktrees/<name> on a dedicated branch."""
    repo = repo.resolve()
    safe = _SAFE_NAME_RE.sub("-", (name or "agent").strip()).strip("-")[:32] or "agent"
    ts = int(time.time())
    wt_root = repo / ".ao_worktrees"
    wt_root.mkdir(parents=True, exist_ok=True)
    wt_path = (wt_root / f"{safe}-{ts}").resolve()
    branch = f"ao-wt/{safe}-{ts}"

    head = _git(repo, ["rev-parse", base_ref])
    if head.returncode != 0:
        raise RuntimeError(f"git rev-parse {base_ref} failed: {head.stderr.strip()}")
    base_sha = head.stdout.strip()

    res = _git(repo, ["worktree", "add", "-b", branch, str(wt_path), base_sha])
    if res.returncode != 0:
        raise RuntimeError(f"git worktree add failed: {res.stderr.strip()}")
    return WorktreeHandle(name=safe, branch=branch, path=wt_path, base_commit=base_sha)


def worktree_diff(handle: WorktreeHandle) -> str:
    """Return unified diff of all changes made inside the worktree relative to its base commit."""
    res = _git(handle.path, ["diff", handle.base_commit])
    if res.returncode != 0:
        return ""
    return res.stdout


def remove_worktree(repo: Path, handle: WorktreeHandle, *, delete_branch: bool = True) -> bool:
    """Cleanly remove a sub-agent worktree and optionally delete its temporary branch."""
    repo = repo.resolve()
    r1 = _git(repo, ["worktree", "remove", "--force", str(handle.path)])
    if delete_branch:
        _git(repo, ["branch", "-D", handle.branch])
    return r1.returncode == 0
