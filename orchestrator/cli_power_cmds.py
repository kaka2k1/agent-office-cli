"""Power user CLI helpers for Agent Office CLI v0.2.4:
- `/init`: auto-generate `AGENTS.md` from repo structure & stack detection
- `/mcp add|remove`: manage `.mcp.json` / `~/.agent_office/mcp.json`
- `/export`: export a saved CLI session to Markdown or JSON
- `/worktree list`: inspect active git worktrees
- `@file` mention extraction for quick context attachment in REPL prompts
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .cli_mcp import _user_mcp_path
from .cli_repomap import build_repo_map, detect_uav_iot_stack

_AT_MENTION_RE = re.compile(r"(?:^|(?<=\s))@([A-Za-z0-9_./\\-][A-Za-z0-9_./\\-]{0,200})")
_SAFE_MCP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def detect_general_stacks(repo: Path) -> tuple[list[str], list[str]]:
    """Detect common software + UAV/IoT stacks and recommended build/test commands."""
    root = Path(repo).resolve()
    uav_iot = detect_uav_iot_stack(root)
    stacks: list[str] = list(uav_iot.get("stacks", []))
    checks: list[str] = list(uav_iot.get("recommended_checks", []))

    if (root / "pyproject.toml").is_file() or (root / "requirements.txt").is_file() or any(root.glob("*.py")):
        if "python" not in stacks:
            stacks.append("python")
        if (root / "tests").is_dir() or any(root.glob("test_*.py")):
            checks.append("pytest -q")
    if (root / "package.json").is_file():
        stacks.append("nodejs")
        checks.append("npm test")
    if (root / "go.mod").is_file():
        stacks.append("go")
        checks.append("go test ./...")
    if (root / "Cargo.toml").is_file():
        stacks.append("rust")
        checks.append("cargo test")
    if (root / "Makefile").is_file() and "make test" not in checks:
        stacks.append("make")
    if (root / "Dockerfile").is_file() or (root / "docker-compose.yml").is_file():
        stacks.append("docker")

    # Deduplicate preserving order
    seen_s: set[str] = set()
    uniq_stacks = [s for s in stacks if not (s in seen_s or seen_s.add(s))]
    seen_c: set[str] = set()
    uniq_checks = [c for c in checks if not (c in seen_c or seen_c.add(c))]
    return uniq_stacks, uniq_checks


def generate_agents_md(repo: Path, *, force: bool = False) -> dict[str, Any]:
    """Generate a concise, structured `AGENTS.md` for `repo` without overwriting unless `force=True`."""
    root = Path(repo).resolve()
    target = root / "AGENTS.md"
    if target.exists() and not force:
        return {
            "ok": False,
            "error": f"{target} already exists. Pass `--force` to overwrite.",
            "path": str(target),
        }

    stacks, checks = detect_general_stacks(root)
    rmap = build_repo_map(root, max_files=35, max_chars=2200)
    top_dirs = sorted(
        d.name for d in root.iterdir()
        if d.is_dir() and not d.name.startswith(".") and d.name not in {"node_modules", "__pycache__", "dist", "build", ".venv", "venv"}
    )[:15]

    lines = [
        f"# AGENTS.md — {root.name}",
        "",
        "## Overview",
        f"- **Repository**: `{root.name}`",
        f"- **Detected stacks**: {', '.join(f'`{s}`' for s in stacks) if stacks else 'general'}",
        f"- **Top-level directories**: {', '.join(f'`{d}/`' for d in top_dirs) if top_dirs else '(flat layout)'}",
        "",
        "## Build & Verification Commands",
    ]
    if checks:
        for cmd in checks:
            lines.append(f"- `{cmd}`")
    else:
        lines.append("- Add your project's build/test command here.")

    lines.extend([
        "",
        "## Working Guidelines",
        "- Prefer minimal, surgical edits; always run verification commands after code changes.",
        "- Never commit secrets, API keys, or local credentials.",
        "- Keep hardware flashing / destructive git operations behind explicit human confirmation.",
        "",
    ])
    if rmap.get("ok") and rmap.get("map"):
        lines.extend([
            "## Key Files & Symbols",
            "```text",
            str(rmap["map"]),
            "```",
            "",
        ])

    content = "\n".join(lines)
    target.write_text(content, encoding="utf-8")
    return {
        "ok": True,
        "path": str(target),
        "stacks": stacks,
        "checks": checks,
        "bytes": len(content.encode("utf-8")),
    }


def _mcp_config_path(repo: Path, *, global_scope: bool = False) -> Path:
    return _user_mcp_path() if global_scope else (Path(repo).resolve() / ".mcp.json")


def mcp_add_server(
    repo: Path,
    name: str,
    command: str,
    args: list[str] | None = None,
    *,
    global_scope: bool = False,
) -> dict[str, Any]:
    """Add or update a stdio MCP server in `.mcp.json` or `~/.agent_office/mcp.json`."""
    clean_name = (name or "").strip()
    clean_cmd = (command or "").strip()
    if not _SAFE_MCP_NAME_RE.match(clean_name):
        return {"ok": False, "error": f"Invalid MCP server name: {name!r}"}
    if not clean_cmd:
        return {"ok": False, "error": "MCP server command is required."}

    cfg_path = _mcp_config_path(repo, global_scope=global_scope)
    data: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                data = parsed
        except (OSError, ValueError):
            data = {}

    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
        data["mcpServers"] = servers

    servers[clean_name] = {
        "type": "stdio",
        "command": clean_cmd,
        "args": [str(a) for a in (args or [])],
    }
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "name": clean_name,
        "scope": "global" if global_scope else "repo",
        "path": str(cfg_path),
    }


def mcp_remove_server(repo: Path, name: str, *, global_scope: bool = False) -> dict[str, Any]:
    """Remove an MCP server from `.mcp.json` or `~/.agent_office/mcp.json`."""
    clean_name = (name or "").strip()
    cfg_path = _mcp_config_path(repo, global_scope=global_scope)
    if not cfg_path.is_file():
        return {"ok": False, "error": f"MCP config not found: {cfg_path}"}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"Invalid JSON in {cfg_path}: {exc}"}
    servers = data.get("mcpServers") if isinstance(data, dict) else None
    if not isinstance(servers, dict) or clean_name not in servers:
        return {"ok": False, "error": f"MCP server {clean_name!r} not found in {cfg_path}"}
    del servers[clean_name]
    cfg_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "name": clean_name,
        "scope": "global" if global_scope else "repo",
        "path": str(cfg_path),
    }


def export_session(
    session_db: str | Path | None,
    session_id: str | None,
    repo: Path,
    *,
    out_path: str | None = None,
    fmt: str = "md",
) -> dict[str, Any]:
    """Export a saved session from `SessionStore` to Markdown or JSON inside the repo."""
    from .cli_sessions import CliSessionStore

    root = Path(repo).resolve()
    store = CliSessionStore(session_db)
    try:
        if session_id:
            session = store.load_session(session_id)
        else:
            session = store.latest_session(root)
            if session is None:
                return {"ok": False, "error": "No saved session found for this repository."}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        store.close()

    sid = str(session.get("session_id") or session_id or "session")
    safe_sid = re.sub(r"[^A-Za-z0-9._-]+", "_", sid)[:64]
    use_json = fmt.lower() == "json" or (out_path is not None and out_path.lower().endswith(".json"))
    ext = "json" if use_json else "md"

    if out_path:
        dest = (root / out_path).resolve()
        if not dest.is_relative_to(root):
            return {"ok": False, "error": f"Export path must stay inside repository: {out_path}"}
    else:
        dest = (root / ".agent_office" / "exports" / f"{safe_sid}.{ext}").resolve()

    dest.parent.mkdir(parents=True, exist_ok=True)
    messages = session.get("messages") or []

    if use_json:
        payload = {
            "session_id": sid,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "repo": str(root),
            "model": session.get("model"),
            "messages": messages,
        }
        dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        md_lines = [
            f"# Session Export — `{sid}`",
            "",
            f"- **Exported**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
            f"- **Model**: `{session.get('model') or 'unknown'}`",
            f"- **Messages**: {len(messages)}",
            "",
            "---",
            "",
        ]
        for msg in messages:
            role = str(msg.get("role") or "unknown").upper()
            content = msg.get("content")
            if isinstance(content, list):
                content = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
            md_lines.append(f"## {role}")
            md_lines.append("")
            md_lines.append(str(content or "").strip() or "_(empty)_")
            md_lines.append("")
        dest.write_text("\n".join(md_lines), encoding="utf-8")

    return {"ok": True, "session_id": sid, "format": ext, "path": str(dest), "messages": len(messages)}


def extract_at_file_mentions(text: str, repo: Path, *, max_files: int = 8) -> tuple[str, list[str]]:
    """Extract existing in-repo `@path/to/file` mentions for automatic `--attach`.

    Leaves non-existent paths, emails (`a@b.com`), and out-of-repo paths untouched.
    """
    root = Path(repo).resolve()
    attached: list[str] = []
    seen: set[str] = set()

    for match in _AT_MENTION_RE.finditer(text or ""):
        raw_rel = match.group(1).rstrip(".,;:!?)\"'`")
        if not raw_rel or raw_rel.startswith("/"):
            continue
        candidate = (root / raw_rel).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            continue
        rel = candidate.relative_to(root).as_posix()
        if rel not in seen:
            seen.add(rel)
            attached.append(rel)
            if len(attached) >= max_files:
                break

    return text, attached


def list_worktrees(repo: Path) -> list[dict[str, str]]:
    """Return parsed `git worktree list --porcelain` entries for `repo`."""
    res = subprocess.run(
        ["git", "worktree", "list", "--porcelain"],
        cwd=str(Path(repo).resolve()),
        capture_output=True,
        text=True,
        timeout=15,
        shell=False,
        check=False,
    )
    if res.returncode != 0:
        return []
    entries: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    for line in res.stdout.splitlines():
        if not line.strip():
            if cur:
                entries.append(cur)
                cur = {}
            continue
        key, _, val = line.partition(" ")
        cur[key.strip()] = val.strip()
    if cur:
        entries.append(cur)
    return entries


__all__ = [
    "detect_general_stacks",
    "export_session",
    "extract_at_file_mentions",
    "generate_agents_md",
    "list_worktrees",
    "mcp_add_server",
    "mcp_remove_server",
]
