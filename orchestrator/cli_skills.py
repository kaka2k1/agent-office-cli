"""Skills discovery, deterministic prompt indexing, and safe loading for agent_office_cli."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import yaml

LOG = logging.getLogger(__name__)

MAX_SKILL_CHARS = 20_000

_FRONTMATTER_CLOSE_RE = re.compile(r"^(?:---|\.\.\.)[ \t]*$")

SKILL_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "minLength": 1,
            "description": "Exact name of the skill to load.",
        },
    },
    "required": ["name"],
    "additionalProperties": False,
}

SKILL_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "skill",
        "description": "Load full instructions for a named skill.",
        "parameters": SKILL_TOOL_SCHEMA,
    },
}


class SkillNotFoundError(KeyError, ValueError):
    """Raised when a requested skill name does not exist."""

    def __str__(self) -> str:
        return Exception.__str__(self)


@dataclass(frozen=True)
class Skill:
    """Metadata and location for a discovered skill."""

    name: str
    description: str
    path: Path
    _root: Path | None = field(default=None, repr=False, compare=False)


def _split_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter and return `(metadata_dict, markdown_body)`."""
    text = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if not lines or not re.match(r"^---[ \t]*$", lines[0]):
        raise ValueError("missing opening YAML frontmatter delimiter '---'")

    close_idx: int | None = None
    for idx in range(1, len(lines)):
        if _FRONTMATTER_CLOSE_RE.match(lines[idx]):
            close_idx = idx
            break
    if close_idx is None:
        raise ValueError("missing closing YAML frontmatter delimiter '---'")

    yaml_text = "\n".join(lines[1:close_idx])
    meta = yaml.safe_load(yaml_text)
    if not isinstance(meta, dict):
        raise ValueError("YAML frontmatter must be a mapping")

    name = meta.get("name")
    description = meta.get("description")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("frontmatter 'name' must be a non-empty string")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("frontmatter 'description' must be a non-empty string")

    body = "\n".join(lines[close_idx + 1 :]).lstrip("\n")
    return meta, body


def _resolve_within_root(target: Path, root_resolved: Path) -> Path | None:
    """Resolve `target` strictly and ensure it stays within `root_resolved`."""
    try:
        resolved = target.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        LOG.warning("Skipping unreadable or broken skill path %s: %s", target, exc)
        return None
    if not resolved.is_relative_to(root_resolved):
        LOG.warning("Blocked skill symlink escaping skills root %s: %s -> %s", root_resolved, target, resolved)
        return None
    return resolved


def discover_skills(
    repo: str | Path,
    *,
    user_skills_dir: str | Path | None = None,
) -> list[Skill]:
    """Discover skills across repo and user directories in priority order, sorted stably by name."""
    repo_path = Path(repo)
    user_root = Path(user_skills_dir) if user_skills_dir is not None else (Path.home() / ".config" / "agent_office" / "skills")
    roots = (
        repo_path / ".agents" / "skills",
        repo_path / ".claude" / "skills",
        user_root,
    )

    seen: dict[str, Skill] = {}
    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        try:
            root_resolved = root.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            LOG.warning("Skipping invalid skills root %s: %s", root, exc)
            continue

        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            LOG.warning("Failed listing skills root %s: %s", root, exc)
            continue

        for entry in entries:
            if entry.is_symlink():
                if _resolve_within_root(entry, root_resolved) is None:
                    continue
            if not entry.is_dir():
                continue

            skill_md = entry / "SKILL.md"
            if not skill_md.exists() and not skill_md.is_symlink():
                continue

            resolved_md = _resolve_within_root(skill_md, root_resolved)
            if resolved_md is None or not resolved_md.is_file():
                continue

            try:
                raw = resolved_md.read_text(encoding="utf-8")
                meta, _ = _split_frontmatter(raw)
            except (OSError, UnicodeDecodeError, yaml.YAMLError, ValueError) as exc:
                LOG.warning("Skipping invalid skill file %s: %s", skill_md, exc)
                continue

            name = meta["name"].strip()
            description = meta["description"].strip()
            if name not in seen:
                seen[name] = Skill(
                    name=name,
                    description=description,
                    path=skill_md,
                    _root=root_resolved,
                )

    return sorted(seen.values(), key=lambda s: (s.name, str(s.path)))


def skills_index_text(skills: Sequence[Skill]) -> str:
    """Return a byte-stable short skill index block (`name — description`) for static prompts."""
    if not skills:
        return ""
    ordered = sorted(skills, key=lambda s: (s.name, s.description, str(s.path)))
    lines = ["Available skills (call `skill` tool with `name` to load full instructions):"]
    for skill in ordered:
        name = " ".join(skill.name.split())
        desc = " ".join(skill.description.split())
        lines.append(f"- {name} \u2014 {desc}")
    return "\n".join(lines)


def load_skill(
    skills: Sequence[Skill],
    name: str,
    *,
    max_chars: int = MAX_SKILL_CHARS,
) -> str:
    """Load full markdown body (without frontmatter) for `name`, capped at `max_chars` (default 20k)."""
    if not isinstance(name, str) or not name.strip():
        raise SkillNotFoundError("Skill name must be a non-empty string.")
    target_name = name.strip()
    match: Skill | None = None
    for skill in skills:
        if skill.name == target_name:
            match = skill
            break
    if match is None:
        available = ", ".join(sorted(s.name for s in skills)) or "(none)"
        raise SkillNotFoundError(f"Unknown skill {target_name!r}. Available: {available}")

    if match._root is not None:
        resolved = _resolve_within_root(match.path, match._root)
        if resolved is None:
            raise ValueError(f"Skill path escapes allowed root or is unreadable: {match.path}")
        raw = resolved.read_text(encoding="utf-8")
    else:
        raw = match.path.read_text(encoding="utf-8")

    _, body = _split_frontmatter(raw)
    if max_chars > 0 and len(body) > max_chars:
        suffix = "\n\n[truncated]"
        if max_chars <= len(suffix):
            return body[:max_chars]
        return body[: max_chars - len(suffix)] + suffix
    return body


__all__ = [
    "MAX_SKILL_CHARS",
    "SKILL_TOOL_SCHEMA",
    "SKILL_TOOL_SPEC",
    "Skill",
    "SkillNotFoundError",
    "discover_skills",
    "load_skill",
    "skills_index_text",
]
