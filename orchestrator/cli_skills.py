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
    _builtin_body: str | None = field(default=None, repr=False, compare=False)


BUILTIN_DOMAIN_SKILLS: dict[str, tuple[str, str]] = {
    "uav-px4-ros2": (
        "UAV / robotics engineering workflow for PX4, ArduPilot, MAVLink, and ROS 2 (SITL-first verification, safety bounds, no live arming).",
        """# UAV Engineering Workflow (PX4 / ArduPilot / MAVLink / ROS 2)

## Core Safety Rules
1. **SITL-first, never live hardware**: Always test flight logic, controllers, and mission scripts in SITL (Gazebo / jMAVSim / ArduPilot SITL / ROS 2 bag replay) before touching real airframes.
2. **Never arm or actuate real hardware automatically**: Never run live arming, takeoff, motor-test, or flash/upload commands (`pio run -t upload`, `idf.py flash`, `mavproxy --master=/dev/tty*`) without explicit human confirmation.
3. **Preserve safety parameters**: Check geofence, RTL altitude, battery failsafe, EKF/attitude limits, and PID gain bounds before editing `.param`, YAML, or C++ controller constants.

## Standard Workflow
1. Call `repo_map` to inspect detected UAV stacks (`PX4 / ArduPilot`, `ROS 2`) and C/C++ symbols.
2. Make minimal, surgical edits to C++/Python nodes, URDF/Xacro/SDF models, or launch/parameter files.
3. Verify locally with non-destructive build/test commands:
   - ROS 2: `colcon build --symlink-install` and `colcon test`
   - CMake / PX4 / ArduPilot: `cmake --build build` / unit tests (`ctest`)
   - Static checks: `xmllint` / `yamllint` / `cppcheck` if installed.
4. Report exact build/test output, parameter diffs, and any hardware steps the human operator must run manually (e.g., bench prop-off test, QGroundControl/Mission Planner upload).
""",
    ),
    "iot-embedded-firmware": (
        "IoT & embedded firmware workflow for PlatformIO, ESP-IDF, Arduino, STM32, ESPHome, and KiCad (compile-first, flash-gated, secret-safe).",
        """# IoT & Embedded Firmware Workflow (PlatformIO / ESP-IDF / Arduino / KiCad)

## Core Safety Rules
1. **Compile and unit-test first**: Always verify with `pio run`, `pio test`, `idf.py build`, `arduino-cli compile`, or `kicad-cli erc/drc` before suggesting hardware flashing.
2. **Flashing is human-gated**: Serial/SWD flashing (`pio run -t upload`, `idf.py flash`, `esptool`, `avrdude`, `openocd`, `st-flash`) touches physical hardware and requires `--sandbox off` plus explicit user approval.
3. **Never hardcode or commit secrets**: Keep Wi-Fi SSID/passwords, MQTT/TLS keys, and OTA tokens in gitignored headers (e.g., `secrets.h.example` vs `secrets.h`) or `sdkconfig.defaults` templates.
4. **Watch MCU constraints**: Be mindful of RAM/Flash budgets, ISR safety (`IRAM_ATTR`, no blocking/heap alloc inside ISRs), watchdog timers, and pin/voltage conflicts.

## Standard Workflow
1. Call `repo_map` to inspect detected IoT stacks (`PlatformIO`, `ESP-IDF`, `Arduino`, `KiCad`) and `.c`/`.cpp`/`.h`/`.ino` symbols.
2. Check board/env configuration (`platformio.ini`, `sdkconfig`, `CMakeLists.txt`, `pins.h`).
3. Make minimal edits and run safe build/check commands (`pio run`, `pio test`, `idf.py build`, `arduino-cli compile`, `kicad-cli erc`).
4. Report binary size/warnings if available, and provide the exact flash/monitor command for the user to run on their connected serial port.
""",
    ),
}

_STACK_TO_BUILTIN_SKILLS: dict[str, tuple[str, ...]] = {
    "px4-ardupilot": ("uav-px4-ros2",),
    "ros2": ("uav-px4-ros2",),
    "platformio": ("iot-embedded-firmware",),
    "esp-idf": ("iot-embedded-firmware",),
    "arduino": ("iot-embedded-firmware",),
    "kicad": ("iot-embedded-firmware",),
}


def list_builtin_skills() -> list[Skill]:
    """Return all packaged built-in domain skills."""
    return [
        Skill(
            name=name,
            description=desc,
            path=Path(f"<builtin:{name}>"),
            _builtin_body=body.strip(),
        )
        for name, (desc, body) in sorted(BUILTIN_DOMAIN_SKILLS.items())
    ]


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
    include_builtin_for_stack: bool = True,
    include_all_builtins: bool = False,
) -> list[Skill]:
    """Discover skills across repo and user directories in priority order, sorted stably by name.

    When ``include_builtin_for_stack`` is True and ``repo`` matches a known UAV/IoT
    stack (PlatformIO, ESP-IDF, Arduino, ROS 2, PX4/ArduPilot, KiCad), the matching
    built-in domain skill(s) are automatically included unless overridden by a repo
    or user skill of the same name.
    """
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

    builtin_names: list[str] = []
    if include_all_builtins:
        builtin_names = sorted(BUILTIN_DOMAIN_SKILLS.keys())
    elif include_builtin_for_stack and repo_path.exists() and repo_path.is_dir():
        try:
            from .cli_repomap import detect_uav_iot_stack

            detected = detect_uav_iot_stack(repo_path)
            for stack_id in detected.get("stacks", ()):
                for bname in _STACK_TO_BUILTIN_SKILLS.get(stack_id, ()):
                    if bname not in builtin_names:
                        builtin_names.append(bname)
        except Exception as exc:  # pragma: no cover - defensive
            LOG.debug("Skipping built-in stack skill detection: %s", exc)

    for bname in builtin_names:
        if bname not in seen and bname in BUILTIN_DOMAIN_SKILLS:
            desc, body = BUILTIN_DOMAIN_SKILLS[bname]
            seen[bname] = Skill(
                name=bname,
                description=desc,
                path=Path(f"<builtin:{bname}>"),
                _builtin_body=body.strip(),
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

    if match._builtin_body is not None:
        body = match._builtin_body
    elif match._root is not None:
        resolved = _resolve_within_root(match.path, match._root)
        if resolved is None:
            raise ValueError(f"Skill path escapes allowed root or is unreadable: {match.path}")
        raw = resolved.read_text(encoding="utf-8")
        _, body = _split_frontmatter(raw)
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
    "BUILTIN_DOMAIN_SKILLS",
    "MAX_SKILL_CHARS",
    "SKILL_TOOL_SCHEMA",
    "SKILL_TOOL_SPEC",
    "Skill",
    "SkillNotFoundError",
    "discover_skills",
    "list_builtin_skills",
    "load_skill",
    "skills_index_text",
]
