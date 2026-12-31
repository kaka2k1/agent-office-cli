"""Skills discovery, deterministic prompt indexing, and safe loading for agent_office_cli."""
from __future__ import annotations

import logging
import os
import re
import shutil
import textwrap
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

from .harness_rubric import fold

LOG = logging.getLogger(__name__)

MAX_SKILL_CHARS = 20_000
MAX_REMOTE_SKILL_BYTES = 100_000
_SAFE_SKILL_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_GH_BLOB_RE = re.compile(r"^https://github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.+)$")
_GH_TREE_RE = re.compile(r"^https://github\.com/([^/]+)/([^/]+)/tree/([^/]+)(?:/(.*))?$")
_GH_REPO_RE = re.compile(r"^https://github\.com/([^/]+)/([^/]+?)(?:\.git)?/?$")
_SHORTHAND_RE = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)(?:([@:/])(.+))?$")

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
    if user_skills_dir is not None:
        roots: tuple[Path, ...] = (
            repo_path / ".agents" / "skills",
            repo_path / ".claude" / "skills",
            Path(user_skills_dir),
        )
    else:
        home = Path.home()
        roots = (
            repo_path / ".agents" / "skills",
            repo_path / ".claude" / "skills",
            home / ".config" / "agent_office" / "skills",
            home / ".agents" / "skills",
            home / ".claude" / "skills",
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


def _short_index(skills: Sequence[Skill], repo: Path, task: str) -> str:
    """Skills of the project and built-in ones with a description, the user's own ones too when the task shares words with them;
    the rest by name."""
    words = {w for w in re.findall(r"\w{4,}", fold(task))}

    def shared(s: Skill) -> int:
        return len(words & set(re.findall(r"\w{4,}", fold(s.name.replace("-", " ") + " " + s.description))))

    near = [s for s in skills if s._builtin_body is not None or s.path.is_relative_to(repo)]
    near += sorted((s for s in skills if s not in near and shared(s) >= 2), key=lambda s: (-shared(s), s.name))[:4]
    rest = ", ".join(s.name for s in skills if s not in near)
    lines = [f"- {s.name} \u2014 {textwrap.shorten(s.description, 240, placeholder='…')}" for s in near]
    return "\n".join(lines + ([f"Theo tên: {rest}"] if rest else []))


def skills_prompt(repo: str | Path, task: str = "") -> str:
    """The <skills> block of the system prompt, '' when there is nothing to offer.

    The full index of a home folder with 40 skills is 12,000 characters: two thirds of the low and a third of the medium
    context. AO_CLI_SKILL_INDEX=short lists project skills and near matches with a description and the rest by name;
    unset or full keeps the full index.
    """
    skills = discover_skills(repo)
    if not skills:
        return ""
    short = os.environ.get("AO_CLI_SKILL_INDEX", "").strip() == "short"
    index = _short_index(skills, Path(repo), task) if short else skills_index_text(skills)
    return f"\n<skills>\n{index}\n</skills>\nGọi `skill` với name để đọc hướng dẫn đầy đủ khi task khớp."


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


def _safe_skill_slug(name: str) -> str:
    """Convert a skill name into a safe single-segment directory slug."""
    slug = _SAFE_SKILL_SLUG_RE.sub("-", name.strip()).strip(".-")
    if not slug or slug in {".", ".."}:
        raise ValueError(f"Invalid skill name for directory: {name!r}")
    return slug[:64]


def resolve_skill_source_urls(source: str) -> list[str]:
    """Resolve a URL, GitHub link, or `owner/repo[@skill|:path]` shorthand to candidate raw HTTPS URLs."""
    src = (source or "").strip()
    if not src:
        raise ValueError("Skill source cannot be empty.")

    if "://" in src:
        parsed = urllib.parse.urlparse(src)
        if parsed.scheme.lower() != "https":
            raise ValueError("Only https:// URLs are allowed for remote skill installation.")
        m = _GH_BLOB_RE.match(src)
        if m:
            owner, repo, branch, path = m.groups()
            return [f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}"]
        m = _GH_TREE_RE.match(src)
        if m:
            owner, repo, branch, subpath = m.groups()
            sub = (subpath or "").strip("/")
            rel = f"{sub}/SKILL.md" if sub else "SKILL.md"
            return [f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{rel}"]
        m = _GH_REPO_RE.match(src)
        if m:
            owner, repo = m.groups()
            return [
                f"https://raw.githubusercontent.com/{owner}/{repo}/main/SKILL.md",
                f"https://raw.githubusercontent.com/{owner}/{repo}/master/SKILL.md",
            ]
        return [src]

    m = _SHORTHAND_RE.match(src)
    if not m:
        raise ValueError(
            "Unsupported skill source. Use an https:// URL, GitHub URL, "
            "`owner/repo`, `owner/repo@skill-name`, or `owner/repo:path/to/skill`."
        )
    owner, repo, sep, tail = m.groups()
    branches = ("main", "master")
    candidates: list[str] = []
    if not sep or not tail:
        rel_paths = ("SKILL.md",)
    elif sep == "@":
        skill = tail.strip("/")
        rel_paths = (
            f"skills/{skill}/SKILL.md",
            f".agents/skills/{skill}/SKILL.md",
            f".claude/skills/{skill}/SKILL.md",
            f"{skill}/SKILL.md",
        )
    else:
        sub = tail.strip("/")
        rel_paths = (sub,) if sub.lower().endswith(".md") else (f"{sub}/SKILL.md",)

    for branch in branches:
        for rel in rel_paths:
            candidates.append(f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{rel}")
    return candidates


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block redirects to non-HTTPS or SSRF-blocked URLs."""

    def __init__(self, ssrf_checker: Callable[[str], bool]) -> None:
        super().__init__()
        self._ssrf_checker = ssrf_checker

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme.lower() != "https" or self._ssrf_checker(newurl):
            raise urllib.error.URLError(f"Blocked unsafe redirect target: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_remote_skill_text(
    url: str,
    *,
    timeout: float = 15.0,
    max_bytes: int = MAX_REMOTE_SKILL_BYTES,
    ssrf_checker: Callable[[str], bool] | None = None,
) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only https:// URLs are allowed: {url}")
    if ssrf_checker is None:
        from .cli_tools import is_ssrf_blocked_url as _default_ssrf

        ssrf_checker = _default_ssrf
    if ssrf_checker(url):
        raise ValueError(f"Blocked private/local URL (SSRF guard): {url}")

    opener = urllib.request.build_opener(_SafeRedirectHandler(ssrf_checker))
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "agent-office-cli/skill-installer"},
    )
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"Remote SKILL.md exceeds size limit ({max_bytes} bytes).")
    return raw.decode("utf-8")


def install_skill_from_source(
    repo: str | Path,
    source: str,
    *,
    global_install: bool = False,
    user_skills_dir: str | Path | None = None,
    fetcher: Callable[[str], str] | None = None,
    ssrf_checker: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Download, validate, and install a remote SKILL.md into repo or user skills dir."""
    urls = resolve_skill_source_urls(source)
    raw_text: str | None = None
    used_url: str | None = None
    last_err: str = "no candidate URLs"

    for url in urls:
        try:
            if fetcher is not None:
                if ssrf_checker is not None and ssrf_checker(url):
                    raise ValueError(f"Blocked private/local URL (SSRF guard): {url}")
                raw_text = fetcher(url)
            else:
                raw_text = _fetch_remote_skill_text(url, ssrf_checker=ssrf_checker)
            used_url = url
            break
        except ValueError:
            raise
        except Exception as exc:
            last_err = f"{url}: {exc}"
            continue

    if raw_text is None or used_url is None:
        return {"ok": False, "error": f"Failed to fetch SKILL.md ({last_err})"}

    try:
        meta, _body = _split_frontmatter(raw_text)
    except (yaml.YAMLError, ValueError) as exc:
        return {"ok": False, "error": f"Invalid SKILL.md frontmatter from {used_url}: {exc}"}

    name = meta["name"].strip()
    description = meta["description"].strip()
    slug = _safe_skill_slug(name)

    if global_install:
        target_root = (
            Path(user_skills_dir)
            if user_skills_dir is not None
            else (Path.home() / ".config" / "agent_office" / "skills")
        )
        scope = "global"
    else:
        target_root = Path(repo) / ".agents" / "skills"
        scope = "repo"

    target_root.mkdir(parents=True, exist_ok=True)
    root_resolved = target_root.resolve()
    dest_dir = (root_resolved / slug).resolve()
    if not dest_dir.is_relative_to(root_resolved) or dest_dir == root_resolved:
        return {"ok": False, "error": f"Blocked unsafe skill install path: {dest_dir}"}

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_md = dest_dir / "SKILL.md"
    dest_md.write_text(raw_text, encoding="utf-8")
    return {
        "ok": True,
        "name": name,
        "description": description,
        "slug": slug,
        "scope": scope,
        "path": str(dest_md),
        "source_url": used_url,
    }


def remove_installed_skill(
    repo: str | Path,
    name: str,
    *,
    global_install: bool = False,
    user_skills_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Remove an installed skill by name from repo `.agents/skills` or user skills dir."""
    target_name = (name or "").strip()
    if not target_name:
        return {"ok": False, "error": "Skill name is required."}

    if global_install:
        target_root = (
            Path(user_skills_dir)
            if user_skills_dir is not None
            else (Path.home() / ".config" / "agent_office" / "skills")
        )
        scope = "global"
    else:
        target_root = Path(repo) / ".agents" / "skills"
        scope = "repo"

    if not target_root.is_dir():
        return {"ok": False, "error": f"No skills installed in {scope} directory ({target_root})."}

    root_resolved = target_root.resolve()
    for entry in sorted(target_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir() or entry.is_symlink():
            continue
        skill_md = entry / "SKILL.md"
        if not skill_md.is_file():
            continue
        resolved_dir = _resolve_within_root(entry, root_resolved)
        if resolved_dir is None:
            continue
        try:
            meta, _ = _split_frontmatter(skill_md.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta["name"].strip() == target_name or entry.name == target_name:
            shutil.rmtree(resolved_dir)
            return {"ok": True, "name": meta["name"].strip(), "scope": scope, "removed": str(resolved_dir)}

    return {"ok": False, "error": f"Skill {target_name!r} not found in {scope} skills ({target_root})."}


__all__ = [
    "BUILTIN_DOMAIN_SKILLS",
    "MAX_REMOTE_SKILL_BYTES",
    "MAX_SKILL_CHARS",
    "SKILL_TOOL_SCHEMA",
    "SKILL_TOOL_SPEC",
    "Skill",
    "SkillNotFoundError",
    "discover_skills",
    "install_skill_from_source",
    "list_builtin_skills",
    "load_skill",
    "remove_installed_skill",
    "resolve_skill_source_urls",
    "skills_index_text",
]
