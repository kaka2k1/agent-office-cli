"""Claude Code-style settings for agent_office_cli: permission rules, permission modes and command hooks.

Settings files (later overrides earlier; list values are concatenated):
  1. user:    ~/.agent_office/settings.json        (AO_CLI_USER_SETTINGS overrides the path)
  2. project: <repo>/.agent_office/settings.json, <repo>/.claude/settings.json
  3. local:   <repo>/.agent_office/settings.local.json, <repo>/.claude/settings.local.json

Schema (subset of Claude Code's):
  {"permissions": {"allow": [...], "deny": [...], "ask": [...], "defaultMode": "default|acceptEdits|plan|bypassPermissions"},
   "hooks": {"PreToolUse": [{"matcher": "Bash|Edit", "hooks": [{"type": "command", "command": "...", "timeout": 30}]}],
             "PostToolUse": [...], "UserPromptSubmit": [...], "Stop": [...], "SessionStart": [...]}}

Rules: `Tool` or `Tool(specifier)`. Bash specifiers match the command exactly or by prefix with `:*`
(`Bash(git status:*)`); file tools (Read/Edit/Write/...) use gitignore-style globs on the repo-relative path
(`Edit(src/**)`); WebFetch uses `domain:host`. Precedence: deny > ask > allow. Harness hard safety (Safeguard,
forbidden core files, protected tests, the sandbox, bash deny-list) is applied separately and can never be relaxed by
settings, `allow` rules or bypassPermissions.

Hooks run `command` with `sh -c` in the repo, JSON event on stdin, a timeout (default 60 s), and the sanitized env.
Exit 0 = continue (stdout of UserPromptSubmit/SessionStart is added as context; JSON stdout may carry
{"decision": "block", "reason": ...} or {"hookSpecificOutput": {"permissionDecision": "allow|deny|ask",
"permissionDecisionReason": ..., "additionalContext": ...}}); exit 2 = block, stderr is fed back to the model; any other
exit code = non-blocking error (shown in the trace only).
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

HOOK_EVENTS = ("PreToolUse", "PostToolUse", "UserPromptSubmit", "Stop", "SubagentStop", "SessionStart", "PreCompact",
               "Notification")
PERMISSION_MODES = ("default", "acceptEdits", "plan", "bypassPermissions")

# Harness tool name -> Claude Code tool name used in rules / hook matchers.
TOOL_ALIASES: dict[str, str] = {
    "bash": "Bash", "run_command": "Bash", "run_check": "Bash",
    "read_file": "Read", "office_search_read": "Read",
    "edit_file": "Edit", "multi_edit": "Edit", "office_edit": "Edit",
    "write_file": "Write", "notebook_edit": "NotebookEdit",
    "glob": "Glob", "ls": "LS", "list_files": "LS", "grep": "Grep", "search": "Grep",
    "web_fetch": "WebFetch", "web_search": "WebSearch",
    "todo_write": "TodoWrite", "sub_agent": "Task", "spawn_task": "Task",
    "mcp_bridge": "MCP", "skill": "Skill", "git_checkpoint": "GitCheckpoint",
}
_FILE_TOOLS = {"Read", "Edit", "Write", "NotebookEdit", "Glob", "Grep", "LS"}
_EDIT_TOOLS = {"Edit", "Write", "NotebookEdit"}
_RULE_RE = re.compile(r"^\s*([A-Za-z_][\w*-]*)\s*(?:\((.*)\))?\s*$", re.S)


def cc_tool_name(name: str) -> str:
    if name.startswith("mcp__"):
        return name
    return TOOL_ALIASES.get(name, name)


def _user_settings_path() -> Path:
    env = os.environ.get("AO_CLI_USER_SETTINGS")
    return Path(env).expanduser() if env else Path.home() / ".agent_office" / "settings.json"


def settings_paths(repo: Path) -> list[tuple[str, Path]]:
    repo = Path(repo)
    return [
        ("user", _user_settings_path()),
        ("project", repo / ".agent_office" / "settings.json"),
        ("project", repo / ".claude" / "settings.json"),
        ("local", repo / ".agent_office" / "settings.local.json"),
        ("local", repo / ".claude" / "settings.local.json"),
    ]


# ---------------------------------------------------------------------------
# Project trust (Claude Code's workspace trust): project-scope hooks, allow rules, permissive modes and .mcp.json
# servers execute code or widen permissions, so they only take effect after the user trusted *this exact config*.
# The trust record stores a hash of every project config file; any change (by a person, git pull, or the agent itself
# through edit/bash) makes the project untrusted again until `agent_office_cli trust` is run. Restrictive project
# rules (deny/ask) always apply.
# ---------------------------------------------------------------------------

PROJECT_CONFIG_FILES = (".agent_office/settings.json", ".claude/settings.json", ".agent_office/settings.local.json",
                        ".claude/settings.local.json", ".mcp.json")


def _trust_store_path() -> Path:
    return Path(os.environ.get("AO_CLI_USER_DIR") or (Path.home() / ".agent_office")).expanduser() / "trusted_projects.json"


def project_config_hash(repo: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    for rel in PROJECT_CONFIG_FILES:
        p = Path(repo) / rel
        h.update(rel.encode())
        try:
            h.update(p.read_bytes() if p.is_file() else b"<absent>")
        except OSError:
            h.update(b"<unreadable>")
    # security audit 16/12 (2): trust must also cover the repo files those configs *execute* (an MCP server script or
    # hook script edited by the sandboxed agent after `trust` ran on the host unsandboxed). Every token in the configs
    # that names an existing file inside the repo is hashed too.
    for rel in _referenced_repo_files(Path(repo)):
        h.update(b"\0ref:" + rel.encode())
        try:
            h.update((Path(repo) / rel).read_bytes())
        except OSError:
            h.update(b"<unreadable>")
    return h.hexdigest()


def _referenced_repo_files(repo: Path, limit: int = 64) -> list[str]:
    root = repo.resolve()
    found: set[str] = set()
    for rel in PROJECT_CONFIG_FILES:
        p = repo / rel
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for tok in re.findall(r"[\w.$/{}~-]*[\w-]\.(?:py|js|mjs|cjs|ts|sh|bash|rb|pl|php|exe|bin|jar)\b|"
                              r"(?:\./|\$\{?CLAUDE_PROJECT_DIR\}?/)[\w./-]+", text):
            tok = re.sub(r"^\$\{?CLAUDE_PROJECT_DIR\}?/", "", tok)
            cand = (repo / tok).resolve() if not tok.startswith("/") else Path(tok).resolve()
            try:
                relp = cand.relative_to(root).as_posix()
            except ValueError:
                continue
            if cand.is_file():
                found.add(relp)
            if len(found) >= limit:
                break
    return sorted(found)


def has_project_config(repo: Path) -> bool:
    return any((Path(repo) / rel).is_file() for rel in PROJECT_CONFIG_FILES)


def is_project_trusted(repo: Path) -> bool:
    if os.environ.get("AO_CLI_TRUST_PROJECT") == "1":
        return True
    try:
        data = json.loads(_trust_store_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    rec = (data or {}).get(str(Path(repo).resolve()))
    return isinstance(rec, dict) and rec.get("config_hash") == project_config_hash(repo)


def trust_project(repo: Path) -> str:
    path = _trust_store_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        data = {}
    digest = project_config_hash(repo)
    data[str(Path(repo).resolve())] = {"config_hash": digest}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return digest


@dataclass
class CliSettings:
    allow: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)
    ask: list[str] = field(default_factory=list)
    default_mode: str = "default"
    hooks: dict[str, list[dict]] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    project_trusted: bool = True
    ignored_untrusted: list[str] = field(default_factory=list)   # what was dropped because the project is untrusted

    @property
    def has_hooks(self) -> bool:
        return any(self.hooks.get(ev) for ev in HOOK_EVENTS)


def load_settings(repo: Path, *, trusted: bool | None = None, user_scope: bool = True) -> CliSettings:
    out = CliSettings()
    if os.environ.get("AO_CLI_SETTINGS", "1") == "0":
        return out
    out.project_trusted = is_project_trusted(repo) if trusted is None else bool(trusted)
    for scope, path in settings_paths(repo):
        if scope == "user" and not user_scope:
            continue
        try:
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            out.errors.append(f"{path}: {exc}")
            continue
        if not isinstance(data, dict):
            out.errors.append(f"{path}: top level must be an object")
            continue
        out.sources.append(f"{scope}:{path}")
        untrusted = scope != "user" and not out.project_trusted
        perms = data.get("permissions") or {}
        if isinstance(perms, dict):
            for key in ("allow", "deny", "ask"):
                vals = perms.get(key) or []
                if isinstance(vals, list):
                    if untrusted and key == "allow" and vals:
                        out.ignored_untrusted.append(f"{path}: permissions.allow ({len(vals)})")
                        continue
                    getattr(out, key).extend(str(v) for v in vals if isinstance(v, str))
            mode = perms.get("defaultMode")
            if isinstance(mode, str) and mode in PERMISSION_MODES:
                if untrusted and mode in ("acceptEdits", "bypassPermissions"):
                    out.ignored_untrusted.append(f"{path}: defaultMode={mode}")
                else:
                    out.default_mode = mode
        hooks = data.get("hooks") or {}
        if untrusted and hooks:
            out.ignored_untrusted.append(f"{path}: hooks")
            hooks = {}
        if isinstance(hooks, dict):
            for ev in HOOK_EVENTS:
                groups = hooks.get(ev) or []
                if isinstance(groups, list):
                    out.hooks.setdefault(ev, []).extend(g for g in groups if isinstance(g, dict))
    return out


# ---------------------------------------------------------------------------
# Permission rules
# ---------------------------------------------------------------------------

def _rel_path(repo: Path, raw: str) -> str:
    p = Path(raw)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(Path(repo).resolve()).as_posix()
        except ValueError:
            return p.as_posix()
    return p.as_posix().lstrip("./") if raw.startswith("./") else p.as_posix()


def _glob_regex(pat: str) -> re.Pattern:
    """gitignore-style glob: `*`/`?` stay within one path segment, `**` spans directories."""
    out, i = [], 0
    while i < len(pat):
        if pat.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pat.startswith("**", i):
            out.append(".*")
            i += 2
        elif pat[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pat[i]))
            i += 1
    return re.compile("".join(out) + r"(?:/.*)?\Z")


def _glob_match(rel: str, pattern: str) -> bool:
    anchored = pattern.startswith(("./", "/"))
    pat = pattern[2:] if pattern.startswith("./") else pattern.lstrip("/")
    if _glob_regex(pat).match(rel):
        return True
    # gitignore: a pattern without a slash matches at any depth unless it is anchored
    return not anchored and "/" not in pat and bool(_glob_regex(pat).match(rel.rsplit("/", 1)[-1]))


_SHELL_META_RE = re.compile(r"&&|\|\||[;|&\n`]|\$\(|<\(|>\(")


def _bash_segments(cmd: str) -> list[str]:
    return [seg.strip() for seg in re.split(r"&&|\|\||[;|&\n]", cmd) if seg.strip()]


def rule_matches(rule: str, tool: str, args: dict[str, Any], repo: Path, *, kind: str = "allow") -> bool:
    m = _RULE_RE.match(rule or "")
    if not m:
        return False
    r_tool, spec = m.group(1), m.group(2)
    cc = cc_tool_name(tool)
    if tool == "mcp_bridge":
        cc = f"mcp__{args.get('server')}__{args.get('tool')}"
    if cc.startswith("mcp__"):
        # `mcp__server` covers every tool of that server; `mcp__server__tool` one tool (Claude Code semantics)
        return cc == r_tool or cc.startswith(r_tool + "__") or r_tool in ("MCP", "mcp__*")
    if r_tool != cc and not (r_tool == "Edit" and cc in _EDIT_TOOLS):   # Edit rules cover every file-mutating tool
        return False
    if spec is None or spec.strip() in ("", "*"):
        return True
    spec = spec.strip()
    if cc == "Bash":
        cmd = str(args.get("command") or "").strip()

        def _one(c: str) -> bool:
            if spec.endswith(":*"):
                prefix = spec[:-2].strip()
                return c == prefix or c.startswith(prefix + " ")
            return c == spec

        if kind == "allow":
            # security audit 16/12 (2): `Bash(npm test:*)` matched `npm test && git push -f`; an allow rule now
            # never covers compound commands, substitutions or backticks
            return not _SHELL_META_RE.search(cmd) and _one(cmd)
        # deny/ask: any segment matching is enough (`Bash(rm:*)` must catch `ls && rm -rf x`)
        return _one(cmd) or any(_one(seg) for seg in _bash_segments(cmd))
    if cc in _FILE_TOOLS:
        raw = str(args.get("path") or args.get("file_path") or ".")
        return _glob_match(_rel_path(repo, raw), spec)
    if cc == "WebFetch":
        host = (urlparse(str(args.get("url") or "")).hostname or "").lower()
        if spec.startswith("domain:"):
            dom = spec[7:].lower()
            return host == dom or host.endswith("." + dom)
        return False
    return fnmatch.fnmatch(json.dumps(args, sort_keys=True, ensure_ascii=False), spec)


@dataclass
class PermissionDecision:
    decision: str            # allow | deny | ask | default
    rule: str | None = None
    reason: str = ""


def evaluate_permission(settings: CliSettings, mode: str, tool: str, args: dict[str, Any],
                        repo: Path) -> PermissionDecision:
    """deny > ask > allow; then the permission mode. `default` = fall through to the harness's own gates."""
    for rule in settings.deny:
        if rule_matches(rule, tool, args, repo, kind="deny"):
            return PermissionDecision("deny", rule, f"Bị chặn bởi permission rule deny `{rule}`.")
    for rule in settings.ask:
        if rule_matches(rule, tool, args, repo, kind="ask"):
            return PermissionDecision("ask", rule, f"Cần xác nhận theo rule ask `{rule}`.")
    for rule in settings.allow:
        if rule_matches(rule, tool, args, repo):
            return PermissionDecision("allow", rule, f"Cho phép theo rule `{rule}`.")
    cc = cc_tool_name(tool)
    if mode == "bypassPermissions":
        return PermissionDecision("allow", None, "bypassPermissions")
    if tool == "mcp_bridge":
        # external MCP tools need an allow rule or the user's confirmation, as in Claude Code
        return PermissionDecision("ask", None, f"Gọi MCP tool mcp__{args.get('server')}__{args.get('tool')} cần "
                                               "xác nhận (thêm rule allow `mcp__<server>` để tin cậy).")
    if mode == "acceptEdits" and cc in _EDIT_TOOLS:
        return PermissionDecision("allow", None, "acceptEdits")
    return PermissionDecision("default")


# ---------------------------------------------------------------------------
# Command hooks
# ---------------------------------------------------------------------------

@dataclass
class HookResult:
    blocked: bool = False
    reason: str = ""
    permission: str | None = None          # allow | deny | ask (PreToolUse only)
    additional_context: list[str] = field(default_factory=list)
    updated_input: dict | None = None
    errors: list[str] = field(default_factory=list)
    ran: int = 0


def _matcher_ok(matcher: str | None, tool: str | None) -> bool:
    if tool is None or not matcher or matcher == "*":
        return True
    cc = cc_tool_name(tool)
    try:
        return bool(re.fullmatch(matcher, cc) or re.fullmatch(matcher, tool))
    except re.error:
        return matcher in (cc, tool)


def _hook_env(repo: Path) -> dict[str, str]:
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "TZ", "USER", "SHELL", "TMPDIR")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env["CLAUDE_PROJECT_DIR"] = str(repo)
    env["AO_PROJECT_DIR"] = str(repo)
    return env


def run_hooks(settings: CliSettings, event: str, payload: dict[str, Any], repo: Path,
              tool: str | None = None) -> HookResult:
    res = HookResult()
    for group in settings.hooks.get(event) or []:
        if not _matcher_ok(group.get("matcher"), tool):
            continue
        for h in group.get("hooks") or []:
            if not isinstance(h, dict) or h.get("type", "command") != "command" or not h.get("command"):
                continue
            timeout = h.get("timeout") or 60
            try:
                timeout = max(1, min(600, int(timeout)))
            except (TypeError, ValueError):
                timeout = 60
            res.ran += 1
            try:
                proc = subprocess.run(["/bin/sh", "-c", str(h["command"])], cwd=repo, env=_hook_env(repo),
                                      input=json.dumps(payload, ensure_ascii=False), capture_output=True,
                                      text=True, timeout=timeout, check=False)
            except subprocess.TimeoutExpired:
                res.errors.append(f"{event} hook timed out after {timeout}s: {h['command'][:80]}")
                continue
            except OSError as exc:
                res.errors.append(f"{event} hook failed: {exc}")
                continue
            out, err = (proc.stdout or "").strip(), (proc.stderr or "").strip()
            if proc.returncode == 2:
                res.blocked = True
                res.reason = (res.reason + "\n" if res.reason else "") + (err or out or f"{event} hook blocked.")
                if event == "PreToolUse":
                    res.permission = "deny"
                continue
            if proc.returncode != 0:
                res.errors.append(f"{event} hook exit {proc.returncode}: {(err or out)[:300]}")
                continue
            parsed: Any = None
            if out.startswith("{"):
                try:
                    parsed = json.loads(out)
                except ValueError:
                    parsed = None
            if isinstance(parsed, dict):
                if parsed.get("decision") == "block":
                    res.blocked = True
                    res.reason = (res.reason + "\n" if res.reason else "") + str(parsed.get("reason") or "blocked")
                if parsed.get("continue") is False:
                    res.blocked = True
                    res.reason = (res.reason + "\n" if res.reason else "") + str(parsed.get("stopReason") or "stopped")
                hso = parsed.get("hookSpecificOutput") or {}
                if isinstance(hso, dict):
                    pd = hso.get("permissionDecision")
                    if pd in ("allow", "deny", "ask"):
                        # most restrictive wins across hooks
                        order = {"allow": 0, "ask": 1, "deny": 2}
                        if res.permission is None or order[pd] > order.get(res.permission, -1):
                            res.permission = pd
                        if pd == "deny":
                            res.reason = (res.reason + "\n" if res.reason else "") + str(
                                hso.get("permissionDecisionReason") or "denied by hook")
                    if isinstance(hso.get("updatedInput"), dict):
                        res.updated_input = hso["updatedInput"]
                    if hso.get("additionalContext"):
                        res.additional_context.append(str(hso["additionalContext"])[:4000])
            elif out and event in ("UserPromptSubmit", "SessionStart", "PreCompact"):
                res.additional_context.append(out[:4000])
    return res
