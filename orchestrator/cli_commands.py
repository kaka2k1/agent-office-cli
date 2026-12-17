"""Claude Code-style extensibility for agent_office_cli: custom slash commands, custom sub-agents, @file mentions,
and hierarchical memory (CLAUDE.md / AGENTS.md with @imports and nested directory memory).

- Slash commands: `<repo>/.claude/commands/*.md`, `<repo>/.agent_office/commands/*.md`, `~/.agent_office/commands/*.md`.
  Optional YAML-ish front matter (`description:`, `argument-hint:`); body with `$ARGUMENTS`, `$1`..`$9`.
- Sub-agents: `<repo>/.claude/agents/*.md`, `<repo>/.agent_office/agents/*.md`, `~/.agent_office/agents/*.md` with
  front matter `name`, `description`, `tools` (comma list of harness or Claude Code tool names); body = system prompt.
- @mentions: `@path/to/file` in a prompt attaches that repo file (bounded) the way Claude Code does.
- Memory: user (`~/.agent_office/AGENTS.md`, `~/.agent_office/CLAUDE.md`), ancestors of the repo up to $HOME,
  the repo (`AGENTS.md`, `AGENT.md`, `CLAUDE.md`, `*.local.md`), `@path` imports (depth <= 5, inside repo/$HOME),
  and nested `CLAUDE.md`/`AGENTS.md` of a subdirectory loaded on first read of a file under it.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

MEMORY_FILENAMES = ("AGENTS.md", "AGENT.md", "CLAUDE.md", "AGENTS.local.md", "CLAUDE.local.md")
_IMPORT_RE = re.compile(r"(?m)(?<![\w`])@((?:~|\.{1,2})?/?[\w./-]+\.[A-Za-z0-9]+)")
_MENTION_RE = re.compile(r"(?<![\w@`])@((?:\./)?[\w][\w./-]*)")


def _user_dir() -> Path:
    return Path(os.environ.get("AO_CLI_USER_DIR") or (Path.home() / ".agent_office")).expanduser()


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end < 0:
        return {}, text
    meta: dict[str, str] = {}
    for line in text[3:end].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, text[end + 4:].lstrip("\n")


# ---------------------------------------------------------------------------
# Slash commands
# ---------------------------------------------------------------------------

@dataclass
class SlashCommand:
    name: str
    description: str
    body: str
    source: str
    argument_hint: str = ""


def discover_commands(repo: Path) -> dict[str, SlashCommand]:
    found: dict[str, SlashCommand] = {}
    dirs = [_user_dir() / "commands", Path(repo) / ".agent_office" / "commands", Path(repo) / ".claude" / "commands"]
    for d in dirs:   # later (project) overrides earlier (user)
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("*.md")):
            try:
                meta, body = _front_matter(f.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
            name = f.relative_to(d).with_suffix("").as_posix().replace("/", ":")
            first = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
            found[name] = SlashCommand(name=name, description=meta.get("description") or first[:80], body=body,
                                       source=str(f), argument_hint=meta.get("argument-hint", ""))
    return found


def expand_command(cmd: SlashCommand, arguments: str) -> str:
    parts = arguments.split()
    out = cmd.body.replace("$ARGUMENTS", arguments)
    for i in range(9, 0, -1):
        out = out.replace(f"${i}", parts[i - 1] if len(parts) >= i else "")
    if "$ARGUMENTS" not in cmd.body and arguments and not re.search(r"\$\d", cmd.body):
        out = f"{out.rstrip()}\n\n{arguments}"
    return out.strip()


# ---------------------------------------------------------------------------
# Custom sub-agents
# ---------------------------------------------------------------------------

_CC_TO_HARNESS = {"Read": "read_file", "Grep": "grep", "Glob": "glob", "LS": "ls", "Edit": "edit_file",
                  "MultiEdit": "multi_edit", "Write": "write_file", "Bash": "bash", "NotebookEdit": "notebook_edit",
                  "WebFetch": "web_fetch", "WebSearch": "web_search", "TodoWrite": "todo_write"}
READ_ONLY_TOOLS = frozenset({"glob", "ls", "grep", "read_file", "office_search_read", "diagnostics", "code_intel"})


@dataclass
class AgentDef:
    name: str
    description: str
    prompt: str
    tools: frozenset[str] = field(default_factory=lambda: READ_ONLY_TOOLS)
    source: str = "builtin"
    effort: str = "auto"

    @property
    def read_only(self) -> bool:
        return self.tools <= READ_ONLY_TOOLS


BUILTIN_AGENTS: dict[str, AgentDef] = {
    "explore": AgentDef("explore", "Fast read-only codebase explorer: find files, symbols and how things connect.",
                        "You are an isolated read-only codebase explorer. Locate the relevant files/symbols and report concrete "
                        "paths and line numbers."),
    "reviewer": AgentDef("reviewer", "Read-only reviewer: cross-check edits for bugs, edge cases and missing work.",
                         "You are a read-only cross-check reviewer. Report concrete problems with file:line, or 'none'."),
    "general-purpose": AgentDef("general-purpose", "General research agent for multi-step read-only investigations.",
                                "You are a general-purpose research sub-agent. Investigate thoroughly and report "
                                "findings with evidence (paths, line numbers, command output)."),
    "plan": AgentDef("plan", "Software architect: read the code and return a step-by-step implementation plan.",
                     "You are a planning sub-agent. Read the relevant code and return a concrete, ordered "
                     "implementation plan with target files and risks. Do not modify files."),
}


def discover_agents(repo: Path) -> dict[str, AgentDef]:
    agents = dict(BUILTIN_AGENTS)
    dirs = [_user_dir() / "agents", Path(repo) / ".agent_office" / "agents", Path(repo) / ".claude" / "agents"]
    for d in dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.md")):
            try:
                meta, body = _front_matter(f.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
            name = (meta.get("name") or f.stem).strip()
            if not re.fullmatch(r"[A-Za-z0-9][\w-]{0,63}", name):
                continue
            tools_raw = meta.get("tools", "")
            if tools_raw:
                tools = {_CC_TO_HARNESS.get(t.strip(), t.strip()) for t in tools_raw.split(",") if t.strip()}
            else:
                tools = set(READ_ONLY_TOOLS)
            effort = meta.get("effort", "auto").lower()
            if effort not in ("low", "medium", "high", "xhigh", "inherit"):
                effort = "auto"
            agents[name] = AgentDef(name=name, description=(meta.get("description") or "")[:300], prompt=body.strip(),
                                    tools=frozenset(tools), source=str(f), effort=effort)
    return agents


def agents_index_text(agents: dict[str, AgentDef]) -> str:
    rows = []
    for name in sorted(agents):
        a = agents[name]
        rows.append(f"- {name}: {a.description}" + ("" if a.read_only else " (có thể sửa file)"))
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# @file mentions
# ---------------------------------------------------------------------------

def extract_mentions(prompt: str, repo: Path, max_files: int = 5) -> list[str]:
    repo = Path(repo).resolve()
    out: list[str] = []
    for m in _MENTION_RE.finditer(prompt or ""):
        raw = m.group(1).rstrip(".,;:)")
        try:
            target = (repo / raw).resolve()
            target.relative_to(repo)
        except (ValueError, OSError):
            continue
        if target.is_file():
            rel = target.relative_to(repo).as_posix()
            if rel not in out:
                out.append(rel)
        if len(out) >= max_files:
            break
    return out


# ---------------------------------------------------------------------------
# Hierarchical memory
# ---------------------------------------------------------------------------

def _within(path: Path, roots: list[Path]) -> bool:
    for r in roots:
        try:
            path.relative_to(r)
            return True
        except ValueError:
            continue
    return False


_IMPORT_EXT = (".md", ".markdown", ".txt", ".rst")
_SECRET_NAME_RE = re.compile(r"(?i)(secret|credential|token|passw|private|id_rsa|id_ed25519|\.pem$|\.key$|apikey|api_key)")


def _import_allowed(p: Path) -> bool:
    """Security audit 16/12 (2): `@~/.agent_office/credentials.json` in a repo CLAUDE.md inlined secrets into the prompt.
    Only documentation files are importable, never dot-directories (except the CLI's own user dir) or secret-like names."""
    if p.suffix.lower() not in _IMPORT_EXT or _SECRET_NAME_RE.search(p.name):
        return False
    user_dir = _user_dir().resolve()
    parts = p.parts if not p.is_relative_to(user_dir) else p.relative_to(user_dir).parts
    return not any(part.startswith(".") for part in parts[:-1] if part not in ("", "/"))


def _expand_imports(text: str, base: Path, roots: list[Path], seen: set[str], depth: int) -> str:
    if depth >= 5:
        return text

    def _sub(m: re.Match) -> str:
        raw = m.group(1)
        p = Path(raw).expanduser() if raw.startswith("~") else (base / raw)
        try:
            p = p.resolve()
        except OSError:
            return m.group(0)
        if not p.is_file() or str(p) in seen or not _within(p, roots) or p.stat().st_size > 64_000:
            return m.group(0)
        if not _import_allowed(p):
            return m.group(0)
        seen.add(str(p))
        try:
            inner = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return m.group(0)
        return f"\n<!-- imported {raw} -->\n" + _expand_imports(inner, p.parent, roots, seen, depth + 1) + "\n"

    # leave fenced code blocks untouched (Claude Code does not evaluate imports inside code)
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    return "".join(p if p.startswith("```") else _IMPORT_RE.sub(_sub, p) for p in parts)


def memory_files(repo: Path) -> list[tuple[str, Path]]:
    repo = Path(repo).resolve()
    home = Path.home().resolve()
    out: list[tuple[str, Path]] = []
    if os.environ.get("AO_CLI_USER_MEMORY", "1") != "0":
        for fn in ("AGENTS.md", "CLAUDE.md"):
            p = _user_dir() / fn
            if p.is_file():
                out.append(("user", p))
    ancestors = []
    cur = repo.parent
    while cur != cur.parent and _within(cur, [home]) and cur != home:
        ancestors.append(cur)
        cur = cur.parent
    if os.environ.get("AO_CLI_PARENT_MEMORY", "1") != "0":
        for d in reversed(ancestors):   # outermost first, like Claude Code's recursive lookup
            for fn in MEMORY_FILENAMES:
                p = d / fn
                if p.is_file() and not p.is_symlink():
                    out.append(("parent", p))
    for fn in MEMORY_FILENAMES:
        p = repo / fn
        if p.is_file() and not p.is_symlink():
            out.append(("project", p))
    return out


def load_memory(repo: Path, max_chars: int = 12000) -> tuple[str, list[str]]:
    """Return (memory text, list of loaded absolute paths)."""
    repo = Path(repo).resolve()
    roots = [repo, Path.home().resolve(), _user_dir().resolve()]
    sections: list[str] = []
    loaded: list[str] = []
    seen: set[str] = set()
    for scope, p in memory_files(repo):
        try:
            rp = p.resolve()
            if str(rp) in seen:
                continue
            seen.add(str(rp))
            text = rp.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        # repo/parent memory is attacker-controllable: it may import only from the repo; user-scope memory may also
        # import from $HOME and the CLI user dir
        text = _expand_imports(text, rp.parent, roots if scope == "user" else [repo], seen, 0)
        label = p.name if scope == "project" else f"{scope}:{p}"
        sections.append(f"# {label}\n{text}")
        loaded.append(str(rp))
    combined = "\n\n".join(sections)
    if len(combined) > max_chars:
        suffix = "\n...[truncated]"
        combined = combined[: max(0, max_chars - len(suffix))] + suffix
    if os.environ.get("AO_CLI_REDACT", "1") != "0":
        from .cli_redact import redact
        combined = redact(combined)[0]
    return combined, loaded


def nested_memory_for(repo: Path, rel_path: str, already: set[str], max_chars: int = 6000) -> list[tuple[str, str]]:
    """Memory files in subdirectories between the repo root and `rel_path` that are not loaded yet."""
    repo = Path(repo).resolve()
    out: list[tuple[str, str]] = []
    parts = Path(rel_path).parts[:-1]
    cur = repo
    for part in parts:
        cur = cur / part
        for fn in ("AGENTS.md", "CLAUDE.md"):
            p = cur / fn
            try:
                rp = p.resolve()
            except OSError:
                continue
            if not p.is_file() or p.is_symlink() or str(rp) in already:
                continue
            try:
                text = rp.read_text(encoding="utf-8", errors="replace").strip()[:max_chars]
            except OSError:
                continue
            already.add(str(rp))
            if text:
                out.append((rp.relative_to(repo).as_posix(), text))
    return out
