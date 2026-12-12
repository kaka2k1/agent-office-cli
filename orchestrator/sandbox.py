"""Process isolation for agent runs (no root needed).

Layer 1 (always, ClaudeRunner): scrubbed environment (allowlist of variables, never ``AO_OPERATOR*``/``AO_DB``)
and ``HOME`` = a per-task agent home ``<workspaces>/.agent-home/task-N`` (symlinks only ``.claude``,
``.claude.json``, ``.gitconfig`` so Claude Code stays logged in). ``~/.config/agent_office`` then resolves to an
empty dir. This is NOT a security boundary by itself (absolute paths still work); the policy layer denies
commands referencing the token path / DB / ``/proc/*/environ``.

Layer 2 (``AO_SANDBOX=bwrap`` or ``auto``): bubblewrap around the whole Claude Code process:
  * ``/`` read-only, private ``/tmp``, own PID namespace (``/proc/<server>/environ`` invisible);
  * hidden (empty tmpfs / /dev/null): operator token dir, orchestrator ``data/`` (SQLite DB), other task
    workspaces, ``~/.ssh``, ``~/.aws``, ``~/.kaggle``, ``~/.netrc``, ``~/.config/agent_office``;
  * writable: this task's workspace, its agent home, ``~/.claude`` and ``~/.claude.json`` (Claude Code state);
  * network is shared (Claude needs the API and the orchestrator hook), BUT for profiles with
    ``sandbox.network: none|allowlist`` every approved Bash command is rewritten by the hook to run in a
    nested ``bwrap --unshare-net`` (loopback only, no route to devices/LAN/internet). Host services on
    127.0.0.1 are NOT reachable from inside (separate netns): run simulators/brokers inside the command.
``AO_SANDBOX=bwrap``: fail closed if bubblewrap is missing/unusable. ``auto``: use it when available, else log a
clear warning and run with layer 1 only. ``off`` (default): layer 1 only.
"""
from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
from pathlib import Path

from .operator_auth import token_file

ROOT = Path(__file__).resolve().parent.parent

ENV_KEEP = {"PATH", "LANG", "LANGUAGE", "TERM", "TZ", "USER", "LOGNAME", "SHELL", "TMPDIR", "COLORTERM",
            "http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY",
            "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS", "VIRTUAL_ENV"}
ENV_KEEP_PREFIX = ("LC_", "ANTHROPIC_", "CLAUDE_CODE_", "CLAUDE_CONFIG_DIR", "DISABLE_", "OLLAMA_")
HOME_LINKS = (".claude", ".claude.json", ".gitconfig")


class SandboxUnavailable(RuntimeError):
    pass


def mode() -> str:
    m = os.environ.get("AO_SANDBOX", "off").strip().lower()
    return m if m in ("off", "auto", "bwrap") else "bwrap"  # unknown value -> strictest


@functools.lru_cache(maxsize=1)
def bwrap_usable() -> tuple[bool, str]:
    exe = shutil.which("bwrap")
    if not exe:
        return False, "không tìm thấy `bwrap` (cài gói bubblewrap)"
    try:
        p = subprocess.run([exe, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-pid",
                            "--unshare-net", "--die-with-parent", "true"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"bwrap không chạy được: {exc}"
    if p.returncode != 0:
        return False, f"bwrap bị chặn (user namespace?): {p.stderr.strip()[:200]}"
    return True, exe


def real_home() -> Path:
    return Path(os.environ.get("AO_REAL_HOME") or Path.home())


def agent_home(workspaces: Path, tid: int) -> Path:
    home = Path(workspaces) / ".agent-home" / f"task-{tid}"
    home.mkdir(parents=True, exist_ok=True)
    (home / ".config").mkdir(exist_ok=True)
    rh = real_home()
    for name in HOME_LINKS:
        src, dst = rh / name, home / name
        if src.exists() and not dst.exists() and not dst.is_symlink():
            dst.symlink_to(src)
    return home


def scrubbed_env(home: Path | None, base: dict | None = None, **extra: str) -> dict:
    base = os.environ if base is None else base
    env = {k: v for k, v in base.items()
           if (k in ENV_KEEP or k.startswith(ENV_KEEP_PREFIX)) and not k.upper().startswith("AO_")}
    if home is not None:
        env.update(HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"), XDG_CACHE_HOME=str(home / ".cache"))
    env["DISABLE_AUTOUPDATER"] = "1"
    env.update(extra)
    return env


def hidden_dirs(workspaces: Path) -> list[Path]:
    rh = real_home()
    cands = [token_file().parent, rh / ".config" / "agent_office", ROOT / "data", Path(workspaces),
             rh / ".ssh", rh / ".aws", rh / ".kaggle", rh / ".gnupg"]
    if os.environ.get("AO_DB"):
        cands.append(Path(os.environ["AO_DB"]).parent)
    out = []
    for c in cands:
        c = c.resolve() if c.exists() else c
        too_broad = c in (Path("/"), rh.resolve()) or c in ROOT.parents  # would hide the system/home/repo
        if c.is_dir() and not too_broad and c not in out:
            out.append(c)
    return out


def hidden_files() -> list[Path]:
    rh = real_home()
    out = [p for p in (rh / ".netrc", token_file()) if p.is_file()]
    if os.environ.get("AO_DB") and Path(os.environ["AO_DB"]).is_file():
        out.append(Path(os.environ["AO_DB"]))
    return out


def wrap_agent(cmd: list[str], workspace: Path, home: Path, workspaces: Path, exe: str = "bwrap") -> list[str]:
    ws, home = Path(workspace).resolve(), Path(home).resolve()
    args = [exe, "--die-with-parent", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
            "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
    for d in hidden_dirs(workspaces):
        args += ["--tmpfs", str(d)]
    for f in hidden_files():
        args += ["--ro-bind", "/dev/null", str(f)]
    binds = [ws, home]
    rh = real_home()
    for name in (".claude", ".claude.json"):
        p = rh / name
        if p.exists():
            binds.append(p.resolve())
    for b in binds:
        args += ["--bind", str(b), str(b)]
    args += ["--chdir", str(ws), "--"]
    return args + list(cmd)


def bash_wrap_prefix(workspace: Path, exe: str = "bwrap") -> list[str]:
    """Nested sandbox for one Bash command: no network (loopback only), workspace writable."""
    ws = str(Path(workspace).resolve())
    return [exe, "--die-with-parent", "--unshare-net", "--unshare-pid", "--ro-bind", "/", "/", "--dev", "/dev",
            "--proc", "/proc", "--tmpfs", "/tmp", "--bind", ws, ws, "--chdir", ws, "--"]


def wrap_bash_command(prefix: list[str], command: str) -> str:
    import shlex
    return shlex.join([*prefix, "bash", "-c", command])


def profile_net_isolated(profile: dict) -> bool:
    return str((profile.get("sandbox") or {}).get("network", "open")).lower() in ("none", "allowlist")


def prepare_agent_run(cmd: list[str], workspace: Path, workspaces: Path, tid: int, profile: dict,
                      **extra: str) -> tuple[list[str], dict, str]:
    """Returns (argv, env, note). Raises SandboxUnavailable when AO_SANDBOX=bwrap cannot be honoured."""
    use_home = os.environ.get("AO_AGENT_HOME", "1") != "0"
    home = agent_home(workspaces, tid) if use_home else None
    env = scrubbed_env(home, **extra)
    m = mode()
    if m == "off":
        return cmd, env, "Cô lập: env đã lọc" + (", HOME riêng" if home else "") + " (AO_SANDBOX=off, chưa có bwrap)"
    ok, info = bwrap_usable()
    if not ok:
        if m == "bwrap":
            raise SandboxUnavailable(f"AO_SANDBOX=bwrap nhưng {info}. Cài bubblewrap hoặc đặt AO_SANDBOX=auto/off.")
        return cmd, env, f"CẢNH BÁO: AO_SANDBOX=auto nhưng {info}; chạy KHÔNG có sandbox OS (chỉ env lọc + policy)"
    if home is None:
        home = agent_home(workspaces, tid)
        env = scrubbed_env(home, **extra)
    note = "Cô lập: bwrap (token/DB/workspace khác bị ẩn, / chỉ đọc, PID ns riêng)"
    if profile_net_isolated(profile):
        env["AO_BASH_WRAP"] = json.dumps(bash_wrap_prefix(workspace, info))
        note += "; lệnh Bash chạy trong netns riêng (không mạng)"
    return wrap_agent(cmd, workspace, home, workspaces, info), env, note
