"""Version management, non-blocking update check, SHA-256 verified update, and cross-platform doctor."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

CLI_VERSION = "0.2.10"
DEFAULT_REPO = os.environ.get("AO_CLI_UPDATE_REPO", "kaka2k1/agent-office-cli").strip() or "kaka2k1/agent-office-cli"
CACHE_TTL_S = 12 * 3600


def state_home() -> Path:
    base = Path(os.environ.get("AO_CLI_HOME") or (Path.home() / ".agent-office"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def parse_semver(raw: str) -> tuple[int, int, int] | None:
    m = re.search(r"v?(\d+)\.(\d+)\.(\d+)", str(raw or "").strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def is_newer_version(latest: str, current: str = CLI_VERSION) -> bool:
    lv = parse_semver(latest)
    cv = parse_semver(current)
    return bool(lv and cv and lv > cv)


def _fetch_json(url: str, timeout_s: float = 2.5) -> dict[str, Any] | None:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"agent-office-cli/{CLI_VERSION}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None


def fetch_latest_release(repo: str = DEFAULT_REPO, *, timeout_s: float = 2.5) -> dict[str, Any] | None:
    url = os.environ.get("AO_CLI_UPDATE_URL") or f"https://api.github.com/repos/{repo}/releases/latest"
    data = _fetch_json(url, timeout_s=timeout_s)
    if not isinstance(data, dict):
        return None
    tag = str(data.get("tag_name") or data.get("version") or "").strip()
    if not tag:
        return None
    assets = {}
    for a in data.get("assets") or []:
        if isinstance(a, dict) and a.get("name") and a.get("browser_download_url"):
            assets[str(a["name"])] = str(a["browser_download_url"])
    return {
        "tag": tag,
        "version": tag.lstrip("v"),
        "html_url": str(data.get("html_url") or f"https://github.com/{repo}/releases/tag/{tag}"),
        "assets": assets,
        "checked_at": time.time(),
    }


def check_for_update(*, force: bool = False, repo: str = DEFAULT_REPO) -> dict[str, Any] | None:
    """Return latest release info if a newer version exists; uses 12h cache and never raises."""
    if not force and os.environ.get("AO_CLI_NO_UPDATE_CHECK", "0").strip() == "1":
        return None
    cache_path = state_home() / "update_check.json"
    info: dict[str, Any] | None = None
    if not force and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and (time.time() - float(cached.get("checked_at") or 0)) < CACHE_TTL_S:
                info = cached
        except (OSError, ValueError):
            info = None
    if info is None:
        info = fetch_latest_release(repo=repo, timeout_s=2.0 if not force else 6.0)
        if info is not None:
            try:
                cache_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
            except OSError:
                pass
    if info and is_newer_version(str(info.get("version") or ""), CLI_VERSION):
        return info
    return None


def maybe_print_update_notice(*, quiet: bool = False) -> None:
    if quiet or os.environ.get("AO_CLI_NO_UPDATE_CHECK", "0").strip() == "1":
        return
    info = check_for_update(force=False)
    if not info:
        return
    ver = info["version"]
    print(
        f"[agent_office_cli] New version available: v{ver} (current: v{CLI_VERSION}). "
        f"Run `agent_office_cli update` or `npx --yes github:{DEFAULT_REPO}#v{ver}`.",
        file=sys.stderr,
    )


def verify_sha256_file(path: Path, expected_hex: str) -> bool:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_hex.strip().lower()


def parse_sha256sums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            out[Path(parts[-1].lstrip("*")).name] = parts[0].lower()
    return out


def run_update_command(argv: list[str] | None = None) -> int:
    """Check GitHub Releases, verify SHA256SUMS.txt, and upgrade the installed Python package."""
    args = list(argv or [])
    check_only = "--check" in args
    repo = DEFAULT_REPO
    print(f"agent_office_cli v{CLI_VERSION} — checking updates from {repo}...")
    info = fetch_latest_release(repo=repo, timeout_s=8.0)
    if not info:
        print("Could not reach release metadata (offline or no published release yet).", file=sys.stderr)
        return 1
    latest = info["version"]
    if not is_newer_version(latest, CLI_VERSION):
        print(f"Already up to date (v{CLI_VERSION}).")
        return 0
    print(f"New release found: v{latest} ({info['html_url']})")
    if check_only:
        return 0

    assets = info.get("assets") or {}
    whl_name = next((n for n in sorted(assets) if n.endswith(".whl")), None)
    sums_url = assets.get("SHA256SUMS.txt")
    if not whl_name or not sums_url:
        print(
            "Release does not include both a .whl and SHA256SUMS.txt; refusing unverified auto-install.\n"
            f"Manual pinned update: npx --yes --ignore-scripts github:{repo}#v{latest}",
            file=sys.stderr,
        )
        return 2

    with tempfile.TemporaryDirectory(prefix="ao_update_") as td:
        tmp = Path(td)
        sums_path = tmp / "SHA256SUMS.txt"
        whl_path = tmp / whl_name
        try:
            urllib.request.urlretrieve(sums_url, sums_path)
            urllib.request.urlretrieve(assets[whl_name], whl_path)
        except (urllib.error.URLError, OSError) as exc:
            print(f"Download failed: {exc}", file=sys.stderr)
            return 2

        sums = parse_sha256sums(sums_path.read_text(encoding="utf-8", errors="replace"))
        expected = sums.get(whl_name)
        if not expected or not verify_sha256_file(whl_path, expected):
            print(f"SECURITY ABORT: SHA-256 verification failed for {whl_name}!", file=sys.stderr)
            return 3

        print(f"SHA-256 verified ({expected[:16]}...). Installing {whl_name}...")
        uv_bin = shutil.which("uv")
        if uv_bin:
            cmd = [uv_bin, "pip", "install", "--python", sys.executable, "--upgrade", str(whl_path)]
        else:
            cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "--no-deps", str(whl_path)]
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            print("Package upgrade failed.", file=sys.stderr)
            return proc.returncode
        print(f"Successfully updated agent_office_cli to v{latest}!")
        return 0


def key_exchange(url: str) -> str:
    """How the connection to `url` agrees on its key, as Cloudflare saw it: "X25519MLKEM768", "X25519", or "" when unknown."""
    if not url.startswith("https://"):
        return ""
    try:
        with urllib.request.urlopen(urllib.request.Request("/".join(url.split("/")[:3]) + "/cdn-cgi/trace", headers={"User-Agent": f"agent-office-cli/{CLI_VERSION}"}), timeout=4.0) as r:
            m = re.search(r"^kex=([A-Za-z0-9]{1,40})$", r.read(4096).decode("ascii", "replace"), re.M)
            return m.group(1) if m else ""
    except Exception:
        return ""


def post_quantum_line(url: str) -> str:
    kex, lib = key_exchange(url), ssl.OPENSSL_VERSION
    if "MLKEM" in kex:
        return f"yes ({kex})"
    if ssl.OPENSSL_VERSION_INFO < (3, 5):
        return f"NO ({lib}; needs 3.5 or newer: uv tool install --managed-python --python 3.12 --force …)"
    return f"NO (the server chose {kex})" if kex else f"supported ({lib}); this address does not tell which one it uses"


def run_doctor_command() -> int:
    """Print cross-platform security, sandbox, and runtime readiness diagnostics."""
    is_win = sys.platform == "win32"
    bwrap = shutil.which("bwrap")
    docker = shutil.which("docker")
    wsl = shutil.which("wsl") if is_win else None
    uv_bin = shutil.which("uv")
    sandbox_env = os.environ.get("AO_CLI_SANDBOX", "bwrap (default fail-closed)")
    try:
        from . import cli_auth
        gateway = (cli_auth.load_credentials() or {}).get("gateway_url", "")
    except Exception:
        gateway = ""
    ollama_url = os.environ.get("AO_OLLAMA_URL") or os.environ.get("AO_CLI_OLLAMA_URL") or "http://127.0.0.1:11434"

    print(f"agent_office_cli version : v{CLI_VERSION}")
    print(f"Platform                 : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python                   : {sys.version.split()[0]} ({sys.executable})")
    print(f"uv available             : {uv_bin or 'no'}")
    print(f"AO_CLI_SANDBOX           : {sandbox_env}")
    if is_win:
        print(f"WSL2 available           : {wsl or 'no (recommended for bwrap sandbox)'}")
        print(f"Docker available         : {docker or 'no'}")
        from . import cli_windows
        print(f"Commands run with        : {cli_windows.shell()}")
        print("Windows security note    : no sandbox on native Windows; every command waits for your yes. Use WSL2 for projects you do not trust.")
    else:
        print(f"bubblewrap (bwrap)       : {bwrap or 'MISSING (install bubblewrap for OS sandbox!)'}")
        print(f"Docker available         : {docker or 'no'}")
    print(f"LLM endpoint             : {ollama_url}")
    llm_state = "MAINTENANCE / OFFLINE — Model đang bảo trì, vui lòng chờ"
    try:
        from .cli_model import check_maintenance
        m_msg = check_maintenance()
        if m_msg:
            llm_state = f"MAINTENANCE — {m_msg}"
        else:
            for probe in ("/health", "/api/tags"):
                try:
                    req = urllib.request.Request(f"{ollama_url.rstrip('/')}{probe}", headers={"User-Agent": f"agent-office-cli/{CLI_VERSION}"})
                    with urllib.request.urlopen(req, timeout=2.0) as resp:
                        if 200 <= resp.status < 300:
                            llm_state = f"ONLINE (ready via {probe})"
                            break
                except Exception:
                    continue
    except Exception:
        pass
    print(f"LLM status               : {llm_state}")
    print(f"Post-quantum key exchange: {post_quantum_line(gateway or ollama_url)}")
    info = check_for_update(force=True)
    if info:
        print(f"Update status            : v{info['version']} available (run `agent_office_cli update`)")
    else:
        print(f"Update status            : up to date (or offline) — repo {DEFAULT_REPO}")
    return 0
