"""Opt-in Computer Use (Linux GUI) and Playwright Web Control tools for Agent Office CLI.

Both tools are disabled by default and require explicit opt-in (--allow-computer, /computer on,
or AO_ALLOW_COMPUTER=1). All subprocess calls use shell=False with strict argument validation.
Browser navigation enforces SSRF protection (blocking private/metadata hosts unless
AO_BROWSER_ALLOW_LOCALHOST=1 is explicitly set for local dev servers).
"""
from __future__ import annotations

import atexit
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_SAFE_DISPLAY_RE = re.compile(r"^:\d+(?:\.\d+)?$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_+:-]{1,40}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

_BROWSER_ACTIONS = ("open", "snapshot", "click", "fill", "press", "scroll", "screenshot", "eval_text", "close")
_COMPUTER_ACTIONS = (
    "screenshot", "click", "double_click", "right_click", "move", "drag",
    "type", "key", "scroll", "window_list", "clipboard_get", "clipboard_set", "a11y_tree",
)


def default_allow_computer() -> bool:
    return os.environ.get("AO_ALLOW_COMPUTER", "0").strip() == "1"


def _safe_screenshot_path(repo: Path, requested: str | None, prefix: str) -> Path:
    shot_dir = (repo / ".ao_screenshots").resolve()
    shot_dir.mkdir(parents=True, exist_ok=True)
    raw = (requested or f"{prefix}_{int(time.time())}.png").strip()
    name = _SAFE_NAME_RE.sub("_", Path(raw).name).strip("._") or f"{prefix}_{int(time.time())}.png"
    if not name.lower().endswith(".png"):
        name += ".png"
    out = (shot_dir / name).resolve()
    if shot_dir not in out.parents:
        out = shot_dir / f"{prefix}_{int(time.time())}.png"
    return out


def _check_browser_url(url: str, ssrf_checker) -> tuple[bool, str]:
    u = (url or "").strip()
    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False, f"Invalid URL (only http/https allowed): {u}"
    host = (parsed.hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "::1") and os.environ.get("AO_BROWSER_ALLOW_LOCALHOST", "0").strip() == "1":
        return True, ""
    if ssrf_checker(u):
        return False, f"SSRF guard blocked URL: {u} (set AO_BROWSER_ALLOW_LOCALHOST=1 for local dev servers)"
    return True, ""


class BrowserSession:
    """Lazy, per-session Playwright Chromium controller."""

    def __init__(self) -> None:
        self._pw = None
        self._browser = None
        self._context = None
        self._page = None
        atexit.register(self.close)

    def _ensure_page(self):
        if self._page is not None and not self._page.is_closed():
            return self._page
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is not installed. Run: pip install playwright && playwright install chromium"
            ) from exc
        if self._pw is None:
            self._pw = sync_playwright().start()
        headless = os.environ.get("AO_BROWSER_HEADLESS", "1").strip() != "0"
        if self._browser is None:
            self._browser = self._pw.chromium.launch(headless=headless)
        if self._context is None:
            self._context = self._browser.new_context(viewport={"width": 1280, "height": 800})
        self._page = self._context.new_page()
        self._page.set_default_timeout(20000)
        return self._page

    def close(self) -> None:
        for obj_name in ("_page", "_context", "_browser"):
            obj = getattr(self, obj_name, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, obj_name, None)
        if self._pw is not None:
            try:
                self._pw.stop()
            except Exception:  # noqa: BLE001
                pass
            self._pw = None


_SNAPSHOT_JS = """() => {
  const els = [...document.querySelectorAll('a,button,input,textarea,select,[role=button],[role=link]')];
  const items = [];
  for (const el of els) {
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) continue;
    const tag = el.tagName.toLowerCase();
    const id = el.id ? '#' + el.id : '';
    const name = el.getAttribute('name') ? `[name="${el.getAttribute('name')}"]` : '';
    const aria = (el.getAttribute('aria-label') || '').trim();
    const text = (el.innerText || el.value || el.getAttribute('placeholder') || aria || '').trim().replace(/\\s+/g, ' ').slice(0, 80);
    const sel = id || (name ? tag + name : (aria ? `${tag}[aria-label="${aria.slice(0, 50)}"]` : tag));
    items.push({tag, selector: sel, text, href: (el.getAttribute('href') || '').slice(0, 120)});
    if (items.length >= 40) break;
  }
  const body = (document.body ? document.body.innerText : '').replace(/\\s+/g, ' ').trim().slice(0, 3000);
  return {url: location.href, title: document.title, elements: items, text_preview: body};
}"""


def run_browser_action(state: Any, args: dict[str, Any], ssrf_checker) -> dict[str, Any]:
    if not getattr(state, "allow_computer", False):
        return {
            "ok": False,
            "error": "Browser/computer control is disabled. Enable with --allow-computer, /computer on, or AO_ALLOW_COMPUTER=1.",
        }
    action = str(args.get("action") or "").strip().lower()
    if action not in _BROWSER_ACTIONS:
        return {"ok": False, "error": f"Unknown browser action '{action}'. Allowed: {', '.join(_BROWSER_ACTIONS)}"}

    sess: BrowserSession | None = getattr(state, "computer_runtime", None)
    if action == "close":
        if sess is not None:
            sess.close()
            state.computer_runtime = None
        return {"ok": True, "action": "close", "message": "Browser session closed."}

    if sess is None:
        sess = BrowserSession()
        state.computer_runtime = sess

    wait_ms = max(0, min(15000, int(args.get("wait_ms") or 500)))
    try:
        page = sess._ensure_page()
        if action == "open":
            url = str(args.get("url") or "").strip()
            ok_u, why = _check_browser_url(url, ssrf_checker)
            if not ok_u:
                return {"ok": False, "error": why}
            page.goto(url, wait_until="domcontentloaded")
            if wait_ms:
                page.wait_for_timeout(wait_ms)
            txt = (page.inner_text("body") or "")[:2000]
            return {"ok": True, "action": "open", "url": page.url, "title": page.title(), "text_preview": txt}

        if action == "snapshot":
            snap = page.evaluate(_SNAPSHOT_JS)
            return {"ok": True, "action": "snapshot", **snap}

        if action == "click":
            sel = str(args.get("selector") or "").strip()
            txt = str(args.get("text") or "").strip()
            if sel:
                page.locator(sel).first.click()
            elif txt:
                page.get_by_text(txt, exact=False).first.click()
            else:
                return {"ok": False, "error": "click requires 'selector' or 'text'."}
            if wait_ms:
                page.wait_for_timeout(wait_ms)
            return {"ok": True, "action": "click", "url": page.url, "title": page.title()}

        if action == "fill":
            sel = str(args.get("selector") or "").strip()
            val = str(args.get("text") or "")
            if not sel:
                return {"ok": False, "error": "fill requires 'selector'."}
            page.locator(sel).first.fill(val)
            if wait_ms:
                page.wait_for_timeout(wait_ms)
            return {"ok": True, "action": "fill", "selector": sel, "chars": len(val)}

        if action == "press":
            key = str(args.get("key") or "Enter").strip()
            sel = str(args.get("selector") or "").strip()
            if sel:
                page.locator(sel).first.press(key)
            else:
                page.keyboard.press(key)
            if wait_ms:
                page.wait_for_timeout(wait_ms)
            return {"ok": True, "action": "press", "key": key, "url": page.url}

        if action == "scroll":
            dy = max(-5000, min(5000, int(args.get("delta_y") or 600)))
            page.mouse.wheel(0, dy)
            if wait_ms:
                page.wait_for_timeout(wait_ms)
            return {"ok": True, "action": "scroll", "delta_y": dy}

        if action == "screenshot":
            out = _safe_screenshot_path(Path(state.repo), args.get("path"), "browser")
            page.screenshot(path=str(out), full_page=bool(args.get("full_page", False)))
            return {"ok": True, "action": "screenshot", "path": str(out), "url": page.url, "title": page.title()}

        if action == "eval_text":
            sel = str(args.get("selector") or "body").strip() or "body"
            txt = (page.locator(sel).first.inner_text() or "")[:6000]
            return {"ok": True, "action": "eval_text", "selector": sel, "text": txt}

    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "action": action, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    return {"ok": False, "error": f"Unhandled browser action: {action}"}


def _validate_coord(val: Any, name: str) -> tuple[int | None, str]:
    try:
        n = int(val)
    except (TypeError, ValueError):
        return None, f"Invalid coordinate {name}: {val!r}"
    if n < 0 or n > 10000:
        return None, f"Coordinate {name}={n} out of allowed bounds [0, 10000]"
    return n, ""


def _desktop_env(display_arg: str | None) -> tuple[dict[str, str] | None, str]:
    disp = (display_arg or os.environ.get("AO_COMPUTER_DISPLAY") or os.environ.get("DISPLAY") or ":0").strip()
    if not _SAFE_DISPLAY_RE.fullmatch(disp):
        return None, f"Invalid DISPLAY value: {disp!r}"
    env = dict(os.environ)
    env["DISPLAY"] = disp
    return env, ""


def encode_image_base64(path: Path, max_bytes: int = 4_000_000) -> str | None:
    """Encode an image file as base64 for multimodal Ollama/OpenAI vision payloads."""
    import base64
    if not path.is_file() or path.stat().st_size > max_bytes:
        return None
    return base64.b64encode(path.read_bytes()).decode("ascii")


def draw_coordinate_grid(img_path: Path, step: int = 100) -> Path | None:
    """Optionally overlay a Set-of-Mark coordinate grid onto a screenshot (requires Pillow)."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    try:
        im = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(im)
        w, h = im.size
        for x in range(step, w, step):
            draw.line([(x, 0), (x, h)], fill=(255, 64, 64), width=1)
            draw.text((x + 2, 2), str(x), fill=(255, 64, 64))
        for y in range(step, h, step):
            draw.line([(0, y), (w, y)], fill=(255, 64, 64), width=1)
            draw.text((2, y + 2), str(y), fill=(255, 64, 64))
        out = img_path.with_name(img_path.stem + "_grid.png")
        im.save(out)
        return out
    except Exception:  # noqa: BLE001
        return None


def _run_cmd(cmd: list[str], env: dict[str, str], timeout: int = 15, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, env=env, input=input_text, capture_output=True, text=True, timeout=timeout, shell=False, check=False)


def run_computer_action(state: Any, args: dict[str, Any]) -> dict[str, Any]:
    if not getattr(state, "allow_computer", False):
        return {
            "ok": False,
            "error": "Computer Use is disabled. Enable with --allow-computer, /computer on, or AO_ALLOW_COMPUTER=1.",
        }
    action = str(args.get("action") or "").strip().lower()
    if action not in _COMPUTER_ACTIONS:
        return {"ok": False, "error": f"Unknown computer action '{action}'. Allowed: {', '.join(_COMPUTER_ACTIONS)}"}

    env, err = _desktop_env(args.get("display"))
    if err or env is None:
        return {"ok": False, "error": err}

    try:
        if action == "screenshot":
            out = _safe_screenshot_path(Path(state.repo), args.get("path"), "desktop")
            for bin_name, cmd in (
                ("scrot", ["scrot", "-o", str(out)]),
                ("import", ["import", "-window", "root", str(out)]),
                ("gnome-screenshot", ["gnome-screenshot", "-f", str(out)]),
                ("grim", ["grim", str(out)]),
            ):
                if shutil.which(bin_name):
                    p = _run_cmd(cmd, env)
                    if p.returncode == 0 and out.is_file():
                        res: dict[str, Any] = {"ok": True, "action": "screenshot", "tool": bin_name, "path": str(out), "display": env["DISPLAY"]}
                        if args.get("grid"):
                            gp = draw_coordinate_grid(out)
                            if gp:
                                res["grid_path"] = str(gp)
                        if args.get("include_base64") or os.environ.get("AO_CLI_VISION", "0").strip() == "1":
                            b64 = encode_image_base64(Path(res.get("grid_path") or out))
                            if b64:
                                res["image_base64"] = b64
                        return res
                    return {"ok": False, "action": "screenshot", "tool": bin_name, "error": (p.stderr or p.stdout)[:240]}
            return {"ok": False, "error": "No screenshot tool found. Install scrot (sudo apt install scrot) or grim."}

        if action == "window_list":
            if shutil.which("wmctrl"):
                p = _run_cmd(["wmctrl", "-l"], env)
                return {"ok": p.returncode == 0, "action": "window_list", "windows": p.stdout.splitlines()[:40], "error": p.stderr[:200] if p.returncode else ""}
            if shutil.which("xdotool"):
                p = _run_cmd(["xdotool", "search", "--onlyvisible", "--name", "."], env)
                ids = p.stdout.splitlines()[:25]
                names = []
                for wid in ids:
                    r = _run_cmd(["xdotool", "getwindowname", wid], env)
                    if r.returncode == 0 and r.stdout.strip():
                        names.append(f"{wid}: {r.stdout.strip()}")
                return {"ok": True, "action": "window_list", "windows": names}
            return {"ok": False, "error": "wmctrl or xdotool not found. Install: sudo apt install xdotool wmctrl"}

        if action == "clipboard_get":
            for bin_name, cmd in (
                ("xclip", ["xclip", "-o", "-selection", "clipboard"]),
                ("xsel", ["xsel", "--clipboard", "--output"]),
                ("wl-paste", ["wl-paste", "--no-newline"]),
            ):
                if shutil.which(bin_name):
                    p = _run_cmd(cmd, env)
                    return {"ok": p.returncode == 0, "action": "clipboard_get", "tool": bin_name,
                            "text": (p.stdout or "")[:4000], "error": (p.stderr or "")[:200] if p.returncode else ""}
            return {"ok": False, "error": "Clipboard tool not found. Install xclip, xsel, or wl-clipboard."}

        if action == "clipboard_set":
            txt = str(args.get("text") or "")
            if len(txt) > 20000:
                return {"ok": False, "error": "clipboard_set text exceeds 20,000 chars."}
            for bin_name, cmd in (
                ("xclip", ["xclip", "-i", "-selection", "clipboard"]),
                ("xsel", ["xsel", "--clipboard", "--input"]),
                ("wl-copy", ["wl-copy"]),
            ):
                if shutil.which(bin_name):
                    p = _run_cmd(cmd, env, input_text=txt)
                    return {"ok": p.returncode == 0, "action": "clipboard_set", "tool": bin_name,
                            "chars": len(txt), "error": (p.stderr or "")[:200] if p.returncode else ""}
            return {"ok": False, "error": "Clipboard tool not found. Install xclip, xsel, or wl-clipboard."}

        if action == "a11y_tree":
            # Read Linux desktop accessibility / window structure without requiring Vision
            nodes: list[dict[str, Any]] = []
            try:
                import pyatspi  # type: ignore
                desktop = pyatspi.Registry.getDesktop(0)
                for app in desktop:
                    if not app or not app.name:
                        continue
                    children = []
                    for i in range(min(app.childCount, 8)):
                        ch = app.getChildAtIndex(i)
                        if ch:
                            children.append({"role": ch.getRoleName(), "name": (ch.name or "")[:80]})
                    nodes.append({"app": app.name[:60], "children": children})
                    if len(nodes) >= 20:
                        break
                return {"ok": True, "action": "a11y_tree", "source": "pyatspi", "nodes": nodes}
            except Exception:  # noqa: BLE001
                pass
            if shutil.which("wmctrl"):
                p = _run_cmd(["wmctrl", "-lG"], env)
                return {"ok": p.returncode == 0, "action": "a11y_tree", "source": "wmctrl",
                        "windows": p.stdout.splitlines()[:40]}
            return {"ok": False, "error": "Neither pyatspi nor wmctrl available for desktop accessibility tree."}

        if not shutil.which("xdotool"):
            return {"ok": False, "error": "xdotool is required for GUI input. Install: sudo apt install xdotool"}

        if action == "drag":
            x1, e1 = _validate_coord(args.get("x"), "x")
            y1, e2 = _validate_coord(args.get("y"), "y")
            x2, e3 = _validate_coord(args.get("to_x"), "to_x")
            y2, e4 = _validate_coord(args.get("to_y"), "to_y")
            if e1 or e2 or e3 or e4:
                return {"ok": False, "error": e1 or e2 or e3 or e4}
            cmd = ["xdotool", "mousemove", "--sync", str(x1), str(y1), "mousedown", "1",
                   "mousemove", "--sync", str(x2), str(y2), "mouseup", "1"]
            p = _run_cmd(cmd, env)
            return {"ok": p.returncode == 0, "action": "drag", "from": [x1, y1], "to": [x2, y2],
                    "error": (p.stderr or p.stdout)[:200] if p.returncode else ""}

        if action in ("click", "double_click", "right_click", "move"):
            x, ex = _validate_coord(args.get("x"), "x")
            y, ey = _validate_coord(args.get("y"), "y")
            if ex or ey:
                return {"ok": False, "error": ex or ey}
            cmd = ["xdotool", "mousemove", "--sync", str(x), str(y)]
            if action == "click":
                cmd += ["click", "1"]
            elif action == "double_click":
                cmd += ["click", "--repeat", "2", "1"]
            elif action == "right_click":
                cmd += ["click", "3"]
            p = _run_cmd(cmd, env)
            return {"ok": p.returncode == 0, "action": action, "x": x, "y": y, "display": env["DISPLAY"],
                    "error": (p.stderr or p.stdout)[:200] if p.returncode else ""}

        if action == "type":
            txt = str(args.get("text") or "")
            if not txt or len(txt) > 2000:
                return {"ok": False, "error": "type requires non-empty 'text' (<= 2000 chars)."}
            p = _run_cmd(["xdotool", "type", "--clearmodifiers", "--delay", "12", "--", txt], env)
            return {"ok": p.returncode == 0, "action": "type", "chars": len(txt),
                    "error": (p.stderr or p.stdout)[:200] if p.returncode else ""}

        if action == "key":
            key = str(args.get("key") or "").strip()
            if not _SAFE_KEY_RE.fullmatch(key):
                return {"ok": False, "error": f"Invalid key specification: {key!r}"}
            p = _run_cmd(["xdotool", "key", "--clearmodifiers", key], env)
            return {"ok": p.returncode == 0, "action": "key", "key": key,
                    "error": (p.stderr or p.stdout)[:200] if p.returncode else ""}

        if action == "scroll":
            delta = max(-20, min(20, int(args.get("delta") or 3)))
            if delta == 0:
                return {"ok": True, "action": "scroll", "delta": 0}
            btn = "5" if delta > 0 else "4"
            p = _run_cmd(["xdotool", "click", "--repeat", str(abs(delta)), btn], env)
            return {"ok": p.returncode == 0, "action": "scroll", "delta": delta,
                    "error": (p.stderr or p.stdout)[:200] if p.returncode else ""}

    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "action": action, "error": f"{type(exc).__name__}: {str(exc)[:240]}"}
    return {"ok": False, "error": f"Unhandled computer action: {action}"}
