"""Opt-in Computer Use (Linux GUI) and Playwright Web Control tools for Agent Office CLI.

Both tools are disabled by default and require explicit opt-in (--allow-computer, /computer on,
or AO_ALLOW_COMPUTER=1). All subprocess calls use shell=False with strict argument validation.
Browser navigation enforces SSRF protection (blocking private/metadata hosts unless
AO_BROWSER_ALLOW_LOCALHOST=1 is explicitly set for local dev servers).
"""
from __future__ import annotations

import atexit
import base64
import importlib.util
import io
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_SAFE_DISPLAY_RE = re.compile(r"^:\d+(?:\.\d+)?$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_+:-]{1,40}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

_BROWSER_ACTIONS = ("open", "snapshot", "click", "fill", "select", "press", "scroll", "wait", "back", "screenshot",
                    "eval_text", "close")
_COMPUTER_ACTIONS = (
    "screenshot", "click", "double_click", "right_click", "move", "drag",
    "type", "key", "scroll", "wait", "window_list", "clipboard_get", "clipboard_set", "a11y_tree",
)
_INPUT_ACTIONS = ("click", "double_click", "right_click", "move", "drag", "type", "key", "scroll", "wait")
_REF_RE = re.compile(r"^e\d{1,6}$")
MAX_SHOWN_SIDE = 1280          # longest side of the picture the model sees; its coordinates are pixels of that picture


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


def _pip_command() -> str:
    """The installer for this Python: a runtime made by uv has no pip."""
    has_pip = importlib.util.find_spec("pip") is not None
    return f"{sys.executable} -m pip install" if has_pip else f"uv pip install --python {sys.executable}"


class BrowserSession:
    """Lazy, per-session Playwright Chromium controller."""

    def __init__(self) -> None:
        self._pw = None
        self._browser = None
        self._context = None
        self._page = None
        self._inflight: dict[Any, float] = {}
        self.next_ref = 1
        self.shown: dict[str, Any] = {}         # the last page view given to the model
        self.ok_hosts: set[str] = set()
        self.ignore_busy_on = ""                # a page whose "loading" mark never goes away
        self.dialogs: list[str] = []
        self.last_read: str | None = None   # the last text that eval_text gave
        self.same_reads = 0
        self.accept_dialog = False
        self.new_tab = False
        atexit.register(self.close)

    def _ensure_page(self):
        if self._page is not None and not self._page.is_closed():
            return self._page
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                f"Playwright is not installed. Run: {_pip_command()} playwright && "
                f"{sys.executable} -m playwright install chromium"
            ) from exc
        if self._pw is None:
            self._pw = sync_playwright().start()
        headless = os.environ.get("AO_BROWSER_HEADLESS", "1").strip() != "0"
        if self._browser is None:
            try:
                self._browser = self._pw.chromium.launch(headless=headless)
            except Exception as exc:
                if "Executable doesn't exist" in str(exc):
                    raise RuntimeError(f"Chromium is not installed. Run: {sys.executable} -m playwright install chromium") from exc
                raise
        if self._context is None:
            self._context = self._browser.new_context(viewport={"width": 1280, "height": 800})
            self._context.on("page", self._adopt)
            self._context.on("request", self._request_started)
            self._context.on("requestfinished", lambda r: self._inflight.pop(r, None))
            self._context.on("requestfailed", lambda r: self._inflight.pop(r, None))
        left = [p for p in self._context.pages if not p.is_closed()]
        if left:                                 # the tab was closed by the page itself: go on in the one behind it
            self._page = left[-1]
        else:
            self._context.new_page()
            self.new_tab = False
        return self._page

    def _adopt(self, page: Any) -> None:
        """A new tab (also one a click opened) becomes the page the next actions work on."""
        page.set_default_timeout(5000)
        page.set_default_navigation_timeout(20000)
        page.on("dialog", self._on_dialog)
        self.new_tab = self._page is not None
        self._page = page

    def _request_started(self, req: Any) -> None:
        if req.resource_type not in ("websocket", "eventsource", "media", "ping"):
            self._inflight[req] = time.monotonic()

    def _on_dialog(self, dialog: Any) -> None:
        self.dialogs.append(f"{dialog.type}: {dialog.message[:200]} ({'accepted' if self.accept_dialog else 'dismissed'})")
        try:
            dialog.accept() if self.accept_dialog else dialog.dismiss()
        except Exception:  # noqa: BLE001 - the page may be gone
            pass

    def waiting_requests(self) -> int:
        now = time.monotonic()                   # a request older than 3 s is a long poll, not a page that loads
        return sum(1 for t in list(self._inflight.values()) if now - t < 3.0)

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


# Elements get a ref that is never used twice in a session, so an old ref can fail but cannot hit another element.
_VIEW_JS = r"""(next) => {
  const seen = new Set(), items = [];
  const q = 'a[href],button,input:not([type=hidden]),textarea,select,summary,[contenteditable=""],[contenteditable=true],' +
            '[role=button],[role=link],[role=tab],[role=menuitem],[role=option],[role=checkbox],[role=radio],[role=switch],[role=combobox],[onclick]';
  const short = (t, n) => (t || '').replace(/\s+/g, ' ').trim().slice(0, n);
  let more = 0;
  for (const el of document.querySelectorAll(q)) {
    const r = el.getBoundingClientRect(), st = getComputedStyle(el);
    if ((r.width === 0 && r.height === 0) || st.visibility === 'hidden' || st.display === 'none') continue;
    if (items.length >= 60) { more++; continue; }
    let ref = el.getAttribute('data-ao-ref');
    if (!/^e\d+$/.test(ref || '') || seen.has(ref)) { ref = 'e' + next++; el.setAttribute('data-ao-ref', ref); }
    seen.add(ref);
    const tag = el.tagName.toLowerCase(), type = (el.getAttribute('type') || '').toLowerCase();
    const label = short((el.labels && el.labels[0] && el.labels[0].innerText) || el.getAttribute('aria-label') ||
                        el.getAttribute('placeholder') || el.getAttribute('title') || el.getAttribute('name') || el.id, 60);
    const field = ['input', 'textarea', 'select'].includes(tag) && !['button', 'submit', 'reset'].includes(type);
    let line = ref + ' ' + tag + (type && tag === 'input' ? '[' + type + ']' : '');
    if (field) {
      line += ' "' + label + '"';
      if (type === 'checkbox' || type === 'radio') line += el.checked ? ' checked' : ' unchecked';
      else if (type === 'password') line += el.value ? ' value=(hidden)' : ' empty';
      else if (tag === 'select') {
        line += ' value="' + short(el.selectedOptions[0] && el.selectedOptions[0].text, 40) + '" options=[' +
                [...el.options].slice(0, 15).map(o => short(o.text, 30)).join(' | ') + ']';
      } else line += el.value ? ' value="' + short(el.value, 60) + '"' : ' empty';
    } else line += ' "' + (short(el.innerText || el.value, 80) || label) + '"';
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') line += ' disabled';
    items.push(line);
  }
  return {next, more, url: location.href, title: document.title, elements: items,
          text: (document.body ? document.body.innerText : '').replace(/[ \t\u00a0]+/g, ' ').replace(/\s*\n\s*/g, '\n').trim().slice(0, 20000)};
}"""

_STATE_JS = r"""() => {
  const text = document.body ? document.body.innerText : '';
  let h = 0;
  for (let i = 0; i < text.length; i++) h = (h * 31 + text.charCodeAt(i)) | 0;
  const shown = el => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== 'hidden'; };
  const mark = [...document.querySelectorAll('[aria-busy=true],[role=progressbar],.spinner,.loading,.loader,.skeleton')].some(shown);
  const word = /^\W*(đang (tải|xử lý|tìm|gửi|lưu|cập nhật)|loading|please wait|processing|vui lòng (chờ|đợi))/i;
  const said = text.split('\n').some(l => l.trim().length < 60 && word.test(l.trim()));
  return {ready: document.readyState, busy: mark || said,
          sig: [location.href, text.length, h, document.getElementsByTagName('*').length].join('|')};
}"""


def _ask(page: Any, script: str, arg: Any = None, ms: int = 1500) -> Any:
    """Run a script in the page, for at most `ms`: page.evaluate has no limit and hangs while a link waits for a dead server."""
    return page.locator(":root").evaluate(f"(root, arg) => ({script})(arg)", arg, timeout=ms)


def settle_page(sess: BrowserSession, max_s: float = 8.0, quiet_s: float = 0.35) -> float:
    """Wait until the page stops changing: text and element count stand still, no request runs, nothing says "loading".

    A fixed delay read "Đang tải..." as the answer on a slow page and wasted the time on a fast one."""
    t0 = time.monotonic()
    last, since, busy = "", t0, False
    answered = False
    while time.monotonic() - t0 < max_s:
        page = sess._page
        try:
            st = _ask(page, _STATE_JS)
            answered = True
        except Exception:  # noqa: BLE001 - the page is being replaced by the next one
            if page.is_closed():
                sess._ensure_page()
            last, since = "", time.monotonic()
            sess._page.wait_for_timeout(80)
            continue
        busy = bool(st["busy"]) and sess.ignore_busy_on != page.url
        now = time.monotonic()
        if st["sig"] != last:
            last, since = st["sig"], now
        elif st["ready"] == "complete" and not busy and not sess.waiting_requests() and now - since >= quiet_s:
            break
        page.wait_for_timeout(80)
    else:
        if not answered:
            raise LookupError(f"the page did not answer for {max_s:.0f} s (the server behind the link may be down)")
        if busy:
            sess.ignore_busy_on = sess._page.url
    return round(time.monotonic() - t0, 2)


def _page_view(sess: BrowserSession, *, full: bool) -> dict[str, Any]:
    """What the page shows now. Not full: on the same address only what is new since the last view."""
    v = _ask(sess._page, _VIEW_JS, sess.next_ref, 4000)
    sess.next_ref = int(v["next"])
    old, sess.shown = sess.shown, v
    out: dict[str, Any] = {"url": v["url"], "title": v["title"]}
    if full or old.get("url") != v["url"]:
        out["text_preview"] = v["text"][:3000]
        if len(v["text"]) > 3000:
            out["text_cut"] = f"{len(v['text'])} characters in all; eval_text with a selector reads a part"
        out["elements"] = v["elements"]
        if v["more"]:
            out["more_elements"] = v["more"]
        return out
    out["changed_text"] = _new_lines(old["text"], v["text"])[:2000]
    known = set(old["elements"])
    new = [e for e in v["elements"] if e not in known]
    if new:
        out["changed_elements"] = new
    if not out["changed_text"] and not new:
        out["note"] = "nothing on the page changed"
    return out


def _new_lines(old: str, new: str) -> str:
    before = set(old.split("\n"))
    return "\n".join(ln for ln in new.split("\n") if ln not in before)


def _find(page: Any, sel: str, txt: str) -> Any:
    if sel:
        loc = page.locator(f'[data-ao-ref="{sel}"]' if _REF_RE.match(sel) else sel)
        if _REF_RE.match(sel) and loc.count() == 0:
            raise LookupError(f"{sel} is no longer on the page; use a ref from the page view below")
        return loc.first
    for loc in (page.get_by_role("button", name=txt, exact=True), page.get_by_role("link", name=txt, exact=True),
                page.get_by_text(txt, exact=True), page.get_by_role("button", name=txt), page.get_by_role("link", name=txt),
                page.get_by_text(txt)):
        for i in range(min(loc.count(), 5)):
            if loc.nth(i).is_visible():
                return loc.nth(i)
    raise LookupError(f"no visible element says {txt[:80]!r}")


def _browser_step(state: Any, sess: BrowserSession, action: str, args: dict[str, Any], ssrf_checker) -> dict[str, Any]:
    """Do one action. {} = done, the caller waits and looks at the page; anything else is the answer itself."""
    page = sess._ensure_page()
    sel = str(args.get("selector") or "").strip()
    txt = str(args.get("text") or "")
    if action == "open":
        ok_u, why = _check_browser_url(str(args.get("url") or ""), ssrf_checker)
        if not ok_u:
            return {"ok": False, "error": why}
        page.goto(str(args["url"]).strip(), wait_until="domcontentloaded")
    elif action == "click":
        if not sel and not txt.strip() and (args.get("x") is None or args.get("y") is None):
            return {"ok": False, "error": "click requires 'selector', 'text' or x and y of the last screenshot."}
        sess.accept_dialog = bool(args.get("accept_dialog"))
        if sel or txt.strip():
            _find(page, sel, txt.strip()).click()
        else:
            page.mouse.click(int(args["x"]), int(args["y"]))
    elif action in ("fill", "select"):
        if not sel:
            return {"ok": False, "error": f"{action} requires 'selector'."}
        loc = _find(page, sel, "")
        if action == "select" or loc.evaluate("e => e.tagName") == "SELECT":
            loc.select_option(label=txt) if txt in loc.evaluate("e => [...e.options].map(o => o.text)") \
                else loc.select_option(txt)
        else:
            loc.fill(txt)
    elif action == "press":
        key = str(args.get("key") or "Enter").strip()
        _find(page, sel, "").press(key) if sel else page.keyboard.press(key)
    elif action == "scroll":
        page.mouse.wheel(0, max(-5000, min(5000, int(args.get("delta_y") or 600))))
    elif action == "back":
        page.go_back(wait_until="domcontentloaded")
    elif action == "wait":
        ms = max(0, min(15000, int(args.get("wait_ms") or 10000)))
        page.get_by_text(txt.strip()).first.wait_for(state="visible", timeout=ms) if txt.strip() else page.wait_for_timeout(min(ms, 5000))
    elif action == "screenshot":
        out = _safe_screenshot_path(Path(state.repo), args.get("path"), "browser")
        page.screenshot(path=str(out), full_page=bool(args.get("full_page", False)))
        res = {"ok": True, "path": str(out), "url": page.url, "title": page.title()}
        b64 = encode_image_base64(out)
        return {**res, "image_base64": b64} if b64 else res
    elif action == "eval_text":
        return {"ok": True, "selector": sel or "body", "text": (_find(page, sel or "body", "").inner_text() or "")[:6000]}
    return {}


def _stop_same_read(sess: BrowserSession, name: str, result: dict[str, Any]) -> dict[str, Any]:
    """31/12: the model read an unchanged page 14 times in a row. A repeat brings a picture of the page, a fourth is refused."""
    if name != "eval_text":
        return result
    read = str(result.get("text"))
    sess.same_reads = sess.same_reads + 1 if read == sess.last_read else 0
    sess.last_read = read
    if not sess.same_reads:
        return result
    told = ("same text as in your last call. eval_text gives the visible text of the page and runs no script; words drawn in a "
            "picture or canvas are seen only in a screenshot.")
    if sess.same_reads > 2:
        return {"ok": False, "action": name, "error": told + " Finish with what you have, or say what is missing."}
    try:
        picture = {"image_base64": base64.b64encode(sess._page.screenshot()).decode("ascii")}
    except Exception:  # noqa: BLE001
        picture = {}
    return {**result, **picture, "note": told + " Here is the page as a picture: read the answer from it, then finish."}


def _left_allowed_web(sess: BrowserSession, ssrf_checker) -> str:
    """A link or redirect can lead where `open` may not go: such a page is closed before the model reads it."""
    url = sess._page.url
    if url == "about:blank" or urlparse(url).netloc in sess.ok_hosts:
        return ""
    ok_u, why = _check_browser_url(url, ssrf_checker)
    if ok_u:
        sess.ok_hosts.add(urlparse(url).netloc)
        return ""
    sess._page.goto("about:blank")
    sess.shown = {}
    return why


def run_browser_action(state: Any, args: dict[str, Any], ssrf_checker) -> dict[str, Any]:
    if not getattr(state, "allow_computer", False):
        return {
            "ok": False,
            "error": "Browser/computer control is disabled. Enable with --allow-computer, /computer on, or AO_ALLOW_COMPUTER=1.",
        }
    action = str(args.get("action") or "").strip().lower()
    if action not in _BROWSER_ACTIONS and action != "steps":
        return {"ok": False, "error": f"Unknown browser action '{action}'. Allowed: steps, {', '.join(_BROWSER_ACTIONS)}"}

    sess: BrowserSession | None = getattr(state, "computer_runtime", None)
    if action == "close":
        if sess is not None:
            sess.close()
            state.computer_runtime = None
        return {"ok": True, "action": "close", "message": "Browser session closed."}
    steps = args.get("steps") if action == "steps" else [args]
    if not steps:
        return {"ok": False, "error": "steps requires a list of actions."}
    if sess is None:
        sess = BrowserSession()
        state.computer_runtime = sess

    done: list[dict[str, Any]] = []
    result: dict[str, Any] = {"ok": True, "action": action}
    image = None
    for n, step in enumerate(steps, 1):
        name = str(step.get("action") or "").strip().lower()
        sess.dialogs, sess.new_tab, sess.accept_dialog = [], False, False
        before = sess.shown.get("text", "")
        try:
            if name not in _BROWSER_ACTIONS or name == "close":
                raise LookupError(f"Unknown browser action '{name}'")
            answer = _browser_step(state, sess, name, step, ssrf_checker)
            if not answer:
                settle_page(sess)
                blocked = _left_allowed_web(sess, ssrf_checker)
                if blocked:
                    answer = {"ok": False, "error": blocked}
        except Exception as exc:  # noqa: BLE001
            answer = {"ok": False, "error": (str(exc) if isinstance(exc, LookupError) else
                                              f"{type(exc).__name__}: {str(exc).split('Call log')[0].strip()[:300]}")}
        extra = {"dialog": sess.dialogs} if sess.dialogs else {}
        if sess.new_tab:
            extra["new_tab"] = True
        if action != "steps":
            result.update(answer, **extra)
            if result["ok"] and answer:
                return _stop_same_read(sess, name, result)
        else:
            image = answer.pop("image_base64", None) or image
            entry = {"step": n, "action": name, "ok": True, **answer, **extra}
            if not answer and sess._page is not None:
                try:
                    now = _ask(sess._page, _VIEW_JS, sess.next_ref, 4000)
                    sess.next_ref = int(now["next"])
                    entry["changed_text"] = _new_lines(before, now["text"])[:600]
                    # the closing view below compares with this one, except for elements: those were not reported yet
                    if now["url"] == sess.shown.get("url"):
                        sess.shown = {**sess.shown, "text": now["text"]}
                except Exception:  # noqa: BLE001 - a view that failed is retried by the closing one
                    pass
            done.append(entry)
        if answer.get("ok") is False:
            result["ok"] = False
            if action == "steps":
                result["error"] = f"step {n} failed; the steps after it were not done"
            break
    if action == "steps":
        result["steps"] = done
        if image:
            result["image_base64"] = image
    try:
        if sess._page is not None and not sess._page.is_closed() and sess._page.url != "about:blank":
            result.update(_page_view(sess, full=action == "snapshot" or not result["ok"]))
            if action == "steps":                  # each step already told what it changed
                for key in ("note", "changed_text"):
                    if not result.get(key) or key == "note":
                        result.pop(key, None)
    except Exception:  # noqa: BLE001 - a page that hangs would hang every later action too
        sess.shown = {}
        result.update(ok=False, view_error="the page does not answer; it was closed, open it again")
        try:
            sess._page.goto("about:blank", timeout=5000)
        except Exception:  # noqa: BLE001
            sess.close()
    return result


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
    if not path.is_file() or path.stat().st_size > max_bytes:
        return None
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _grab_screen(env: dict[str, str], shot_dir: Path) -> tuple[Any, str]:
    """(PIL image, tool used). Pillow reads an X display by itself; the external tools are for the rest."""
    from PIL import Image, ImageGrab
    if os.environ.get("XDG_SESSION_TYPE") != "wayland":
        try:
            return ImageGrab.grab(xdisplay=env["DISPLAY"]).convert("RGB"), "pillow"
        except Exception:  # noqa: BLE001 - built without X support, or no such display
            pass
    out = shot_dir / f".grab_{os.getpid()}.png"
    problems = []
    try:
        for bin_name, cmd in (
            ("scrot", ["scrot", "-o", str(out)]),
            ("import", ["import", "-window", "root", str(out)]),
            ("gnome-screenshot", ["gnome-screenshot", "-f", str(out)]),
            ("grim", ["grim", str(out)]),
        ):
            if bin_name in ("gnome-screenshot", "grim") and env["DISPLAY"] != os.environ.get("DISPLAY"):
                continue                        # they photograph the user's session, whatever DISPLAY says
            if shutil.which(bin_name):
                p = _run_cmd(cmd, env)
                if p.returncode == 0 and out.is_file():
                    with Image.open(out) as im:
                        return im.convert("RGB"), bin_name
                problems.append(f"{bin_name}: {(p.stderr or p.stdout)[:120].strip()}")
    finally:
        out.unlink(missing_ok=True)
    raise RuntimeError("cannot read the screen " + env["DISPLAY"] + (" (" + "; ".join(problems) + ")" if problems else
                       ". Install scrot (sudo apt install scrot) or grim."))


def _screen_moved(a: Any, b: Any, pixels: int | None = None) -> bool:
    """More than a blinking cursor or a clock is different (1 pixel in 1,000 unless a number of pixels is given)."""
    from PIL import ImageChops
    if a.size != b.size:
        return True
    hist = ImageChops.difference(a, b).convert("L").histogram()
    return sum(hist[9:]) > (a.width * a.height // 1000 if pixels is None else pixels)


def _settle_screen(env: dict[str, str], shot_dir: Path, max_s: float = 5.0) -> tuple[Any, str]:
    """The screen once two looks 0.25 s apart are the same, or the last look after max_s."""
    t0 = time.monotonic()
    time.sleep(0.2)
    last, tool = _grab_screen(env, shot_dir)
    while time.monotonic() - t0 < max_s:
        time.sleep(0.25)
        now, tool = _grab_screen(env, shot_dir)
        if not _screen_moved(last, now):
            return now, tool
        last = now
    return last, tool


def _show_screen(state: Any, args: dict[str, Any], env: dict[str, str], im: Any, tool: str) -> dict[str, Any]:
    """Save the screen in the size the model sees; its x,y are pixels of that picture and are scaled back on use."""
    out = _safe_screenshot_path(Path(state.repo), args.get("path"), "desktop")
    real = im.size
    scale = max(1.0, max(real) / MAX_SHOWN_SIDE)
    if scale > 1:
        im = im.resize((round(real[0] / scale), round(real[1] / scale)))
    state.screen_scale = scale
    im.save(out)
    res: dict[str, Any] = {"path": str(out), "tool": tool, "display": env["DISPLAY"], "width": im.width, "height": im.height}
    shown = out
    if args.get("grid"):
        gp = draw_coordinate_grid(out)
        if gp:
            res["grid_path"], shown = str(gp), gp
    b64 = encode_image_base64(shown)
    if b64 and len(b64) > 550_000:                     # a photo on the screen: PNG is ten times the size
        from PIL import Image
        buf = io.BytesIO()
        with Image.open(shown) as pic:
            pic.convert("RGB").save(buf, "JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    if b64:
        res["image_base64"] = b64
    return res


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
    """One desktop action, or several in a row (steps). After input the settled screen comes back as a picture."""
    action = str(args.get("action") or "").strip().lower()
    if action != "steps" and action not in _INPUT_ACTIONS:
        return _computer_action(state, args)
    steps = args.get("steps") if action == "steps" else [args]
    if not getattr(state, "allow_computer", False) or not steps:
        return _computer_action(state, args) if steps else {"ok": False, "error": "steps requires a list of actions."}
    env, err = _desktop_env(args.get("display"))
    if err or env is None:
        return {"ok": False, "error": err}
    shot_dir = _safe_screenshot_path(Path(state.repo), None, "desktop").parent
    try:
        screen, tool = _grab_screen(env, shot_dir)
    except Exception:  # noqa: BLE001 - a screen that cannot be read does not stop the input
        screen, tool = None, ""
    done: list[dict[str, Any]] = []
    for n, step in enumerate(steps, 1):
        res = _computer_action(state, {**step, "display": env["DISPLAY"]})
        if not res.get("ok"):
            done.append({"step": n, **res})
            break
        entry = {"step": n, "action": res["action"], "ok": True}
        if screen is not None:
            try:
                now, tool = _settle_screen(env, shot_dir, 5.0 if n == len(steps) else 2.0)
                entry["screen_changed"], screen = _screen_moved(screen, now, 120), now     # a typed word counts
            except Exception as exc:  # noqa: BLE001
                entry["screen_error"], screen = str(exc)[:200], None
        done.append(entry)
    last = done[-1]
    if action == "steps":
        out: dict[str, Any] = {"ok": bool(last["ok"]), "action": "steps", "steps": done}
        if not last["ok"]:
            out["error"] = f"step {last['step']} failed; the steps after it were not done"
    else:
        out = {**res, **{k: v for k, v in last.items() if k.startswith("screen_")}}
    if screen is not None:
        out.update({k: v for k, v in _show_screen(state, {"path": "desktop_last.png"}, env, screen, tool).items()
                    if k not in ("tool", "display")})
    return out


def _computer_action(state: Any, args: dict[str, Any]) -> dict[str, Any]:
    if not getattr(state, "allow_computer", False):
        return {
            "ok": False,
            "error": "Computer Use is disabled. Enable with --allow-computer, /computer on, or AO_ALLOW_COMPUTER=1.",
        }
    action = str(args.get("action") or "").strip().lower()
    if action not in _COMPUTER_ACTIONS:
        return {"ok": False, "error": f"Unknown computer action '{action}'. Allowed: steps, {', '.join(_COMPUTER_ACTIONS)}"}

    env, err = _desktop_env(args.get("display"))
    if err or env is None:
        return {"ok": False, "error": err}

    try:
        if action == "screenshot":
            shot_dir = _safe_screenshot_path(Path(state.repo), None, "desktop").parent
            im, tool = _grab_screen(env, shot_dir)
            return {"ok": True, "action": "screenshot", **_show_screen(state, args, env, im, tool)}

        if action == "wait":
            time.sleep(max(200, min(10000, int(args.get("wait_ms") or 1500))) / 1000)
            return {"ok": True, "action": "wait"}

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

        scale = float(getattr(state, "screen_scale", 1.0) or 1.0)     # the model points at the picture it was shown

        if action == "drag":
            x1, e1 = _validate_coord(args.get("x"), "x")
            y1, e2 = _validate_coord(args.get("y"), "y")
            x2, e3 = _validate_coord(args.get("to_x"), "to_x")
            y2, e4 = _validate_coord(args.get("to_y"), "to_y")
            if e1 or e2 or e3 or e4:
                return {"ok": False, "error": e1 or e2 or e3 or e4}
            to = [str(round(v * scale)) for v in (x1, y1, x2, y2)]
            cmd = ["xdotool", "mousemove", "--sync", to[0], to[1], "mousedown", "1",
                   "mousemove", "--sync", to[2], to[3], "mouseup", "1"]
            p = _run_cmd(cmd, env)
            return {"ok": p.returncode == 0, "action": "drag", "from": [x1, y1], "to": [x2, y2],
                    "error": (p.stderr or p.stdout)[:200] if p.returncode else ""}

        if action in ("click", "double_click", "right_click", "move"):
            x, ex = _validate_coord(args.get("x"), "x")
            y, ey = _validate_coord(args.get("y"), "y")
            if ex or ey:
                return {"ok": False, "error": ex or ey}
            cmd = ["xdotool", "mousemove", "--sync", str(round(x * scale)), str(round(y * scale))]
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
