"""Interactive command discovery. No terminal dependencies on the batch path."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from .cli_commands import discover_agents, discover_commands
from .cli_sessions import CliSessionStore, SessionNotFoundError


def clean(value):
    return " ".join("".join(ch if ch.isprintable() else " " for ch in str(value)).split())


def session_path(args):
    return Path(args.session_db) if args.session_db else Path(args.repo).resolve() / ".ao_sessions/sessions.db"


def sessions(args):
    path = session_path(args)
    if not path.is_file():
        return []
    with closing(CliSessionStore(path)) as store:
        return store.list_sessions(repo=args.repo)


def load_current(args, sid):
    path = session_path(args)
    if not sid or not path.is_file():
        return None
    with closing(CliSessionStore(path)) as store:
        try:
            rec = store.load_session(sid)
        except SessionNotFoundError:
            return None
    return rec if rec["repo"] == str(Path(args.repo).resolve()) else None


def session_info(args, command, sid):
    if command == "/sessions":
        rows = sessions(args)
        for row in rows:
            print(f"{row['session_id']}  {row['status']}  {clean(row['goal'])[:90]}")
        if not rows:
            print("Chưa có phiên trong thư mục này.")
        return
    rec = load_current(args, sid)
    if not rec:
        print("Chưa có phiên. Dùng /sessions hoặc gửi một yêu cầu.")
        return
    if command == "/context":
        size = sum(len(str(m.get("content") or "")) for m in rec["messages"])
        print(f"{sid} · {len(rec['messages'])} tin nhắn · {size} ký tự · {rec['compactions']} lần nén")
        print("Mục tiêu:", clean(rec["goal"])[:200])
    elif command == "/tasks":
        runs = rec["state"].get("sub_agent_runs", [])
        for r in runs:
            status = "xong" if r.get("ok", True) else "lỗi"
            print(f"{r['role']} · {status} · {r.get('effort', '—')} · {r.get('turns', 0)} lượt · "
                  f"{r.get('latency_ms', 0)/1000:.2f}s · {clean(r.get('summary', ''))[:160]}")
        if not runs:
            print("Phiên chưa ghi nhận agent con.")
    else:
        usage = rec["trace"].get("telemetry")
        print(json.dumps(usage, ensure_ascii=False, indent=2) if usage else "Chưa có số liệu model.")


def changed_paths(repo):
    """Only name tracked changes below this workspace. Contents still go through agent read hooks."""
    names = {}
    for cached in (False, True):
        cmd = ["git", "--no-pager", "diff", "--name-only", "-z", "--relative", "--no-ext-diff",
               "--no-textconv", "--diff-filter=ACMRT"]
        try:
            result = subprocess.run([*cmd, *(["--cached"] if cached else []), "--", "."],
                                    cwd=repo, capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            break
        if result.returncode:
            break
        for raw in result.stdout.split(b"\0"):
            path = os.fsdecode(raw)
            if re.fullmatch(r"[\w][\w./-]*", path) and not any(p.startswith(".") for p in path.split("/")):
                names[path] = None
                if len(names) == 30:
                    return list(names)
    return list(names)


def show_diff(repo):
    for cached in (False, True):
        cmd = ["git", "--no-pager", "diff", "--no-ext-diff", "--no-textconv", "--no-color"]
        if cached:
            cmd.append("--cached")
        result = subprocess.run([*cmd, "--", "."], cwd=repo, capture_output=True, text=True,
                                errors="replace", timeout=10)
        if result.returncode:
            print(clean(result.stderr)[:200])
            return
        print("Đã stage" if cached else "Chưa stage")
        text = result.stdout[:16000]
        print("".join(c for c in text if c.isprintable() or c in "\n\t") or "(trống)")
        if len(result.stdout) > len(text):
            print("… Xem phần còn lại bằng git diff.")


def catalog(repo, builtins):
    rows = {}
    for usage, desc in builtins.items():
        for alias in usage.split(", "):
            name, _, hint = alias.partition(" ")
            rows[name] = (hint, desc)
    for name, cmd in sorted(discover_commands(repo).items()):
        if name and clean(name) == name and " " not in name:
            rows.setdefault("/" + name, (clean(cmd.argument_hint), clean(cmd.description)[:120]))
    return rows


def mention_choices(repo, partial):
    """Complete one directory at a time. Do not resolve links or read file contents."""
    base, _, prefix = partial.rpartition("/")
    folder = Path(repo)
    if partial.startswith("/") or any(part.startswith(".") for part in partial.split("/")):
        return []
    try:
        for part in Path(base).parts:
            folder /= part
            if folder.is_symlink():
                return []
        result = []
        with os.scandir(folder) as entries:
            for entry in entries:
                name = entry.name
                if (name in {"node_modules", "__pycache__"} or not name.startswith(prefix)
                        or not re.fullmatch(r"\w[\w.-]*", name) or entry.is_symlink()):
                    continue
                is_dir = entry.is_dir(follow_symlinks=False)
                if is_dir or entry.is_file(follow_symlinks=False):
                    result.append((base + "/" if base else "") + name + ("/" if is_dir else ""))
                if len(result) >= 100:
                    break
        return sorted(result)
    except OSError:
        return []


def input_reader(args, builtins):
    if not (sys.stdin.isatty() and sys.stdout.isatty()) or os.getenv("TERM") == "dumb":
        return lambda: input("you> ")
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.filters import has_completions
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.styles import Style
    except ImportError:
        print("Cài prompt-toolkit để bật gợi ý khi gõ /.", file=sys.stderr)
        return lambda: input("you> ")

    class Commands(Completer):
        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            if document.text_after_cursor:
                return
            mention = re.search(r"(?:^|\s)@([\w./-]*)$", text)
            if mention:
                partial = mention[1]
                for path in mention_choices(args.repo, partial):
                    yield Completion("@" + path, start_position=-1-len(partial))
                return
            if not text.startswith("/"):
                return
            command, space, prefix = text.partition(" ")
            if not space:
                for name, (hint, desc) in rows.items():
                    if name.lower().startswith(command.lower()):
                        yield Completion(name, start_position=-len(command), display_meta=(hint + "  " + desc).strip())
                return
            if " " in prefix:
                return
            if command not in options:
                if command == "/agent":
                    options[command] = [(name, clean(a.description)) for name, a in discover_agents(args.repo).items()]
                elif command == "/model":
                    choices = ["auto", *getattr(args, "model_choices", [])]
                    if args.model and args.model not in choices:
                        choices.append(args.model)
                    options[command] = [(v, "Mặc định" if v == "auto" else "") for v in choices]
                elif command == "/resume":
                    try:
                        options[command] = [(s["session_id"], clean(s["goal"])[:70]) for s in sessions(args)]
                    except (OSError, sqlite3.Error):
                        options[command] = []
                else:
                    hint = rows.get(command, ("", ""))[0]
                    if "|" not in hint:
                        return
                    options[command] = [(x, "") for x in hint.strip("<>").split("|")]
            for val, detail in options[command]:
                if val.lower().startswith(prefix.lower()):
                    yield Completion(val, start_position=-len(prefix), display_meta=detail)

    keys = KeyBindings()

    @keys.add("tab")
    def fill(event):
        buf = event.current_buffer
        if buf.complete_state:
            buf.complete_next()
        else:
            buf.start_completion(select_first=True)

    @keys.add("escape", filter=has_completions, eager=True)
    def dismiss(event):
        event.current_buffer.cancel_completion()

    @keys.add("enter", filter=has_completions)
    def accept(event):
        buf = event.current_buffer
        current = buf.complete_state.current_completion
        if current is not None:
            buf.apply_completion(current)
            if current.text.startswith("@"):
                if current.text.endswith("/"):
                    buf.start_completion(select_first=False)
                else:
                    buf.insert_text(" ")
                return
            if rows.get(buf.text, ("", ""))[0] or buf.text.startswith("/agent "):
                buf.insert_text(" ")
                buf.start_completion(select_first=False)
                return
        buf.validate_and_handle()

    session = PromptSession(
        completer=Commands(), complete_while_typing=True, key_bindings=keys,
        reserve_space_for_menu=9, enable_history_search=False, mouse_support=False,
        bottom_toolbar=lambda: f" {args.mode} · effort {args.model_effort} · / lệnh · @ tệp · ↑↓ chọn · Tab điền · Esc đóng",
        style=Style.from_dict({"prompt": "bold ansicyan", "completion-menu.completion.current": "bg:ansicyan ansiblack bold"}),
    )
    session.app.ttimeoutlen = 0.08

    def read():
        nonlocal rows, options
        rows = catalog(Path(args.repo), builtins)
        options = {}
        return session.prompt([("class:prompt", "you> ")])

    rows, options = {}, {}
    return read
