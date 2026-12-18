"""Interactive command discovery. No terminal dependencies on the batch path."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import unicodedata
from contextlib import closing
from pathlib import Path

from .cli_commands import discover_agents, discover_commands
from .cli_sessions import CliSessionStore, SessionNotFoundError

PERMISSION_CYCLE: tuple[str, ...] = ("default", "acceptEdits", "plan", "bypassPermissions")
PERMISSION_LABELS: dict[str, str] = {
    "default": "ask",
    "acceptEdits": "accept edits",
    "plan": "plan",
    "bypassPermissions": "auto",
}
PERMISSION_ALIASES: dict[str, str] = {
    "ask": "default",
    "default": "default",
    "accept": "acceptEdits",
    "acceptedits": "acceptEdits",
    "accept-edits": "acceptEdits",
    "plan": "plan",
    "auto": "bypassPermissions",
    "bypass": "bypassPermissions",
    "bypasspermissions": "bypassPermissions",
}


def resolve_permission_mode(value: str | None) -> str | None:
    if not value:
        return None
    return PERMISSION_ALIASES.get(value.strip().lower())


def permission_mode_label(mode: str | None) -> str:
    return PERMISSION_LABELS.get(mode or "default", str(mode or "ask"))


def cycle_permission_mode(args) -> tuple[str, str]:
    """Advance args.permission_mode through default -> acceptEdits -> plan -> bypassPermissions."""
    cur = getattr(args, "permission_mode", None) or "default"
    idx = PERMISSION_CYCLE.index(cur) if cur in PERMISSION_CYCLE else -1
    nxt = PERMISSION_CYCLE[(idx + 1) % len(PERMISSION_CYCLE)]
    args.permission_mode = nxt
    return nxt, permission_mode_label(nxt)


def toolbar_text(args) -> str:
    badge = permission_mode_label(getattr(args, "permission_mode", None))
    effort = getattr(args, "model_effort", "auto")
    return f" [{badge}] · {args.mode} · effort {effort} · Shift+Tab đổi chế độ · / lệnh · @ tệp · ↑↓ chọn · Tab điền"


def clean(value):
    return " ".join("".join(ch if ch.isprintable() else " " for ch in str(value)).split())


def session_path(args):
    return Path(args.session_db) if args.session_db else Path(args.repo).resolve() / ".ao_sessions/sessions.db"


def sessions(args):
    path = session_path(args)
    if not path.is_file():
        return []
    with closing(CliSessionStore(path)) as store:
        return store.list_sessions(repo=args.repo, limit=100)


def search_key(text):
    normalized = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(c for c in normalized if not unicodedata.combining(c))


def match_sessions(rows, query):
    """Match only within the caller's repo. Keep recency order for ambiguous searches."""
    terms = search_key(query).split()
    matches = []
    for row in rows:
        if row["session_id"] == query:
            return [row]
        value = search_key(row["session_id"] + " " + row["goal"])
        if all(term in value for term in terms):
            matches.append(row)
    return matches


def show_sessions(rows):
    for row in rows:
        print(f"{clean(row['session_id'])}  {row['status']}  {clean(row['goal'])[:90]}")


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


def role_usage(totals, runs):
    """Partition conversation counters. Never add child totals to their parent's ledger."""
    keys = ("calls", "prompt_tokens", "completion_tokens")

    def valid(row):
        return (isinstance(row, dict) and isinstance(row.get("counts_complete"), bool)
                and all(type(row.get(k)) is int and row[k] >= 0 for k in keys)
                and (row["calls"] > 0 or not (row["prompt_tokens"] or row["completion_tokens"])))

    if not valid(totals) or not isinstance(runs, list):
        return None
    remaining = {k: totals[k] for k in keys}
    groups = {}
    for run in runs:
        if not valid(run):
            return None
        role = run.get("role")
        if not isinstance(role, str) or not role.strip() or role == "main":
            return None
        group = groups.setdefault(role, dict.fromkeys(keys, 0))
        for k in keys:
            group[k] += run[k]
            remaining[k] -= run[k]
        group["counts_complete"] = group.get("counts_complete", True) and run["counts_complete"]
    remaining["counts_complete"] = totals["counts_complete"]
    if not valid(remaining):
        return None
    return {"main": remaining, **groups}


def session_info(args, command, sid):
    if command == "/sessions":
        rows = sessions(args)
        show_sessions(rows)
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
            tokens = r.get("prompt_tokens", 0) + r.get("completion_tokens", 0)
            count = f"{tokens:,}" if r.get("counts_complete") else (f"≥{tokens:,}" if tokens else "—")
            print(f"{r['role']} · {status} · {r.get('effort', '—')} · {r.get('turns', 0)} lượt · "
                  f"{count} token · {r.get('latency_ms', 0)/1000:.2f}s · {clean(r.get('summary', ''))[:160]}")
        if not runs:
            print("Phiên chưa ghi nhận agent con.")
    else:
        usage = rec["trace"].get("telemetry")
        totals = rec["trace"].get("session_telemetry")
        runs = (rec.get("state") or {}).get("sub_agent_runs", [])
        roles = role_usage(totals, runs)
        if command == "/usage json" or getattr(args, "json", False):
            print(json.dumps({"last_turn": usage, "conversation": totals, "by_role": roles}, ensure_ascii=False, indent=2))
            return
        if not totals:
            print(json.dumps(usage, ensure_ascii=False, indent=2) if usage else "Chưa có số liệu model.")
            return
        for label, values in (("Lượt gần nhất", usage), ("Cả hội thoại", totals)):
            if not values:
                continue
            pt, ct = values["prompt_tokens"], values["completion_tokens"]
            suffix = " (thiếu số liệu)" if values["calls"] and not values.get("counts_complete") else ""
            print(f"{label} · {values['calls']} lần gọi · {pt:,} vào + {ct:,} ra = {pt+ct:,} token{suffix}"
                  f" · {values['latency_ms_total']/1000:.2f}s")
        if runs and roles is None:
            print("Không đủ số liệu để phân bổ token theo vai trò.")
        elif runs:
            print("Phân bổ trong tổng hội thoại")
            for role, row in roles.items():
                if not row["calls"]:
                    continue
                label = "Agent chính và phần chưa phân loại" if role == "main" else clean(role)
                pt, ct = row["prompt_tokens"], row["completion_tokens"]
                suffix = "" if row["counts_complete"] else " (thiếu số liệu)"
                print(f"  {label} · {row['calls']} lần gọi · {pt:,} vào + {ct:,} ra = {pt+ct:,} token{suffix}")
        if totals["cached_prompt_tokens"]:
            print(f"Token đầu vào từ cache: {totals['cached_prompt_tokens']:,} ({totals['cache_hit_rate']:.1%})")
        if totals["cost_usd"]:
            print(f"Chi phí ước tính theo cấu hình: {totals['cost_usd']:.6f} USD")
        if totals["errors"] or totals["retries"]:
            print(f"Lỗi: {totals['errors']} · Thử lại: {totals['retries']}")


def confirm_restore(repo, target):
    """Restore only the displayed tracked paths from the index, never a wildcard or an implicit pipe."""
    if not sys.stdin.isatty():
        print("[/undo] Cần xác nhận trong terminal tương tác.")
        return
    from .cli_tools import run_safe_git
    git = ("--no-pager", "--literal-pathspecs")
    try:
        diff = run_safe_git(repo, *git, "diff", "--no-ext-diff", "--no-textconv", "--relative", "--name-only", "-z",
                            "--diff-filter=MTD", "--", ".", timeout=10, text=False)
        if diff.returncode:
            print(clean(os.fsdecode(diff.stderr)))
            return
        paths = [os.fsdecode(p) for p in diff.stdout.split(b"\0") if p]
        if target:
            paths = [p for p in paths if p == target]
        if not paths:
            print("[/undo] Không có thay đổi phù hợp chưa stage.")
            return
        print("Các tệp sẽ được khôi phục từ Git index:")
        for path in paths:
            print(" ", repr(path))
        if input("Bỏ thay đổi chưa stage của các tệp này? [y/N] ").strip().lower() not in {"y", "yes"}:
            print("[/undo] Đã hủy.")
            return
        result = run_safe_git(repo, *git, "restore", "--worktree", "--", *paths, write=True, timeout=60, text=False)
        print("[/undo] Đã khôi phục." if not result.returncode else clean(os.fsdecode(result.stderr)))
    except (KeyboardInterrupt, EOFError):
        print("[/undo] Đã hủy.")
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"[/undo] {exc}")


def changed_paths(repo):
    """Only name tracked changes below this workspace. Contents still go through agent read hooks."""
    names = {}
    for cached in (False, True):
        from .cli_tools import run_safe_git
        cmd = ["--no-pager", "diff", "--name-only", "-z", "--relative", "--no-ext-diff",
               "--no-textconv", "--diff-filter=ACMRT", "--ignore-submodules=all"]
        try:
            result = run_safe_git(repo, *cmd, *(["--cached"] if cached else []), "--", ".", timeout=5, text=False)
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
        from .cli_tools import run_safe_git
        cmd = ["--no-pager", "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=all"]
        if cached:
            cmd.append("--cached")
        result = run_safe_git(repo, *cmd, "--", ".", timeout=10)
        if result.returncode:
            print(clean(result.stderr)[:200])
            return
        print("Đã stage" if cached else "Chưa stage")
        text = result.stdout[:16000]
        cleaned = "".join(c for c in text if c.isprintable() or c in "\n\t")
        if cleaned:
            from .cli_ui import colorize_unified_diff
            print(colorize_unified_diff(cleaned))
        else:
            print("(trống)")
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
                key = search_key(command[1:])
                candidates = [name for name in rows if key in search_key(name)]
                candidates.sort(key=lambda name: not search_key(name).startswith("/" + key))
                for name in candidates:
                    hint, desc = rows[name]
                    yield Completion(name, start_position=-len(command), display_meta=(hint + "  " + desc).strip())
                return
            if command == "/resume":
                if command not in options:
                    try:
                        options[command] = sessions(args)
                    except (OSError, sqlite3.Error):
                        options[command] = []
                for row in match_sessions(options[command], prefix):
                    yield Completion(row["session_id"], start_position=-len(prefix),
                                     display_meta=clean(row["goal"])[:70])
                return
            if " " in prefix:
                return
            if command not in options:
                if command == "/usage":
                    options[command] = [("json", "Dữ liệu chi tiết")]
                elif command == "/agent":
                    options[command] = [(name, clean(a.description)) for name, a in discover_agents(args.repo).items()]
                elif command == "/model":
                    choices = ["auto", *getattr(args, "model_choices", [])]
                    if args.model and args.model not in choices:
                        choices.append(args.model)
                    options[command] = [(v, "Mặc định" if v == "auto" else "") for v in choices]
                else:
                    hint = rows.get(command, ("", ""))[0]
                    hint = hint.split(maxsplit=1)[0].strip("<>[]") if hint.strip() else ""
                    if "|" not in hint:
                        return
                    options[command] = [(x, "") for x in hint.split("|") if x]
            for val, detail in options[command]:
                if search_key(val).startswith(search_key(prefix)):
                    yield Completion(val, start_position=-len(prefix), display_meta=detail)

    keys = KeyBindings()

    @keys.add("c-space")
    def suggest(event):
        buf = event.current_buffer
        if not buf.text:
            buf.insert_text("/")
        buf.start_completion(select_first=False)

    @keys.add("s-tab")
    def switch_mode(event):
        cycle_permission_mode(args)
        event.app.invalidate()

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
        bottom_toolbar=lambda: toolbar_text(args),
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
