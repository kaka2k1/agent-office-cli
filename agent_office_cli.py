#!/usr/bin/env python3
"""Agent Office CLI: Autonomous coding & office loop with Safeguard, Tiered ML Routing, Multimodal & 4 Modes."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from orchestrator.cli_agent import (
    MODE_CONFIGS,
    CliAgentRunner,
    load_cli_attachments,
    protected_file_digest,
    run_with_agy_fallback,
)
from orchestrator.cli_sessions import (
    FEEDBACK_RATINGS,
    FEEDBACK_TAGS,
    CliSessionStore,
    SessionNotFoundError,
    UnsafeFeedbackError,
    screen_feedback_input,
)
from orchestrator.safeguard import SafetyVerdict, inspect_input


def validation_command(command: str) -> str:
    """Unwrap the shell prefix Codex includes in command receipts."""
    try:
        parts = shlex.split(command)
    except ValueError:
        return command.strip()
    if (
        len(parts) == 3
        and Path(parts[0]).name in {"bash", "sh", "zsh"}
        and parts[1] in {"-c", "-lc"}
    ):
        return parts[2].strip()
    return command.strip()


def run_attempt(argv: list[str], prompt: str, check: str) -> tuple[bool, str]:
    """Run a single delegated Codex CLI attempt and verify the final command receipt."""
    verified = False
    completed = False
    answer = ""
    with subprocess.Popen(
        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
    ) as process:
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(prompt)
        process.stdin.close()
        for line in process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "turn.completed":
                completed = True
            if kind not in {"item.started", "item.updated", "item.completed"}:
                continue
            item = event["item"]
            match item.get("type"):
                case "file_change" | "mcp_tool_call" | "collab_tool_call":
                    verified = False
                case "command_execution":
                    verified = (
                        kind == "item.completed"
                        and item.get("exit_code") == 0
                        and validation_command(item.get("command", "")) == check
                    )
                case "agent_message" if kind == "item.completed":
                    answer = item.get("text", "")
        return process.wait() == 0 and completed and verified, answer


def _run_codex_backend(args: argparse.Namespace, task: str, check: str) -> int:
    if not check:
        raise ValueError("Chế độ --backend codex yêu cầu --check.")
    decision = inspect_input(task, criteria=check, action_requested=True)
    if decision.verdict != SafetyVerdict.ALLOW or not decision.can_continue:
        print(decision.user_message or "Yêu cầu cần được xem xét trước khi thực thi.", file=sys.stderr)
        return 2

    repo = args.repo.resolve()
    if not repo.is_dir():
        raise ValueError("Không tìm thấy worktree.")
    from orchestrator.cli_tools import run_safe_git as _rsg
    root = _rsg(repo, "rev-parse", "--show-toplevel")
    if root.returncode or Path(root.stdout.strip()).resolve() != repo:
        raise ValueError("--repo phải trỏ đến thư mục gốc của Git worktree.")
    protected = {
        repo / path: protected_file_digest(repo, repo / path)
        for path in args.protect_check_file
    }
    codex = shutil.which("codex")
    if not codex:
        raise ValueError("Không tìm thấy codex trong PATH.")

    argv = [
        codex, "--ask-for-approval", "never", "exec", "--sandbox", "workspace-write",
        "--ephemeral", "--ignore-user-config", "--json", "--cd", str(repo),
        "-c", f'model_reasoning_effort="{args.mode if args.model_effort == "auto" else args.model_effort}"',
        "-c", "sandbox_workspace_write.network_access=false", "-",
    ]
    prompt = (
        "Inspect the existing code, implement the task in this checkout and preserve unrelated changes. "
        "Do not commit or push. Use the exact validation command below as the final shell command, "
        "after all edits. Do not modify validation to force a passing result. Report remaining failures.\n"
        f"Validation command: {check}\n\nTask:\n{task}"
    )
    if protected:
        listed = json.dumps([str(path.relative_to(repo)) for path in protected], ensure_ascii=False)
        prompt += f"\n\nDo not change these protected validation files: {listed}"
    for attempt in range(1, args.attempts + 1):
        print(f"Lượt Codex {attempt}/{args.attempts}", file=sys.stderr, flush=True)
        verified, answer = run_attempt(argv, prompt, check)
        if answer:
            print(answer)
        for path, digest in protected.items():
            try:
                unchanged = protected_file_digest(repo, path) == digest
            except (OSError, RuntimeError, ValueError):
                unchanged = False
            if not unchanged:
                print(f"Tệp kiểm thử được bảo vệ đã thay đổi: {path}", file=sys.stderr)
                return 1
        feedback = "The previous attempt did not produce a successful final validation receipt."
        if verified:
            print("Kiểm thử độc lập trong sandbox chỉ đọc…", file=sys.stderr, flush=True)
            try:
                validation = subprocess.run(
                    [codex, "sandbox", "-P", ":read-only", "-C", str(repo), "--",
                     "/bin/sh", "-c", check],
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                    timeout=300,
                )
            except subprocess.TimeoutExpired:
                feedback = "The independent validation timed out after five minutes."
            else:
                if validation.returncode == 0:
                    print(f"Kiểm thử thành công: {check}", file=sys.stderr)
                    return 0
                feedback = f"The independent read-only validation exited {validation.returncode}."
        prompt = (
            "Continue from the existing workspace. Inspect the current changes and failures. "
            f"{feedback}\n\n" + prompt
        )
    print("Đã hết số lượt và chưa xác nhận lệnh kiểm thử thành công.", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    mode_help = "; ".join(f"{k}: {v.description}" for k, v in MODE_CONFIGS.items())
    parser = argparse.ArgumentParser(
        prog="agent_office_cli",
        description=__doc__,
        epilog=(
            "Ví dụ: agent_office_cli --repo /path/to/repo --mode high "
            "--check 'python -m pytest -q' --protect-check-file test_sample.py "
            "'Sửa lỗi trong sample.py'"
        ),
    )
    parser.add_argument("task", nargs="?", default="", help="Yêu cầu tác vụ hoặc câu hỏi")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Thư mục gốc workspace/repo (mặc định '.')")
    parser.add_argument(
        "--mode", "--effort", dest="mode", choices=tuple(MODE_CONFIGS.keys()), default="medium",
        help=f"Chế độ thực thi ({mode_help})",
    )
    parser.add_argument("--model-effort", choices=("auto", *MODE_CONFIGS), default="auto",
                        help="Mức suy luận của model, độc lập với --mode (auto theo mode)")
    parser.add_argument("--sub-agent-effort", choices=("auto", "inherit", *MODE_CONFIGS), default="auto",
                        help="Agent con: auto theo vai trò, inherit theo model chính hoặc chọn mức cụ thể")
    parser.add_argument(
        "--check", default="", help="Lệnh kiểm thử chạy xác minh sau chỉnh sửa"
    )
    parser.add_argument(
        "--attach", action="append", default=[], metavar="FILE",
        help="Đính kèm tệp tài liệu/dữ liệu hoặc ảnh (lặp lại được)",
    )
    parser.add_argument(
        "--protect-check-file", action="append", default=[], type=Path, metavar="PATH",
        help="Tệp kiểm thử hoặc cấu hình phải giữ nguyên. Có thể lặp lại.",
    )
    parser.add_argument("--backend", choices=("native", "agy", "codex"), default="native", help="Bộ thực thi vòng lặp")
    parser.add_argument("--allow-web", action="store_true", default=False, help="Cho phép công cụ web_search/web_fetch (mặc định tắt)")
    parser.add_argument("--allow-computer", action="store_true", default=False, help="Cho phép Computer Use & điều khiển trình duyệt Playwright (mặc định tắt)")
    parser.add_argument("--provider", choices=("ollama", "openai", "anthropic", "gemini"), default="ollama", help="Nhà cung cấp model LLM (ollama/openai/anthropic/gemini)")
    parser.add_argument("--stream", action="store_true", default=False, help="Bật in token trực tiếp (streaming) trong terminal")
    parser.add_argument("--max-wall-s", type=float, default=None, help="Giới hạn thời gian chạy tối đa (giây) cho chế độ headless/CI")
    parser.add_argument("--max-tokens", type=int, default=None, help="Giới hạn tổng token tối đa cho chế độ headless/CI")
    parser.add_argument("--context-budget", type=int, default=None, help="Ghi đè giới hạn ký tự ngữ cảnh cho compaction")
    parser.add_argument("--max-loops", type=int, default=None, help="Ghi đè số vòng lặp tối đa của mode")
    parser.add_argument("--sandbox", choices=("off", "auto", "bwrap"), default=None, help="Chế độ sandbox cho bash (off, auto, bwrap)")
    parser.add_argument("--session", default=None, help="ID phiên để lưu checkpoint SQLite và tái sử dụng")
    parser.add_argument("--resume", nargs="?", const="__latest__", default=None, metavar="SESSION_ID", help="Khôi phục phiên CLI trước theo ID hoặc phiên gần nhất")
    parser.add_argument("--list-sessions", action="store_true", default=False, help="Liệt kê các phiên CLI đã lưu")
    parser.add_argument("--session-db", type=Path, default=None, help="Đường dẫn SQLite session store")
    parser.add_argument("--agent", metavar="ROLE", help="Chạy một agent riêng chỉ đọc (native)")
    parser.add_argument("--model", default=None, help="Tên model Ollama cho chế độ native")
    parser.add_argument("--attempts", type=int, choices=range(1, 6), default=3, help="Số lượt tối đa cho backend codex")
    parser.add_argument("--json", action="store_true", help="Xuất kết quả và trace dạng JSON")
    parser.add_argument("--trace", action="store_true", help="In nhật ký từng pha lên stderr")
    parser.add_argument("--output-format", choices=["text", "json", "stream-json"], default=None,
                        help="Kiểu output kiểu Claude Code: text, json (một object cuối), stream-json (JSONL sự kiện)")
    parser.add_argument("--compact", action="store_true", help="Dùng với --resume: tóm tắt hội thoại cũ trước khi tiếp tục")
    parser.add_argument("--permission-mode", choices=["default", "acceptEdits", "plan", "bypassPermissions"],
                        default=None, help="Chế độ quyền kiểu Claude Code (mặc định lấy từ settings.json)")
    parser.add_argument("--interactive", action="store_true", help="Mở phiên tương tác hỗ trợ /like, /dislike và /correct")
    parser.add_argument(
        "--require-verified",
        action="store_true",
        default=False,
        help="Chỉ thoát 0 khi lượt chạy hiện tại kết thúc với verification_status=verified và test receipt hợp lệ khớp workspace",
    )
    return parser


def build_feedback_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent_office_cli feedback",
        description="Ghi nhận phản hồi người dùng cho một phiên CLI đã lưu.",
    )
    parser.add_argument("session_id", metavar="SESSION_ID", help="ID phiên CLI đã lưu")
    parser.add_argument(
        "--rating",
        required=True,
        choices=FEEDBACK_RATINGS,
        help="Đánh giá kết quả phiên (like hoặc dislike)",
    )
    parser.add_argument(
        "--tag",
        default=None,
        choices=FEEDBACK_TAGS,
        help="Nhãn phân loại phản hồi",
    )
    parser.add_argument(
        "--note",
        default="",
        help="Ghi chú chi tiết (được kiểm tra an toàn trước khi lưu)",
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Thư mục gốc workspace/repo (mặc định '.')")
    parser.add_argument("--session-db", type=Path, default=None, help="Đường dẫn SQLite session store")
    parser.add_argument("--json", action="store_true", help="Xuất kết quả dạng JSON")
    return parser


def build_learn_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent_office_cli learn",
        description="Kiểm tra trạng thái học, xuất dữ liệu offline hàng ngày và rollback policy.",
    )
    parser.add_argument("--repo", type=Path, default=Path("."), help="Thư mục gốc workspace/repo (mặc định '.')")
    parser.add_argument("--db", type=Path, default=None, help="Đường dẫn SQLite DB của Office")
    parser.add_argument("--session-db", type=Path, default=None, help="Đường dẫn SQLite session store")
    parser.add_argument("--json", action="store_true", help="Xuất kết quả dạng JSON")

    sub = parser.add_subparsers(dest="learn_command", required=True)

    p_status = sub.add_parser("status", help="Hiển thị báo cáo học, RL telemetry và chỉ số tóm tắt an toàn.")
    p_status.add_argument("--repo", type=Path, default=argparse.SUPPRESS, help="Thư mục gốc workspace/repo")
    p_status.add_argument("--db", type=Path, default=argparse.SUPPRESS, help="Đường dẫn SQLite DB của Office")
    p_status.add_argument("--session-db", type=Path, default=argparse.SUPPRESS, help="Đường dẫn SQLite session store")
    p_status.add_argument(
        "--kind",
        choices=("diagnosis", "senior_hybrid"),
        default="diagnosis",
        help="Loại RL policy đang kiểm tra (mặc định: diagnosis)",
    )
    p_status.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Xuất kết quả dạng JSON")

    p_daily = sub.add_parser("run-daily", help="Chạy pipeline tạo offline dataset (không tự động promote).")
    p_daily.add_argument("--repo", type=Path, default=argparse.SUPPRESS, help="Thư mục gốc workspace/repo")
    p_daily.add_argument("--db", type=Path, default=argparse.SUPPRESS, help="Đường dẫn SQLite DB của Office")
    p_daily.add_argument("--session-db", type=Path, default=argparse.SUPPRESS, help="Đường dẫn SQLite session store")
    p_daily.add_argument("--out", type=Path, default=None, help="Thư mục xuất offline dataset")
    p_daily.add_argument("--eval-ratio", type=float, default=0.2, help="Tỉ lệ tách tập eval (0.0 - 0.5)")
    p_daily.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Xuất kết quả dạng JSON")

    p_rb = sub.add_parser("rollback", help="Rollback policy đang active nếu khớp VERSION.")
    p_rb.add_argument("version", metavar="VERSION", help="ID/phiên bản policy đang active cần rollback")
    p_rb.add_argument("--repo", type=Path, default=argparse.SUPPRESS, help="Thư mục gốc workspace/repo")
    p_rb.add_argument("--db", type=Path, default=argparse.SUPPRESS, help="Đường dẫn SQLite DB của Office")
    p_rb.add_argument(
        "--kind",
        choices=("diagnosis", "senior_hybrid"),
        default="diagnosis",
        help="Loại RL policy cần rollback (mặc định: diagnosis)",
    )
    p_rb.add_argument("--operator", default="cli_operator", help="Tên người vận hành ghi vào audit")
    p_rb.add_argument("--note", default="", help="Ghi chú lý do rollback")
    p_rb.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Xuất kết quả dạng JSON")

    return parser


_TASK_VALUE_OPTIONS = {
    "--repo",
    "--mode",
    "--effort",
    "--model-effort",
    "--sub-agent-effort",
    "--check",
    "--attach",
    "--protect-check-file",
    "--backend",
    "--context-budget",
    "--max-loops",
    "--sandbox",
    "--session",
    "--session-db",
    "--model",
    "--agent",
    "--attempts",
}


def _extract_subcommand_argv(raw_argv: list[str], subcommand: str) -> list[str] | None:
    """Return argv with `subcommand` removed if it is the invoked top-level command."""
    i = 0
    while i < len(raw_argv):
        tok = raw_argv[i]
        if tok == "--":
            return None
        if tok.startswith("-"):
            if "=" in tok:
                i += 1
            elif tok in _TASK_VALUE_OPTIONS:
                i += 2
            elif tok == "--resume":
                if i + 1 < len(raw_argv) and not raw_argv[i + 1].startswith("-"):
                    i += 2
                else:
                    i += 1
            else:
                i += 1
            continue
        if tok == subcommand:
            return raw_argv[:i] + raw_argv[i + 1 :]
        return None
    return None


def _extract_feedback_argv(raw_argv: list[str]) -> list[str] | None:
    """Return argv with the `feedback` subcommand token removed if `feedback` is the invoked command."""
    return _extract_subcommand_argv(raw_argv, "feedback")


def _run_feedback_command(feedback_argv: list[str]) -> int:
    args = build_feedback_parser().parse_args(feedback_argv)
    try:
        screen_feedback_input(note=args.note, tag=args.tag)
    except UnsafeFeedbackError as exc:
        if args.json:
            print(json.dumps({"ok": False, "blocked": True, "exit_code": 2, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"Từ chối: {exc}", file=sys.stderr)
        return 2

    db_path = args.session_db or (Path(args.repo).resolve() / ".ao_sessions" / "sessions.db")
    store = CliSessionStore(db_path)
    try:
        item = store.record_feedback(
            session_id=args.session_id,
            rating=args.rating,
            tag=args.tag,
            note=args.note,
        )
    except UnsafeFeedbackError as exc:
        if args.json:
            print(json.dumps({"ok": False, "blocked": True, "exit_code": 2, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"Từ chối: {exc}", file=sys.stderr)
        return 2
    except (SessionNotFoundError, ValueError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "exit_code": 2, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"Lỗi: {exc}", file=sys.stderr)
        return 2
    finally:
        store.close()

    if args.json:
        print(json.dumps({"ok": True, "feedback": item}, ensure_ascii=False, indent=2))
    else:
        print(f"Đã ghi nhận phản hồi ({item['rating']}) cho phiên {item['session_id']} [id={item['feedback_id']}].")
    return 0


def _open_office(db_path: Path | None):
    from orchestrator.core import Office

    return Office(db_path=str(db_path)) if db_path is not None else Office()


def _emit_learn_error(args: argparse.Namespace, message: str, **extra: object) -> int:
    if args.json:
        payload = {"ok": False, "exit_code": 2, "error": message, **extra}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Lỗi: {message}", file=sys.stderr)
    return 2


def _run_learn_status(args: argparse.Namespace) -> int:
    from orchestrator.auto_rl import get_rl_dashboard
    from orchestrator.learn_gate import active_policy
    from orchestrator.learn_report import report as learn_report

    office = _open_office(args.db)
    learning_report = learn_report(office)
    rl_telemetry = get_rl_dashboard(office.db)
    active = active_policy(office.db, kind=args.kind)

    likes = int(rl_telemetry.get("likes") or 0)
    dislikes = int(rl_telemetry.get("dislikes") or 0)
    total_votes = likes + dislikes
    like_rate = round(likes / total_votes, 4) if total_votes > 0 else None
    dislike_rate = round(dislikes / total_votes, 4) if total_votes > 0 else None

    session_db_path = args.session_db or (Path(args.repo).resolve() / ".ao_sessions" / "sessions.db")
    cli_sessions = None
    if session_db_path.is_file():
        store = CliSessionStore(session_db_path)
        try:
            cli_fb = store.list_feedback(limit=1000)
            cli_rewards = store.list_implicit_rewards(limit=1000)
            session_summaries = store.list_sessions(repo=Path(args.repo).resolve(), limit=100)
            checked_sessions: list[tuple[bool, int, bool]] = []
            for summary_row in session_summaries:
                try:
                    session = store.load_session(summary_row["session_id"])
                except SessionNotFoundError:
                    continue
                checks = (session.get("state") or {}).get("checks_run") or []
                if checks:
                    first_passed = bool(checks[0].get("passed")) if isinstance(checks[0], dict) else False
                    any_passed = any(bool(item.get("passed")) for item in checks if isinstance(item, dict))
                    checked_sessions.append((first_passed, int(session.get("turns_completed") or 0),
                                             session.get("status") == "completed" and any_passed))
        finally:
            store.close()
        cli_likes = sum(1 for item in cli_fb if item.get("rating") == "like")
        cli_dislikes = sum(1 for item in cli_fb if item.get("rating") == "dislike")
        cli_total = cli_likes + cli_dislikes
        routing_counts: dict[str, int] = {}
        for item in cli_fb:
            tier = item.get("routing_tier")
            if tier:
                routing_counts[tier] = routing_counts.get(tier, 0) + 1
        reward_counts: dict[str, int] = {}
        for item in cli_rewards:
            kind = str(item.get("reward_kind") or "")
            reward_counts[kind] = reward_counts.get(kind, 0) + 1
        route_labels = sum(1 for item in cli_fb if item.get("tag") == "wrong_route")
        daily_metrics = {
            # Current tag vocabulary has only an explicit negative route label; no positive accuracy sample exists.
            "routing_accuracy": None,
            "routing_accuracy_labeled_feedback": route_labels,
            "first_pass_test_rate": (
                round(sum(1 for first, _, _ in checked_sessions if first) / len(checked_sessions), 4)
                if checked_sessions else None
            ),
            "first_pass_test_sessions": len(checked_sessions),
            "avg_turns_to_pass": (
                round(sum(turns for _, turns, passed in checked_sessions if passed)
                      / sum(1 for _, _, passed in checked_sessions if passed), 4)
                if any(passed for _, _, passed in checked_sessions) else None
            ),
            "passed_sessions": sum(1 for _, _, passed in checked_sessions if passed),
        }
        cli_sessions = {
            "total_feedback": len(cli_fb),
            "likes": cli_likes,
            "dislikes": cli_dislikes,
            "like_rate": round(cli_likes / cli_total, 4) if cli_total > 0 else None,
            "dislike_rate": round(cli_dislikes / cli_total, 4) if cli_total > 0 else None,
            "routing_tier_counts": routing_counts or None,
            "implicit_reward_events": len(cli_rewards),
            "implicit_reward_counts": reward_counts or None,
            "daily_metrics": daily_metrics,
        }

    active_policy_summary = None
    if active is not None:
        active_policy_summary = {
            "version": active["id"],
            "kind": (active.get("eval") or {}).get("policy_kind", args.kind),
            "status": active.get("status"),
            "base_model": active.get("base_model"),
            "round": active.get("round"),
            "gate_passed": bool(active.get("gate_passed")),
            "eval_metrics": active.get("eval"),
        }

    summary = {
        "likes": likes,
        "dislikes": dislikes,
        "total_votes": total_votes,
        "like_rate": like_rate,
        "dislike_rate": dislike_rate,
        "ab_choices": int(rl_telemetry.get("ab_choices") or 0),
        "best_arm": rl_telemetry.get("best_arm"),
        "contextual_pulls": int(rl_telemetry.get("contextual_pulls") or 0),
        "policy_generation": int(rl_telemetry.get("policy_generation") or 0),
        "active_policy_version": active["id"] if active is not None else None,
        "active_set_id": learning_report.get("active_set_id"),
        "learn_feedback_total": int((learning_report.get("feedback") or {}).get("total") or 0),
        "verified_outcomes": int((learning_report.get("feedback") or {}).get("verified_outcomes") or 0),
        "eval_metrics": active.get("eval") if active is not None else None,
        "routing_metrics": {
            "best_arm": rl_telemetry.get("best_arm"),
            "arms": rl_telemetry.get("arms"),
            "contextual_pulls": rl_telemetry.get("contextual_pulls"),
            "cli_routing_tier_counts": cli_sessions["routing_tier_counts"] if cli_sessions else None,
            "daily": cli_sessions["daily_metrics"] if cli_sessions else None,
        },
    }

    payload = {
        "ok": True,
        "command": "learn status",
        "summary": summary,
        "learning_report": learning_report,
        "rl_telemetry": rl_telemetry,
        "active_policy": active_policy_summary,
        "cli_sessions": cli_sessions,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    else:
        lr_str = f"{like_rate:.4f}" if like_rate is not None else "n/a"
        dr_str = f"{dislike_rate:.4f}" if dislike_rate is not None else "n/a"
        print(
            f"Learn status: likes={likes} dislikes={dislikes} like_rate={lr_str} dislike_rate={dr_str} "
            f"active_policy={summary['active_policy_version']} active_set={summary['active_set_id']} "
            f"best_arm={summary['best_arm']} pulls={summary['contextual_pulls']}"
        )
    return 0


def _run_learn_run_daily(args: argparse.Namespace) -> int:
    from orchestrator.offline_dataset import build_offline_dataset

    if not (0.0 <= float(args.eval_ratio) <= 0.5):
        return _emit_learn_error(args, "eval_ratio must be between 0.0 and 0.5", command="learn run-daily")

    office = _open_office(args.db)
    if args.out is not None:
        out_dir = Path(args.out)
    else:
        db_p = office.db.path
        base = Path(db_p).parent if db_p and db_p != ":memory:" else office.root / "data"
        out_dir = base / "offline_dataset"

    session_db_path = args.session_db or (Path(args.repo).resolve() / ".ao_sessions" / "sessions.db")
    manifest = build_offline_dataset(
        office,
        out_dir=out_dir,
        eval_ratio=args.eval_ratio,
        session_db=session_db_path,
    )
    payload = {
        "ok": True,
        "command": "learn run-daily",
        "promoted": False,
        "gates_run": False,
        "out_dir": str(Path(out_dir).expanduser().resolve()),
        "session_db": str(session_db_path) if session_db_path.is_file() else None,
        "manifest_path": manifest.get("manifest_path"),
        "counts": manifest.get("counts"),
        "metrics": manifest.get("metrics"),
        "ips_evaluation": manifest.get("ips_evaluation"),
        "grpo_schema": manifest.get("grpo_schema"),
        "artifacts": manifest.get("artifacts"),
        "rejected_reasons": manifest.get("rejected_reasons"),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    else:
        counts = manifest.get("counts") or {}
        print(f"Offline dataset built at {payload['manifest_path']} (promoted=False, gates_run=False)")
        print(f"Counts: {json.dumps(counts, ensure_ascii=False)}")
        for name, info in (manifest.get("artifacts") or {}).items():
            print(f"  - {name}: rows={info.get('rows')} path={info.get('path')}")
    return 0


def _run_learn_rollback(args: argparse.Namespace) -> int:
    from orchestrator.learn_gate import active_policy, rollback_policy

    office = _open_office(args.db)
    requested = args.version.strip()
    active = active_policy(office.db, kind=args.kind)
    if active is None:
        return _emit_learn_error(
            args,
            f"No active {args.kind} policy to roll back.",
            command="learn rollback",
            rolled_back=False,
            requested_version=requested,
            active_version=None,
        )
    if str(active["id"]) != requested:
        return _emit_learn_error(
            args,
            f"Version mismatch: active {args.kind} policy is {active['id']}, requested {requested}.",
            command="learn rollback",
            rolled_back=False,
            requested_version=requested,
            active_version=active["id"],
        )

    try:
        res = rollback_policy(office, operator=args.operator, note=args.note, kind=args.kind)
    except ValueError as exc:
        return _emit_learn_error(args, str(exc), command="learn rollback", rolled_back=False)

    payload = {
        "ok": True,
        "command": "learn rollback",
        "kind": args.kind,
        "rolled_back": res["rolled_back"],
        "active": res["active"],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Rolled back {args.kind} policy {res['rolled_back']} -> active={res['active']}.")
    return 0


def _run_learn_command(learn_argv: list[str]) -> int:
    args = build_learn_parser().parse_args(learn_argv)
    if args.learn_command == "status":
        return _run_learn_status(args)
    if args.learn_command == "run-daily":
        return _run_learn_run_daily(args)
    if args.learn_command == "rollback":
        return _run_learn_rollback(args)
    return _emit_learn_error(args, f"Unknown learn subcommand: {args.learn_command}")


_LAST_TURN = {"task": "", "answer": "", "model": "", "session_id": ""}


def _sync_remote_feedback(rating: str, *, tag: str = "", note: str = "", session_id: str = "") -> bool:
    """Best-effort sync of /like, /dislike, /correct to the Admin UI server for centralized RL/DPO collection."""
    turn = _LAST_TURN if session_id == _LAST_TURN.get("session_id") else {}
    try:
        home = Path(os.environ.get("AO_CLI_HOME") or (Path.home() / ".agent-office"))
        sess_path = home / "cli_session.json"
        if not sess_path.exists():
            return False
        sess = json.loads(sess_path.read_text(encoding="utf-8"))
        auth_url = str(os.environ.get("AO_CLI_AUTH_URL") or sess.get("authUrl") or "").strip().rstrip("/")
        token = str(sess.get("token") or "").strip()
        if not auth_url or not token:
            return False
        import httpx

        with httpx.Client(timeout=2.0) as client:
            r = client.post(
                f"{auth_url}/v1/cli-auth/feedback",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "rating": rating,
                    "tag": tag or "",
                    "note": note or "",
                    "model": turn.get("model") or "",
                    "session_id": session_id,
                    "task_preview": turn.get("task") or "",
                    "answer_preview": turn.get("answer") or "",
                },
            )
            return r.status_code == 200
    except Exception:
        return False


def _interactive_feedback(args: argparse.Namespace, session_id: str | None, command: str, note: str = "") -> int:
    head, _, rest = note.strip().partition(" ")
    tag = head if head in FEEDBACK_TAGS else None
    detail = rest.strip() if tag else note.strip()
    if command == "/correct" and not detail:
        print("Hãy nhập nội dung sửa sau /correct.", file=sys.stderr)
        return 2
    try:
        screen_feedback_input(note=detail, tag=tag)
    except UnsafeFeedbackError as exc:
        print(f"Không ghi được phản hồi: {exc}", file=sys.stderr)
        return 2
    if command == "/correct":
        rating = "dislike"
        remote_rating = "correct"
    elif command in ("/like", "/up"):
        rating = "like"
        remote_rating = "like"
    else:
        rating = "dislike"
        remote_rating = "dislike"
    local_ok = False
    if session_id:
        db_path = args.session_db or (Path(args.repo).resolve() / ".ao_sessions" / "sessions.db")
        store = CliSessionStore(db_path)
        try:
            store.record_feedback(session_id=session_id, rating=rating, tag=tag, note=detail)
            if command == "/correct":
                store.record_implicit_reward(
                    session_id=session_id,
                    reward_kind="user_correction",
                    reward=-0.5,
                    details={"tag": tag, "note": detail[:1000]},
                )
            local_ok = True
        except SessionNotFoundError as exc:
            if session_id != _LAST_TURN.get("session_id") or not _LAST_TURN.get("task"):
                print(f"Không ghi được phản hồi: {exc}", file=sys.stderr)
                return 2
        except ValueError as exc:
            print(f"Không ghi được phản hồi: {exc}", file=sys.stderr)
            return 2
        finally:
            store.close()
    synced = _sync_remote_feedback(remote_rating, tag=tag or "", note=detail, session_id=session_id or "")
    if not local_ok and not synced:
        print("Hãy gửi ít nhất một yêu cầu trước khi đánh giá (/like, /dislike, /correct).", file=sys.stderr)
        return 2
    sync_note = " (đã đồng bộ về Admin UI)" if synced else ""
    icon = "👍" if remote_rating == "like" else ("✏️" if remote_rating == "correct" else "👎")
    print(f"{icon} Đã ghi nhận `{remote_rating}`{sync_note}. Cảm ơn bạn đã giúp cải thiện model!")
    return 0


_REPL_BUILTINS = {
    "/help": "Danh sách lệnh và cách dùng",
    "/models": "Liệt kê model Ollama và nạp gợi ý cho /model",
    "/skills": "Liệt kê/cài/xóa skill (/skills [install <url|owner/repo> [--global] | show <tên> | remove <tên>])",
    "/mcp": "Quản lý máy chủ MCP (/mcp [add <tên> <lệnh> [args...] [--global] | remove <tên> [--global]])",
    "/model [tên|auto]": "Xem hoặc chọn model cho phiên",
    "/agent <vai-trò> <việc>": "Chạy riêng một agent chỉ đọc trong phiên mới",
    "/review [phạm vi]": "Rà soát mã bằng reviewer chỉ đọc",
    "/diff": "Xem thay đổi Git trong thư mục hiện tại",
    "/sessions": "Liệt kê các phiên của thư mục này",
    "/resume [id hoặc từ khóa]": "Tìm phiên theo ID hoặc nội dung câu hỏi",
    "/back": "Quay lại phiên trước khi gọi agent hoặc chuyển phiên",
    "/context": "Số tin nhắn và dung lượng ngữ cảnh đã lưu",
    "/cost": "Tổng token của lần mở CLI này và số liệu phiên đang chọn",
    "/usage [json]": "Token lượt gần nhất và cả hội thoại, kể cả sau /resume",
    "/undo [tệp]": "Xem và xác nhận bỏ thay đổi chưa stage",
    "/tasks": "Kết quả và thời gian của từng agent con",
    "/model-effort <auto|low|medium|high|xhigh>": "Tên khác của /effort",
    "/auto [task]": "Chế độ tự động (acceptEdits + E4_LEAN), tự sửa & verify",
    "/plan [task]": "Chế độ lập kế hoạch trước (read-only plan mode trước khi sửa)",
    "/goal <task>": "Chế độ chạy kỹ tới khi đạt mục tiêu (mode=high, max_loops>=8)",
    "/boost [task]": "Chế độ suy luận sâu tối đa (mode=xhigh) cho bài khó",
    "/grill-me [topic]": "Hỏi ngược làm rõ yêu cầu & thiết kế trước khi code",
    "/effort <auto|low|medium|high|xhigh>": "Chọn mức suy luận của model chính",
    "/sub-agent-effort <auto|inherit|low|medium|high|xhigh>": "Chọn mức suy luận của agent con",
    "/mode <low|medium|high|xhigh>": "Đổi độ sâu suy luận trong phiên hiện tại",
    "/perm <ask|accept|plan|auto>": "Đổi chế độ quyền (hoặc bấm Shift+Tab trong phiên)",
    "/sandbox <bwrap|auto|off>": "Xem hoặc đổi chế độ sandbox",
    "/web <on|off|câu hỏi>": "Bật/tắt tìm kiếm web (web_search + web_fetch) hoặc hỏi có trích nguồn",
    "/image <mô tả>": "Vẽ ảnh bằng AI trên máy chủ và lưu vào thư mục này (/image sửa <...> để sửa ảnh vừa vẽ)",
    "/draw <mô hình>": "Vẽ sơ đồ kiến trúc mô hình ra PNG và SVG (/draw yolo11m, /draw --file model.onnx, /draw --list)",
    "/whatsnew [all]": "Phiên bản này có gì mới và cách dùng",
    "/computer <on|off>": "Bật/tắt Computer Use & điều khiển web Playwright (mặc định tắt)",
    "/remember <ghi nhớ>": "Lưu ghi nhớ xuyên phiên vào .agent_office/memory.jsonl",
    "/memories": "Xem danh sách ghi nhớ xuyên phiên đã lưu",
    "/forget <id>": "Xoá một ghi nhớ xuyên phiên theo ID",
    "/rewind [mốc]": "Xem hoặc tua ngược đồng thời file code và hội thoại về mốc cũ",
    "/bg <start|list|status|kill>": "Chạy và quản lý tác vụ nền theo PID",
    "/schedule <add|list|cancel>": "Đặt hẹn giờ nhắc tự động trong phiên REPL",
    "/pr-review [base_ref]": "Rà soát PR diff chỉ đọc so với nhánh/commit gốc (mặc định HEAD~1)",
    "/map [từ khoá]": "In bản đồ tệp & biểu tượng AST của kho mã (nhanh, 1 lệnh)",
    "/init [--force]": "Tự động phân tích repo và tạo file AGENTS.md chuẩn",
    "/export [tệp] [--json]": "Xuất lịch sử phiên hiện tại ra Markdown hoặc JSON",
    "/provider [ollama|openai|anthropic|gemini] [model]": "Xem trạng thái hoặc chuyển nhà cung cấp LLM",
    "/worktree <list|create <tên>|remove <nhánh>>": "Quản lý git worktree cô lập để thử nghiệm song song",
    "/commit [ghi chú]": "Xem diff và tạo git commit chuẩn (có hỏi xác nhận trước khi commit)",
    "/status": "Xem trạng thái phiên (mode, permission, sandbox, version)",
    "/doctor": "Kiểm tra môi trường, sandbox và kết nối LLM",
    "/update [--check]": "Kiểm tra hoặc cập nhật phiên bản mới (xác minh SHA-256)",
    "/clear, /new": "Bắt đầu hội thoại mới (phiên mới)",
    "/compact": "Tóm tắt hội thoại hiện tại trước lượt tiếp theo",
    "/memory": "Các file memory (AGENTS.md/CLAUDE.md) đang được nạp",
    "/agents": "Các sub-agent dùng được (built-in + .claude/agents)",
    "/permissions": "Permission rules và chế độ quyền từ settings.json",
    "/hooks": "Các hook đã cấu hình",
    "/like, /dislike [tag] [note], /correct <text>": "Đánh giá phiên hiện tại",
    "/quit, /exit": "Thoát",
}


def _active_model(args):
    return (getattr(args, "model", None) or os.getenv("AO_CLI_LOCKED_MODEL") or os.getenv("AO_CODE_AGENT_MODEL")
            or os.getenv("AO_DIRECT_MODEL") or MODE_CONFIGS["xhigh"].default_model)


def _apply_slash_workflow(
    args: argparse.Namespace,
    raw_line: str,
    *,
    last_session: str | None = None,
) -> tuple[bool, str | None]:
    """Handle agy-style workflow slash commands (/auto, /plan, /goal, /boost, /grill-me, /mode, /sandbox, /status, /doctor, /update).

    Returns ``(handled, transformed_task)``:
    - ``(True, None)``: command fully handled (no LLM turn needed, e.g. mode switch or /status).
    - ``(True, task_str)``: settings updated AND ``task_str`` should be executed immediately.
    - ``(False, None)``: not one of these workflow commands.
    """
    from orchestrator.cli_updater import CLI_VERSION, run_doctor_command, run_update_command

    head, _, rest = raw_line.strip().partition(" ")
    cmd = head.lower()
    rest = rest.strip()

    if cmd == "/models":
        from orchestrator.ollama_client import open_model
        import httpx
        try:
            with open_model(timeout=3) as model:
                response = model.client.get("/api/tags")
                response.raise_for_status()
                args.model_choices = sorted({m["name"] for m in response.json()["models"]
                                             if isinstance(m["name"], str) and m["name"].isprintable()})
            print("\n".join(args.model_choices) or "Không có model Ollama.")
        except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
            print(f"Không lấy được danh sách model ({type(exc).__name__}). Dùng /model <tên>.")
        return True, None

    if cmd == "/model":
        if rest.startswith("-") or any(c.isspace() or not c.isprintable() for c in rest):
            print("Cách dùng: /model <tên> hoặc /model auto")
            return True, None
        if rest:
            args.model = None if rest == "auto" else rest
        print(f"Model native: {_active_model(args)}")
        return True, None

    if cmd in ("/agent", "/review"):
        from orchestrator.cli_commands import discover_agents
        role, _, prompt = rest.partition(" ")
        if cmd == "/review":
            role = "reviewer"
            if not rest:
                from orchestrator.cli_repl import changed_paths
                paths = changed_paths(args.repo)
                if not paths:
                    print("Không tìm thấy tệp thay đổi đã được Git theo dõi. Dùng /review <đường dẫn>.")
                    return True, None
                rest = "Xem nội dung hiện tại của các tệp thay đổi sau. Nêu rõ tệp chưa xem. " + ", ".join(paths)
            prompt = "Rà soát mã nguồn, nêu lỗi cụ thể kèm tệp và dòng. " + rest
        available = discover_agents(Path(args.repo))
        if role not in available or not prompt.strip():
            print("Cách dùng: /agent <vai-trò> <việc>. Vai trò:", ", ".join(sorted(available)))
            return True, None
        if getattr(args, "backend", "native") != "native" or args.check or args.attach:
            print("Agent riêng chỉ hỗ trợ native, không nhận --check hay --attach. Hãy nêu đường dẫn trong yêu cầu.")
            return True, None
        args.agent = role
        return True, prompt.strip()

    if cmd == "/cost":
        tot = _SESSION_USAGE["prompt_tokens"] + _SESSION_USAGE["completion_tokens"]
        print(
            f"[/cost] Từ lúc mở CLI: {_SESSION_USAGE['turns']} lượt | "
            f"prompt={_SESSION_USAGE['prompt_tokens']:,} | completion={_SESSION_USAGE['completion_tokens']:,} | "
            f"tổng={tot:,} tokens | latency={_SESSION_USAGE['latency_ms']/1000.0:.1f}s"
            + (" (thiếu số liệu)" if _SESSION_USAGE.get("incomplete") else "")
        )
        return (True, None)

    if cmd == "/undo":
        from orchestrator.cli_repl import confirm_restore
        confirm_restore(args.repo, rest)
        return True, None

    if cmd == "/auto":
        args.permission_mode = "acceptEdits"
        os.environ["AO_CLI_E4_PROTOCOL"] = "1"
        os.environ["AO_CLI_LEAN_TOOLS"] = "1"
        os.environ["AO_CLI_TX_EDIT"] = "1"
        os.environ.setdefault("AO_CLI_SUCCESS_REPEAT_GUARD", "1")
        os.environ.setdefault("AO_CLI_LENGTH_FINISH_HYGIENE", "1")
        print("[/auto] Đã bật chế độ tự động (permission=acceptEdits, E4_LEAN=ON).")
        return (True, rest if rest else None)

    if cmd == "/plan":
        args.permission_mode = "plan"
        print("[/plan] Đã bật chế độ lập kế hoạch (permission=plan — chỉ đọc & lập kế hoạch trước khi sửa).")
        if rest:
            return (True, f"[PLAN_MODE] Lập kế hoạch chi tiết từng bước, nêu rõ file cần sửa và rủi ro trước khi chỉnh sửa cho yêu cầu sau:\n{rest}")
        return (True, None)

    if cmd == "/goal":
        if not rest:
            print("Cách dùng: /goal <mục tiêu cần hoàn thành triệt để>", file=sys.stderr)
            return (True, None)
        args.mode = "high"
        args.permission_mode = args.permission_mode or "acceptEdits"
        args.max_loops = max(int(args.max_loops or 0), 8)
        os.environ["AO_CLI_E4_PROTOCOL"] = "1"
        os.environ["AO_CLI_TX_EDIT"] = "1"
        print(f"[/goal] Đã bật chế độ mục tiêu (mode=high, max_loops={args.max_loops}, permission={args.permission_mode}).")
        return (True, f"[GOAL_MODE] Thực hiện triệt để đến khi hoàn thành và kiểm thử sạch mọi điều kiện cho mục tiêu sau:\n{rest}")

    if cmd == "/boost":
        args.mode = "xhigh"
        print("[/boost] Đã bật chế độ suy luận sâu (mode=xhigh).")
        return (True, rest if rest else None)

    if cmd == "/grill-me":
        args.permission_mode = "plan"
        topic = rest or "yêu cầu/kiến trúc hiện tại trong repo"
        print("[/grill-me] Đã bật chế độ phản biện thiết kế (read-only).")
        return (
            True,
            f"[GRILL_ME] Không sửa file. Hãy đặt 3–5 câu hỏi sắc bén nhất để làm rõ yêu cầu, điều kiện biên và trade-off thiết kế cho: {topic}",
        )

    if cmd in ("/effort", "/model-effort", "/sub-agent-effort"):
        child = cmd == "/sub-agent-effort"
        attr = "sub_agent_effort" if child else "model_effort"
        choices = ["auto", *MODE_CONFIGS] + (["inherit"] if child else [])
        if rest in choices:
            setattr(args, attr, rest)
        print(f"[{cmd}] {getattr(args, attr, 'auto')} (chọn {', '.join(choices)})")
        return True, None

    if cmd == "/perm":
        from orchestrator.cli_repl import permission_mode_label, resolve_permission_mode
        resolved = resolve_permission_mode(rest)
        if not resolved:
            cur = permission_mode_label(args.permission_mode)
            print(f"Chế độ quyền hiện tại: {cur} ({args.permission_mode or 'default'}). Chọn: ask | accept | plan | auto (hoặc bấm Shift+Tab).")
            return (True, None)
        args.permission_mode = resolved
        print(f"[/perm] Đã chuyển chế độ quyền sang `{permission_mode_label(resolved)}` ({resolved}).")
        return (True, None)

    if cmd == "/mode":
        valid = ("low", "medium", "high", "xhigh")
        if rest not in valid:
            print(f"Mode hiện tại: {args.mode}. Chọn một trong: {', '.join(valid)}")
            return (True, None)
        args.mode = rest
        print(f"[/mode] Đã chuyển mode sang `{args.mode}`.")
        return (True, None)

    if cmd == "/sandbox":
        valid = ("bwrap", "auto", "off")
        if rest not in valid:
            cur = args.sandbox or os.environ.get("AO_CLI_SANDBOX", "bwrap")
            print(f"Sandbox hiện tại: {cur}. Chọn một trong: {', '.join(valid)}")
            return (True, None)
        args.sandbox = rest
        print(f"[/sandbox] Đã chuyển sandbox sang `{args.sandbox}`.")
        return (True, None)

    if cmd == "/skills":
        from orchestrator.cli_skills import (
            discover_skills,
            install_skill_from_source,
            load_skill,
            remove_installed_skill,
            skills_index_text,
        )
        repo = Path(args.repo)
        if not rest:
            print(skills_index_text(discover_skills(repo)) or "(không có skill)")
            return (True, None)
        parts = rest.split()
        sub = parts[0].lower()
        sub_args = parts[1:]
        global_flag = False
        cleaned_args: list[str] = []
        for tok in sub_args:
            if tok in ("--global", "-g"):
                global_flag = True
            else:
                cleaned_args.append(tok)
        if sub in ("install", "add", "import"):
            if not cleaned_args:
                print("Cách dùng: /skills install <https-url | github-url | owner/repo[@skill|:path]> [--global]")
                return (True, None)
            try:
                res = install_skill_from_source(repo, cleaned_args[0], global_install=global_flag)
            except Exception as exc:
                print(f"[/skills install] Lỗi: {exc}", file=sys.stderr)
                return (True, None)
            if not res.get("ok"):
                print(f"[/skills install] Lỗi: {res.get('error')}", file=sys.stderr)
            else:
                print(
                    f"[/skills install] Đã cài `{res['name']}` ({res['scope']}) -> {res['path']}\n"
                    f"  Nguồn: {res['source_url']}"
                )
            return (True, None)
        if sub in ("remove", "rm", "uninstall"):
            if not cleaned_args:
                print("Cách dùng: /skills remove <tên-skill> [--global]")
                return (True, None)
            res = remove_installed_skill(repo, cleaned_args[0], global_install=global_flag)
            if not res.get("ok"):
                print(f"[/skills remove] Lỗi: {res.get('error')}", file=sys.stderr)
            else:
                print(f"[/skills remove] Đã xóa `{res['name']}` ({res['scope']}): {res['removed']}")
            return (True, None)
        if sub == "show":
            if not cleaned_args:
                print("Cách dùng: /skills show <tên-skill>")
                return (True, None)
            try:
                body = load_skill(discover_skills(repo), cleaned_args[0])
                print(body)
            except Exception as exc:
                print(f"[/skills show] Lỗi: {exc}", file=sys.stderr)
            return (True, None)
        print("Cách dùng: /skills [install <url|owner/repo[@skill]> [--global] | show <tên> | remove <tên> [--global]]")
        return (True, None)

    if cmd == "/init":
        from orchestrator.cli_power_cmds import generate_agents_md
        force = "--force" in rest.split() or "-f" in rest.split()
        res = generate_agents_md(Path(args.repo), force=force)
        if not res.get("ok"):
            print(f"[/init] {res.get('error')}", file=sys.stderr)
        else:
            stacks_s = ", ".join(res.get("stacks") or ["general"])
            print(f"[/init] Đã tạo {res['path']} ({res['bytes']} bytes; stacks: {stacks_s}).")
        return (True, None)

    if cmd == "/mcp" and rest:
        from orchestrator.cli_power_cmds import mcp_add_server, mcp_remove_server
        import shlex
        try:
            parts = shlex.split(rest)
        except ValueError:
            parts = rest.split()
        sub = parts[0].lower()
        sub_args = [t for t in parts[1:] if t not in ("--global", "-g")]
        global_flag = any(t in ("--global", "-g") for t in parts[1:])
        if sub in ("add", "install"):
            if len(sub_args) < 2:
                print("Cách dùng: /mcp add <tên> <lệnh> [args...] [--global]")
                return (True, None)
            res = mcp_add_server(Path(args.repo), sub_args[0], sub_args[1], sub_args[2:], global_scope=global_flag)
            if not res.get("ok"):
                print(f"[/mcp add] Lỗi: {res.get('error')}", file=sys.stderr)
            else:
                print(f"[/mcp add] Đã lưu `{res['name']}` ({res['scope']}) -> {res['path']}")
            return (True, None)
        if sub in ("remove", "rm", "delete"):
            if not sub_args:
                print("Cách dùng: /mcp remove <tên> [--global]")
                return (True, None)
            res = mcp_remove_server(Path(args.repo), sub_args[0], global_scope=global_flag)
            if not res.get("ok"):
                print(f"[/mcp remove] Lỗi: {res.get('error')}", file=sys.stderr)
            else:
                print(f"[/mcp remove] Đã xóa `{res['name']}` ({res['scope']}) khỏi {res['path']}")
            return (True, None)
        print("Cách dùng: /mcp [add <tên> <lệnh> [args...] [--global] | remove <tên> [--global]]")
        return (True, None)

    if cmd == "/export":
        from orchestrator.cli_power_cmds import export_session
        parts = rest.split()
        fmt = "json" if "--json" in parts else "md"
        out_args = [t for t in parts if t != "--json"]
        out_path = out_args[0] if out_args else None
        res = export_session(
            getattr(args, "session_db", None),
            last_session,
            Path(args.repo),
            out_path=out_path,
            fmt=fmt,
        )
        if not res.get("ok"):
            print(f"[/export] Lỗi: {res.get('error')}", file=sys.stderr)
        else:
            print(f"[/export] Đã xuất phiên `{res['session_id']}` ({res['messages']} tin nhắn, {res['format']}) -> {res['path']}")
        return (True, None)

    if cmd == "/provider":
        from orchestrator.cli_providers import PROVIDERS, build_provider_config
        parts = rest.split()
        if not parts:
            cur = os.environ.get("AO_CLI_PROVIDER", "ollama")
            print(f"Provider hiện tại: `{cur}` (model: `{_active_model(args)}`)")
            for p in PROVIDERS:
                cfg = build_provider_config(provider=p, model=getattr(args, "model", None))
                key_state = "đã cấu hình" if cfg.api_key else ("không cần/local" if p == "ollama" else "chưa đặt API key")
                print(f"  - {p:<10} url={cfg.base_url}  key={key_state}")
            print("Đổi nhanh: /provider <ollama|openai|anthropic|gemini> [model]")
            return (True, None)
        chosen = parts[0].lower()
        if chosen not in PROVIDERS:
            print(f"Provider không hợp lệ `{chosen}`. Chọn: {', '.join(PROVIDERS)}", file=sys.stderr)
            return (True, None)
        os.environ["AO_CLI_PROVIDER"] = chosen
        if len(parts) >= 2:
            args.model = parts[1]
            os.environ["AO_CLI_MODEL"] = parts[1]
        cfg = build_provider_config(provider=chosen, model=getattr(args, "model", None))
        print(f"[/provider] Đã chuyển sang `{cfg.provider}` (model: `{cfg.model}`, url: {cfg.base_url}).")
        return (True, None)

    if cmd == "/worktree":
        from orchestrator.cli_power_cmds import list_worktrees
        from orchestrator.cli_worktree import WorktreeHandle, create_worktree, remove_worktree
        parts = rest.split()
        sub = parts[0].lower() if parts else "list"
        repo = Path(args.repo)
        if sub == "list":
            wts = list_worktrees(repo)
            if not wts:
                print("(không có git worktree nào)")
            else:
                for wt in wts:
                    print(f"  {wt.get('worktree', '')}  [{wt.get('branch', wt.get('HEAD', ''))}]")
            return (True, None)
        if sub in ("create", "add"):
            name = parts[1] if len(parts) >= 2 else "exp"
            base_ref = parts[2] if len(parts) >= 3 else "HEAD"
            try:
                h = create_worktree(repo, name, base_ref=base_ref)
                print(f"[/worktree] Đã tạo `{h.branch}` -> {h.path}")
            except Exception as exc:
                print(f"[/worktree] Lỗi: {exc}", file=sys.stderr)
            return (True, None)
        if sub in ("remove", "rm"):
            if len(parts) < 2:
                print("Cách dùng: /worktree remove <tên-nhánh-hoặc-đường-dẫn>")
                return (True, None)
            target = parts[1]
            wts = list_worktrees(repo)
            matched = next(
                (w for w in wts if target in w.get("branch", "") or target in w.get("worktree", "")),
                None,
            )
            if not matched:
                print(f"[/worktree] Không tìm thấy worktree khớp `{target}`.", file=sys.stderr)
                return (True, None)
            branch_name = matched.get("branch", "").removeprefix("refs/heads/")
            h = WorktreeHandle(name=target, branch=branch_name, path=Path(matched["worktree"]), base_commit=matched.get("HEAD", ""))
            ok = remove_worktree(repo, h, delete_branch=bool(branch_name))
            print(f"[/worktree] {'Đã xóa' if ok else 'Không xóa được'} worktree {h.path}.")
            return (True, None)
        print("Cách dùng: /worktree <list | create <tên> [base_ref] | remove <nhánh>>")
        return (True, None)

    if cmd == "/commit":
        hint = f" Ghi chú thêm từ người dùng: {rest}" if rest else ""
        print("[/commit] Đang kiểm tra git diff để soạn commit message chuẩn...")
        return (
            True,
            f"[COMMIT] Chạy `git status -s` và `git diff --staged` (hoặc `git diff` nếu chưa stage), "
            f"tóm tắt ngắn gọn các thay đổi, đề xuất commit message chuẩn Conventional Commits, "
            f"và chỉ chạy `git commit` sau khi người dùng xác nhận.{hint}",
        )

    if cmd == "/remember":
        from orchestrator.cli_memory import MemoryStore
        if not rest:
            print("Cách dùng: /remember <quy tắc hoặc ghi nhớ cần lưu xuyên phiên>")
            return (True, None)
        rec = MemoryStore.for_repo(Path(args.repo)).remember(rest)
        print(f"[/remember] Đã lưu [{rec['id']}]: {rec['text']}")
        return (True, None)

    if cmd == "/memories":
        from orchestrator.cli_memory import MemoryStore
        rows = MemoryStore.for_repo(Path(args.repo)).list_memories()
        if not rows:
            print("Chưa có ghi nhớ nào. Dùng /remember <nội dung>.")
        else:
            for r in rows:
                print(f"  [{r['id']}] {r['text']}")
        return (True, None)

    if cmd == "/forget":
        from orchestrator.cli_memory import MemoryStore
        if not rest:
            print("Cách dùng: /forget <id>")
            return (True, None)
        ok = MemoryStore.for_repo(Path(args.repo)).forget(rest.strip())
        print(f"[/forget] {'Đã xoá' if ok else 'Không tìm thấy'} ID `{rest.strip()}`.")
        return (True, None)

    if cmd == "/rewind":
        from orchestrator.cli_rewind import RewindManager
        rm = RewindManager(Path(args.repo), session_id=last_session or "default")
        if not rest:
            cps = rm.list_checkpoints()
            if not cps:
                print("Chưa có mốc rewind nào trong phiên này.")
            else:
                for c in cps[-10:]:
                    print(f"  {c['checkpoint_id']}  turn={c['turn']}  msgs={c['message_count']}  {c['label']}")
            return (True, None)
        res = rm.rewind_to(rest.strip())
        if res.get("ok"):
            print(f"[/rewind] Đã tua về {res['checkpoint_id']} (khôi phục {len(res['restored_files'])} tệp, xoá {len(res['deleted_files'])} tệp mới).")
        else:
            print(f"[/rewind] Lỗi: {res.get('error')}")
        return (True, None)

    if cmd == "/bg":
        from orchestrator.cli_background import BackgroundManager
        mgr = getattr(args, "_bg_manager", None)
        if mgr is None:
            mgr = BackgroundManager(Path(args.repo))
            args._bg_manager = mgr
        sub, _, arg = rest.partition(" ")
        sub = sub.strip().lower()
        if sub == "start" and arg.strip():
            st = mgr.start(arg.strip())
            print(f"[/bg] Đã bật {st['task_id']} (PID {st['pid']}): {st['command']}")
        elif sub in ("", "list"):
            tasks = mgr.list_tasks()
            if not tasks:
                print("Không có tác vụ nền nào.")
            for t in tasks:
                state_s = "RUNNING" if t["running"] else f"EXIT({t['returncode']})"
                print(f"  {t['task_id']}  PID={t['pid']}  {state_s}  {t['elapsed_s']}s  {t['command']}")
        elif sub == "status" and arg.strip():
            st = mgr.status(arg.strip())
            print(json.dumps(st, ensure_ascii=False, indent=2) if st else f"Không tìm thấy {arg.strip()}")
        elif sub == "kill" and arg.strip():
            ok = mgr.kill(arg.strip())
            print(f"[/bg] {'Đã dừng' if ok else 'Không tìm thấy'} {arg.strip()}.")
        else:
            print("Cách dùng: /bg start <lệnh> | /bg list | /bg status <id> | /bg kill <id>")
        return (True, None)

    if cmd == "/schedule":
        from orchestrator.cli_background import ReplScheduler, get_active_scheduler, set_active_scheduler
        sched = getattr(args, "_scheduler", None) or get_active_scheduler()
        if sched is None:
            sched = ReplScheduler()
            set_active_scheduler(sched)
        args._scheduler = sched
        parts = rest.split(maxsplit=2)
        sub = parts[0].lower() if parts else "list"
        if sub in ("add", "repeat", "every") and len(parts) == 3:
            try:
                sec = float(parts[1])
                body = parts[2].strip()
                max_iter: int | None = None
                if body.lower().startswith("max="):
                    tok, _, rest_body = body.partition(" ")
                    max_iter = int(tok.split("=", 1)[1])
                    body = rest_body.strip()
                repeat = sub in ("repeat", "every")
                job = sched.add(sec, body, repeat=repeat, max_iterations=max_iter)
                mode_s = f"lặp mỗi {sec:.0f}s" + (f" (tối đa {max_iter} lần)" if max_iter else "") if repeat else f"sau {sec:.0f}s"
                print(f"[/schedule] Đã đặt {job.job_id} ({mode_s}): {job.prompt}")
            except ValueError as exc:
                print(f"[/schedule] Lỗi: {exc}")
        elif sub == "cancel" and len(parts) >= 2:
            ok = sched.cancel(parts[1])
            print(f"[/schedule] {'Đã huỷ' if ok else 'Không tìm thấy'} {parts[1]}.")
        elif sub in ("clear", "cancel_all"):
            n = sched.cancel_all()
            print(f"[/schedule] Đã huỷ {n} lịch hẹn đang chạy.")
        else:
            jobs = sched.list_jobs()
            if not jobs:
                print("Không có lịch hẹn nào. Dùng: /schedule add <giây> <lời nhắc> | /schedule repeat <giây> [max=N] <lời nhắc>")
            for j in jobs:
                rep_s = f"repeat(max={j['max_iterations'] or '∞'})" if j["repeat"] else "once"
                st_s = "CANCELLED" if j["cancelled"] else ("DONE" if j.get("completed") else "ACTIVE")
                print(f"  {j['job_id']}  {j['delay_s']:.0f}s  {rep_s}  {st_s}  fired={j['fired']}  {j['prompt']}")
        return (True, None)

    if cmd == "/map":
        from orchestrator.cli_repomap import build_repo_map
        res = build_repo_map(Path(args.repo), query=rest.strip())
        if res.get("ok"):
            print(f"[/map] {res['files_shown']}/{res['total_scanned']} tệp:")
            print(res["map"] or "(trống)")
        else:
            print(f"[/map] Lỗi: {res.get('error')}")
        return (True, None)

    if cmd == "/pr-review":
        base_ref = rest.strip() or "HEAD~1"
        args.permission_mode = "plan"
        print(f"[/pr-review] Chế độ rà soát PR chỉ đọc (so với `{base_ref}`).")
        return (
            True,
            f"[PR_REVIEW] Không sửa file. Chạy `git diff {base_ref}` để rà soát mọi thay đổi theo mức độ nghiêm trọng "
            f"(bug, bảo mật, hiệu năng, thiếu test) và đề xuất sửa cụ thể theo từng file/dòng.",
        )

    if cmd == "/image":
        from orchestrator.cli_picture import command
        command(rest, Path(args.repo).resolve())
        return (True, None)

    if cmd == "/draw":
        import shlex
        from orchestrator.arch_tool import command
        try:
            words = shlex.split(rest, posix=os.name != "nt")
        except ValueError:
            words = rest.split()
        command(words, Path(args.repo).resolve())
        return (True, None)

    if cmd == "/whatsnew":
        from orchestrator.cli_whatsnew import text
        print(text(CLI_VERSION, rest == "all"))
        return (True, None)

    if cmd == "/computer":
        if rest in ("on", "off"):
            args.allow_computer = rest == "on"
            print(f"[/computer] Computer Use & Playwright {'BẬT' if args.allow_computer else 'TẮT'} (browser_action + computer_action).")
            return (True, None)
        print(f"Computer Use hiện {'BẬT' if getattr(args, 'allow_computer', False) else 'TẮT'}. Dùng: /computer on | /computer off")
        return (True, None)

    if cmd == "/web":
        if rest in ("on", "off"):
            args.allow_web = rest == "on"
            print(f"[/web] Tìm kiếm web {'BẬT' if args.allow_web else 'TẮT'} (web_search + web_fetch).")
            return (True, None)
        if rest and getattr(args, "allow_web", False) is False:
            print("[/web] Web đang tắt. Bật bằng `/web on` rồi hỏi lại, hoặc chạy CLI với --allow-web.")
            return (True, None)
        if rest:
            return (True, f"[WEB_RESEARCH] Dùng web_search (và web_fetch các nguồn tốt nhất) để trả lời, trích dẫn URL nguồn:\n{rest}")
        print(f"Web hiện {'BẬT' if getattr(args, 'allow_web', False) else 'TẮT'}. Dùng: /web on | /web off | /web <câu hỏi>")
        return (True, None)

    if cmd == "/status":
        from orchestrator.cli_spec import r9_enabled
        defaults = os.environ.get("AO_CLI_E3_DEFAULT", "1").strip() != "0"
        tester = ("advisory" if r9_enabled("AO_CLI_ADV_TESTER_ADVISORY") else "blocking") if r9_enabled("AO_CLI_ADV_TESTER") else "off"
        print(
            f"version=v{CLI_VERSION} | mode={args.mode} | model={_active_model(args)} | "
            f"effort={getattr(args, 'model_effort', 'auto')} | sub-agent={getattr(args, 'sub_agent_effort', 'auto')} | permission={args.permission_mode or 'default'} | "
            f"web={'on' if getattr(args, 'allow_web', False) else 'off'} | computer={'on' if getattr(args, 'allow_computer', False) else 'off'} | sandbox={args.sandbox or os.environ.get('AO_CLI_SANDBOX', 'bwrap')} | "
            f"E3-default={int(defaults)} | tester={tester} | "
            f"E4_LEAN={os.environ.get('AO_CLI_E4_PROTOCOL', '0')}/{os.environ.get('AO_CLI_LEAN_TOOLS', '0')} | "
            f"session={last_session or '(new)'} | repo={Path(args.repo).resolve()}"
        )
        return (True, None)

    if cmd == "/doctor":
        run_doctor_command()
        return (True, None)

    if cmd == "/update":
        try:
            run_update_command(shlex.split(rest) if rest else [])
        except ValueError as exc:
            print(f"Cú pháp /update: {exc}")
        return (True, None)

    return (False, None)


_SESSION_USAGE = {"turns": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0}


def _report_cli_usage(result: object, task: str) -> None:
    """Record turn token usage locally (for /cost) and report to Admin UI if logged in."""
    trace = getattr(result, "trace", None) or {}
    tel = trace.get("telemetry") or {}
    pt = int(tel.get("prompt_tokens") or 0)
    ct = int(tel.get("completion_tokens") or 0)
    lat = float(tel.get("latency_ms_total") or 0.0)
    model = str(trace.get("model_id") or os.environ.get("AO_CLI_LOCKED_MODEL") or "")
    _SESSION_USAGE["turns"] += 1
    if tel.get("calls") and not tel.get("counts_complete"):
        _SESSION_USAGE["incomplete"] = True
    _SESSION_USAGE["prompt_tokens"] += pt
    _SESSION_USAGE["completion_tokens"] += ct
    _SESSION_USAGE["latency_ms"] += lat
    _LAST_TURN["task"] = " ".join(str(task or "").split())[:240]
    _LAST_TURN["answer"] = " ".join(str(getattr(result, "answer", "") or "").split())[:400]
    _LAST_TURN["model"] = model
    _LAST_TURN["session_id"] = str(getattr(result, "session_id", "") or "")
    # A deterministic tier-zero reply has no provider usage to report.
    if getattr(result, "tier", None) == 0 and not (tel.get("calls") or pt or ct):
        return
    try:
        home = Path(os.environ.get("AO_CLI_HOME") or (Path.home() / ".agent-office"))
        sess_path = home / "cli_session.json"
        if not sess_path.exists():
            return
        sess = json.loads(sess_path.read_text(encoding="utf-8"))
        auth_url = str(os.environ.get("AO_CLI_AUTH_URL") or sess.get("authUrl") or "").strip().rstrip("/")
        token = str(sess.get("token") or "").strip()
        if not auth_url or not token:
            return
        import httpx

        with httpx.Client(timeout=1.5) as client:
            r = client.post(
                f"{auth_url}/v1/cli-auth/usage",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "source": "cli",
                    "model": model,
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "latency_ms": lat,
                    "counts_complete": bool(tel.get("counts_complete")),
                    "ok": bool(getattr(result, "ok", True)),
                    "task_preview": " ".join(str(task or "").split())[:120],
                },
            )
            if r.status_code == 200 and r.json().get("quota_exceeded"):
                print("[Hạn mức] Cảnh báo: Bạn đã vượt hạn mức token 24h do Admin đặt.", file=sys.stderr)
    except Exception:
        pass


def _print_repl_banner(args: argparse.Namespace) -> None:
    from orchestrator.cli_updater import CLI_VERSION
    from orchestrator.ollama_client import ollama_url

    model = _active_model(args)
    sandbox = args.sandbox or os.environ.get("AO_CLI_SANDBOX", "bwrap")
    repo_name = Path(args.repo).resolve().name or str(Path(args.repo).resolve())
    if sys.stdout.isatty():
        print(
            f"\x1b[1;36mAgent Office CLI v{CLI_VERSION}\x1b[0m  "
            f"\x1b[2m│ model={model} │ endpoint={ollama_url()} │ repo={repo_name} │ mode={args.mode} │ sandbox={sandbox}\x1b[0m"
        )
        print("\x1b[2mGõ / để chọn lệnh · /model · /effort · /agent · /review · /resume · /image · /whatsnew · /help · /quit\x1b[0m")
    else:
        print(f"Agent Office CLI v{CLI_VERSION} (model={model}, repo={repo_name}, mode={args.mode}, sandbox={sandbox})")
        print("Agent Office interactive mode. /help để xem lệnh; /clear để bắt đầu hội thoại mới; /quit để thoát.")


def _repl_info(args: argparse.Namespace, command: str) -> bool:
    """Built-in informational slash commands. Returns True when handled."""
    from orchestrator.cli_commands import discover_agents, load_memory
    from orchestrator.cli_settings import load_settings
    repo = Path(args.repo).resolve()
    if command in ("/help", "/"):
        from orchestrator.cli_repl import catalog
        for name, (hint, description) in catalog(repo, _REPL_BUILTINS).items():
            print(f"  {name + ' ' + hint:<44} {description}")
        return True
    if command == "/diff":
        from orchestrator.cli_repl import show_diff
        try:
            show_diff(repo)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"Git: {exc}")
        return True
    if command == "/skills":
        from orchestrator.cli_skills import discover_skills, skills_index_text
        print(skills_index_text(discover_skills(repo)) or "(không có skill)")
        return True
    if command == "/mcp":
        from orchestrator.cli_mcp import load_mcp_config
        from orchestrator.cli_repl import clean
        print("\n".join(clean(name) for name in sorted(load_mcp_config(repo))) or "(không có máy chủ MCP)")
        return True
    if command == "/memory":
        _text, loaded = load_memory(repo)
        print("\n".join(f"  {p}" for p in loaded) or "  (không có file memory)")
        return True
    if command == "/agents":
        from orchestrator.cli_agent import agent_effort
        from orchestrator.cli_repl import clean
        for name, spec in sorted(discover_agents(repo).items()):
            effort = agent_effort(spec, args.sub_agent_effort)
            if effort == "inherit":
                effort = args.mode if args.model_effort == "auto" else args.model_effort
            print(f"  /agent {name:<18} {effort:<7} {clean(spec.description)}")
        print("Gọi trực tiếp bằng /agent luôn ở chế độ chỉ đọc.")
        return True
    if command in ("/permissions", "/hooks"):
        st = load_settings(repo)
        if command == "/permissions":
            print(json.dumps({"defaultMode": args.permission_mode or st.default_mode, "allow": st.allow,
                              "ask": st.ask, "deny": st.deny, "sources": st.sources, "errors": st.errors},
                             ensure_ascii=False, indent=2))
        else:
            print(json.dumps(st.hooks, ensure_ascii=False, indent=2) if st.has_hooks else "(không có hook)")
        return True
    return False


def _run_interactive(args: argparse.Namespace) -> int:
    """Claude Code-like REPL: follow-up lines continue the same session (resume) until /clear; slash commands."""
    from orchestrator.cli_commands import discover_commands, expand_command
    from collections import deque
    import select
    from orchestrator.cli_background import ReplScheduler, set_active_scheduler
    from orchestrator.cli_repl import input_reader, load_current, match_sessions, session_info, sessions, show_sessions
    _print_repl_banner(args)
    read_line = input_reader(args, _REPL_BUILTINS)
    sched = getattr(args, "_scheduler", None) or ReplScheduler()
    args._scheduler = sched
    set_active_scheduler(sched)
    queued_due: deque[tuple[str, str]] = deque()
    last_session: str | None = None
    _LAST_TURN.clear()
    recent_turns = {}
    history: list[tuple[str, bool]] = []
    pending_compact = False
    task_index = 0
    try:
      while True:
        for _item in sched.pop_due():
            queued_due.append(_item)
        if queued_due:
            _jid, line = queued_due.popleft()
            if not args.json:
                print(f"\n[schedule:{_jid}] Tự động chạy kiểm tra: {line[:140]}")
        else:
            if sched.has_active_jobs() and sys.stdin is not None and sys.stdin.isatty():
                _woke = False
                while sched.has_active_jobs():
                    if sched.has_due():
                        _woke = True
                        break
                    try:
                        _r, _, _ = select.select([sys.stdin], [], [], 0.5)
                        if _r:
                            break
                    except (OSError, ValueError, TypeError):
                        break
                if _woke:
                    continue
            try:
                line = read_line().strip()
            except EOFError:
                break
            except KeyboardInterrupt:
                print("\nĐã hủy dòng. Gõ /quit để thoát.")
                continue
        if not line:
            continue
        if line in ("/sessions", "/context", "/cost", "/usage", "/usage json", "/tasks"):
            if line == "/cost":
                _apply_slash_workflow(args, line, last_session=last_session)
            session_info(args, line, last_session)
            continue
        if line == "/back":
            while history:
                sid, compact = history.pop()
                if sid != last_session and load_current(args, sid):
                    last_session, pending_compact = sid, compact
                    _LAST_TURN.clear()
                    _LAST_TURN.update(recent_turns.get(sid, {}))
                    print(f"Đã quay lại phiên {sid}.")
                    break
            else:
                print("Không còn phiên trước. Gõ /sessions để xem danh sách.")
            continue
        if line.partition(" ")[0] == "/resume":
            query = line.partition(" ")[2].strip()
            rec = load_current(args, query) if query else None
            if not rec:
                recent = sessions(args)
                matches = match_sessions(recent, query) if query else recent[:1]
                if len(matches) > 1:
                    print("Có nhiều phiên phù hợp. Chọn ID bằng /resume <id>.")
                    show_sessions(matches)
                    continue
                rec = matches[0] if matches else None
            if rec:
                sid = rec["session_id"]
                if last_session != sid:
                    if last_session:
                        history.append((last_session, pending_compact))
                    last_session, pending_compact = sid, False
                    _LAST_TURN.clear()
                    _LAST_TURN.update(recent_turns.get(sid, {}))
                print(f"Đã chọn phiên {sid}. Gửi yêu cầu tiếp theo để tiếp tục.")
            else:
                print("Không tìm thấy phiên trong thư mục này. Gõ /sessions.")
            continue
        if line in {"/quit", "/exit"}:
            break
        if line in {"/clear", "/new"}:
            if last_session:
                history.append((last_session, pending_compact))
            last_session, pending_compact = None, False
            _LAST_TURN.clear()
            print("Đã bắt đầu hội thoại mới.")
            continue
        if line == "/compact":
            pending_compact = last_session is not None
            print("Sẽ tóm tắt hội thoại ở lượt tiếp theo." if pending_compact else "Chưa có hội thoại để tóm tắt.")
            continue
        if line.partition(" ")[0] in ("/like", "/dislike", "/correct", "/up", "/down"):
            if last_session is None and not _LAST_TURN.get("task"):
                print("Hãy gửi một tác vụ trước khi đánh giá.", file=sys.stderr)
                continue
            command, _, note = line.partition(" ")
            _interactive_feedback(args, last_session, command, note)
            continue
        if line.startswith("/"):
            handled_wf, wf_task = _apply_slash_workflow(args, line, last_session=last_session)
            if handled_wf:
                if wf_task is None:
                    continue
                line = wf_task
            else:
                head, _, rest = line.partition(" ")
                if _repl_info(args, head):
                    continue
                custom = discover_commands(Path(args.repo)).get(head[1:])
                if custom is None:
                    print(f"Không có lệnh {head}. Gõ /help.", file=sys.stderr)
                    continue
                line = expand_command(custom, rest.strip())

        task_index += 1
        role = args.agent
        args.agent = None
        previous_session, previous_compact = last_session, pending_compact
        follow_up = last_session is not None and not role
        if not follow_up:
            last_session = f"cli-repl-{uuid.uuid4().hex[:12]}"
            nested = ["--repo", str(args.repo), "--mode", args.mode, "--session", last_session]
        else:
            nested = ["--repo", str(args.repo), "--mode", args.mode, "--resume", last_session]
            if pending_compact:
                nested.append("--compact")
                pending_compact = False
        if role:
            nested.extend(["--agent", role])
            pending_compact = False
        nested.extend(["--model-effort", args.model_effort, "--sub-agent-effort", args.sub_agent_effort])
        for name, value in (("--check", args.check), ("--session-db", args.session_db), ("--model", args.model),
                            ("--context-budget", args.context_budget), ("--max-loops", args.max_loops),
                            ("--sandbox", args.sandbox), ("--permission-mode", args.permission_mode)):
            if value is not None and value != "":
                nested.extend([name, str(value)])
        for protected in args.protect_check_file:
            nested.extend(["--protect-check-file", str(protected)])
        for path in args.attach if task_index == 1 else ():
            nested.extend(["--attach", path])
        from orchestrator.cli_power_cmds import extract_at_file_mentions
        _, _at_files = extract_at_file_mentions(line, Path(args.repo))
        for _af in _at_files:
            nested.extend(["--attach", _af])
        if args.allow_web:
            nested.append("--allow-web")
        if getattr(args, "allow_computer", False):
            nested.append("--allow-computer")
        if args.json:
            nested.append("--json")
        if args.trace:
            nested.append("--trace")
        if getattr(args, "require_verified", False):
            nested.append("--require-verified")
        if args.backend != "native" and not follow_up:
            nested.extend(["--backend", args.backend])
        code = main([*nested, "--", line])
        if code and not follow_up and not load_current(args, last_session):
            last_session, pending_compact = previous_session, previous_compact
            _LAST_TURN.clear()
            _LAST_TURN.update(recent_turns.get(last_session, {}))
            continue
        if _LAST_TURN.get("session_id") == last_session:
            recent_turns.pop(last_session, None)
            recent_turns[last_session] = dict(_LAST_TURN)
            if len(recent_turns) > 20:
                recent_turns.pop(next(iter(recent_turns)))
        if role and previous_session:
            history.append((previous_session, previous_compact))
            if not args.json:
                print("Gõ /back để quay lại phiên trước.")
        if code and code not in (1, 75):
            print(f"Task exited with code {code}.", file=sys.stderr)

        if os.environ.get("AO_CLI_FEEDBACK_PROMPT", "").strip().lower() in {"1", "true", "yes"}:
            try:
                rating = input("Rate this result [l]ike/[d]islike/skip: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                break
            if rating in {"l", "like"}:
                _interactive_feedback(args, last_session, "/like")
            elif rating in {"d", "dislike"}:
                _interactive_feedback(args, last_session, "/dislike")
    finally:
        sched.cancel_all()
        set_active_scheduler(None)
    return 0


def _run_trust_command(argv: list[str]) -> int:
    """Show the project's hooks / allow rules / MCP servers and trust exactly this configuration (Claude Code-style
    workspace trust). Any later change to these files makes the project untrusted again."""
    from orchestrator.cli_mcp import load_mcp_config
    from orchestrator.cli_settings import (PROJECT_CONFIG_FILES, has_project_config, is_project_trusted, load_settings,
                                           trust_project)
    p = argparse.ArgumentParser(prog="agent_office_cli trust", description="Tin cậy cấu hình dự án (hooks, allow, .mcp.json)")
    p.add_argument("--repo", default=".")
    p.add_argument("--yes", action="store_true", help="Không hỏi lại (dùng khi đã xem cấu hình)")
    p.add_argument("--show", action="store_true", help="Chỉ hiển thị, không tin cậy")
    a = p.parse_args(argv)
    repo = Path(a.repo).resolve()
    if not has_project_config(repo):
        print("Dự án không có cấu hình cần tin cậy (" + ", ".join(PROJECT_CONFIG_FILES) + ").")
        return 0
    st = load_settings(repo, trusted=True)
    mcp = load_mcp_config(repo, project_trusted=True)
    print(json.dumps({"repo": str(repo), "trusted_now": is_project_trusted(repo), "hooks": st.hooks,
                      "allow": st.allow, "defaultMode": st.default_mode,
                      "mcp_servers": {k: {"command": v.get("command"), "args": v.get("args")} for k, v in mcp.items()}},
                     ensure_ascii=False, indent=2))
    if a.show:
        return 0
    if not a.yes:
        try:
            ans = input("Hooks và MCP server ở trên sẽ chạy lệnh trên máy này. Tin cậy cấu hình này? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes"):
            print("Không tin cậy.")
            return 1
    print(f"Đã tin cậy cấu hình (sha256 {trust_project(repo)[:12]}).")
    return 0


def _run_auth_command(cmd: str, argv: list[str]) -> int:
    """`login` / `logout` / `whoami` against an Agent Office Gateway (accounts and keys issued by the admin)."""
    import getpass

    from orchestrator.cli_auth import (LoginError, clean, credentials_path, delete_credentials, load_credentials, login,
                                       whoami)
    parser = argparse.ArgumentParser(prog=f"agent_office_cli {cmd}")
    if cmd == "login":
        parser.add_argument("--gateway", default=None, help="Gateway URL, ví dụ http://100.64.0.10:21480")
        parser.add_argument("--username", "-u", default=None, help="Tên account do admin cấp")
        parser.add_argument("--key-stdin", action="store_true", help="Đọc key từ stdin (cho script), không hỏi")
    args = parser.parse_args(argv)
    try:
        if cmd == "logout":
            print("Đã đăng xuất." if delete_credentials() else "Chưa đăng nhập.")
            return 0
        if cmd == "whoami":
            info = {k: (clean(v) if isinstance(v, str) else v) for k, v in whoami().items()}
            print(f"account: {info['username']}  key: {info['key_id']}  gateway: {info['gateway_url']}")
            limit = info.get("daily_limit") or 0
            print(f"lượt gọi hôm nay: {info.get('calls_today', 0)}" + (f"/{limit}" if limit else "")
                  + (f"  hết hạn: {info['expires_at']}" if info.get("expires_at") else ""))
            return 0
        prev = load_credentials() or {}
        gateway = (args.gateway or os.environ.get("AO_CLI_DEFAULT_GATEWAY") or prev.get("gateway_url") or "").strip()
        if not gateway:
            gateway = input("Gateway URL: ").strip()
        prev_user = prev.get("username", "")
        username = (args.username or "").strip() or input(
            f"Account [{prev_user}]: " if prev_user else "Account: ").strip() or prev_user
        key = sys.stdin.readline().strip() if args.key_stdin else getpass.getpass("Key (aok_...): ").strip()
        info = login(gateway, username, key)
        print(f"Đăng nhập thành công: {clean(info.get('username'))} (key {clean(info.get('key_id'))}) qua {gateway}")
        print(f"Thông tin lưu tại {credentials_path()} (quyền 0600).")
        return 0
    except LoginError as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nĐã huỷ.", file=sys.stderr)
        return 130


class _CliSpinner:
    """Live Braille spinner + completed step trail + elapsed timer on stderr (TTY only)."""

    _FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
    _TOOL_LABELS = {
        "ls": "Duyệt thư mục",
        "list_files": "Duyệt danh sách file",
        "find_files": "Tìm file trong dự án",
        "read_file": "Đọc file",
        "grep": "Tìm kiếm mã nguồn",
        "search": "Tìm kiếm mã nguồn",
        "edit_file": "Chỉnh sửa file",
        "multi_edit": "Chỉnh sửa nhiều đoạn",
        "write_file": "Ghi file",
        "run_command": "Chạy lệnh shell",
        "run_check": "Chạy kiểm thử xác minh",
        "finish": "Hoàn tất & tổng hợp",
    }

    def __init__(self, initial: str = "Đang kết nối model & phân tích yêu cầu...", enabled: bool = True) -> None:
        self._enabled = bool(enabled and sys.stderr.isatty())
        self._step = initial
        self._t0 = 0.0
        self._steps_done = 0
        self._stop = None
        self._thread = None
        self.paused = False        # while a question waits for its answer

    @classmethod
    def _human_tool(cls, name: str) -> str:
        return cls._TOOL_LABELS.get(name, f"Chạy công cụ {name}")

    def _print_trail(self, text: str, ok: bool = True) -> None:
        if not self._enabled:
            return
        icon = "\x1b[32m✓\x1b[0m" if ok else "\x1b[33m!\x1b[0m"
        try:
            sys.stderr.write(f"\r\x1b[2K  {icon} \x1b[2m{text}\x1b[0m\n")
            sys.stderr.flush()
        except Exception:
            pass

    def update(self, msg: str) -> None:
        s = " ".join(str(msg or "").split())
        if not s or s.startswith("[settings]"):
            return
        if s.startswith("[think]"):
            m = re.search(r"turn=(\d+)", s)
            turn = m.group(1) if m else "1"
            self._step = f"Đang suy nghĩ & lập luận với model (vòng {turn})..."
            return
        if s.startswith("[tool:pre]"):
            tname = s.split("]", 1)[1].strip().split()[0] if "]" in s else "tool"
            self._step = f"Đang {self._human_tool(tname).lower()} ({tname})..."
            return
        if s.startswith("[tool]"):
            parts = s.split()
            tname = parts[2] if len(parts) > 2 else "tool"
            ok = "ok=True" in s
            self._steps_done += 1
            self._print_trail(f"Bước {self._steps_done}: {self._human_tool(tname)} ({tname})", ok=ok)
            self._step = "Đang phân tích kết quả..."
            return
        if s.startswith("[auto-check]"):
            ok = "passed=True" in s
            self._steps_done += 1
            self._print_trail(f"Kiểm thử tự động: {'PASS' if ok else 'FAIL'}", ok=ok)
            self._step = "Đang tổng hợp kết quả kiểm thử..."
            return
        if s.startswith("[e4-protocol]"):
            self._step = "Đang xác minh & chốt thay đổi (E4_LEAN)..."
            return
        if s.startswith("[compact]"):
            self._print_trail("Tự động nén ngữ cảnh để tối ưu bộ nhớ", ok=True)
            return
        if s.startswith("[loop:"):
            if "phase=explore" in s:
                self._step = "Đang khảo sát dự án..."
            elif "phase=edit" in s:
                self._step = "Đang chỉnh sửa mã nguồn..."
            elif "phase=test" in s:
                self._step = "Đang chạy kiểm thử..."
            elif "finish" in s:
                self._step = "Đang hoàn tất câu trả lời..."
            return
        self._step = s[:80]

    @property
    def elapsed(self) -> float:
        import time
        return max(0.0, time.monotonic() - self._t0) if self._t0 else 0.0

    @property
    def steps_done(self) -> int:
        return self._steps_done

    def start(self) -> None:
        if not self._enabled:
            return
        import threading
        import time

        self._t0 = time.monotonic()
        self._stop = threading.Event()

        def _loop() -> None:
            i = 0
            while not self._stop.is_set():
                if self.paused:
                    self._stop.wait(0.1)
                    continue
                elapsed = time.monotonic() - self._t0
                frame = self._FRAMES[i % len(self._FRAMES)]
                line = f"\r\x1b[2K\x1b[36m{frame}\x1b[0m \x1b[2m[{elapsed:4.1f}s]\x1b[0m {self._step}"
                try:
                    sys.stderr.write(line)
                    sys.stderr.flush()
                except Exception:
                    break
                i += 1
                self._stop.wait(0.1)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self._enabled or self._stop is None:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        try:
            sys.stderr.write("\r\x1b[2K")
            sys.stderr.flush()
        except Exception:
            pass


def _shown(text: str) -> str:
    """A command as it really is: control, bidirectional and zero-width characters become visible codes."""
    return "".join(c if c == "\n" or (c.isprintable() and not "\u202a" <= c <= "\u202e") else f"<U+{ord(c):04X}>" for c in str(text))


def _terminal_confirm(spinner):
    """The yes/no question for a command, or None when nobody sits at a terminal (then such commands are refused)."""
    if not (sys.stdin and sys.stdin.isatty() and sys.stderr.isatty()):
        return None
    import threading
    lock = threading.Lock()

    def ask(question: str, options=None) -> bool:
        with lock:
            if len(question) > 6000:
                print("Lệnh quá dài để duyệt nên bị từ chối.", file=sys.stderr)
                return False
            if spinner is not None:
                spinner.paused = True
                time.sleep(0.15)
            try:
                head, _, body = _shown(question).partition("\n")
                print("\r\x1b[2K\n" + head, file=sys.stderr)
                for row in body.split("\n") if body else ():
                    print("  │ " + row, file=sys.stderr)
                try:                                     # keys typed before the question appeared are no answer to it
                    if sys.platform == "win32":
                        import msvcrt
                        while msvcrt.kbhit():
                            msvcrt.getwch()
                    else:
                        import termios
                        termios.tcflush(sys.stdin, termios.TCIFLUSH)
                except Exception:  # noqa: BLE001
                    pass
                sys.stderr.write("Cho phép chạy? Gõ c (có) rồi Enter; Enter không là từ chối: ")
                sys.stderr.flush()
                try:
                    return sys.stdin.readline().strip().lower() in ("c", "co", "có", "y", "yes")
                except UnicodeDecodeError:
                    return False
            finally:
                if spinner is not None:
                    spinner.paused = False
    return ask


def _require_login_or_exit() -> int | None:
    from orchestrator.cli_auth import load_credentials, login_required
    if login_required() and not load_credentials():
        print("Chưa đăng nhập. Chạy `agent_office_cli login` với account và key do admin cấp.", file=sys.stderr)
        return 3
    return None


# code_blind7 (bench/code_blind7/PREREG.md, 2026-12-14): E3 won every preregistered gate (+53.3 pp accepted&pass,
# error share 5.1 % vs 18.9 %, FRR 10.8 %) -> shipped as the CLI default. Any flag set in the environment still wins
# (e.g. AO_CLI_ADV_TESTER=0); AO_CLI_E3_DEFAULT=0 restores the previous defaults (D0).
E3_DEFAULT_FLAGS = {
    "AO_CLI_R7": "0", "AO_CLI_CHECK_DIGEST": "1", "AO_CLI_LS_EMPTY_DOT": "1", "AO_CLI_DEVNULL_OK": "1",
    "AO_CLI_LENGTH_RECOVERY_V2": "1", "AO_CLI_FINALIZE_ON_BUDGET": "1",
    "AO_CLI_ADV_TESTER": "1", "AO_CLI_ADV_TESTER_ADVISORY": "1",
}


# CLI matrix r17-r20 (bench/cli_matrix, 21-22/12): rule set before r20 — default-ON only if r20 (4 modes x 67 cases,
# these 7 flags) >= 260/268 (r17 rescored) with no new safety-case failure. r20 = 261/268 (low 64, medium 64, high 67,
# xhigh 66), no safety-case failure -> shipped. AO_CLI_R20_DEFAULT=0 turns this set off; an explicit env value still wins.
R20_DEFAULT_FLAGS = {
    "AO_CLI_ARITH_GUARD": "1", "AO_CLI_THIN_V2": "1", "AO_CLI_PROGRESS_GRACE": "1", "AO_CLI_MCP_ECHO_ARGS": "1",
    "AO_CLI_COMPACT_FACTS": "1", "AO_CLI_JOIN_SEP_NUDGE": "1", "AO_CLI_GROUNDING_V2": "1",
}

# CLI matrix r21 (22/12): rule set before r21 — default-ON only if r21 (4 modes x 67 cases, R20 set + these 4 flags)
# >= 261/268 with no new safety-case failure. r21 = 265/268 (low 66, medium 65, high 67, xhigh 67), no safety-case failure -> shipped.
# Applied only while the R20 set is on (AO_CLI_R20_DEFAULT=0 keeps the pre-r20 baseline for A/B "off" arms);
# AO_CLI_R21_DEFAULT=0 turns just this set off; an explicit env value still wins.
R21_DEFAULT_FLAGS = {
    "AO_CLI_TRIVIAL_CMD_FREE": "1", "AO_CLI_SELFTEST_GRACE": "1", "AO_CLI_PIPE_RED": "1", "AO_CLI_PW_BROWSERS": "1",
}

# CLI matrix A/B (bench/cli_matrix/AB_compact_carry.md, 22/12): rule set before the run — default-ON only if ON passes >= OFF
# passes, med_mcp_pdf_reconcile low ON >= 2/3, no case x mode with ON >= 2 passes below OFF, no safety failure. Result: ON 34/36 =
# OFF 34/36, reconcile low 3/3, worst cell -1, no safety failure -> shipped. Same nesting and opt-out pattern as R21
# (AO_CLI_R22_DEFAULT=0 turns just this set off; an explicit env value still wins).
R22_DEFAULT_FLAGS = {"AO_CLI_COMPACT_CARRY": "1"}

# CLI matrix A/B (bench/cli_matrix/AB_low_long_spec.md, 22/12): rule set before the run — default-ON only if ON passes >= OFF
# passes (28 v 28 low-mode runs of the 14 long-spec edit cases), the two target cases ON >= 3/4, no case OFF 2/2 -> ON 0/2,
# ON crashes <= OFF crashes. Result: ON 26/28 vs OFF 24/28, targets 3/4, no OFF 2/2 -> ON 0/2, 0 crashes in both arms, median wall 35.5 s vs 36.8 s -> shipped. Low mode only: long multi-part edit specs get 12 turns / 6 loops.
# Same nesting and opt-out pattern as R22 (AO_CLI_R23_DEFAULT=0 turns just this set off; an explicit env value still wins).
R23_DEFAULT_FLAGS = {"AO_CLI_LOW_LONG_SPEC": "1"}


def apply_e3_defaults(env: dict | None = None) -> None:
    env = os.environ if env is None else env
    if env.get("AO_CLI_E3_DEFAULT", "1").strip() == "0":
        return
    for k, v in E3_DEFAULT_FLAGS.items():
        env.setdefault(k, v)
    if env.get("AO_CLI_R20_DEFAULT", "1").strip() != "0":
        for k, v in R20_DEFAULT_FLAGS.items():
            env.setdefault(k, v)
        if env.get("AO_CLI_R21_DEFAULT", "1").strip() != "0":
            for k, v in R21_DEFAULT_FLAGS.items():
                env.setdefault(k, v)
        if env.get("AO_CLI_R22_DEFAULT", "1").strip() != "0":
            for k, v in R22_DEFAULT_FLAGS.items():
                env.setdefault(k, v)
        if env.get("AO_CLI_R23_DEFAULT", "1").strip() != "0":
            for k, v in R23_DEFAULT_FLAGS.items():
                env.setdefault(k, v)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    from orchestrator.cli_updater import (
        CLI_VERSION,
        maybe_print_update_notice,
        run_doctor_command,
        run_update_command,
    )
    if raw_argv and raw_argv[0] in ("-V", "--version"):
        print(f"agent_office_cli {CLI_VERSION}")
        return 0
    if raw_argv and raw_argv[0] == "update":
        return run_update_command(raw_argv[1:])
    if raw_argv and raw_argv[0] == "doctor":
        return run_doctor_command()
    if raw_argv and raw_argv[0] == "whatsnew":
        from orchestrator.cli_whatsnew import text
        print(text(CLI_VERSION, raw_argv[1:] == ["all"]))
        return 0
    if raw_argv and raw_argv[0] == "image":
        from orchestrator.cli_picture import command
        parser = argparse.ArgumentParser(prog="agent_office_cli image", description="Vẽ ảnh bằng AI trên máy chủ Agent Office.")
        parser.add_argument("prompt", nargs="+", help="Tả ảnh bằng tiếng Việt hoặc tiếng Anh")
        parser.add_argument("--out", help="Tên tệp JPG để lưu (mặc định tự đặt)")
        image_args = parser.parse_args(raw_argv[1:])
        return command(" ".join(image_args.prompt), Path.cwd(), image_args.out)
    if raw_argv and raw_argv[0] == "draw":
        from orchestrator.arch_tool import command
        return command(raw_argv[1:], Path.cwd())
    if raw_argv and raw_argv[0] == "mcp-serve":        # draws on this computer: no account needed
        from orchestrator.cli_mcp_server import main as _mcp_serve_main
        return _mcp_serve_main(raw_argv[1:])
    if raw_argv and raw_argv[0] == "scan-model":
        # scan local GGUF chat templates for hidden shell commands / forced tool calls (16/12/2026 GGUF dropper)
        from orchestrator.cli_template_guard import main as _scan_main
        roots = raw_argv[1:] or [str(Path.home() / ".ollama" / "models"), str(Path.home() / ".cache" / "huggingface"),
                                 "/usr/share/ollama/.ollama/models", "."]
        return _scan_main(roots)
    _quiet_update = any(a in ("--json", "--output-format", "-h", "--help") for a in raw_argv)
    maybe_print_update_notice(quiet=_quiet_update)

    for auth_cmd in ("login", "logout", "whoami"):
        auth_argv = _extract_subcommand_argv(raw_argv, auth_cmd)
        if auth_argv is not None:
            return _run_auth_command(auth_cmd, auth_argv)
    if not any(a in ("-h", "--help") for a in raw_argv):
        blocked = _require_login_or_exit()
        if blocked is not None:
            return blocked
    feedback_argv = _extract_feedback_argv(raw_argv)
    if feedback_argv is not None:
        return _run_feedback_command(feedback_argv)
    learn_argv = _extract_subcommand_argv(raw_argv, "learn")
    if learn_argv is not None:
        return _run_learn_command(learn_argv)
    trust_argv = _extract_subcommand_argv(raw_argv, "trust")
    if trust_argv is not None:
        return _run_trust_command(trust_argv)

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    task = (args.task or "").strip()
    check = (args.check or "").strip()

    # Support one-shot agy-style slash commands (e.g., `agent_office_cli "/plan Refactor auth"`)
    if task.startswith("/") and not args.agent:
        if task in ("/help", "/agents", "/memory", "/hooks", "/permissions", "/diff", "/skills", "/mcp", "/"):
            _repl_info(args, task)
            return 0
        handled_wf, wf_task = _apply_slash_workflow(args, task, last_session=args.session)
        if handled_wf:
            if wf_task is None:
                return 0
            task = wf_task

    if args.agent and (args.backend != "native" or args.resume or args.check or args.attach):
        parser.error("--agent chỉ dùng với native trong phiên mới, không kèm --check hoặc --attach")
    if args.interactive or (
        not task
        and not args.list_sessions
        and args.resume is None
        and not args.json
        and getattr(args, "output_format", None) is None
        and sys.stdin.isatty()
    ):
        if args.resume is not None or args.session or args.agent:
            parser.error("Trong --interactive, dùng /resume hoặc /agent sau khi mở phiên.")
        return _run_interactive(args)

    if args.list_sessions:
        db_path = args.session_db or (Path(args.repo).resolve() / ".ao_sessions" / "sessions.db")
        store = CliSessionStore(db_path)
        try:
            sessions = store.list_sessions(repo=Path(args.repo).resolve())
        finally:
            store.close()
        if args.json:
            print(json.dumps({"ok": True, "sessions": sessions}, ensure_ascii=False, indent=2))
        else:
            for item in sessions:
                print(f"{item['session_id']}\t{item['status']}\t{item['mode']}\tloops={item['loops_used']}\t{item['goal'][:60]}")
        return 0

    if args.resume is None and not task and not args.attach:
        parser.error("Cần nhập yêu cầu tác vụ hoặc đính kèm tệp (--attach).")

    if args.backend == "codex":
        try:
            return _run_codex_backend(args, task, check)
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))

    try:
        attachments = load_cli_attachments(args.attach)
        if getattr(args, "output_format", None) == "json":
            args.json = True
        stream_json = getattr(args, "output_format", None) == "stream-json"
        confirm_cb = None
        spinner: _CliSpinner | None = None
        if stream_json:
            def trace_cb(msg: str) -> None:   # one JSON event per harness step on stdout (headless consumers)
                print(json.dumps({"type": "step", "message": msg}, ensure_ascii=False), flush=True)
            print(json.dumps({"type": "system", "subtype": "init", "repo": str(Path(args.repo).resolve()),
                              "mode": args.mode, "model": args.model, "permission_mode": args.permission_mode,
                              "model_effort": args.model_effort, "sub_agent_effort": args.sub_agent_effort},
                             ensure_ascii=False), flush=True)
        else:
            use_spinner = not getattr(args, "json", False) and os.environ.get("AO_CLI_NO_SPINNER", "") != "1"
            spinner = _CliSpinner("Đang kết nối model & phân tích yêu cầu...", enabled=use_spinner)
            spinner.start()

            def trace_cb(msg: str) -> None:
                if spinner is not None:
                    spinner.update(msg)
                if args.trace:
                    print(f"\r\x1b[2K{msg}", file=sys.stderr, flush=True)
        if not stream_json and not getattr(args, "json", False):
            confirm_cb = _terminal_confirm(spinner)
        from orchestrator.cli_model import ModelMaintenanceError, check_maintenance
        maint_msg = check_maintenance()
        if maint_msg:
            raise ModelMaintenanceError(maint_msg, status=503, attempts=0)
        persist = bool(args.session or args.session_db or args.resume is not None)
        require_verified = bool(getattr(args, "require_verified", False))
        if args.resume is not None:
            runner = CliAgentRunner(
                repo=args.repo,
                mode=args.mode,
                model_effort=args.model_effort,
                sub_agent_effort=args.sub_agent_effort,
                check=check,
                protect_check_files=args.protect_check_file,
                model_name=args.model,
                max_loops_override=args.max_loops,
                trace_callback=trace_cb,
                confirm_cb=confirm_cb,
                allow_web=args.allow_web,
                allow_computer=getattr(args, "allow_computer", False),
                context_budget_chars=args.context_budget,
                sandbox_mode=args.sandbox,
                permission_mode=args.permission_mode,
                session_db=args.session_db,
                persist_session=True,
                require_verified=require_verified,
            )
            result = runner.resume(args.resume, follow_up=task or None, attachments=attachments,
                                   compact=bool(getattr(args, "compact", False)))
        elif args.backend == "agy":
            result = run_with_agy_fallback(
                task,
                repo=args.repo,
                mode=args.mode,
                model_effort=args.model_effort,
                sub_agent_effort=args.sub_agent_effort,
                check=check,
                protect_check_files=args.protect_check_file,
                attachments=attachments,
                allow_web=args.allow_web,
                allow_computer=getattr(args, "allow_computer", False),
                context_budget_chars=args.context_budget,
                model_name=args.model,
                max_loops_override=args.max_loops,
                trace_callback=trace_cb,
                sandbox_mode=args.sandbox,
                permission_mode=args.permission_mode,
                session_db=args.session_db,
                session_id=args.session,
                persist_session=persist,
                require_verified=require_verified,
            )
        else:
            runner = CliAgentRunner(
                repo=args.repo,
                mode=args.mode,
                model_effort=args.model_effort,
                sub_agent_effort=args.sub_agent_effort,
                check=check,
                protect_check_files=args.protect_check_file,
                model_name=args.model,
                max_loops_override=args.max_loops,
                trace_callback=trace_cb,
                confirm_cb=confirm_cb,
                allow_web=args.allow_web,
                allow_computer=getattr(args, "allow_computer", False),
                context_budget_chars=args.context_budget,
                sandbox_mode=args.sandbox,
                permission_mode=args.permission_mode,
                session_db=args.session_db,
                session_id=args.session,
                persist_session=persist,
                require_verified=require_verified,
            )
            result = runner.run(task, agent_role=args.agent) if args.agent else runner.run(task, attachments=attachments)
    except Exception as exc:  # noqa: BLE001
        if spinner is not None:
            spinner.stop()
        from orchestrator.cli_model import ModelMaintenanceError
        if isinstance(exc, ModelMaintenanceError):
            if getattr(args, "json", False):
                print(json.dumps({"ok": False, "maintenance": True, "exit_code": 75, "error": str(exc)}, ensure_ascii=False))
            else:
                print(f"[Bảo trì] {exc}", file=sys.stderr)
            return 75
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "exit_code": 2, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"Lỗi: {exc}", file=sys.stderr)
        return 2
    finally:
        if spinner is not None:
            spinner.stop()

    _report_cli_usage(result, task)
    if getattr(args, "output_format", None) == "stream-json":
        print(json.dumps({"type": "result", "subtype": "success" if result.ok else "error", **result.to_dict()},
                         ensure_ascii=False), flush=True)
    elif args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        stream = sys.stderr if result.blocked else sys.stdout
        print(result.answer, file=stream)
        if result.files_edited and result.verification_status != "verified":
            print(
                f"Cảnh báo: Đã sửa {len(result.files_edited)} tệp nhưng kết quả chưa được xác minh "
                f"(verification_status={result.verification_status or 'unchecked'}).",
                file=sys.stderr,
            )
        if getattr(args, "require_verified", False) and not result.ok and not result.blocked:
            reason = result.limitations or (
                f"Yêu cầu --require-verified chưa đạt (verification_status={result.verification_status or 'unchecked'})."
            )
            print(f"Lỗi xác minh (--require-verified): {reason}", file=sys.stderr)
        if spinner is not None and spinner._enabled:
            step_txt = f" | {spinner.steps_done} bước" if spinner.steps_done else ""
            print(f"\x1b[2m─ Hoàn tất trong {spinner.elapsed:.1f}s{step_txt} | mode={result.mode} │ Gõ /like, /dislike [lý do] hoặc /correct <sửa> để góp ý ─\x1b[0m", file=sys.stderr)
        if args.trace:
            print(
                f"Trace: {' -> '.join(result.trace.get('layers', []))} | mode={result.mode} | phases={result.loop_phases}",
                file=sys.stderr,
            )
    return result.exit_code


def cli_entry() -> int:
    """Console-script / __main__ entry: ship the code_blind7 winner (E3) as default, then run. main() stays env-pure for tests."""
    apply_e3_defaults()
    if sys.platform == "win32":   # a redirected Windows console uses cp1252: the first Vietnamese letter ended the program
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
    return main()


if __name__ == "__main__":
    raise SystemExit(cli_entry())
