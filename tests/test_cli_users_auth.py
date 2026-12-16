"""Unit, API, and live E2E tests for CLI User/Password Pre-Install Auth Gate & Admin Web UI."""
from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient

from orchestrator.cli_users_admin import (
    CliUserStore,
    _ADMIN_SESSIONS,
    create_cli_auth_app,
    hash_password,
    verify_password,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BIN_JS = REPO_ROOT / "bin" / "agent_office_cli.js"


def test_password_hashing_scrypt():
    h1 = hash_password("MySecret123!")
    h2 = hash_password("MySecret123!")
    assert h1.startswith("scrypt$")
    assert h1 != h2  # unique random salt
    assert verify_password("MySecret123!", h1) is True
    assert verify_password("wrong", h1) is False
    assert verify_password("MySecret123!", "invalid-format") is False


def test_user_store_lifecycle(tmp_path: Path):
    db = tmp_path / "users.db"
    store = CliUserStore(db)

    u = store.create_user("Alice.Dev", "Pass1234!", display_name="Alice")
    assert u["username"] == "alice.dev"
    assert u["active"] is True

    with pytest.raises(ValueError):
        store.create_user("alice.dev", "Other1234!")
    with pytest.raises(ValueError):
        store.create_user("bob", "short")

    # Wrong password rejected
    assert store.authenticate("alice.dev", "WrongPass") is None

    # Valid login returns token and logs audit
    auth = store.authenticate("alice.dev", "Pass1234!", platform_info="linux", cli_version="0.1.3", ip="127.0.0.1")
    assert auth and auth["ok"] is True and auth["token"].startswith("aok_")
    tok = auth["token"]
    assert store.verify_token(tok)["username"] == "alice.dev"

    # Reset password revokes existing tokens
    assert store.reset_password("alice.dev", "NewPass999!") is True
    assert store.verify_token(tok) is None
    assert store.authenticate("alice.dev", "Pass1234!") is None
    auth2 = store.authenticate("alice.dev", "NewPass999!")
    assert auth2 is not None
    tok2 = auth2["token"]

    # Disable user revokes token and blocks login
    assert store.set_active("alice.dev", False) is True
    assert store.verify_token(tok2) is None
    assert store.authenticate("alice.dev", "NewPass999!") is None

    # Re-enable + delete
    assert store.set_active("alice.dev", True) is True
    assert store.delete_user("alice.dev") is True
    assert store.delete_user("alice.dev") is False
    assert len(store.list_audit(20)) >= 3


def test_admin_ui_and_cli_auth_api(tmp_path: Path, monkeypatch):
    _ADMIN_SESSIONS.clear()
    monkeypatch.setenv("AO_ADMIN_USER", "superadmin")
    monkeypatch.setenv("AO_ADMIN_PASS", "AdminPass!2026")

    app = create_cli_auth_app(tmp_path / "cli_users.db")
    client = TestClient(app)

    # Admin HTML page loads
    r = client.get("/admin/cli-users")
    assert r.status_code == 200
    assert "Quản lý User" in r.text

    # Unauthenticated admin API rejected
    assert client.get("/api/cli-admin/users").status_code == 401

    # Wrong admin pass rejected
    assert client.post("/api/cli-admin/login", json={"username": "superadmin", "password": "bad"}).status_code == 401

    # Valid admin login sets cookie
    r = client.post("/api/cli-admin/login", json={"username": "superadmin", "password": "AdminPass!2026"})
    assert r.status_code == 200

    # Create CLI user via Admin API
    r = client.post(
        "/api/cli-admin/users",
        json={"username": "dev1", "password": "DevPass!123", "display_name": "Dev One"},
    )
    assert r.status_code == 200
    users = client.get("/api/cli-admin/users").json()["users"]
    assert len(users) == 1 and users[0]["username"] == "dev1"

    # CLI user logs in & verifies token
    r = client.post("/v1/cli-auth/login", json={"username": "dev1", "password": "DevPass!123", "cli_version": "0.1.3"})
    assert r.status_code == 200
    token = r.json()["token"]

    r = client.get("/v1/cli-auth/verify", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200 and r.json()["username"] == "dev1"

    # Admin revokes user -> verify fails
    r = client.post("/api/cli-admin/users/dev1/revoke")
    assert r.status_code == 200 and r.json()["revoked"] == 1
    assert client.get("/v1/cli-auth/verify", headers={"Authorization": f"Bearer {token}"}).status_code == 401

    # Audit log has entries
    audit = client.get("/api/cli-admin/audit").json()["audit"]
    assert len(audit) >= 3

    # Maintenance toggle API + public status endpoint
    assert client.get("/v1/cli-auth/status").json()["maintenance"] is False
    r = client.post("/api/cli-admin/maintenance", json={"enabled": True, "message": "GPU đang fine-tune, vui lòng chờ"})
    assert r.status_code == 200 and r.json()["maintenance"] is True
    st = client.get("/v1/cli-auth/status").json()
    assert st["maintenance"] is True and "fine-tune" in st["message"]
    r = client.post("/api/cli-admin/maintenance", json={"enabled": False})
    assert r.status_code == 200 and r.json()["maintenance"] is False

    # Token usage & daily quota dashboard endpoints (CLI + Web UI)
    r = client.post("/api/cli-admin/users/dev1/quota", json={"token_limit_daily": 1000})
    assert r.status_code == 200 and r.json()["token_limit_daily"] == 1000
    r = client.post("/v1/cli-auth/login", json={"username": "dev1", "password": "DevPass!123", "cli_version": "0.1.9"})
    tok_u = r.json()["token"]
    u1 = client.post(
        "/v1/cli-auth/usage",
        headers={"Authorization": f"Bearer {tok_u}"},
        json={"source": "cli", "model": "qwen4-35b", "prompt_tokens": 700, "completion_tokens": 400, "latency_ms": 1200, "task_preview": "fix bug"},
    )
    assert u1.status_code == 200 and u1.json()["recorded_tokens"] == 1100 and u1.json()["quota_exceeded"] is True
    # Also log a Web UI usage event via admin session
    u2 = client.post(
        "/v1/cli-auth/usage",
        json={"username": "dev1", "source": "ui", "model": "qwen4-35b", "prompt_tokens": 300, "completion_tokens": 200, "latency_ms": 800, "task_preview": "summarize"},
    )
    assert u2.status_code == 200 and u2.json()["source"] == "ui"
    summ = client.get("/api/cli-admin/usage/summary?source=all").json()
    assert summ["kpi"]["tokens_total"] == 1600
    assert summ["kpi"]["cli_tokens"] == 1100 and summ["kpi"]["ui_tokens"] == 500
    assert len(summ["by_model"]) == 1 and summ["by_model"][0]["model"] == "qwen4-35b"
    csv_r = client.get("/api/cli-admin/usage/export.csv")
    assert csv_r.status_code == 200 and "qwen4-35b" in csv_r.text

    # Centralized /like, /dislike, /correct feedback endpoints + JSONL export
    f1 = client.post(
        "/v1/cli-auth/feedback",
        headers={"Authorization": f"Bearer {tok_u}"},
        json={"rating": "like", "model": "qwen4-35b", "note": "sửa bug chuẩn", "task_preview": "fix calc.py"},
    )
    assert f1.status_code == 200 and f1.json()["rating"] == "like"
    f2 = client.post(
        "/v1/cli-auth/feedback",
        headers={"Authorization": f"Bearer {tok_u}"},
        json={"rating": "dislike", "model": "qwen4-35b", "note": "hơi dài dòng", "task_preview": "explain"},
    )
    assert f2.status_code == 200 and f2.json()["rating"] == "dislike"
    flist = client.get("/api/cli-admin/feedback").json()
    assert flist["stats"]["likes"] == 1 and flist["stats"]["dislikes"] == 1 and flist["stats"]["total"] == 2
    fexp = client.get("/api/cli-admin/feedback/export.jsonl")
    assert fexp.status_code == 200 and "sửa bug chuẩn" in fexp.text


def test_model_adapter_maintenance_mode_and_busy_fallback(monkeypatch):
    from orchestrator.cli_model import ModelAdapter, ModelMaintenanceError

    class _Cfg:
        temperature = 0.0
        think = False

    # 1. Explicit env maintenance flag raises ModelMaintenanceError immediately (0 calls)
    monkeypatch.setenv("AO_CLI_MAINTENANCE", "1")
    monkeypatch.setenv("AO_CLI_MAINTENANCE_MSG", "Model đang bảo trì (GPU đang fine-tune), vui lòng chờ.")
    called = {"n": 0}

    def _transport(url, payload, headers):
        called["n"] += 1
        return {}

    adapter = ModelAdapter("qwen4-unsloth:35b-a3b-iq4xs", transport=_transport, retries=0, sleep=lambda _: None)
    with pytest.raises(ModelMaintenanceError) as exc_info:
        adapter([{"role": "user", "content": "hi"}], [], _Cfg())
    assert "bảo trì" in str(exc_info.value)
    assert called["n"] == 0

    # 2. ConnectionRefused / GPU busy when server is stopped for fine-tuning -> ModelMaintenanceError
    monkeypatch.delenv("AO_CLI_MAINTENANCE", raising=False)

    def _down(url, payload, headers):
        raise ConnectionRefusedError("Connection refused")

    adapter2 = ModelAdapter("qwen4-unsloth:35b-a3b-iq4xs", transport=_down, retries=0, sleep=lambda _: None)
    with pytest.raises(ModelMaintenanceError) as exc2:
        adapter2([{"role": "user", "content": "hi"}], [], _Cfg())
    assert "bảo trì" in str(exc2.value)

    # 3. HTTP 400 context-overflow -> automatically trims oversized prompt and retries cleanly
    import httpx as _httpx

    seen_lens: list[int] = []

    def _ctx_overflow_then_ok(url, payload, headers):
        total = sum(len(str(m.get("content") or "")) for m in payload.get("messages") or [])
        seen_lens.append(total)
        if len(seen_lens) == 1:
            req = _httpx.Request("POST", url)
            resp = _httpx.Response(
                400,
                text='{"error": "request (12000 tokens) exceeds the available context size (8192 tokens)"}',
                request=req,
            )
            raise _httpx.HTTPStatusError("400", request=req, response=resp)
        return {"message": {"role": "assistant", "content": "Đã đọc xong dự án."}, "done_reason": "stop"}

    adapter3 = ModelAdapter("qwen4-unsloth:35b-a3b-iq4xs", transport=_ctx_overflow_then_ok, retries=0, sleep=lambda _: None)
    huge_msgs = [
        {"role": "system", "content": "S" * 60000},
        {"role": "user", "content": "Bạn kiểm tra đọc dự án này cho tôi"},
    ]
    out = adapter3(huge_msgs, [], _Cfg())
    assert out["message"]["content"] == "Đã đọc xong dự án."
    assert len(seen_lens) == 2 and seen_lens[0] < 20000 and seen_lens[1] < seen_lens[0]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_npx_launcher_pre_install_auth_gate_e2e(tmp_path: Path, monkeypatch):
    """End-to-end: node bin/agent_office_cli.js MUST block venv install on bad credentials and allow valid login."""
    _ADMIN_SESSIONS.clear()
    monkeypatch.setenv("AO_ADMIN_USER", "admin")
    monkeypatch.setenv("AO_ADMIN_PASS", "AdminPass!2026")

    db_path = tmp_path / "e2e_users.db"
    store = CliUserStore(db_path)
    store.create_user("tester", "CorrectPass!99", display_name="Tester")

    app = create_cli_auth_app(db_path)
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(40):
        if server.started:
            break
        time.sleep(0.05)
    assert server.started, "uvicorn auth server failed to start"

    try:
        auth_url = f"http://127.0.0.1:{port}"
        cli_home = tmp_path / "ao_home"

        # 1. Wrong password -> exit 3 AND runtime dir MUST NOT be created
        env_bad = {
            **os.environ,
            "AO_CLI_HOME": str(cli_home),
            "AO_CLI_AUTH_URL": auth_url,
            "AO_CLI_AUTH_USER": "tester",
            "AO_CLI_AUTH_PASS": "WrongPass!",
        }
        p_bad = subprocess.run(
            ["node", str(BIN_JS), "--help"],
            capture_output=True,
            text=True,
            env=env_bad,
            timeout=15,
        )
        assert p_bad.returncode == 3
        assert not (cli_home / "runtime").exists(), "Runtime/venv must NOT be installed when auth fails!"

        # 2. Pre-seed runtime marker pointing to current Python so E2E skips pip install
        pkg = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
        rt_dir = cli_home / "runtime" / f"v{pkg['version']}"
        venv_bin = rt_dir / "venv" / "bin"
        venv_bin.mkdir(parents=True, exist_ok=True)
        (venv_bin / "python").symlink_to(sys.executable)
        (rt_dir / ".ready").write_text("ok\n", encoding="utf-8")

        # 3. Valid user/pass -> succeeds, saves 0600 session, runs CLI --help
        env_ok = {
            **os.environ,
            "AO_CLI_HOME": str(cli_home),
            "AO_CLI_AUTH_URL": auth_url,
            "AO_CLI_AUTH_USER": "tester",
            "AO_CLI_AUTH_PASS": "CorrectPass!99",
        }
        p_ok = subprocess.run(
            ["node", str(BIN_JS), "--help"],
            capture_output=True,
            text=True,
            env=env_ok,
            timeout=20,
        )
        assert p_ok.returncode == 0, p_ok.stderr
        sess_file = cli_home / "cli_session.json"
        assert sess_file.exists()
        assert stat.S_IMODE(sess_file.stat().st_mode) == 0o600

        # 4. Subsequent run without USER/PASS env uses saved token
        env_cached = {
            **os.environ,
            "AO_CLI_HOME": str(cli_home),
            "AO_CLI_AUTH_URL": auth_url,
        }
        env_cached.pop("AO_CLI_AUTH_USER", None)
        env_cached.pop("AO_CLI_AUTH_PASS", None)
        p_cached = subprocess.run(
            ["node", str(BIN_JS), "--help"],
            capture_output=True,
            text=True,
            env=env_cached,
            timeout=20,
        )
        assert p_cached.returncode == 0, p_cached.stderr

        # Real Node -> Python entry with the local test account and no model calls.
        clean = {k: v for k, v in env_cached.items() if not k.startswith("AO_CLI_") or
                 k in {"AO_CLI_HOME", "AO_CLI_AUTH_URL"}}
        for overrides, expected in [
            ({}, "E3-default=1 | tester=advisory | E4_LEAN=0/0"),
            ({"AO_CLI_E3_DEFAULT": "0"}, "E3-default=0 | tester=off | E4_LEAN=0/0"),
            ({"AO_CLI_ADV_TESTER": "0", "AO_CLI_E4_PROTOCOL": "1", "AO_CLI_LEAN_TOOLS": "1"},
             "E3-default=1 | tester=off | E4_LEAN=1/1"),
        ]:
            for entry in (["node", str(BIN_JS)], [sys.executable, str(REPO_ROOT / "agent_office_cli.py")]):
                actual = subprocess.run([*entry, "--interactive", "--repo", str(tmp_path)],
                                        input="/status\n/quit\n", text=True, capture_output=True,
                                        timeout=30, env={**clean, **overrides})
                assert actual.returncode == 0 and expected in actual.stdout, actual.stderr

        # 5. Disable user -> cached session is immediately rejected (exit 3)
        store.set_active("tester", False)
        p_revoked = subprocess.run(
            ["node", str(BIN_JS), "--help"],
            capture_output=True,
            text=True,
            env=env_cached,
            timeout=15,
        )
        assert p_revoked.returncode == 3
    finally:
        server.should_exit = True
        th.join(timeout=5)


def test_account_usage_filters(tmp_path):
    store = CliUserStore(tmp_path / "metrics.db")
    store.record_usage("a", source="web", prompt_tokens=15, ok=False)
    store.record_usage("b", source="ui", prompt_tokens=19)
    store.record_usage("a", source="cli", completion_tokens=11)
    with store._conn() as con:
        con.execute("UPDATE cli_usage SET ts=0 WHERE username='b'")
    assert store.usage_summary(days=7)["kpi"]["tokens_total"] == 26
    report = store.usage_summary("web", username="A")
    assert report["by_account"][0]["errors"] == 1
    assert report["by_account"][0]["ui"] == 15
    assert report["accounts"] == ["a", "b"]
    assert report["kpi"]["tokens_total"] == 15
    assert len(report["recent"]) == 1
    assert not store.usage_summary(username="' OR 1=1 --")["recent"]


def test_web_usage_candidates_private(tmp_path, monkeypatch):
    from orchestrator.web_usage import record_web_usage
    from orchestrator.tiered_dispatch import _ollama_counts
    db = tmp_path / "counts.db"
    store = CliUserStore(db)
    monkeypatch.delenv("AO_CLI_AUTH_URL", raising=False)
    monkeypatch.setenv("AO_CLI_USERS_DB", str(db))
    counts = _ollama_counts(dict(prompt_eval_count=13, eval_count=4))
    assert counts == {"usage": {"prompt_tokens": 13, "completion_tokens": 4}}
    assert not _ollama_counts({})
    row = dict(model="test", reply="private-message", **counts)
    record_web_usage("private-id", dict(candidates=[row, row], **counts), "")
    data = store.usage_summary("ui")
    assert data["kpi"]["tokens_total"] == 34
    assert "private" not in str(data)


def test_filtered_usage_csv(tmp_path):
    import csv
    import io
    store = CliUserStore(tmp_path / "filter.db")
    store.record_usage("one", source="ui", model="=1+2", task_preview="@formula")
    store.record_usage("one", source="cli")
    store.record_usage("two", source="ui")
    rows = list(csv.DictReader(io.StringIO(store.export_usage_csv("web", "ONE", 1))))
    assert len(rows) == 1 and rows[0]["username"] == "one"
    assert rows[0]["model"] == "'=1+2" and rows[0]["task_preview"] == "'@formula"


def test_missing_counts_distinct_from_zero(tmp_path, monkeypatch):
    from orchestrator.web_usage import record_web_usage
    db = tmp_path / "missing.db"
    store = CliUserStore(db)
    monkeypatch.delenv("AO_CLI_AUTH_URL", raising=False)
    monkeypatch.setenv("AO_CLI_USERS_DB", str(db))
    for usage in [{}, {"prompt_tokens": 8}, {"prompt_tokens": 0, "completion_tokens": 0}]:
        record_web_usage("owner", {"model": "test", "usage": usage}, "")
    report = store.usage_summary("ui")
    assert report["kpi"]["tokens_total"] == 8
    assert report["kpi"]["incomplete"] == 2
    assert [row["counts_complete"] for row in report["recent"]] == [1, 0, 0]


def test_remote_usage_one_destination(tmp_path, monkeypatch):
    from orchestrator import web_usage
    from unittest.mock import Mock
    db = tmp_path / "collector.db"
    store = CliUserStore(db)
    monkeypatch.setenv("AO_CLI_USERS_DB", str(db))
    monkeypatch.setenv("AO_CLI_AUTH_URL", "https://collector.invalid")
    monkeypatch.setenv("AO_USAGE_INTERNAL_KEY", "fixture")
    post = Mock()
    monkeypatch.setattr(web_usage.httpx, "post", post)
    payload = {"model": "local", "reply": "sensitive", "usage": {"prompt_tokens": 9, "completion_tokens": 2}}
    web_usage.record_web_usage("visitor", payload, "")
    post.assert_called_once()
    event = post.call_args.kwargs["json"]
    assert "sensitive" not in str(event) and "visitor" not in str(event)
    assert event["counts_complete"] and event["prompt_tokens"] == 9
    assert not store.usage_summary()["recent"]
    post.side_effect = web_usage.httpx.ConnectError("offline")
    web_usage.record_web_usage("visitor", payload, "")
    assert store.usage_summary()["kpi"]["tokens_total"] == 11


def test_named_operator_usage_mapping_and_rolling_buckets(tmp_path, monkeypatch):
    from orchestrator.web_usage import account_for, record_web_usage
    db = tmp_path / "usage-map.db"
    store = CliUserStore(db)
    monkeypatch.setenv("AO_CLI_USERS_DB", str(db))
    monkeypatch.setenv("AO_UI_USAGE_ACCOUNTS", '{"Alice":"shared","env":"shared"}')
    assert account_for("op_Alice").startswith("web:")
    assert account_for("op_env", named_operator=True).startswith("web:")
    assert account_for("op_Tom", named_operator=True) == "operator:tom"
    monkeypatch.setattr("time.time", lambda: 20000000)
    store.record_usage("shared", prompt_tokens=23)
    with store._conn() as con:
        con.execute("UPDATE cli_usage SET ts=ts-86400")
    record_web_usage("op_Alice", {"usage": {"prompt_tokens": 4, "completion_tokens": 7}},
                     "", named_operator=True)
    report = store.usage_summary(days=1, username="shared")
    assert len(report["trend"]) == 24
    assert report["trend"][0]["cli"] == 23
    assert report["trend"][-1]["ui"] == 11
    assert report["kpi"]["tokens_total"] == 34
    assert sum(r["cli"] for r in store.usage_summary("ui", days=7)["trend"]) == 0
    assert len(store.usage_summary()["trend"]) == 30


def test_account_feedback_filters_match_export(tmp_path):
    import json
    store = CliUserStore(tmp_path / "feedback-filter.db")
    store.record_feedback("bob", rating="correct", note="old")
    with store._conn() as con:
        con.execute("UPDATE cli_feedback SET ts=0")
    store.record_feedback("alice", rating="correct", note="other")
    store.record_feedback("bob", rating="like")
    store.record_feedback("bob", rating="correct", note="new")
    filters = dict(username="Bob", days=7, rating="correct")
    data = store.list_feedback(**filters)
    assert data["stats"]["corrects"] == data["stats"]["total"] == 1
    assert data["feedback"][0]["note"] == "new"
    assert json.loads(store.export_feedback_jsonl(**filters)) == data["feedback"][0]
    assert store.usage_summary()["accounts"] == ["alice", "bob"]


def test_ctx_trim_counts_tool_call_arguments():
    """matrix r3 16/12: a write_file call with a whole file in its arguments was not counted by the trimmer, so the
    same 16407-token request was sent twice and the run crashed with a 400."""
    import httpx as _httpx
    from orchestrator.cli_model import ModelAdapter

    class _Cfg:
        temperature = 0.0
        think = False
    sizes: list[int] = []

    def transport(url, payload, headers):
        n = len(json.dumps(payload.get("messages") or [], ensure_ascii=False)) // 3
        sizes.append(n)
        if n > 16384:
            req = _httpx.Request("POST", url)
            resp = _httpx.Response(400, request=req, text=json.dumps({"error": {"code": 400, "message":
                f"request ({n} tokens) exceeds the available context size (16384 tokens), try increasing it"}}))
            raise _httpx.HTTPStatusError("400", request=req, response=resp)
        return {"message": {"role": "assistant", "content": "ok"}, "done_reason": "stop"}

    big = "def f():\n    return 1\n" * 4000          # ~88k chars inside tool-call arguments
    msgs = [{"role": "system", "content": "S" * 2000}, {"role": "user", "content": "Viết survey.py"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "write_file",
             "arguments": {"path": "survey.py", "content": big}}}]},
            {"role": "tool", "name": "write_file", "content": "ok"},
            {"role": "user", "content": "Chạy test"}]
    adapter = ModelAdapter("qwen4-unsloth:35b-a3b-iq4xs", transport=transport, retries=0, sleep=lambda _: None)
    out = adapter(msgs, [], _Cfg())
    assert out["message"]["content"] == "ok"
    assert sizes[-1] <= 16384 and len(sizes) <= 3
