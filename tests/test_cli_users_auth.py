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
