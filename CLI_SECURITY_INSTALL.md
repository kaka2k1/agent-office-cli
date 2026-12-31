# Agent Office CLI (`agent_office_cli`)

Security-first local LLM coding agent CLI for **Windows & Linux**, with E3 defaults in the Python and npm entry points. Use `/status` to inspect the active flags. The optional `/auto` workflow enables E4_LEAN, transactional Python edit checks and permission mode `acceptEdits`.

---

## 1. Cài đặt & Chạy nhanh (Quick Start)

### Chạy trực tiếp qua `npx` (không cần cài trước, an toàn 0 `postinstall` script)
```bash
# Kiểm tra môi trường, Python, sandbox & phiên bản:
npx --yes --ignore-scripts --allow-git=all github:kaka2k1/agent-office-cli#v0.2.8 doctor

# Mở giao diện coding agent tương tác (REPL):
npx --yes --ignore-scripts --allow-git=all github:kaka2k1/agent-office-cli#v0.2.8

# Hoặc chạy nhanh 1 tác vụ trực tiếp trên repo hiện tại:
npx --yes --ignore-scripts --allow-git=all github:kaka2k1/agent-office-cli#v0.2.8 --repo . "/auto Fix failing unit tests"
```

### Cài Global (để gõ thẳng lệnh `agent_office_cli` ở bất kỳ đâu)
```bash
npm install -g --ignore-scripts --allow-git=all github:kaka2k1/agent-office-cli#v0.2.8
agent_office_cli --version
agent_office_cli doctor
```

### Lưu ý riêng theo hệ điều hành
- **Linux / macOS (Khuyến nghị):** Cài `bubblewrap` một lần để bật OS sandbox fail-closed mặc định (`AO_CLI_SANDBOX=bwrap`):
  ```bash
  sudo apt-get update && sudo apt-get install -y bubblewrap
  ```
- **Windows (PowerShell / CMD):**
  - *An toàn nhất cho repo lạ:* Chạy trong **WSL2 (Ubuntu + `bubblewrap`)** hoặc **Docker**:
    ```powershell
    docker run --rm -it --cap-drop=ALL --security-opt=no-new-privileges `
      -v "${PWD}:/workspace" -w /workspace `
      -e AO_OLLAMA_URL=http://host.docker.internal:11434 `
      python:3.12-slim bash -lc "pip install -q git+https://github.com/kaka2k1/agent-office-cli.git@v0.2.8 && agent_office_cli --sandbox off --repo /workspace '/auto Fix tests'"
    ```
  - *Windows native (chỉ hỏi đáp, đọc và sửa file; không chạy được lệnh hay test; chỉ dùng cho repo tin cậy):* Cần Python 3.10+ (`winget install astral-sh.uv` hoặc Python từ python.org), chạy trực tiếp bằng `npx --yes --ignore-scripts --allow-git=all github:kaka2k1/agent-office-cli#v0.2.8`.

---

## 2. Đăng nhập User/Password trước khi cài đặt & Web Admin UI

Bạn có thể yêu cầu **bắt buộc đăng nhập Username + Password trước khi CLI tạo venv/cài đặt**, và quản trị toàn bộ tài khoản qua giao diện web tích hợp sẵn (`/admin/cli-users`).

### 2.1. Khởi chạy Server Xác thực & Giao diện Web Admin (cho người quản trị)
```bash
# Linux / macOS:
export AO_ADMIN_USER="admin"
export AO_ADMIN_PASS="MatKhauAdminManh!2026"
python3 -m orchestrator.cli_users_admin --host 0.0.0.0 --port 8787
```
Mở trình duyệt tại **`http://<server-ip>:8787/admin/cli-users`** để:
- Tạo tài khoản mới (có nút **Random pass** tạo mật khẩu mạnh).
- Khóa / Mở khóa tài khoản (khóa sẽ lập tức thu hồi mọi token đang hoạt động).
- Đổi mật khẩu, thu hồi token, xóa tài khoản.
- Xem nhật ký đăng nhập / cài đặt (`Audit Log`: thời gian, user, trạng thái OK/FAIL, IP, phiên bản CLI).

*(Mật khẩu người dùng được băm bằng `scrypt` + salt ngẫu nhiên 16-byte; token lưu dạng SHA-256 trong SQLite quyền `0600`.)*

### 2.2. Cài đặt & Chạy CLI với cổng đăng nhập bắt buộc (cho người dùng)
```bash
# Linux / macOS:
export AO_CLI_AUTH_URL="http://<server-ip>:8787"
npx --yes --ignore-scripts --allow-git=all github:kaka2k1/agent-office-cli#v0.2.8 doctor

# Windows PowerShell:
$env:AO_CLI_AUTH_URL="http://<server-ip>:8787"
npx --yes --ignore-scripts --allow-git=all github:kaka2k1/agent-office-cli#v0.2.8 doctor
```
- CLI sẽ yêu cầu nhập `Username` và `Password` (ẩn ký tự) **trước khi tạo venv hay cài bất kỳ gói Python nào**.
- Sai mật khẩu hoặc tài khoản bị Admin khóa -> thoát ngay với mã lỗi `3` và không cài gì vào máy.
- Đăng nhập thành công -> lưu phiên tại `~/.agent-office/cli_session.json` (quyền `0600`). Kiểm tra hoặc đăng xuất bằng:
  ```bash
  agent_office_cli auth-status
  agent_office_cli auth-logout
  ```

---

## 3. Kết nối Model LLM (Ollama / llama-server / Gateway)

Mặc định CLI kết nối tới **Ollama** tại `http://127.0.0.1:11434`. Bạn có thể trỏ tới server local hoặc remote bằng biến môi trường:

```bash
# Linux / macOS:
export AO_OLLAMA_URL="http://127.0.0.1:11434"
export AO_CLI_LOCKED_MODEL="qwen3:30b-a3b"   # hoặc model bất kỳ bạn đã pull trong Ollama
agent_office_cli --repo .

# Windows PowerShell:
$env:AO_OLLAMA_URL="http://127.0.0.1:11434"
$env:AO_CLI_LOCKED_MODEL="qwen3:30b-a3b"
agent_office_cli --repo .
```

Hoặc dùng gateway nội bộ có xác thực tài khoản:
```bash
agent_office_cli login
agent_office_cli whoami
```

---

## 4. Bộ Slash Commands kiểu `agy` (chạy trong REPL hoặc lệnh đơn)

Gõ `agent_office_cli` (hoặc `agent_office_cli --interactive`) để vào chế độ tương tác, rồi dùng các lệnh sau:

| Lệnh | Chức năng |
|---|---|
| `/auto [task]` | Bật chế độ tự động (`permission=acceptEdits` + `E4_LEAN` auto-commit + `TxEdit`), tự sửa & kiểm thử |
| `/plan [task]` | Bật chế độ lập kế hoạch trước (`permission=plan`), chỉ đọc & lập kế hoạch chi tiết trước khi sửa file |
| `/goal <task>` | Chế độ mục tiêu chạy sâu (`mode=high`, `max_loops>=8`) tới khi hoàn tất & pass test |
| `/boost [task]` | Chế độ suy luận sâu tối đa (`mode=xhigh`) cho bài toán phức tạp |
| `/grill-me [topic]` | Phỏng vấn ngược làm rõ yêu cầu, điều kiện biên & trade-off thiết kế (read-only) |
| `/mode <low\|medium\|high\|xhigh>` | Đổi độ sâu suy luận ngay trong phiên |
| `/sandbox <bwrap\|auto\|off>` | Xem hoặc đổi chế độ sandbox |
| `/status` | Xem nhanh `version`, `mode`, `permission`, `sandbox`, `E4_LEAN`, `session`, `repo` |
| `/compact` | Nén lịch sử hội thoại ở lượt kế tiếp để tiết kiệm context |
| `/clear` hoặc `/new` | Tạo phiên mới sạch lịch sử |
| `/doctor` | Kiểm tra Python, `uv`, `bwrap`/Docker/WSL2, LLM endpoint và phiên bản mới |
| `/update [--check]` | Kiểm tra hoặc tự cập nhật bản mới (có xác minh `SHA256SUMS.txt`) |
| `/memory` · `/agents` · `/permissions` · `/hooks` | Xem bộ nhớ dự án (`AGENTS.md`/`CLAUDE.md`), sub-agent và quyền |
| `/like`, `/dislike [tag]`, `/correct <text>` | Ghi nhận phản hồi chất lượng phiên làm việc |
| `/help` · `/quit` | Xem danh sách lệnh / thoát |

---

## 5. Tự động thông báo & Cập nhật phiên bản (SHA-256 Verified)

- Mỗi khi bạn chạy `agent_office_cli`, CLI tự kiểm tra bản mới trên GitHub Releases (cache 12 giờ, timeout 2s không làm chậm, tắt bằng `AO_CLI_NO_UPDATE_CHECK=1`).
- Khi có bản mới, CLI hiện thông báo và bạn chỉ cần chạy:
  ```bash
  agent_office_cli update
  ```
- Trình cập nhật tải cả `.whl` lẫn **`SHA256SUMS.txt`**, kiểm tra khớp mã băm **SHA-256** rồi mới nâng cấp venv cô lập (`~/.agent-office/runtime/`). Nếu sai hash sẽ hủy ngay lập tức.

---

## 6. Kiến trúc Bảo mật (Chống tấn công Supply-Chain & Prompt Injection)

1. **Zero npm dependencies & Zero `postinstall` scripts:** Miễn nhiễm với mã độc cài đặt npm; chạy an toàn với `--ignore-scripts`.
2. **Isolated Python Runtime:** Cài gói Python vào `~/.agent-office/runtime/v<VERSION>/venv/` hoàn toàn tách biệt với Python hệ thống.
3. **Fail-Closed OS Sandbox:** Trên Linux mặc định bắt buộc `bwrap` (`AO_CLI_SANDBOX=bwrap`); trên Windows native hiển thị cảnh báo và khuyên dùng WSL2/Docker cho repo không tin cậy.
4. **Pre-Dispatch Safeguard + Transactional `compile()` Edit:** Chặn prompt injection & lộ bí mật trước khi gọi LLM, kiểm biên dịch Python trong RAM trước khi ghi xuống đĩa để không bao giờ làm hỏng file nguồn.

## Require test evidence in automation

Run the native CLI with a project-specific test command and inspect its exit status.

```sh
agent-office --repo . --check "python -m pytest -q" --require-verified --json "Fix the failing parser tests"
```

For a coding run, `--require-verified` requires a current passing test receipt matching the final workspace.
A receipt from an earlier session cannot satisfy the requirement by itself.
An otherwise successful run without that evidence exits 1. Existing failures retain their exit codes.
The default mode can exit 0 for completed work with unverified edits and warns on stderr in text mode.
Check `verification_status` in JSON or the final `stream-json` event.
A test command that exits successfully without a recognized passing test count may yield
`unverified_no_tests`. Use a trusted test command that prints a pytest or unittest summary.
The CLI interprets the command output and cannot independently guarantee test quality.
