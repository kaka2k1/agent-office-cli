# Agent Office CLI (`agent_office_cli`)

Security-first local LLM coding agent CLI for **Windows & Linux**, powered by the deterministic **`E4_LEAN`** harness (SHA-256 verification receipts, transactional `compile()`-checked Python edits, lean tool schemas, pre-dispatch Safeguard, and fail-closed OS sandboxing).

---

## 1. Cài đặt & Chạy nhanh (Quick Start)

### Chạy trực tiếp qua `npx` (không cần cài trước, an toàn 0 `postinstall` script)
```bash
# Kiểm tra môi trường, Python, sandbox & phiên bản:
npx --yes --ignore-scripts github:kaka2k1/agent-office-cli#v0.1.2 doctor

# Mở giao diện coding agent tương tác (REPL):
npx --yes --ignore-scripts github:kaka2k1/agent-office-cli#v0.1.2

# Hoặc chạy nhanh 1 tác vụ trực tiếp trên repo hiện tại:
npx --yes --ignore-scripts github:kaka2k1/agent-office-cli#v0.1.2 --repo . "/auto Fix failing unit tests"
```

### Cài Global (để gõ thẳng lệnh `agent_office_cli` ở bất kỳ đâu)
```bash
npm install -g --ignore-scripts github:kaka2k1/agent-office-cli#v0.1.2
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
      python:3.12-slim bash -lc "pip install -q git+https://github.com/kaka2k1/agent-office-cli.git@v0.1.2 && agent_office_cli --sandbox off --repo /workspace '/auto Fix tests'"
    ```
  - *Windows native (chỉ nên dùng cho repo tin cậy của bạn):* Cần Python 3.10+ (`winget install astral-sh.uv` hoặc Python từ python.org), chạy trực tiếp bằng `npx --yes --ignore-scripts github:kaka2k1/agent-office-cli#v0.1.2`.

---

## 2. Kết nối Model LLM (Ollama / llama-server / Gateway)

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

## 3. Bộ Slash Commands kiểu `agy` (chạy trong REPL hoặc lệnh đơn)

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

## 4. Tự động thông báo & Cập nhật phiên bản (SHA-256 Verified)

- Mỗi khi bạn chạy `agent_office_cli`, CLI tự kiểm tra bản mới trên GitHub Releases (cache 12 giờ, timeout 2s không làm chậm, tắt bằng `AO_CLI_NO_UPDATE_CHECK=1`).
- Khi có bản mới, CLI hiện thông báo và bạn chỉ cần chạy:
  ```bash
  agent_office_cli update
  ```
- Trình cập nhật tải cả `.whl` lẫn **`SHA256SUMS.txt`**, kiểm tra khớp mã băm **SHA-256** rồi mới nâng cấp venv cô lập (`~/.agent-office/runtime/`). Nếu sai hash sẽ hủy ngay lập tức.

---

## 5. Kiến trúc Bảo mật (Chống tấn công Supply-Chain & Prompt Injection)

1. **Zero npm dependencies & Zero `postinstall` scripts:** Miễn nhiễm với mã độc cài đặt npm; chạy an toàn với `--ignore-scripts`.
2. **Isolated Python Runtime:** Cài gói Python vào `~/.agent-office/runtime/v<VERSION>/venv/` hoàn toàn tách biệt với Python hệ thống.
3. **Fail-Closed OS Sandbox:** Trên Linux mặc định bắt buộc `bwrap` (`AO_CLI_SANDBOX=bwrap`); trên Windows native hiển thị cảnh báo và khuyên dùng WSL2/Docker cho repo không tin cậy.
4. **Pre-Dispatch Safeguard + Transactional `compile()` Edit:** Chặn prompt injection & lộ bí mật trước khi gọi LLM, kiểm biên dịch Python trong RAM trước khi ghi xuống đĩa để không bao giờ làm hỏng file nguồn.
