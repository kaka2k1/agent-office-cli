# Agent Office CLI (`agent_office_cli`)

Trợ lý lập trình chạy trong terminal: đọc và sửa code, chạy lệnh và test, tra cứu web, điều khiển trình duyệt. Dùng được với model chạy trên máy bạn (Ollama) hoặc qua máy chủ có tài khoản.

- [Cài trên Linux](#1-cài-trên-linux)
- [Cài trên Windows](#2-cài-trên-windows)
- [Đăng nhập và chạy lần đầu](#3-đăng-nhập-và-chạy-lần-đầu)
- [Cập nhật](#4-cập-nhật)
- [Điều khiển trình duyệt](#5-điều-khiển-trình-duyệt-tuỳ-chọn)
- [Lỗi thường gặp](#6-lỗi-thường-gặp)
- [Gỡ cài đặt](#7-gỡ-cài-đặt)

---

**Có gì mới ở từng phiên bản và cách dùng:** xem [CHANGELOG](CHANGELOG.md), hoặc gõ `/whatsnew` trong CLI (từ bản 0.2.10).

## 1. Cài trên Linux

Chạy lần lượt từng khối lệnh. Không cần cài sẵn Python, Node.js hay Git.

**Bước 1. Cài `bubblewrap`.** CLI chạy mọi lệnh trong hộp cát của `bubblewrap`; thiếu nó, CLI từ chối chạy lệnh.

```bash
sudo apt-get update && sudo apt-get install -y bubblewrap curl
```

Fedora: `sudo dnf install -y bubblewrap curl`. Arch: `sudo pacman -S bubblewrap curl`.

**Bước 2. Cài `uv`** (trình cài đặt Python), rồi mở lại terminal.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Bước 3. Cài CLI.**

```bash
uv tool install --managed-python --python 3.12 https://github.com/kaka2k1/agent-office-cli/releases/download/v0.2.10/agent_office_cli-0.2.10-py3-none-any.whl
```

**Bước 4. Kiểm tra.**

```bash
agent_office_cli --version
agent_office_cli doctor
```

Dòng `bubblewrap (bwrap)` phải hiện một đường dẫn, không phải `MISSING`.

**Chỉ với Ubuntu 24.04 trở lên cài thẳng trên máy (WSL2 không cần):** hệ điều hành mặc định chặn hộp cát. Chạy thêm một lần:

```bash
sudo apt-get install -y apparmor-profiles
sudo ln -s /usr/share/apparmor/extra-profiles/bwrap-userns-restrict /etc/apparmor.d/bwrap-userns-restrict
sudo apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict
bwrap --ro-bind / / true && echo "Hộp cát chạy được"
```

---

## 2. Cài trên Windows

Nên cài CLI **bên trong WSL2** (Linux chạy trong Windows): ở đó lệnh chạy trong hộp cát. Từ bản 0.2.9, Windows thuần cũng chạy được lệnh và test, nhưng không có hộp cát nên CLI hỏi bạn trước từng lệnh.

**Bước 1. Cài WSL2.** Mở **PowerShell** bằng quyền quản trị (Run as administrator):

```powershell
wsl --install -d Ubuntu
```

Khởi động lại máy nếu được yêu cầu. Mở **Ubuntu** từ menu Start, đặt tên người dùng và mật khẩu cho Linux.

**Bước 2. Cài CLI.** Trong cửa sổ **Ubuntu** (không phải PowerShell), làm đúng các bước ở [mục 1](#1-cài-trên-linux).

**Bước 3. Mở dự án.** Ổ `C:` của Windows nằm ở `/mnt/c` trong Ubuntu:

```bash
cd /mnt/c/Users/<tên-của-bạn>/du-an
agent_office_cli
```

Dự án lớn chạy nhanh hơn nhiều nếu để trong thư mục của Linux, ví dụ `~/du-an`.

### Không cài được WSL2

Cài thẳng trên Windows, không cần WSL2. **Không có hộp cát**: lệnh bạn duyệt chạy với toàn bộ quyền của bạn, vì vậy chỉ mở dự án mà bạn tin tưởng và đọc kỹ lệnh trước khi gõ `c`. Trong PowerShell:

```powershell
winget install --id astral-sh.uv -e
# Đóng PowerShell, mở lại, rồi chạy tiếp:
uv tool install --managed-python --python 3.12 https://github.com/kaka2k1/agent-office-cli/releases/download/v0.2.10/agent_office_cli-0.2.10-py3-none-any.whl
uv tool update-shell
# Đóng PowerShell và mở lại lần nữa:
agent_office_cli doctor
```

---

## 3. Đăng nhập và chạy lần đầu

**Cách A. Dùng máy chủ có tài khoản.** Người quản trị gửi riêng cho bạn địa chỉ máy chủ, tên tài khoản và khoá.

```bash
agent_office_cli login --gateway <địa-chỉ-máy-chủ>
agent_office_cli whoami
```

**Cách B. Dùng Ollama trên máy bạn.**

```bash
export AO_OLLAMA_URL="http://127.0.0.1:11434"
export AO_CLI_LOCKED_MODEL="qwen3:30b-a3b"   # một model bạn đã tải trong Ollama
```

**Chạy:**

```bash
cd du-an-cua-ban
agent_office_cli                                         # chế độ trò chuyện
agent_office_cli --repo . "Sửa test đang lỗi trong tests/test_api.py"   # làm một việc rồi thoát
```

Trong chế độ trò chuyện, gõ `/help` để xem các lệnh và `/quit` để thoát.

---

## 4. Cập nhật

```bash
agent_office_cli update
agent_office_cli --version
```

CLI kiểm tra mã SHA-256 của bản tải về trước khi cài.

**Nếu bạn đã cài bản 0.2.5 trở về trước bằng `npm`:** lệnh `update` của các bản đó báo thành công nhưng vẫn chạy bản cũ. Gỡ bản cũ rồi cài lại theo mục 1:

```bash
npm uninstall -g @kaka2k1/agent-office-cli
```

---

## 5. Điều khiển trình duyệt (tuỳ chọn)

Cài thêm Playwright và Chromium vào cùng chỗ với CLI:

```bash
uv tool install --managed-python --python 3.12 --force --with playwright https://github.com/kaka2k1/agent-office-cli/releases/download/v0.2.10/agent_office_cli-0.2.10-py3-none-any.whl
"$(uv tool dir)/agent-office-cli/bin/python" -m playwright install --with-deps chromium
```

Bật khi chạy:

```bash
agent_office_cli --allow-computer "Mở example.com và cho biết tiêu đề trang"
```

Muốn CLI điều khiển cả cửa sổ trên màn hình Linux (X11), cài thêm `sudo apt-get install -y xdotool`.

---

## 6. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `agent_office_cli: command not found` | Chạy `uv tool update-shell`, rồi mở lại terminal |
| `Sandbox (fail-closed) không dựng được…` | Cài `bubblewrap`. Ubuntu 24.04 trở lên: làm thêm phần cuối mục 1 |
| `LLM status: MAINTENANCE / OFFLINE` | Chưa đăng nhập, sai địa chỉ máy chủ, hoặc Ollama chưa chạy |
| `Chưa đăng nhập` | Chạy `agent_office_cli login --gateway <địa-chỉ-máy-chủ>` |
| `Playwright is not installed` hoặc `Chromium is not installed` | Làm mục 5 |
| npm báo `EALLOWGIT` | npm 12 chặn cài từ GitHub. Dùng `uv` như mục 1, hoặc thêm `--allow-git=all` |

### Cài bằng npm

Cần Node.js 18+, Git và Python 3.10+ (hoặc `uv`). `--allow-git=all` cần cho npm 12:

```bash
npm install -g --ignore-scripts --allow-git=all github:kaka2k1/agent-office-cli#v0.2.10
agent_office_cli doctor
```

---

## 7. Gỡ cài đặt

```bash
uv tool uninstall agent-office-cli        # nếu cài bằng uv
npm uninstall -g @kaka2k1/agent-office-cli   # nếu cài bằng npm
```

Thông tin đăng nhập nằm trong `~/.agent_office`, phần chạy của bản npm nằm trong `~/.agent-office`. Xoá hai thư mục này nếu bạn không dùng nữa.

---

## 8. Các lệnh trong chế độ trò chuyện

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
| `/draw <mô hình>` | Vẽ sơ đồ kiến trúc mô hình ra PNG và SVG: `/draw yolo11m`, `/draw --file model.onnx`, `/draw --list` |
| `/doctor` | Kiểm tra Python, `uv`, `bwrap`/Docker/WSL2, LLM endpoint và phiên bản mới |
| `/update [--check]` | Kiểm tra hoặc tự cập nhật bản mới (có xác minh `SHA256SUMS.txt`) |
| `/memory` · `/agents` · `/permissions` · `/hooks` | Xem bộ nhớ dự án (`AGENTS.md`/`CLAUDE.md`), sub-agent và quyền |
| `/like`, `/dislike [tag]`, `/correct <text>` | Ghi nhận phản hồi chất lượng phiên làm việc |
| `/help` · `/quit` | Xem danh sách lệnh / thoát |

### Vẽ kiến trúc mô hình

Chạy trên máy bạn, không cần mạng, không cần đăng nhập. Tệp mô hình chỉ được đọc, không chạy.

```bash
agent_office_cli draw yolo11m                        # kiến trúc có sẵn, xem hết: draw --list
agent_office_cli draw --file model.onnx --out so-do  # mô hình của bạn: ONNX, config.json, YAML của YOLO, JSON của Keras, print(model) lưu thành .txt
```

Agent hoặc IDE khác dùng được qua MCP, ví dụ trong `.mcp.json`:

```json
{"mcpServers": {"ve-kien-truc": {"command": "agent_office_cli", "args": ["mcp-serve", "--repo", "."]}}}
```

---

## 9. Dành cho quản trị: bắt buộc đăng nhập trước khi cài (bản npm)

Bạn có thể yêu cầu **bắt buộc đăng nhập Username + Password trước khi CLI tạo venv/cài đặt**, và quản trị toàn bộ tài khoản qua giao diện web tích hợp sẵn (`/admin/cli-users`).

### 9.1. Khởi chạy Server Xác thực & Giao diện Web Admin (cho người quản trị)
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

### 9.2. Cài đặt & Chạy CLI với cổng đăng nhập bắt buộc (cho người dùng)
```bash
# Linux / macOS:
export AO_CLI_AUTH_URL="http://<server-ip>:8787"
npx --yes --ignore-scripts --allow-git=all github:kaka2k1/agent-office-cli#v0.2.10 doctor

# Windows PowerShell:
$env:AO_CLI_AUTH_URL="http://<server-ip>:8787"
npx --yes --ignore-scripts --allow-git=all github:kaka2k1/agent-office-cli#v0.2.10 doctor
```
- CLI sẽ yêu cầu nhập `Username` và `Password` (ẩn ký tự) **trước khi tạo venv hay cài bất kỳ gói Python nào**.
- Sai mật khẩu hoặc tài khoản bị Admin khóa -> thoát ngay với mã lỗi `3` và không cài gì vào máy.
- Đăng nhập thành công -> lưu phiên tại `~/.agent-office/cli_session.json` (quyền `0600`). Kiểm tra hoặc đăng xuất bằng:
  ```bash
  agent_office_cli auth-status
  agent_office_cli auth-logout
  ```

---

## 10. Kiến trúc Bảo mật (Chống tấn công Supply-Chain & Prompt Injection)

1. **Zero npm dependencies & Zero `postinstall` scripts:** Miễn nhiễm với mã độc cài đặt npm; chạy an toàn với `--ignore-scripts`.
2. **Isolated Python Runtime:** Cài gói Python vào `~/.agent-office/runtime/v<VERSION>/venv/` hoàn toàn tách biệt với Python hệ thống.
3. **Fail-Closed OS Sandbox:** Trên Linux mặc định bắt buộc `bwrap` (`AO_CLI_SANDBOX=bwrap`); Windows thuần không có hộp cát: mỗi lệnh phải được bạn duyệt, một số lệnh phá hoại bị chặn hẳn; dự án lạ thì dùng WSL2.
   - **Trao đổi khóa hậu lượng tử:** cài bằng `uv` với `--managed-python` thì kết nối tới địa chỉ `https://` của máy chủ dùng X25519MLKEM768 (cần OpenSSL 3.5 trở lên). Xem máy mình: `agent_office_cli doctor`, dòng `Post-quantum key exchange`.
4. **Pre-Dispatch Safeguard + Transactional `compile()` Edit:** Chặn prompt injection & lộ bí mật trước khi gọi LLM, kiểm biên dịch Python trong RAM trước khi ghi xuống đĩa để không bao giờ làm hỏng file nguồn.
