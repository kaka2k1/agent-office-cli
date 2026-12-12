# Agent Office CLI — Cross-Platform Secure Install & Usage (Windows & Linux)

## 1. Quick Start via `npx` (Zero `postinstall` Scripts, Zero npm Dependencies)

### Linux / macOS (Recommended: `bwrap` OS sandbox enabled by default)
```bash
# Install bubblewrap once (Ubuntu/Debian) for fail-closed OS sandboxing:
sudo apt-get update && sudo apt-get install -y bubblewrap

# Run pinned version safely (works even with --ignore-scripts!):
npx --yes --ignore-scripts github:kaka2k1/agent-office-cli#v0.1.2 doctor
npx --yes --ignore-scripts github:kaka2k1/agent-office-cli#v0.1.2 --repo . "Fix failing unit tests"
```

### Windows (PowerShell / CMD)
- **Best security (recommended for untrusted repos):** Run inside **WSL2 (Ubuntu)** with `bubblewrap`, or inside **Docker**:
  ```powershell
  docker run --rm -it --cap-drop=ALL --security-opt=no-new-privileges `
    -v "${PWD}:/workspace" -w /workspace `
    -e AO_OLLAMA_URL=http://host.docker.internal:11434 `
    python:3.12-slim bash -lc "pip install -q git+https://github.com/kaka2k1/agent-office-cli.git@v0.1.2 && agent_office_cli --sandbox off --repo /workspace 'Fix tests'"
  ```
- **Windows native (trusted repos only):**
  ```powershell
  npx --yes --ignore-scripts github:kaka2k1/agent-office-cli#v0.1.2 doctor
  npx --yes --ignore-scripts github:kaka2k1/agent-office-cli#v0.1.2 --repo . --permission-mode default "Fix failing tests"
  ```

### Global Install (so `agent_office_cli` works directly from any terminal)
```bash
npm install -g --ignore-scripts github:kaka2k1/agent-office-cli#v0.1.2
agent_office_cli --version
agent_office_cli doctor
```

---

## 2. Built-in Slash Commands (agy-style REPL & One-Shot)

Run `agent_office_cli` (or `agent_office_cli --interactive`) to open the interactive coding REPL, or pass a slash command directly:

- `/auto [task]` — Autonomous mode (`acceptEdits` + `E4_LEAN` auto-commit + transactional compile-checked edits)
- `/plan [task]` — Plan-first read-only mode before editing files
- `/goal <task>` — Extra-thorough goal mode (`mode=high`, `max_loops>=8`)
- `/boost [task]` — Deep thinking mode (`mode=xhigh`)
- `/grill-me [topic]` — Design-interview mode (clarify edge cases & trade-offs before coding)
- `/mode <low|medium|high|xhigh>`, `/sandbox <bwrap|auto|off>`, `/status`, `/compact`, `/clear`, `/new`, `/doctor`, `/update`, `/help`

## 3. Automatic Update Notifications & SHA-256 Verified Self-Update

- Every time you run `agent_office_cli`, it checks GitHub Releases at most once every 12 hours (non-blocking, 2s timeout, skipped on `--json`, disabled via `AO_CLI_NO_UPDATE_CHECK=1`).
- When a new release is published, `agent_office_cli` notifies you automatically:
  ```
  [agent_office_cli] New version available: v0.2.0 (current: v0.1.2).
  Run `agent_office_cli update` or `npx --yes github:kaka2k1/agent-office-cli#v0.2.0`.
  ```
- Running **`agent_office_cli update`** downloads both the release `.whl` and **`SHA256SUMS.txt`**, verifies the **SHA-256 digest** before installing, and **aborts immediately** on any checksum mismatch.

---

## 3. Security Architecture (Anti-Supply-Chain & Anti-Prompt-Injection)

1. **Zero npm dependencies & zero `postinstall` scripts:** Immune to npm install-time malware; safe with `--ignore-scripts`.
2. **Isolated Python Runtime:** Installs into `~/.agent-office/runtime/v<VERSION>/venv/` without touching system Python.
3. **Fail-Closed Sandbox (Linux):** Defaults to `AO_CLI_SANDBOX=bwrap` (workspace-confined, no arbitrary filesystem escape).
4. **Pre-Dispatch Safeguard + Transactional `compile()` Edit + E4_LEAN Harness:** Blocks prompt-injection/secret-exfiltration attempts before LLM inference, validates Python compilation in memory before touching disk, and enforces SHA-256 verification receipts.
