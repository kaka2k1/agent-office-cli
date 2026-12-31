#!/usr/bin/env node
"use strict";

/**
 * Security-first cross-platform (Windows & Linux/macOS) npx launcher for Agent Office CLI.
 *
 * Security invariants:
 *   1. ZERO third-party npm dependencies and ZERO postinstall scripts (safe with `npx --ignore-scripts`).
 *   2. Pre-install User/Password Auth Gate: when AO_CLI_AUTH_URL (or AO_CLI_REQUIRE_LOGIN=1) is set,
 *      verifies username + password against the Admin Auth Server BEFORE creating the venv or installing!
 *   3. Installs the bundled Python CLI into an isolated per-version venv (~/.agent-office/runtime/vX.Y.Z/).
 *   4. Enforces fail-closed `bwrap` sandbox on Linux by default; warns on native Windows.
 */

const fs = require("fs");
const os = require("os");
const path = require("path");
const readline = require("readline");
const { spawnSync } = require("child_process");

const PKG_ROOT = path.resolve(__dirname, "..");
const PKG = JSON.parse(fs.readFileSync(path.join(PKG_ROOT, "package.json"), "utf8"));
const VERSION = PKG.version || "0.1.3";
const IS_WIN = process.platform === "win32";
const STATE_HOME = process.env.AO_CLI_HOME || path.join(os.homedir(), ".agent-office");
const CONFIG_FILE = path.join(STATE_HOME, "config.json");
const SESSION_FILE = path.join(STATE_HOME, "cli_session.json");
const RUNTIME_DIR = path.join(STATE_HOME, "runtime", `v${VERSION}`);
const VENV_DIR = path.join(RUNTIME_DIR, "venv");
const READY_MARKER = path.join(RUNTIME_DIR, ".ready");

function venvPython(venvDir) {
  return IS_WIN
    ? path.join(venvDir, "Scripts", "python.exe")
    : path.join(venvDir, "bin", "python");
}

// The command installed inside the isolated runtime. `agent_office_cli update` upgrades that copy, so it is the one to run:
// running the .py file of this npm package kept the old version after a successful update (fixed in 0.2.7).
function installedCli(py) {
  const cli = path.join(path.dirname(py), IS_WIN ? "agent_office_cli.exe" : "agent_office_cli");
  return fs.existsSync(cli) ? cli : null;
}

function cmdExists(bin, args = ["--version"]) {
  const r = spawnSync(bin, args, { stdio: "ignore", shell: false });
  return !r.error && r.status === 0;
}

function findHostPython() {
  const candidates = IS_WIN
    ? [
        { bin: "py", prefix: ["-3"] },
        { bin: "python", prefix: [] },
        { bin: "python3", prefix: [] },
      ]
    : [
        { bin: "python3", prefix: [] },
        { bin: "python", prefix: [] },
      ];
  for (const c of candidates) {
    const r = spawnSync(
      c.bin,
      [...c.prefix, "-c", "import sys; assert sys.version_info >= (3, 10)"],
      { stdio: "ignore", shell: false }
    );
    if (!r.error && r.status === 0) return c;
  }
  return null;
}

function loadSavedSession() {
  try {
    const raw = JSON.parse(fs.readFileSync(SESSION_FILE, "utf8"));
    if (raw && raw.authUrl && raw.username && raw.token) return raw;
  } catch (_) {}
  return null;
}

function saveSession(authUrl, username, token) {
  fs.mkdirSync(STATE_HOME, { recursive: true, mode: 0o700 });
  fs.writeFileSync(
    SESSION_FILE,
    JSON.stringify({ authUrl: authUrl.replace(/\/+$/, ""), username, token, savedAt: new Date().toISOString() }, null, 2) + "\n",
    { mode: 0o600 }
  );
  try { fs.chmodSync(SESSION_FILE, 0o600); } catch (_) {}
}

function promptLine(question, hidden = false) {
  return new Promise((resolve) => {
    const rl = readline.createInterface({ input: process.stdin, output: process.stderr, terminal: true });
    if (!hidden) {
      rl.question(question, (ans) => { rl.close(); resolve(ans.trim()); });
      return;
    }
    rl._writeToOutput = function (str) {
      if (str.startsWith(question)) rl.output.write(question);
    };
    rl.question(question, (ans) => {
      rl.output.write("\n");
      rl.close();
      resolve(ans);
    });
  });
}

async function verifySessionToken(authUrl, token) {
  try {
    const res = await fetch(`${authUrl.replace(/\/+$/, "")}/v1/cli-auth/verify`, {
      method: "GET",
      headers: { Authorization: `Bearer ${token}` },
      signal: AbortSignal.timeout(6000),
    });
    if (!res.ok) return null;
    return await res.json();
  } catch (_) {
    return null;
  }
}

async function ensureInstallAuth() {
  const envUrl = (process.env.AO_CLI_AUTH_URL || "").trim().replace(/\/+$/, "");
  const requireLogin = process.env.AO_CLI_REQUIRE_LOGIN === "1" || Boolean(envUrl);
  if (!requireLogin) return;

  const saved = loadSavedSession();
  const authUrl = envUrl || (saved && saved.authUrl) || "";

  if (saved && authUrl && saved.authUrl === authUrl) {
    const ok = await verifySessionToken(authUrl, saved.token);
    if (ok && ok.ok) return;
    console.error("[agent_office_cli] Phiên đăng nhập đã hết hạn hoặc bị Admin thu hồi. Vui lòng đăng nhập lại.");
  }

  let targetUrl = authUrl;
  let username = (process.env.AO_CLI_AUTH_USER || "").trim();
  let password = process.env.AO_CLI_AUTH_PASS || "";

  if (!targetUrl && process.stdin.isTTY) {
    targetUrl = (await promptLine("Auth Server URL (vd: http://127.0.0.1:8787): ")).replace(/\/+$/, "");
  }
  if (!targetUrl) {
    console.error("[agent_office_cli] Bắt buộc đăng nhập để cài đặt/chạy. Hãy thiết lập AO_CLI_AUTH_URL.");
    process.exit(3);
  }
  if (!username) {
    if (!process.stdin.isTTY) {
      console.error("[agent_office_cli] Thiếu AO_CLI_AUTH_USER / AO_CLI_AUTH_PASS trong chế độ non-interactive.");
      process.exit(3);
    }
    username = await promptLine("Username: ");
  }
  if (!password) {
    if (!process.stdin.isTTY) {
      console.error("[agent_office_cli] Thiếu AO_CLI_AUTH_PASS trong chế độ non-interactive.");
      process.exit(3);
    }
    password = await promptLine("Password: ", true);
  }

  let resp;
  try {
    resp = await fetch(`${targetUrl}/v1/cli-auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username,
        password,
        platform: `${process.platform}-${process.arch}`,
        cli_version: VERSION,
      }),
      signal: AbortSignal.timeout(8000),
    });
  } catch (err) {
    console.error(`[agent_office_cli] Không kết nối được Auth Server (${targetUrl}): ${err.message}`);
    process.exit(3);
  }

  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data.token) {
    console.error(`[agent_office_cli] Đăng nhập thất bại (${resp.status}): ${data.detail || "Sai tài khoản/mật khẩu hoặc đã bị khóa."}`);
    console.error("[agent_office_cli] Đã hủy cài đặt.");
    process.exit(3);
  }

  saveSession(targetUrl, data.username || username, data.token);
  console.error(`[agent_office_cli] Đăng nhập thành công: ${data.username || username} (${targetUrl}).`);
}

function ensureRuntime() {
  if (process.env.AO_CLI_PYTHON && fs.existsSync(process.env.AO_CLI_PYTHON)) {
    return process.env.AO_CLI_PYTHON;
  }
  const py = venvPython(VENV_DIR);
  if (fs.existsSync(READY_MARKER) && fs.existsSync(py)) {
    return py;
  }

  const hasUv = cmdExists("uv");
  const hostPy = findHostPython();
  if (!hasUv && !hostPy) {
    console.error(
      "[agent_office_cli] Python >= 3.10 (or `uv`) is required.\n" +
      (IS_WIN
        ? "Install Python 3.11+ from https://www.python.org/downloads/ (check 'Add to PATH') or `winget install astral-sh.uv`."
        : "Install Python 3.10+ (`sudo apt install python3 python3-venv`) or `uv`.")
    );
    process.exit(1);
  }

  fs.mkdirSync(RUNTIME_DIR, { recursive: true });
  console.error(`[agent_office_cli] Setting up isolated runtime v${VERSION} in ${VENV_DIR} ...`);

  let res;
  if (hasUv) {
    // uv's own Python brings OpenSSL 3.5+, which offers a post-quantum key exchange; the system one often does not
    res = spawnSync("uv", ["venv", "--managed-python", "--python", "3.12", VENV_DIR], { stdio: "inherit", shell: false });
    if (res.status !== 0) {
      res = spawnSync("uv", ["venv", "--python", "3.12", VENV_DIR], { stdio: "inherit", shell: false });
    }
    if (res.status !== 0) {
      res = spawnSync("uv", ["venv", VENV_DIR], { stdio: "inherit", shell: false });
    }
  } else {
    res = spawnSync(hostPy.bin, [...hostPy.prefix, "-m", "venv", VENV_DIR], { stdio: "inherit", shell: false });
  }
  if (res.error || res.status !== 0) {
    console.error("[agent_office_cli] Failed to create isolated Python venv.");
    process.exit(res.status || 1);
  }

  if (hasUv) {
    res = spawnSync("uv", ["pip", "install", "--python", py, PKG_ROOT], { stdio: "inherit", shell: false });
  } else {
    res = spawnSync(py, ["-m", "pip", "install", "--disable-pip-version-check", PKG_ROOT], { stdio: "inherit", shell: false });
  }
  if (res.error || res.status !== 0) {
    console.error("[agent_office_cli] Failed to install agent-office-cli dependencies.");
    process.exit(res.status || 1);
  }

  fs.writeFileSync(READY_MARKER, JSON.stringify({ version: VERSION, createdAt: new Date().toISOString() }) + "\n");
  return py;
}

function loadUserConfig() {
  try {
    const raw = JSON.parse(fs.readFileSync(CONFIG_FILE, "utf8"));
    return raw && typeof raw === "object" ? raw : {};
  } catch (_) {
    return {};
  }
}

function buildSafeEnv() {
  const cfg = loadUserConfig();
  const env = { ...process.env };
  if (!env.AO_OLLAMA_URL && cfg.ollamaUrl) env.AO_OLLAMA_URL = String(cfg.ollamaUrl);
  if (!env.AO_CLI_LOCKED_MODEL && cfg.model) env.AO_CLI_LOCKED_MODEL = String(cfg.model);
  if (!env.AO_CLI_AUTH_URL && cfg.authUrl) env.AO_CLI_AUTH_URL = String(cfg.authUrl);
  // cli_entry owns harness defaults. Forward explicit overrides unchanged.
  if (!IS_WIN) {
    env.AO_CLI_SANDBOX = env.AO_CLI_SANDBOX || cfg.sandbox || "bwrap";
  } else {
    env.AO_CLI_WINDOWS_NATIVE_GUARD = "1";
    if (!env.AO_CLI_SANDBOX) env.AO_CLI_SANDBOX = cfg.sandbox || "off";
  }
  return env;
}

async function main() {
  const args = process.argv.slice(2);

  const readyCli = !process.env.AO_CLI_PYTHON && fs.existsSync(READY_MARKER) ? installedCli(venvPython(VENV_DIR)) : null;
  if (!readyCli && args.length === 1 && (args[0] === "-V" || args[0] === "--version")) {
    console.log(`agent_office_cli ${VERSION} (npx wrapper)`);
    process.exit(0);
  }
  if (args[0] === "auth-logout") {
    try { fs.unlinkSync(SESSION_FILE); } catch (_) {}
    console.log("Đã đăng xuất phiên cài đặt CLI.");
    process.exit(0);
  }
  if (args[0] === "auth-status") {
    const s = loadSavedSession();
    console.log(s ? `Logged in as ${s.username} @ ${s.authUrl}` : "Chưa đăng nhập.");
    process.exit(0);
  }

  // Enforce pre-install user/password login gate BEFORE creating venv or installing!
  await ensureInstallAuth();

  if (IS_WIN && args[0] !== "doctor" && args[0] !== "update" && !args.includes("--json")) {
    console.error(
      "[agent_office_cli] Windows native notice: OS-level bwrap sandbox is unavailable on native Windows. " +
      "For untrusted repositories, run inside WSL2 or Docker."
    );
  }

  const py = ensureRuntime();
  const env = buildSafeEnv();
  const cliEntry = path.join(PKG_ROOT, "agent_office_cli.py");
  const cli = process.env.AO_CLI_PYTHON ? null : installedCli(py);
  const child = spawnSync(cli || py, cli ? args : [cliEntry, ...args], {
    stdio: "inherit",
    env,
    shell: false,
  });
  if (child.error) {
    console.error(`[agent_office_cli] Launch error: ${child.error.message}`);
    process.exit(1);
  }
  process.exit(child.status == null ? 1 : child.status);
}

main().catch((err) => {
  console.error(`[agent_office_cli] Fatal error: ${err.message}`);
  process.exit(1);
});
