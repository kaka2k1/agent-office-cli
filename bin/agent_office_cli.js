#!/usr/bin/env node
"use strict";

/**
 * Security-first cross-platform (Windows & Linux/macOS) npx launcher for Agent Office CLI.
 *
 * Supply-chain & runtime security invariants:
 *   1. ZERO third-party npm dependencies and ZERO postinstall scripts (safe with `npx --ignore-scripts`).
 *   2. Installs the bundled Python CLI into an isolated per-version venv (~/.agent-office/runtime/vX.Y.Z/).
 *   3. Enforces fail-closed `bwrap` sandbox on Linux by default; warns & enforces approval guard on native Windows.
 *   4. Supports `agent_office_cli --version`, `agent_office_cli doctor`, and SHA-256 verified `agent_office_cli update`.
 */

const fs = require("fs");
const os = require("os");
const path = require("path");
const { spawnSync } = require("child_process");

const PKG_ROOT = path.resolve(__dirname, "..");
const PKG = JSON.parse(fs.readFileSync(path.join(PKG_ROOT, "package.json"), "utf8"));
const VERSION = PKG.version || "0.1.0";
const IS_WIN = process.platform === "win32";
const STATE_HOME = process.env.AO_CLI_HOME || path.join(os.homedir(), ".agent-office");
const RUNTIME_DIR = path.join(STATE_HOME, "runtime", `v${VERSION}`);
const VENV_DIR = path.join(RUNTIME_DIR, "venv");
const READY_MARKER = path.join(RUNTIME_DIR, ".ready");

function venvPython(venvDir) {
  return IS_WIN
    ? path.join(venvDir, "Scripts", "python.exe")
    : path.join(venvDir, "bin", "python");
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

function ensureRuntime() {
  // Developer / local repo override: allow using an existing venv directly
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
    res = spawnSync("uv", ["venv", "--python", "3.12", VENV_DIR], { stdio: "inherit", shell: false });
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

function buildSafeEnv() {
  const env = { ...process.env };
  // Default to winning E4_LEAN coding harness when invoked via the user-facing CLI
  env.AO_CLI_E4_PROTOCOL = env.AO_CLI_E4_PROTOCOL || "1";
  env.AO_CLI_LEAN_TOOLS = env.AO_CLI_LEAN_TOOLS || "1";
  env.AO_CLI_TX_EDIT = env.AO_CLI_TX_EDIT || "1";
  env.AO_CLI_SUCCESS_REPEAT_GUARD = env.AO_CLI_SUCCESS_REPEAT_GUARD || "1";
  env.AO_CLI_LENGTH_FINISH_HYGIENE = env.AO_CLI_LENGTH_FINISH_HYGIENE || "1";

  if (!IS_WIN) {
    // Linux/macOS: fail-closed bubblewrap sandbox by default
    env.AO_CLI_SANDBOX = env.AO_CLI_SANDBOX || "bwrap";
  } else {
    // Native Windows has no bwrap: warn loudly and keep safer approval mode unless explicitly overridden
    env.AO_CLI_WINDOWS_NATIVE_GUARD = "1";
    if (!env.AO_CLI_SANDBOX) {
      env.AO_CLI_SANDBOX = "off";
    }
  }
  return env;
}

function main() {
  const args = process.argv.slice(2);

  // Fast-path --version without booting Python venv
  if (args.length === 1 && (args[0] === "-V" || args[0] === "--version")) {
    console.log(`agent_office_cli ${VERSION} (npx wrapper)`);
    process.exit(0);
  }

  if (IS_WIN && args[0] !== "doctor" && args[0] !== "update" && !args.includes("--json")) {
    console.error(
      "[agent_office_cli] Windows native notice: OS-level bwrap sandbox is unavailable on native Windows. " +
      "For untrusted repositories, run inside WSL2 or Docker."
    );
  }

  const py = ensureRuntime();
  const env = buildSafeEnv();
  const cliEntry = path.join(PKG_ROOT, "agent_office_cli.py");
  const child = spawnSync(py, [cliEntry, ...args], {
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

main();
