#!/usr/bin/env bash
# Package tasks, hidden tests, preregistrations, figure scripts, and sanitized logs
# into a Zenodo-ready replication tarball (excluding secrets, tokens, and model weights).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/dist}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
PKG_NAME="agent_office_q1_replication_${STAMP}"
STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/${PKG_NAME}.XXXXXX")"
TARBALL="${OUT_DIR}/${PKG_NAME}.tar.gz"

cleanup() {
    rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

mkdir -p "${OUT_DIR}" "${STAGE_DIR}/${PKG_NAME}"
DEST="${STAGE_DIR}/${PKG_NAME}"

copy_if_exists() {
    local rel="$1"
    local src="${REPO_ROOT}/${rel}"
    if [[ -e "${src}" ]]; then
        mkdir -p "${DEST}/$(dirname "${rel}")"
        cp -a "${src}" "${DEST}/${rel}"
    fi
}

echo "[1/5] Copying preregistered holdout tasks, hidden tests, and PREREG manifests..."
for h in code_blind4 code_blind5 code_blind6 code_blind7 final_r17 r8_screen; do
    copy_if_exists "bench/${h}/tasks.jsonl"
    copy_if_exists "bench/${h}/PREREG.md"
    copy_if_exists "bench/${h}/manifest.json"
    copy_if_exists "bench/${h}/addendum.md"
done

echo "[2/5] Copying paper sources, figure scripts, audit sheet, and replication README..."
copy_if_exists "docs/paper/main.tex"
copy_if_exists "docs/paper/refs.bib"
copy_if_exists "docs/paper/replication/human_audit_sheet.csv"
copy_if_exists "docs/paper/replication/README.md"
copy_if_exists "docs/paper/replication/pack_replication.sh"
for f in "${REPO_ROOT}"/docs/paper/figures/*.{py,pdf,png}; do
    [[ -e "${f}" ]] && copy_if_exists "docs/paper/figures/$(basename "${f}")"
done

echo "[3/5] Copying router evaluation datasets and summary JSONs..."
copy_if_exists "router_distill/evaluate.py"
copy_if_exists "router_distill/common.py"
copy_if_exists "router_distill/runs/eval_minilm_ce.json"
copy_if_exists "router_distill/runs/eval_minilm_kd.json"
for f in tasks_holdout.jsonl routing_blind.jsonl routing_blind2.jsonl routing_gemini_boundary.jsonl; do
    copy_if_exists "iot/bench/harness/${f}"
done

echo "[4/5] Copying sanitized benchmark result JSONs (excluding secrets/tokens/workspaces)..."
copy_if_exists "results/ext_harness_r8_screen.json"
copy_if_exists "results/ledger.jsonl"
copy_if_exists "deploy/ubuntu/qwen4_llama_switch.sh"
copy_if_exists "deploy/ubuntu/ollama_compat_proxy.py"

# Remove any accidental secret files, caches, or private keys inside the staging directory
find "${DEST}" \( \
    -name "*.env" -o -name ".env*" -o -name "*secret*" -o -name "*token*" \
    -o -name "*.pem" -o -name "*.key" -o -name "__pycache__" -o -name "*.pyc" \
    \) -exec rm -rf {} + 2>/dev/null || true

# Record git provenance and SHA-256 manifest
{
    echo "packaged_utc=${STAMP}"
    echo "git_commit=$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "git_dirty=$(git -C "${REPO_ROOT}" status --porcelain 2>/dev/null | wc -l)"
} > "${DEST}/PROVENANCE.txt"

(cd "${DEST}" && find . -type f ! -name "SHA256SUMS.txt" | sort | xargs sha256sum > SHA256SUMS.txt)

echo "[5/5] Building tarball ${TARBALL}..."
tar -czf "${TARBALL}" -C "${STAGE_DIR}" "${PKG_NAME}"
sha256sum "${TARBALL}" > "${TARBALL}.sha256"

echo "Done: ${TARBALL}"
cat "${TARBALL}.sha256"
