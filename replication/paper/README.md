# Replication Package — Verification Reliability, Reproducibility and Resource Efficiency of Local LLM Coding Agents

This directory prepares the Zenodo-ready replication archive for the paper *Correctness Is Not Enough: Verification Reliability, Reproducibility and Resource Efficiency of Local LLM Coding Agents*.

## Contents

- `human_audit_sheet.csv` — Deterministic 20-task stratified sample drawn from `bench/code_blind4..7/tasks.jsonl` (5 tasks per holdout: 2 bug-fix, 2 feature-extension, 1 from-scratch, balanced across standard and hard difficulty; PRNG seed `20261211`) for independent two-reviewer scoring of prompt clarity (1–5), specification ambiguity (0/1), and hidden-test coverage (1–5) to compute Cohen's $\kappa$.
- `pack_replication.sh` — Builds a self-contained, Zenodo-ready `.tar.gz` archive (plus `.sha256` checksum and internal `SHA256SUMS.txt` + `PROVENANCE.txt`) containing:
  - Frozen holdout tasks, hidden tests, and preregistrations (`bench/code_blind4..7/`, `bench/final_r17/`, `bench/r8_screen/`)
  - Paper LaTeX source, bibliography, and figure-generation scripts (`docs/paper/main.tex`, `refs.bib`, `figures/*.py`)
  - Router evaluation sets and calibrated summary JSONs (`router_distill/evaluate.py`, `router_distill/runs/eval_minilm_*.json`, `iot/bench/harness/*.jsonl`)
  - Serving configuration scripts (`deploy/ubuntu/qwen4_llama_switch.sh`, `ollama_compat_proxy.py`)
  - Sanitized benchmark result JSONs (`results/ext_harness_r8_screen.json`, `results/ledger.jsonl`)
  - Automatically strips `.env*`, `*secret*`, `*token*`, `*.pem`, `*.key`, and `__pycache__`.

## Serving Stack Provenance

- **Binary:** `llama-server` `1.1.0-dev` (build 1, commit `59b716523`, GNU 13.3.1, Linux x86_64, bundled with Ollama 0.40.21)
- **Model:** Qwen4-35B-A3B IQ4\_XS (30 GB GGUF), SHA-256: `e1cf779a66a3a945ca9874c072d0582db96a00b364b4f08e64e537970768f2c5`
- **Flags:** `-ngl 99 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --threads 6 --jinja -ot per_layer_token_embd=CPU --spec-type draft-mtp --spec-draft-n-max 2 -ts 44,56 -c 16384 --parallel 1 --sleep-idle-seconds 600`

## Usage

```bash
# Verify script syntax
bash -n docs/paper/replication/pack_replication.sh

# Build Zenodo-ready tarball in docs/paper/replication/dist/
bash docs/paper/replication/pack_replication.sh
```
