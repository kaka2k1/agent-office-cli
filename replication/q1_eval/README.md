# Q1 Phase 3 Evaluation Runbook (`bench/q1_eval/`)

Scaffolding for **Steps 8, 9, and 10** of `docs/paper/Q1_ROADMAP.md`.

> **Pre-flight rule on `ubuntu-ts`:** Do NOT launch any GPU job until both `queue_cb7.sh` (`CB7 DONE` in `results/cb7.log`) and `ao-ext-harness-after-cb7.service` (`EXT_HARNESS_CB7 DONE` in `results/ext_harness_cb7.log`) have finished.

## Available Models & Packages on `ubuntu-ts` (verified read-only)

- **Primary model (`127.0.0.1:21436` → `llama-server:21438`):** `qwen4-unsloth:35b-a3b-iq4xs`
- **Best available second model (`127.0.0.1:21434`):** `qwen3:30b-a3b-instruct-2507-q4_K_M` (`30.5B`, `Q4_K_M`, `18.56 GB`, `qwen3moe`)
- **Other Ollama models (`127.0.0.1:21439`):** `medgemma2:e4b` (`7.5B`, `Q4_K_M`, `gemma4` family), `qwen4-unsloth:35b-a3b-{iq4nl,iq4xs-e5,iq4xs-e8}`, `qwen3-embedding:0.6b`
- **Optional installs in `~/agent_office_phong/rlvenv`** (currently not installed):
  ```bash
  ~/agent_office_phong/rlvenv/bin/pip install mini-swe-agent datasets
  ```

---

## Step 8 — Public Benchmark (`run_public_bench.py`)

Stages a deterministic 30-task Python subset (Aider Polyglot Python or SWE-bench Lite/Verified) and evaluates `ao_d0`, `ao_e3`, `jcode`, `dsh`, and `mini_swe` (auto-skipped with install instructions if absent) via `bench/ext_harness/oai_proxy.py`.

```bash
cd ~/agent_office_phong/ao_r9

# 1. Stage 30 deterministic Aider Polyglot Python tasks (CPU-only, ~10s)
~/agent_office_phong/rlvenv/bin/python bench/q1_eval/run_public_bench.py \
  --source aider-polyglot --fetch --fetch-only --limit 30 --seed 42 \
  --tasks-file bench/q1_eval/staged/aider_polyglot_py30.jsonl

# 2. Dry-run verification
~/agent_office_phong/rlvenv/bin/python bench/q1_eval/run_public_bench.py \
  --tasks-file bench/q1_eval/staged/aider_polyglot_py30.jsonl --dry-run

# 3. Full matched-model run (after CB7 + ext_harness_cb7 complete)
~/agent_office_phong/rlvenv/bin/python -u bench/q1_eval/run_public_bench.py \
  --tasks-file bench/q1_eval/staged/aider_polyglot_py30.jsonl \
  --arms ao_d0 ao_e3 jcode dsh mini_swe \
  --ext-root /media/ubuntu/01DAD1BE54173750/agent_office_phong_ext \
  --upstream http://127.0.0.1:21436 --port 21492 \
  --num-ctx 16384 --wall-cap 900 \
  --out results/public_aider_py30.json
```

- **Estimated runtime on `ubuntu-ts`:** ~2.5–4.5 hours for 30 tasks × 4–5 arms (resumable per `(arm, task)`).

---

## Step 9 — Second Local Model Cross-Check (`queue_model2.sh`)

Waits automatically for `queue_cb7.sh` and `ao-ext-harness-after-cb7.service` to finish, waits for `llama-server` idle VRAM release (`--sleep-idle-seconds 600`), then runs paired `D0` vs `E3` on 30 deterministic tasks (seed 42) of `bench/code_blind7/tasks.jsonl` using `qwen3:30b-a3b-instruct-2507-q4_K_M` on `127.0.0.1:21434`.

```bash
cd ~/agent_office_phong/ao_r9

# Queue in background (default: qwen3:30b-a3b-instruct-2507-q4_K_M, 30 tasks, seed 42)
nohup bash bench/q1_eval/queue_model2.sh >/dev/null 2>&1 &

# Optional override (e.g., 20 tasks or a freshly pulled gemma4:12b / qwen3:14b)
N_TASKS=20 MODEL2_NAME="qwen3:30b-a3b-instruct-2507-q4_K_M" \
  MODEL2_OLLAMA_URL="http://127.0.0.1:21434" \
  nohup bash bench/q1_eval/queue_model2.sh >/dev/null 2>&1 &
```

- **Estimated runtime on `ubuntu-ts`:** ~1.5–2.5 hours for 30 tasks × 2 arms (`D0`, `E3`).

---

## Step 10 — Controlled 2×2 Nondeterminism Causal Replay (`run_nondet_2x2.py`)

Evaluates `prompt_cache={on,off}` × `kv_cache={q8_0,f16}` on 3 hard tasks (`b4-amortization`, `b5-orderbook`, `b6-npv-irr`) × 3 repeats each, logging per-step divergence points and top-2 logprob margins (`n_probs=2`).

```bash
cd ~/agent_office_phong/ao_r9

# 1. Dry-run check (no GPU)
~/agent_office_phong/rlvenv/bin/python bench/q1_eval/run_nondet_2x2.py --dry-run

# 2. Non-invasive single-cell run against current production server (cache_on_q8)
~/agent_office_phong/rlvenv/bin/python -u bench/q1_eval/run_nondet_2x2.py \
  --mode endpoint --cells cache_on_q8 --repeats 3 \
  --ollama-url http://127.0.0.1:21436 --llama-url http://127.0.0.1:21438 \
  --out results/nondet_2x2.json

# 3. Full automated 2x2 replay (ONLY after production llama-server is idle/stopped)
~/agent_office_phong/rlvenv/bin/python -u bench/q1_eval/run_nondet_2x2.py \
  --mode managed --repeats 3 --llama-port 21458 \
  --out results/nondet_2x2.json
```

- **Estimated runtime on `ubuntu-ts`:** ~45–90 minutes total for all 4 cells × 3 tasks × 3 repeats (36 runs).
