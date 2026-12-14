#!/usr/bin/env bash
# Reproduce all SecPFL paper experiments (Tables, Ablations, Robustness, Wall-Clock, Crypto Micro-Benchmarks).
# Usage:
#   GPUS="0,1" bash scripts/reproduce_all.sh
# Optional offline mirror overrides:
#   export SECPFL_LLAMA_PATH=/path/to/Llama-3.2-3B
#   export SECPFL_MISTRAL_PATH=/path/to/Mistral-7B-v0.3
#   export SECPFL_DATA_ROOT=/path/to/local_datasets
#   export SECPFL_EXP_ROOT=./experiments

set -euo pipefail

GPUS="${GPUS:-0}"
SEEDS="${SEEDS:-42,41,43}"
ROUNDS="${ROUNDS:-15}"
PYTHON="${PYTHON:-python3}"

echo "=== [Step 0] Running Protocol & Invariant Unit Tests ==="
"$PYTHON" tests/verify_protocol.py

echo "=== [Step 1] Pure-CPU Cryptographic Micro-Benchmarks (N=10, 50, 100, 200) ==="
"$PYTHON" benchmarks/run_crypto_microbench.py

echo "=== [Step 2] End-to-End Wall-Clock Overhead Profiling ==="
"$PYTHON" benchmarks/run_wallclock_profile.py --models llama3b,mistral7b --gpu "${GPUS%%,*}"

echo "=== [Step 3] Component Ablation Matrix (6+1 Variants, 3 Seeds, Restrictive Prior) ==="
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch2_ablation --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch2_ablation_tau2 --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"

echo "=== [Step 4] Non-IID Robustness (alpha=0.3, 0.5, 0.7) & Dropout Verification (10%-30%) ==="
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch2_robustness --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"

echo "=== [Step 5] Main Full-Rank Tables & Heterogeneous Budget Tables (Llama-3.2-3B & Mistral-7B, 3 Seeds) ==="
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch1_multiseed_gap --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch1_llama_secpfl_tau2 --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch1_mistral_fullrank_ms --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"

echo "=== [Step 6] Summarizing Multi-Seed Results ==="
"$PYTHON" benchmarks/summarize_results.py --root "${SECPFL_EXP_ROOT:-./experiments}/batch1_aligned"
"$PYTHON" benchmarks/summarize_results.py --root "${SECPFL_EXP_ROOT:-./experiments}/batch2_ablation"
"$PYTHON" benchmarks/summarize_results.py --root "${SECPFL_EXP_ROOT:-./experiments}/batch2_robustness"

echo "ALL SECPFL EXPERIMENTS COMPLETED."
