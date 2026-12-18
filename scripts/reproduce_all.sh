#!/usr/bin/env bash
# Run the benchmark suites. All current training jobs select the minimum validation loss.
# Usage:
#   GPUS="0,1" bash scripts/reproduce_all.sh
# Optional offline mirror overrides:
#   export SECPFL_LLAMA_PATH=/path/to/Llama-3.2-3B
#   export SECPFL_MISTRAL_PATH=/path/to/Mistral-7B-v0.3
#   export SECPFL_DATA_ROOT=/path/to/local_datasets
#   export SECPFL_EXP_ROOT=./experiments

set -euo pipefail
cd "$(dirname "$0")/.."

GPUS="${GPUS:-0}"
SEEDS="${SEEDS:-42,41,43}"
ROUNDS="${ROUNDS:-15}"
PYTHON="${PYTHON:-python3}"

echo "=== [Step 0] Running Protocol & Invariant Unit Tests ==="
"$PYTHON" tests/test_checkpoint_selection.py
"$PYTHON" tests/verify_protocol.py

echo "=== [Step 1] Pure-CPU Cryptographic Micro-Benchmarks (N=10, 50, 100, 200) ==="
"$PYTHON" benchmarks/run_crypto_microbench.py

echo "=== [Step 1b] CPU reference protocol (Tables XI-XIII) ==="
CPU_ROOT="${SECPFL_EXP_ROOT:-./experiments}/cpu_reference"
mkdir -p "$CPU_ROOT"
CPU_OUT="$(mktemp -d "$CPU_ROOT/run.XXXXXXXX")"
echo "CPU results in $CPU_OUT"
"$PYTHON" cpu_reference/full_protocol_cpu.py > "$CPU_OUT/full_protocol.jsonl"
"$PYTHON" cpu_reference/verify_v31.py > "$CPU_OUT/cpu.json"
"$PYTHON" cpu_reference/matched_protocol.py > "$CPU_OUT/matched_protocol.json"
"$PYTHON" cpu_reference/training_check_cpu.py > "$CPU_OUT/training_check.jsonl"
"$PYTHON" cpu_reference/fixed_rank_cpu.py > "$CPU_OUT/fixed_rank.jsonl"

echo "=== [Step 2] End-to-End Wall-Clock Overhead Profiling ==="
"$PYTHON" benchmarks/run_wallclock_profile.py --models llama3b,mistral7b --gpu "${GPUS%%,*}"

echo "=== [Step 3] Component Ablation Matrix (6+1 Variants, 3 Seeds, Restrictive Prior) ==="
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch2_ablation --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch2_ablation_tau2 --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"

echo "=== [Step 4] Non-IID Robustness (alpha=0.3, 0.5, 0.7) & Dropout Verification (10%-30%) ==="
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch2_robustness --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"

echo "=== [Step 5] Main Full-Rank Tables & Heterogeneous Budget Tables (Llama-3.2-3B & Mistral-7B, 3 Seeds) ==="
# Centralized LoRA uses fixed 3/4 epoch schedules. Llama FedIT reuses Step 3.
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch1_centralized --gpus "$GPUS" --seeds "$SEEDS"
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch1_multiseed_gap --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch1_llama_secpfl_tau2 --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"
"$PYTHON" benchmarks/run_accuracy_suite.py --suite batch1_mistral_fullrank_ms --gpus "$GPUS" --seeds "$SEEDS" --rounds "$ROUNDS"

echo "=== [Step 6] Summarizing Multi-Seed Results ==="
"$PYTHON" benchmarks/summarize_results.py --root "${SECPFL_EXP_ROOT:-./experiments}/batch1_aligned"
"$PYTHON" benchmarks/summarize_results.py --root "${SECPFL_EXP_ROOT:-./experiments}/batch2_ablation"
"$PYTHON" benchmarks/summarize_results.py --root "${SECPFL_EXP_ROOT:-./experiments}/batch2_robustness"

echo "ALL SECPFL EXPERIMENTS COMPLETED."
