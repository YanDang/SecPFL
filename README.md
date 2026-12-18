# SecPFL: Efficient and Secure Client-Adaptive Federated Fine-Tuning

Official PyTorch implementation of **SecPFL**, an efficient, privacy-preserving, and client-adaptive federated fine-tuning framework for Large Language Models (LLMs), extending our preliminary ACM WWW 2026 work (*CA-PFL*).

---

## Overview

[Experimental results](#experimental-results) · [CSV files and metric definitions](results/README.md) · [Per-seed scores](results/seed_metrics.csv)

SecPFL lets each client choose low-rank updates under an upload budget. A support threshold determines which of those updates can enter a shared sum.

1. **Feature-driven warm-up** initializes the controller and Gamma prior from local hidden-state statistics and gradient sensitivity.
2. **Rank selection** combines the controller predictions with update magnitudes. A per-client cap limits the number of proposed ranks per layer.
3. **Support-aware aggregation** masks eligible LoRA slices and controller updates. The strict protocol keeps unsupported values local and leaves support indices visible.

The [LLM training simulator](src/secagg_protocol.py) drives the training suites. It averages warm-up states and evolving prior statistics in process. The [CPU reference implementation](cpu_reference/README.md) also protects those blocks and uses an independent channel for recovery shares. The [CPU results](results/README.md) cover that separate implementation.

---

## Repository Structure

```text
SecPFL/
├── README.md                              # Documentation & reproducibility guide
├── LICENSE                                # MIT License
├── requirements.txt                       # Verified Python dependencies
├── results/                              # Reported metrics, per-seed records and data guide
├── cpu_reference/                         # Full CPU protocol, recovery, digits and LLM checks
├── src/
│   ├── main.py                            # Unified FL trainer, 6-benchmark & PFL evaluator
│   ├── checkpoint_selection.py           # Minimum validation loss and run consistency checks
│   ├── capfl_integrated_model.py          # LoRA (q_proj, v_proj) + RFF/MLP controller wrapper
│   ├── capfl_variational.py               # Variational Bayesian LoRA + Smooth-L1 + Gamma KL
│   ├── capfl_rff_personalization.py       # RFF projection & layer-wise hidden-state extractor
│   ├── capfl_dynamic_sparsification.py    # Upload rank budget cap & error-feedback buffer
│   ├── capfl_client_training.py           # Local client training & variational warm-up
│   ├── capfl_server_aggregation.py        # Subgroup-normalized aggregation & SecAgg driver
│   ├── secagg_protocol.py                 # Training simulator with masking and dropout recovery
│   ├── baselines.py                       # FedIT, FFA-LoRA, FedEx-LoRA, LoRA-FAIR, FLoRA, HetLoRA, FlexLoRA
│   └── capfl_final_test.py                # Standardized 6-benchmark MCQ / BoolQ / WinoGrande evaluation
├── benchmarks/
│   ├── run_accuracy_suite.py              # Multi-GPU suite launcher for training experiments
│   ├── run_crypto_microbench.py           # Pure-CPU cryptographic micro-benchmarks (Exp 1-4, N=10..200)
│   ├── run_wallclock_profile.py           # CUDA-synchronized per-round wall-clock breakdown
│   └── summarize_results.py               # Multi-seed Mean +/- Std table aggregator
├── tests/
│   ├── test_checkpoint_selection.py       # Selection, stopping, saved-run and launcher tests
│   └── verify_protocol.py                 # Unit tests for Theorem 1/2, Shamir recovery, budget cap, CrossErr
└── scripts/
    ├── run_p04_matched_lr.py              # Eight-job completion queue
    └── reproduce_all.sh                   # Launcher for the bundled benchmark suites
```

---

## Installation

Tested with **Python 3.12**, **PyTorch 2.7 (CUDA 12.6)** on **NVIDIA GeForce RTX 3090 (24 GB)** and **Intel Xeon Gold 6258R (2.70 GHz)** CPU.

```bash
conda create -n secpfl python=3.12 -y
conda activate secpfl
pip install -r requirements.txt
```

### Model & Dataset Configuration

By default, `src/main.py` loads standard HuggingFace Hub identifiers:
- Models: `meta-llama/Llama-3.2-3B` (`--model llama3b`) and `mistralai/Mistral-7B-v0.3` (`--model mistral7b`)
- Datasets: `allenai/openbookqa` (`additional`), `tau/commonsense_qa`, `google/boolq`, `allenai/winogrande` (`winogrande_s`), and `allenai/ai2_arc` (`ARC-Easy`, `ARC-Challenge`)

For offline servers or local mirrors, set optional environment variables (or pass a local directory directly to `--model`):

```bash
export SECPFL_LLAMA_PATH=/path/to/Llama-3.2-3B
export SECPFL_MISTRAL_PATH=/path/to/Mistral-7B-v0.3
export SECPFL_DATA_ROOT=/path/to/local_datasets   # optional local HuggingFace cache
export SECPFL_EXP_ROOT=./experiments              # output directory
```

---

## Quick Verification (< 10 Seconds, CPU-Only)

Run the built-in unit test suite to verify Smooth-$L_1$ $C^1$ continuity, Gamma KL prior preservation, RFF $\sqrt{2/D}$ scaling, budget-aware rank capping, exact $\mathbb{Z}_{2^{32}}$ mask cancellation (0% / 20% / 30% dropout with Shamir recovery), zero-plaintext local rank retention, and baseline aggregation invariants:

```bash
python3 tests/test_checkpoint_selection.py
python3 tests/verify_protocol.py
```

---

## Running the benchmark suites

The main federated experiments use five of ten clients per round, LoRA rank 32 on the query and value projections, AdamW, one local epoch and up to 15 rounds. Semantic partitions use a Dirichlet concentration of 0.5 by default. The training sets contain 9,741 CommonsenseQA and 4,957 OpenBookQA examples.

### Checkpoint selection

For every new centralized and federated run, the trainer saves the first checkpoint attaining the lowest validation loss. It computes the mean cross-entropy over supervised tokens in the joint CSQA and OBQA validation set. Answer-token accuracy is logged separately. The launchers use a common patience of 10 rounds for every method and seed. A run can end sooner if it reaches its configured round limit.

Use a fresh output directory for new runs. The launcher checks the recorded selection rule and best round before reusing results. To re-evaluate a saved run, pass its training arguments and save directory with `--eval_only`. The evaluator checks the round history and reads the matching prior for personalized variational models. It writes `reeval_trace.json` and `reeval_results.json` alongside the original results.

Launch the journal suites on Linux with `GPUS=0,1 bash scripts/reproduce_all.sh`. Set `SECPFL_EXP_ROOT` to a fresh directory if you have results from older sweeps. The optional FP32 LLM check is a separate command in the [CPU guide](cpu_reference/README.md).

### 1. CPU reference protocol and training simulator

The [CPU guide](cpu_reference/README.md) links each driver to its archived records for Tables XI–XIII, the paired comparison and the two-round FP32 check. The following command runs the training simulator's topology, overlap and dropout microbenchmarks.

```bash
python3 benchmarks/run_crypto_microbench.py
```
Outputs JSON and Markdown reports to `./experiments/crypto_microbench/`.

### 2. Local processing profile and modeled link times

```bash
python3 benchmarks/run_wallclock_profile.py --models llama3b,mistral7b --gpu 0
```
The server profile uses [round_audit.latency](cpu_reference/round_audit.py) to convert MiB to megabits with a factor of 8.388608. The reports under `./experiments/wallclock_profile/` show FedIT, full download (37.29 MiB for Llama and 54.54 MiB for Mistral) and a symmetric estimate at 10, 50 and 100 Mbps. [Table X(b)](results/client_latency.csv) uses the [archived local times](results/local_time.csv). Fresh profiling measures local work on the current machine.

### 3. Main training examples (allocated rank 32)

```bash
# Single-run examples:
# Llama-3.2-3B SecPFL (tau=3)
python3 src/main.py --method secpfl --model llama3b --gpu 0 --seed 42 \
  --rounds 15 --dirichlet_alpha 0.5 --base_ratio 0.3125 --lr 5.0e-5 --alpha_f 0.001 --tau 3

# Llama-3.2-3B SecPFL (tau=2)
python3 src/main.py --method secpfl --model llama3b --gpu 0 --seed 42 \
  --rounds 15 --dirichlet_alpha 0.5 --base_ratio 0.3125 --lr 5.0e-5 --alpha_f 0.001 --tau 2

# Mistral-7B SecPFL (tau=3)
python3 src/main.py --method secpfl --model mistral7b --gpu 0 --seed 42 \
  --rounds 15 --dirichlet_alpha 0.5 --base_ratio 0.4375 --lr 1.0e-5 --alpha_f 0.005 --select_by val_loss --tau 3

# Multi-seed suites for the main and budget comparisons
python3 benchmarks/run_accuracy_suite.py --suite batch1_multiseed_gap --gpus 0,1 --seeds 42,41,43 --rounds 15
python3 benchmarks/run_accuracy_suite.py --suite batch1_llama_secpfl_tau2 --gpus 0 --seeds 42,41,43 --rounds 15
python3 benchmarks/run_accuracy_suite.py --suite batch1_mistral_fullrank_ms --gpus 0,1 --seeds 42,41,43 --rounds 15
```

The Llama FLoRA (rank 32), FFA-LoRA, FedEx-LoRA and LoRA-FAIR runs use `5e-5`. For Table IV, Llama FedIT reuses `ablation_base` from `batch2_ablation` at the same rate. The historical `batch1_llama_table3lr` sweep is excluded. The [completion queue](scripts/run_p04_matched_lr.py) contains only the eight jobs that were outstanding at that point. The suites above and below cover all selected seeds.

#### Centralized LoRA

```bash
# Run all four centralized references
python3 benchmarks/run_accuracy_suite.py --suite batch1_centralized --gpus 0,1 --seeds 41,42,43

# Equivalent individual commands
for seed in 41 42 43; do
  python3 src/main.py --method centralized --model llama3b --gpu 0 --seed "$seed" \
    --lr 5e-5 --rounds 3 --select_by val_loss --no_client_eval \
    --save_dir "${SECPFL_EXP_ROOT:-./experiments}/batch1_aligned/llama3b_centralized_s$seed"
done
python3 src/main.py --method centralized --model mistral7b --gpu 0 --seed 42 \
  --lr 7.5e-6 --rounds 4 --select_by val_loss --no_client_eval \
  --save_dir "${SECPFL_EXP_ROOT:-./experiments}/batch1_aligned/mistral7b_centralized_v2_s42"
```

The Mistral reference is included when seed 42 is requested. The centralized run uses four epochs and the same checkpoint rule as the federated runs. To explore a different learning rate, change `--lr` and use another `--save_dir`.

### 4. Tiered upload budgets ($r_{\max}^{(k)} \in \{4, 8, 16, 32\}$)

```bash
# SecPFL-Budget vs. HetLoRA, FlexLoRA, and FLoRA (NeurIPS 2024)
python3 src/main.py --method secpfl --model llama3b --gpu 0 --seed 42 \
  --rounds 15 --dirichlet_alpha 0.5 --r_max_tiers 4,8,16,32 --base_ratio 0.3125 --lr 5.0e-5 --alpha_f 0.001
```
(Included automatically in `--suite batch1_multiseed_gap` across both Llama-3.2-3B and Mistral-7B.)

### 5. Component Ablation Matrix (6+1 Variants under Restrictive Prior $\alpha_g=0.01, \beta_g=100$)

```bash
python3 benchmarks/run_accuracy_suite.py --suite batch2_ablation --gpus 0,1 --seeds 42,41,43 --rounds 15
python3 benchmarks/run_accuracy_suite.py --suite batch2_ablation_tau2 --gpus 0 --seeds 42,41,43 --rounds 15
```

### 6. Extreme Non-IID Robustness ($\alpha \in \{0.3, 0.5, 0.7\}$) & Mid-Round Dropout Accuracy ($10\%, 20\%, 30\%$)

```bash
python3 benchmarks/run_accuracy_suite.py --suite batch2_robustness --gpus 0,1 --seeds 42,41,43 --rounds 15
```

The semantic partition study uses three seeds. The dropout stress test uses seed 42 when requested, regardless of list order with all ten clients selected before exclusions.

### 7. Summarize local runs

```bash
python3 benchmarks/summarize_results.py --root ./experiments/batch1_aligned
python3 benchmarks/summarize_results.py --root ./experiments/batch2_ablation
python3 benchmarks/summarize_results.py --root ./experiments/batch2_robustness
```

---

## Archived experimental results

The [data directory](results/README.md) covers Tables IV–XIII. These tables predate the common loss-selection rule. For the original training commands, see commit `aecd749`. The [per-seed records](results/seed_metrics.csv) retain their original checkpoint fields and scores. The training values below are means for seeds 41, 42 and 43. The ± term is the sample standard deviation. Centralized Mistral is a single reference run with seed 42. Client scores measure answer-token accuracy after adaptation. All methods share the CSQA validation questions for selection and reporting.

### Main comparisons (Tables IV and V)

| Backbone | Method | Up (MiB) | Down (MiB) | Six-task mean (%) | Client mean (%) | Worst client (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-3B | Centralized LoRA | — | — | 78.99 ± 0.34 | — | — |
| Llama-3.2-3B | FLoRA | 35.00 | 175.00 | 78.38 ± 0.36 | 82.06 | 75.15 |
| Llama-3.2-3B | FedIT | 35.00 | 35.00 | 79.03 ± 0.51 | 83.08 | 76.83 |
| Llama-3.2-3B | FFA-LoRA | 14.00 | 14.00 | 78.05 ± 0.08 | 81.73 | 74.81 |
| Llama-3.2-3B | FedEx-LoRA | 35.00 | 35.00 | 78.99 ± 0.36 | 83.35 | 76.30 |
| Llama-3.2-3B | LoRA-FAIR | 35.00 | 35.00 | 79.12 ± 0.40 | 82.98 | 76.59 |
| Llama-3.2-3B | CA-PFL | 11.79 | 11.79 | 78.83 ± 0.23 | 82.71 | 74.82 |
| Llama-3.2-3B | SecPFL (τ = 2) | 11.23 | 11.23 | 78.60 ± 0.27 | 83.07 | 75.49 |
| Llama-3.2-3B | SecPFL (τ = 3) | 7.97 | 7.97 | 78.35 ± 0.33 | 82.64 | 75.29 |
| Mistral-7B | Centralized LoRA | — | — | 84.45 | — | — |
| Mistral-7B | FLoRA | 52.00 | 260.00 | 83.54 ± 0.20 | 85.20 | 78.92 |
| Mistral-7B | FedIT | 52.00 | 52.00 | 83.54 ± 0.16 | 85.33 | 79.20 |
| Mistral-7B | FFA-LoRA | 20.00 | 20.00 | 83.52 ± 0.10 | 84.97 | 78.74 |
| Mistral-7B | FedEx-LoRA | 52.00 | 52.00 | 83.64 ± 0.12 | 85.35 | 79.29 |
| Mistral-7B | LoRA-FAIR | 52.00 | 52.00 | 83.55 ± 0.12 | 85.31 | 79.06 |
| Mistral-7B | CA-PFL | 17.66 | 17.66 | 83.81 ± 0.65 | 85.95 | 79.87 |
| Mistral-7B | SecPFL (τ = 3) | 17.86 | 17.86 | 84.36 ± 0.28 | 86.53 | 81.10 |

At τ = 3, SecPFL reduces modeled upload relative to FedIT by **77.2% on Llama** and **65.7% on Mistral**. The six-task means change by −0.68 and +0.82 percentage points, respectively. The archived Mistral comparison used different selection criteria. Its accuracy difference cannot be attributed to the method alone.

Up and down are modeled MiB per selected client. The training simulator assumes symmetric traffic for CA-PFL and SecPFL. The latency study below gives the cost of downloading the full state. See [per-task scores and client statistics](results/performance.csv) and [factor aggregation discrepancies](results/factor_error.csv).

### Tiered rank budgets (Table VI)

The ten clients receive caps of 4, 8, 16, 32, 4, 8, 16, 32, 4 and 8. SecPFL caps uploads. The comparison methods also constrain training ranks.

| Backbone | Method | Up (MiB) | Down (MiB) | Six-task mean (%) | Client mean (%) | Worst client (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-3B | FLoRA | 14.10 | 70.49 | 77.52 ± 0.12 | 80.86 | 72.73 |
| Llama-3.2-3B | HetLoRA | 13.90 | 13.90 | 77.39 ± 0.57 | 81.68 | 74.47 |
| Llama-3.2-3B | FlexLoRA | 14.10 | 14.10 | 78.08 ± 0.26 | 82.05 | 75.65 |
| Llama-3.2-3B | SecPFL (τ = 3) | 5.95 | 5.95 | 78.48 ± 0.52 | 82.76 | 76.55 |
| Mistral-7B | FLoRA | 20.60 | 102.99 | 82.52 ± 0.42 | 84.22 | 78.31 |
| Mistral-7B | HetLoRA | 20.60 | 20.60 | 83.10 ± 0.97 | 84.85 | 79.58 |
| Mistral-7B | FlexLoRA | 20.96 | 20.96 | 83.05 ± 0.31 | 85.42 | 80.27 |
| Mistral-7B | SecPFL (τ = 3) | 8.49 | 8.49 | 83.25 ± 0.14 | 85.46 | 80.06 |

These are exploratory results. The training simulator used a common candidate set for empty supports in 9 of 86 budget rounds. The strict protocol skips empty supports. No fallback occurred in the [135 main SecPFL rounds](results/support.csv).

### Llama component and heterogeneity studies (Tables VIII and IX)

The [seven ablation configurations](results/ablation.csv) include dense, sparse, warm-up and masked variants. With the restrictive prior, adding warm-up to the plaintext controller changes the six-task mean from 76.22% to 78.60% and the worst-client score from 68.59% to 77.09%. The [semantic heterogeneity results](results/semantic_heterogeneity.csv) cover three Dirichlet concentrations.

### Modeled steady-state time (Table X)

Each entry is the per-client speedup relative to FedIT. Values above 1 indicate shorter predicted time. These estimates combine [local processing](results/local_time.csv) and [communication time](results/client_latency.csv) at equal uplink and downlink rates.

| Backbone | SecPFL (τ = 3) | Up (MiB) | Down (MiB) | 10 Mbps | 50 Mbps | 100 Mbps |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Llama-3.2-3B | Full download | 7.97 | 37.29 | 1.17× | 0.90× | 0.84× |
| Llama-3.2-3B | Symmetric estimate | 7.97 | 7.97 | 1.76× | 1.02× | 0.90× |
| Mistral-7B | Full download | 17.86 | 54.54 | 1.09× | 0.90× | 0.87× |
| Mistral-7B | Symmetric estimate | 17.86 | 17.86 | 1.39× | 0.97× | 0.90× |

### CPU reference checks (Tables XI–XIII)

The [model-sized simulation](results/cpu_aggregation.csv) uses synthetic adapter-shaped inputs for five clients. At zero dropouts, sparse aggregation takes 2.722 ± 0.073 s for Llama and 5.042 ± 0.073 s for Mistral. The times cover all clients, the relay and the integer check on one CPU thread. They exclude network transfer and model training.

All [40 recovery trials](results/cpu_recovery.csv) recovered the integer sums exactly. The [digits training controls](results/cpu_training.csv) include seed-level counts for 360 held-out examples. Separate short tests with real Llama and Mistral checkpoints verified the warm-up and two rounds per model, with integer checks enabled. The [archived log](results/cpu_reference/llm_smoke.jsonl) records the four training rounds. See the [CPU guide](cpu_reference/README.md) for warm-up logging and source details.
