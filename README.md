# SecPFL: Efficient and Secure Client-Adaptive Federated Fine-Tuning

Official PyTorch implementation of **SecPFL**, an efficient, privacy-preserving, and client-adaptive federated fine-tuning framework for Large Language Models (LLMs), extending our preliminary ACM WWW 2026 work (*CA-PFL*).

---

## Overview

SecPFL jointly addresses **statistical heterogeneity**, **system hardware heterogeneity**, **communication bottlenecks**, and **gradient-leakage privacy threats** in federated LLM fine-tuning through three tightly integrated mechanisms:

1. **Feature-Driven Variational Warm-up (`src/capfl_rff_personalization.py`, `src/capfl_client_training.py`)**: Maps per-layer local hidden-state statistics via Random Fourier Features (RFF) and a compact Strategy MLP into adaptive initial Gamma priors $(\alpha_{l,i}^{\text{init}}, \beta_{l,i}^{\text{init}})$, preventing cold-start representation collapse under extreme Non-IID heterogeneity.
2. **Budget-Aware Variational Bayesian LoRA Estimation (`src/capfl_variational.py`, `src/capfl_dynamic_sparsification.py`)**: Dynamically prunes layer-wise LoRA ranks via a differentiable Smooth-$L_1$ + closed-form Gamma KL objective while strictly enforcing heterogeneous per-client hardware rank caps $\tilde{r}_{k,l} = \min(r_{\text{stat}}(\boldsymbol{\kappa}_{k,l}), r_{\max}^{(k)})$ with local residual `ErrorCompensationBuffer`.
3. **Zero-Plaintext Sparsity-Aware Secure Aggregation (`src/secagg_protocol.py`)**:
   - Retains client-unique / under-shared ranks ($\mathcal{I}_k^{\text{loc}} = \mathcal{I}_k \setminus \mathcal{I}_{\ge \tau}$) strictly on-device (**zero upload**);
   - Symmetrically encrypts both LoRA factors ($\Delta A_k[n,:], \Delta B_k[:,n]$) for threshold-shared ranks ($n \in \mathcal{I}_{\ge \tau}$, $\tau \ge t + d_{\max} + 2$) **and** controller deltas ($\Delta\omega_k, \Delta\phi_k$) in $\mathbb{Z}_{2^{32}}$ using real **SECP256R1 ECDH + HKDF-SHA256 + AES-256-CTR/ChaCha20 PRG**;
   - Uses per-round ephemeral $k_{\text{deg}}$-regular Harary graphs ($k_{\text{deg}} = \min(|S_{t,n}|-1, 2\lceil\log_2 |S_{t,n}|\rceil + t + d_{\max})$) relayed over a physical star topology (no P2P links) with $(t_{\text{rec}}, k_{\text{deg}})$-Shamir Secret Sharing over $\mathbb{F}_{2^{127}-1}$ for mid-round dropout recovery.

---

## Repository Structure

```text
SecPFL/
├── README.md                              # Documentation & reproducibility guide
├── LICENSE                                # MIT License
├── requirements.txt                       # Verified Python dependencies
├── src/
│   ├── main.py                            # Unified FL trainer, 6-benchmark & PFL evaluator
│   ├── capfl_integrated_model.py          # LoRA (q_proj, v_proj) + RFF/MLP controller wrapper
│   ├── capfl_variational.py               # Variational Bayesian LoRA + Smooth-L1 + Gamma KL
│   ├── capfl_rff_personalization.py       # RFF projection & layer-wise hidden-state extractor
│   ├── capfl_dynamic_sparsification.py    # Hardware rank budget cap & error-feedback buffer
│   ├── capfl_client_training.py           # Local client training & variational warm-up
│   ├── capfl_server_aggregation.py        # Subgroup-normalized aggregation & SecAgg driver
│   ├── secagg_protocol.py                 # Production Z_{2^32} SecAgg + Harary + Shamir SSS
│   ├── baselines.py                       # FedIT, FFA-LoRA, FedEx-LoRA, LoRA-FAIR, FLoRA, HetLoRA, FlexLoRA
│   └── capfl_final_test.py                # Standardized 6-benchmark MCQ / BoolQ / WinoGrande evaluation
├── benchmarks/
│   ├── run_accuracy_suite.py              # Multi-GPU suite launcher for all paper tables
│   ├── run_crypto_microbench.py           # Pure-CPU cryptographic micro-benchmarks (Exp 1-4, N=10..200)
│   ├── run_wallclock_profile.py           # CUDA-synchronized per-round wall-clock breakdown
│   └── summarize_results.py               # Multi-seed Mean +/- Std table aggregator
├── tests/
│   └── verify_protocol.py                 # Unit tests for Theorem 1/2, Shamir recovery, budget cap, CrossErr
└── scripts/
    └── reproduce_all.sh                   # End-to-end reproduction script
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
python3 tests/verify_protocol.py
```

---

## Reproducing Paper Experiments

All main experiments use **$N = 10$ clients**, **`Client Fraction = 0.5`** (5 active clients/round), **LoRA rank $r = 32$** on `["q_proj", "v_proj"]`, **`AdamW`**, **15 communication rounds**, **semantic-topic clustering Dirichlet Non-IID partitioning** ($\alpha = 0.5$ default; $\alpha \in \{0.3, 0.5, 0.7\}$ for robustness), and **3 independent random seeds (`42, 41, 43`)**.

### 1. Pure-CPU Cryptographic Micro-Benchmarks (Topology vs. Sparsity Decoupling, $N \in \{10, 50, 100, 200\}$, Overlap Sweep, Dropout Recovery)

```bash
python3 benchmarks/run_crypto_microbench.py
```
Outputs JSON and Markdown reports to `./experiments/crypto_microbench/`.

### 2. End-to-End Per-Round Wall-Clock Overhead Breakdown (4G 10 Mbps / WiFi 50 Mbps / 5G 100 Mbps)

```bash
python3 benchmarks/run_wallclock_profile.py --models llama3b,mistral7b --gpu 0
```
Outputs breakdown reports to `./experiments/wallclock_profile/`.

### 3. Main Full-Rank Benchmarks (Llama-3.2-3B & Mistral-7B, 3 Seeds)

```bash
# Single-run examples:
# Llama-3.2-3B SecPFL (tau=3, collusion-tolerant, ~7.97 MB/round)
python3 src/main.py --method secpfl --model llama3b --gpu 0 --seed 42 \
  --rounds 15 --dirichlet_alpha 0.5 --base_ratio 0.3125 --lr 5.0e-5 --alpha_f 0.001 --tau 3

# Llama-3.2-3B SecPFL (tau=2, semi-honest server, ~11.23 MB/round)
python3 src/main.py --method secpfl --model llama3b --gpu 0 --seed 42 \
  --rounds 15 --dirichlet_alpha 0.5 --base_ratio 0.3125 --lr 5.0e-5 --alpha_f 0.001 --tau 2

# Mistral-7B SecPFL (tau=3, ~17.86 MB/round)
python3 src/main.py --method secpfl --model mistral7b --gpu 0 --seed 42 \
  --rounds 15 --dirichlet_alpha 0.5 --base_ratio 0.4375 --lr 1.0e-5 --alpha_f 0.005 --select_by val_acc --tau 3

# Full multi-seed suites (auto-skips completed runs):
python3 benchmarks/run_accuracy_suite.py --suite batch1_multiseed_gap --gpus 0,1 --seeds 42,41,43 --rounds 15
python3 benchmarks/run_accuracy_suite.py --suite batch1_llama_secpfl_tau2 --gpus 0 --seeds 42,41,43 --rounds 15
python3 benchmarks/run_accuracy_suite.py --suite batch1_mistral_fullrank_ms --gpus 0,1 --seeds 42,41,43 --rounds 15
```

### 4. System Heterogeneity / Tiered Rank Budgets ($r_{\max}^{(k)} \in \{4, 8, 16, 32\}$)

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

### 7. Summarize Multi-Seed Tables

```bash
python3 benchmarks/summarize_results.py --root ./experiments/batch1_aligned
python3 benchmarks/summarize_results.py --root ./experiments/batch2_ablation
python3 benchmarks/summarize_results.py --root ./experiments/batch2_robustness
```

---

## Reference Experimental Results (3-Seed Mean ± Std)

### Full-Rank Main Tables ($r = 32$, Semantic Dirichlet $\alpha = 0.5$, Default Prior $\alpha_g = 1, \beta_g = 1$)

| Backbone | Method | Comm. (MB) $\downarrow$ | 6-Bench Avg (%) $\uparrow$ | PFL Mean (%) $\uparrow$ | Worst-Client (%) $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Llama-3.2-3B** | Centralized LoRA (upper bound) | — | `79.01` | — | — |
| | CA-PFL (plaintext) | `11.79` | `78.83 ± 0.23` | `82.71` | `74.82` |
| | **SecPFL ($\tau = 2$, semi-honest)** | **`11.23`** (`-67.9%`) | **`78.60 ± 0.27`** | **`83.07`** | **`75.49`** |
| | **SecPFL ($\tau = 3$, collusion-tol.)** | **`7.97`** (`-77.2%`) | **`78.35 ± 0.33`** | `82.64` | `75.29` |
| | FedEx-LoRA / FedIT / LoRA-FAIR | `35.00` | `78.06 / 78.01 / 77.97` | `82.01–82.30` | `75.21–75.55` |
| | FLoRA ($r=32$) / FFA-LoRA | `35.00 / 14.00` | `77.37 / 77.34` | `80.67 / 80.32` | `72.85 / 73.19` |
| **Mistral-7B** | Centralized LoRA (upper bound) | — | `84.45` | — | — |
| | **SecPFL ($\tau = 3$, collusion-tol.)** | **`17.86`** (`-65.6%`) | **`84.36 ± 0.28`** | **`86.53`** | **`81.10`** |
| | CA-PFL (plaintext) | `17.66` | `83.81 ± 0.65` | `85.95` | `79.87` |
| | FedEx-LoRA / LoRA-FAIR / FedIT / FLoRA | `52.00` | `83.64 / 83.55 / 83.54 / 83.54` | `85.20–85.35` | `78.92–79.29` |
| | FFA-LoRA | `20.00` | `83.52 ± 0.10` | `84.97` | `78.74` |

### Heterogeneous Hardware Rank Budgets ($r_{\max}^{(k)} \in \{4, 8, 16, 32\}$, 3 Seeds)

| Backbone | Method | Comm. (MB) $\downarrow$ | 6-Bench Avg (%) $\uparrow$ | PFL Mean (%) $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: |
| **Llama-3.2-3B** | **SecPFL-Budget** | **`5.95`** (`-57.8%`) | **`78.48 ± 0.52`** | **`82.76`** |
| | FlexLoRA / FLoRA / HetLoRA | `13.90–14.10` | `78.08 / 77.52 / 77.39` | `80.86–82.05` |
| **Mistral-7B** | **SecPFL-Budget** | **`8.49`** (`-58.8%`) | **`83.25 ± 0.14`** | **`85.46`** |
| | HetLoRA / FlexLoRA / FLoRA | `20.60–20.96` | `83.10 / 83.05 / 82.52` | `84.22–85.42` |

### Pure-CPU Cryptographic Scalability (Llama-3.2-3B, Intel Xeon Gold 6258R, Real ECDH + AES-CTR + Shamir SSS)

| Clients $N$ | Harary Degree $k_{\text{deg}}$ | Complete-Graph Dense ($O(N)$) | **SecPFL ($r=8/32 + \text{ctrl}$, $O(\log N)$)** | Speedup | Max Recon. Error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `10` ($t=1$) | `9` | `822.79 ms` | **`196.96 ms`** (`0.20 s`) | **`4.18×`** | `3.8e-6` |
| `50` ($t=2$) | `14` | `6,948.92 ms` | **`273.57 ms`** (`0.27 s`) | **`25.40×`** | `3.8e-6` |
| `100` ($t=2$) | `16` | `9,795.29 ms` | **`313.32 ms`** (`0.31 s`) | **`31.26×`** | `3.8e-6` |
| `200` ($t=2$) | `18` | `18,558.29 ms` | **`365.42 ms`** (`0.37 s`) | **`50.79×`** | `3.8e-6` |

---

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{cai2026secpfl,
  title   = {SecPFL: Efficient and Secure Client-Adaptive Federated Fine-Tuning},
  author  = {Cai, Hui and Zhang, Haojie and Sheng, Biyun and Zhou, Jian and Ye, Mang and Zhu, Yanmin and Xiao, Fu},
  journal = {IEEE/ACM Transactions on Networking (Under Revision)},
  year    = {2026}
}
```
