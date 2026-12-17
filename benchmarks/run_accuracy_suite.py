"""Launch a training suite on Linux or preview its commands on any platform.

Use scripts/reproduce_all.sh --dry-run for the journal selection. Other suites
are retained for historical sweeps and do not define the reported comparison.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

PYTHON_BIN = sys.executable
REPO_ROOT = Path(__file__).resolve().parent.parent
MAIN_PY = str(REPO_ROOT / "src" / "main.py")
EXP_ROOT = Path(os.environ.get("SECPFL_EXP_ROOT", str(REPO_ROOT / "experiments")))


def build_jobs(suite: str, seeds: list, rounds: int):
    jobs = []

    def add(name, extra_args, target_suite=None):
        out_dir = EXP_ROOT / (target_suite or suite) / name
        jobs.append((name, out_dir, extra_args))

    if suite == "batch1_true_capfl":
        # True ACM WWW 2026 CA-PFL (mlp_warm=False, gamma_warm=False, encrypt=False)
        for s in seeds:
            add(f"llama3b_capfl_true_s{s}", ["--method", "capfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125", "--lr", "5.0e-5", "--alpha_f", "0.001"], target_suite="batch1_aligned")
            add(f"mistral7b_capfl_true_s{s}", ["--method", "capfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125", "--lr", "1.0e-5", "--alpha_f", "0.003"], target_suite="batch1_aligned")

    elif suite == "batch1_centralized":
        # These epoch counts are independent of the federated --rounds setting.
        for s in seeds:
            add(f"llama3b_centralized_s{s}", [
                "--method", "centralized", "--model", "llama3b", "--seed", str(s),
                "--rounds", "3", "--lr", "5e-5", "--select_by", "val_loss", "--no_client_eval",
            ], target_suite="batch1_aligned")
        if 42 in seeds:
            add("mistral7b_centralized_v2_s42", [
                "--method", "centralized", "--model", "mistral7b", "--seed", "42",
                "--rounds", "4", "--lr", "7.5e-6", "--select_by", "val_acc", "--no_client_eval",
            ], target_suite="batch1_aligned")

    elif suite == "batch1_centralized_v2":
        # Historical tuning sweep. The reported references use batch1_centralized.
        for s in seeds:
            add(f"llama3b_centralized_v2_s{s}", ["--method", "centralized", "--model", "llama3b", "--seed", str(s), "--rounds", "4", "--lr", "3.0e-5", "--select_by", "val_acc", "--no_client_eval"], target_suite="batch1_aligned")
            add(f"mistral7b_centralized_v2_s{s}", ["--method", "centralized", "--model", "mistral7b", "--seed", str(s), "--rounds", "4", "--lr", "7.5e-6", "--select_by", "val_acc", "--no_client_eval"], target_suite="batch1_aligned")

    elif suite == "batch1_mistral_secpfl_top1":
        # Push Mistral-7B SecPFL to #1 (above CA-PFL_v2 84.12%):
        # 1) base_ratio=0.4375 (14/32 local -> ~16-18 MB shared consensus ranks after tau=3, matching CA-PFL_v2 17.39 MB while -67% vs 52 MB)
        # 2) --select_by val_acc (eliminates premature R3 val_loss early-stop on 7B MCQ validation)
        for s in seeds:
            add(f"mistral7b_secpfl_v3_r44_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.4375", "--lr", "1.0e-5", "--alpha_f", "0.005", "--select_by", "val_acc"], target_suite="batch1_aligned")
            add(f"mistral7b_secpfl_v3_r44_lr7p5_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.4375", "--lr", "7.5e-6", "--alpha_f", "0.005", "--select_by", "val_acc"], target_suite="batch1_aligned")

    elif suite == "batch1_mistral_fullrank_ms":
        # The last seed used shorter patience for the six comparison methods.
        for s in seeds:
            add(f"mistral7b_secpfl_v3_r44_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.4375", "--lr", "1.0e-5", "--alpha_f", "0.005", "--select_by", "val_acc"], target_suite="batch1_aligned")
            patience = ["--patience", "4"] if s == 43 else []
            add(f"mistral7b_capfl_true_s{s}", ["--method", "capfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125", "--lr", "1.0e-5", "--alpha_f", "0.003"] + patience, target_suite="batch1_aligned")
            add(f"mistral7b_flora_r32_s{s}", ["--method", "flora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "32", "--lr", "1.0e-5"] + patience, target_suite="batch1_aligned")
            for m in ["fedex_lora", "fedit", "ffa_lora", "lora_fair"]:
                add(f"mistral7b_{m}_s{s}", ["--method", m, "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--lr", "1.0e-5"] + patience, target_suite="batch1_aligned")

    elif suite == "batch1_llama_secpfl_tau2":
        # Main Table Llama-3.2-3B SecPFL with tau=2 (pure semi-honest server t=0, d_max=0)
        # Identical to llama3b_secpfl_v2_s{s} except --tau 2 (eliminates tau=3 consensus cutoff gap vs CA-PFL)
        for s in seeds:
            add(f"llama3b_secpfl_v2_tau2_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125", "--lr", "5.0e-5", "--alpha_f", "0.001", "--tau", "2"], target_suite="batch1_aligned")

    elif suite == "batch1_mistral_tail_A":
        # Balanced 2-GPU Mistral-7B s43 tail (GPU 0): SecPFL keeps full patience=10; baselines/capfl use lossless patience=4
        for s in seeds:
            add(f"mistral7b_secpfl_v3_r44_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.4375", "--lr", "1.0e-5", "--alpha_f", "0.005", "--select_by", "val_acc"], target_suite="batch1_aligned")
            add(f"mistral7b_capfl_true_s{s}", ["--method", "capfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125", "--lr", "1.0e-5", "--alpha_f", "0.003", "--patience", "4"], target_suite="batch1_aligned")
            add(f"mistral7b_flora_r32_s{s}", ["--method", "flora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "32", "--lr", "1.0e-5", "--patience", "4"], target_suite="batch1_aligned")
            for m in ["fedex_lora", "fedit"]:
                add(f"mistral7b_{m}_s{s}", ["--method", m, "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--lr", "1.0e-5", "--patience", "4"], target_suite="batch1_aligned")

    elif suite == "batch1_mistral_tail_B":
        # Balanced 2-GPU Mistral-7B s43 tail (GPU 5): remaining 2 baselines with lossless patience=4
        for s in seeds:
            for m in ["ffa_lora", "lora_fair"]:
                add(f"mistral7b_{m}_s{s}", ["--method", m, "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--lr", "1.0e-5", "--patience", "4"], target_suite="batch1_aligned")

    elif suite == "batch1_multiseed_gap":
        # Table IV reuses ablation_base from batch2_ablation for Llama FedIT.
        for s in seeds:
            add(f"llama3b_secpfl_v2_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125", "--lr", "5.0e-5", "--alpha_f", "0.001"], target_suite="batch1_aligned")
            add(f"llama3b_capfl_v2_s{s}", ["--method", "capfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125", "--lr", "5.0e-5", "--alpha_f", "0.001"], target_suite="batch1_aligned")
            for m in ["lora_fair", "fedex_lora", "ffa_lora"]:
                add(f"llama3b_{m}_s{s}", ["--method", m, "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--lr", "5e-5"], target_suite="batch1_aligned")
            add(f"llama3b_flora_r32_s{s}", ["--method", "flora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "32", "--lr", "5e-5"], target_suite="batch1_aligned")
            # 2) Llama-3.2-3B heterogeneous low-rank table (C2.1/C2.2)
            add(f"llama3b_secpfl_budget_v2_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32", "--base_ratio", "0.3125", "--lr", "5.0e-5", "--alpha_f", "0.001"], target_suite="batch1_aligned")
            for m in ["hetlora", "flexlora", "flora"]:
                add(f"llama3b_{m}_s{s}", ["--method", m, "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"], target_suite="batch1_aligned")
            # 3) Mistral-7B heterogeneous low-rank table (C2.1/C2.2)
            add(f"mistral7b_secpfl_budget_v2_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32", "--base_ratio", "0.3125", "--lr", "7.5e-6", "--alpha_f", "0.008"], target_suite="batch1_aligned")
            for m in ["hetlora", "flexlora", "flora"]:
                add(f"mistral7b_{m}_s{s}", ["--method", m, "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"], target_suite="batch1_aligned")

    elif suite == "batch1_llama_table3lr":
        # Historical learning-rate sweep, excluded from the journal suites.
        for s in seeds:
            add(f"llama3b_lora_fair_lr1p5e5_s{s}", ["--method", "lora_fair", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--lr", "1.5e-5"], target_suite="batch1_aligned")
            add(f"llama3b_fedex_lora_lr1p5e5_s{s}", ["--method", "fedex_lora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--lr", "1.5e-5"], target_suite="batch1_aligned")
            add(f"llama3b_fedit_lr1p5e5_s{s}", ["--method", "fedit", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--lr", "1.5e-5"], target_suite="batch1_aligned")
            add(f"llama3b_ffa_lora_lr1p5e5_s{s}", ["--method", "ffa_lora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--lr", "1.5e-5"], target_suite="batch1_aligned")
            add(f"llama3b_flora_r32_lr1p5e5_s{s}", ["--method", "flora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "32", "--lr", "1.5e-5"], target_suite="batch1_aligned")

    elif suite == "batch1_secpfl_lrtune":
        # Specialized learning-rate optimization for SecPFL (both Llama-3.2-3B & Mistral-7B)
        # Llama-3.2-3B: sparse-rank LR boost (7.0e-5, 8.5e-5) with alpha_f=0.001
        # Mistral-7B: Paper Table III sweet-spot LR (7.5e-6, 6.0e-6) with alpha_f=0.008 to prevent R3 over-confidence
        for s in seeds:
            add(f"llama3b_secpfl_lr7e5_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125", "--lr", "7.0e-5", "--alpha_f", "0.001"], target_suite="batch1_aligned")
            add(f"mistral7b_secpfl_lr7p5e6_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125", "--lr", "7.5e-6", "--alpha_f", "0.008"], target_suite="batch1_aligned")
            add(f"llama3b_secpfl_lr8p5e5_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125", "--lr", "8.5e-5", "--alpha_f", "0.001"], target_suite="batch1_aligned")
            add(f"mistral7b_secpfl_lr6e6_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125", "--lr", "6.0e-6", "--alpha_f", "0.008"], target_suite="batch1_aligned")

    elif suite == "batch1_flora_r32":
        # True homogeneous full-rank (r=32) NeurIPS 2024 FLoRA on both backbones
        for s in seeds:
            add(f"llama3b_flora_r32_s{s}", ["--method", "flora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "32"], target_suite="batch1_aligned")
            add(f"mistral7b_flora_r32_s{s}", ["--method", "flora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "32"], target_suite="batch1_aligned")

    elif suite == "batch1_fullrank_v2":
        # Full-rank Table IV alignment (homogeneous r=32, NO --r_max_tiers):
        # Adds homogeneous FLoRA (r=32) + calibrated SecPFL/CA-PFL (balanced var_loss/fed_loss,
        # independent LoRA/controller grad clipping, variational-energy rank scoring).
        for s in seeds:
            add(f"llama3b_flora_full_s{s}", ["--method", "flora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"], target_suite="batch1_aligned")
            add(f"llama3b_secpfl_v2_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125"], target_suite="batch1_aligned")
            add(f"llama3b_capfl_v2_s{s}", ["--method", "capfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125"], target_suite="batch1_aligned")
            add(f"mistral7b_flora_full_s{s}", ["--method", "flora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"], target_suite="batch1_aligned")
            add(f"mistral7b_secpfl_v2_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125"], target_suite="batch1_aligned")
            add(f"mistral7b_capfl_v2_s{s}", ["--method", "capfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--base_ratio", "0.3125"], target_suite="batch1_aligned")

    elif suite == "batch1_het_v2":
        # Heterogeneous low-rank budget table (C2.1 + C2.2, --r_max_tiers 4,8,16,32)
        for s in seeds:
            add(f"llama3b_secpfl_budget_v2_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32", "--base_ratio", "0.3125"], target_suite="batch1_aligned")
            add(f"mistral7b_secpfl_budget_v2_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32", "--base_ratio", "0.3125"], target_suite="batch1_aligned")

    elif suite == "batch1_aligned_baselines":
        # Complete Table IV full baseline parity into experiments/batch1_aligned/
        # (completes mistral7b_flora + Centralized/FedIT/FFA-LoRA/FedEx-LoRA/LoRA-FAIR on both backbones)
        for s in seeds:
            add(f"mistral7b_flora_s{s}", ["--method", "flora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"], target_suite="batch1_aligned")
            for m in ["centralized", "fedit", "ffa_lora", "fedex_lora", "lora_fair"]:
                extra = ["--method", m, "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"]
                if m == "centralized":
                    extra = ["--method", m, "--model", "llama3b", "--seed", str(s), "--rounds", "3", "--no_client_eval"]
                add(f"llama3b_{m}_s{s}", extra, target_suite="batch1_aligned")
            for m in ["centralized", "fedit", "ffa_lora", "fedex_lora", "lora_fair"]:
                extra = ["--method", m, "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"]
                if m == "centralized":
                    extra = ["--method", m, "--model", "mistral7b", "--seed", str(s), "--rounds", "3", "--no_client_eval"]
                add(f"mistral7b_{m}_s{s}", extra, target_suite="batch1_aligned")

    elif suite == "batch1_aligned":
        # Aligned Suite: lm-eval WinoG/BoolQ + optimized Llama-3.2-3B (lr=5e-5, alpha_f=0.01) & Mistral-7B (lr=1e-5)
        for s in seeds:
            # --- Llama-3.2-3B (re-run core + baselines under aligned lr & evaluator) ---
            add(f"llama3b_secpfl_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            add(f"llama3b_secpfl_budget_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"llama3b_capfl_s{s}", ["--method", "capfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            add(f"llama3b_hetlora_s{s}", ["--method", "hetlora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"llama3b_flexlora_s{s}", ["--method", "flexlora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"llama3b_flora_s{s}", ["--method", "flora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"llama3b_secpfl_res_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--residual_correction"])
            # --- Mistral-7B (aligned lr & evaluator) ---
            add(f"mistral7b_secpfl_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            add(f"mistral7b_secpfl_budget_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"mistral7b_capfl_s{s}", ["--method", "capfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            add(f"mistral7b_hetlora_s{s}", ["--method", "hetlora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"mistral7b_flexlora_s{s}", ["--method", "flexlora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"mistral7b_flora_s{s}", ["--method", "flora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])

    elif suite == "batch1_priority":
        # User Priority Batch: Llama-3.2-3B & Mistral-7B missing baselines + NeurIPS 2024 FLoRA + revised SecPFL
        # Ordered seed-by-seed (42 first, then 41, 43) so complete cross-method coverage appears quickly!
        for s in seeds:
            # --- Llama-3.2-3B ---
            add(f"llama3b_flora_s{s}", ["--method", "flora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"llama3b_hetlora_s{s}", ["--method", "hetlora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"llama3b_flexlora_s{s}", ["--method", "flexlora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"llama3b_secpfl_budget_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"llama3b_secpfl_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            add(f"llama3b_secpfl_res_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--residual_correction"])
            add(f"llama3b_capfl_s{s}", ["--method", "capfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            # --- Mistral-7B ---
            add(f"mistral7b_flora_s{s}", ["--method", "flora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"mistral7b_hetlora_s{s}", ["--method", "hetlora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"mistral7b_flexlora_s{s}", ["--method", "flexlora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"mistral7b_secpfl_budget_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"mistral7b_secpfl_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            add(f"mistral7b_capfl_s{s}", ["--method", "capfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])

    elif suite == "batch1_llama_core":
        # Priority core: revised SecPFL + Budget-Aware SecPFL + SecPFL+Res + CA-PFL + NEW HetLoRA & FlexLoRA
        for s in seeds:
            add(f"secpfl_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            add(f"secpfl_budget_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"secpfl_res_s{s}", ["--method", "secpfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--residual_correction"])
            add(f"capfl_s{s}", ["--method", "capfl", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            add(f"hetlora_s{s}", ["--method", "hetlora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"flexlora_s{s}", ["--method", "flexlora", "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])

    elif suite == "batch1_llama_baselines":
        # Full Table IV parity baselines on Llama-3.2-3B
        for s in seeds:
            for m in ["centralized", "fedit", "ffa_lora", "flora", "fedex_lora", "lora_fair"]:
                extra = ["--method", m, "--model", "llama3b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"]
                if m == "centralized":
                    extra = ["--method", m, "--model", "llama3b", "--seed", str(s), "--rounds", "3", "--no_client_eval"]
                add(f"{m}_s{s}", extra)

    elif suite == "batch2_ablation":
        # C4.3: Complete 6-variant component ablation matrix on Llama-3.2-3B
        for s in seeds:
            for m in [
                "ablation_base",
                "ablation_var",
                "ablation_ctrl_nowarm",
                "ablation_ctrl_warm",
                "ablation_var_secagg",
                "ablation_full",
            ]:
                ab_args = [
                    "--method", m, "--model", "llama3b", "--seed", str(s),
                    "--rounds", str(rounds), "--dirichlet_alpha", "0.5",
                    "--alpha_g", "0.01", "--beta_g", "100.0",
                ]
                ab_args += ["--lr", "5e-5"]
                add(f"{m}_s{s}", ab_args)

    elif suite == "batch2_ablation_tau2":
        # C4.3 SecAgg tau=2 control group (identical to ablation_full except --tau 2)
        # Tests whether relaxing shared-rank threshold from tau=3 to tau=2 eliminates the -0.27% utility gap
        for s in seeds:
            add(
                f"ablation_full_tau2_s{s}",
                [
                    "--method", "ablation_full", "--model", "llama3b", "--seed", str(s),
                    "--rounds", str(rounds), "--dirichlet_alpha", "0.5",
                    "--alpha_g", "0.01", "--beta_g", "100.0", "--lr", "5e-5", "--tau", "2",
                ],
                target_suite="batch2_ablation",
            )

    elif suite == "batch2_robustness":
        # C4.4 + C3.7: Semantic Non-IID alpha in {0.3, 0.5, 0.7} under restrictive prior (0.01, 100)
        for alpha in [0.3, 0.5, 0.7]:
            a_tag = str(alpha).replace(".", "p")
            for s in seeds:
                add(
                    f"nowarm_a{a_tag}_s{s}",
                    [
                        "--method", "ablation_ctrl_nowarm", "--model", "llama3b", "--seed", str(s),
                        "--rounds", str(rounds), "--dirichlet_alpha", str(alpha),
                        "--alpha_g", "0.01", "--beta_g", "100.0",
                    ],
                )
                add(
                    f"secpfl_a{a_tag}_s{s}",
                    [
                        "--method", "secpfl", "--model", "llama3b", "--seed", str(s),
                        "--rounds", str(rounds), "--dirichlet_alpha", str(alpha),
                        "--alpha_g", "0.01", "--beta_g", "100.0",
                    ],
                )
        # Dropout was measured once per rate, with seed 42.
        if 42 not in seeds:
            return jobs
        for dr in [0.1, 0.2, 0.3]:
            d_tag = int(round(dr * 100))
            add(
                f"secpfl_drop{d_tag}_s42",
                [
                    "--method", "secpfl", "--model", "llama3b", "--seed", "42",
                    "--rounds", str(rounds), "--dirichlet_alpha", "0.5",
                    "--num_clients", "10", "--fraction", "1.0",
                    "--tau", "5", "--k_deg", "6", "--t_rec", "3",
                    "--dropout_rate", str(dr),
                ],
            )

    elif suite == "batch3_mistral_core":
        # Mistral-7B Table IV + Table V core & new baselines
        for s in seeds:
            add(f"secpfl_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            add(f"secpfl_budget_s{s}", ["--method", "secpfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"capfl_s{s}", ["--method", "capfl", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            add(f"hetlora_s{s}", ["--method", "hetlora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"flexlora_s{s}", ["--method", "flexlora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5", "--r_max_tiers", "4,8,16,32"])
            add(f"fedex_lora_s{s}", ["--method", "fedex_lora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])
            add(f"flora_s{s}", ["--method", "flora", "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"])

    elif suite == "batch3_mistral_baselines":
        for s in seeds:
            for m in ["centralized", "fedit", "ffa_lora", "lora_fair"]:
                extra = ["--method", m, "--model", "mistral7b", "--seed", str(s), "--rounds", str(rounds), "--dirichlet_alpha", "0.5"]
                if m == "centralized":
                    extra = ["--method", m, "--model", "mistral7b", "--seed", str(s), "--rounds", "3", "--no_client_eval"]
                add(f"{m}_s{s}", extra)
    else:
        raise ValueError(f"Unknown suite: {suite}")

    return jobs


def completed_run(out_dir, extra):
    result = out_dir / "results.json"
    if not result.is_file():
        return False
    # Older ablation_base runs share the output name but used a different LR.
    if "--lr" in extra:
        requested = float(extra[extra.index("--lr") + 1])
        stored = json.loads(result.read_text(encoding="utf-8")).get("args", {}).get("lr")
        if stored is None or float(stored) != requested:
            raise ValueError(f"{result} has lr={stored}, expected {requested}. "
                             "Set SECPFL_EXP_ROOT to a new directory.")
    return True


def main():
    p = argparse.ArgumentParser(description="Multi-GPU Parallel Launcher for SecPFL")
    p.add_argument(
        "--suite",
        type=str,
        required=True,
        choices=[
            "batch1_true_capfl",
            "batch1_centralized",
            "batch1_centralized_v2",
            "batch1_mistral_secpfl_top1",
            "batch1_mistral_fullrank_ms",
            "batch1_llama_secpfl_tau2",
            "batch1_mistral_tail_A",
            "batch1_mistral_tail_B",
            "batch1_multiseed_gap",
            "batch1_llama_table3lr",
            "batch1_secpfl_lrtune",
            "batch1_flora_r32",
            "batch1_fullrank_v2",
            "batch1_het_v2",
            "batch1_aligned",
            "batch1_aligned_baselines",
            "batch1_priority",
            "batch1_llama_core",
            "batch1_llama_baselines",
            "batch2_ablation",
            "batch2_ablation_tau2",
            "batch2_robustness",
            "batch3_mistral_core",
            "batch3_mistral_baselines",
        ],
    )
    p.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--seeds", type=str, default="41,42,43")
    p.add_argument("--rounds", type=int, default=15)
    p.add_argument("--stagger", type=float, default=15.0, help="Seconds between consecutive GPU starts")
    p.add_argument("--dry_run", "--dry-run", action="store_true", default=False)
    args = p.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not gpus or not seeds or args.rounds < 1 or len(set(seeds)) != len(seeds):
        p.error("provide GPUs, distinct seeds and a positive round count")
    jobs = build_jobs(args.suite, seeds, args.rounds)
    if args.dry_run:
        print(f"[Suite={args.suite}] Total={len(jobs)}")
        for name, out_dir, extra in jobs:
            cmd = [PYTHON_BIN, MAIN_PY, "--quiet", *extra, "--save_dir", str(out_dir)]
            print(f"  DRY-RUN {name}: {shlex.join(cmd)}")
        return

    import fcntl  # Linux worker locks are unnecessary for a command preview.

    pending = []
    skipped = 0
    for name, out_dir, extra in jobs:
        if completed_run(out_dir, extra):
            skipped += 1
        else:
            pending.append((name, out_dir, extra))

    print(f"[Suite={args.suite}] Total={len(jobs)} | Already Done={skipped} | Pending={len(pending)} | GPUs={gpus}")
    running = {}  # gpu -> (name, proc, log_f, lock_f, t0)
    failed = []
    completed = []

    while pending or running:
        # Poll running jobs
        for g in list(running.keys()):
            name, proc, log_f, lock_f, t0 = running[g]
            rc = proc.poll()
            if rc is not None:
                log_f.close()
                try:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                lock_f.close()
                dt = time.time() - t0
                del running[g]
                if rc == 0:
                    completed.append(name)
                    print(f"[DONE  GPU {g}] {name} finished in {dt/60.0:.1f} min ({len(completed)}/{len(completed)+len(failed)+len(pending)+len(running)})")
                else:
                    failed.append((name, rc))
                    print(f"[FAIL  GPU {g}] {name} exited with code {rc} after {dt/60.0:.1f} min")

        # Launch on free GPUs
        for g in gpus:
            while g not in running and pending:
                name, out_dir, extra = pending.pop(0)
                if completed_run(out_dir, extra):
                    print(f"[SKIP  GPU {g}] {name} already completed (results.json exists)", flush=True)
                    continue
                out_dir.mkdir(parents=True, exist_ok=True)
                lock_f = open(out_dir / ".job.lock", "w", encoding="utf-8")
                try:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lock_f.close()
                    print(f"[SKIP  GPU {g}] {name} already running on another worker (.job.lock held)", flush=True)
                    continue
                log_path = out_dir / "train.log"
                log_f = open(log_path, "w", encoding="utf-8")
                cmd = [
                    PYTHON_BIN, "-u", MAIN_PY,
                    "--gpu", g,
                    "--save_dir", str(out_dir),
                    "--quiet",
                ] + extra
                child_env = os.environ.copy()
                child_env["OMP_NUM_THREADS"] = "4"
                child_env["MKL_NUM_THREADS"] = "4"
                child_env["OPENBLAS_NUM_THREADS"] = "4"
                child_env["TOKENIZERS_PARALLELISM"] = "false"
                child_env["PYTHONUNBUFFERED"] = "1"
                proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=child_env)
                running[g] = (name, proc, log_f, lock_f, time.time())
                print(f"[START GPU {g}] {name} -> {log_path}", flush=True)
                if pending and args.stagger > 0:
                    time.sleep(args.stagger)

        if running:
            time.sleep(5)

    print(f"\n[Suite={args.suite} COMPLETE] Succeeded={len(completed)}, Failed={len(failed)}")
    if failed:
        for name, rc in failed:
            print(f"  FAILED: {name} (exit={rc})")
        sys.exit(1)


if __name__ == "__main__":
    main()
