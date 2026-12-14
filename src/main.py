"""
SecPFL: Unified Training, Baseline Comparison, Ablation & Evaluation Runner.

Aligned with SecPFL Revised Paper (TNET-2026-00647):
  - Exact Z_{2^32} Sparsity-Aware Secure Aggregation (C3.1-C3.4, C4.1-C4.2)
  - Budget-aware rank selection r_tilde = min(r_stat, r_max^(k)) (C2.1)
  - Full baseline suite: Centralized, FedIT, FFA-LoRA, FLoRA, FedEx-LoRA, LoRA-FAIR,
    HetLoRA, FlexLoRA, CA-PFL, SecPFL (+ Residual Correction)
  - 6-variant component ablation presets (C4.3)
  - Semantic/topic Dirichlet Non-IID partitioning (C3.7) + 3-seed support (C4.4)
  - Fixed validation loss accounting, fixed Winogrande/ARC evaluation, isolated checkpoints
"""

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path

# Parse --gpu BEFORE importing torch so CUDA_VISIBLE_DEVICES is respected if desired
def _preparse_gpu():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu", type=str, default=None)
    known, _ = parser.parse_known_args()
    if known.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(known.gpu)


_preparse_gpu()

import numpy as np
import torch
from datasets import concatenate_datasets, load_dataset
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import AutoConfig, AutoTokenizer, DataCollatorForSeq2Seq

from baselines import (
    aggregate_baseline_round,
    apply_residual_correction_to_state,
    compute_cross_term_discrepancy,
)
from capfl_client_training import CAFLClient
from capfl_dynamic_sparsification import partition_shared_and_local_updates
from capfl_final_test import run_evaluation
from capfl_integrated_model import LlamaWithCAFLHead, default_lora_alpha_for_model
from capfl_server_aggregation import CAFLServer


REPO_ROOT = Path(__file__).resolve().parent.parent

MODEL_ALIASES = {
    "llama3b": os.environ.get("SECPFL_LLAMA_PATH", "meta-llama/Llama-3.2-3B"),
    "mistral7b": os.environ.get("SECPFL_MISTRAL_PATH", "mistralai/Mistral-7B-v0.3"),
}

# Standard HuggingFace Hub dataset identifiers (or local offline mirrors via SECPFL_DATA_ROOT)
HF_DATASET_SPECS = {
    "obqa": ("allenai/openbookqa", "additional"),
    "csqa": ("tau/commonsense_qa", "default"),
    "boolq": ("google/boolq", "default"),
    "winog": ("allenai/winogrande", "winogrande_s"),
    "arce": ("allenai/ai2_arc", "ARC-Easy"),
    "arcc": ("allenai/ai2_arc", "ARC-Challenge"),
}

LOCAL_DATASET_SUBDIRS = {
    "obqa": "openbookqa/additional",
    "csqa": "commonsense_qa/default",
    "boolq": "boolq/default",
    "winog": "winogrande/winogrande_s",
    "arce": "ai2_arc/ARC-Easy",
    "arcc": "ai2_arc/ARC-Challenge",
}


def _load_benchmark_dataset(dataset_name: str):
    """Load dataset from SECPFL_DATA_ROOT local cache if present, else HuggingFace Hub."""
    data_root = os.environ.get("SECPFL_DATA_ROOT", "").strip()
    if data_root:
        cand = Path(data_root) / LOCAL_DATASET_SUBDIRS[dataset_name]
        if cand.exists():
            return load_dataset(str(cand))
        # Also allow hash-suffixed local directories (e.g., openbookqa/additional-*)
        parent = cand.parent
        if parent.exists():
            matches = sorted(parent.glob(f"{cand.name}*"))
            if matches:
                return load_dataset(str(matches[0]))
    hf_id, hf_cfg = HF_DATASET_SPECS[dataset_name]
    return load_dataset(hf_id, hf_cfg)


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_adapter_state_dict(model, include_base_lora_layers: bool = False):
    """
    Extract only lightweight adapter + controller weights (~38 MB instead of 6.4-14 GB full LLM).
    When include_base_lora_layers=True (for FLoRA / FedEx-LoRA / residual_correction),
    also includes the modified q_proj/v_proj base_layer weights.
    """
    keep = {}
    for k, v in model.state_dict().items():
        if (
            "lora_A" in k
            or "lora_B" in k
            or "strategy_mlp" in k
            or "rff_projector" in k
            or "variational_estimator" in k
            or (include_base_lora_layers and "base_layer.weight" in k)
        ):
            keep[k] = v.detach().cpu().clone()
    return keep


class EarlyStopping:
    def __init__(
        self,
        patience=10,
        verbose=True,
        delta=0.0,
        path="best_model.pt",
        save_base_layers=False,
        select_by="val_loss",
    ):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.best_round = 0
        self.early_stop = False
        self.val_loss_min = float("inf")
        self.val_acc_max = -float("inf")
        self.delta = delta
        self.path = path
        self.save_base_layers = save_base_layers
        self.select_by = select_by

    def __call__(self, val_loss, model, round_idx=0, val_acc=None):
        if self.select_by == "val_acc" and val_acc is not None:
            score = float(val_acc) - 1e-4 * float(val_loss)
        else:
            score = -float(val_loss)
        if self.best_score is None or score >= self.best_score + self.delta:
            if self.verbose:
                if self.select_by == "val_acc" and val_acc is not None:
                    print(
                        f"  [Checkpoint] val_acc improved ({self.val_acc_max:.2f}% -> {val_acc:.2f}%, val_loss={val_loss:.4f}), "
                        f"saving {self.path}"
                    )
                else:
                    print(
                        f"  [Checkpoint] val_loss improved ({self.val_loss_min:.6f} -> {val_loss:.6f}), "
                        f"saving {self.path}"
                    )
            self.best_score = score
            self.best_round = round_idx + 1
            self.val_loss_min = min(self.val_loss_min, float(val_loss))
            if val_acc is not None:
                self.val_acc_max = max(self.val_acc_max, float(val_acc))
            self.counter = 0
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            torch.save(extract_adapter_state_dict(model, include_base_lora_layers=self.save_base_layers), self.path)
            return True
        else:
            self.counter += 1
            if self.verbose:
                print(f"  [EarlyStopping] counter {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
            return False


class DatasetTemplate:
    """Formats OBQA & CSQA into tokenized LM inputs + raw semantic text for topic clustering."""

    def __init__(self, data, tokenizer, max_length, dataset_name):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.dataset_name = dataset_name

    def preprocess_function(self, examples):
        tokenizer = self.tokenizer
        first_key = list(examples.keys())[0]
        batch_size = len(examples[first_key])
        input_ids_list = []
        attention_mask_list = []
        labels_list = []
        legacy_label_list = []
        semantic_text_list = []

        bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []

        for i in range(batch_size):
            if self.dataset_name == "obqa":
                q = examples["question_stem"][i]
                choices = examples["choices"][i]
                fact1 = examples["fact1"][i]
                answer_key = examples["answerKey"][i]

                prompt = f"Question: {q}\n"
                for label, text in zip(choices["label"], choices["text"]):
                    prompt += f"{label}. {text}\n"
                prompt += f"Because {fact1}\nAnswer:"
                response = f" {answer_key}" + (tokenizer.eos_token or "")
                legacy_label = f"obqa_{answer_key}"
                sem_text = f"science_obqa {q} {fact1}"

            elif self.dataset_name == "csqa":
                q = examples["question"][i]
                choices = examples["choices"][i]
                concept = examples["question_concept"][i]
                answer_key = examples["answerKey"][i]

                prompt = f"Question: {q}\n"
                for label, text in zip(choices["label"], choices["text"]):
                    prompt += f"{label}. {text}\n"
                prompt += f"Question concept: {concept}\nAnswer:"
                response = f" {answer_key}" + (tokenizer.eos_token or "")
                legacy_label = f"csqa_{answer_key}"
                sem_text = f"commonsense_csqa {concept} {q}"
            else:
                raise KeyError(f"Unsupported training dataset: {self.dataset_name}")

            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            response_ids = tokenizer(response, add_special_tokens=False)["input_ids"]

            input_ids = bos + prompt_ids + response_ids
            attention_mask = [1] * len(input_ids)
            labels = [-100] * (len(bos) + len(prompt_ids)) + response_ids

            if len(input_ids) > self.max_length:
                input_ids = input_ids[: self.max_length]
                attention_mask = attention_mask[: self.max_length]
                labels = labels[: self.max_length]

            input_ids_list.append(input_ids)
            attention_mask_list.append(attention_mask)
            labels_list.append(labels)
            legacy_label_list.append(legacy_label)
            semantic_text_list.append(sem_text)

        return {
            "input_ids": input_ids_list,
            "attention_mask": attention_mask_list,
            "labels": labels_list,
            "legacy_label": legacy_label_list,
            "semantic_text": semantic_text_list,
        }

    def get_dataset(self):
        return self.data.map(
            self.preprocess_function,
            batched=True,
            remove_columns=self.data.column_names,
            keep_in_memory=True,
            load_from_cache_file=False,
            desc=f"Tokenizing {self.dataset_name}",
        )


def preprocess_datasets(tokenizer, max_length=512, seed=42):
    train_data_list = []
    val_data_list = []
    pfl_test_list = []
    test_data_dict = {}

    for dataset_name in HF_DATASET_SPECS:
        dataset = _load_benchmark_dataset(dataset_name)
        if dataset_name in ("obqa", "csqa"):
            train_data_list.append(
                DatasetTemplate(dataset["train"], tokenizer, max_length, dataset_name).get_dataset()
            )
            val_data_list.append(
                DatasetTemplate(dataset["validation"], tokenizer, max_length, dataset_name).get_dataset()
            )
            test_split = dataset["test"] if ("test" in dataset and dataset_name != "csqa") else dataset["validation"]
            pfl_test_list.append(
                DatasetTemplate(test_split, tokenizer, max_length, dataset_name).get_dataset()
            )

        # Fix Winogrande & CSQA test split bug: both have empty answers in 'test', so evaluate on 'validation'
        if "test" in dataset and dataset_name not in ("csqa", "winog"):
            test_data_dict[dataset_name] = dataset["test"]
        else:
            test_data_dict[dataset_name] = dataset["validation"]

    combined_train = concatenate_datasets(train_data_list).shuffle(seed=seed)
    combined_val = concatenate_datasets(val_data_list).shuffle(seed=seed)
    combined_pfl_test = concatenate_datasets(pfl_test_list).shuffle(seed=seed)
    return combined_train, combined_val, combined_pfl_test, test_data_dict


def assign_semantic_clusters(dataset_train, dataset_test, num_clusters=10, seed=42):
    """
    Semantic/Topic clustering (fixes Paper C3.7 criticism of answerKey-letter splitting):
    Fits TF-IDF + KMeans(K=10) on question + fact/concept text so Dirichlet(alpha) partitions
    clients by genuine knowledge/topic domain rather than multiple-choice option letters.
    """
    train_texts = list(dataset_train["semantic_text"])
    test_texts = list(dataset_test["semantic_text"])
    vectorizer = TfidfVectorizer(max_features=2000, stop_words="english")
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    km = KMeans(n_clusters=num_clusters, random_state=seed, n_init=10)
    labels_train = km.fit_predict(X_train)
    labels_test = km.predict(X_test)
    return labels_train, labels_test


def partition_data_train_test(
    dataset_train,
    dataset_test,
    num_clients,
    alpha=0.5,
    iid=False,
    partition_mode="semantic",
    seed=42,
):
    rng = np.random.default_rng(seed)
    client_train = {i: [] for i in range(num_clients)}
    client_test = {i: [] for i in range(num_clients)}

    if iid:
        idx_tr = rng.permutation(len(dataset_train))
        idx_te = rng.permutation(len(dataset_test))
        for i, chunk in enumerate(np.array_split(idx_tr, num_clients)):
            client_train[i].extend(chunk.tolist())
        for i, chunk in enumerate(np.array_split(idx_te, num_clients)):
            client_test[i].extend(chunk.tolist())
    else:
        if partition_mode == "semantic":
            labels_train, labels_test = assign_semantic_clusters(
                dataset_train, dataset_test, num_clusters=10, seed=seed
            )
        else:
            labels_train = np.array(dataset_train["legacy_label"])
            labels_test = np.array(dataset_test["legacy_label"])

        unique_labels = np.unique(labels_train)
        for k in unique_labels:
            idx_k_tr = np.where(labels_train == k)[0]
            idx_k_te = np.where(labels_test == k)[0]
            rng.shuffle(idx_k_tr)
            rng.shuffle(idx_k_te)

            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            proportions = proportions / proportions.sum()

            split_tr = (np.cumsum(proportions) * len(idx_k_tr)).astype(int)[:-1]
            split_te = (np.cumsum(proportions) * len(idx_k_te)).astype(int)[:-1]
            tr_parts = np.split(idx_k_tr, split_tr)
            te_parts = np.split(idx_k_te, split_te)

            for i in range(num_clients):
                client_train[i].extend(tr_parts[i].tolist())
                client_test[i].extend(te_parts[i].tolist())

        # Ensure no client is completely empty under extreme alpha
        for i in range(num_clients):
            if len(client_train[i]) == 0:
                donor = max(range(num_clients), key=lambda c: len(client_train[c]))
                client_train[i].append(client_train[donor].pop())

    drop_cols = [c for c in ("legacy_label", "semantic_text") if c in dataset_train.column_names]
    clean_train = dataset_train.remove_columns(drop_cols) if drop_cols else dataset_train
    drop_cols_te = [c for c in ("legacy_label", "semantic_text") if c in dataset_test.column_names]
    clean_test = dataset_test.remove_columns(drop_cols_te) if drop_cols_te else dataset_test

    train_subsets, test_subsets = [], []
    client_cluster_counts = {}
    for i in range(num_clients):
        rng.shuffle(client_train[i])
        rng.shuffle(client_test[i])
        train_subsets.append(Subset(clean_train, client_train[i]))
        test_subsets.append(Subset(clean_test, client_test[i]))
        if not iid:
            c_lbls = labels_train[client_train[i]]
            uniq_c, cnt_c = np.unique(c_lbls, return_counts=True)
            client_cluster_counts[str(i)] = {str(u): int(c) for u, c in zip(uniq_c, cnt_c)}

    partition_meta = {
        "iid": bool(iid),
        "dirichlet_alpha": float(alpha),
        "partition_mode": partition_mode,
        "client_train_sizes": [len(s) for s in train_subsets],
        "client_test_sizes": [len(s) for s in test_subsets],
        "client_cluster_counts": client_cluster_counts,
    }
    return train_subsets, test_subsets, partition_meta


def evaluate_validation_loss(model, val_loader, device, max_val_batches=None, eos_token_id=None):
    """
    Fixed token-weighted validation loss (removed double-counting bug) AND
    true answer-token accuracy (excludes trivial <eos> tokens from accuracy numerator/denominator).
    """
    model.eval()
    total_weighted_loss = 0.0
    total_loss_tokens = 0
    correct_ans = 0
    total_ans = 0

    with torch.no_grad():
        for b_idx, batch in enumerate(val_loader):
            if max_val_batches is not None and b_idx >= max_val_batches:
                break
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids, attention_mask, labels=labels, return_variational_params=False)
            logits = outputs["logits"]
            loss = outputs["loss"]

            preds = torch.argmax(logits, dim=-1)
            shift_preds = preds[..., :-1]
            shift_labels = labels[..., 1:]
            loss_mask = shift_labels != -100

            batch_loss_tokens = int(loss_mask.sum().item())
            if batch_loss_tokens > 0:
                total_weighted_loss += float(loss.item()) * batch_loss_tokens
                total_loss_tokens += batch_loss_tokens

            ans_mask = loss_mask & (shift_labels != eos_token_id) if eos_token_id is not None else loss_mask
            batch_ans = int(ans_mask.sum().item())
            if batch_ans > 0:
                correct_ans += int((shift_preds[ans_mask] == shift_labels[ans_mask]).sum().item())
                total_ans += batch_ans

    avg_val_loss = total_weighted_loss / max(total_loss_tokens, 1)
    accuracy = 100.0 * correct_ans / max(total_ans, 1)
    return avg_val_loss, accuracy


def parse_r_max_tiers(tiers_str: str, num_clients: int):
    if not tiers_str:
        return [None] * num_clients
    tiers = [int(x.strip()) for x in tiers_str.split(",") if x.strip()]
    return [tiers[i % len(tiers)] for i in range(num_clients)]


def resolve_method_flags(args):
    """Map --method & ablation presets cleanly to protocol switches."""
    m = args.method.lower()
    cfg = {
        "method": m,
        "is_baseline": m in ("centralized", "fedit", "ffa_lora", "flora", "fedex_lora", "lora_fair", "hetlora", "flexlora"),
        "use_variational": args.use_variational,
        "use_rff_controller": args.use_rff_controller,
        "sparsify": True,
        "encrypt": args.encrypt,
        "mlp_warm": args.mlp_warm,
        "gamma_warm": args.gamma_warm,
        "alpha_f": args.alpha_f,
    }

    if m == "secpfl":
        cfg.update(use_variational=True, use_rff_controller=True, sparsify=True, encrypt=True)
    elif m == "capfl":
        # ACM WWW 2026 preliminary version (CA-PFL): variational LoRA + RFF/MLP controller,
        # WITHOUT the journal extensions (Feature-Driven Variational Warm-up & SecAgg).
        cfg.update(
            use_variational=True, use_rff_controller=True, sparsify=True,
            encrypt=False, mlp_warm=False, gamma_warm=False,
        )
    elif m == "ablation_base":
        cfg.update(
            method="fedit", is_baseline=True, use_variational=False, use_rff_controller=False,
            sparsify=False, encrypt=False, mlp_warm=False, gamma_warm=False, alpha_f=0.0,
        )
    elif m == "ablation_var":
        cfg.update(
            method="capfl", is_baseline=False, use_variational=True, use_rff_controller=False,
            sparsify=True, encrypt=False, mlp_warm=False, gamma_warm=False,
        )
    elif m == "ablation_ctrl_nowarm":
        cfg.update(
            method="capfl", is_baseline=False, use_variational=True, use_rff_controller=True,
            sparsify=True, encrypt=False, mlp_warm=False, gamma_warm=False,
        )
    elif m == "ablation_ctrl_warm":
        cfg.update(
            method="capfl", is_baseline=False, use_variational=True, use_rff_controller=True,
            sparsify=True, encrypt=False, mlp_warm=True, gamma_warm=True,
        )
    elif m == "ablation_var_secagg":
        cfg.update(
            method="secpfl", is_baseline=False, use_variational=True, use_rff_controller=False,
            sparsify=True, encrypt=True, mlp_warm=False, gamma_warm=False,
        )
    elif m == "ablation_full":
        cfg.update(
            method="secpfl", is_baseline=False, use_variational=True, use_rff_controller=True,
            sparsify=True, encrypt=True, mlp_warm=True, gamma_warm=True,
        )
    elif cfg["is_baseline"]:
        cfg.update(
            use_variational=False, use_rff_controller=False, sparsify=False,
            encrypt=False, mlp_warm=False, gamma_warm=False, alpha_f=0.0,
        )
    return cfg


def build_arg_parser():
    p = argparse.ArgumentParser(description="SecPFL Unified Federated Fine-Tuning Runner")
    p.add_argument("--method", type=str, default="secpfl",
                   choices=[
                       "secpfl", "capfl", "centralized", "fedit", "ffa_lora", "flora",
                       "fedex_lora", "lora_fair", "hetlora", "flexlora",
                       "ablation_base", "ablation_var", "ablation_ctrl_nowarm",
                       "ablation_ctrl_warm", "ablation_var_secagg", "ablation_full",
                   ])
    p.add_argument("--model", type=str, default="llama3b",
                   help="Model alias (llama3b, mistral7b) or local path")
    p.add_argument("--gpu", type=str, default="0", help="GPU index (via CUDA_VISIBLE_DEVICES)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--client_epochs", type=int, default=1)
    p.add_argument("--num_clients", type=int, default=10)
    p.add_argument("--fraction", type=float, default=0.5)
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--mlp_hidden_dim", type=int, default=256)
    p.add_argument("--rff_dim", type=int, default=256)
    p.add_argument("--alpha_g", type=float, default=1.0)
    p.add_argument("--beta_g", type=float, default=1.0)
    p.add_argument("--alpha_s", type=float, default=2e-4)
    p.add_argument("--alpha_p", type=float, default=5e-4)
    p.add_argument("--alpha_f", type=float, default=None)
    p.add_argument("--base_ratio", type=float, default=0.3125)
    p.add_argument("--iid", action="store_true", default=False)
    p.add_argument("--dirichlet_alpha", type=float, default=0.5)
    p.add_argument("--partition_mode", type=str, default="semantic", choices=["semantic", "legacy_label"])
    p.add_argument("--r_max_tiers", type=str, default="",
                   help="Comma-separated hardware rank caps per client tier, e.g. '4,8,16,32'")
    p.add_argument("--encrypt", action="store_true", default=True)
    p.add_argument("--no_encrypt", dest="encrypt", action="store_false")
    p.add_argument("--tau", type=int, default=3, help="SecAgg shared-rank threshold tau")
    p.add_argument("--k_deg", type=int, default=4, help="Harary graph degree k_deg")
    p.add_argument("--t_rec", type=int, default=2, help="Shamir SSS reconstruction threshold t_rec")
    p.add_argument("--dropout_rate", type=float, default=0.0, help="Simulated per-round client dropout fraction")
    p.add_argument("--mlp_warm", action="store_true", default=True)
    p.add_argument("--no_mlp_warm", dest="mlp_warm", action="store_false")
    p.add_argument("--gamma_warm", action="store_true", default=True)
    p.add_argument("--no_gamma_warm", dest="gamma_warm", action="store_false")
    p.add_argument("--use_variational", action="store_true", default=True)
    p.add_argument("--use_rff_controller", action="store_true", default=True)
    p.add_argument("--residual_correction", action="store_true", default=False,
                   help="Fold exact LoRA cross-term residual into base weights (C2.3 ablation)")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--select_by", type=str, default="val_loss", choices=["val_loss", "val_acc"])
    p.add_argument("--client_eval", action="store_true", default=True)
    p.add_argument("--no_client_eval", dest="client_eval", action="store_false")
    p.add_argument("--client_eval_epochs", type=int, default=2)
    p.add_argument("--eval_all", action="store_true", default=True)
    p.add_argument("--no_eval_all", dest="eval_all", action="store_false")
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--save_dir", type=str, default=None)
    p.add_argument("--max_train_batches", type=int, default=None, help="Cap batches per client (smoke test)")
    p.add_argument("--max_val_batches", type=int, default=None, help="Cap val batches (smoke test)")
    p.add_argument("--max_eval_samples", type=int, default=None, help="Cap eval samples per benchmark (smoke test)")
    p.add_argument("--quiet", action="store_true", default=False)
    p.add_argument("--eval_only", action="store_true", default=False,
                   help="Skip training; load existing best_model.pt and round_metrics.jsonl to run final evaluation")
    return p


def main():
    args = build_arg_parser().parse_args()
    set_all_seeds(args.seed)

    model_path = MODEL_ALIASES.get(args.model.lower(), args.model)
    is_mistral = "mistral" in model_path.lower()

    # Optimized per-backbone defaults aligned with Paper Table III/IV (compensating alpha/r=4 on Llama-3.2-3B r=32)
    if args.batch_size is None:
        args.batch_size = 4 if is_mistral else 8
    if args.lr is None:
        args.lr = 1.0e-5 if is_mistral else 5.0e-5
    if args.lora_alpha is None:
        args.lora_alpha = default_lora_alpha_for_model(model_path)
    if args.alpha_f is None:
        args.alpha_f = 0.003 if is_mistral else 0.001

    cfg = resolve_method_flags(args)
    if args.save_dir is None:
        tag = f"{args.method}_{args.model}_r{args.lora_rank}_a{args.dirichlet_alpha}_s{args.seed}"
        exp_root = os.environ.get("SECPFL_EXP_ROOT", str(REPO_ROOT / "experiments"))
        args.save_dir = os.path.join(exp_root, tag)
    os.makedirs(args.save_dir, exist_ok=True)
    ckpt_path = os.path.join(args.save_dir, "best_model.pt")
    results_path = os.path.join(args.save_dir, "results.json")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    print("=" * 80)
    print(f"SecPFL Runner | method={args.method} (exec={cfg['method']}) | model={model_path}")
    print(f"  device={device} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}) | seed={args.seed}")
    print(f"  r={args.lora_rank}, alpha={args.lora_alpha}, bs={args.batch_size}, lr={args.lr}, rounds={args.rounds}")
    print(f"  iid={args.iid}, dirichlet_alpha={args.dirichlet_alpha}, partition={args.partition_mode}")
    print(f"  encrypt={cfg['encrypt']}, warm=({cfg['mlp_warm']},{cfg['gamma_warm']}), tiers='{args.r_max_tiers}'")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)

    dataset_train, dataset_val, combined_pfl_test, dataset_test_dict = preprocess_datasets(
        tokenizer, max_length=args.max_length, seed=args.seed
    )
    client_train_datasets, client_test_datasets, partition_meta = partition_data_train_test(
        dataset_train,
        combined_pfl_test,
        num_clients=args.num_clients,
        alpha=args.dirichlet_alpha,
        iid=args.iid,
        partition_mode=args.partition_mode,
        seed=args.seed,
    )

    drop_val_cols = [c for c in ("legacy_label", "semantic_text") if c in dataset_val.column_names]
    clean_val = dataset_val.remove_columns(drop_val_cols) if drop_val_cols else dataset_val
    val_loader = DataLoader(clean_val, batch_size=args.batch_size, collate_fn=data_collator)

    model_cfg = AutoConfig.from_pretrained(model_path)
    num_lora_layers = model_cfg.num_hidden_layers

    global_model = LlamaWithCAFLHead(
        model_path=model_path,
        llm_last_size=model_cfg.hidden_size,
        num_lora_layers=num_lora_layers,
        lora_rank=args.lora_rank,
        mlp_hidden_dim=args.mlp_hidden_dim,
        rff_dim_out=args.rff_dim,
        dtype=dtype,
        lora_alpha=args.lora_alpha,
        device=str(device),
        freeze_lora_A=(cfg["method"] == "ffa_lora"),
    )

    server = CAFLServer(
        global_model=global_model,
        num_layers=num_lora_layers,
        rank=args.lora_rank,
        alpha=args.alpha_g,
        beta=args.beta_g,
        device=device,
        tau=args.tau,
        k_deg=args.k_deg,
        t_rec=args.t_rec,
    )

    # Heterogeneous rank caps for Budget-Aware SecPFL / HetLoRA / FlexLoRA / FLoRA (NeurIPS 2024)
    default_tiers = "4,8,16,32" if cfg["method"] in ("hetlora", "flexlora", "flora") and not args.r_max_tiers else args.r_max_tiers
    client_r_max = parse_r_max_tiers(default_tiers, args.num_clients)
    clients = [
        CAFLClient(
            client_id=i,
            dataset=client_train_datasets[i],
            collate_fn=data_collator,
            device=device,
            r_max=client_r_max[i],
        )
        for i in range(args.num_clients)
    ]
    for c in clients:
        server.pk_dic[c.client_id] = c.get_public_key_bytes()
    identities = {c.client_id: c.crypto_identity for c in clients}

    # Save complete upfront configuration & data partition trace
    ckpt_dir = os.path.join(args.save_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    round_jsonl_path = os.path.join(args.save_dir, "round_metrics.jsonl")
    round_csv_path = os.path.join(args.save_dir, "round_metrics.csv")
    warmup_trace_path = os.path.join(args.save_dir, "warmup_trace.json")
    eval_trace_path = os.path.join(args.save_dir, "eval_trace.json")
    config_path = os.path.join(args.save_dir, "config.json")

    round_logs = []
    modifies_base_weights = cfg["method"] in ("flora", "fedex_lora") or args.residual_correction
    early_stopping = EarlyStopping(
        patience=args.patience,
        verbose=True,
        path=ckpt_path,
        save_base_layers=modifies_base_weights,
        select_by=args.select_by,
    )

    if args.eval_only:
        assert os.path.exists(ckpt_path), f"--eval_only requires existing checkpoint at {ckpt_path}"
        if os.path.exists(round_jsonl_path):
            with open(round_jsonl_path, "r", encoding="utf-8", errors="ignore") as jf:
                for line in jf:
                    line = line.replace("\x00", "").strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        round_logs.append(rec)
                    except json.JSONDecodeError:
                        continue
        for rec in round_logs:
            if rec.get("is_best"):
                early_stopping.best_round = int(rec["round"])
                early_stopping.val_loss_min = float(rec["val_loss"])
        print(f"[EVAL_ONLY] Loaded {len(round_logs)} rounds (best_round={early_stopping.best_round}, best_val_loss={early_stopping.val_loss_min:.6f}) -> evaluating {ckpt_path}")
    else:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "args": vars(args),
                    "resolved_cfg": cfg,
                    "model_path": model_path,
                    "client_r_max": client_r_max,
                    "partition": partition_meta,
                    "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        with open(round_jsonl_path, "w", encoding="utf-8") as f:
            pass
        with open(round_csv_path, "w", encoding="utf-8") as f:
            f.write("round,val_loss,val_acc,comm_mb,downlink_mb,cross_term_err,round_time_sec,is_best\n")

    def _record_round_trace(entry: dict, is_best: bool):
        with open(round_jsonl_path, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(entry, ensure_ascii=False) + "\n")
            jf.flush()
        with open(round_csv_path, "a", encoding="utf-8") as cf:
            cf.write(
                f"{entry['round']},{entry['val_loss']:.6f},{entry['val_acc']:.4f},"
                f"{entry.get('comm_mb', 0.0):.4f},{entry.get('downlink_mb', 0.0):.4f},"
                f"{entry.get('cross_term_err', 0.0):.6f},{entry.get('time_sec', 0.0):.2f},{int(is_best)}\n"
            )
            cf.flush()

    # ---- Special Mode: Centralized LoRA Upper Bound ----
    if args.eval_only:
        pass
    elif cfg["method"] == "centralized":
        drop_tr_cols = [c for c in ("legacy_label", "semantic_text") if c in dataset_train.column_names]
        clean_tr = dataset_train.remove_columns(drop_tr_cols) if drop_tr_cols else dataset_train
        central_client = CAFLClient(0, clean_tr, data_collator, device=device)
        for round_idx in range(args.rounds):
            t0 = time.time()
            decay = 0.5 * (1.0 + math.cos(math.pi * round_idx / max(args.rounds, 1)))
            cur_lr = args.lr * (0.2 + 0.8 * decay)
            gw = extract_adapter_state_dict(server.global_model, include_base_lora_layers=False)
            ga, gb = server.get_global_prior()
            upd, _, _ = central_client.train_local(
                model=server.global_model,
                global_weights=gw,
                server_alpha=ga,
                server_beta=gb,
                epochs=1,
                batch_size=args.batch_size,
                learning_rate=cur_lr,
                alpha_f=0.0,
                use_variational=False,
                use_rff_controller=False,
                sparsify=False,
                method="centralized",
                max_batches=args.max_train_batches,
                quiet=args.quiet,
            )
            server.global_model.load_state_dict(gw, strict=False)
            server.apply_aggregated_deltas(upd, lr_global=1.0)
            val_loss, val_acc = evaluate_validation_loss(
                server.global_model, val_loader, device, args.max_val_batches, eos_token_id=tokenizer.eos_token_id
            )
            dt = time.time() - t0
            print(f"[Centralized R{round_idx+1}/{args.rounds}] val_loss={val_loss:.4f}, val_acc={val_acc:.2f}%, time={dt:.1f}s")
            is_best = early_stopping(val_loss, server.global_model, round_idx, val_acc=val_acc)
            entry = {
                "round": round_idx + 1,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "lr": cur_lr,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "comm_mb": 0.0,
                "downlink_mb": 0.0,
                "cross_term_err": 0.0,
                "time_sec": dt,
                "client_train_losses": {"0": getattr(central_client, "last_train_trace", {})},
            }
            round_logs.append(entry)
            _record_round_trace(entry, is_best=is_best)
            if early_stopping.early_stop:
                break
    else:
        # ---- Feature-Driven Variational Warm-up (Sec. IV-B) ----
        if cfg["use_variational"] and cfg["use_rff_controller"] and (cfg["mlp_warm"] or cfg["gamma_warm"]):
            print("\n[Warm-up] Running feature-driven variational warm-up across clients...")
            t_warm0 = time.time()
            orig_state = extract_adapter_state_dict(server.global_model, include_base_lora_layers=False)
            orig_grad = {n: p.requires_grad for n, p in server.global_model.named_parameters()}
            ga, gb = server.get_global_prior()

            ctrl_states = []
            warm_alphas, warm_betas, warm_weights = [], [], []
            warmup_client_traces = {}
            for c in clients:
                server.global_model.load_state_dict(orig_state, strict=False)
                c_state, w_a, w_b, w_trace = c.pretrain_strategy_generator(
                    model=server.global_model,
                    server_alpha=ga,
                    server_beta=gb,
                    epochs=1,
                    batch_size=args.batch_size,
                    learning_rate=args.lr,
                    max_batches=args.max_train_batches,
                )
                ctrl_states.append(c_state)
                warm_alphas.append(w_a)
                warm_betas.append(w_b)
                warm_weights.append(len(c.dataset))
                warmup_client_traces[str(c.client_id)] = {
                    **w_trace,
                    "alpha_mean": round(float(w_a.mean().item()), 4),
                    "beta_mean": round(float(w_b.mean().item()), 4),
                }

            server.global_model.load_state_dict(orig_state, strict=False)
            for n, p in server.global_model.named_parameters():
                p.requires_grad = orig_grad[n]

            if cfg["mlp_warm"]:
                tot_w = float(sum(warm_weights))
                nw = [w / tot_w for w in warm_weights]
                for mod_name, mod in [("strategy_mlp", server.global_model.strategy_mlp), ("rff_projector", server.global_model.rff_projector)]:
                    avg_sd = {}
                    for k in ctrl_states[0][mod_name].keys():
                        avg_sd[k] = sum(nw[i] * ctrl_states[i][mod_name][k].float() for i in range(len(clients))).to(
                            dtype=ctrl_states[0][mod_name][k].dtype
                        )
                    mod.load_state_dict(avg_sd)
                print("  [Warm-up] Aggregated BOTH strategy_mlp AND rff_projector into global model.")

            if cfg["gamma_warm"]:
                server.aggregate_variational_parameters(warm_alphas, warm_betas, warm_weights, momentum=0.0)
                print(
                    f"  [Warm-up] Updated global prior: alpha_mean={server.global_alpha.mean().item():.4f}, "
                    f"beta_mean={server.global_beta.mean().item():.4f}"
                )
            with open(warmup_trace_path, "w", encoding="utf-8") as wf:
                json.dump(
                    {
                        "warmup_time_sec": round(time.time() - t_warm0, 2),
                        "global_alpha_mean": round(float(server.global_alpha.mean().item()), 4),
                        "global_beta_mean": round(float(server.global_beta.mean().item()), 4),
                        "clients": warmup_client_traces,
                    },
                    wf,
                    indent=2,
                    ensure_ascii=False,
                )
            torch.cuda.empty_cache()

        # ---- Federated Training Loop ----
        clients_per_round = max(2, int(round(args.num_clients * args.fraction)))
        rng_round = np.random.default_rng(args.seed + 1000)

        for round_idx in range(args.rounds):
            t0 = time.time()
            decay = 0.5 * (1.0 + math.cos(math.pi * round_idx / max(args.rounds, 1)))
            cur_lr = args.lr * (0.2 + 0.8 * decay)
            cur_alpha_s = min(args.alpha_s, args.alpha_s * ((round_idx + 1) / 5.0))

            global_weights = extract_adapter_state_dict(server.global_model, include_base_lora_layers=False)
            ga, gb = server.get_global_prior()

            selected = sorted(rng_round.choice(args.num_clients, clients_per_round, replace=False).tolist())
            print(f"\n[Round {round_idx+1}/{args.rounds}] Selected clients: {selected}")

            updates_by_id = {}
            active_ranks_by_id = {}
            data_sizes_by_id = {}
            alphas_by_id = {}
            betas_by_id = {}

            for cid in selected:
                c = clients[cid]
                upd, (a_c, b_c), act_r = c.train_local(
                    model=server.global_model,
                    global_weights=global_weights,
                    server_alpha=ga,
                    server_beta=gb,
                    epochs=args.client_epochs,
                    batch_size=args.batch_size,
                    learning_rate=cur_lr,
                    alpha_s=cur_alpha_s,
                    alpha_p=args.alpha_p,
                    alpha_f=cfg["alpha_f"],
                    warmup_steps=0,
                    base_ratio=args.base_ratio,
                    use_variational=cfg["use_variational"],
                    use_rff_controller=cfg["use_rff_controller"],
                    sparsify=cfg["sparsify"],
                    method=cfg["method"],
                    max_batches=args.max_train_batches,
                    quiet=args.quiet,
                )
                updates_by_id[cid] = upd
                active_ranks_by_id[cid] = act_r
                data_sizes_by_id[cid] = len(c.dataset)
                alphas_by_id[cid] = a_c
                betas_by_id[cid] = b_c

            # Restore pre-round global weights before server aggregation
            server.global_model.load_state_dict(global_weights, strict=False)

            # Simulate optional client dropouts in Phase 2/3
            n_drop = int(round(len(selected) * args.dropout_rate))
            n_drop = min(n_drop, max(0, len(selected) - max(args.t_rec, 2)))
            if n_drop > 0:
                dropped_set = set(rng_round.choice(selected, n_drop, replace=False).tolist())
                surviving = [cid for cid in selected if cid not in dropped_set]
            else:
                surviving = list(selected)

            secagg_stats = {}
            agg_meta = {}
            downlink_mb = 0.0
            if cfg["is_baseline"]:
                surv_updates = [updates_by_id[cid] for cid in surviving]
                surv_weights = [data_sizes_by_id[cid] for cid in surviving]
                surv_ranks = [
                    clients[cid].r_max if clients[cid].r_max is not None else args.lora_rank
                    for cid in surviving
                ]
                _, comm_mb, cross_err, agg_meta = aggregate_baseline_round(
                    method=cfg["method"],
                    global_model=server.global_model,
                    client_updates=surv_updates,
                    client_weights=surv_weights,
                    client_ranks=surv_ranks,
                    lora_alpha=args.lora_alpha,
                    lora_rank=args.lora_rank,
                )
                downlink_mb = agg_meta.get("downlink_mb", comm_mb)
            elif cfg["encrypt"]:
                # Exact revised SecPFL protocol (Phases 1-3 over Z_{2^32})
                phase1 = server.crypto.discover_shared_ranks_and_graphs(
                    active_ranks_by_client=active_ranks_by_id,
                    round_idx=round_idx,
                    global_prior_kappa=server.get_global_prior_kappa(),
                )
                # Strict local retention of I_k^{loc} (ZERO plaintext upload!)
                upload_by_id = {}
                retained_total = 0
                for cid in selected:
                    u_k, part_stats = partition_shared_and_local_updates(
                        updates_by_id[cid], phase1["shared_ranks_by_slot"], clients[cid].error_buffer
                    )
                    upload_by_id[cid] = u_k
                    retained_total += part_stats["locally_retained_nz"]

                cross_err = compute_cross_term_discrepancy(
                    global_weights,
                    [upload_by_id[c] for c in surviving],
                    [data_sizes_by_id[c] for c in surviving],
                )
                agg_deltas, secagg_stats = server.crypto.mask_and_aggregate_round(
                    round_idx=round_idx,
                    client_updates_by_id=upload_by_id,
                    client_data_sizes=data_sizes_by_id,
                    identities=identities,
                    phase1_info=phase1,
                    surviving_clients=surviving,
                )
                secagg_stats["locally_retained_nz"] = retained_total
                new_state = server.apply_aggregated_deltas(agg_deltas, lr_global=1.0)

                if args.residual_correction:
                    param_map = dict(server.global_model.named_parameters())
                    res_state = {
                        k: p.detach().clone()
                        for k, p in param_map.items()
                        if ("lora_A" in k or "lora_B" in k or "base_layer.weight" in k)
                    }
                    res_state = apply_residual_correction_to_state(
                        res_state,
                        global_weights,
                        [upload_by_id[c] for c in surviving],
                        [data_sizes_by_id[c] for c in surviving],
                        args.lora_alpha,
                        args.lora_rank,
                    )
                    with torch.no_grad():
                        for k, v in res_state.items():
                            if k in param_map:
                                param_map[k].data.copy_(v)
                    agg_meta["pre_cross_term_err"] = float(cross_err)
                    cross_err = 0.0  # Exact residual folded into frozen base weight

                if cfg["use_variational"]:
                    server.aggregate_variational_parameters(
                        [alphas_by_id[c] for c in surviving],
                        [betas_by_id[c] for c in surviving],
                        [data_sizes_by_id[c] for c in surviving],
                    )
                comm_mb = secagg_stats["total_comm_mb_per_client"]
                downlink_mb = comm_mb
            else:
                # Unencrypted CA-PFL / ablation variants
                surv_updates = [updates_by_id[c] for c in surviving]
                surv_weights = [data_sizes_by_id[c] for c in surviving]
                cross_err = compute_cross_term_discrepancy(global_weights, surv_updates, surv_weights)
                new_state, comm_mb = server.aggregate_model_updates_plain(surv_updates, surv_weights, lr_global=1.0)
                downlink_mb = comm_mb
                if args.residual_correction:
                    param_map = dict(server.global_model.named_parameters())
                    res_state = {
                        k: p.detach().clone()
                        for k, p in param_map.items()
                        if ("lora_A" in k or "lora_B" in k or "base_layer.weight" in k)
                    }
                    res_state = apply_residual_correction_to_state(
                        res_state, global_weights, surv_updates, surv_weights, args.lora_alpha, args.lora_rank
                    )
                    with torch.no_grad():
                        for k, v in res_state.items():
                            if k in param_map:
                                param_map[k].data.copy_(v)
                    agg_meta["pre_cross_term_err"] = float(cross_err)
                    cross_err = 0.0  # Exact residual folded into frozen base weight
                if cfg["use_variational"]:
                    server.aggregate_variational_parameters(
                        [alphas_by_id[c] for c in surviving],
                        [betas_by_id[c] for c in surviving],
                        surv_weights,
                    )

            val_loss, val_acc = evaluate_validation_loss(
                server.global_model, val_loader, device, args.max_val_batches, eos_token_id=tokenizer.eos_token_id
            )
            dt = time.time() - t0
            print(
                f"  [R{round_idx+1}] val_loss={val_loss:.4f} | val_acc={val_acc:.2f}% | "
                f"up={comm_mb:.2f}MB | down={downlink_mb:.2f}MB | cross_err={cross_err:.4f} | time={dt:.1f}s"
            )

            # Per-round variational & active-rank trace stats
            var_trace = {}
            if cfg["use_variational"]:
                divs = server.compute_client_divergence(
                    [alphas_by_id[c] for c in surviving],
                    [betas_by_id[c] for c in surviving],
                )
                var_trace = {
                    "global_alpha_mean": round(float(server.global_alpha.mean().item()), 4),
                    "global_alpha_std": round(float(server.global_alpha.std().item()), 4),
                    "global_beta_mean": round(float(server.global_beta.mean().item()), 4),
                    "global_beta_std": round(float(server.global_beta.std().item()), 4),
                    "client_divergences": [round(float(d), 4) for d in divs],
                }
            active_rank_summary = {
                str(cid): round(
                    float(np.mean([len(s) for s in active_ranks_by_id[cid].values()])) if active_ranks_by_id[cid] else 0.0,
                    2,
                )
                for cid in selected
            }
            client_train_losses = {
                str(cid): getattr(clients[cid], "last_train_trace", {}) for cid in selected
            }

            is_best = early_stopping(val_loss, server.global_model, round_idx, val_acc=val_acc)

            # Preserve intermediate lightweight adapter snapshots every 5 rounds & final round
            # (skip base_layer copies for FLoRA/FedEx/Res to keep disk footprint compact; best_model.pt is always saved)
            if (not modifies_base_weights) and (((round_idx + 1) % 5 == 0) or (round_idx + 1 == args.rounds)):
                snap_path = os.path.join(ckpt_dir, f"round_{round_idx+1:02d}.pt")
                torch.save(
                    extract_adapter_state_dict(server.global_model, include_base_lora_layers=False),
                    snap_path,
                )

            entry = {
                "round": round_idx + 1,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "lr": cur_lr,
                "selected_clients": selected,
                "surviving_clients": surviving,
                "val_loss": round(float(val_loss), 6),
                "val_acc": round(float(val_acc), 4),
                "comm_mb": round(float(comm_mb), 4),
                "downlink_mb": round(float(downlink_mb), 4),
                "cross_term_err": round(float(cross_err), 6),
                "time_sec": round(float(dt), 2),
                "is_best": bool(is_best),
                "client_train_losses": client_train_losses,
                "active_rank_mean_per_client": active_rank_summary,
                "variational_prior": var_trace,
                "agg_meta": agg_meta,
                "secagg": secagg_stats,
            }
            round_logs.append(entry)
            _record_round_trace(entry, is_best=is_best)

            if early_stopping.early_stop:
                print("  Early stopping triggered.")
                break

    # ---- Load Best Checkpoint ----
    if os.path.exists(ckpt_path):
        torch.cuda.empty_cache()
        gc.collect()
        best_state = torch.load(ckpt_path, map_location="cpu")
        server.global_model.load_state_dict(best_state, strict=False)
    else:
        best_state = extract_adapter_state_dict(server.global_model, include_base_lora_layers=modifies_base_weights)

    # ---- Global 6-Benchmark Evaluation (Table IV) ----
    bench_accs = {}
    if args.eval_all:
        print("\n" + "=" * 80)
        print("Final 6-Benchmark Evaluation (BoolQ, WinoG, ARC-e, ARC-c, CSQA, OBQA):")
        print("=" * 80)
        for key in ("boolq", "winog", "arce", "arcc", "csqa", "obqa"):
            acc = run_evaluation(
                server.global_model.base_model,
                tokenizer,
                dataset_test_dict[key],
                dataset_name=key,
                batch_size=args.eval_batch_size,
                max_length=args.max_length,
                max_samples=args.max_eval_samples,
                quiet=args.quiet,
            )
            bench_accs[key] = round(acc * 100.0, 2)
            torch.cuda.empty_cache()
        bench_accs["avg"] = round(float(np.mean(list(bench_accs.values()))), 2)
        print(f"  ==> 6-Benchmark Avg Accuracy: {bench_accs['avg']:.2f}%")

    # ---- Personalized Client Evaluation & Variance sigma^2 (Table V & Table VI) ----
    pfl_results = {}
    if args.client_eval and cfg["method"] != "centralized":
        print("\n" + "=" * 80)
        print("Personalized Client Evaluation (PFL Mean Acc & Client Variance sigma^2):")
        print("=" * 80)
        ga, gb = server.get_global_prior()
        client_accs = []
        for idx in range(args.num_clients):
            if len(client_test_datasets[idx]) == 0:
                continue
            clients[idx].train_local(
                model=server.global_model,
                global_weights=best_state,
                server_alpha=ga,
                server_beta=gb,
                epochs=args.client_eval_epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr / 2.0,
                alpha_s=args.alpha_s,
                alpha_p=args.alpha_p,
                alpha_f=cfg["alpha_f"],
                warmup_steps=0,
                base_ratio=args.base_ratio,
                use_variational=cfg["use_variational"],
                use_rff_controller=cfg["use_rff_controller"],
                sparsify=False,
                method=cfg["method"],
                max_batches=args.max_train_batches,
                quiet=True,
            )
            c_loader = DataLoader(
                client_test_datasets[idx], batch_size=args.batch_size, collate_fn=data_collator
            )
            _, c_acc = evaluate_validation_loss(
                server.global_model, c_loader, device, args.max_val_batches, eos_token_id=tokenizer.eos_token_id
            )
            client_accs.append(round(c_acc, 2))
            print(f"  Client {idx:2d} (n_test={len(client_test_datasets[idx]):4d}): {c_acc:.2f}%")
            torch.cuda.empty_cache()

        if client_accs:
            pfl_mean = float(np.mean(client_accs))
            pfl_var = float(np.var(client_accs))
            pfl_results = {
                "client_accuracies": client_accs,
                "pfl_mean_acc": round(pfl_mean, 2),
                "pfl_variance_sigma2": round(pfl_var, 4),
            }
            print(f"  ==> PFL Mean Acc: {pfl_mean:.2f}% | Client Variance sigma^2: {pfl_var:.4f}")

    # ---- Save Structured Eval Trace & Complete Results JSON ----
    with open(eval_trace_path, "w", encoding="utf-8") as ef:
        json.dump(
            {
                "best_round": early_stopping.best_round,
                "best_val_loss": round(early_stopping.val_loss_min, 6),
                "benchmarks": bench_accs,
                "pfl": pfl_results,
            },
            ef,
            indent=2,
            ensure_ascii=False,
        )

    comm_vals = [r["comm_mb"] for r in round_logs if "comm_mb" in r]
    down_vals = [r["downlink_mb"] for r in round_logs if "downlink_mb" in r]
    cross_vals = [r["cross_term_err"] for r in round_logs if "cross_term_err" in r]
    summary = {
        "args": vars(args),
        "resolved_cfg": cfg,
        "model_path": model_path,
        "client_r_max": client_r_max,
        "partition": partition_meta,
        "best_round": early_stopping.best_round,
        "best_val_loss": round(early_stopping.val_loss_min, 6),
        "avg_comm_mb_per_client": round(float(np.mean(comm_vals)), 3) if comm_vals else 0.0,
        "avg_downlink_mb_per_client": round(float(np.mean(down_vals)), 3) if down_vals else 0.0,
        "avg_cross_term_err": round(float(np.mean(cross_vals)), 5) if cross_vals else 0.0,
        "benchmarks": bench_accs,
        "pfl": pfl_results,
        "rounds": round_logs,
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved complete experiment report -> {results_path}")


if __name__ == "__main__":
    main()
