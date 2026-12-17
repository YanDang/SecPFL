"""
End-to-End Wall-Clock Computational Overhead Breakdown for SecPFL (C2.2).

Quantifies exact CUDA-synchronized per-round wall-clock costs on Llama-3.2-3B & Mistral-7B:
  1. Dense LoRA baseline (FedIT: forward + backward + AdamW, no controller)
  2. SecPFL full forward/backward overhead breakdown:
       - Base LLM + LoRA compute
       - Hidden-state extraction + RFF projection + Strategy MLP
       - Variational Gamma sampling + Smooth-L1 + KL loss
       - Dynamic rank-aligned sparsification + error-feedback buffer
       - Real Z_{2^32} cryptographic masking (ECDH + AES-256-CTR + Shamir SSS)
  3. End-to-end round latency (Local Compute + Network Uplink/Downlink at 10 / 50 / 100 Mbps)
     Sensitivity model with fixed payloads, not a network measurement.

Outputs go to $SECPFL_EXP_ROOT/wallclock_profile (default ./experiments/wallclock_profile).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoTokenizer, DataCollatorForSeq2Seq

REPO_ROOT = Path(__file__).resolve().parents[1]
# Use the same protocol and latency helper as the server's reference profile.
sys.path[:0] = [str(REPO_ROOT / "cpu_reference"), str(REPO_ROOT / "src")]
from capfl_dynamic_sparsification import (
    ErrorCompensationBuffer,
    compute_sparse_update_with_error_feedback,
)
from capfl_integrated_model import LlamaWithCAFLHead, default_lora_alpha_for_model
from capfl_variational import compute_smooth_l1_loss, extract_lora_B_matrices
from main import MODEL_ALIASES, preprocess_datasets, set_all_seeds
from secagg_protocol import SecPFLCryptoOrchestrator
from round_audit import latency


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def profile_backbone(model_alias: str, num_batches: int = 80, seed: int = 42):
    set_all_seeds(seed)
    model_path = MODEL_ALIASES[model_alias]
    is_mistral = "mistral" in model_alias.lower()
    bs = 4 if is_mistral else 8
    lr = 1.0e-5 if is_mistral else 5.0e-5
    lora_alpha = default_lora_alpha_for_model(model_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)

    train_ds, _, _, _ = preprocess_datasets(tokenizer, max_length=512, seed=seed)
    drop_cols = [c for c in ("legacy_label", "semantic_text") if c in train_ds.column_names]
    clean_ds = train_ds.remove_columns(drop_cols) if drop_cols else train_ds
    subset = clean_ds.select(range(min(len(clean_ds), (num_batches + 5) * bs)))
    loader = DataLoader(subset, batch_size=bs, shuffle=False, collate_fn=collator)
    batches = list(loader)
    warmup_batches = batches[:5]
    meas_batches = batches[5 : 5 + num_batches]

    hf_cfg = AutoConfig.from_pretrained(model_path)
    hidden_size = int(hf_cfg.hidden_size)
    num_layers = int(hf_cfg.num_hidden_layers)

    model = LlamaWithCAFLHead(
        model_path=model_path,
        llm_last_size=hidden_size,
        num_lora_layers=num_layers,
        lora_rank=32,
        mlp_hidden_dim=256,
        rff_dim_out=256,
        dtype=dtype,
        lora_alpha=lora_alpha,
        device=str(device),
    )

    lora_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and ("lora_A" in n or "lora_B" in n)
    ]
    ctrl_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and ("strategy_mlp" in n or "rff_projector" in n)
    ]
    lora_B_list = extract_lora_B_matrices(model)
    server_alpha = torch.ones((num_layers, 32), device=device)
    server_beta = torch.ones((num_layers, 32), device=device)

    # ---- Phase A: Standard Dense LoRA (FedIT, no RFF/MLP/variational) ----
    opt_base = optim.AdamW(lora_params, lr=lr, weight_decay=0.01)
    model.train()
    for b in warmup_batches:
        opt_base.zero_grad()
        out = model(
            input_ids=b["input_ids"].to(device),
            attention_mask=b["attention_mask"].to(device),
            labels=b["labels"].to(device),
            return_variational_params=False,
        )
        out["loss"].backward()
        opt_base.step()
    _sync(device)

    t_base_fwd = 0.0
    t_base_bwd = 0.0
    for b in meas_batches:
        ids = b["input_ids"].to(device)
        mask = b["attention_mask"].to(device)
        lbls = b["labels"].to(device)
        opt_base.zero_grad()
        _sync(device)
        t0 = time.perf_counter()
        out = model(input_ids=ids, attention_mask=mask, labels=lbls, return_variational_params=False)
        _sync(device)
        t1 = time.perf_counter()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
        opt_base.step()
        _sync(device)
        t2 = time.perf_counter()
        t_base_fwd += t1 - t0
        t_base_bwd += t2 - t1

    base_total_s = t_base_fwd + t_base_bwd

    # ---- Phase B: SecPFL (with RFF + MLP + Variational Smooth-L1/KL + FedProx) ----
    opt_sec = optim.AdamW(
        [{"params": ctrl_params, "lr": lr * 100.0}, {"params": lora_params, "lr": lr}],
        lr=lr,
        weight_decay=0.01,
    )
    init_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    for b in warmup_batches:
        opt_sec.zero_grad()
        out = model(
            input_ids=b["input_ids"].to(device),
            attention_mask=b["attention_mask"].to(device),
            labels=b["labels"].to(device),
            return_variational_params=True,
        )
        a_b, b_b = out["variational_params"]
        k_s = model.variational_estimator.sample_kappa(a_b.mean(0), b_b.mean(0))
        vl = 2e-4 * compute_smooth_l1_loss(lora_B_list, k_s) + 5e-4 * model.variational_estimator.compute_kl_divergence(
            a_b.mean(0), b_b.mean(0), server_alpha, server_beta
        )
        (out["loss"] + vl).backward()
        opt_sec.step()
    _sync(device)

    t_sec_fwd_ctrl = 0.0
    t_sec_var = 0.0
    t_sec_bwd = 0.0
    t_rff_mlp_only = 0.0
    last_a, last_b = None, None

    for b in meas_batches:
        ids = b["input_ids"].to(device)
        mask = b["attention_mask"].to(device)
        lbls = b["labels"].to(device)
        opt_sec.zero_grad()
        _sync(device)
        t0 = time.perf_counter()
        out = model(input_ids=ids, attention_mask=mask, labels=lbls, return_variational_params=True)
        _sync(device)
        t1 = time.perf_counter()

        # Isolate pure RFF + Strategy MLP forward pass on a matching pooled hidden vector
        with torch.no_grad():
            dummy_h = torch.randn((ids.size(0), num_layers * 2), device=device, dtype=dtype)
            _sync(device)
            tr0 = time.perf_counter()
            rff_f = model.rff_projector(dummy_h)
            _ = model.strategy_mlp(rff_f)
            _sync(device)
            t_rff_mlp_only += time.perf_counter() - tr0

        a_b, b_b = out["variational_params"]
        va = a_b.mean(dim=0)
        vb = b_b.mean(dim=0)
        last_a, last_b = va.detach().cpu(), vb.detach().cpu()
        k_s = model.variational_estimator.sample_kappa(va, vb)
        sl1 = compute_smooth_l1_loss(lora_B_list, k_s, delta=0.1)
        kl = model.variational_estimator.compute_kl_divergence(va, vb, server_alpha, server_beta)
        vl = 2e-4 * sl1 + 5e-4 * kl
        _sync(device)
        t2 = time.perf_counter()

        (out["loss"] + vl).backward()
        torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(ctrl_params, max_norm=1.0)
        opt_sec.step()
        _sync(device)
        t3 = time.perf_counter()

        t_sec_fwd_ctrl += t1 - t0
        t_sec_var += t2 - t1
        t_sec_bwd += t3 - t2

    # ---- Phase C: Rank-Aligned Sparsification + Error Feedback ----
    err_buf = ErrorCompensationBuffer()
    kappa = last_a / (last_b + 1e-8)
    _sync(device)
    ts0 = time.perf_counter()
    sparse_upd, err_buf, active_ranks = compute_sparse_update_with_error_feedback(
        model=model,
        initial_state=init_state,
        kappa=kappa,
        error_buffer=err_buf,
        base_ratio=0.4375 if is_mistral else 0.3125,
        include_controller=True,
    )
    _sync(device)
    t_sparsify = time.perf_counter() - ts0

    # ---- Phase D: Real Z_{2^32} SecAgg (5 active clients, k_deg=4, tau=3) ----
    crypto = SecPFLCryptoOrchestrator(tau=3, k_deg=4, t_rec=2)
    sparse_upd.update({"prior.alpha":last_a, "prior.beta":last_b})
    active_by_c = {i: active_ranks for i in range(5)}
    upds_by_c = {i: sparse_upd for i in range(5)}
    sizes_by_c = {i: 1200 for i in range(5)}

    tc0 = time.perf_counter()
    p1 = crypto.discover_shared_ranks_and_graphs(active_by_c, round_idx=0)
    _, sec_stats = crypto.mask_and_aggregate_round(
        round_idx=0,
        client_updates_by_id=upds_by_c,
        client_data_sizes=sizes_by_c,
        identities=None,
        phase1_info=p1,
        surviving_clients=[0, 1, 2, 3, 4],
    )
    t_secagg_all5 = time.perf_counter() - tc0
    t_secagg_per_client = t_secagg_all5 / 5.0

    # Scale per-batch compute to a typical client local epoch (1,200 samples -> 150 batches for Llama-3B, 300 for Mistral-7B)
    typical_batches = 300 if is_mistral else 150
    scale = typical_batches / float(len(meas_batches))

    base_epoch_s = base_total_s * scale
    sec_fwd_s = t_sec_fwd_ctrl * scale
    sec_var_s = t_sec_var * scale
    sec_bwd_s = t_sec_bwd * scale
    rff_mlp_s = t_rff_mlp_only * scale
    sec_train_s = sec_fwd_s + sec_var_s + sec_bwd_s
    sec_local_total_s = sec_train_s + t_sparsify + t_secagg_per_client

    overhead_s = sec_local_total_s - base_epoch_s
    overhead_pct = (overhead_s / max(base_epoch_s, 1e-6)) * 100.0

    # Communication latency comparison (bidirectional uplink + downlink in MiB -> seconds at 10/50/100 Mbps)
    # Synced to final 3-seed Main Table communication volumes (Llama-3.2-3B: 7.97 MiB, Mistral-7B: 17.86 MiB)
    dense_mib = 52.00 if is_mistral else 35.00
    secpfl_mib = 17.86 if is_mistral else 7.97
    secpfl_down = 54.54 if is_mistral else 37.29
    net_table = {}
    for bw_mbps in (10, 50, 100):
        # Main comparison assumes full FP32 state downlink.
        t_net_dense = latency(0, dense_mib, dense_mib, bw_mbps)
        t_net_secpfl = latency(0, secpfl_mib, secpfl_down, bw_mbps)
        symmetric_net = latency(0, secpfl_mib, secpfl_mib, bw_mbps)
        symmetric_total = sec_local_total_s + symmetric_net
        e2e_dense = base_epoch_s + t_net_dense
        e2e_secpfl = sec_local_total_s + t_net_secpfl
        net_table[f"{bw_mbps}Mbps"] = {
            "symmetric_network_s": round(symmetric_net, 2),
            "symmetric_total_s": round(symmetric_total, 2),
            "symmetric_speedup": round(e2e_dense / symmetric_total, 3),
            "net_dense_s": round(t_net_dense, 2),
            "net_secpfl_s": round(t_net_secpfl, 2),
            "e2e_dense_s": round(e2e_dense, 2),
            "e2e_secpfl_s": round(e2e_secpfl, 2),
            "net_saving_s": round(t_net_dense - t_net_secpfl, 2),
            "e2e_speedup": round(e2e_dense / max(e2e_secpfl, 1e-6), 3),
        }

    del model
    torch.cuda.empty_cache()

    return {
        "backbone": "Mistral-7B" if is_mistral else "Llama-3.2-3B",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "batch_size": bs,
        "measured_batches": len(meas_batches),
        "typical_epoch_batches": typical_batches,
        "base_lora_epoch_s": round(base_epoch_s, 2),
        "secpfl_fwd_with_ctrl_s": round(sec_fwd_s, 2),
        "secpfl_rff_mlp_pure_s": round(rff_mlp_s, 3),
        "secpfl_variational_loss_s": round(sec_var_s, 2),
        "secpfl_bwd_opt_s": round(sec_bwd_s, 2),
        "secpfl_sparsify_s": round(t_sparsify, 3),
        "secpfl_secagg_per_client_s": round(t_secagg_per_client, 3),
        "secpfl_local_total_s": round(sec_local_total_s, 2),
        "local_overhead_s": round(overhead_s, 2),
        "local_overhead_pct": round(overhead_pct, 2),
        "dense_comm_mib": dense_mib,
        "secpfl_upload_mib": secpfl_mib,
        "secpfl_full_download_mib": secpfl_down,
        "end_to_end_by_bandwidth": net_table,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="llama3b,mistral7b", help="Comma-separated backbone aliases")
    p.add_argument("--gpu", type=str, default="0")
    p.add_argument("--batches", type=int, default=60)
    args = p.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not models or any(m not in MODEL_ALIASES for m in models) or args.batches < 1:
        p.error("use llama3b and/or mistral7b and a positive batch count")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    out_dir = Path(os.environ.get("SECPFL_EXP_ROOT", REPO_ROOT / "experiments")) / "wallclock_profile"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for m in models:
        print(f"\nProfiling {m} on GPU {args.gpu} ({args.batches} measured batches)...")
        r = profile_backbone(m, num_batches=args.batches)
        results.append(r)
        print(json.dumps(r, indent=2))

    with open(out_dir / "wallclock_profile_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    md = [
        "# SecPFL End-to-End Wall-Clock Overhead Breakdown (C2.2)",
        "",
        "## Local Compute Breakdown per Client Round (1,200 Local Samples)",
        "| Backbone | GPU | FedIT Dense (s) | RFF+MLP Pure (s) | Var. Loss (s) | Sparsify+EF (s) | SecAgg Mask (s) | SecPFL Local Total (s) | Local Overhead |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md.append(
            f"| {r['backbone']} | {r['gpu']} | {r['base_lora_epoch_s']:.2f} | "
            f"{r['secpfl_rff_mlp_pure_s']:.3f} | {r['secpfl_variational_loss_s']:.2f} | "
            f"{r['secpfl_sparsify_s']:.3f} | {r['secpfl_secagg_per_client_s']:.3f} | "
            f"{r['secpfl_local_total_s']:.2f} | +{r['local_overhead_s']:.2f}s (+{r['local_overhead_pct']:.1f}%) |"
        )
    md += [
        "",
        "## Table X(b) modeled round latency",
        "",
        "Transfer time in seconds is 8.388608 × (upload MiB + download MiB) / Mbps.",
        "The symmetric estimate sets the download equal to the upload.",
        "",
        "| Backbone | Scenario | Link | Up (MiB) | Down (MiB) | Transfer (s) | Total (s) | Speedup vs FedIT |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        dense, up = r["dense_comm_mib"], r["secpfl_upload_mib"]
        for bw, vals in r["end_to_end_by_bandwidth"].items():
            for scenario, upload, download, net, total, speedup in [
                ("FedIT", dense, dense, vals["net_dense_s"], vals["e2e_dense_s"], 1.0),
                ("Full download", up, r["secpfl_full_download_mib"], vals["net_secpfl_s"],
                 vals["e2e_secpfl_s"], vals["e2e_speedup"]),
                ("Symmetric estimate", up, up, vals["symmetric_network_s"],
                 vals["symmetric_total_s"], vals["symmetric_speedup"]),
            ]:
                md.append(
                    f"| {r['backbone']} | {scenario} | {bw} | {upload:.2f} | {download:.2f} | "
                    f"{net:.2f} | {total:.2f} | {speedup:.2f}× |"
                )

    with open(out_dir / "wallclock_profile_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\nSaved wall-clock report to {out_dir / 'wallclock_profile_report.md'}")


if __name__ == "__main__":
    main()
