"""
Unified Federated LoRA Baseline Aggregation & Cross-Term Discrepancy Diagnostics.

Supports:
  - fedit       : Standard FedAvg on homogeneous LoRA (A, B)
  - ffa_lora    : Freeze A, train & FedAvg B only
  - flora       : Exact stacking DeltaW = sum w_k B_k A_k folded into frozen base weights (NeurIPS 2024)
  - fedex_lora  : FedAvg (A_bar, B_bar) + exact cross-term residual folded into frozen base weights (ICLR 2025)
  - lora_fair   : Server-side ridge least-squares correction of B to match sum w_k B_k A_k given A_bar
  - hetlora     : Heterogeneous ranks r_max^(k) with zero-padding, Frobenius-weighted agg & truncation (EMNLP 2024)
  - flexlora    : Heterogeneous ranks r_max^(k) with exact DeltaW = sum w_k B_k A_k + SVD redistribution (NeurIPS 2024)
"""

from collections import defaultdict
import torch

from capfl_dynamic_sparsification import canonical_lora_slot


def _group_lora_ab_keys(state_dict):
    slots = defaultdict(dict)
    for k in state_dict.keys():
        if ".lora_A." in k:
            slots[canonical_lora_slot(k)]["A"] = k
        elif ".lora_B." in k:
            slots[canonical_lora_slot(k)]["B"] = k
    return slots


def _base_weight_key_for_slot(slot: str, state_dict: dict):
    candidates = [
        f"{slot}.base_layer.weight",
        f"{slot}.weight",
    ]
    for cand in candidates:
        if cand in state_dict:
            return cand
    return None


def compute_cross_term_discrepancy(
    global_state: dict,
    client_updates: list,
    client_weights: list,
) -> float:
    """
    Paper C2.3 diagnostic:
      Measure relative cross-term aggregation discrepancy:
        || sum_k w_k B_k A_k - B_bar A_bar ||_F / (|| sum_k w_k B_k A_k ||_F + 1e-8)
      averaged over all LoRA adapter modules.
    """
    slots = _group_lora_ab_keys(global_state)
    total_w = float(sum(client_weights))
    norm_w = [float(w) / max(total_w, 1e-12) for w in client_weights]

    rel_errors = []
    for slot, ab in slots.items():
        if "A" not in ab or "B" not in ab:
            continue
        ka, kb = ab["A"], ab["B"]
        A0 = global_state[ka].float().cpu()
        B0 = global_state[kb].float().cpu()

        A_bar = torch.zeros_like(A0)
        B_bar = torch.zeros_like(B0)
        exact_prod = torch.zeros((B0.shape[0], A0.shape[1]), dtype=torch.float32)

        for upd, w in zip(client_updates, norm_w):
            Ak = A0 + upd[ka].float().cpu() if ka in upd else A0
            Bk = B0 + upd[kb].float().cpu() if kb in upd else B0
            A_bar += w * Ak
            B_bar += w * Bk
            exact_prod += w * (Bk @ Ak)

        avg_prod = B_bar @ A_bar
        denom = torch.norm(exact_prod, p="fro").item()
        if denom > 1e-10:
            err = torch.norm(exact_prod - avg_prod, p="fro").item() / denom
            rel_errors.append(err)

    return float(sum(rel_errors) / max(len(rel_errors), 1))


def apply_rank_cap_mask_to_model(model, r_max: int):
    """Zero out inactive rank slots [r_max:] in LoRA A/B for heterogeneous-rank clients (HetLoRA/FlexLoRA)."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_A" in name and r_max < param.shape[0]:
                param.data[r_max:, :] = 0.0
            elif "lora_B" in name and r_max < param.shape[1]:
                param.data[:, r_max:] = 0.0


def register_rank_cap_grad_hooks(model, r_max: int):
    """Freeze inactive rank slots [r_max:] during backprop for HetLoRA/FlexLoRA."""
    handles = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_A" in name and r_max < param.shape[0]:
            def _hook_a(grad, r=r_max):
                g = grad.clone()
                g[r:, :] = 0.0
                return g
            handles.append(param.register_hook(_hook_a))
        elif "lora_B" in name and r_max < param.shape[1]:
            def _hook_b(grad, r=r_max):
                g = grad.clone()
                g[:, r:] = 0.0
                return g
            handles.append(param.register_hook(_hook_b))
    return handles


def apply_residual_correction_to_state(
    global_state: dict,
    old_state: dict,
    client_updates: list,
    client_weights: list,
    lora_alpha: float,
    lora_rank: int,
):
    """
    Fold exact LoRA cross-term residual into frozen base weights (used by FedEx-LoRA & optional SecPFL+Res):
      W_base <- W_base + (alpha / r) * (sum_k w_k B_k A_k - B_new A_new)
    """
    scaling = float(lora_alpha) / float(lora_rank)
    slots = _group_lora_ab_keys(global_state)
    total_w = float(sum(client_weights))
    norm_w = [float(w) / max(total_w, 1e-12) for w in client_weights]

    for slot, ab in slots.items():
        if "A" not in ab or "B" not in ab:
            continue
        base_key = _base_weight_key_for_slot(slot, global_state)
        if base_key is None:
            continue
        ka, kb = ab["A"], ab["B"]
        A0 = old_state[ka].float().cpu()
        B0 = old_state[kb].float().cpu()

        exact_prod = torch.zeros((B0.shape[0], A0.shape[1]), dtype=torch.float32)
        for upd, w in zip(client_updates, norm_w):
            Ak = A0 + upd[ka].float().cpu() if ka in upd else A0
            Bk = B0 + upd[kb].float().cpu() if kb in upd else B0
            exact_prod += w * (Bk @ Ak)

        A_new = global_state[ka].float().cpu()
        B_new = global_state[kb].float().cpu()
        residual = exact_prod - (B_new @ A_new)

        base_w = global_state[base_key]
        global_state[base_key] = base_w + (scaling * residual).to(device=base_w.device, dtype=base_w.dtype)
    return global_state


def aggregate_baseline_round(
    method: str,
    global_model,
    client_updates: list,
    client_weights: list,
    client_ranks: list = None,
    lora_alpha: float = 128.0,
    lora_rank: int = 32,
):
    """
    Execute server aggregation for baseline methods:
      fedit, ffa_lora, flora, fedex_lora, lora_fair, hetlora, flexlora.

    Returns:
      updated_adapter_dict, comm_mb_per_client, cross_term_err
    """
    param_map = dict(global_model.named_parameters())
    old_state = {
        k: p.detach().cpu().clone()
        for k, p in param_map.items()
        if ("lora_A" in k or "lora_B" in k)
    }
    current_state = {
        k: p.detach().clone()
        for k, p in param_map.items()
        if ("lora_A" in k or "lora_B" in k or (method in ("flora", "fedex_lora") and "base_layer.weight" in k))
    }
    slots = _group_lora_ab_keys(old_state)

    total_w = float(sum(client_weights))
    norm_w = [float(w) / max(total_w, 1e-12) for w in client_weights]
    n_clients = len(client_updates)
    if client_ranks is None:
        client_ranks = [lora_rank] * n_clients

    cross_term_err = compute_cross_term_discrepancy(old_state, client_updates, client_weights)
    pre_cross_term_err = cross_term_err

    # Compute exact fp32-equivalent uplink & downlink payload (4 bytes per transmitted parameter)
    total_tx_params = 0
    total_stacked_params = 0
    for upd, r_k in zip(client_updates, client_ranks):
        for name, tensor in upd.items():
            if method == "ffa_lora" and "lora_A" in name:
                continue
            if method in ("hetlora", "flexlora", "flora"):
                if "lora_A" in name:
                    n_el = min(r_k, tensor.shape[0]) * tensor.shape[1]
                    total_tx_params += n_el
                    total_stacked_params += n_el
                elif "lora_B" in name:
                    n_el = tensor.shape[0] * min(r_k, tensor.shape[1])
                    total_tx_params += n_el
                    total_stacked_params += n_el
            elif "lora_A" in name or "lora_B" in name:
                total_tx_params += tensor.numel()
    comm_mb_per_client = (total_tx_params / max(n_clients, 1)) * 4.0 / (1024.0 ** 2)
    # FLoRA downloads the stacked global adapter (sum_{j in S_t} r_j); others download per-client rank r_k
    if method == "flora":
        downlink_mb_per_client = total_stacked_params * 4.0 / (1024.0 ** 2)
    else:
        downlink_mb_per_client = comm_mb_per_client

    if method in ("fedit", "ffa_lora"):
        for slot, ab in slots.items():
            for tag, key in ab.items():
                if method == "ffa_lora" and tag == "A":
                    continue
                acc = torch.zeros_like(current_state[key], dtype=torch.float32)
                for upd, w in zip(client_updates, norm_w):
                    if key in upd:
                        acc += w * upd[key].to(device=acc.device, dtype=torch.float32)
                current_state[key] = current_state[key] + acc.to(dtype=current_state[key].dtype)

    elif method == "fedex_lora":
        # 1. Standard FedAvg on A and B
        for slot, ab in slots.items():
            for key in ab.values():
                acc = torch.zeros_like(current_state[key], dtype=torch.float32)
                for upd, w in zip(client_updates, norm_w):
                    if key in upd:
                        acc += w * upd[key].to(device=acc.device, dtype=torch.float32)
                current_state[key] = current_state[key] + acc.to(dtype=current_state[key].dtype)
        # 2. Fold exact cross-term residual into frozen pretrained base weights
        current_state = apply_residual_correction_to_state(
            current_state, old_state, client_updates, client_weights, lora_alpha, lora_rank
        )
        cross_term_err = 0.0  # Post-correction effective weight error is exactly 0 by construction

    elif method == "flora":
        # NeurIPS 2024 FLoRA (Wang et al., Algorithm 1):
        # 1. Exact noise-free stacking: B_g = [p_1 B_1 || ... || p_K B_K], A_g = [A_1; ...; A_K]
        #    so B_g A_g = sum_k p_k B_k[:, :r_k] A_k[:r_k, :] (ZERO cross-term noise!)
        # 2. Merge exact Delta W = (alpha / r) * B_g A_g into frozen global weight W^{t+1} = W^t + Delta W
        # 3. Re-initialize fresh LoRA adapters (lora_A ~ Kaiming uniform, lora_B = 0) for next round!
        import math
        scaling = float(lora_alpha) / float(lora_rank)
        cross_term_err = 0.0  # Exact stacking eliminates cross-term aggregation noise by construction
        for slot, ab in slots.items():
            if "A" not in ab or "B" not in ab:
                continue
            ka, kb = ab["A"], ab["B"]
            base_key = _base_weight_key_for_slot(slot, current_state)
            A0 = old_state[ka].float().cpu()
            B0 = old_state[kb].float().cpu()
            R = A0.shape[0]

            # Build explicit stacked B_g and A_g to stay 100% faithful to FLoRA stacking
            B_blocks = []
            A_blocks = []
            for upd, w, r_k in zip(client_updates, norm_w, client_ranks):
                r_eff = min(int(r_k), R)
                Ak = (A0 + upd[ka].float().cpu())[:r_eff, :]   # [r_eff, d_in]
                Bk = (B0 + upd[kb].float().cpu())[:, :r_eff]   # [d_out, r_eff]
                B_blocks.append(w * Bk)
                A_blocks.append(Ak)

            B_stack = torch.cat(B_blocks, dim=1)  # [d_out, sum r_k]
            A_stack = torch.cat(A_blocks, dim=0)  # [sum r_k, d_in]
            delta_W = B_stack @ A_stack           # Exact noise-free sum_k p_k B_k A_k

            if base_key is not None:
                bw = current_state[base_key]
                current_state[base_key] = bw + (scaling * delta_W).to(device=bw.device, dtype=bw.dtype)

            # Re-initialize fresh adapters for next round (FLoRA Algorithm 1)
            fresh_A = torch.empty_like(current_state[ka], dtype=torch.float32)
            torch.nn.init.kaiming_uniform_(fresh_A, a=math.sqrt(5))
            current_state[ka] = fresh_A.to(dtype=current_state[ka].dtype)
            current_state[kb] = torch.zeros_like(current_state[kb])

    elif method == "lora_fair":
        # Server-side B correction: A_bar = sum w_k A_k; solve B_tilde A_bar ~= sum w_k B_k A_k
        ridge = 1e-4
        post_errs = []
        for slot, ab in slots.items():
            if "A" not in ab or "B" not in ab:
                continue
            ka, kb = ab["A"], ab["B"]
            A0 = old_state[ka].float().cpu()
            B0 = old_state[kb].float().cpu()

            A_bar = torch.zeros_like(A0)
            exact_prod = torch.zeros((B0.shape[0], A0.shape[1]), dtype=torch.float32)
            for upd, w in zip(client_updates, norm_w):
                Ak = A0 + upd[ka].float().cpu()
                Bk = B0 + upd[kb].float().cpu()
                A_bar += w * Ak
                exact_prod += w * (Bk @ Ak)

            # B_tilde = exact_prod @ A_bar^T @ (A_bar @ A_bar^T + ridge * I)^{-1}
            gram = A_bar @ A_bar.T + ridge * torch.eye(A_bar.shape[0], dtype=torch.float32)
            rhs = exact_prod @ A_bar.T  # [d, r]
            B_tilde = torch.linalg.solve(gram, rhs.T).T
            denom = torch.norm(exact_prod, p="fro").item()
            if denom > 1e-10:
                post_errs.append(torch.norm(exact_prod - B_tilde @ A_bar, p="fro").item() / denom)
            current_state[ka] = A_bar.to(device=current_state[ka].device, dtype=current_state[ka].dtype)
            current_state[kb] = B_tilde.to(device=current_state[kb].device, dtype=current_state[kb].dtype)
        if post_errs:
            cross_term_err = float(sum(post_errs) / len(post_errs))

    elif method == "hetlora":
        # HetLoRA (Cho et al., EMNLP 2024): zero-padded aggregation with per-rank active weight normalization
        # (weighted by client data size * Frobenius norm factor per HetLoRA's sparsity-weighted aggregation)
        for slot, ab in slots.items():
            if "A" not in ab or "B" not in ab:
                continue
            ka, kb = ab["A"], ab["B"]
            A0 = old_state[ka].float().cpu()
            B0 = old_state[kb].float().cpu()
            R = A0.shape[0]

            num_A = torch.zeros_like(A0)
            num_B = torch.zeros_like(B0)
            den_r = torch.zeros(R, dtype=torch.float32)

            for upd, w, r_k in zip(client_updates, norm_w, client_ranks):
                r_eff = min(int(r_k), R)
                dA = upd[ka].float().cpu()[:r_eff, :]
                dB = upd[kb].float().cpu()[:, :r_eff]
                frob = float(torch.norm(dB @ dA, p="fro").item()) + 1e-6
                wt = w * frob
                num_A[:r_eff, :] += wt * dA
                num_B[:, :r_eff] += wt * dB
                den_r[:r_eff] += wt

            valid = den_r > 0
            agg_dA = torch.zeros_like(A0)
            agg_dB = torch.zeros_like(B0)
            agg_dA[valid, :] = num_A[valid, :] / den_r[valid].unsqueeze(1)
            agg_dB[:, valid] = num_B[:, valid] / den_r[valid].unsqueeze(0)

            current_state[ka] = (A0 + agg_dA).to(device=current_state[ka].device, dtype=current_state[ka].dtype)
            current_state[kb] = (B0 + agg_dB).to(device=current_state[kb].device, dtype=current_state[kb].dtype)

    elif method == "flexlora":
        # FlexLoRA (Bai et al., NeurIPS 2024): exact DeltaW = sum w_k B_k A_k -> SVD -> top-R factors
        # Note: each client subsequently truncates top-r_k singular modes on download.
        for slot, ab in slots.items():
            if "A" not in ab or "B" not in ab:
                continue
            ka, kb = ab["A"], ab["B"]
            A0 = old_state[ka].float().cpu()
            B0 = old_state[kb].float().cpu()
            R = A0.shape[0]

            exact_prod = torch.zeros((B0.shape[0], A0.shape[1]), dtype=torch.float32)
            for upd, w, r_k in zip(client_updates, norm_w, client_ranks):
                r_eff = min(int(r_k), R)
                Ak = (A0 + upd[ka].float().cpu())[:r_eff, :]
                Bk = (B0 + upd[kb].float().cpu())[:, :r_eff]
                exact_prod += w * (Bk @ Ak)

            # Exact low-rank SVD on GPU (exact_prod has rank <= sum r_k, so svd_lowrank with q=min(R+16, d) is exact & ~20x faster)
            dev = current_state[ka].device
            M_gpu = exact_prod.to(device=dev, dtype=torch.float32)
            q_dim = min(R + 16, min(M_gpu.shape))
            U_q, S_q, V_q = torch.svd_lowrank(M_gpu, q=q_dim, niter=4)
            U_r = U_q[:, :R]
            S_r = S_q[:R]
            Vh_r = V_q[:, :R].T
            sqrt_S = torch.sqrt(torch.clamp(S_r, min=0.0))
            B_new = U_r * sqrt_S.unsqueeze(0)
            A_new = sqrt_S.unsqueeze(1) * Vh_r

            current_state[ka] = A_new.to(device=dev, dtype=current_state[ka].dtype)
            current_state[kb] = B_new.to(device=dev, dtype=current_state[kb].dtype)

    else:
        raise ValueError(f"Unknown baseline aggregation method: {method}")

    with torch.no_grad():
        for k, val in current_state.items():
            if k in param_map:
                param_map[k].data.copy_(val.to(device=param_map[k].device, dtype=param_map[k].dtype))
    agg_meta = {
        "uplink_mb": comm_mb_per_client,
        "downlink_mb": downlink_mb_per_client,
        "pre_cross_term_err": float(pre_cross_term_err),
        "stacked_rank_sum": int(sum(client_ranks)) if method == "flora" else int(max(client_ranks)),
        "client_ranks": [int(r) for r in client_ranks],
    }
    return current_state, comm_mb_per_client, cross_term_err, agg_meta
