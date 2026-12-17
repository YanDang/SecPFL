import re
import torch


def parse_layer_index(param_name: str, num_layers: int) -> int:
    """Extract Transformer layer index from HuggingFace / PEFT parameter name."""
    match = re.search(r"layers\.(\d+)\.", param_name)
    if match:
        return min(int(match.group(1)), num_layers - 1)
    return -1


def canonical_lora_slot(param_name: str) -> str:
    """
    Map paired LoRA A / B parameter names to a single canonical adapter slot key.
    E.g., '...layers.0.self_attn.q_proj.lora_A.default.weight' and
          '...layers.0.self_attn.q_proj.lora_B.default.weight'
    both map to '...layers.0.self_attn.q_proj'.
    """
    if ".lora_A." in param_name:
        return param_name.split(".lora_A.")[0]
    if ".lora_B." in param_name:
        return param_name.split(".lora_B.")[0]
    return param_name


def select_active_ranks_for_layer(
    kappa_l: torch.Tensor,
    base_ratio: float = 0.25,
    r_max: int = None,
    adaptive_threshold: float = None,
) -> list:
    """
    Budget-constrained variational rank selection (Paper C2.1):
      r_tilde_{k,l} = min(r_stat(kappa_{k,l}), r_max^{(k)})
      I_{k,l} = Top-r_tilde_{k,l}(kappa_{k,l})

    Args:
        kappa_l: 1D tensor of shape [R] (variational importance per rank).
        base_ratio: baseline target fraction of ranks if adaptive_threshold is None.
        r_max: optional hard client hardware rank cap r_max^{(k)}.
        adaptive_threshold: optional relative threshold on normalized kappa (e.g., 0.5 * mean).
    Returns:
        Sorted list of active rank indices in [0, R-1].
    """
    rank_size = int(kappa_l.shape[0])
    k_base = max(int(round(rank_size * base_ratio)), 1)

    if adaptive_threshold is not None:
        thresh = float(adaptive_threshold) * float(kappa_l.float().mean().item())
        r_stat = int((kappa_l.float() >= thresh).sum().item())
        r_stat = max(1, min(r_stat, k_base))
    else:
        r_stat = k_base

    if r_max is not None:
        r_tilde = max(1, min(r_stat, int(r_max), rank_size))
    else:
        r_tilde = max(1, min(r_stat, rank_size))

    _, top_indices = torch.topk(kappa_l.float(), r_tilde)
    return sorted(top_indices.cpu().tolist())


def dynamic_sparsification_with_kappa(
    delta_params,
    kappa,
    base_ratio=0.25,
    r_max=None,
    adaptive_threshold=None,
):
    """
    Rank-aligned dynamic sparsification:
    Both lora_A (rows) and lora_B (columns) in the same layer share the exact same
    active rank index set I_{k,l} = Top-r_tilde(eff_kappa_{k,l}), where eff_kappa_{k,l}
    combines the variational importance kappa_{k,l} with the observed paired rank update
    energy ||Delta B_{l,i}||_2 * ||Delta A_{l,i}||_2 (posterior ARD rank importance).
    """
    sparse_delta = {}
    masks = {}
    layer_active_cache = {}

    # Pre-compute per-layer rank update energy from paired (lora_A, lora_B) deltas
    slot_pairs = {}
    for name, delta in delta_params.items():
        if "lora_A" in name:
            slot_pairs.setdefault(canonical_lora_slot(name), {})["A"] = (name, delta)
        elif "lora_B" in name:
            slot_pairs.setdefault(canonical_lora_slot(name), {})["B"] = (name, delta)

    layer_energy_sum = {}
    layer_energy_cnt = {}
    for slot, pair in slot_pairs.items():
        if "A" not in pair or "B" not in pair:
            continue
        name_a, dA = pair["A"]
        _, dB = pair["B"]
        layer_idx = parse_layer_index(name_a, kappa.shape[0])
        a_norm = torch.norm(dA.float(), p=2, dim=1)  # [R]
        b_norm = torch.norm(dB.float(), p=2, dim=0)  # [R]
        energy = a_norm * b_norm + 1e-3 * (a_norm + b_norm)
        energy_cpu = energy.detach().cpu()
        if layer_idx not in layer_energy_sum:
            layer_energy_sum[layer_idx] = energy_cpu
            layer_energy_cnt[layer_idx] = 1
        else:
            layer_energy_sum[layer_idx] = layer_energy_sum[layer_idx] + energy_cpu
            layer_energy_cnt[layer_idx] += 1

    for name, delta in delta_params.items():
        if "lora_B" in name or "lora_A" in name:
            layer_idx = parse_layer_index(name, kappa.shape[0])
            if layer_idx not in layer_active_cache:
                kappa_l = (kappa[layer_idx] if layer_idx >= 0 else kappa.mean(dim=0)).float().cpu()
                if layer_idx in layer_energy_sum:
                    mean_energy = layer_energy_sum[layer_idx] / float(layer_energy_cnt[layer_idx])
                    e_avg = float(mean_energy.mean().item())
                    if e_avg > 1e-12:
                        rel_energy = mean_energy / (e_avg + 1e-8)
                        eff_kappa_l = kappa_l * (rel_energy + 0.1)
                    else:
                        eff_kappa_l = kappa_l
                else:
                    eff_kappa_l = kappa_l
                layer_active_cache[layer_idx] = select_active_ranks_for_layer(
                    eff_kappa_l,
                    base_ratio=base_ratio,
                    r_max=r_max,
                    adaptive_threshold=adaptive_threshold,
                )
            top_rank_indices = layer_active_cache[layer_idx]
            idx_tensor = torch.tensor(top_rank_indices, device=delta.device, dtype=torch.long)

            mask = torch.zeros_like(delta)
            if "lora_B" in name:
                # lora_B: [d, r], rank on dim 1
                mask[:, idx_tensor] = 1.0
            else:
                # lora_A: [r, e], rank on dim 0
                mask[idx_tensor, :] = 1.0

            sparse_delta[name] = delta * mask
            masks[name] = mask
        else:
            sparse_delta[name] = delta
            masks[name] = torch.ones_like(delta)

    return sparse_delta, masks


class ErrorCompensationBuffer:
    """Per-parameter local error-feedback residual buffer (stores both pruned & locally retained ranks)."""

    def __init__(self):
        self.buffer = {}

    def update(self, param_name, error):
        self.buffer[param_name] = error.detach().cpu()

    def add(self, param_name, extra_error):
        extra_cpu = extra_error.detach().cpu()
        if param_name in self.buffer:
            self.buffer[param_name] = self.buffer[param_name] + extra_cpu
        else:
            self.buffer[param_name] = extra_cpu

    def get(self, param_name, device):
        if param_name in self.buffer:
            return self.buffer[param_name].to(device)
        return None

    def clear(self):
        self.buffer.clear()


def compute_sparse_update_with_error_feedback(
    model,
    initial_state,
    kappa,
    error_buffer,
    base_ratio=0.25,
    r_max=None,
    adaptive_threshold=None,
    include_controller=True,
):
    """
    Compute rank-aligned sparse LoRA updates + dense controller updates with error feedback.
    Returns:
        sparse_updates: dict[name -> cpu tensor]
        error_buffer: updated ErrorCompensationBuffer
        active_ranks_by_slot: dict[canonical_slot -> set[int]]
    """
    raw_deltas = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if (not include_controller) and ("strategy_mlp" in name or "rff_projector" in name or "variational_estimator" in name):
                continue
            if name not in initial_state:
                continue
            delta = param.data - initial_state[name].to(param.device)
            prev_error = error_buffer.get(name, param.device)
            if prev_error is not None:
                delta = delta + prev_error
            raw_deltas[name] = delta

        sparse_dict, selected_masks = dynamic_sparsification_with_kappa(
            raw_deltas,
            kappa,
            base_ratio=base_ratio,
            r_max=r_max,
            adaptive_threshold=adaptive_threshold,
        )

        sparse_updates = {}
        active_ranks_by_slot = {}
        for name, delta in raw_deltas.items():
            sparse_delta = sparse_dict[name]
            residual = delta - sparse_delta
            error_buffer.update(name, residual)
            sparse_updates[name] = sparse_delta.detach().cpu()

            if "lora_A" in name:
                slot = canonical_lora_slot(name)
                active_mask = selected_masks[name].bool().any(dim=1)  # Top-m indices, including zero-valued A rows
                indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1).cpu().tolist()
                if isinstance(indices, int):
                    indices = [indices]
                active_ranks_by_slot[slot] = set(indices)

    return sparse_updates, error_buffer, active_ranks_by_slot


def partition_shared_and_local_updates(sparse_updates, shared_ranks_by_slot, error_buffer):
    r"""
    Strict Zero-Plaintext Privacy Boundary (Paper C3.1, Table I):
      - Ranks in I_k^{shr} = I_k ∩ I_{>=tau}: kept in upload payload (to be masked in Z_{2^32}).
      - Ranks in I_k^{loc} = I_k \ I_{>=tau}: zeroed from upload payload and returned to
        local ErrorCompensationBuffer (NEVER uploaded in plaintext!).
    """
    upload_updates = {}
    retained_count = 0
    shared_count = 0

    for name, tensor in sparse_updates.items():
        if "lora_A" in name or "lora_B" in name:
            slot = canonical_lora_slot(name)
            allowed_ranks = shared_ranks_by_slot.get(slot, set())

            kept = torch.zeros_like(tensor)
            local_only = tensor.clone()

            if allowed_ranks:
                idx = torch.tensor(sorted(allowed_ranks), dtype=torch.long)
                if "lora_A" in name:
                    kept[idx, :] = tensor[idx, :]
                    local_only[idx, :] = 0
                else:
                    kept[:, idx] = tensor[:, idx]
                    local_only[:, idx] = 0

            # Return non-shared ranks to local error buffer (zero plaintext leakage!)
            if local_only.count_nonzero().item() > 0:
                error_buffer.add(name, local_only)
                retained_count += int(local_only.count_nonzero().item())
            shared_count += int(kept.count_nonzero().item())
            upload_updates[name] = kept
        else:
            # Controller params (strategy_mlp, rff_projector) are uploaded encrypted via Cipher_{k,ctrl}
            upload_updates[name] = tensor.clone()

    return upload_updates, {"shared_nz": shared_count, "locally_retained_nz": retained_count}


def compute_sparsity_statistics(sparse_updates):
    total_params = 0
    nonzero_params = 0
    for param in sparse_updates.values():
        total_params += param.numel()
        nonzero_params += param.count_nonzero().item()
    sparsity_ratio = 1.0 - (nonzero_params / max(total_params, 1))
    return {
        "total_params": total_params,
        "nonzero_params": nonzero_params,
        "sparsity_ratio": sparsity_ratio,
        "compression_ratio": total_params / max(nonzero_params, 1),
    }
