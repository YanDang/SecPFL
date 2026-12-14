import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from capfl_dynamic_sparsification import (
    ErrorCompensationBuffer,
    canonical_lora_slot,
    compute_sparse_update_with_error_feedback,
)
from capfl_variational import compute_smooth_l1_loss, extract_lora_B_matrices
from baselines import apply_rank_cap_mask_to_model, register_rank_cap_grad_hooks
from secagg_protocol import ClientCryptoIdentity


class CAFLClient:
    """
    SecPFL / CA-PFL & Baseline Unified Client.
    Supports:
      - Feature-driven variational warm-up (updating both strategy_mlp AND rff_projector)
      - Variational Smooth-L1 + Gamma KL + FedProx local training
      - Ablation switches (use_variational, use_rff_controller)
      - Hard client hardware rank cap r_max^{(k)} (for Budget-Aware SecPFL, HetLoRA, FlexLoRA)
      - Rank-aligned sparsification + ErrorCompensationBuffer (including strict local retention I_k^{loc})
      - Real SECP256R1 ECDH identity for Z_{2^32} SecAgg
    """

    def __init__(self, client_id, dataset, collate_fn, device="cuda", r_max=None):
        self.client_id = int(client_id)
        self.dataset = dataset
        self.data_collator = collate_fn
        self.device = device
        self.r_max = r_max
        self.global_step = 0
        self.error_buffer = ErrorCompensationBuffer()
        self.crypto_identity = ClientCryptoIdentity(self.client_id)

    def get_public_key_bytes(self) -> bytes:
        return self.crypto_identity.public_key_bytes

    def pretrain_strategy_generator(
        self,
        model,
        server_alpha,
        server_beta,
        epochs=1,
        batch_size=8,
        learning_rate=1.5e-5,
        max_batches=None,
    ):
        """
        Feature-driven variational warm-up (Sec. IV-B):
        Freeze LoRA weights (only use lora_B gradients as sensitivity targets) and train
        BOTH strategy_mlp AND rff_projector so initial Gamma(alpha, beta) aligns with data geometry.
        """
        for name, param in model.named_parameters():
            if "strategy_mlp" in name or "rff_projector" in name or "lora_B" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        optimizer = torch.optim.AdamW(
            [
                {"params": model.strategy_mlp.parameters()},
                {"params": model.rff_projector.parameters()},
            ],
            lr=learning_rate * 100.0,
        )
        train_loader = DataLoader(
            self.dataset, batch_size=batch_size, shuffle=True, collate_fn=self.data_collator
        )
        server_alpha_dev = server_alpha.to(self.device)
        server_beta_dev = server_beta.to(self.device)
        lora_B_matrices = extract_lora_B_matrices(model)
        num_layers = model.num_lora_layers
        matrices_per_layer = max(len(lora_B_matrices) // max(num_layers, 1), 1)

        accumulated_alpha = None
        accumulated_beta = None
        total_batches = 0
        last_loss = 0.0

        model.train()
        for epoch in range(epochs):
            for b_idx, batch in enumerate(train_loader):
                if max_batches is not None and b_idx >= max_batches:
                    break
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                optimizer.zero_grad()
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    return_variational_params=True,
                )
                ce_loss = outputs["loss"]
                alpha_batch, beta_batch = outputs["variational_params"]
                ce_loss.backward(retain_graph=True)

                target_kappa_list = []
                with torch.no_grad():
                    for layer_i in range(num_layers):
                        start = layer_i * matrices_per_layer
                        end = min(start + matrices_per_layer, len(lora_B_matrices))
                        layer_imp = None
                        for p in lora_B_matrices[start:end]:
                            g = p.grad.abs().float().mean(dim=0) if p.grad is not None else torch.zeros(
                                p.shape[1], device=self.device, dtype=torch.float32
                            )
                            layer_imp = g if layer_imp is None else (layer_imp + g)
                        layer_imp = layer_imp / float(max(end - start, 1))
                        if layer_imp.max() > 0:
                            layer_imp = layer_imp / (layer_imp.mean() + 1e-8)
                        else:
                            layer_imp = torch.ones_like(layer_imp)
                        target_kappa_list.append(layer_imp)

                    target_kappa = torch.stack(target_kappa_list, dim=0).to(
                        device=self.device, dtype=alpha_batch.dtype
                    )

                pred_alpha = alpha_batch.mean(dim=0)
                pred_beta = beta_batch.mean(dim=0)
                expected_alpha = torch.clamp(
                    target_kappa * server_beta_dev.to(dtype=alpha_batch.dtype), min=1e-3, max=200.0
                )

                loss_alpha = nn.MSELoss()(pred_alpha.float(), expected_alpha.float())
                loss_beta = nn.MSELoss()(pred_beta.float(), server_beta_dev.float())
                loss = loss_alpha + loss_beta

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(model.strategy_mlp.parameters()) + list(model.rff_projector.parameters()),
                    max_norm=1.0,
                )
                optimizer.step()

                for p in lora_B_matrices:
                    p.grad = None

                a_cpu = pred_alpha.detach().float().cpu()
                b_cpu = pred_beta.detach().float().cpu()
                accumulated_alpha = a_cpu if accumulated_alpha is None else (accumulated_alpha + a_cpu)
                accumulated_beta = b_cpu if accumulated_beta is None else (accumulated_beta + b_cpu)
                total_batches += 1
                last_loss = float(loss.item())

        optimizer.zero_grad()
        avg_alpha = accumulated_alpha / max(total_batches, 1)
        avg_beta = accumulated_beta / max(total_batches, 1)

        ctrl_state = {
            "strategy_mlp": {k: v.detach().cpu().clone() for k, v in model.strategy_mlp.state_dict().items()},
            "rff_projector": {k: v.detach().cpu().clone() for k, v in model.rff_projector.state_dict().items()},
        }
        print(f"[Client {self.client_id}] Warm-up done ({total_batches} batches, proxy loss={last_loss:.4f})")
        return ctrl_state, avg_alpha, avg_beta, {"batches": total_batches, "proxy_loss": round(last_loss, 6)}

    def train_local(
        self,
        model,
        global_weights,
        server_alpha,
        server_beta,
        epochs=1,
        batch_size=8,
        learning_rate=1.5e-5,
        alpha_s=0.01,
        alpha_p=0.01,
        alpha_f=0.1,
        warmup_steps=0,
        base_ratio=0.25,
        use_variational=True,
        use_rff_controller=True,
        sparsify=True,
        method="secpfl",
        max_batches=None,
        quiet=False,
    ):
        """
        Unified local training for SecPFL, CA-PFL, ablations, and all federated baselines.
        Returns:
            updates_dict, (avg_alpha, avg_beta), active_ranks_by_slot
        """
        model.load_state_dict(global_weights, strict=False)
        model.train()

        # Enable/disable gradient flags cleanly per mode
        freeze_A = method == "ffa_lora"
        for name, param in model.named_parameters():
            if "lora_A" in name:
                param.requires_grad = not freeze_A
            elif "lora_B" in name:
                param.requires_grad = True
            elif "strategy_mlp" in name or "rff_projector" in name:
                param.requires_grad = bool(use_variational and use_rff_controller)
            elif "variational_estimator" in name:
                param.requires_grad = bool(use_variational and (not use_rff_controller))
            else:
                param.requires_grad = False

        # For HetLoRA / FlexLoRA / FLoRA heterogeneous rank caps: zero & freeze inactive slots [r_max:]
        grad_hooks = []
        if method in ("hetlora", "flexlora", "flora") and self.r_max is not None:
            apply_rank_cap_mask_to_model(model, self.r_max)
            grad_hooks = register_rank_cap_grad_hooks(model, self.r_max)

        train_loader = DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=self.data_collator,
        )

        # Build optimizer param groups
        ctrl_params = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and ("strategy_mlp" in n or "rff_projector" in n or "variational_estimator" in n)
        ]
        lora_params = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and ("strategy_mlp" not in n and "rff_projector" not in n and "variational_estimator" not in n)
        ]
        params_group = []
        if ctrl_params:
            params_group.append({"params": ctrl_params, "lr": learning_rate * 100.0})
        if lora_params:
            params_group.append({"params": lora_params, "lr": learning_rate})

        optimizer = optim.AdamW(params_group, lr=learning_rate, weight_decay=0.01)

        steps_per_epoch = len(train_loader) if max_batches is None else min(len(train_loader), max_batches)
        max_train_steps = max(1, epochs * steps_per_epoch)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=max_train_steps,
            eta_min=learning_rate * 0.2,
        )

        initial_state = {
            k: v.detach().cpu().clone()
            for k, v in model.named_parameters()
            if v.requires_grad
        }
        server_alpha_dev = server_alpha.to(self.device)
        server_beta_dev = server_beta.to(self.device)
        lora_B_list = extract_lora_B_matrices(model)

        sum_alpha = None
        sum_beta = None
        total_samples = 0
        loss_acc = {"total": 0.0, "ce": 0.0, "var": 0.0, "fed": 0.0, "batches": 0}

        for epoch in range(epochs):
            iterator = train_loader if quiet else tqdm(
                train_loader, desc=f"Client {self.client_id} Ep {epoch+1}/{epochs}", leave=False
            )
            for b_idx, batch in enumerate(iterator):
                if max_batches is not None and b_idx >= max_batches:
                    break
                self.global_step += 1

                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                optimizer.zero_grad()
                need_controller = bool(use_variational and use_rff_controller)
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    return_variational_params=need_controller,
                )
                ce_loss = outputs["loss"]

                var_loss = torch.tensor(0.0, device=self.device, dtype=ce_loss.dtype)
                if use_variational:
                    if use_rff_controller:
                        alpha_batch, beta_batch = outputs["variational_params"]
                        var_alpha = alpha_batch.mean(dim=0)
                        var_beta = beta_batch.mean(dim=0)
                    else:
                        var_alpha, var_beta = model.variational_estimator()

                    kappa = model.variational_estimator.sample_kappa(var_alpha, var_beta)
                    smooth_l1 = compute_smooth_l1_loss(lora_B_list, kappa, delta=0.1)
                    kl_loss = model.variational_estimator.compute_kl_divergence(
                        var_alpha, var_beta, server_alpha_dev, server_beta_dev
                    )
                    if self.global_step > warmup_steps:
                        var_loss = alpha_s * smooth_l1 + alpha_p * kl_loss

                    bsz = int(input_ids.size(0))
                    a_cpu = var_alpha.detach().float().cpu() * bsz
                    b_cpu = var_beta.detach().float().cpu() * bsz
                    sum_alpha = a_cpu if sum_alpha is None else (sum_alpha + a_cpu)
                    sum_beta = b_cpu if sum_beta is None else (sum_beta + b_cpu)
                    total_samples += bsz

                # FedProx proximal regularization (only when alpha_f > 0)
                fed_loss = torch.tensor(0.0, device=self.device, dtype=ce_loss.dtype)
                if alpha_f > 0.0:
                    prox = torch.tensor(0.0, device=self.device, dtype=torch.float32)
                    for name, param in model.named_parameters():
                        if param.requires_grad and name in initial_state:
                            diff = param.float() - initial_state[name].to(param.device, dtype=torch.float32)
                            prox = prox + (diff * diff).sum()
                    fed_loss = (0.5 * alpha_f * prox).to(dtype=ce_loss.dtype)

                # HetLoRA rank-norm pruning regularization on tail ranks
                het_reg = torch.tensor(0.0, device=self.device, dtype=ce_loss.dtype)
                if method == "hetlora" and self.r_max is not None and self.r_max > 1:
                    r_cap = self.r_max
                    reg_sum = torch.tensor(0.0, device=self.device, dtype=torch.float32)
                    for name, param in model.named_parameters():
                        if "lora_B" in name and param.requires_grad:
                            # Encourage higher-index ranks to stay compact for HetLoRA pruning
                            tail = param[:, max(1, r_cap // 2) : r_cap].float()
                            reg_sum = reg_sum + (tail * tail).sum()
                    het_reg = (1e-4 * reg_sum).to(dtype=ce_loss.dtype)

                loss = ce_loss + var_loss + fed_loss + het_reg
                loss.backward()
                # Clip LoRA and controller gradients independently so variational loss
                # never throttles LoRA task gradients during backpropagation.
                if lora_params:
                    torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
                if ctrl_params:
                    torch.nn.utils.clip_grad_norm_(ctrl_params, max_norm=1.0)
                optimizer.step()
                lr_scheduler.step()

                loss_acc["total"] += float(loss.item())
                loss_acc["ce"] += float(ce_loss.item())
                loss_acc["var"] += float(var_loss.item())
                loss_acc["fed"] += float(fed_loss.item())
                loss_acc["batches"] += 1

        for h in grad_hooks:
            h.remove()

        nb = max(loss_acc["batches"], 1)
        self.last_train_trace = {
            "total_loss": round(loss_acc["total"] / nb, 6),
            "ce_loss": round(loss_acc["ce"] / nb, 6),
            "var_loss": round(loss_acc["var"] / nb, 6),
            "fed_loss": round(loss_acc["fed"] / nb, 6),
            "batches": loss_acc["batches"],
            "r_max": self.r_max,
        }

        if sum_alpha is not None and total_samples > 0:
            avg_alpha = sum_alpha / float(total_samples)
            avg_beta = sum_beta / float(total_samples)
        else:
            avg_alpha = server_alpha.detach().float().cpu()
            avg_beta = server_beta.detach().float().cpu()

        final_kappa = avg_alpha / (avg_beta + 1e-8)

        if sparsify:
            sparse_updates, self.error_buffer, active_ranks = compute_sparse_update_with_error_feedback(
                model=model,
                initial_state=initial_state,
                kappa=final_kappa,
                error_buffer=self.error_buffer,
                base_ratio=base_ratio,
                r_max=self.r_max,
                include_controller=bool(use_variational and use_rff_controller),
            )
            return sparse_updates, (avg_alpha, avg_beta), active_ranks

        # Dense update path (for baselines & Base FedLoRA ablation)
        dense_updates = {}
        active_ranks = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad or name not in initial_state:
                    continue
                delta = (param.data - initial_state[name].to(param.device)).detach().cpu()
                dense_updates[name] = delta
                if "lora_A" in name:
                    slot = canonical_lora_slot(name)
                    r_eff = self.r_max if (self.r_max is not None and method in ("hetlora", "flexlora", "flora")) else delta.shape[0]
                    active_ranks[slot] = set(range(min(r_eff, delta.shape[0])))
        return dense_updates, (avg_alpha, avg_beta), active_ranks
