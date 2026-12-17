import torch

from capfl_dynamic_sparsification import canonical_lora_slot
from secagg_protocol import FIXED_POINT_SCALE, SecPFLCryptoOrchestrator


class CAFLServer:
    """
    SecPFL / CA-PFL Federated Server.
    Supports:
      - Exact Z_{2^32} Sparsity-Aware Secure Aggregation (SecPFLCryptoOrchestrator)
      - Exact unencrypted subgroup-weighted aggregation (CA-PFL, matching SecPFL weights 1:1)
      - Variational global prior aggregation (alpha_g, beta_g) with safe [1e-3, 200.0] bounds
    """

    def __init__(
        self,
        global_model,
        num_layers,
        rank,
        alpha=1.0,
        beta=1.0,
        device="cuda",
        tau=3,
        k_deg=4,
        t_rec=2,
    ):
        self.global_model = global_model
        self.num_layers = num_layers
        self.rank = rank
        self.device = device

        self.global_alpha = torch.full((num_layers, rank), float(alpha), device=device, dtype=torch.float32)
        self.global_beta = torch.full((num_layers, rank), float(beta), device=device, dtype=torch.float32)

        self.round_history = []
        self.pk_dic = {}
        self.crypto = SecPFLCryptoOrchestrator(tau=tau, k_deg=k_deg, t_rec=t_rec, scale=FIXED_POINT_SCALE)

    def get_global_prior(self):
        return self.global_alpha.clone(), self.global_beta.clone()

    def get_global_prior_kappa(self):
        return (self.global_alpha / (self.global_beta + 1e-8)).detach().cpu()

    def apply_aggregated_deltas(self, aggregated_deltas: dict, lr_global: float = 1.0):
        param_map = dict(self.global_model.named_parameters())
        updated = {}
        with torch.no_grad():
            for name, delta in aggregated_deltas.items():
                if name not in param_map:
                    continue
                p = param_map[name]
                d_dev = delta.to(device=p.device, dtype=p.dtype)
                p.data.add_(d_dev, alpha=lr_global)
                updated[name] = p.data
        return updated

    def aggregate_model_updates_plain(self, client_updates, client_weights=None, lr_global=1.0,
                                      supports=None):
        """
        Unencrypted subgroup-weighted sparse aggregation (CA-PFL):
        For each LoRA rank slot n, normalizes strictly by the sum of weights of clients active
        on rank n (matching SecPFL's w_{k,n} = |D_k| / sum_{j in S_{t,n}} |D_j|).
        """
        num_clients = len(client_updates)
        if client_weights is None:
            client_weights = [1.0 / num_clients] * num_clients
        total_w = float(sum(client_weights))
        norm_w = [float(w) / max(total_w, 1e-12) for w in client_weights]

        param_map = dict(self.global_model.named_parameters())
        aggregated_delta = {}

        total_tx_elems = 0
        for name in client_updates[0].keys():
            if name not in param_map:
                continue
            p = param_map[name]
            weighted_sum = torch.zeros_like(p, dtype=torch.float32)
            weight_tracker = torch.zeros_like(p, dtype=torch.float32)

            for idx, upd in enumerate(client_updates):
                if name not in upd:
                    continue
                delta = upd[name].to(device=p.device, dtype=torch.float32)
                # An exact zero inside a transmitted row is still part of its denominator.
                if supports is not None and ("lora_A" in name or "lora_B" in name):
                    ranks = sorted(supports[idx][canonical_lora_slot(name)])
                    active_mask = torch.zeros_like(delta)
                    if "lora_A" in name:
                        active_mask[ranks, :] = 1.
                    else:
                        active_mask[:, ranks] = 1.
                    total_tx_elems += len(ranks) * delta.shape[1 if "lora_A" in name else 0]
                else:
                    active_mask = 1.
                    total_tx_elems += delta.numel()
                weighted_sum += active_mask * delta * norm_w[idx]
                weight_tracker += active_mask * norm_w[idx]

            weight_tracker = torch.where(weight_tracker > 0, weight_tracker, torch.ones_like(weight_tracker))
            aggregated_delta[name] = (weighted_sum / weight_tracker).cpu()

        comm_mb_per_client = (total_tx_elems / max(num_clients, 1)) * 4.0 / (1024.0 ** 2)
        updated_state = self.apply_aggregated_deltas(aggregated_delta, lr_global=lr_global)
        return updated_state, comm_mb_per_client

    def aggregate_variational_parameters(self, client_alphas, client_betas, client_weights=None, momentum=0.9):
        """Aggregate Gamma prior parameters (alpha_g, beta_g) without distorting restrictive priors."""
        num_clients = len(client_alphas)
        if client_weights is None:
            client_weights = [1.0 / num_clients] * num_clients
        total_w = float(sum(client_weights))
        norm_w = [float(w) / max(total_w, 1e-12) for w in client_weights]

        new_alpha = torch.zeros_like(self.global_alpha, dtype=torch.float32)
        new_beta = torch.zeros_like(self.global_beta, dtype=torch.float32)

        for idx, (alpha, beta) in enumerate(zip(client_alphas, client_betas)):
            a = alpha.to(self.device, dtype=torch.float32)
            b = beta.to(self.device, dtype=torch.float32)
            if a.dim() == 3:
                a = a.mean(dim=0)
                b = b.mean(dim=0)
            new_alpha += a * norm_w[idx]
            new_beta += b * norm_w[idx]

        self.global_alpha = torch.clamp(
            momentum * self.global_alpha + (1.0 - momentum) * new_alpha, min=1e-3, max=200.0
        )
        self.global_beta = torch.clamp(
            momentum * self.global_beta + (1.0 - momentum) * new_beta, min=1e-3, max=200.0
        )
        return self.global_alpha.clone(), self.global_beta.clone()

    def compute_client_divergence(self, client_alphas, client_betas):
        divergences = []
        eps = 1e-8
        a_p = torch.clamp(self.global_alpha.float(), min=1e-3, max=200.0)
        b_p = torch.clamp(self.global_beta.float(), min=1e-3, max=200.0)
        for alpha, beta in zip(client_alphas, client_betas):
            a = alpha.mean(dim=0) if alpha.dim() == 3 else alpha
            b = beta.mean(dim=0) if beta.dim() == 3 else beta
            a = torch.clamp(a.to(self.device, dtype=torch.float32), min=1e-3, max=200.0)
            b = torch.clamp(b.to(self.device, dtype=torch.float32), min=1e-3, max=200.0)
            kl = (
                (a - a_p) * torch.digamma(a)
                + (torch.lgamma(a_p) - torch.lgamma(a))
                + a_p * torch.log((b + eps) / (b_p + eps))
                + a * (b_p - b) / (b + eps)
            )
            divergences.append(float(torch.clamp(kl, min=0.0).sum().item()))
        return divergences
