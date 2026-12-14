import torch
import torch.nn as nn


class VariationalLoRAEstimator(nn.Module):
    """
    Maintains variational Gamma(alpha', beta') utilities for LoRA rank sparsity.
    Implements exact Eq. (6) Smooth-L1 and Eq. (7) Gamma KL divergence in float32.
    """

    def __init__(self, num_layers, rank, device="cuda", init_alpha=1.0, init_beta=1.0):
        super().__init__()
        self.num_layers = num_layers
        self.rank = rank
        self.device = device
        # Learnable fallback variational parameters (used when RFF/MLP controller is disabled, e.g. Ablation A)
        self.log_alpha = nn.Parameter(
            torch.full((num_layers, rank), float(torch.log(torch.tensor(init_alpha))), device=device)
        )
        self.log_beta = nn.Parameter(
            torch.full((num_layers, rank), float(torch.log(torch.tensor(init_beta))), device=device)
        )

    def forward(self):
        alpha = torch.clamp(torch.exp(self.log_alpha), min=1e-3, max=200.0)
        beta = torch.clamp(torch.exp(self.log_beta), min=1e-3, max=200.0)
        return alpha, beta

    def sample_kappa(self, alpha, beta):
        """Reparameterized Gamma sampling kappa ~ Gamma(alpha, beta) in float32."""
        a32 = torch.clamp(alpha.float(), min=1e-3, max=200.0)
        b32 = torch.clamp(beta.float(), min=1e-3, max=200.0)
        dist = torch.distributions.Gamma(a32, b32)
        kappa = dist.rsample()
        kappa = torch.clamp(kappa, min=1e-6, max=200.0)
        return kappa.to(dtype=alpha.dtype)

    def compute_kl_divergence(self, alpha_var, beta_var, alpha_prior, beta_prior):
        """
        Exact Gamma KL divergence (Paper Eq. 7) in float32:
          KL(Gamma(alpha', beta') || Gamma(alpha_g, beta_g)) =
            (alpha' - alpha_g) * digamma(alpha')
            + lgamma(alpha_g) - lgamma(alpha')
            + alpha_g * log(beta' / beta_g)
            + alpha' * (beta_g - beta') / beta'
        Clamp range [1e-3, 200.0] preserves restrictive priors such as alpha_g=0.01, beta_g=100.
        """
        a_v = torch.clamp(alpha_var.float(), min=1e-3, max=200.0)
        b_v = torch.clamp(beta_var.float(), min=1e-3, max=200.0)
        a_p = torch.clamp(alpha_prior.float(), min=1e-3, max=200.0)
        b_p = torch.clamp(beta_prior.float(), min=1e-3, max=200.0)

        eps = 1e-8
        term1 = (a_v - a_p) * torch.digamma(a_v)
        term2 = torch.lgamma(a_p) - torch.lgamma(a_v)
        term3 = a_p * torch.log((b_v + eps) / (b_p + eps))
        term4 = a_v * (b_p - b_v) / (b_v + eps)

        kl = torch.clamp(term1 + term2 + term3 + term4, min=0.0)
        return kl.sum().to(dtype=alpha_var.dtype)


def compute_smooth_l1_loss(lora_B_params, kappa, delta=0.1):
    """
    Exact C^1-continuous Smooth-L1 regularization (Paper Eq. 6):
      S(B_{l,i}; kappa_{l,i}, delta) =
        0.5 * ||B_{l,i}||_1^2 / kappa_{l,i},                     if ||B_{l,i}||_1 < delta
        delta * (||B_{l,i}||_1 - 0.5 * delta) / kappa_{l,i},     otherwise
    """
    if len(lora_B_params) == 0 or kappa.shape[0] == 0:
        return torch.tensor(0.0, device=kappa.device, dtype=kappa.dtype)

    num_lora_matrices = len(lora_B_params)
    num_kappa_layers = kappa.shape[0]
    matrices_per_layer = max(num_lora_matrices // num_kappa_layers, 1)

    total_loss = torch.tensor(0.0, device=kappa.device, dtype=torch.float32)

    for idx, B_matrix in enumerate(lora_B_params):
        # B_matrix shape: [d, r]; column L1 norm -> [r]
        B_l1_norm = torch.norm(B_matrix.float(), p=1, dim=0)
        kappa_idx = min(idx // matrices_per_layer, num_kappa_layers - 1)
        kappa_l = kappa[kappa_idx].float()

        abs_B = B_l1_norm
        loss_l = torch.where(
            abs_B < delta,
            0.5 * (abs_B ** 2) / (kappa_l + 1e-8),
            delta * (abs_B - 0.5 * delta) / (kappa_l + 1e-8),
        )
        total_loss = total_loss + loss_l.sum()

    return total_loss.to(dtype=kappa.dtype)


def compute_variational_loss(
    lora_B_params,
    variational_estimator,
    global_alpha,
    global_beta,
    alpha_s=0.01,
    alpha_p=0.01,
    delta=0.1,
):
    alpha_var, beta_var = variational_estimator()
    kappa = variational_estimator.sample_kappa(alpha_var, beta_var)
    smooth_l1_loss = compute_smooth_l1_loss(lora_B_params, kappa, delta=delta)
    kl_loss = variational_estimator.compute_kl_divergence(
        alpha_var, beta_var, global_alpha, global_beta
    )
    total_var_loss = alpha_s * smooth_l1_loss + alpha_p * kl_loss
    return total_var_loss, kappa, (alpha_var, beta_var)


def extract_lora_B_matrices(model):
    """Extract all trainable LoRA B matrices (each of shape [d, r])."""
    return [
        param
        for name, param in model.named_parameters()
        if "lora_B" in name and param.requires_grad
    ]
