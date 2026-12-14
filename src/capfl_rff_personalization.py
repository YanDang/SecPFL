import math
import torch
import torch.nn as nn


class RFFProjection(nn.Module):
    """
    Random Fourier Features projection matching Paper Eq. (8):
      z(x) = sqrt(2 / D) * [cos(x @ omega + b), sin(x @ omega + b)]
    where D = dim_out (even).
    """

    def __init__(self, dim_in, dim_out=256):
        super().__init__()
        assert dim_out % 2 == 0, "RFF dim_out must be even"
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.omega = nn.Parameter(torch.randn(dim_in, dim_out // 2) * 0.1)
        self.b = nn.Parameter(torch.rand(dim_out // 2) * 2.0 * math.pi)

    def forward(self, x):
        proj = torch.matmul(x, self.omega) + self.b
        cos_proj = torch.cos(proj)
        sin_proj = torch.sin(proj)
        rff_feature = torch.cat([cos_proj, sin_proj], dim=-1)
        return rff_feature * math.sqrt(2.0 / float(self.dim_out))


class PersonalizationStrategyGenerator(nn.Module):
    """Maps per-layer hidden statistics through RFF + MLP to Gamma(alpha, beta) parameters."""

    def __init__(self, input_dim, num_layers, rank, rff_dim=256, mlp_hidden_dim=256, dropout=0.3):
        super().__init__()
        self.num_layers = num_layers
        self.rank = rank
        self.input_norm = nn.LayerNorm(input_dim, elementwise_affine=False)
        self.rff_projector = RFFProjection(input_dim, rff_dim)

        output_dim = num_layers * rank * 2
        self.mlp = nn.Sequential(
            nn.Linear(rff_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, output_dim),
            nn.Softplus(),
        )

    def forward(self, hidden_features):
        batch_size = hidden_features.shape[0]
        h_normed = self.input_norm(hidden_features)
        rff_feature = self.rff_projector(h_normed)
        params = self.mlp(rff_feature)
        params = params.view(batch_size, self.num_layers, self.rank, 2)
        alpha = torch.clamp(params[..., 0], min=1e-3, max=200.0)
        beta = torch.clamp(params[..., 1], min=1e-3, max=200.0)
        return alpha, beta


def extract_hidden_statistics(hidden_states, attention_mask):
    """Extract [mean, std] of the last valid token across all Transformer layers."""
    batch_size = hidden_states[0].shape[0]
    device = hidden_states[0].device
    sequence_lengths = attention_mask.sum(dim=1).long().clamp(min=1)
    last_token_indices = sequence_lengths - 1
    batch_indices = torch.arange(batch_size, device=device)

    layer_stats = []
    for layer_hidden in hidden_states:
        last_token_hidden = layer_hidden[batch_indices, last_token_indices, :]
        mean_val = torch.mean(last_token_hidden, dim=-1, keepdim=True)
        std_val = torch.std(last_token_hidden, dim=-1, keepdim=True)
        layer_stats.append(torch.cat([mean_val, std_val], dim=-1))

    return torch.cat(layer_stats, dim=-1)


class ClientPersonalizationModule(nn.Module):
    def __init__(self, num_layers, rank, hidden_size, rff_dim=256, mlp_hidden_dim=256, device="cuda"):
        super().__init__()
        input_dim = num_layers * 2
        self.strategy_generator = PersonalizationStrategyGenerator(
            input_dim=input_dim,
            num_layers=num_layers,
            rank=rank,
            rff_dim=rff_dim,
            mlp_hidden_dim=mlp_hidden_dim,
        ).to(device)

    def forward(self, hidden_states, attention_mask):
        features = extract_hidden_statistics(hidden_states, attention_mask)
        return self.strategy_generator(features)
