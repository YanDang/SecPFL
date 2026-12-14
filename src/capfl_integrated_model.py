import math
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from peft import get_peft_model, LoraConfig, TaskType

from capfl_variational import VariationalLoRAEstimator, compute_smooth_l1_loss, extract_lora_B_matrices
from capfl_rff_personalization import RFFProjection, extract_hidden_statistics


def default_lora_alpha_for_model(model_path: str) -> int:
    """Paper Table III hyperparameter defaults for LoRA alpha."""
    low = model_path.lower()
    if "mistral" in low:
        return 256
    if "bert" in low:
        return 16
    return 128  # Llama-3.2-3B default


class LlamaWithCAFLHead(nn.Module):
    """
    Integrated SecPFL / CA-PFL model wrapper:
      1. LoRA-adapted causal LM backbone (Llama-3.2-3B / Mistral-7B / etc.)
      2. RFF + MLP variational strategy controller (theta_ctrl = {omega, phi})
      3. VariationalLoRAEstimator (exact Gamma KL + Smooth-L1 + optional standalone params)
    """

    def __init__(
        self,
        model_path,
        llm_last_size,
        num_lora_layers,
        lora_rank,
        mlp_hidden_dim=256,
        rff_dim_out=256,
        dtype=torch.bfloat16,
        lora_alpha=None,
        lora_dropout=0.05,
        client_dropout=0.3,
        device="cuda:0",
        target_modules=None,
        freeze_lora_A=False,
    ):
        super().__init__()

        self.num_lora_layers = num_lora_layers
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha if lora_alpha is not None else default_lora_alpha_for_model(model_path)
        self.target_modules = target_modules or ["q_proj", "v_proj"]

        # 1. Load backbone onto the specified device (never hardcoded to cuda:0)
        device_str = str(device)
        base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            device_map={"": device_str},
        )

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
            lora_dropout=lora_dropout,
            bias="none",
        )

        self.base_model = get_peft_model(base_model, lora_config)
        self.base_model.enable_input_require_grads()

        if freeze_lora_A:
            for name, param in self.base_model.named_parameters():
                if "lora_A" in name:
                    param.requires_grad = False

        print(f"PEFT Model created (r={lora_rank}, alpha={self.lora_alpha}, freeze_A={freeze_lora_A}):")
        self.base_model.print_trainable_parameters()

        self.output_device = self.base_model.device

        # 2. RFF + MLP personalized strategy controller (omega, phi)
        rff_input_dim = num_lora_layers * 2
        self.input_norm = nn.LayerNorm(rff_input_dim, elementwise_affine=False)
        self.rff_projector = RFFProjection(rff_input_dim, rff_dim_out)

        mlp_output_dim = num_lora_layers * lora_rank * 2
        self.strategy_mlp = nn.Sequential(
            nn.Linear(rff_dim_out, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(client_dropout),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(client_dropout),
            nn.Linear(mlp_hidden_dim, mlp_output_dim),
            nn.Softplus(),
        )

        # 3. Variational estimator
        self.variational_estimator = VariationalLoRAEstimator(
            num_lora_layers, lora_rank, device=self.output_device
        )

        self.input_norm.to(device=self.output_device, dtype=dtype)
        self.rff_projector.to(device=self.output_device, dtype=dtype)
        self.strategy_mlp.to(device=self.output_device, dtype=dtype)

    def extract_hidden_statistics(self, hidden_states, attention_mask):
        return extract_hidden_statistics(hidden_states, attention_mask)

    def generate_personalized_params(self, hidden_features):
        batch_size = hidden_features.shape[0]
        h_normed = self.input_norm(hidden_features)
        rff_feature = self.rff_projector(h_normed)
        params = self.strategy_mlp(rff_feature)
        params = params.view(batch_size, self.num_lora_layers, self.lora_rank, 2)
        alpha = torch.clamp(params[..., 0], min=1e-3, max=200.0)
        beta = torch.clamp(params[..., 1], min=1e-3, max=200.0)
        return alpha, beta

    def forward(self, input_ids, attention_mask, labels=None, return_variational_params=False):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
            output_hidden_states=return_variational_params,
        )

        logits = outputs.logits
        lm_loss = outputs.loss if labels is not None else None
        variational_params = None

        if return_variational_params:
            hidden_states = outputs.hidden_states[1:]
            hidden_features = self.extract_hidden_statistics(hidden_states, attention_mask)
            alpha, beta = self.generate_personalized_params(hidden_features.to(self.output_device))
            variational_params = (alpha, beta)

        output_dict = {"logits": logits}
        if lm_loss is not None:
            output_dict["loss"] = lm_loss
        if variational_params is not None:
            output_dict["variational_params"] = variational_params
        return output_dict


__all__ = [
    "LlamaWithCAFLHead",
    "RFFProjection",
    "default_lora_alpha_for_model",
    "extract_lora_B_matrices",
    "compute_smooth_l1_loss",
]
