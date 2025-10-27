"""Compact Wayformer-style non-autoregressive trajectory predictor + Dynamic INT8 PTQ & QAT."""

import copy
import torch
import torch.nn as nn


class FakeQuantLinear(nn.Module):
    """Per-tensor symmetric INT8 fake quantization wrapper for QAT fine-tuning."""

    def __init__(self, linear: nn.Linear, num_bits: int = 8):
        super().__init__()
        self.linear = copy.deepcopy(linear)
        self.qmax = (1 << (num_bits - 1)) - 1

    def _fake_quant(self, t: torch.Tensor) -> torch.Tensor:
        scale = t.detach().abs().max().clamp_min(1e-8) / self.qmax
        q = torch.clamp(torch.round(t / scale), -self.qmax, self.qmax) * scale
        return t + (q - t).detach()  # Straight-Through Estimator (STE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qw = self._fake_quant(self.linear.weight)
        qx = self._fake_quant(x)
        return nn.functional.linear(qx, qw, self.linear.bias)


class SceneEncoderBlock(nn.Module):
    """Transformer encoder block written explicitly for clean PyTorch PTQ/QAT support."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        return self.norm2(x + self.ffn(x))


class CompactWayformer(nn.Module):
    """Simplified Wayformer architecture illustrating parallel multi-modal decoding.

    Key architectural property from our StudCamp analysis:
    Wayformer decodes all K trajectory modes and T future waypoints in parallel from
    learned latent queries via cross-attention, rather than autoregressively.
    """

    def __init__(
        self,
        agent_feat_dim: int = 6,
        map_feat_dim: int = 4,
        d_model: int = 128,
        n_heads: int = 4,
        n_enc_layers: int = 3,
        num_modes: int = 6,
        future_steps: int = 30,
    ):
        super().__init__()
        self.num_modes = num_modes
        self.future_steps = future_steps
        self.agent_proj = nn.Linear(agent_feat_dim, d_model)
        self.map_proj = nn.Linear(map_feat_dim, d_model)
        self.scene_encoder = nn.Sequential(
            *[SceneEncoderBlock(d_model, n_heads) for _ in range(n_enc_layers)]
        )

        self.mode_queries = nn.Parameter(torch.randn(1, num_modes, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, future_steps * 2),
        )

    def forward(self, agent_tokens: torch.Tensor, map_tokens: torch.Tensor) -> torch.Tensor:
        scene = torch.cat([self.agent_proj(agent_tokens), self.map_proj(map_tokens)], dim=1)
        memory = self.scene_encoder(scene)
        queries = self.mode_queries.expand(scene.size(0), -1, -1)
        decoded, _ = self.cross_attn(queries, memory, memory)
        out = self.head(decoded)  # (B, K, T*2)
        return out.view(scene.size(0), self.num_modes, self.future_steps, 2)


def apply_dynamic_int8_ptq(model: nn.Module) -> nn.Module:
    """Apply PyTorch dynamic INT8 post-training quantization to Linear layers."""
    model_cpu = copy.deepcopy(model).eval()
    return torch.ao.quantization.quantize_dynamic(
        model_cpu, {nn.Linear}, dtype=torch.qint8
    )


def wrap_for_qat(model: nn.Module) -> nn.Module:
    """Replace nn.Linear layers in MLP heads/projections with STE FakeQuantLinear."""
    qat_model = copy.deepcopy(model)
    for name, module in list(qat_model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and "out_proj" not in child_name:
                setattr(module, child_name, FakeQuantLinear(child))
    return qat_model
