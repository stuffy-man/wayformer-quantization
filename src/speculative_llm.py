"""Reference implementation of Speculative Decoding rejection sampling (Leviathan et al., 2023).

Built during Week 1 of the Yandex Education StudCamp before confirming that
Wayformer's parallel multi-modal decoder is non-autoregressive and therefore
incompatible with token-by-token speculative drafting.
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyCausalLM(nn.Module):
    """Minimal autoregressive Transformer LM used to verify exact speculative decoding."""

    def __init__(self, vocab_size: int = 128, d_model: int = 64, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(256, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2, batch_first=True
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        seq_len = ids.size(1)
        pos_ids = torch.arange(seq_len, device=ids.device).unsqueeze(0)
        h = self.emb(ids) + self.pos(pos_ids)
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=ids.device)
        h = self.tr(h, mask=mask, is_causal=True)
        return self.head(h)


@torch.no_grad()
def speculative_decode_step(
    draft_model: nn.Module,
    target_model: nn.Module,
    prefix: torch.Tensor,
    gamma: int = 4,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, int]:
    """Propose gamma tokens with draft_model and verify in one target_model pass."""
    cur = prefix.clone()
    draft_probs = []
    draft_tokens = []

    for _ in range(gamma):
        logits = draft_model(cur)[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        tok = torch.multinomial(probs, num_samples=1)
        draft_probs.append(probs)
        draft_tokens.append(tok)
        cur = torch.cat([cur, tok], dim=1)

    # Single parallel verification pass on the target model
    target_logits = target_model(cur)[:, prefix.size(1) - 1 :, :] / temperature
    target_probs = F.softmax(target_logits, dim=-1)  # (1, gamma + 1, V)

    accepted = 0
    out_tokens = []
    for i in range(gamma):
        tok_id = draft_tokens[i].item()
        p_t = target_probs[0, i, tok_id]
        p_d = draft_probs[i][0, tok_id].clamp_min(1e-9)
        accept_prob = torch.minimum(torch.ones_like(p_t), p_t / p_d)
        if torch.rand(1).item() < accept_prob.item():
            out_tokens.append(draft_tokens[i])
            accepted += 1
        else:
            # Sample residual distribution norm(max(0, p_target - p_draft))
            residual = torch.clamp(target_probs[0, i] - draft_probs[i][0], min=0.0)
            residual = residual / residual.sum().clamp_min(1e-9)
            corr = torch.multinomial(residual, num_samples=1).unsqueeze(0)
            out_tokens.append(corr)
            return torch.cat([prefix] + out_tokens, dim=1), accepted

    # All gamma tokens accepted -> sample bonus token from target_probs[:, gamma]
    bonus = torch.multinomial(target_probs[0, gamma], num_samples=1).unsqueeze(0)
    out_tokens.append(bonus)
    return torch.cat([prefix] + out_tokens, dim=1), accepted
