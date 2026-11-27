from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DamageHead(nn.Module):
    """Binary damage logit from a per-instance feature: 2-layer MLP (dim -> dim -> 1)."""

    def __init__(self, dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """(..., dim) -> (...,) logits."""
        return self.mlp(feat).squeeze(-1)


def damage_loss(logits: torch.Tensor, damaged: torch.Tensor) -> torch.Tensor:
    """BCE on instances with known damage (NaN = unknown, excluded); 0 if none are known."""
    known = ~torch.isnan(damaged)
    if not known.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[known], damaged[known].to(logits.dtype))
