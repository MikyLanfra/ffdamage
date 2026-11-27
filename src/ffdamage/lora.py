from __future__ import annotations

import torch
import torch.nn as nn

from ffdamage.model.backbone import LoRALinear


def enable_lora(model: nn.Module, rank: int, alpha: float = 0.0) -> nn.Module:
    """Train LoRA adapters on a frozen ConvNeXt: fresh ones (B = 0, so the output is unchanged; alpha 0 -> 2 * rank
    as the thesis) on a merged / LoRA-free backbone, or the existing ones of an un-merged checkpoint. Adapters +
    pyramid + heads train. In place."""
    from ffdamage.model.backbone import add_lora_convnext

    vit = model.backbone.vit
    for p in vit.parameters():
        p.requires_grad_(False)
    existing = [m for m in vit.modules() if isinstance(m, LoRALinear)]
    if existing:  # un-merged checkpoint: keep training its adapters (thesis --init-from), whatever `rank`
        for m in existing:
            m.lora_A.requires_grad_(True)
            m.lora_B.requires_grad_(True)
    else:
        add_lora_convnext(vit, rank, alpha or 2.0 * rank)
    model.backbone.finetune = True
    return model


@torch.no_grad()
def merge_lora(model: nn.Module) -> nn.Module:
    """Fold scale * B @ A into the base weight and replace every LoRALinear by its nn.Linear (in place)."""
    targets = [(parent, name, m) for parent in model.modules() for name, m in parent.named_children()
               if isinstance(m, LoRALinear)]
    for parent, name, m in targets:
        base = m.base
        base.weight.add_((m.lora_B @ m.lora_A) * m.scale)
        setattr(parent, name, base)
    if hasattr(model, "backbone"):
        model.backbone.finetune = False
    return model
