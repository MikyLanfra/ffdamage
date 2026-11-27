"""DINOv3 ConvNeXt backbone (ported from dmgdet.models.backbone, ConvNeXt only): LoRA adapters + {p8, p16, p32} pyramid."""

from __future__ import annotations

import math
from collections import OrderedDict

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Frozen nn.Linear + trainable low-rank update: y = W x + (alpha / r) * B A x, B initialised to zero."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


def add_lora_convnext(model: nn.Module, rank: int, alpha: float) -> None:
    """Wrap the two pointwise (nn.Linear) convs of every DINOv3 ConvNeXt block with LoRALinear (in place)."""
    for stage in model.stages:
        for blk in stage.layers:
            for name in ("pointwise_conv1", "pointwise_conv2"):
                setattr(blk, name, LoRALinear(getattr(blk, name), rank, alpha))


class DinoConvNextPyramid(nn.Module):
    """DINOv3 ConvNeXt stage outputs at stride 8/16/32 -> {p8, p16, p32} with `out` channels each (input sides must be
    multiples of 32). The HF model is stored as `self.vit` so frozen weights sit under `backbone.vit.` (thesis keys).
    Frozen unless `lora_rank` > 0. `config` (HF config dict) builds a randomly initialised model instead of loading
    `path` (used by load_full / tests)."""

    def __init__(self, path: str | None, out: int = 256, drop_path: float = 0.0, lora_rank: int = 0,
                 lora_alpha: float = 0.0, config: dict | None = None):
        super().__init__()
        from transformers import AutoModel
        from transformers.models.dinov3_convnext import DINOv3ConvNextConfig, DINOv3ConvNextModel

        if config is not None:
            self.vit = DINOv3ConvNextModel(DINOv3ConvNextConfig.from_dict(dict(config))).eval()
        else:
            kw = {"drop_path_rate": drop_path} if drop_path else {}
            self.vit = AutoModel.from_pretrained(path, **kw).eval()
        for p in self.vit.parameters():
            p.requires_grad_(False)
        if lora_rank > 0:
            add_lora_convnext(self.vit, lora_rank, lora_alpha or 2.0 * lora_rank)
        self.finetune = lora_rank > 0
        cs = self.vit.config.hidden_sizes
        gn = lambda: nn.GroupNorm(32, out)  # noqa: E731
        self.p8, self.p16, self.p32 = (nn.Sequential(nn.Conv2d(c, out, 1), gn(), nn.Conv2d(out, out, 3, padding=1), gn())
                                       for c in cs[1:])
        self.out_channels = out

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.finetune:
            self.vit.eval()
        return self

    def forward(self, x, autocast: bool = True):
        """autocast=False: plain fp32 (raw()/ONNX path). Default keeps the thesis bf16 autocast on CUDA only."""
        grad = self.finetune and torch.is_grad_enabled()
        with torch.set_grad_enabled(grad), \
                torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=autocast and x.device.type == "cuda"):
            hs = self.vit(pixel_values=x, output_hidden_states=True).hidden_states  # [input, s4, s8, s16, s32]
        return OrderedDict([("p8", self.p8(hs[2].float())), ("p16", self.p16(hs[3].float())),
                            ("p32", self.p32(hs[4].float()))])
