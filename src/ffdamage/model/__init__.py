from __future__ import annotations

import json
import os

from ffdamage.model.backbone import DinoConvNextPyramid, LoRALinear, add_lora_convnext  # noqa: F401
from ffdamage.model.centernet import CenterNetPoint  # noqa: F401


def build_model(cfg: dict, backbone_path: str | None, hf_config: dict | None = None, mean=None, std=None):
    """CenterNetPoint on a DINOv3 ConvNeXt (HF dir `backbone_path`, or random from `hf_config`). mean/std come from
    <backbone_path>/preprocessor_config.json unless given."""
    out = cfg.get("out", 256)
    kw = {}
    if mean is not None:
        kw = dict(mean=list(mean), std=list(std))
    elif backbone_path is not None and os.path.exists(os.path.join(backbone_path, "preprocessor_config.json")):
        prep = json.load(open(os.path.join(backbone_path, "preprocessor_config.json")))
        kw = dict(mean=prep["image_mean"], std=prep["image_std"])
    bb = DinoConvNextPyramid(backbone_path, out=out, drop_path=cfg.get("drop_path", 0.0),
                             lora_rank=cfg.get("lora_rank", 0), lora_alpha=cfg.get("lora_alpha", 0.0), config=hf_config)
    return CenterNetPoint(bb, dim=out, topk=cfg.get("topk", 600), peak_kernel=cfg.get("peak_kernel", 3),
                          min_radius=cfg.get("min_radius", 1), size_gamma=cfg.get("size_gamma", 0.0),
                          size_ref_px=cfg.get("size_ref_px", 400.0), size_wmax=cfg.get("size_wmax", 4.0),
                          peak_neg_weight=cfg.get("peak_neg_weight", 0.0),
                          peak_neg_min_p=cfg.get("peak_neg_min_p", 0.1),
                          radius_mode=cfg.get("radius_mode", "fixed"), radius_alpha=cfg.get("radius_alpha", 0.5),
                          peak_nms_px=cfg.get("peak_nms_px", 0.0), **kw)


def tiny_backbone_dir(tmp_path) -> str:
    """Write a random tiny DINOv3 ConvNeXt HF dir (config + safetensors + preprocessor_config.json); return its path."""
    from transformers.models.dinov3_convnext import DINOv3ConvNextConfig, DINOv3ConvNextModel
    import torch

    d = str(tmp_path)
    torch.manual_seed(0)
    cfg = DINOv3ConvNextConfig(hidden_sizes=[16, 32, 32, 64], depths=[1, 1, 1, 1], layer_scale_init_value=1.0)
    DINOv3ConvNextModel(cfg).save_pretrained(d)
    json.dump({"image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]},
              open(os.path.join(d, "preprocessor_config.json"), "w"))
    return d
