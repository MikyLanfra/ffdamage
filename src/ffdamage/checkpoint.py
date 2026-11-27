from __future__ import annotations

import json
import os

import torch

from ffdamage.model import build_model
from ffdamage.model.backbone import LoRALinear


def load_thesis_run(run_dir: str, backbone_path: str):
    """args.json -> cfg; weights/best.pt on top of the HF backbone (strict=False; only frozen backbone.vit base
    weights may be missing, nothing unexpected)."""
    args = json.load(open(os.path.join(run_dir, "args.json")))
    assert args["arm"] == "centernet_point", args["arm"]
    cfg = {"lora_rank": args["lora_rank"], "lora_alpha": args["lora_alpha"], **json.loads(args.get("model_cfg") or "{}")}
    model = build_model(cfg, backbone_path)
    sd = torch.load(os.path.join(run_dir, "weights", "best.pt"), map_location="cpu")
    r = model.load_state_dict(sd, strict=False)
    bad = [k for k in r.missing_keys if not k.startswith("backbone.vit.") or "lora_" in k]
    assert not bad, f"missing non-frozen keys: {bad[:5]}"
    assert not r.unexpected_keys, f"unexpected keys: {r.unexpected_keys[:5]}"
    return model.eval()


def _cfg_of(model) -> dict:
    lora = [m for m in model.modules() if isinstance(m, LoRALinear)]
    rank = lora[0].lora_A.shape[0] if lora else 0
    return {"out": model.dim, "topk": model.topk, "peak_kernel": model.peak_kernel, "min_radius": model.min_radius,
            "peak_nms_px": model.peak_nms_px, "radius_mode": model.radius_mode, "radius_alpha": model.radius_alpha,
            "lora_rank": rank, "lora_alpha": lora[0].scale * rank if lora else 0.0}


def save_full(model, path: str, meta: dict) -> None:
    mean, std = model.mean.flatten().tolist(), model.std.flatten().tolist()
    meta = {"stride": model.stride, "mean": mean, "std": std, **meta}
    torch.save({"hf_config": model.backbone.vit.config.to_dict(), "cfg": _cfg_of(model),
                "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "meta": meta}, path)


def load_full(path: str):
    """-> (model in eval mode, meta). Needs no HF directory."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    model = build_model(ck["cfg"], None, hf_config=ck["hf_config"], mean=meta["mean"], std=meta["std"])
    r = model.load_state_dict(ck["state"], strict=True)
    assert not r.missing_keys and not r.unexpected_keys
    return model.eval(), meta
