from __future__ import annotations

import argparse
import copy
import json
import os

import torch
import torch.nn as nn

from ffdamage.lora import merge_lora
from ffdamage.model.backbone import LoRALinear

OUTPUTS = ("heat", "offset", "damage")


class _Raw(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model.raw(image)


def export_onnx(model, path: str, tile: int = 1024, opset: int = 17, dynamic: bool = True) -> str:
    import onnx

    m = copy.deepcopy(model).cpu().eval()
    if any(isinstance(x, LoRALinear) for x in m.modules()):
        merge_lora(m)
    for p in m.parameters():
        p.requires_grad_(False)
    dummy = torch.rand(1, 3, tile, tile)
    axes = {"image": {0: "batch", 2: "height", 3: "width"},
            **{n: {0: "batch", 2: "gh", 3: "gw"} for n in OUTPUTS}} if dynamic else None
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(_Raw(m), (dummy,), str(path), input_names=["image"], output_names=list(OUTPUTS),
                          opset_version=opset, dynamic_axes=axes, do_constant_folding=True,
                          dynamo=False)  # TorchScript exporter (as the shipped models); torch>=2.9 defaults to dynamo
    onnx.checker.check_model(onnx.load(str(path)))
    return str(path)


def quantize_int8mm(src: str, dst: str) -> str:
    """Shipped CPU model: dynamic int8 on MatMul/Gemm only, per-channel (ConvNeXt MLPs hold most weights). ORT CPU has
    no ConvInteger for int8 weights, so Conv stays fp32. xBD: 810 -> 245 MB, 2.3x faster, 94.8 % of points within
    2 px of fp32."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(src, dst, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gemm"])
    return dst


def main(argv=None):
    from ffdamage.checkpoint import load_full

    ap = argparse.ArgumentParser(prog="ffdamage-export")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--fp32", action="store_true", help="ship the fp32 graph (default: int8mm, see quantize_int8mm)")
    a = ap.parse_args(argv)
    model, meta = load_full(a.checkpoint)
    if a.fp32:
        export_onnx(model, a.out, a.tile, a.opset)
    else:
        tmp = a.out + ".fp32.onnx"
        export_onnx(model, tmp, a.tile, a.opset)
        quantize_int8mm(tmp, a.out)
        os.remove(tmp)
        meta = {**meta, "onnx_precision": "int8mm"}
    mp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "meta.json")
    with open(mp, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"{a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB), {mp}")


if __name__ == "__main__":
    main()
