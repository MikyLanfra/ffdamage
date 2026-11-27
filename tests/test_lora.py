import torch

from ffdamage.lora import merge_lora
from ffdamage.model import build_model, tiny_backbone_dir
from ffdamage.model.backbone import LoRALinear


def test_merge(tmp_path):
    m = build_model({"out": 32, "lora_rank": 4, "topk": 20}, tiny_backbone_dir(tmp_path)).eval()
    for n, q in m.named_parameters():
        if "lora_" in n:
            q.data.normal_(0, 0.1)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        a = m.raw(x)
        assert any(isinstance(q, LoRALinear) for q in m.modules())
        merge_lora(m)
        b = m.raw(x)
    assert not any(isinstance(q, LoRALinear) for q in m.modules())
    assert not any("lora_" in k for k in m.state_dict())
    for u, v in zip(a, b):
        assert torch.allclose(u, v, atol=1e-5)


def test_enable_lora_on_merged(tmp_path):
    from ffdamage.lora import enable_lora

    m = merge_lora(build_model({"out": 32, "lora_rank": 4, "topk": 20}, tiny_backbone_dir(tmp_path))).eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        a = m.raw(x)
    enable_lora(m, 4)
    with torch.no_grad():
        b = m.raw(x)
    for u, v in zip(a, b):  # B = 0 at init: same function
        assert torch.allclose(u, v, atol=1e-6)
    vit = {n for n, p in m.named_parameters() if p.requires_grad and n.startswith("backbone.vit.")}
    assert vit and all("lora_" in n for n in vit)
    assert m.backbone.finetune
    m.train()
    m.raw(x)[0].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in m.named_parameters() if "lora_B" in n)  # B = 0 at init: only B gets a gradient
