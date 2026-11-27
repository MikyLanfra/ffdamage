import pytest
import torch

from ffdamage.model import build_model, tiny_backbone_dir
from ffdamage.model.centernet import extract_peaks

CFG = {"out": 32, "lora_rank": 4, "topk": 40}


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    p = tiny_backbone_dir(tmp_path_factory.mktemp("bb"))
    m = build_model(CFG, p)
    torch.manual_seed(1)
    for n, q in m.named_parameters():
        if "lora_B" in n:
            q.data.normal_(0, 0.05)
    return m.eval()


def test_keys(model):
    ks = list(model.state_dict())
    assert any(k.startswith("backbone.vit.") for k in ks) and any(k.startswith("backbone.p8.") for k in ks)
    assert any("pointwise_conv1.base.weight" in k for k in ks) and any("lora_A" in k for k in ks)
    assert not any("annot" in k for k in ks)


def test_raw_shapes(model):
    h, o, d = model.raw(torch.rand(2, 3, 64, 96))
    assert h.shape == (2, 1, 8, 12) and o.shape == (2, 2, 8, 12) and d.shape == (2, 1, 8, 12)
    assert 0 <= float(h.min()) and float(h.max()) <= 1 and 0 <= float(d.min()) and float(d.max()) <= 1


def test_predict_shapes_and_padding(model):
    imgs = [torch.rand(3, 50, 70), torch.rand(3, 64, 64)]
    res = model(imgs)
    assert len(res) == 2 and res[0]["score"].shape == (40,)
    for r, (H, W) in zip(res, [(50, 70), (64, 64)]):
        assert r["px"].max() <= W and r["py"].max() <= H and r["px"].min() >= 0
        assert r["p_damaged"].shape == r["score"].shape


def test_raw_matches_predict(model):
    x = torch.rand(2, 3, 96, 128)
    res = model(list(x))
    with torch.no_grad():
        h, o, d = model.raw(x)
    sc, idx = extract_peaks(h, model.peak_kernel, model.topk)
    Wc = h.shape[-1]
    cy, cx = idx // Wc, idx % Wc
    for b in range(2):
        px = ((cx[b].float() + o[b, 0, cy[b], cx[b]]) * 8).clamp(0, 128)
        py = ((cy[b].float() + o[b, 1, cy[b], cx[b]]) * 8).clamp(0, 96)
        assert torch.allclose(sc[b], res[b]["score"], atol=1e-5)
        assert torch.allclose(px, res[b]["px"], atol=1e-3) and torch.allclose(py, res[b]["py"], atol=1e-3)
        assert torch.allclose(d[b, 0, cy[b], cx[b]], res[b]["p_damaged"], atol=1e-5)


def test_loss(model):
    m = model.train()
    t = {"points": torch.tensor([[20.0, 20.0], [60.0, 40.0]]), "boxes": torch.tensor([[10, 10, 30, 30], [50, 30, 70, 50.0]]),
         "ignore_boxes": torch.zeros(0, 4), "damaged": torch.tensor([1.0, float("nan")])}
    t2 = {"points": torch.zeros(0, 2), "boxes": torch.zeros(0, 4), "ignore_boxes": torch.zeros(0, 4), "damaged": torch.zeros(0)}
    out = m([torch.rand(3, 64, 96), torch.rand(3, 64, 96)], [t, t2])
    assert set(out) == {"heatmap", "offset", "damage"} and all(torch.isfinite(v) for v in out.values())
    sum(out.values()).backward()
    assert any(p.grad is not None for n, p in m.named_parameters() if "lora_B" in n)
    m.zero_grad()
    m.eval()
