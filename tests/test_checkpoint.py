import json
import os

import pytest
import torch

from ffdamage.checkpoint import load_full, load_thesis_run, save_full
from ffdamage.lora import merge_lora
from ffdamage.model import build_model, tiny_backbone_dir

CFG = {"out": 32, "lora_rank": 4, "topk": 20}


def _randomise(m):
    for n, q in m.named_parameters():
        if "lora_B" in n or "heat.2" in n:
            q.data.normal_(0, 0.1)


def _fake_run(tmp_path, bb, extra=None):
    m = build_model(CFG, bb).eval()
    _randomise(m)
    run = tmp_path / "run"
    (run / "weights").mkdir(parents=True)
    args = {"arm": "centernet_point", "lora_rank": 4, "lora_alpha": 0.0, "model_cfg": json.dumps({"out": 32, "topk": 20})}
    json.dump(args, open(run / "args.json", "w"))
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("backbone.vit.") or "lora_" in k}
    sd.update(extra or {})
    torch.save(sd, run / "weights" / "best.pt")
    return m, str(run)


def test_thesis_run(tmp_path):
    bb = tiny_backbone_dir(tmp_path / "bb")
    m, run = _fake_run(tmp_path, bb)
    m2 = load_thesis_run(run, bb)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        for u, v in zip(m.raw(x), m2.raw(x)):
            assert torch.allclose(u, v, atol=1e-6)


def test_thesis_run_unexpected(tmp_path):
    bb = tiny_backbone_dir(tmp_path / "bb")
    _, run = _fake_run(tmp_path, bb, {"annot.raw": torch.zeros(3)})
    with pytest.raises(AssertionError):
        load_thesis_run(run, bb)


def test_thesis_run_missing_head(tmp_path):
    bb = tiny_backbone_dir(tmp_path / "bb")
    _, run = _fake_run(tmp_path, bb)
    p = os.path.join(run, "weights", "best.pt")
    sd = torch.load(p)
    sd.pop("lat8.weight")
    torch.save(sd, p)
    with pytest.raises(AssertionError):
        load_thesis_run(run, bb)


@pytest.mark.parametrize("merge", [False, True])
def test_full_roundtrip(tmp_path, merge):
    bb = tiny_backbone_dir(tmp_path / "bb")
    m = build_model(CFG, bb).eval()
    _randomise(m)
    if merge:
        merge_lora(m)
    f = str(tmp_path / "full.pt")
    save_full(m, f, {"gsd_m": 0.5, "score_threshold": 0.3, "source_run": "x"})
    m2, meta = load_full(f)
    assert meta["gsd_m"] == 0.5 and meta["stride"] == 8 and meta["mean"] == pytest.approx([0.485, 0.456, 0.406])
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        for u, v in zip(m.raw(x), m2.raw(x)):
            assert torch.allclose(u, v, atol=1e-6)
    r1, r2 = m([x[0]]), m2([x[0]])
    assert torch.allclose(r1[0]["score"], r2[0]["score"], atol=1e-6)
