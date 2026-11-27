import time

import numpy as np
import pandas as pd
import pytest
import torch

from ffdamage.data import ChipDataset
from ffdamage.model import build_model, tiny_backbone_dir
from ffdamage.train import predict_dataset, train
from test_data import fc, square_feature, write_chip

CFG = {"out": 32, "lora_rank": 4, "topk": 30}


@pytest.fixture(scope="module")
def bb(tmp_path_factory):
    return tiny_backbone_dir(tmp_path_factory.mktemp("bb"))


def make_ds(d, damaged=True, **kw):
    feats = []
    for k, seed in enumerate((0, 1)):
        tf, _ = write_chip(d / f"c{k}.tif", seed=seed, size=64, origin_lonlat=(85.3 + 0.01 * k, 27.7))
        for (x0, y0, x1, y1) in [(8, 8, 24, 20), (36, 30, 52, 46)]:
            feats.append(square_feature(tf, "EPSG:3857", x0, y0, x1, y1, {"damaged": float((x0 > 20) ^ k)} if damaged else {}))
    return ChipDataset(d, fc(*feats), **kw)


def test_overfit_and_freeze(tmp_path, bb):
    torch.manual_seed(0)
    ds = make_ds(tmp_path)
    model = build_model(CFG, bb)
    before = {k: v.clone() for k, v in model.state_dict().items() if k.startswith("backbone.vit.")}
    head0 = model.heat[0].weight.detach().clone()
    t0 = time.time()
    model, h = train(model, ds, ds, epochs=4, batch_size=2, lr=3e-3, patience=10, out_dir=str(tmp_path / "out"),
                     device="cpu")
    dt = (time.time() - t0) / 4
    print(f"cpu s/epoch (2 chips 64x64, tiny): {dt:.2f}")
    assert len(h["train_loss"]) == len(h["val_loss"]) == len(h["val_metric"]) == 4
    assert h["train_loss"][-1] < h["train_loss"][0] and np.isfinite(h["val_loss"]).all()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert not torch.equal(head0, model.heat[0].weight)
    assert (tmp_path / "out/weights/best.pt").exists() and (tmp_path / "out/log.csv").exists()
    pred = predict_dataset(model, ds)
    assert set(pred.columns) == {"image_id", "score", "p_damaged", "px", "py"} and len(pred) == 2 * 30


def test_lora_trains_when_unfrozen(tmp_path, bb):
    torch.manual_seed(0)
    ds = make_ds(tmp_path)
    model = build_model(CFG, bb)
    sd0 = {k: v.clone() for k, v in model.state_dict().items() if k.startswith("backbone.vit.")}
    model, h = train(model, ds, None, epochs=2, batch_size=2, lr=3e-3, freeze_backbone=False, device="cpu")
    sd = model.state_dict()
    assert any(not torch.equal(v, sd[k]) for k, v in sd0.items() if "lora_B" in k)
    assert all(torch.equal(v, sd[k]) for k, v in sd0.items() if ".base." in k)
    assert len(h["train_loss"]) == 2


def test_no_damage_labels(tmp_path, bb):
    torch.manual_seed(0)
    ds = make_ds(tmp_path, damaged=False)
    assert torch.isnan(ds[0][1]["damaged"]).all()
    model = build_model(CFG, bb)
    model.train()
    imgs, tg = zip(*[ds[0], ds[1]])
    losses = model(list(imgs), list(tg))
    assert losses["damage"] == 0 and all(torch.isfinite(v) for v in losses.values())
    model, h = train(model, ds, ds, epochs=2, batch_size=2, lr=1e-3, device="cpu")
    assert np.isfinite(h["train_loss"]).all() and h["train_damage"] == [0.0, 0.0]


def test_early_stopping_and_best_restore(tmp_path, bb):
    ds = make_ds(tmp_path)
    model = build_model(CFG, bb)
    model, h = train(model, ds, ds, epochs=6, batch_size=2, lr=0.0, patience=2, device="cpu")
    assert len(h["epoch"]) == 3  # metric constant: best at epoch 1, stops after 2 non-improving validations
