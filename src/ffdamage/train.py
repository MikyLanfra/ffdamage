"""Fine-tuning loop for the point arm (ported from scripts/xbd/10_train.py).

AdamW (weight decay 1e-4), linear warm-up over min(500, steps/epoch) steps then cosine to 0 (per step), grad-norm clip 10,
early stopping on the validation checkpoint metric (metrics.val_metric, higher = better), best weights restored at the
end (the thesis loads best.pt before predicting). Without a val set the last epoch is kept.
DINOv3 ConvNeXt has no ViT blocks, so (as in thesis param_groups) all trainable parameters share one lr group.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import pandas as pd
import torch

from ffdamage.data import collate
from ffdamage.metrics import val_metric


def freeze_vit(model) -> None:
    """freeze_backbone=True: nothing under `backbone.vit.` (base weights and LoRA adapters) is trained; pyramid
    projections and heads are."""
    for n, p in model.named_parameters():
        if n.startswith("backbone.vit."):
            p.requires_grad_(False)


def _targets(t, device):
    return {k: v.to(device) for k, v in t.items() if torch.is_tensor(v)}


@torch.no_grad()
def predict_dataset(model, ds, device=None, batch_size: int = 2, workers: int = 0) -> pd.DataFrame:
    """Whole-chip predictions (image_id, score, p_damaged, px, py) in the dataset's pixel coordinates."""
    device = device or next(model.parameters()).device
    model.eval()
    ids = ds.ids
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=workers, collate_fn=collate)
    rows, k = [], 0
    for imgs, _ in loader:
        for o in model([im.to(device) for im in imgs]):
            n = len(o["score"])
            rows.append(pd.DataFrame({"image_id": [ids[k]] * n, "score": o["score"].float().cpu().numpy(),
                                      "p_damaged": o["p_damaged"].float().cpu().numpy(),
                                      "px": o["px"].float().cpu().numpy(), "py": o["py"].float().cpu().numpy()}))
            k += 1
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["image_id", "score", "p_damaged", "px", "py"])


@torch.no_grad()
def val_loss(model, ds, device, batch_size: int = 2, workers: int = 0) -> float:
    """Mean summed loss over whole validation chips (train mode as thesis: no dropout / BN in this model)."""
    model.train()
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=workers, collate_fn=collate)
    tot, n = 0.0, 0
    for imgs, tgts in loader:
        losses = model([im.to(device) for im in imgs], [_targets(t, device) for t in tgts])
        tot += float(sum(losses.values())) * len(imgs)
        n += len(imgs)
    return tot / max(n, 1)


def _state(model):
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if not k.startswith("backbone.vit.") or k in trainable}


def train(model, train_ds, val_ds=None, epochs: int = 12, batch_size: int = 8, lr: float = 1e-4, patience: int = 4,
          val_every: int = 1, freeze_backbone: bool = True, out_dir: str | None = None, device=None, workers: int = 0,
          seed: int = 0, damage_weight: float = 1.0, eval_batch_size: int = 2, per_building: float = 1.0,
          weight_decay: float = 1e-4, clip: float = 10.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if freeze_backbone:
        freeze_vit(model)
    params = [p for p in model.parameters() if p.requires_grad]
    loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=workers, collate_fn=collate,
        drop_last=len(train_ds) >= batch_size, persistent_workers=workers > 0)
    opt = torch.optim.AdamW([{"params": params, "lr": lr}], lr=lr, weight_decay=weight_decay)
    steps, warm = epochs * len(loader), min(500, len(loader))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    if out_dir:
        os.makedirs(os.path.join(out_dir, "weights"), exist_ok=True)
    if val_ds is not None:
        val_images, val_gt = val_ds.gt_table()

    hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_metric": [], "seconds": []}
    best, best_state, bad, t0 = -float("inf"), None, 0, time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        run_l, n = {}, 0
        for imgs, tgts in loader:
            loss_dict = model([im.to(device) for im in imgs], [_targets(t, device) for t in tgts])
            loss = sum(v * (damage_weight if k == "damage" else 1.0) for k, v in loss_dict.items())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            sched.step()
            for k, v in loss_dict.items():
                run_l[k] = run_l.get(k, 0.0) + v.item()
            n += 1
        tl = {k: v / max(n, 1) for k, v in run_l.items()}
        hist["epoch"].append(epoch)
        hist["train_loss"].append(sum(tl.values()))
        for k, v in tl.items():
            hist.setdefault(f"train_{k}", []).append(v)
        validate = val_ds is not None and (epoch % val_every == 0 or epoch == epochs)
        metric = float("nan")
        if validate:
            pred = predict_dataset(model, val_ds, device, eval_batch_size, workers)
            metric = float(val_metric(pred, val_images, val_gt, per_building))
            hist["val_loss"].append(val_loss(model, val_ds, device, eval_batch_size, workers))
        else:
            hist["val_loss"].append(float("nan"))
        hist["val_metric"].append(metric)
        hist["seconds"].append(time.time() - t0)
        if out_dir:
            pd.DataFrame(hist).to_csv(os.path.join(out_dir, "log.csv"), index=False)
        if val_ds is None:  # no validation: keep the last epoch
            best_state = _state(model)
            continue
        if not validate:
            continue
        state = _state(model)
        if out_dir:
            torch.save(state, os.path.join(out_dir, "weights", "last.pt"))
        if metric > best:
            best, bad, best_state = metric, 0, state
            if out_dir:
                torch.save(state, os.path.join(out_dir, "weights", "best.pt"))
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    hist["best_val_metric"] = best
    return model, hist
