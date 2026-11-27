
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from ffdamage.metrics import (DUP, PHANTOM, TP, building_metrics, choose_score_threshold, match_points,
                              threshold_at_budget, val_metric)



def gt_row(iid, x0, y0, x1, y1, damaged):
    p = box(x0, y0, x1, y1)
    return {"image_id": iid, "building_uid": f"{iid}:{x0}", "damage": 0 if damaged == damaged else -1,
            "damaged": damaged, "wkt": p.wkt, "px": (x0 + x1) / 2, "py": (y0 + y1) / 2}


def hand_case():
    images = pd.DataFrame({"image_id": ["a"], "gsd": [0.5]})
    gt = pd.DataFrame([gt_row("a", 15, 15, 25, 25, 1.0), gt_row("a", 55, 55, 65, 65, 0.0)])
    pred = pd.DataFrame({"image_id": "a", "score": [0.9, 0.8, 0.7, 0.6], "p_damaged": [0.8, 0.7, 0.2, 0.9],
                         "px": [20.0, 22.0, 60.0, 100.0], "py": [20.0, 22.0, 60.0, 100.0]})
    return pred, gt, images


def test_match_status():
    pred, gt, images = hand_case()
    m = match_points(pred, gt, images)
    assert m.status.tolist() == [TP, DUP, TP, PHANTOM]
    assert m.pred_gt.tolist() == [0, -1, 1, -1] and m.gt_pred.tolist() == [0, 2] and m.gt_npred.tolist() == [2, 1]


def test_match_radius_buffer():
    pred, gt, images = hand_case()
    pred = pred.iloc[:1].copy()
    pred["px"], pred["py"] = 28.0, 20.0  # 3 px = 1.5 m outside the polygon edge: inside buffer (1.5 m / 0.5 gsd = 3 px)
    assert match_points(pred, gt, images).status.tolist() == [TP]
    pred["px"] = 28.5
    assert match_points(pred, gt, images).status.tolist() == [PHANTOM]


def test_ignore_building():
    pred, gt, images = hand_case()
    gt.loc[1, ["damage", "damaged"]] = [-1, np.nan]
    m = match_points(pred, gt, images)
    assert m.status.tolist() == [TP, DUP, 3, PHANTOM] and not m.is_gt[1]


def test_building_metrics_hand():
    pred, gt, images = hand_case()
    r = building_metrics(pred, gt, images, 0.0)
    assert r["n_gt"] == 2 and r["recall"] == 1.0 and r["precision"] == 0.5
    assert r["duplicates_per_gt"] == 0.5 and r["phantoms_per_gt"] == 0.5
    assert r["damaged_recall"] == 1.0 and r["n_damaged_found"] == 1
    assert r["inspections"] == 3 and r["inspections_per_damaged"] == 3.0  # p_damaged >= .5: preds 0, 1, 3
    r = building_metrics(pred, gt, images, 0.75)
    assert r["n_pred"] == 2 and r["recall"] == 0.5 and r["precision"] == 0.5 and r["inspections_per_damaged"] == 2.0
    r = building_metrics(pred, gt, images, 2.0)
    assert r["n_pred"] == 0 and r["recall"] == 0.0 and np.isnan(r["precision"])


def test_choose_threshold_hand():
    pred, gt, images = hand_case()
    # F1 after each prediction: 2/3, 1/2, 4/5, 2/3 -> best at 0.7
    assert choose_score_threshold(pred, gt, images) == 0.7
    assert choose_score_threshold(pred.iloc[:0], gt, images) == 0.0
    assert threshold_at_budget(pred, gt, 1.0) == 0.8


def synthetic(seed=0, n_img=3, n=25):
    rng = np.random.default_rng(seed)
    images = pd.DataFrame({"image_id": [f"i{k}" for k in range(n_img)], "gsd": rng.uniform(0.3, 0.8, n_img)})
    rows, preds = [], []
    for iid in images.image_id:
        xy = rng.uniform(10, 490, (n, 2))
        for x, y in xy:
            w, h = rng.uniform(6, 20, 2)
            dam = float(rng.random() < 0.4) if rng.random() < 0.9 else np.nan
            rows.append(gt_row(iid, x - w / 2, y - h / 2, x + w / 2, y + h / 2, dam))
        keep = rng.random(n) < 0.8
        jit = xy[keep] + rng.normal(0, 4, (keep.sum(), 2))
        extra = rng.uniform(0, 500, (15, 2))
        dup = xy[:5] + rng.normal(0, 3, (5, 2))
        pts = np.vstack([jit, extra, dup])
        preds.append(pd.DataFrame({"image_id": iid, "score": rng.random(len(pts)), "p_damaged": rng.random(len(pts)),
                                   "px": pts[:, 0], "py": pts[:, 1]}))
    gt = pd.DataFrame(rows)
    gt["damage"] = gt["damage"].astype("int8")
    return pd.concat(preds, ignore_index=True), gt, images
