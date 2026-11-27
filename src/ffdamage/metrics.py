"""Point matching and building-level metrics (ported from dmgdet.eval; point unit only).

Tables (thesis schema): pred (image_id, score, p_damaged, px, py), gt (image_id, px, py, wkt, damage, damaged),
images (image_id, gsd). A prediction matches a GT building if it lies inside the GT polygon buffered by DELTA_M metres
(DELTA_M / gsd px); greedy one-to-one by descending score, nearest GT point first. Further preds inside a matched GT's
buffer = duplicates; preds hitting no classified building = phantoms (preds inside an ignore building: ignored).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely
from scipy.stats import rankdata
from shapely import STRtree

DELTA_M = 1.5
TP, DUP, PHANTOM, IGNORED = 0, 1, 2, 3


def _group_idx(ids: np.ndarray) -> dict:
    return pd.Series(np.arange(len(ids))).groupby(np.asarray(ids), sort=False).indices


def _gsd_for(ids: np.ndarray, images: pd.DataFrame) -> np.ndarray:
    s = images.drop_duplicates("image_id").set_index("image_id")["gsd"]
    g = s.reindex(ids).to_numpy(float)
    if np.isnan(g).any():
        raise ValueError("gt rows reference image_ids missing from images (or gsd is NaN)")
    return g


def _greedy(score, pi, gj, key, npred, ngt) -> np.ndarray:
    order = np.lexsort((key, pi, -score[pi]))
    pred_gt = [-1] * npred
    used = bytearray(ngt)
    for p, g in zip(pi[order].tolist(), gj[order].tolist()):
        if pred_gt[p] >= 0 or used[g]:
            continue
        pred_gt[p] = g
        used[g] = 1
    return np.asarray(pred_gt, dtype=np.int64)


@dataclass
class MatchResult:
    status: np.ndarray    # (npred,) TP/DUP/PHANTOM/IGNORED
    pred_gt: np.ndarray   # (npred,) matched gt row or -1
    gt_pred: np.ndarray   # (ngt,) matching pred row or -1
    gt_npred: np.ndarray  # (ngt,) preds inside the buffered gt polygon
    is_gt: np.ndarray     # (ngt,) classified building (damage >= 0)


def match_points(pred: pd.DataFrame, gt: pd.DataFrame, images: pd.DataFrame, delta_m: float = DELTA_M) -> MatchResult:
    npred, ngt = len(pred), len(gt)
    is_gt = gt["damage"].to_numpy() >= 0
    pimg, gimg = pred["image_id"].to_numpy(), gt["image_id"].to_numpy()
    px, py = pred["px"].to_numpy(float), pred["py"].to_numpy(float)
    gx, gy = gt["px"].to_numpy(float), gt["py"].to_numpy(float)
    score = pred["score"].to_numpy(float)
    buf = shapely.buffer(shapely.from_wkt(gt["wkt"].to_numpy()), delta_m / _gsd_for(gimg, images), quad_segs=4)
    pts = shapely.points(px, py)
    gidx, pidx = _group_idx(gimg), _group_idx(pimg)
    P, G = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    ign_hit = np.zeros(npred, bool)
    for im, pi in pidx.items():
        gi = gidx.get(im)
        if gi is None:
            continue
        cls, ign = gi[is_gt[gi]], gi[~is_gt[gi]]
        if len(cls):
            a, b = STRtree(buf[cls]).query(pts[pi], predicate="intersects")
            P.append(pi[a]); G.append(cls[b])
        if len(ign):
            a, _ = STRtree(buf[ign]).query(pts[pi], predicate="intersects")
            ign_hit[pi[a]] = True
    P, G = np.concatenate(P), np.concatenate(G)
    dist = np.hypot(px[P] - gx[G], py[P] - gy[G])
    pred_gt = _greedy(score, P, G, dist, npred, ngt)
    gt_pred = np.full(ngt, -1, dtype=np.int64)
    matched = pred_gt >= 0
    gt_pred[pred_gt[matched]] = np.nonzero(matched)[0]
    in_matched = np.zeros(npred, bool)
    in_matched[P[gt_pred[G] >= 0]] = True
    dup = in_matched & ~matched
    status = np.full(npred, PHANTOM, dtype=np.int8)
    status[ign_hit & ~matched & ~dup] = IGNORED
    status[dup] = DUP
    status[matched] = TP
    return MatchResult(status, pred_gt, gt_pred, np.bincount(G, minlength=ngt), is_gt)


def _auroc(pos: np.ndarray, s: np.ndarray) -> float:
    npos, nneg = int(pos.sum()), int((~pos).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def damage_metrics(pred: pd.DataFrame, gt: pd.DataFrame, m: MatchResult, damage_threshold: float = 0.5) -> dict:
    """End-to-end damaged recall (damaged GT matched with p_damaged >= thr / damaged GT) and AUROC of p_damaged on
    matched GT with known damage (dmgdet.eval.damage_metrics)."""
    pd_arr = pred["p_damaged"].to_numpy(float)
    matched = m.is_gt & (m.gt_pred >= 0)
    pdm = np.full(len(gt), np.nan)
    pdm[matched] = pd_arr[m.gt_pred[matched]]
    dam = gt["damaged"].to_numpy(float)
    dgt = m.is_gt & (dam == 1)
    known = matched & ~np.isnan(dam)
    return {
        "n_damaged_gt": int(dgt.sum()),
        "n_damaged_found": int((dgt & (pdm >= damage_threshold)).sum()),
        "damaged_recall": float((dgt & (pdm >= damage_threshold)).sum() / dgt.sum()) if dgt.any() else float("nan"),
        "auroc": _auroc(dam[known] == 1, pdm[known]),
    }


def building_metrics(pred: pd.DataFrame, gt: pd.DataFrame, images: pd.DataFrame, score_threshold: float,
                     damage_threshold: float = 0.5, delta_m: float = DELTA_M) -> dict:
    """Metrics at detection cutoff `score_threshold` (keep score >= thr), as dmgdet.eval._cell (overall).

    recall = matched classified GT / classified GT; precision = TP / (TP + duplicates + phantoms) (ignored preds
    excluded); duplicates_per_gt, phantoms_per_gt = counts / classified GT; damaged_recall = damaged GT matched with
    p_damaged >= damage_threshold / damaged GT.
    inspections_per_damaged = inspections / damaged found, as the thesis scripts (80_ax2_recalibration ipf,
    88_e2e_certification ipf): inspections = ALL kept detections with p_damaged >= damage_threshold (damaged, undamaged,
    duplicates, phantoms alike); damaged found = damaged GT matched by such a detection; denominator floored at 1."""
    p = pred[pred["score"] >= score_threshold].reset_index(drop=True)
    gt = gt.reset_index(drop=True)
    m = match_points(p, gt, images, delta_m)
    n = int(m.is_gt.sum())
    nm = int((m.is_gt & (m.gt_pred >= 0)).sum())
    ntp, nd, nph, ni = (int((m.status == c).sum()) for c in (TP, DUP, PHANTOM, IGNORED))
    prec = ntp / (ntp + nd + nph) if (ntp + nd + nph) else float("nan")
    rec = nm / n if n else float("nan")
    dm = damage_metrics(p, gt, m, damage_threshold)
    insp = int((p["p_damaged"].to_numpy(float) >= damage_threshold).sum())
    return {
        "score_threshold": float(score_threshold), "n_gt": n, "n_pred": len(p), "n_tp": ntp, "n_duplicate": nd,
        "n_phantom": nph, "n_ignored": ni, "recall": rec, "precision": prec,
        "f1": 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec > 0 else float("nan"),
        "duplicates_per_gt": nd / n if n else float("nan"), "phantoms_per_gt": nph / n if n else float("nan"),
        "preds_per_gt": len(p) / n if n else float("nan"), **dm,
        "inspections": insp, "inspections_per_damaged": insp / max(dm["n_damaged_found"], 1),
    }


def choose_score_threshold(pred_val: pd.DataFrame, gt_val: pd.DataFrame, images_val: pd.DataFrame) -> float:
    """Thesis `best_f1` operating point (eval.threshold_best_f1): the score maximising F1 = 2TP / (TP + FP + n_gt) on
    validation predictions (duplicates and phantoms are FP, ignored preds neither); evaluated at ends of tie groups."""
    if len(pred_val) == 0:
        return 0.0
    m = match_points(pred_val, gt_val, images_val)
    score = pred_val["score"].to_numpy(float)
    order = np.argsort(-score, kind="stable")
    s = score[order]
    ctp = np.cumsum(m.status[order] == TP)
    cfp = np.cumsum(np.isin(m.status[order], (DUP, PHANTOM)))
    last = np.r_[s[1:] != s[:-1], True]
    f1 = np.where(last, 2 * ctp / np.maximum(ctp + cfp + int(m.is_gt.sum()), 1), -1)
    return float(s[int(np.argmax(f1))])


def threshold_at_budget(pred_val: pd.DataFrame, gt_val: pd.DataFrame, per_building: float = 1.0) -> float:
    k = int(round(per_building * int((gt_val["damage"] >= 0).sum())))
    s = np.sort(pred_val["score"].to_numpy(float))[::-1]
    if len(s) == 0:
        return 0.0
    if k <= 0:
        return float(np.nextafter(s[0], np.inf))
    return float(s[min(k, len(s)) - 1])


def val_metric(pred: pd.DataFrame, images: pd.DataFrame, buildings: pd.DataFrame, per_building: float = 1.0) -> float:
    """Checkpoint score of scripts/xbd/10_train.py (dmgdet.eval.val_metric, higher = better): at the threshold giving
    `per_building` predictions per classified GT building, mean of building F1 and end-to-end damaged recall."""
    gt = buildings[buildings["image_id"].isin(images["image_id"])].reset_index(drop=True)
    if len(pred) == 0 or not (gt["damage"] >= 0).any():
        return 0.0
    p = pred[pred["score"] >= threshold_at_budget(pred, gt, per_building)].reset_index(drop=True)
    m = match_points(p, gt, images)
    tp = int((m.pred_gt >= 0).sum())
    n_fp = int(np.isin(m.status, (DUP, PHANTOM)).sum())
    f1 = 2 * tp / max(2 * tp + n_fp + int(m.is_gt.sum()) - tp, 1)
    dr = damage_metrics(p, gt, m)["damaged_recall"]
    return float((f1 + (0.0 if np.isnan(dr) else dr)) / 2)
