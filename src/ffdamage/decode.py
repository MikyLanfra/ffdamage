"""Numpy decode of the dense maps (== CenterNetPoint._predict for one image)."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _max_pool(h: np.ndarray, k: int) -> np.ndarray:
    p = k // 2
    hp = np.pad(h, p, constant_values=-np.inf)
    return sliding_window_view(hp, (k, k)).max(axis=(-2, -1))


def radius_nms(pts: np.ndarray, scores: np.ndarray, radius: float) -> np.ndarray:
    """Indices kept (descending score): a point is dropped if a kept, higher-scored point lies strictly closer than radius."""
    order = np.argsort(-scores, kind="stable")
    if len(order) < 2:
        return order
    p = pts[order].astype(np.float32)
    d = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))
    close = d < np.float32(radius)
    alive = np.ones(len(order), bool)
    keep = []
    for i in range(len(order)):
        if alive[i]:
            keep.append(i)
            alive &= ~close[i]
            alive[i] = False
    return order[np.asarray(keep, dtype=np.int64)]


def _bilinear(h: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y0 = np.clip(np.floor(y).astype(np.int64), 0, h.shape[0] - 1)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, h.shape[1] - 1)
    y1, x1 = np.minimum(y0 + 1, h.shape[0] - 1), np.minimum(x0 + 1, h.shape[1] - 1)
    fy, fx = y - y0, x - x0
    return (h[y0, x0] * (1 - fy) * (1 - fx) + h[y0, x1] * (1 - fy) * fx
            + h[y1, x0] * fy * (1 - fx) + h[y1, x1] * fy * fx)


def saddle_ratio(heat: np.ndarray, a, b, n_per_cell: int = 2) -> float:
    """Lowest heat along the segment between peak cells a = (y, x) and b, divided by the lower of the two peaks."""
    L = max(2, int(np.ceil(np.hypot(a[0] - b[0], a[1] - b[1]) * n_per_cell)) + 1)
    v = _bilinear(heat, np.linspace(a[0], b[0], L), np.linspace(a[1], b[1], L))
    return float(v.min() / max(min(v[0], v[-1]), 1e-6))


def saddle_suppress(heat: np.ndarray, cy, cx, scores, threshold: float, radius_cells: float) -> np.ndarray:
    """Indices kept (descending score): a peak is dropped if a kept, higher-scored peak lies strictly closer than
    radius_cells and the heat map never dips below threshold x the lower peak between them (one roof, two peaks)."""
    order = np.argsort(-np.asarray(scores), kind="stable")
    cell = np.c_[cy, cx].astype(np.float64)
    d = np.sqrt(((cell[:, None] - cell[None]) ** 2).sum(-1))
    kept: list[int] = []
    for i in order:
        if not any(d[i, j] < radius_cells and saddle_ratio(heat, cell[i], cell[j]) >= threshold for j in kept):
            kept.append(int(i))
    return np.asarray(kept, dtype=np.int64)


def damage_weighted_score(score, p_damaged, weight: float):
    """Damage-weighted ranking: s (1 + w p) / (1 + w). Same order as s (1 + w p); the division keeps it in [0, 1]."""
    return score * (1 + weight * p_damaged) / (1 + weight) if weight else score


def decode_points(heat_prob, offset, damage_prob, stride=8, peak_kernel=3, topk=600, score_threshold=0.0,
                  nms_px=0.0, size_hw=None, saddle_threshold=0.0, saddle_radius_cells=8.0,
                  damage_weight=0.0) -> dict:
    """saddle_threshold > 0 turns on the saddle test (drone imagery: 0.5 with radius 8 cells); 0 = off.
    damage_weight > 0 returns `damage_weighted_score` as the score, and score_threshold applies to it."""
    heat = np.asarray(heat_prob)
    heat = heat.reshape(heat.shape[-2:]).astype(np.float32)
    dmg = np.asarray(damage_prob)
    dmg = dmg.reshape(dmg.shape[-2:])
    off = np.asarray(offset)
    off = off.reshape(2, *off.shape[-2:])
    Hc, Wc = heat.shape
    kept = heat * (_max_pool(heat, peak_kernel) == heat).astype(np.float32)
    flat = kept.reshape(-1)
    k = min(topk, flat.size)
    idx = np.argsort(-flat, kind="stable")[:k]
    cy, cx = idx // Wc, idx % Wc
    px = (cx.astype(np.float32) + off[0, cy, cx]) * stride
    py = (cy.astype(np.float32) + off[1, cy, cx]) * stride
    if size_hw is None:
        size_hw = (Hc * stride, Wc * stride)
    r = {"px": np.clip(px, 0, size_hw[1]), "py": np.clip(py, 0, size_hw[0]), "score": flat[idx],
         "p_damaged": dmg[cy, cx]}
    if nms_px > 0:
        keep = radius_nms(np.stack([r["px"], r["py"]], 1), r["score"], nms_px)
        r = {n: v[keep] for n, v in r.items()}
        cy, cx = cy[keep], cx[keep]
    # the weighted score is at most the raw one, so this filter never drops a peak the final one would keep
    m = r["score"] >= score_threshold
    r, cy, cx = {n: v[m] for n, v in r.items()}, cy[m], cx[m]
    if saddle_threshold > 0 and len(r["score"]) > 1:
        # on the raw score, after the filter: a peak below it could only suppress lower peaks, dropped anyway
        keep = saddle_suppress(heat, cy, cx, r["score"], saddle_threshold, saddle_radius_cells)
        r = {n: v[keep] for n, v in r.items()}
    if damage_weight > 0:
        r["score"] = damage_weighted_score(r["score"], r["p_damaged"], damage_weight)
        order = np.argsort(-r["score"], kind="stable")
        order = order[r["score"][order] >= score_threshold]
        r = {n: v[order] for n, v in r.items()}
    return r
