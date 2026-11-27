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


def decode_points(heat_prob, offset, damage_prob, stride=8, peak_kernel=3, topk=600, score_threshold=0.0,
                  nms_px=0.0, size_hw=None) -> dict:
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
    m = r["score"] >= score_threshold
    return {n: v[m] for n, v in r.items()}
