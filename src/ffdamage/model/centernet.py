"""CenterNet-style dense point arm (ported from dmgdet.models.centernet; point arm only, no annotator bias)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ffdamage.model.heads import DamageHead, damage_loss

STRIDE = 8
HEAT_BIAS = -2.19  # sigmoid = 0.1


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(32 if c % 32 == 0 else 1, c)


def gaussian_radius(h: float, w: float, min_overlap: float = 0.7) -> float:
    """CenterNet radius (cells) so a box shifted by it still has IoU >= min_overlap with the GT box (h, w in cells)."""
    a1 = 1.0
    b1 = h + w
    c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(max(b1 ** 2 - 4 * a1 * c1, 0.0))) / 2
    a2 = 4.0
    b2 = 2 * (h + w)
    c2 = (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(max(b2 ** 2 - 4 * a2 * c2, 0.0))) / 2
    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (h + w)
    c3 = (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(max(b3 ** 2 - 4 * a3 * c3, 0.0))) / 2
    return min(r1, r2, r3)


def draw_gaussian(hm: torch.Tensor, cx: int, cy: int, radius: int) -> None:
    """Max-combine a (2r+1)^2 Gaussian (sigma = (2r+1)/6) centred on cell (cx, cy) into hm (H, W), in place."""
    d = 2 * radius + 1
    sigma = d / 6.0
    ax = torch.arange(-radius, radius + 1, dtype=hm.dtype)
    g = torch.exp(-(ax[None, :] ** 2 + ax[:, None] ** 2) / (2 * sigma ** 2))
    H, W = hm.shape
    l, r = min(cx, radius), min(W - cx, radius + 1)
    t, b = min(cy, radius), min(H - cy, radius + 1)
    tgt = hm[cy - t:cy + b, cx - l:cx + r]
    torch.maximum(tgt, g[radius - t:radius + b, radius - l:radius + r], out=tgt)


@torch.no_grad()
def render_targets(points: torch.Tensor, boxes: torch.Tensor, ignore_boxes: torch.Tensor, grid: tuple[int, int],
                   stride: int = STRIDE, min_radius: int = 1, radius_mode: str = "fixed", alpha: float = 0.5):
    """Per-image targets on the (Hc, Wc) grid.

    Returns heat (Hc, Wc) in [0, 1] (exactly 1 at GT centre cells), ign (Hc, Wc) bool (cell centre inside an ignore
    box), cells (k, 2) long (cx, cy) and offsets (k, 2) = point / stride - cell (in [0, 1) unless clamped).
    radius_mode "fixed" (default): CenterNet's IoU-based `gaussian_radius`; "scaled": radius = max(min_radius,
    int(alpha * sqrt(w * h) / stride)), i.e. proportional to the building size (large roofs get a wide Gaussian, so
    off-centre cells are no longer hard negatives)."""
    Hc, Wc = grid
    heat = torch.zeros(Hc, Wc)
    pts = points.detach().float().cpu().reshape(-1, 2)
    bx = boxes.detach().float().cpu().reshape(-1, 4)
    q = pts / stride
    cells = torch.stack([q[:, 0].floor().clamp(0, Wc - 1), q[:, 1].floor().clamp(0, Hc - 1)], 1).long()
    offsets = q - cells.float()
    for i in range(len(pts)):
        w = float(bx[i, 2] - bx[i, 0]) / stride
        h = float(bx[i, 3] - bx[i, 1]) / stride
        if radius_mode == "scaled":
            r = max(min_radius, int(alpha * math.sqrt(max(w * h, 0.0))))
        else:
            r = max(min_radius, int(gaussian_radius(max(h, 1e-3), max(w, 1e-3))))
        draw_gaussian(heat, int(cells[i, 0]), int(cells[i, 1]), r)
    ign = torch.zeros(Hc, Wc, dtype=torch.bool)
    ib = ignore_boxes.detach().float().cpu().reshape(-1, 4)
    if len(ib):
        xs = (torch.arange(Wc) + 0.5) * stride
        ys = (torch.arange(Hc) + 0.5) * stride
        for x0, y0, x1, y1 in ib.tolist():
            ign |= ((ys[:, None] >= y0) & (ys[:, None] <= y1)) & ((xs[None, :] >= x0) & (xs[None, :] <= x1))
    return heat, ign, cells, offsets


def focal_loss(logits: torch.Tensor, gt: torch.Tensor, neg_weight: torch.Tensor | None = None,
               pos_weight: torch.Tensor | None = None) -> torch.Tensor:
    """Penalty-reduced focal loss (CenterNet eq. 1, alpha 2, beta 4), SUMMED (divide by #objects outside).
    Positives: gt == 1, optionally weighted by pos_weight. Negatives: gt < 1, weighted by (1-gt)^4 and optional
    neg_weight (0 = ignored)."""
    logits = logits.float()
    logp, log1mp = F.logsigmoid(logits), F.logsigmoid(-logits)
    p, one_m_p = logits.sigmoid(), (-logits).sigmoid()
    pos = (gt >= 1.0).float()
    if pos_weight is not None:
        pos = pos * pos_weight
    neg = (1.0 - pos) * (1.0 - gt) ** 4
    if neg_weight is not None:
        neg = neg * neg_weight
    return -(pos * one_m_p ** 2 * logp).sum() - (neg * p ** 2 * log1mp).sum()


def size_weights(boxes: torch.Tensor, ref_px: float, gamma: float, wmax: float) -> torch.Tensor:
    """Per-object positive weight for small buildings: clip((ref_px / box_area_px) ** gamma, 1, wmax); 1 if gamma=0."""
    b = boxes.detach().float().reshape(-1, 4)
    area = ((b[:, 2] - b[:, 0]).clamp(min=1) * (b[:, 3] - b[:, 1]).clamp(min=1))
    if gamma <= 0:
        return torch.ones(len(b))
    return (ref_px / area).pow(gamma).clamp(1.0, wmax).cpu()


def peak_negative_loss(logits: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor, kernel: int = 3,
                       min_p: float = 0.1) -> torch.Tensor:
    """Extra focal-negative penalty on predicted LOCAL MAXIMA (k x k max-pool, mask detached) with p >= min_p that lie
    outside every object's Gaussian (gt == 0) and outside ignore regions: exactly the cells that become phantom
    detections. The standard loss averages them with millions of easy background cells. SUMMED."""
    logits = logits.float()
    p = logits.sigmoid()
    with torch.no_grad():
        pk = p.unsqueeze(1)
        is_peak = (F.max_pool2d(pk, kernel, stride=1, padding=kernel // 2) == pk).squeeze(1)
        m = (is_peak & (p >= min_p) & (gt <= 0) & (valid > 0)).float()
    return -(m * p ** 2 * F.logsigmoid(-logits)).sum()


def radius_nms(pts: torch.Tensor, scores: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
    """Greedy distance NMS with a per-point radius: indices kept in descending score order; a point is dropped if a
    kept, higher-scored point i lies strictly closer than radii[i]."""
    order = scores.argsort(descending=True)
    if len(order) < 2:
        return order
    p, r = pts[order].float(), radii[order].float()
    close = torch.cdist(p, p) < r[:, None]  # [i, j]: j inside i's suppression radius
    alive = torch.ones(len(order), dtype=torch.bool, device=pts.device)
    keep = []
    for i in range(len(order)):
        if alive[i]:
            keep.append(i)
            alive &= ~close[i]
            alive[i] = False
    return order[torch.tensor(keep, dtype=torch.long, device=pts.device)]


def extract_peaks(heat: torch.Tensor, kernel: int = 3, topk: int = 600):
    """heat (B, 1, H, W) probabilities -> scores (B, K), flat cell index (B, K) after k x k max-pool suppression."""
    hmax = F.max_pool2d(heat, kernel, stride=1, padding=kernel // 2)
    kept = heat * (hmax == heat).to(heat.dtype)
    B = heat.shape[0]
    k = min(topk, kept[0].numel())
    return kept.reshape(B, -1).topk(k, dim=1)


class CenterNetPoint(nn.Module):
    def __init__(self, backbone: nn.Module, dim: int = 256, topk: int = 600, peak_kernel: int = 3,
                 stride: int = STRIDE, min_radius: int = 1, size_gamma: float = 0.0, size_ref_px: float = 400.0,
                 size_wmax: float = 4.0, peak_neg_weight: float = 0.0, peak_neg_min_p: float = 0.1,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                 radius_mode: str = "fixed", radius_alpha: float = 0.5, peak_nms_px: float = 0.0):
        super().__init__()
        if radius_mode not in ("fixed", "scaled"):
            raise ValueError(radius_mode)
        self.radius_mode, self.radius_alpha, self.peak_nms_px = radius_mode, radius_alpha, peak_nms_px
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        self.dim, self.topk, self.peak_kernel = dim, topk, peak_kernel
        self.stride, self.min_radius = stride, min_radius
        self.size_gamma, self.size_ref_px, self.size_wmax = size_gamma, size_ref_px, size_wmax
        self.peak_neg_weight, self.peak_neg_min_p = peak_neg_weight, peak_neg_min_p
        self.lat16 = nn.Conv2d(dim, dim, 3, padding=1)
        self.lat8 = nn.Conv2d(dim, dim, 3, padding=1)
        self.tower = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), _gn(dim), nn.GELU(),
                                   nn.Conv2d(dim, dim, 3, padding=1), _gn(dim), nn.GELU())
        self.heat = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(), nn.Conv2d(dim, 1, 1))
        self.off = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GELU(), nn.Conv2d(dim, 2, 1))
        self.feat = nn.Conv2d(dim, dim, 1)
        self.damage = DamageHead(dim)
        nn.init.constant_(self.heat[-1].bias, HEAT_BIAS)

    def head_parameters(self):
        """Everything except the backbone."""
        return [p for n, p in self.named_parameters() if not n.startswith("backbone.")]

    def _batch(self, images):
        """Zero-pad bottom/right to a multiple of 32, normalise; padding is zero AFTER normalisation (= mean)."""
        H = -(-max(i.shape[-2] for i in images) // 32) * 32
        W = -(-max(i.shape[-1] for i in images) // 32) * 32
        x = images[0].new_zeros(len(images), 3, H, W)
        for k, im in enumerate(images):
            x[k, :, :im.shape[-2], :im.shape[-1]] = im
        x = (x - self.mean) / self.std
        for k, im in enumerate(images):
            x[k, :, im.shape[-2]:] = 0
            x[k, :, :, im.shape[-1]:] = 0
        return x

    def _trunk(self, images: list[torch.Tensor]):
        return self._trunk_x(self._batch(images))

    def _trunk_x(self, x: torch.Tensor, autocast: bool = True):
        f = self.backbone(x, autocast=autocast)
        p8, p16, p32 = f["p8"], f["p16"], f["p32"]
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="nearest")  # noqa: E731
        p16 = self.lat16(p16 + up(p32, p16))
        p8 = self.lat8(p8 + up(p16, p8))
        return self.tower(p8)

    def _maps(self, images: list[torch.Tensor]):
        t = self._trunk(images)
        return self.heat(t), self.off(t), self.feat(t)

    def raw(self, x: torch.Tensor):
        """x (B, 3, H, W) float32 in [0, 1], H and W multiples of 32 -> (sigmoid(heat), offset, damage_prob), each at
        stride 8. fp32, no autocast, no data-dependent python control flow (ONNX graph). The damage MLP is applied to
        every cell's feature as 1x1 convs."""
        t = self._trunk_x((x - self.mean) / self.std, autocast=False)
        l1, l2 = self.damage.mlp[0], self.damage.mlp[2]
        d = F.conv2d(self.feat(t), l1.weight[:, :, None, None], l1.bias)
        d = F.conv2d(F.gelu(d), l2.weight[:, :, None, None], l2.bias)
        return self.heat(t).sigmoid(), self.off(t), d.sigmoid()

    def forward(self, images, targets=None):
        if not isinstance(images, (list, tuple)):
            images = list(images)
        heat, off, feat = self._maps(images)
        if targets is not None:
            return self._loss(heat, off, feat, targets)
        return self._predict(heat, off, feat, [tuple(i.shape[-2:]) for i in images])

    def _loss(self, heat, off, feat, targets):
        B, _, Hc, Wc = heat.shape
        dev = heat.device
        gts, negw, posw, offs, dmg_logits, dmg_t, off_p, n_obj = [], [], [], [], [], [], [], 0
        for b, t in enumerate(targets):
            pts = t["points"].reshape(-1, 2)
            hm, ign, cells, o = render_targets(pts, t["boxes"], t["ignore_boxes"], (Hc, Wc), self.stride,
                                               self.min_radius, self.radius_mode, self.radius_alpha)
            gts.append(hm.to(dev))
            negw.append((~ign).float().to(dev))
            pw = torch.ones(Hc, Wc)
            if self.size_gamma > 0 and len(pts):
                w = size_weights(t["boxes"], self.size_ref_px, self.size_gamma, self.size_wmax)
                pw[cells[:, 1], cells[:, 0]] = torch.maximum(pw[cells[:, 1], cells[:, 0]], w)
            posw.append(pw.to(dev))
            n_obj += len(pts)
            if len(pts):
                cells = cells.to(dev)
                off_p.append(off[b][:, cells[:, 1], cells[:, 0]].t())
                offs.append(o.to(dev))
                fe = feat[b][:, cells[:, 1], cells[:, 0]].t()
                dmg_logits.append(self.damage(fe))
                dmg_t.append(t["damaged"].reshape(-1).to(dev).float())
        gt, nw = torch.stack(gts), torch.stack(negw)
        n = max(n_obj, 1)
        out = {"heatmap": focal_loss(heat[:, 0], gt, nw, torch.stack(posw) if self.size_gamma > 0 else None) / n}
        if self.peak_neg_weight > 0:
            out["peak_neg"] = self.peak_neg_weight * peak_negative_loss(heat[:, 0], gt, nw, self.peak_kernel,
                                                                        self.peak_neg_min_p) / n
        if off_p:
            out["offset"] = F.l1_loss(torch.cat(off_p), torch.cat(offs), reduction="sum") / n
            out["damage"] = damage_loss(torch.cat(dmg_logits), torch.cat(dmg_t))
        else:
            out["offset"] = off.sum() * 0.0
            out["damage"] = self.damage(feat[:1, :, 0, 0]).sum() * 0.0
        return out

    @torch.no_grad()
    def _predict(self, heat, off, feat, sizes):
        B, _, Hc, Wc = heat.shape
        scores, idx = extract_peaks(heat.sigmoid(), self.peak_kernel, self.topk)
        cy, cx = idx // Wc, idx % Wc
        res = []
        for b in range(B):
            o = off[b][:, cy[b], cx[b]].t()
            fe = feat[b][:, cy[b], cx[b]].t()
            px = (cx[b].float() + o[:, 0]) * self.stride
            py = (cy[b].float() + o[:, 1]) * self.stride
            r = {"score": scores[b], "p_damaged": self.damage(fe).sigmoid(),
                 "px": px.clamp(0, sizes[b][1]), "py": py.clamp(0, sizes[b][0])}
            if self.peak_nms_px > 0:
                k = radius_nms(torch.stack([r["px"], r["py"]], 1), r["score"], torch.full_like(r["px"], self.peak_nms_px))
                r = {n: v[k] for n, v in r.items()}
            res.append(r)
        return res
