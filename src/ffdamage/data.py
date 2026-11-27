"""GeoTIFF chips + GeoJSON building polygons -> (image, target) pairs (ported from dmgdet.data.XBDTiles / dmgdet.gt).

Point target = polygon centroid, representative point if the centroid is outside (gt.point_target); boxes = polygon
bounds; polygons are clipped to the chip and dropped below MIN_AREA_PX (gt.clip_polygon). One affine map per sample
(flips -> rot90 -> random crop) is applied identically to image, points, boxes; buildings cut by the crop edge become
ignore boxes (data.XBDTiles._target). `damaged` = 1/0 from the feature property, NaN when absent/null.
"""

from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
import pandas as pd
import torch
from pyproj import CRS, Transformer
from shapely.affinity import affine_transform
from shapely.geometry import MultiPolygon, Polygon, box as sbox, shape
from shapely.ops import transform as shp_transform
from shapely.validation import make_valid

from ffdamage.geo import gsd_of, read_tile, resample_to_gsd

MIN_AREA_PX = 4.0
_YES, _NO = {"1", "true", "yes", "y", "damaged"}, {"0", "false", "no", "n", "undamaged"}


def damaged_value(v) -> float:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return float("nan")
    if isinstance(v, str):
        s = v.strip().lower()
        return 1.0 if s in _YES else 0.0 if s in _NO else float("nan")
    return float(bool(v))


def clip_polygon(poly, width: float, height: float):
    """Clip to [0,w]x[0,h]; largest Polygon part or None if area < MIN_AREA_PX (gt.clip_polygon, holes kept)."""
    if not poly.is_valid:
        poly = make_valid(poly)
    poly = poly.intersection(sbox(0, 0, width, height))
    parts, stack = [], [poly]
    while stack:
        g = stack.pop()
        if g.is_empty:
            continue
        if isinstance(g, Polygon):
            parts.append(g)
        elif hasattr(g, "geoms"):
            stack.extend(g.geoms)
    if not parts:
        return None
    poly = max(parts, key=lambda p: p.area)
    return None if len(poly.exterior.coords) - 1 < 3 or poly.area < MIN_AREA_PX else poly


def point_target(poly) -> tuple[float, float]:
    c = poly.centroid
    if not poly.contains(c):
        c = poly.representative_point()
    return float(c.x), float(c.y)


def _largest(g):
    if isinstance(g, Polygon):
        return g
    parts = [p for p in getattr(g, "geoms", []) if isinstance(p, (Polygon, MultiPolygon))]
    flat = [q for p in parts for q in (p.geoms if isinstance(p, MultiPolygon) else [p])]
    return max(flat, key=lambda q: q.area) if flat else None


def _target(rows, M, win) -> dict:
    """Targets inside crop window `win` after affine M (3x3); rows = dicts(poly, px, py, damaged) in chip pixels."""
    x0w, y0w, x1w, y1w = win
    wbox = sbox(*win)
    aff = [M[0, 0], M[0, 1], M[1, 0], M[1, 1], M[0, 2], M[1, 2]]
    boxes, points, damaged, ignore = [], [], [], []

    def clip_ignore(b):
        b = [max(b[0], x0w) - x0w, max(b[1], y0w) - y0w, min(b[2], x1w) - x0w, min(b[3], y1w) - y0w]
        if b[2] - b[0] > 0.5 and b[3] - b[1] > 0.5:
            ignore.append(b)

    for r in rows:
        poly = affine_transform(r["poly"], aff)
        p = M @ np.array([r["px"], r["py"], 1.0])
        bx = poly.bounds
        if not (x0w <= p[0] < x1w and y0w <= p[1] < y1w):
            if poly.intersects(wbox):  # cut by the crop edge, point outside: unknown background
                clip_ignore(poly.intersection(wbox).bounds)
            continue
        if not (bx[0] >= x0w and bx[1] >= y0w and bx[2] <= x1w and bx[3] <= y1w):  # clipped by the window
            q = _largest(poly.intersection(wbox))
            if q is None or q.area < 1e-6 or q.bounds[2] - q.bounds[0] < 1 or q.bounds[3] - q.bounds[1] < 1:
                clip_ignore(poly.intersection(wbox).bounds)
                continue
            bx = q.bounds
        boxes.append([bx[0] - x0w, bx[1] - y0w, bx[2] - x0w, bx[3] - y0w])
        points.append([p[0] - x0w, p[1] - y0w])
        damaged.append(r["damaged"])
    f = lambda a, n: torch.tensor(np.asarray(a, dtype=np.float32).reshape(-1, n))  # noqa: E731
    return {"points": f(points, 2), "boxes": f(boxes, 4), "ignore_boxes": f(ignore, 4),
            "damaged": torch.tensor(np.asarray(damaged, dtype=np.float32).reshape(-1))}


def _load_labels(labels):
    if isinstance(labels, (str, os.PathLike)):
        with open(labels) as fh:
            labels = json.load(fh)
    crs = "EPSG:4326"
    name = ((labels.get("crs") or {}).get("properties") or {}).get("name")
    if name:
        crs = name
    feats = labels["features"] if labels.get("type") == "FeatureCollection" else [labels]
    return feats, crs


class ChipDataset(torch.utils.data.Dataset):
    """chips: directory of GeoTIFFs or list of paths. labels_geojson: path / dict (FeatureCollection of Polygon or
    MultiPolygon features; CRS EPSG:4326 unless the file has a `crs` member or `labels_crs` is given).
    gsd_m: resample chips to this ground sampling distance (None = native). augment: random flips; rot90 (default =
    augment): random multiples of 90 degrees; crop: random square crop in pixels (0 = whole chip).
    Yields (image float [3, H, W] in [0, 1], target dict: points [N,2], boxes [N,4] xyxy, ignore_boxes [M,4], damaged [N])."""

    def __init__(self, chips, labels_geojson, gsd_m: float | None = None, augment: bool = False,
                 rot90: bool | None = None, crop: int = 0, damage_property: str = "damaged", labels_crs=None):
        if isinstance(chips, (str, os.PathLike)):
            chips = sorted(glob.glob(os.path.join(chips, "*.tif")) + glob.glob(os.path.join(chips, "*.tiff")))
        self.paths = [str(p) for p in chips]
        self.ids = [os.path.splitext(os.path.basename(p))[0] for p in self.paths]
        self.gsd_m, self.augment, self.crop = gsd_m, augment, crop
        self.rot90 = augment if rot90 is None else rot90
        feats, crs = _load_labels(labels_geojson)
        self.label_crs = CRS.from_user_input(labels_crs or crs)
        self.geoms, self.damaged = [], []
        for ft in feats:
            if not ft.get("geometry"):
                continue
            g = shape(ft["geometry"])
            val = damaged_value((ft.get("properties") or {}).get(damage_property))
            for part in (g.geoms if isinstance(g, MultiPolygon) else [g]):
                if isinstance(part, Polygon) and not part.is_empty:
                    self.geoms.append(part)
                    self.damaged.append(val)
        self._proj: dict[str, tuple[list, np.ndarray]] = {}
        self._info: dict[int, dict] = {}

    def __len__(self):
        return len(self.paths)

    def _projected(self, crs):
        crs = CRS.from_user_input(crs)
        key = crs.to_wkt()
        if key not in self._proj:
            if crs == self.label_crs:
                gs = list(self.geoms)
            else:
                tr = Transformer.from_crs(self.label_crs, crs, always_xy=True).transform
                gs = [shp_transform(tr, g) for g in self.geoms]
            self._proj[key] = (gs, np.array([g.bounds for g in gs], float).reshape(-1, 4))
        return self._proj[key]

    def _read(self, i):
        arr, tf, crs = read_tile(self.paths[i])
        gsd = gsd_of(tf, crs, arr.shape[:2])
        if self.gsd_m is not None:
            arr, tf = resample_to_gsd(arr, tf, gsd, self.gsd_m)
            gsd = self.gsd_m
        return arr, tf, crs, gsd

    def _chip(self, i, arr, tf, crs, gsd):
        if i in self._info:
            return self._info[i]
        H, W = arr.shape[:2]
        gs, b = self._projected(crs)
        (ax, ay), (bx, by) = tf @ (0, 0), tf @ (W, H)
        sel = np.nonzero((b[:, 0] <= max(ax, bx)) & (b[:, 2] >= min(ax, bx))
                         & (b[:, 1] <= max(ay, by)) & (b[:, 3] >= min(ay, by)))[0]
        inv = ~tf
        par = [inv.a, inv.b, inv.d, inv.e, inv.c, inv.f]
        rows = []
        for j in sel:
            q = clip_polygon(affine_transform(gs[j], par), W, H)
            if q is None:
                continue
            px, py = point_target(q)
            rows.append({"poly": q, "px": px, "py": py, "damaged": self.damaged[j]})
        self._info[i] = {"rows": rows, "size": (W, H), "gsd": gsd}
        return self._info[i]

    def __getitem__(self, i):
        fh = self.augment and bool(torch.rand(1) < 0.5)
        fv = self.augment and bool(torch.rand(1) < 0.5)
        rot = int(torch.randint(0, 4, (1,))) if self.rot90 else 0
        return self.get(i, fh, fv, rot, None)

    def get(self, i: int, flip_h: bool = False, flip_v: bool = False, rot: int = 0, crop_xy=None):
        arr, tf, crs, gsd = self._read(i)
        rows = self._chip(i, arr, tf, crs, gsd)["rows"]
        H, W = arr.shape[:2]
        img = torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255
        M = np.eye(3)
        if flip_h:
            img = img.flip(-1)
            M = np.array([[-1, 0, W], [0, 1, 0], [0, 0, 1.0]]) @ M
        if flip_v:
            img = img.flip(-2)
            M = np.array([[1, 0, 0], [0, -1, H], [0, 0, 1.0]]) @ M
        for _ in range(rot % 4):  # torch.rot90 on (H, W): new_x = y, new_y = W - x
            img = torch.rot90(img, 1, dims=(-2, -1))
            M = np.array([[0, 1, 0], [-1, 0, W], [0, 0, 1.0]]) @ M
            W, H = H, W
        win = (0.0, 0.0, float(W), float(H))
        if self.crop and (self.crop < W or self.crop < H):
            cw, ch = min(self.crop, W), min(self.crop, H)
            if crop_xy is None:
                crop_xy = (int(torch.randint(0, W - cw + 1, (1,))), int(torch.randint(0, H - ch + 1, (1,))))
            win = (float(crop_xy[0]), float(crop_xy[1]), float(crop_xy[0] + cw), float(crop_xy[1] + ch))
            img = img[:, crop_xy[1]:crop_xy[1] + ch, crop_xy[0]:crop_xy[0] + cw]
        return img, _target(rows, M, win)

    def gt_table(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(images, buildings) in the thesis table schema (chip pixels, un-augmented) for ffdamage.metrics.
        damage = 0 for every building (= classified), damaged = 1/0/NaN."""
        im, bl = [], []
        for i, iid in enumerate(self.ids):
            if i not in self._info:
                self._chip(i, *self._read(i))
            info = self._info[i]
            im.append({"image_id": iid, "gsd": info["gsd"]})
            for k, r in enumerate(info["rows"]):
                bl.append({"image_id": iid, "building_uid": f"{iid}:{k}", "damage": 0, "damaged": r["damaged"],
                           "wkt": r["poly"].wkt, "px": r["px"], "py": r["py"]})
        cols = ["image_id", "building_uid", "damage", "damaged", "wkt", "px", "py"]
        return pd.DataFrame(im), pd.DataFrame(bl, columns=cols)


def collate(batch):
    return tuple(zip(*batch))


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


class FrameDataset(torch.utils.data.Dataset):
    """Raw, non-georeferenced images (e.g. drone frames) + building polygons in native pixel coordinates.

    images: directory or list of paths. labels_geojson: FeatureCollection whose Polygon / MultiPolygon geometries
    are native pixel coordinates (x right, y down) of the image named by property `image_property` (file name).
    frames: {file name: {"gsd_m": native ground sampling distance in m}}. Each image is resampled to `gsd_m` and cut
    into `tile` px windows with `overlap` (as the thesis Nepal tiles); one item = one window, augmented like
    ChipDataset (flips, rot90). cache_dir: resampled frames are written there once as JPEG (q 95) and re-read.
    Images without any label feature are kept (all background) only when `keep_empty`."""

    def __init__(self, images, labels_geojson, frames: dict, gsd_m: float, tile: int = 1024, overlap: int = 128,
                 augment: bool = False, rot90: bool | None = None, cache_dir: str | None = None,
                 damage_property: str = "damaged", image_property: str = "image", keep_empty: bool = True):
        from PIL import Image

        from ffdamage.serve import window_starts

        if isinstance(images, (str, os.PathLike)):
            images = sorted(p for p in glob.glob(os.path.join(images, "*")) if p.lower().endswith(IMAGE_SUFFIXES))
        feats, _ = _load_labels(labels_geojson)
        polys: dict[str, list] = {}
        for ft in feats:
            name = (ft.get("properties") or {}).get(image_property)
            if not ft.get("geometry") or name is None:
                continue
            g = shape(ft["geometry"])
            val = damaged_value((ft.get("properties") or {}).get(damage_property))
            for part in (g.geoms if isinstance(g, MultiPolygon) else [g]):
                if isinstance(part, Polygon) and not part.is_empty:
                    polys.setdefault(str(name), []).append((part, val))
        self.paths, self.names, self.scale, self.size, self.polys = [], [], [], [], []
        for p in map(str, images):
            name = os.path.basename(p)
            if name not in frames or "gsd_m" not in frames[name]:
                raise ValueError(f"{name}: no gsd_m in frames metadata")
            if not keep_empty and name not in polys:
                continue
            with Image.open(p) as im:
                w, h = im.size
            s = float(frames[name]["gsd_m"]) / gsd_m
            self.paths.append(p); self.names.append(name); self.polys.append(polys.get(name, []))
            self.scale.append(s); self.size.append((w, h, max(1, round(w * s)), max(1, round(h * s))))
        self.gsd_m, self.tile, self.overlap, self.augment = gsd_m, tile, overlap, augment
        self.rot90 = augment if rot90 is None else rot90
        self.cache_dir = cache_dir
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        self.items = [(i, x0, y0) for i, (_, _, W, H) in enumerate(self.size)
                      for y0 in window_starts(H, tile, overlap) for x0 in window_starts(W, tile, overlap)]
        self.ids = [f"{os.path.splitext(self.names[i])[0]}@{x0}_{y0}" for i, x0, y0 in self.items]
        self._rows: dict[int, list] = {}

    def __len__(self):
        return len(self.items)

    def frame(self, i: int) -> np.ndarray:
        """Frame i resampled to gsd_m, RGB uint8 (H, W, 3)."""
        from PIL import Image

        from ffdamage.geo import read_frame

        W, H = self.size[i][2:]
        c = os.path.join(self.cache_dir, f"{i:06d}.jpg") if self.cache_dir else None
        if c and os.path.exists(c):
            arr = np.asarray(Image.open(c).convert("RGB"))
            if arr.shape[:2] == (H, W):
                return arr
        arr = read_frame(self.paths[i], self.scale[i])
        if arr.shape[:2] != (H, W):
            arr = np.asarray(Image.fromarray(arr).resize((W, H), Image.Resampling.BILINEAR))
        if c:
            tmp = f"{c}.{os.getpid()}.tmp.jpg"
            Image.fromarray(arr).save(tmp, quality=95)
            os.replace(tmp, c)
        return arr

    def rows(self, i: int) -> list[dict]:
        """Buildings of frame i in resampled-frame pixels (clipped to the frame)."""
        if i not in self._rows:
            w, h, W, H = self.size[i]
            fx, fy = W / w, H / h
            rows = []
            for poly, val in self.polys[i]:
                q = clip_polygon(affine_transform(poly, [fx, 0, 0, fy, 0, 0]), W, H)
                if q is None:
                    continue
                px, py = point_target(q)
                rows.append({"poly": q, "px": px, "py": py, "damaged": val})
            self._rows[i] = rows
        return self._rows[i]

    def __getitem__(self, k):
        fh = self.augment and bool(torch.rand(1) < 0.5)
        fv = self.augment and bool(torch.rand(1) < 0.5)
        rot = int(torch.randint(0, 4, (1,))) if self.rot90 else 0
        return self.get(k, fh, fv, rot)

    def get(self, k: int, flip_h: bool = False, flip_v: bool = False, rot: int = 0):
        i, x0, y0 = self.items[k]
        crop = self.frame(i)[y0:y0 + self.tile, x0:x0 + self.tile]
        H, W = crop.shape[:2]
        img = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1).float() / 255
        M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
        if flip_h:
            img = img.flip(-1)
            M = np.array([[-1, 0, W], [0, 1, 0], [0, 0, 1.0]]) @ M
        if flip_v:
            img = img.flip(-2)
            M = np.array([[1, 0, 0], [0, -1, H], [0, 0, 1.0]]) @ M
        for _ in range(rot % 4):
            img = torch.rot90(img, 1, dims=(-2, -1))
            M = np.array([[0, 1, 0], [-1, 0, W], [0, 0, 1.0]]) @ M
            W, H = H, W
        return img, _target(self.rows(i), M, (0.0, 0.0, float(W), float(H)))

    def gt_table(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(images, buildings) per window, un-augmented, in window pixels (same schema as ChipDataset.gt_table).
        A building belongs to the window whose crop contains its point (as `_target`)."""
        im, bl = [], []
        for k, (i, x0, y0) in enumerate(self.items):
            iid = self.ids[k]
            _, _, W, H = self.size[i]
            w, h = min(self.tile, W - x0), min(self.tile, H - y0)
            im.append({"image_id": iid, "gsd": self.gsd_m})
            for j, r in enumerate(self.rows(i)):
                if not (x0 <= r["px"] < x0 + w and y0 <= r["py"] < y0 + h):
                    continue
                q = affine_transform(r["poly"], [1, 0, 0, 1, -x0, -y0])
                bl.append({"image_id": iid, "building_uid": f"{iid}:{j}", "damage": 0, "damaged": r["damaged"],
                           "wkt": q.wkt, "px": r["px"] - x0, "py": r["py"] - y0})
        cols = ["image_id", "building_uid", "damage", "damaged", "wkt", "px", "py"]
        return pd.DataFrame(im), pd.DataFrame(bl, columns=cols)
