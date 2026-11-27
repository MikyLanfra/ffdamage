import math

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS, Geod, Transformer
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.warp import reproject


def _to_rgb_u8(arr):
    arr = np.asarray(arr)
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    arr = arr[:3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr.transpose(1, 2, 0))


def read_tile(path):
    with rasterio.open(path) as ds:
        if ds.crs is None:
            raise ValueError(f"{path}: no CRS (georeferencing missing)")
        return _to_rgb_u8(ds.read()), ds.transform, ds.crs


def mosaic(paths):
    dss = [rasterio.open(p) for p in paths]
    try:
        crs = dss[0].crs
        if crs is None:
            raise ValueError("no CRS")
        arr, tf = merge(dss, nodata=0)
    finally:
        for d in dss:
            d.close()
    return _to_rgb_u8(arr), tf, crs


def gsd_of(transform, crs, shape=None):
    """Ground sampling distance in metres. shape=(H,W) locates the tile centre (default: origin)."""
    crs = CRS.from_user_input(crs)
    h, w = shape if shape is not None else (0, 0)
    cx, cy = transform @ (w / 2, h / 2)
    sx, sy = math.hypot(transform.a, transform.d), math.hypot(transform.b, transform.e)
    if crs.is_geographic:
        lon, lat = cx, cy
        g = Geod(ellps="WGS84")
        dx = g.inv(lon, lat, lon + transform.a, lat)[2]
        dy = g.inv(lon, lat, lon, lat + transform.e)[2]
        return float(math.sqrt(abs(dx) * abs(dy)))
    if crs.to_epsg() in (3857, 900913):
        lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(cx, cy)[1]
        return float(math.sqrt(sx * sy) * math.cos(math.radians(lat)))
    return float(math.sqrt(sx * sy) * (crs.axis_info[0].unit_conversion_factor if crs.axis_info else 1.0))


def resample_to_gsd(img, transform, src_gsd, dst_gsd):
    """Area downsample / bilinear upsample; new transform = transform * scale (extent preserved exactly)."""
    h, w = img.shape[:2]
    f = src_gsd / dst_gsd
    if abs(f - 1.0) < 1e-9:
        return img, transform
    nh, nw = max(1, round(h * f)), max(1, round(w * f))
    new_tf = transform @ Affine.scale(w / nw, h / nh)
    method = Resampling.average if f < 1 else Resampling.bilinear
    out = np.zeros((nh, nw, img.shape[2]), np.uint8)
    for c in range(img.shape[2]):
        dst = np.zeros((nh, nw), np.uint8)
        reproject(
            np.ascontiguousarray(img[:, :, c]), dst,
            src_transform=transform, src_crs="EPSG:3857",
            dst_transform=new_tf, dst_crs="EPSG:3857",
            resampling=method,
        )
        out[:, :, c] = dst
    return out, new_tf


def pixel_to_lonlat(px, py, transform, crs):
    px, py = np.asarray(px, dtype=np.float64), np.asarray(py, dtype=np.float64)
    x = transform.a * px + transform.b * py + transform.c
    y = transform.d * px + transform.e * py + transform.f
    crs = CRS.from_user_input(crs)
    if crs.is_geographic and crs.to_epsg() == 4326:
        return x, y
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(x, y)
    return np.asarray(lon), np.asarray(lat)


def read_frame(path, scale: float = 1.0):
    """Raw (non-georeferenced) image -> RGB uint8 (H, W, 3) at `scale` x native size. JPEG draft decoding + PIL's
    antialiased resize (as the thesis Nepal pipeline, ngeo.load_resampled). No EXIF rotation (drone frames)."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        w, h = im.size
        target = (max(1, round(w * scale)), max(1, round(h * scale)))
        im.draft("RGB", target)
        im = im.convert("RGB")
        if im.size != target:
            im = im.resize(target, Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def corner_homography(corners_lonlat, width: float, height: float) -> np.ndarray:
    """3x3 homography from native pixels to lon/lat given the lon/lat of the image corners in the order (0, 0),
    (W, 0), (W, H), (0, H) (flat-ground approximation of a nadir frame)."""
    src = np.array([[0, 0], [width, 0], [width, height], [0, height]], float)
    dst = np.asarray(corners_lonlat, float).reshape(4, 2)
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    Hm = np.linalg.svd(np.asarray(A))[2][-1].reshape(3, 3)
    return Hm / Hm[2, 2]


def apply_homography(Hm, px, py):
    p = np.stack([np.asarray(px, float), np.asarray(py, float), np.ones(np.shape(px))])
    q = np.asarray(Hm) @ p
    return q[0] / q[2], q[1] / q[2]
