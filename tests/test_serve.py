import json

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from scipy import ndimage

from ffdamage import serve
from ffdamage.geo import pixel_to_lonlat, read_tile
from ffdamage.serve import core_range, make_window, predict_geotiffs, window_starts
from test_geo import write_oam, xyz_of

STRIDE = 8


def fake_decode(heat, offset, damage, stride=8, peak_kernel=3, topk=600, score_threshold=0.0, nms_px=0.0, size_hw=None,
                saddle_threshold=0.0, saddle_radius_cells=8.0, damage_weight=0.0):
    h = heat[0]
    ys, xs = np.nonzero((h > 0) & (h >= score_threshold))
    return dict(
        px=(xs + offset[0, ys, xs]) * stride, py=(ys + offset[1, ys, xs]) * stride,
        score=h[ys, xs], p_damaged=damage[0, ys, xs],
    )


class FakeSession:
    """Finds bright blobs (r,g>0.9) and emits one heat peak at each blob centroid; records inputs."""

    def __init__(self, pd=0.7):
        self.pd, self.inputs = pd, []

    def run(self, names, feed):
        x = feed["image"]
        assert x.dtype == np.float32 and x.shape[:2] == (1, 3) and x.shape[2] % 32 == 0
        self.inputs.append(x)
        H, W = x.shape[2:]
        heat = np.zeros((1, 1, H // 8, W // 8), np.float32)
        off = np.zeros((1, 2, H // 8, W // 8), np.float32)
        dmg = np.full_like(heat, self.pd)
        lab, n = ndimage.label((x[0, 0] > 0.9) & (x[0, 1] > 0.9))
        for k in range(1, n + 1):
            yy, xx = np.nonzero(lab == k)
            cy, cx = yy.mean() + 0.5, xx.mean() + 0.5
            j, i = int(cy // 8), int(cx // 8)
            heat[0, 0, j, i] = 0.9
            off[0, 0, j, i], off[0, 1, j, i] = cx / 8 - i, cy / 8 - j
        return [heat, off, dmg]


@pytest.fixture(autouse=True)
def _fake_decode(monkeypatch):
    monkeypatch.setattr(serve, "_decode_points", fake_decode)


META = dict(gsd_m=0.5, score_threshold=0.3, stride=8, mean=[0.4, 0.5, 0.6], std=[0.2] * 3, source_run="test")


def utm_tile(path, blobs, size=600):
    img = np.full((3, size, size), 20, np.uint8)
    for cx, cy in blobs:
        img[:2, cy - 8:cy + 8, cx - 8:cx + 8] = 255
    with rasterio.open(path, "w", driver="GTiff", height=size, width=size, count=3, dtype="uint8",
                       crs="EPSG:32645", transform=from_origin(500000, 3000000, 0.5, 0.5)) as ds:
        ds.write(img)


def test_window_core_partition():
    for n in (100, 256, 300, 700, 1500):
        for win, ov in ((256, 64), (1024, 128)):
            st = window_starts(n, win, ov)
            assert st[-1] + win >= n
            cnt = np.zeros(n, int)
            for i in range(len(st)):
                lo, hi = core_range(i, st, win, ov)
                cnt[max(0, int(max(lo, -1))):min(n, int(min(hi, n)))] += 1
            assert (cnt == 1).all()


def test_padding_is_mean_colour():
    img = np.full((100, 120, 3), 255, np.uint8)
    w = make_window(img, 0, 0, 256, [0.4, 0.5, 0.6])
    assert w.shape == (1, 3, 256, 256) and w.dtype == np.float32
    np.testing.assert_allclose(w[0, :, 50, 50], 1.0)
    np.testing.assert_allclose(w[0, :, 200, 200], [0.4, 0.5, 0.6], rtol=1e-6)
    np.testing.assert_allclose(w[0, :, 50, 200], [0.4, 0.5, 0.6], rtol=1e-6)


def test_overlap_peak_once_and_location(tmp_path):
    p = tmp_path / "a.tif"
    # window 256 / overlap 64 -> starts 0,192,384; overlap zones 192-256, 384-448
    blobs = [(220, 100), (416, 300), (60, 500)]
    utm_tile(p, blobs)
    sess = FakeSession()
    fc = predict_geotiffs(sess, [p], META, dict(window=256, overlap=64))
    assert len(fc["features"]) == 3
    assert len(sess.inputs) == 9
    img, tf, crs = read_tile(p)
    exp_lon, exp_lat = pixel_to_lonlat(*np.array(blobs).T.astype(float), tf, crs)
    to_utm = Transformer.from_crs(4326, 32645, always_xy=True)
    got = np.array([f["geometry"]["coordinates"] for f in fc["features"]])
    gx, gy = to_utm.transform(got[:, 0], got[:, 1])
    ex, ey = to_utm.transform(exp_lon, exp_lat)
    for a, b in zip(sorted(zip(gx, gy)), sorted(zip(ex, ey))):
        assert np.hypot(a[0] - b[0], a[1] - b[1]) < 0.5
    props = fc["features"][0]["properties"]
    assert set(props) == {"score", "p_damaged", "damaged", "model"} and props["damaged"] is True


def test_thresholds(tmp_path):
    p = tmp_path / "a.tif"
    utm_tile(p, [(100, 100)])
    assert predict_geotiffs(FakeSession(), [p], META, dict(window=256, overlap=64, damage_threshold=0.8)
                            )["features"][0]["properties"]["damaged"] is False
    assert predict_geotiffs(FakeSession(), [p], META, dict(window=256, overlap=64, score_threshold=0.95))["features"] == []


def test_end_to_end_3857_mosaic_resampled(tmp_path):
    x, y = xyz_of(18)
    paths = []
    base = np.full((3, 256, 256), 20, np.uint8)
    cx, cy = 317, 150  # source px in the 512 mosaic; resampled ~223 -> inside overlap 192-256
    for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        p = tmp_path / f"OAM-{x + dx}-{y + dy}-18.tif"
        a = base.copy()
        if (dx, dy) == (1, 0):
            a[:2, cy - 12:cy + 12, cx - 256 - 12:cx - 256 + 12] = 255
        write_oam(p, x + dx, y + dy, 18, rgb=a)
        paths.append(str(p))
    meta = dict(META, gsd_m=0.75)
    sess = FakeSession()
    fc = predict_geotiffs(sess, paths, meta, dict(window=256, overlap=64))
    assert len(fc["features"]) == 1
    from ffdamage.geo import mosaic
    img, tf, crs = mosaic(paths)
    elon, elat = pixel_to_lonlat(float(cx), float(cy), tf, crs)
    t = Transformer.from_crs(4326, 3857, always_xy=True)
    g = fc["features"][0]["geometry"]["coordinates"]
    d = np.hypot(*(np.array(t.transform(*g)) - np.array(t.transform(elon, elat))))
    assert d < tf.a  # within one source pixel (3857 units)


def test_cli(tmp_path):
    p = tmp_path / "a.tif"
    utm_tile(p, [(100, 100)])
    (tmp_path / "m.json").write_text(json.dumps(META))
    import sys, types
    class Sess(FakeSession):
        pass
    import onnxruntime
    orig = onnxruntime.InferenceSession
    onnxruntime.InferenceSession = lambda path, providers=None: Sess()
    try:
        serve.main(["--model", "x.onnx", "--meta", str(tmp_path / "m.json"), "--out", str(tmp_path / "o.geojson"),
                    "--window", "256", "--overlap", "64", str(p)])
    finally:
        onnxruntime.InferenceSession = orig
    assert len(json.loads((tmp_path / "o.geojson").read_text())["features"]) == 1
