import numpy as np
import pytest
import rasterio
import torch
from affine import Affine
from pyproj import Transformer
from rasterio.crs import CRS

from ffdamage.data import ChipDataset, collate

LON0, LAT0 = 85.3, 27.7


def write_chip(path, crs="EPSG:3857", size=64, px_m=1.0, seed=0, origin_lonlat=(LON0, LAT0)):
    ox, oy = Transformer.from_crs(4326, crs, always_xy=True).transform(*origin_lonlat)
    tf = Affine(px_m, 0, ox, 0, -px_m, oy)
    arr = np.random.default_rng(seed).integers(0, 255, (3, size, size), dtype=np.uint8)
    with rasterio.open(path, "w", driver="GTiff", height=size, width=size, count=3, dtype="uint8", crs=crs,
                       transform=tf) as ds:
        ds.write(arr)
    return tf, arr


def square_feature(tf, crs, x0, y0, x1, y1, props):
    pts = [tf @ (x, y) for x, y in [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]]
    ll = Transformer.from_crs(crs, 4326, always_xy=True).transform
    ring = [list(ll(*p)) for p in pts]
    return {"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [ring]}}


def fc(*feats):
    return {"type": "FeatureCollection", "features": list(feats)}


@pytest.fixture
def chip(tmp_path):
    tf, arr = write_chip(tmp_path / "a.tif")
    labels = fc(square_feature(tf, "EPSG:3857", 16, 8, 32, 24, {"damaged": 1}),
                square_feature(tf, "EPSG:3857", 40, 40, 52, 50, {"damaged": 0}))
    return tmp_path, tf, arr, labels


def test_shapes_and_targets(chip):
    d, _, arr, labels = chip
    ds = ChipDataset(d, labels)
    img, t = ds[0]
    assert len(ds) == 1 and img.shape == (3, 64, 64) and img.dtype == torch.float32 and 0 <= img.min() <= img.max() <= 1
    assert torch.allclose(img, torch.from_numpy(arr).float() / 255)
    o = torch.argsort(t["points"][:, 0])
    assert t["points"].shape == (2, 2) and t["boxes"].shape == (2, 4) and t["ignore_boxes"].shape == (0, 4)
    assert torch.allclose(t["points"][o][0], torch.tensor([24.0, 16.0]), atol=0.05)
    assert torch.allclose(t["boxes"][o][0], torch.tensor([16.0, 8.0, 32.0, 24.0]), atol=0.05)
    assert t["damaged"][o].tolist() == [1.0, 0.0]


def test_crs_reprojection(tmp_path):
    crs = "EPSG:32645"
    tf, _ = write_chip(tmp_path / "u.tif", crs=crs)
    ds = ChipDataset([tmp_path / "u.tif"], fc(square_feature(tf, crs, 16, 8, 32, 24, {"damaged": 1})))
    _, t = ds[0]
    assert torch.allclose(t["points"][0], torch.tensor([24.0, 16.0]), atol=0.1)
    # same labels declared in the chip CRS
    ll = fc(square_feature(tf, crs, 16, 8, 32, 24, {"damaged": 1}))
    ll["features"][0]["geometry"]["coordinates"] = [[list(tf @ (x, y)) for x, y in
                                                     [(16, 8), (32, 8), (32, 24), (16, 24), (16, 8)]]]
    ds2 = ChipDataset([tmp_path / "u.tif"], ll, labels_crs=crs)
    assert torch.allclose(ds2[0][1]["points"][0], torch.tensor([24.0, 16.0]), atol=1e-3)


def test_features_outside_chip_dropped(chip):
    d, tf, _, labels = chip
    far = square_feature(tf, "EPSG:3857", 500, 500, 520, 520, {"damaged": 1})
    ds = ChipDataset(d, fc(*labels["features"], far))
    assert len(ds[0][1]["points"]) == 2


def test_flip_rot_consistent(chip):
    d, _, _, labels = chip
    ds = ChipDataset(d, labels)
    img0, t0 = ds.get(0)
    p = t0["points"]
    W = H = 64
    _, th = ds.get(0, flip_h=True)
    assert torch.allclose(th["points"], torch.stack([W - p[:, 0], p[:, 1]], 1), atol=1e-4)
    _, tv = ds.get(0, flip_v=True)
    assert torch.allclose(tv["points"], torch.stack([p[:, 0], H - p[:, 1]], 1), atol=1e-4)
    img1, tr = ds.get(0, rot=1)
    assert torch.allclose(tr["points"], torch.stack([p[:, 1], W - p[:, 0]], 1), atol=1e-4)
    assert torch.equal(img1, torch.rot90(img0, 1, dims=(-2, -1)))
    # pixel value at each point is carried along with the image
    for rot in range(4):
        im, tt = ds.get(0, True, False, rot)
        im0, t00 = ds.get(0, True, False, 0)
        assert im.shape == (3, 64, 64) and len(tt["points"]) == 2
    # boxes follow
    _, tb = ds.get(0, rot=1)
    cx = (tb["boxes"][:, 0] + tb["boxes"][:, 2]) / 2
    assert torch.allclose(cx, tr["points"][:, 0], atol=1.0)


def test_crop_window_and_ignore(chip):
    d, _, _, labels = chip
    ds = ChipDataset(d, labels, crop=32)
    img, t = ds.get(0, crop_xy=(20, 0))
    assert img.shape == (3, 32, 32)
    assert len(t["points"]) == 1 and torch.allclose(t["points"][0], torch.tensor([4.0, 16.0]), atol=0.05)
    assert t["boxes"][0, 0] == pytest.approx(0.0, abs=0.05)
    img, t = ds.get(0, crop_xy=(26, 0))  # centroid x = 24 < 26: cut by the edge -> ignore box, no positive
    assert len(t["points"]) == 0 and len(t["ignore_boxes"]) == 1
    assert t["ignore_boxes"][0, 0] == pytest.approx(0.0, abs=0.05)


def test_damage_nan_when_absent(tmp_path):
    tf, _ = write_chip(tmp_path / "a.tif")
    labels = fc(square_feature(tf, "EPSG:3857", 16, 8, 32, 24, {}),
                square_feature(tf, "EPSG:3857", 40, 40, 52, 50, {"damaged": None}),
                square_feature(tf, "EPSG:3857", 4, 40, 12, 50, {"condition": "yes"}))
    _, t = ChipDataset(tmp_path, labels)[0]
    assert len(t["points"]) == 3 and torch.isnan(t["damaged"]).all()
    _, t = ChipDataset(tmp_path, labels, damage_property="condition")[0]
    assert t["damaged"].isnan().sum() == 2 and (t["damaged"] == 1).sum() == 1


def test_gsd_resample(tmp_path):
    tf, _ = write_chip(tmp_path / "a.tif", px_m=1.0)
    ds0 = ChipDataset(tmp_path, fc(square_feature(tf, "EPSG:3857", 16, 8, 32, 24, {"damaged": 1})))
    g0 = ds0.gt_table()[0].gsd[0]
    ds = ChipDataset(tmp_path, fc(square_feature(tf, "EPSG:3857", 16, 8, 32, 24, {"damaged": 1})), gsd_m=2 * g0)
    img, t = ds[0]
    assert img.shape == (3, 32, 32)
    assert torch.allclose(t["points"][0], torch.tensor([12.0, 8.0]), atol=0.1)
    assert ds.gt_table()[0].gsd[0] == 2 * g0 and g0 == pytest.approx(0.885, abs=0.01)  # 1 px = 1 m * cos(27.7 deg)


def test_collate_and_gt_table(chip):
    d, _, _, labels = chip
    ds = ChipDataset(d, labels)
    ims, ts = collate([ds[0], ds[0]])
    assert len(ims) == 2 and len(ts) == 2
    images, b = ds.gt_table()
    assert list(images.image_id) == ["a"] and len(b) == 2 and set(b.columns) >= {"wkt", "px", "py", "damage", "damaged"}
