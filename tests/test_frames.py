"""Raw-frame path: FrameDataset windows/labels and serve.predict_frames (pixel and corner-georeferenced output)."""
import numpy as np
import pytest
from PIL import Image

from ffdamage import serve
from ffdamage.data import FrameDataset
from ffdamage.geo import apply_homography, corner_homography
from test_serve import META, FakeSession, fake_decode


def sq(x0, y0, x1, y1, name, dmg):
    ring = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    return {"type": "Feature", "properties": {"image": name, "damaged": dmg},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


@pytest.fixture
def frame(tmp_path):
    arr = np.random.default_rng(0).integers(0, 255, (100, 200, 3), dtype=np.uint8)
    Image.fromarray(arr).save(tmp_path / "f.png")
    labels = {"type": "FeatureCollection",
              "features": [sq(40, 20, 80, 60, "f.png", True), sq(0, 0, 4, 4, "other.png", False)]}
    return tmp_path, labels


def test_windows_and_targets(frame, tmp_path):
    d, labels = frame
    ds = FrameDataset([d / "f.png"], labels, {"f.png": {"gsd_m": 0.05}}, gsd_m=0.1, tile=64, overlap=16,
                      cache_dir=str(tmp_path / "cache"))
    assert ds.size == [(200, 100, 100, 50)]
    assert [it[1:] for it in ds.items] == [(0, 0), (48, 0)]
    img, t = ds.get(0)
    assert tuple(img.shape) == (3, 50, 64)
    np.testing.assert_allclose(t["points"].numpy(), [[30, 20]], atol=1e-4)
    np.testing.assert_allclose(t["boxes"].numpy(), [[20, 10, 40, 30]], atol=1e-4)
    assert t["damaged"].tolist() == [1.0]
    _, t1 = ds.get(1)
    assert len(t1["points"]) == 0 and len(t1["ignore_boxes"]) == 0
    _, tf = ds.get(0, flip_h=True)
    np.testing.assert_allclose(tf["points"].numpy(), [[64 - 30, 20]], atol=1e-4)
    # cached frame is re-read with the same size
    assert (tmp_path / "cache" / "000000.jpg").exists() and ds.frame(0).shape == (50, 100, 3)
    images, gt = ds.gt_table()
    assert list(images.image_id) == ["f@0_0", "f@48_0"] and (images.gsd == 0.1).all()
    assert list(gt.image_id) == ["f@0_0"] and gt.px.iloc[0] == pytest.approx(30)


def test_missing_gsd(frame):
    d, labels = frame
    with pytest.raises(ValueError, match="gsd_m"):
        FrameDataset([d / "f.png"], labels, {}, gsd_m=0.1)


def test_homography_roundtrip():
    C = [[85.0, 28.0], [85.002, 28.0005], [85.0025, 27.999], [84.9995, 27.9985]]
    Hm = corner_homography(C, 400, 300)
    x, y = apply_homography(Hm, [0, 400, 400, 0], [0, 0, 300, 300])
    np.testing.assert_allclose(np.c_[x, y], C, atol=1e-9)


def test_predict_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "_decode_points", fake_decode)
    img = np.full((200, 400, 3), 20, np.uint8)
    img[60:100, 100:140, :2] = 255  # native blob centre (120, 80)
    Image.fromarray(img).save(tmp_path / "a.png")
    meta = dict(META, gsd_m=0.1)
    params = dict(window=64, overlap=16)
    fc = serve.predict_frames(FakeSession(), [tmp_path / "a.png"], meta, params, {"a.png": {"gsd_m": 0.05}})
    (f,) = fc["features"]
    assert f["properties"]["image"] == "a.png"
    assert f["geometry"] is None  # no corners: no map position
    assert f["properties"]["px"] == pytest.approx(120, abs=2.5) and f["properties"]["py"] == pytest.approx(80, abs=2.5)
    C = [[85.0, 28.0], [85.004, 28.0], [85.004, 27.998], [85.0, 27.998]]
    fc = serve.predict_frames(FakeSession(), [tmp_path / "a.png"], meta, params, {"a.png": {"gsd_m": 0.05, "corners": C}})
    lon, lat = fc["features"][0]["geometry"]["coordinates"]
    assert lon == pytest.approx(85.0 + 0.004 * fc["features"][0]["properties"]["px"] / 400, abs=1e-9)
    assert lat == pytest.approx(28.0 - 0.002 * fc["features"][0]["properties"]["py"] / 200, abs=1e-9)
    with pytest.raises(ValueError, match="GSD"):
        serve.predict_frames(FakeSession(), [tmp_path / "a.png"], meta, params, {})
    assert len(serve.predict_frames(FakeSession(), [tmp_path / "a.png"], meta, dict(params, input_gsd_m=0.05))["features"]) == 1
