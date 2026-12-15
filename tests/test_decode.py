import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ffdamage.decode import decode_points
from ffdamage.model import build_model, tiny_backbone_dir
from ffdamage.model.centernet import radius_nms as t_nms

CFG = {"out": 32, "lora_rank": 4, "topk": 40}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    p = tiny_backbone_dir(tmp_path_factory.mktemp("bb"))
    torch.manual_seed(1)
    m = build_model(CFG, p)
    for n, q in m.named_parameters():
        if "lora_B" in n:
            q.data.normal_(0, 0.05)
    return m.eval()


def _cmp(a, ref, atol=1e-6):
    """a: numpy dict; ref: torch dict. Compare as score-sorted sets (zero-score ties are arbitrary cells)."""
    r = {k: v.detach().numpy() for k, v in ref.items()}
    assert a["score"].shape == r["score"].shape
    oa, orr = np.argsort(-a["score"], kind="stable"), np.argsort(-r["score"], kind="stable")
    np.testing.assert_allclose(a["score"][oa], r["score"][orr], atol=atol)
    pos = r["score"][orr] > 0
    for k in ("px", "py", "p_damaged"):
        np.testing.assert_allclose(a[k][oa][pos], r[k][orr][pos], atol=atol)


@pytest.mark.parametrize("hw", [(64, 96), (96, 64), (32, 32)])
def test_matches_model_predict(tiny, hw):
    x = torch.rand(2, 3, *hw)
    with torch.no_grad():
        ref = tiny(list(x))
        h, o, d = tiny.raw(x)
    for b in range(2):
        _cmp(decode_points(h[b:b + 1].numpy(), o[b:b + 1].numpy(), d[b:b + 1].numpy(), topk=40), ref[b])


def test_matches_model_predict_unpadded_size_and_nms(tiny):
    x = torch.rand(1, 3, 64, 64)
    tiny.peak_nms_px = 20.0
    try:
        with torch.no_grad():
            ref = tiny(list(x))[0]
            h, o, d = tiny.raw(x)
    finally:
        tiny.peak_nms_px = 0.0
    out = decode_points(h, o, d, topk=40, nms_px=20.0)
    a, b = out["score"][out["score"] > 0], ref["score"].numpy()[ref["score"].numpy() > 0]  # zero-score ties arbitrary
    assert len(a) == len(b) and len(a) < 40
    np.testing.assert_allclose(np.sort(a), np.sort(b), atol=1e-6)


def test_input_ranks():
    rng = np.random.default_rng(0)
    h, o, d = rng.random((5, 7), np.float32), rng.random((2, 5, 7), np.float32), rng.random((5, 7), np.float32)
    a = decode_points(h, o, d)
    b = decode_points(h[None, None], o[None], d[None, None])
    c = decode_points(h[None], o, d[None])
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(a[k], c[k])


def _torch_peaks(h, k, topk):
    t = torch.from_numpy(h)[None, None]
    kept = t * (F.max_pool2d(t, k, 1, k // 2) == t).float()
    return kept.reshape(-1).topk(min(topk, kept.numel()))


@pytest.mark.parametrize("kernel", [3, 5])
def test_random_peaks_match_torch(kernel):
    rng = np.random.default_rng(1)
    for _ in range(20):
        h = rng.random((9, 13), np.float32)
        h[rng.random(h.shape) < 0.3] = 0.0
        o = rng.random((2, 9, 13), np.float32)
        d = rng.random((1, 9, 13), np.float32)
        out = decode_points(h, o, d, peak_kernel=kernel, topk=30)
        v, idx = _torch_peaks(h, kernel, 30)
        np.testing.assert_allclose(np.sort(out["score"]), np.sort(v.numpy()))
        cy, cx = (idx // 13).numpy(), (idx % 13).numpy()
        pos = v.numpy() > 0
        m = out["score"] > 0
        a = np.array(sorted(zip(out["px"][m].tolist(), out["py"][m].tolist())))
        b = np.array(sorted(zip(((cx + o[0, cy, cx]) * 8)[pos].tolist(), ((cy + o[1, cy, cx]) * 8)[pos].tolist())))
        np.testing.assert_allclose(a, b, atol=1e-4)


def test_plateau_all_ties_are_peaks():
    h = np.full((4, 4), 0.5, np.float32)
    out = decode_points(h, np.zeros((2, 4, 4), np.float32), np.zeros((4, 4), np.float32), topk=100)
    assert len(out["score"]) == 16 and (out["score"] == 0.5).all()  # equality peaks: every plateau cell is kept


def test_border_peak_padding_is_neg_inf():
    h = np.zeros((3, 3), np.float32)
    h[0, 0] = 0.2
    out = decode_points(h, np.zeros((2, 3, 3), np.float32), np.zeros((3, 3), np.float32), topk=1)
    assert out["score"][0] == np.float32(0.2) and out["px"][0] == 0 and out["py"][0] == 0
    h = np.full((3, 3), -1.0, np.float32)  # negatives: -inf padding (not zero) keeps border cells peakable
    h[1, 1] = -0.5
    assert _torch_peaks(h, 3, 9)[0].numpy().tolist() == decode_points(
        h, np.zeros((2, 3, 3), np.float32), np.zeros((3, 3), np.float32), topk=9, score_threshold=-1)["score"].tolist()


def test_clamp_and_size_hw():
    h = np.zeros((2, 2), np.float32)
    h[1, 1] = 0.9
    o = np.full((2, 2, 2), 5.0, np.float32)
    out = decode_points(h, o, np.zeros((2, 2), np.float32), topk=1)
    assert out["px"][0] == 16 and out["py"][0] == 16
    out = decode_points(h, o, np.zeros((2, 2), np.float32), topk=1, size_hw=(10, 12))
    assert out["px"][0] == 12 and out["py"][0] == 10


def test_p_damaged_read_at_peak():
    h = np.zeros((3, 3), np.float32)
    h[2, 1] = 0.8
    d = np.arange(9, dtype=np.float32).reshape(3, 3) / 10
    out = decode_points(h, np.zeros((2, 3, 3), np.float32), d, topk=1)
    assert out["p_damaged"][0] == np.float32(0.7)


def test_threshold_and_topk():
    h = np.zeros((5, 5), np.float32)
    h[0, 0], h[2, 2], h[4, 4] = 0.9, 0.5, 0.2
    z2, z1 = np.zeros((2, 5, 5), np.float32), np.zeros((5, 5), np.float32)
    assert decode_points(h, z2, z1, score_threshold=0.5)["score"].tolist() == pytest.approx([0.9, 0.5])
    assert decode_points(h, z2, z1, topk=2)["score"].tolist() == pytest.approx([0.9, 0.5])
    assert len(decode_points(h, z2, z1, score_threshold=0.95)["score"]) == 0


def test_nms_matches_thesis():
    rng = np.random.default_rng(3)
    for _ in range(10):
        pts = rng.random((60, 2), np.float32) * 100
        sc = rng.random(60).astype(np.float32)
        from ffdamage.decode import radius_nms
        k = radius_nms(pts, sc, 12.0)
        kt = t_nms(torch.from_numpy(pts), torch.from_numpy(sc), torch.full((60,), 12.0))
        assert k.tolist() == kt.tolist()


def test_end_to_end_predict_geotiffs_real_onnx(tiny, tmp_path):
    """serve.predict_geotiffs with a real tiny ONNX export and the real decode (no monkeypatch)."""
    pytest.importorskip("onnxruntime")
    from ffdamage.export import export_onnx
    from ffdamage.serve import predict_geotiffs
    from test_serve import META, utm_tile

    onnx_path = export_onnx(tiny, str(tmp_path / "m.onnx"), tile=64)
    tif = tmp_path / "a.tif"
    utm_tile(tif, [(100, 100), (200, 150)], size=200)
    meta = dict(META, mean=[0.485, 0.456, 0.406], score_threshold=0.0)
    params = dict(window=64, overlap=32, score_threshold=0.0, topk=10)
    fc = predict_geotiffs(onnx_path, [tif], meta, params)

    class TorchSession:
        def run(self, names, feed):
            with torch.no_grad():
                return [t.numpy() for t in tiny.raw(torch.from_numpy(feed["image"]))]

    ref = predict_geotiffs(TorchSession(), [tif], meta, params)
    assert len(fc["features"]) > 0
    s = lambda f: sorted(round(x["properties"]["score"], 5) for x in f["features"])  # noqa: E731
    assert len(fc["features"]) == len(ref["features"])
    np.testing.assert_allclose(s(fc), s(ref), atol=1e-4)
    for f in fc["features"]:
        lon, lat = f["geometry"]["coordinates"]
        assert 80 < lon < 90 and 25 < lat < 32
        assert 0 <= f["properties"]["p_damaged"] <= 1


def _two_peaks(profile):
    """Two peaks 6 cells apart on row 12 (cells 10 and 16) joined by the given heat profile, zeros elsewhere."""
    h = np.zeros((24, 32), np.float32)
    h[12, 10:17] = profile
    return h, np.zeros((2, 24, 32), np.float32), np.zeros((24, 32), np.float32)


ONE_ROOF = [0.9, 0.8, 0.7, 0.6, 0.7, 0.75, 0.8]  # lowest point .6 = .75 x the lower peak
TWO_ROOFS = [0.9, 0.5, 0.3, 0.2, 0.3, 0.5, 0.8]  # lowest point .2 = .25 x the lower peak


def test_saddle_off_by_default_and_merges_one_roof():
    h, o, d = _two_peaks(ONE_ROOF)
    assert len(decode_points(h, o, d, score_threshold=0.5)["score"]) == 2
    out = decode_points(h, o, d, score_threshold=0.5, saddle_threshold=0.5, saddle_radius_cells=8)
    assert out["score"].tolist() == pytest.approx([0.9])


def test_saddle_keeps_separate_roofs_and_respects_radius():
    h, o, d = _two_peaks(TWO_ROOFS)
    assert len(decode_points(h, o, d, score_threshold=0.5, saddle_threshold=0.5)["score"]) == 2
    h, o, d = _two_peaks(ONE_ROOF)  # neighbour exactly 6 cells away: outside a radius of 6
    assert len(decode_points(h, o, d, score_threshold=0.5, saddle_threshold=0.5, saddle_radius_cells=6)["score"]) == 2


def test_saddle_matches_reference():
    """Same kept set as the thesis decoder (scripts/xbd/79 'prom': scipy bilinear sampling + KD-tree neighbours)."""
    pytest.importorskip("scipy")
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    h = gaussian_filter(rng.random((48, 64)).astype(np.float32), 2.0)
    h = (h - h.min()) / (h.max() - h.min())
    o, d = np.zeros((2, 48, 64), np.float32), np.zeros((48, 64), np.float32)
    for t, R in [(0.5, 8), (0.7, 16), (0.9, 8)]:
        out = decode_points(h, o, d, topk=600, score_threshold=0.2, saddle_threshold=t, saddle_radius_cells=R)
        t_h = torch.from_numpy(h)[None, None]
        cy, cx = np.nonzero((F.max_pool2d(t_h, 3, 1, 1) == t_h)[0, 0].numpy() & (h >= 0.2))
        sc, cell = h[cy, cx], np.c_[cy, cx].astype(float)
        nb = cKDTree(cell).query_ball_point(cell, R - 1e-6)

        def sad(a, b):
            L = max(2, int(np.ceil(np.hypot(*(a - b)) * 2)) + 1)
            v = map_coordinates(h, [np.linspace(a[0], b[0], L), np.linspace(a[1], b[1], L)], order=1)
            return v.min() / max(min(v[0], v[-1]), 1e-6)

        kept = np.zeros(len(sc), bool)
        for i in np.argsort(-sc, kind="stable"):
            kept[i] = not any(kept[j] and j != i and sad(cell[i], cell[j]) >= t for j in nb[i])
        assert np.sort(out["score"]).tolist() == pytest.approx(np.sort(sc[kept]).tolist())
        assert kept.sum() < len(sc)


def test_damage_weight_reranks_and_thresholds_on_the_weighted_score():
    rng = np.random.default_rng(0)
    h, o, d = rng.random((24, 24), np.float32), np.zeros((2, 24, 24), np.float32), rng.random((1, 24, 24), np.float32)
    raw = decode_points(h, o, d)
    out = decode_points(h, o, d, damage_weight=0.5)
    want = raw["score"] * (1 + 0.5 * raw["p_damaged"]) / 1.5
    np.testing.assert_allclose(out["score"], np.sort(want)[::-1], rtol=1e-6)
    assert 0 <= out["score"].min() and out["score"].max() <= 1
    cut = decode_points(h, o, d, damage_weight=0.5, score_threshold=0.6)
    np.testing.assert_allclose(cut["score"], np.sort(want[want >= 0.6])[::-1], rtol=1e-6)
    off = decode_points(h, o, d, damage_weight=0.0)
    assert all(np.array_equal(off[k], raw[k]) for k in raw)
