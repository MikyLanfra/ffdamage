import math

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from ffdamage.geo import gsd_of, mosaic, pixel_to_lonlat, read_tile, resample_to_gsd

ORIGIN = 20037508.342789244
LON, LAT = 85.3, 27.7


def xyz_of(z, lon=LON, lat=LAT):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


def write_oam(path, x, y, z, rgb=None, size=256):
    ts = 2 * ORIGIN / 2 ** z
    tf = from_origin(-ORIGIN + x * ts, ORIGIN - y * ts, ts / size, ts / size)
    data = np.zeros((3, size, size), np.uint8) if rgb is None else rgb
    with rasterio.open(path, "w", driver="GTiff", height=size, width=size, count=3, dtype="uint8",
                       crs="EPSG:3857", transform=tf) as ds:
        ds.write(data)
    return tf


@pytest.mark.parametrize("z", [18, 20])
def test_gsd_3857(tmp_path, z):
    x, y = xyz_of(z)
    p = tmp_path / f"OAM-{x}-{y}-{z}.tif"
    write_oam(p, x, y, z)
    img, tf, crs = read_tile(p)
    assert img.shape == (256, 256, 3) and img.dtype == np.uint8
    exp = 156543.03 * math.cos(math.radians(LAT)) / 2 ** z
    assert gsd_of(tf, crs, img.shape[:2]) == pytest.approx(exp, rel=2e-3)


def test_gsd_utm_and_4326(tmp_path):
    assert gsd_of(from_origin(500000, 3000000, 0.5, 0.5), "EPSG:32645") == pytest.approx(0.5)
    g = gsd_of(from_origin(85.0, 27.7, 1e-5, 1e-5), "EPSG:4326", (100, 100))
    assert g == pytest.approx(1e-5 * 111320 * math.cos(math.radians(27.7)) ** 0.5, rel=2e-2)


def test_mosaic_2x2(tmp_path):
    x, y = xyz_of(18)
    paths = []
    for k, (dx, dy) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        p = tmp_path / f"OAM-{x + dx}-{y + dy}-18.tif"
        write_oam(p, x + dx, y + dy, 18, rgb=np.full((3, 256, 256), 50 * (k + 1), np.uint8))
        paths.append(str(p))
    img, tf, crs = mosaic(paths)
    assert img.shape == (512, 512, 3)
    assert img[10, 10, 0] == 50 and img[10, 400, 0] == 100 and img[400, 10, 0] == 150 and img[400, 400, 0] == 200
    ts = 2 * ORIGIN / 2 ** 18
    assert tf.c == pytest.approx(-ORIGIN + x * ts) and tf.a == pytest.approx(ts / 256)


def test_aux_xml_sidecar(tmp_path):
    p = tmp_path / "OAM-1-2-18.tif"
    with rasterio.open(p, "w", driver="GTiff", height=32, width=32, count=3, dtype="uint8") as ds:
        ds.write(np.zeros((3, 32, 32), np.uint8))
    crs = rasterio.crs.CRS.from_epsg(3857).to_wkt().replace("&", "&amp;").replace('"', "&quot;")
    (tmp_path / "OAM-1-2-18.tif.aux.xml").write_text(
        f"<PAMDataset><SRS>{crs}</SRS><GeoTransform>1000, 2, 0, 5000, 0, -2</GeoTransform></PAMDataset>")
    img, tf, c = read_tile(p)
    assert c.to_epsg() == 3857 and tf.a == 2 and tf.c == 1000


@pytest.mark.parametrize("dst", [0.3, 0.529, 1.1])
def test_resample_affine(tmp_path, dst):
    x, y = xyz_of(18)
    p = tmp_path / "t.tif"
    write_oam(p, x, y, 18, rgb=np.random.default_rng(0).integers(0, 255, (3, 256, 256), dtype=np.uint8))
    img, tf, crs = read_tile(p)
    g = gsd_of(tf, crs, img.shape[:2])
    out, tf2 = resample_to_gsd(img, tf, g, dst)
    assert out.dtype == np.uint8
    f = out.shape[1] / img.shape[1]
    assert f == pytest.approx(g / dst, rel=0.01)
    px, py = np.array([10.0, 100.5, 250.0]), np.array([3.0, 77.0, 200.25])
    a = pixel_to_lonlat(px, py, tf, crs)
    b = pixel_to_lonlat(px * out.shape[1] / 256, py * out.shape[0] / 256, tf2, crs)
    np.testing.assert_allclose(a[0], b[0], atol=1e-9)
    np.testing.assert_allclose(a[1], b[1], atol=1e-9)
    assert gsd_of(tf2, crs, out.shape[:2]) == pytest.approx(dst, rel=0.01)


def test_resample_constant_preserved():
    img = np.full((64, 64, 3), 77, np.uint8)
    tf = from_origin(0, 64, 1, 1)
    for dst in (0.5, 2.0):
        out, _ = resample_to_gsd(img, tf, 1.0, dst)
        assert out.shape[2] == 3 and np.abs(out[2:-2, 2:-2].astype(int) - 77).max() <= 1


def test_pixel_to_lonlat_vectorised_shapes():
    lon, lat = pixel_to_lonlat(np.zeros((2, 3)), np.ones((2, 3)), from_origin(500000, 3000000, 1, 1), "EPSG:32645")
    assert lon.shape == lat.shape == (2, 3)
    assert 80 < lon[0, 0] < 90 and 25 < lat[0, 0] < 30
