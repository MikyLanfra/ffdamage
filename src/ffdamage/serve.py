import argparse
import json

import numpy as np

from .geo import gsd_of, mosaic, pixel_to_lonlat, read_tile, resample_to_gsd


def _decode_points(*a, **k):
    from .decode import decode_points
    return decode_points(*a, **k)


def _session(s):
    if hasattr(s, "run"):
        return s
    import onnxruntime as ort
    return ort.InferenceSession(str(s), providers=["CPUExecutionProvider"])


def window_starts(n, win, overlap):
    s = [0]
    while s[-1] + win < n:
        s.append(s[-1] + win - overlap)
    return s


def core_range(i, starts, win, overlap):
    lo = -np.inf if i == 0 else starts[i] + overlap / 2
    hi = np.inf if i == len(starts) - 1 else starts[i] + win - overlap / 2
    return lo, hi


def make_window(img, x0, y0, win, mean):
    out = np.empty((win, win, 3), np.float32)
    out[:] = np.asarray(mean, np.float32)
    crop = img[y0:y0 + win, x0:x0 + win]
    out[:crop.shape[0], :crop.shape[1]] = crop.astype(np.float32) / 255.0
    return out.transpose(2, 0, 1)[None]


def predict_geotiffs(session_or_path, paths, meta, params=None):
    params = params or {}
    sess = _session(session_or_path)
    paths = [str(p) for p in paths]
    img, tf, crs = read_tile(paths[0]) if len(paths) == 1 else mosaic(paths)
    src_gsd = gsd_of(tf, crs, img.shape[:2])
    img, tf = resample_to_gsd(img, tf, src_gsd, params.get("gsd_m", meta["gsd_m"]))
    cat = predict_array(sess, img, meta, params)
    lon, lat = pixel_to_lonlat(cat["px"], cat["py"], tf, crs)
    return {"type": "FeatureCollection", "features": _features(lon, lat, cat, meta, params)}


def predict_array(sess, img, meta, params):
    """Sliding windows over one RGB uint8 image already at the model GSD -> dict of arrays px, py (image pixels),
    score, pd. Each point is kept only in the core of the window that found it (no cross-window duplicates)."""
    H, W = img.shape[:2]
    win, ov = int(params.get("window", 1024)), int(params.get("overlap", 128))
    stride = meta.get("stride", 8)
    s_thr = params.get("score_threshold", meta["score_threshold"])
    xs, ys = window_starts(W, win, ov), window_starts(H, win, ov)
    P = {"px": [], "py": [], "score": [], "pd": []}
    for j, y0 in enumerate(ys):
        ylo, yhi = core_range(j, ys, win, ov)
        for i, x0 in enumerate(xs):
            xlo, xhi = core_range(i, xs, win, ov)
            heat, off, dmg = sess.run(None, {"image": make_window(img, x0, y0, win, meta["mean"])})[:3]
            d = _decode_points(
                np.asarray(heat)[0], np.asarray(off)[0], np.asarray(dmg)[0], stride=stride,
                peak_kernel=params.get("peak_kernel", 3), topk=params.get("topk", 600),
                score_threshold=s_thr, nms_px=params.get("nms_px", 0.0), size_hw=(win, win),
                saddle_threshold=params.get("saddle_threshold", 0.0),
                saddle_radius_cells=params.get("saddle_radius_cells", 8.0),
                damage_weight=params.get("damage_weight", 0.0),
            )
            gx, gy = np.asarray(d["px"], float) + x0, np.asarray(d["py"], float) + y0
            keep = (gx >= xlo) & (gx < xhi) & (gy >= ylo) & (gy < yhi) & (gx < W) & (gy < H)
            keep &= np.asarray(d["score"]) >= s_thr
            P["px"].append(gx[keep]); P["py"].append(gy[keep])
            P["score"].append(np.asarray(d["score"], float)[keep])
            P["pd"].append(np.asarray(d["p_damaged"], float)[keep])
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in P.items()}


def _features(x, y, cat, meta, params, extra=None):
    d_thr = params.get("damage_threshold", meta.get("damage_threshold", 0.5))
    model = meta.get("source_run", "ffdamage")
    return [
        {"type": "Feature",
         "geometry": {"type": "Point", "coordinates": [float(a), float(b)]},
         "properties": {"score": float(s), "p_damaged": float(p), "damaged": bool(p >= d_thr), "model": model,
                        **(extra or {})}}
        for a, b, s, p in zip(np.atleast_1d(x), np.atleast_1d(y), cat["score"], cat["pd"])
    ]


def predict_frames(session_or_path, paths, meta, params=None, frames=None):
    """Raw, non-georeferenced images (e.g. drone frames). frames: {file name: {"gsd_m": native m/px, optional
    "corners": lon/lat of pixel corners (0,0), (W,0), (W,H), (0,H)}}; `params["input_gsd_m"]` is the fallback
    native GSD. Each image is resampled to the model GSD, predicted with sliding windows, and the points mapped back
    to native pixels. Output: one Point per detection with properties `image`, `px`, `py` (native pixels);
    geometry = lon/lat Point when the frame has corners (flat-ground homography), else null (valid GeoJSON:
    maps skip it; px/py locate the point in the image)."""
    from PIL import Image

    from .geo import apply_homography, corner_homography, read_frame

    params, frames = params or {}, frames or {}
    sess = _session(session_or_path)
    dst = float(params.get("gsd_m", meta["gsd_m"]))
    feats = []
    for path in map(str, paths):
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        info = frames.get(name, {})
        src = info.get("gsd_m", params.get("input_gsd_m"))
        if src is None:
            raise ValueError(f"{name}: native GSD unknown (give frames[name]['gsd_m'] or params['input_gsd_m'])")
        s = float(src) / dst
        img = read_frame(path, s)
        cat = predict_array(sess, img, meta, params)
        with Image.open(path) as im:
            w0, h0 = im.size
        nx, ny = cat["px"] * w0 / img.shape[1], cat["py"] * h0 / img.shape[0]  # exact per-axis back-scaling
        georef = info.get("corners") is not None
        if georef:
            x, y = apply_homography(corner_homography(info["corners"], w0, h0), nx, ny)
        else:
            x, y = nx, ny
        for f, a, b in zip(_features(x, y, cat, meta, params, {"image": name}), nx, ny):
            f["properties"].update(px=float(a), py=float(b))
            if not georef:  # pixel positions must never look like lon/lat to a map client
                f["geometry"] = None
            feats.append(f)
    return {"type": "FeatureCollection", "features": feats}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ffdamage-predict")
    ap.add_argument("--model", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-threshold", type=float)
    ap.add_argument("--damage-threshold", type=float)
    ap.add_argument("--window", type=int)
    ap.add_argument("--overlap", type=int)
    ap.add_argument("--saddle-threshold", type=float, help="0 = off; 0.5 for drone imagery")
    ap.add_argument("--saddle-radius-cells", type=float)
    ap.add_argument("--damage-weight", type=float, help="0 = off; rank points by score x (1 + w p_damaged) / (1 + w)")
    ap.add_argument("inputs", nargs="+")
    a = ap.parse_args(argv)
    with open(a.meta) as f:
        meta = json.load(f)
    params = {k: v for k, v in dict(
        score_threshold=a.score_threshold, damage_threshold=a.damage_threshold,
        window=a.window, overlap=a.overlap, saddle_threshold=a.saddle_threshold,
        saddle_radius_cells=a.saddle_radius_cells, damage_weight=a.damage_weight).items() if v is not None}
    fc = predict_geotiffs(a.model, a.inputs, meta, params)
    with open(a.out, "w") as f:
        json.dump(fc, f)
    print(f"{len(fc['features'])} detections -> {a.out}")


if __name__ == "__main__":
    main()
