#!/usr/bin/env python
"""Index of the DIODE validation split, outdoor part: the laser-depth reference for the near/far reliability test
(user "do the write-up and reliability test please", 2026-09-21). DESCRIPTIVE ONLY: nothing here is a pass/fail gate.

Dataset: DIODE (Vasiljevic et al. 2019, arXiv 1908.00463), FARO Focus S350 phase-shift laser scanner, 0.6-350 m, MIT
licence. Archive http://diode-dataset.s3.amazonaws.com/val.tar.gz (2,774,625,282 bytes, md5 5c895d09201b88973c8fe4552a67dd85),
outdoor part extracted under /media/jubooz/DISK_2/datasets/diode/val/outdoor (ext4). Devkit files in <root>/_meta/.

Two sets of intrinsics are recorded, and every geometry number that depends on them is given under both:
  devkit     intrinsics.txt [fx, fy, cx, cy] = [886.81, 927.06, 512, 384]  (stated 60 x 45 deg FOV)
  corrected  fx = 1.2904128 W, fy = 1.7210113 H, cx = W/2, cy = H/2  (42.4 x 32.4 deg; square pixels). The FOV correction
             of diode-devkit issue #20 (open), used by MoGe's authors in their own DIODE benchmark (per-image meta.json of
             Hugging Face Ruicheng/monocular-geometry-evaluation, read by peek_moge_diode_eval.py).

Archive integrity (MD5 against the published value, byte-for-byte comparison of every extracted outdoor member) comes
from verify_diode_archive.py (diode_val_archive_check.json), folded into meta.archive_check.

Per outdoor image: image / depth / mask paths, image size, valid-pixel share, depth percentiles 5/50/95 of valid pixels,
the shares of valid pixels below 24 m, 24-37.5 m and above 37.5 m (30 m divided / multiplied by 1.25, the delta<1.25
accuracy ratio; stored depth, and the same along the ray with corrected intrinsics), share beyond 30 m, the same
beyond-30 m share restricted to "interior" pixels (5x5 neighbourhood fully valid and within a factor 1.25, i.e. away from
depth edges where the laser's robust mean mixes foreground and background), and counts on the 33x33 grid of the centre
square crop the backbone sees (quicklook.crop_geometry: shortest edge -> 518, centre crop 518; 33 cells per side).

Convention checks, reported as measured (no threshold decides anything):
  A. depth along the optical axis (z) or along the ray. Readings form a one-parameter family: point = d * cos(theta)^lam
     * (x_n, y_n, 1), lam = 0 the z reading, lam = 1 the along-the-ray reading (theta = angle of the pixel ray from the
     optical axis, corrected intrinsics). On a fixed set of bottom-quarter pixels a Huber-weighted plane is fitted for
     lam in -1..2 (step 0.125); lam* = the reading with the smallest median absolute residual. Summarised on images whose
     bottom quarter is almost one flat surface (RANSAC inliers >= 0.9 under both readings). A RANSAC inlier count per
     reading is also kept (it proved insensitive: rough ground saturates the 0.15 m inlier distance). Also recorded:
     MoGe's processed depth for three outdoor images against the raw depth, pixel by pixel.
  B. the file-name elevation token (000..050) against the camera pitch measured from that ground plane, and the camera
     height above that plane (scanner height), which the ground-geometry estimate needs. The pitch step between tokens
     000 and 010 also tests the focal length (the tokens are 10 deg apart by construction).
Images are enumerated from disk: the devkit's diode_meta.json (initial commit 2019-08-02) lists 392 of the 446 outdoor
validation images in the archive; each row carries in_devkit_meta.
Validity: mask > 0 AND depth > 0 AND finite (devkit: "1 indicates valid sensor returns and 0 otherwise").
CPU only; run from the baukultur_vpr env with CUDA_VISIBLE_DEVICES= and <= 8 threads.
"""
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("DIODE_ROOT", "/media/jubooz/DISK_2/datasets/diode")
HERE = os.path.dirname(os.path.abspath(__file__))
LIMIT = int(os.environ.get("DIODE_LIMIT", "0"))       # smoke runs only: first N images, written to a separate file
OUT = os.path.join(HERE, "diode_val_outdoor_index.json" if not LIMIT else f"diode_val_outdoor_index_smoke{LIMIT}.json")
W0, H0 = 1024, 768
INTR = {
    "devkit": (886.81, 927.06, 512.0, 384.0),
    "corrected": (1.2904127836227417 * W0, 1.7210112810134888 * H0, 0.5 * W0, 0.5 * H0),
}
B = 30.0                                               # Cutting & Vishton 1995 action/vista boundary (candidate)
LO, HI = B / 1.25, B * 1.25                             # 24.0, 37.5 m
EDGE_RATIO = 1.25
CROP, G = 518, 33
SEED = 20260921
MD5 = "5c895d09201b88973c8fe4552a67dd85"
ARCHIVE_BYTES = 2774625282


def log(*a):
    print(f"[diode-index {time.strftime('%m-%d %H:%M:%S')}]", *a, flush=True)


def md5sum(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fov(fx, fy, cx, cy):
    return dict(hfov_deg=round(float(np.degrees(2 * np.arctan(cx / fx))), 3),
                vfov_deg=round(float(np.degrees(2 * np.arctan(cy / fy))), 3),
                centre_square_crop_fov_deg=round(float(np.degrees(2 * np.arctan(cy / fx))), 3))


def rays(h, w, intr):
    fx, fy, cx, cy = intr
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    return (u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy


def points(d, xn, yn, conv):
    if conv == "z":
        return np.stack([xn * d, yn * d, d], -1)
    r = np.stack([xn, yn, np.ones_like(xn)], -1)
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    return r * d[..., None]


def ransac_plane(P, rng, iters=300, thr=0.15):
    n = len(P)
    best, best_in = None, -1
    for _ in range(iters):
        a, b, c = P[rng.choice(n, 3, replace=False)]
        nv = np.cross(b - a, c - a)
        nn = np.linalg.norm(nv)
        if nn < 1e-9:
            continue
        nv /= nn
        inl = np.abs((P - a) @ nv) < thr
        k = int(inl.sum())
        if k > best_in:
            best, best_in = inl, k
    if best is None:
        return None
    Q = P[best]
    c0 = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c0, full_matrices=False)
    nv = vt[-1]
    res = (Q - c0) @ nv
    h = float(-(c0 @ nv))                               # signed distance from camera origin to plane
    if h < 0:
        nv, h = -nv, -h                                 # orient the normal towards the camera (upward for ground)
    return dict(inlier_frac=best_in / n, rms_m=float(np.sqrt((res ** 2).mean())), normal=nv, height_m=h)


def ground_check(d, valid, rays_by):
    """RANSAC plane on the bottom quarter under four readings: {z, ray} x {devkit, corrected} intrinsics."""
    h = d.shape[0]
    sel = valid.copy()
    sel[: 3 * h // 4] = False
    idx = np.flatnonzero(sel)
    if idx.size < 2000:
        return None
    idx = np.random.default_rng(SEED).choice(idx, min(idx.size, 20000), replace=False)
    dd = d.ravel()[idx]
    out = {"n_points": int(idx.size)}
    for name, (xn, yn) in rays_by.items():
        for conv in ("z", "ray"):
            P = points(dd, xn.ravel()[idx], yn.ravel()[idx], conv)
            f = ransac_plane(P, np.random.default_rng(SEED))
            key = f"{conv}_{name}"
            if f is None:
                out[key] = None
                continue
            nx, ny, nz = f["normal"]
            out[key] = dict(inlier_frac=round(f["inlier_frac"], 4), rms_m=round(f["rms_m"], 4),
                            height_m=round(f["height_m"], 3),
                            # camera x right, y down, z forward; world-up in camera coords = (0,-cos e, sin e) at pitch e
                            elevation_deg=round(float(np.degrees(np.arcsin(np.clip(nz, -1, 1)))), 2),
                            roll_deg=round(float(np.degrees(np.arctan2(nx, -ny))), 2),
                            tilt_from_camera_up_deg=round(float(np.degrees(np.arccos(np.clip(-ny, -1, 1)))), 2))
    return out


LAMS = np.round(np.arange(-1.0, 2.0001, 0.125), 3)


def huber_plane_mad(P, iters=20):
    w = np.ones(len(P))
    for _ in range(iters):
        c = (P * w[:, None]).sum(0) / w.sum()
        _, _, vt = np.linalg.svd((P - c) * np.sqrt(w)[:, None], full_matrices=False)
        r = (P - c) @ vt[-1]
        sc = 1.4826 * np.median(np.abs(r)) + 1e-6
        w = 1.0 / np.maximum(1.0, np.abs(r) / (1.5 * sc))
    return float(np.median(np.abs(r)))


def lambda_scan(d, valid, xn, yn, cos_t):
    """Reading family point = d * cos^lam * (x_n, y_n, 1) on a fixed bottom-quarter pixel set (corrected intrinsics)."""
    h = d.shape[0]
    sel = valid.copy()
    sel[: 3 * h // 4] = False
    idx = np.flatnonzero(sel)
    if idx.size < 2000:
        return None
    idx = np.random.default_rng(SEED).choice(idx, min(idx.size, 20000), replace=False)
    dd, x, y, c = d.ravel()[idx], xn.ravel()[idx], yn.ravel()[idx], cos_t.ravel()[idx]
    mads = []
    for lam in LAMS:
        s = dd * c ** lam
        mads.append(huber_plane_mad(np.stack([x * s, y * s, s], -1)))
    mads = np.array(mads)
    k = int(np.argmin(mads))
    i0, i1 = int(np.flatnonzero(LAMS == 0.0)[0]), int(np.flatnonzero(LAMS == 1.0)[0])
    return dict(lam_star=float(LAMS[k]), mad_m_at_lam_star=round(float(mads[k]), 5),
                mad_m_z=round(float(mads[i0]), 5), mad_m_ray=round(float(mads[i1]), 5))


def interior_mask(d, valid):
    from scipy import ndimage
    full = ndimage.minimum_filter(valid.astype(np.uint8), size=5, mode="constant", cval=0) > 0
    big = np.where(valid, d, 0.0)
    small = np.where(valid, d, np.inf)
    mx = ndimage.maximum_filter(big, size=5, mode="nearest")
    mn = ndimage.minimum_filter(small, size=5, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        return full & (mx / mn <= EDGE_RATIO)


def crop_geometry(w, h):
    """quicklook.crop_geometry: shortest edge -> 518, centre crop 518; orig = ((x518 + dx) / sx, (y518 + dy) / sy)."""
    sc = CROP / min(w, h)
    w2, h2 = max(int(round(w * sc)), CROP), max(int(round(h * sc)), CROP)
    return w2 / w, h2 / h, (w2 - CROP) // 2, (h2 - CROP) // 2


def grid_counts(d, valid):
    """33x33 grid over the backbone's centre crop; a cell counts when >= 50 % of its pixels are valid; cell depth =
    median of its valid pixels (stored depth)."""
    h, w = d.shape
    sx, sy, dx, dy = crop_geometry(w, h)
    ex = np.round((np.arange(G + 1) * CROP / G + dx) / sx).astype(int)
    ey = np.round((np.arange(G + 1) * CROP / G + dy) / sy).astype(int)
    med = np.full((G, G), np.nan)
    for i in range(G):
        for j in range(G):
            vv = valid[ey[i]:ey[i + 1], ex[j]:ex[j + 1]]
            if vv.size and vv.mean() >= 0.5:
                med[i, j] = np.median(d[ey[i]:ey[i + 1], ex[j]:ex[j + 1]][vv])
    m = med[np.isfinite(med)]
    return dict(crop_px_xyxy=[int(ex[0]), int(ey[0]), int(ex[-1]), int(ey[-1])], n_cells=G * G,
                n_cells_valid=int(m.size), n_lt30=int((m < B).sum()), n_gt30=int((m > B).sum()),
                n_lt24=int((m < LO).sum()), n_24_37p5=int(((m >= LO) & (m <= HI)).sum()), n_gt37p5=int((m > HI).sum()))


def read_moge_depth(path):
    """MoGe's io.read_depth (log-encoded uint16 PNG with near/far in the text chunk)."""
    from PIL import Image
    im = Image.open(path)
    near, far = float(im.info["near"]), float(im.info["far"])
    a = np.array(im)
    mn, mi = a == 0, a == 65535
    t = (a.astype(np.float64) - 1) / 65533
    dep = near ** (1 - t) * far ** t
    if "unit" in im.info:
        dep = dep * float(im.info["unit"])
    dep[mn] = np.nan
    dep[mi] = np.inf
    return dep


def moge_crosscheck():
    """Raw DIODE depth against MoGe's processed depth (three outdoor images): which reading MoGe's authors used."""
    peek = os.path.join(ROOT, "_meta", "moge_eval_peek")
    rows = []
    cos_c = None
    for p in sorted(glob.glob(os.path.join(peek, "*_depth.png"))):
        name = os.path.basename(p)[: -len("_depth.png")]
        sc, scan = name.split("_")[:2]
        base = os.path.join(ROOT, "val", "outdoor", f"scene_{sc}", f"scan_{scan}", name)
        raw = np.load(base + "_depth.npy").squeeze().astype(np.float64)
        valid = (np.load(base + "_depth_mask.npy") > 0) & (raw > 0) & np.isfinite(raw)
        mg = read_moge_depth(p)
        kept = np.isfinite(mg) & (mg > 0)
        ok = valid & kept
        if cos_c is None:
            xn, yn = rays(*raw.shape, INTR["corrected"])
            cos_c = 1.0 / np.sqrt(xn ** 2 + yn ** 2 + 1)
        r = dict(image=name, n_valid_raw=int(valid.sum()), n_kept_by_moge=int(ok.sum()),
                 n_moge_outside_raw_mask=int((kept & ~valid).sum()),
                 ratio_moge_over_raw_p1_p50_p99=[round(float(x), 5) for x in np.percentile(mg[ok] / raw[ok], [1, 50, 99])],
                 median_abs_log_ratio=dict(
                     same=round(float(np.median(np.abs(np.log(mg[ok] / raw[ok])))), 6),
                     raw_times_cos_corrected=round(float(np.median(np.abs(np.log(mg[ok] / (raw[ok] * cos_c[ok]))))), 6),
                     raw_over_cos_corrected=round(float(np.median(np.abs(np.log(mg[ok] / (raw[ok] / cos_c[ok]))))), 6)),
                 share_gt30_raw_valid=round(float((raw[valid] > B).mean()), 4),
                 share_gt30_moge_kept=round(float((raw[ok] > B).mean()), 4),
                 removed_depth_p5_p50_p95=[round(float(x), 2) for x in np.percentile(raw[valid & ~kept], [5, 50, 95])]
                 if (valid & ~kept).any() else None)
        rows.append(r)
    return dict(n=len(rows), images=rows,
                note="MoGe's processed DIODE depth equals the raw depth up to PNG quantisation ('same' ~1e-5) and MoGe "
                     "treats depth as distance along the optical axis; MoGe additionally drops pixels ('Boundary "
                     "artifacts filtered'), which this index does not do (it uses DIODE's own mask).")


def main():
    from PIL import Image
    arc = os.path.join(ROOT, "val.tar.gz")
    chk_path = os.path.join(HERE, "diode_val_archive_check.json")      # verify_diode_archive.py (streaming pass)
    archive_check = json.load(open(chk_path)) if os.path.exists(chk_path) else None
    if archive_check:
        md5 = archive_check["md5_recomputed"]
    else:
        md5 = md5sum(arc) if os.path.exists(arc) else None
    log("md5", md5, "expected", MD5, "match" if md5 == MD5 else "MISMATCH")
    meta = json.load(open(os.path.join(ROOT, "_meta", "diode_meta.json")))
    names = []
    for sc, scans in sorted(meta["val"]["outdoor"].items()):
        for scan, items in sorted(scans.items()):
            names += [(sc, scan, it) for it in sorted(items)]
    log("outdoor val items in diode_meta.json:", len(names))
    on_disk = sorted(glob.glob(os.path.join(ROOT, "val", "outdoor", "*", "*", "*_depth_mask.npy")))
    log("outdoor depth masks on disk:", len(on_disk))

    in_meta = {it for _, _, it in names}
    disk_items = [(p.split(os.sep)[-3], p.split(os.sep)[-2], os.path.basename(p)[: -len("_depth_mask.npy")])
                  for p in on_disk]
    if LIMIT:
        disk_items = disk_items[::max(1, len(disk_items) // LIMIT)][:LIMIT]
    rays_by, cos_c = None, None
    rows, missing = [], []
    for k, (sc, scan, it) in enumerate(disk_items):
        rel = os.path.join("val", "outdoor", sc, scan, it)
        fi, fd, fm = (os.path.join(ROOT, rel + s) for s in (".png", "_depth.npy", "_depth_mask.npy"))
        if not all(os.path.exists(f) for f in (fi, fd, fm)):
            missing.append(rel)
            continue
        with Image.open(fi) as im:
            W, H = im.size
            mode = im.mode
        d_raw = np.load(fd)
        m_raw = np.load(fm)
        d = d_raw.squeeze().astype(np.float64)
        fin = np.isfinite(d)
        valid = (m_raw > 0) & (d > 0) & fin
        v = d[valid]
        if rays_by is None:
            rays_by = {n: rays(*d.shape, intr) for n, intr in INTR.items()}
            xc, yc = rays_by["corrected"]
            cos_c = 1.0 / np.sqrt(xc ** 2 + yc ** 2 + 1)
        tok = it.split("_")
        r = dict(id=it, scene=sc, scan=scan, azimuth_token=tok[-2], elevation_token=tok[-1],
                 elevation_nominal_deg=int(tok[-1]) - 10, in_devkit_meta=it in in_meta,
                 image=rel + ".png", depth=rel + "_depth.npy", mask=rel + "_depth_mask.npy",
                 width=W, height=H, image_mode=mode, depth_shape=list(d_raw.shape), depth_dtype=str(d_raw.dtype),
                 mask_shape=list(m_raw.shape), mask_dtype=str(m_raw.dtype),
                 mask_values=[float(x) for x in np.unique(m_raw)[:5]],
                 n_depth_zero=int((d == 0).sum()), n_depth_nonfinite=int((~fin).sum()),
                 n_depth_negative=int((d < 0).sum()),
                 valid_frac=round(float(valid.mean()), 5), n_valid=int(valid.sum()),
                 n_depth_pos_mask0=int(((d > 0) & fin & ~(m_raw > 0)).sum()),
                 n_mask1_depth0=int(((m_raw > 0) & ~((d > 0) & fin)).sum()),
                 top_quarter_invalid_frac=round(float(1 - valid[: d.shape[0] // 4].mean()), 4))
        if v.size:
            p5, p50, p95 = np.percentile(v, [5, 50, 95])
            ray = (d / cos_c)[valid]
            inter = interior_mask(d, valid)
            vi = d[inter]
            gt, lt = float((v > B).mean()), float((v < B).mean())
            lo, hi = float((v < LO).mean()), float((v > HI).mean())
            r.update(depth_p5=round(float(p5), 3), depth_p50=round(float(p50), 3), depth_p95=round(float(p95), 3),
                     depth_min=round(float(v.min()), 3), depth_max=round(float(v.max()), 3),
                     share_valid_lt24=round(lo, 5),
                     share_valid_24_37p5=round(float(((v >= LO) & (v <= HI)).mean()), 5),
                     share_valid_gt37p5=round(hi, 5),
                     share_valid_gt30=round(gt, 5), share_valid_lt30=round(lt, 5),
                     min_side_share=round(min(gt, lt), 5), min_side_share_outside_band=round(min(lo, hi), 5),
                     n_valid_lt0p6=int((v < 0.6).sum()), n_valid_gt350=int((v > 350).sum()),
                     euclid_p50=round(float(np.median(ray)), 3),
                     share_valid_lt24_euclid=round(float((ray < LO).mean()), 5),
                     share_valid_24_37p5_euclid=round(float(((ray >= LO) & (ray <= HI)).mean()), 5),
                     share_valid_gt37p5_euclid=round(float((ray > HI).mean()), 5),
                     share_valid_gt30_euclid=round(float((ray > B).mean()), 5),
                     interior_frac_of_valid=round(float(vi.size / v.size), 5),
                     share_interior_gt30=round(float((vi > B).mean()), 5) if vi.size else None,
                     min_side_share_interior=round(float(min((vi > B).mean(), (vi < B).mean())), 5) if vi.size else None)
        r["grid33_centre_crop"] = grid_counts(d, valid)
        r["ground_plane_check"] = ground_check(d, valid, rays_by)
        r["reading_scan"] = lambda_scan(d, valid, *rays_by["corrected"], cos_c) if r["ground_plane_check"] else None
        rows.append(r)
        if k % 50 == 0:
            log(f"{k}/{len(disk_items)} {it} valid={r['valid_frac']:.3f} p50={r.get('depth_p50')} "
                f"gt30={r.get('share_valid_gt30')}")

    # ---- summaries (descriptive) ----
    def q(a):
        a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
        return None if a.size == 0 else dict(n=int(a.size), p5=round(float(np.percentile(a, 5)), 4),
                                               p25=round(float(np.percentile(a, 25)), 4),
                                               p50=round(float(np.median(a)), 4),
                                               p75=round(float(np.percentile(a, 75)), 4),
                                               p95=round(float(np.percentile(a, 95)), 4))

    TH = (0.01, 0.05, 0.10, 0.20, 0.30)
    minside = [r.get("min_side_share", 0.0) for r in rows]
    minside_i = [r.get("min_side_share_interior") or 0.0 for r in rows]
    both = {f">={t:.2f}_each_side": int(sum(m >= t for m in minside)) for t in TH}
    both_i = {f">={t:.2f}_each_side": int(sum(m >= t for m in minside_i)) for t in TH}
    minside_b = [r.get("min_side_share_outside_band", 0.0) for r in rows]
    both_b = {f">={t:.2f}_below24_and_above37p5": int(sum(m >= t for m in minside_b)) for t in TH}
    vr = [r for r in rows if r.get("depth_min") is not None]
    depth_range = dict(
        sensor_spec_m=[0.6, 350.0],
        valid_depth_min_m=round(min(r["depth_min"] for r in vr), 3) if vr else None,
        valid_depth_max_m=round(max(r["depth_max"] for r in vr), 3) if vr else None,
        n_images_with_valid_lt0p6=int(sum(r.get("n_valid_lt0p6", 0) > 0 for r in rows)),
        n_valid_pixels_lt0p6=int(sum(r.get("n_valid_lt0p6", 0) for r in rows)),
        n_images_with_valid_gt350=int(sum(r.get("n_valid_gt350", 0) > 0 for r in rows)),
        n_valid_pixels_gt350=int(sum(r.get("n_valid_gt350", 0) for r in rows)),
        note="valid = mask > 0 AND depth > 0 AND finite; stored depth (along the optical axis)")
    mask_conv = dict(
        mask_values_seen=sorted({x for r in rows for x in r["mask_values"]}),
        mask_dtypes=sorted({r["mask_dtype"] for r in rows}), depth_dtypes=sorted({r["depth_dtype"] for r in rows}),
        depth_shapes=sorted({str(r["depth_shape"]) for r in rows}),
        n_pixels_total=int(sum(r["width"] * r["height"] for r in rows)),
        n_pixels_depth_zero=int(sum(r["n_depth_zero"] for r in rows)),
        n_pixels_depth_nonfinite=int(sum(r["n_depth_nonfinite"] for r in rows)),
        n_pixels_depth_negative=int(sum(r["n_depth_negative"] for r in rows)),
        n_pixels_mask1_depth_not_positive=int(sum(r["n_mask1_depth0"] for r in rows)),
        n_pixels_depth_positive_mask0=int(sum(r["n_depth_pos_mask0"] for r in rows)),
        n_images_depth_positive_mask0=int(sum(r["n_depth_pos_mask0"] > 0 for r in rows)),
        note="mask 0 with depth > 0 = returns rejected by the robust-median filter or hand-masked (the raw depth is "
             "kept under mask 0, paper Sec. 3.2); depth 0 = no return (paper: 'coded as depth 0')")
    gmin = [min(r["grid33_centre_crop"]["n_lt30"], r["grid33_centre_crop"]["n_gt30"]) for r in rows]
    gboth = {f">={t}_cells_each_side": int(sum(m >= t for m in gmin)) for t in (1, 11, 55, 109, 218)}
    per_scan = {}
    for r in rows:
        s = per_scan.setdefault(f"{r['scene']}/{r['scan']}", dict(n_images=0, n_both_sides_ge10pct=0,
                                                                  n_both_sides_ge5pct=0, n_median_gt30=0))
        s["n_images"] += 1
        s["n_both_sides_ge10pct"] += int(r.get("min_side_share", 0) >= 0.10)
        s["n_both_sides_ge5pct"] += int(r.get("min_side_share", 0) >= 0.05)
        s["n_median_gt30"] += int((r.get("depth_p50") or 0) > B)
    for key, s in per_scan.items():
        hs = [r["ground_plane_check"]["z_corrected"]["height_m"] for r in rows
              if f"{r['scene']}/{r['scan']}" == key and r["elevation_token"] in ("000", "010")
              and r["ground_plane_check"] and r["ground_plane_check"]["z_corrected"]
              and r["ground_plane_check"]["z_corrected"]["inlier_frac"] >= 0.5]
        s["camera_height_m_median"] = round(float(np.median(hs)), 3) if hs else None
        s["camera_height_n_fits"] = len(hs)

    def fits(rs, key):
        return [r["ground_plane_check"][key] for r in rs if r["ground_plane_check"] and r["ground_plane_check"][key]]

    by_tok = {}
    for t in sorted({r["elevation_token"] for r in rows}):
        rs = [r for r in rows if r["elevation_token"] == t]
        zc, zd = fits(rs, "z_corrected"), fits(rs, "z_devkit")
        zc_g = [g for g in zc if g["inlier_frac"] >= 0.5]
        by_tok[t] = dict(n_images=len(rs), top_quarter_invalid_frac=q([r["top_quarter_invalid_frac"] for r in rs]),
                         depth_p50=q([r.get("depth_p50") for r in rs]),
                         share_valid_gt30=q([r.get("share_valid_gt30") for r in rs]),
                         n_ground_fits=len(zc), n_ground_fits_inlier_ge_half=len(zc_g),
                         elevation_deg_corrected=q([g["elevation_deg"] for g in zc]),
                         elevation_deg_corrected_inlier_ge_half=q([g["elevation_deg"] for g in zc_g]),
                         elevation_deg_devkit=q([g["elevation_deg"] for g in zd]),
                         height_m_corrected_inlier_ge_half=q([g["height_m"] for g in zc_g]),
                         roll_deg_corrected_inlier_ge_half=q([g["roll_deg"] for g in zc_g]))
    conv = {}
    for name in INTR:
        pairs = [(r["ground_plane_check"][f"z_{name}"], r["ground_plane_check"][f"ray_{name}"]) for r in rows
                 if r["ground_plane_check"] and r["ground_plane_check"][f"z_{name}"]
                 and r["ground_plane_check"][f"ray_{name}"]]
        conv[name] = dict(n_fits=len(pairs),
                          n_z_more_inliers=int(sum(a["inlier_frac"] > b["inlier_frac"] for a, b in pairs)),
                          n_ray_more_inliers=int(sum(b["inlier_frac"] > a["inlier_frac"] for a, b in pairs)),
                          n_tied=int(sum(a["inlier_frac"] == b["inlier_frac"] for a, b in pairs)),
                          z_inlier_frac=q([a["inlier_frac"] for a, _ in pairs]),
                          ray_inlier_frac=q([b["inlier_frac"] for _, b in pairs]),
                          z_rms_m=q([a["rms_m"] for a, _ in pairs]), ray_rms_m=q([b["rms_m"] for _, b in pairs]))
    def lam_summary(rs):
        ls = [r["reading_scan"] for r in rs if r["reading_scan"]]
        if not ls:
            return None
        lam = np.array([x["lam_star"] for x in ls])
        vals, cnt = np.unique(lam, return_counts=True)
        return dict(n=len(ls), lam_star_median=float(np.median(lam)),
                    lam_star_counts={f"{v:g}": int(c) for v, c in zip(vals, cnt)},
                    n_lam_star_within_0p25_of_z=int((np.abs(lam) <= 0.25).sum()),
                    n_lam_star_within_0p25_of_ray=int((np.abs(lam - 1) <= 0.25).sum()),
                    n_mad_z_lt_mad_ray=int(sum(x["mad_m_z"] < x["mad_m_ray"] for x in ls)),
                    mad_m_z=q([x["mad_m_z"] for x in ls]), mad_m_ray=q([x["mad_m_ray"] for x in ls]))

    planar = [r for r in rows if r["ground_plane_check"] and r["ground_plane_check"]["z_corrected"]
              and r["ground_plane_check"]["ray_corrected"]
              and min(r["ground_plane_check"]["z_corrected"]["inlier_frac"],
                      r["ground_plane_check"]["ray_corrected"]["inlier_frac"]) >= 0.9]
    conv["reading_scan_planar_ground"] = lam_summary(planar)
    conv["reading_scan_all_ground_fits"] = lam_summary(rows)
    conv["reading_scan_note"] = ("lam = 0: depth along the optical axis; lam = 1: along the ray. Huber plane, median "
                                 "absolute residual in metres, fixed pixel set per image, corrected intrinsics. "
                                 "'planar_ground' = bottom quarter with RANSAC inliers >= 0.9 under both readings.")
    conv["note"] = ("RANSAC plane (300 draws, 0.15 m inlier distance, seed 20260921) on up to 20k valid pixels of the "
                    "bottom quarter. Under the z reading planarity does not depend on the focal length; under the ray "
                    "reading it holds only for ray-distance data with the right focal length.")
    gz = fits(rows, "z_corrected")
    summary = dict(
        n_outdoor_in_devkit_meta=len(names), n_on_disk=len(on_disk), n_indexed=len(rows), n_missing=len(missing),
        n_indexed_not_in_devkit_meta=int(sum(not r["in_devkit_meta"] for r in rows)),
        missing=missing[:20], n_scenes=len({r["scene"] for r in rows}), n_scans=len({r["scan"] for r in rows}),
        n_by_elevation_token={t: v["n_images"] for t, v in by_tok.items()},
        image_sizes=sorted({f"{r['width']}x{r['height']}" for r in rows}),
        valid_frac=q([r["valid_frac"] for r in rows]),
        depth_p5=q([r.get("depth_p5") for r in rows]), depth_p50=q([r.get("depth_p50") for r in rows]),
        depth_p95=q([r.get("depth_p95") for r in rows]), depth_max=q([r.get("depth_max") for r in rows]),
        share_valid_lt24=q([r.get("share_valid_lt24") for r in rows]),
        share_valid_24_37p5=q([r.get("share_valid_24_37p5") for r in rows]),
        share_valid_gt37p5=q([r.get("share_valid_gt37p5") for r in rows]),
        share_valid_gt30=q([r.get("share_valid_gt30") for r in rows]),
        share_valid_gt30_euclid=q([r.get("share_valid_gt30_euclid") for r in rows]),
        share_valid_gt37p5_euclid=q([r.get("share_valid_gt37p5_euclid") for r in rows]),
        interior_frac_of_valid=q([r.get("interior_frac_of_valid") for r in rows]),
        n_images_any_valid_gt30=int(sum(r.get("share_valid_gt30", 0) > 0 for r in rows)),
        n_images_median_gt30=int(sum((r.get("depth_p50") or 0) > B for r in rows)),
        n_images_p95_gt30=int(sum((r.get("depth_p95") or 0) > B for r in rows)),
        n_images_p5_gt30=int(sum((r.get("depth_p5") or 0) > B for r in rows)),
        min_side_share=q(minside), images_with_share_on_both_sides=both,
        images_with_interior_share_on_both_sides=both_i,
        min_side_share_outside_band=q(minside_b), images_with_share_on_both_sides_outside_band=both_b,
        depth_range=depth_range, mask_convention_measured=mask_conv,
        grid33_valid_cells=q([r["grid33_centre_crop"]["n_cells_valid"] for r in rows]),
        grid33_min_side_cells=q(gmin), images_with_cells_on_both_sides=gboth,
        grid33_cells_total=dict(
            valid=int(sum(r["grid33_centre_crop"]["n_cells_valid"] for r in rows)),
            lt24=int(sum(r["grid33_centre_crop"]["n_lt24"] for r in rows)),
            band_24_37p5=int(sum(r["grid33_centre_crop"]["n_24_37p5"] for r in rows)),
            gt37p5=int(sum(r["grid33_centre_crop"]["n_gt37p5"] for r in rows)),
            lt30=int(sum(r["grid33_centre_crop"]["n_lt30"] for r in rows)),
            gt30=int(sum(r["grid33_centre_crop"]["n_gt30"] for r in rows))),
        valid_pixels_total=dict(
            n=int(sum(r["n_valid"] for r in rows)),
            lt24=int(round(sum(r["n_valid"] * r.get("share_valid_lt24", 0) for r in rows))),
            band_24_37p5=int(round(sum(r["n_valid"] * r.get("share_valid_24_37p5", 0) for r in rows))),
            gt37p5=int(round(sum(r["n_valid"] * r.get("share_valid_gt37p5", 0) for r in rows))),
            lt30=int(round(sum(r["n_valid"] * r.get("share_valid_lt30", 0) for r in rows))),
            gt30=int(round(sum(r["n_valid"] * r.get("share_valid_gt30", 0) for r in rows)))),
        per_scan=per_scan,
        n_images_with_valid_gt350=int(sum(r.get("n_valid_gt350", 0) > 0 for r in rows)),
        n_images_depth_pos_but_masked=int(sum(r["n_depth_pos_mask0"] > 0 for r in rows)),
        n_images_mask1_depth0=int(sum(r["n_mask1_depth0"] > 0 for r in rows)),
        ground_height_m_corrected_inlier_ge_half=q([g["height_m"] for g in gz if g["inlier_frac"] >= 0.5]),
        depth_convention_check=conv, moge_crosscheck=moge_crosscheck(), by_elevation_token=by_tok)

    # ---- measured statements (generated from the numbers above, never hand-written) ----
    def tokmed(t, key):
        v = (by_tok.get(t) or {}).get(key)
        return None if not v else v["p50"]
    e000c, e010c = tokmed("000", "elevation_deg_corrected_inlier_ge_half"), tokmed("010", "elevation_deg_corrected_inlier_ge_half")
    e000d, e010d = tokmed("000", "elevation_deg_devkit"), tokmed("010", "elevation_deg_devkit")
    step = lambda a, b: None if a is None or b is None else round(b - a, 2)
    rs_pl = conv.get("reading_scan_planar_ground") or {}
    mc = summary["moge_crosscheck"]["images"]
    mc_same = [x["median_abs_log_ratio"]["same"] for x in mc]
    mc_cos = [x["median_abs_log_ratio"]["raw_over_cos_corrected"] for x in mc]
    measured = dict(
        pitch_median_deg_token000_corrected=e000c, pitch_median_deg_token010_corrected=e010c,
        pitch_step_000_to_010_corrected_deg=step(e000c, e010c),
        pitch_median_deg_token000_devkit=e000d, pitch_median_deg_token010_devkit=e010d,
        pitch_step_000_to_010_devkit_deg=step(e000d, e010d),
        pitch_note="ground-plane pitch from the bottom-quarter RANSAC fit under the z reading; the 000->010 step is "
                   "10 deg by construction, so the step under each intrinsics set is a focal-length check that does "
                   "not come from MoGe's authors (the corrected FOV was proposed by MoGe's first author)",
        reading_scan_planar_ground_n=rs_pl.get("n"), reading_scan_planar_ground_lam_star_median=rs_pl.get("lam_star_median"),
        moge_processed_vs_raw_median_abs_log_ratio_same=mc_same,
        moge_processed_vs_raw_median_abs_log_ratio_if_ray=mc_cos)

    lic_path = os.path.join(ROOT, "_meta", "LICENSE")
    lic_text = open(lic_path).read() if os.path.exists(lic_path) else None
    index = dict(
        meta=dict(
            dataset="DIODE (Dense Indoor and Outdoor DEpth), validation split, outdoor scenes",
            citation="Vasiljevic et al. 2019, 'DIODE: A Dense Indoor and Outdoor DEpth Dataset', arXiv:1908.00463v2",
            homepage="https://diode-dataset.org/",
            verified="2026-09-21: homepage, devkit files (byte-identical to GitHub master: LICENSE, intrinsics.txt, "
                     "README.md, diode.py, metrics.py), GitHub issues #9, #12, #20 (API, with comments), paper v2 "
                     "text (pdftotext)",
            archive_url="http://diode-dataset.s3.amazonaws.com/val.tar.gz",
            archive_bytes_expected=ARCHIVE_BYTES,
            archive_bytes=os.path.getsize(arc) if os.path.exists(arc) else None,
            md5_expected=MD5, md5_observed=md5, md5_match=md5 == MD5,
            md5_published_at=["https://github.com/diode-dataset/diode-devkit/blob/master/README.md",
                              "https://diode-dataset.org/"],
            archive_check=archive_check,
            extracted="val/outdoor only (indoor left in the archive)",
            licence=dict(
                name="MIT",
                homepage_quote="The DIODE dataset and the code is released using the MIT license.",
                homepage_url="https://diode-dataset.org/",
                licence_file_url="https://github.com/diode-dataset/diode-devkit/blob/master/LICENSE",
                licence_file_commit="'Create LICENSE', 2021-05-08T15:30:04Z",
                issue_9="https://github.com/diode-dataset/diode-devkit/issues/9: asked 2021-05-05 'what is the "
                        "LICENSE of this dataset? ... Am I allowed to use it for commercial purposes?'; collaborator "
                        "w-hc 2021-05-08: 'We have added the MIT license.' (closed)",
                licence_text=lic_text,
                local_copy=lic_path,
                obligation="keep the copyright and permission notice with copies or substantial portions"),
            intrinsics=dict(
                devkit=dict(fx=INTR["devkit"][0], fy=INTR["devkit"][1], cx=INTR["devkit"][2], cy=INTR["devkit"][3],
                            quote="The intrinsic parameters of the camera are:\n\t[fx, fy, cx, cy] = [886.81, 927.06, "
                                  "512, 384]\nThese are the parameters of the computational camera used to generate "
                                  "RGBD crops from the scans as described in Section 3.2 of the paper; please note "
                                  "that fx and fy are slightly different.",
                            source="https://github.com/diode-dataset/diode-devkit/blob/master/intrinsics.txt "
                                   "(commit 'added intrinsics', 2019-09-06)",
                            paper_quote="Sec. 3.2: 'We process the scans to produce a set of rectified RGB images "
                                        "(henceforth referred to as \"crops\") at a resolution of 768x1024.' ... 'We "
                                        "rectify each crop corresponding to 45 deg (vertical) x 60 deg (horizontal) FOV.'",
                            fixed="one camera for every crop (the crops are rendered from the panorama, not shot)",
                            **fov(*INTR["devkit"])),
                corrected=dict(fx=round(INTR["corrected"][0], 4), fy=round(INTR["corrected"][1], 4),
                               cx=INTR["corrected"][2], cy=INTR["corrected"][3],
                               normalized=[[1.2904127836227417, 0.0, 0.5], [0.0, 1.7210112810134888, 0.5]],
                               source="diode-devkit issue #20, opened 2024-07-11 by EasternJournalist (GitHub name "
                                      "Ruicheng Wang = MoGe's first author and top contributor of microsoft/MoGe), "
                                      "still open, no replies on 2026-09-21: 'Incorrect FoV 60 x 45, maybe 42.3 x "
                                      "32.4?'; quote: 'the FOV of 60x45 does not imply a consistent focal length in "
                                      "the X-Y axes, as tan(30):tan(22.5) is far from the 4:3 aspect ratio' ... 'The "
                                      "values I obtain are 42.3 horizontally and 32.4 vertically, with a standard "
                                      "deviation of less than 1'. Used in MoGe's evaluation data: Hugging Face "
                                      "Ruicheng/monocular-geometry-evaluation README 'FOV corrected as addressed in "
                                      "this issue'; identical meta.json intrinsics in 40/40 randomly read samples "
                                      "(peek_moge_diode_eval.py). Not independent of MoGe: see measured.pitch_note.",
                               hf_readme_count_note="the HF README says '325 indoor and 458 outdoor images'; its zip "
                                                    "index lists 771 = 325 + 446 (446 outdoor, as in the archive)",
                               urls=["https://github.com/diode-dataset/diode-devkit/issues/20",
                                     "https://huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation"],
                               **fov(*INTR["corrected"])),
                pixel_centre="rays through pixel centres (u + 0.5, v + 0.5)"),
            sensor="FARO Focus S350 phase-shift laser scanner; paper: 'between 0.6 m and 350 m with error as low as "
                   "1 mm', 0.009 deg; homepage: 'Max Range: 350 m', 'Min Range: 0.6 m'; paper: 'highly specular "
                   "objects as well as those that are farther than 350 m (including the sky) do not have an "
                   "associated depth measurement'; 'In the event that the set Xij is empty we record pij as having "
                   "no return (coded as depth 0).' Measured range of valid depth: summary.depth_range.",
            depth_rendering="paper Sec. 3.2: per crop pixel, points within 0.5 deg of the pixel ray; depth = robust "
                            "mean of the median 80 % of their depths (mixed values are possible at depth edges)",
            mask_convention="devkit README / homepage: 'Depth validity masks (*_depth_mask.npy): Binary depth "
                            "validity masks where 1 indicates valid sensor returns and 0 otherwise.' Paper Sec. 3.2: "
                            "'for every crop we create an automated \"validity mask\" using a robust median filter "
                            "that rejects depth returns that are too far from the median of a small neighborhood. We "
                            "provide the raw depth returns to allow users to implement alternative masking' ... 'for "
                            "the validation set we manually mask regions with spurious depth or inconsistencies "
                            "between RGB and depth.' Measured: summary.mask_convention_measured.",
            name_tokens="<scene>_<scan>_outdoor_<azimuth deg, 10-deg steps>_<elevation index 000..050>. Paper Sec. "
                        "3.2: 'at four elevation angles (-20, -10, 0, 10, 20, and 30)' (six listed). devkit issue "
                        "#12 (open): asked 'is 020 asimuth and 000 corresponding to -20 elevation ?', collaborator "
                        "w-hc 2021-09-22 'yes you are right'; asker 2021-09-23 'from my observation of the "
                        "horizontal line, 000 should be -10 and 010 is 0 elevation ?', w-hc 2021-09-23 'I confirmed "
                        "with the team and you are right. It is done to avoid negatives in the filenames.' "
                        "elevation_nominal_deg = token - 10 follows the second answer; measured pitch per token in "
                        "measured and summary.by_elevation_token. Tokens >= 020 rarely show ground in the bottom "
                        "quarter, so their mapping extends the 10-deg step.",
            measured=measured,
            validity_used="mask > 0 AND depth > 0 AND finite",
            boundary_m=B, band_m=[LO, HI],
            band_edges="lt24: d < 24; 24_37p5: 24 <= d <= 37.5; gt37p5: d > 37.5 (the three shares sum to 1)",
            band_rationale="30 m / 1.25 to 30 m x 1.25: a depth estimate within the standard delta<1.25 accuracy "
                           "ratio can fall on either side of 30 m for a true depth in this band.",
            interior="valid pixel whose 5x5 neighbourhood is fully valid and whose neighbourhood max/min depth ratio "
                     "is <= 1.25 (away from depth edges)",
            depth_reading="stored depth read as distance along the optical axis (z), as MoGe's evaluation reads it; "
                          "evidence in measured (reading_scan on planar ground, MoGe cross-check) and "
                          "summary.depth_convention_check",
            euclid="stored depth / cos(angle between pixel ray and optical axis), corrected intrinsics: straight-line "
                   "distance from the camera centre (x 1.00-1.11 of the stored depth over this FOV)",
            grid33="backbone centre crop (quicklook.crop_geometry: shortest edge -> 518, centre crop 518), 33x33 "
                   "cells; a cell counts when >= 50 % of its pixels are valid; cell depth = median of valid pixels",
            data_root=ROOT, script=os.path.relpath(__file__, os.path.dirname(os.path.dirname(os.path.dirname(HERE)))),
            built=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            descriptive_only="All numbers are descriptions; none is a pass/fail criterion."),
        summary=summary, images=rows)
    tmp = OUT + ".tmp"
    with open(tmp, "w") as f:
        json.dump(index, f, indent=1)
    os.replace(tmp, OUT)
    log("wrote", OUT, "images", len(rows), "missing", len(missing))
    s = dict(summary)
    for k in ("by_elevation_token", "per_scan", "moge_crosscheck"):
        s.pop(k)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    sys.exit(main())
