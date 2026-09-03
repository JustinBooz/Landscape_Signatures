#!/usr/bin/env python
"""
measure_v2_crop_geometry.py — EMPIRICAL rectilinearity audit of the v2 corrected crops.

RESEARCH_BRIEF O14: apple's in-place reprojection (27% of corpus) was "validated" by EYE on one
before/after montage; its quantitative mitigation was never run. This runs it.

Instrument: REUSED verbatim from graph_pipeline/qc_archetype_images.py — bow_metrics()
(edge-chain sagitta/chord line-bow, selftest-certified vs a synthetic barrel) composed with
center_crop_518() (the exact geometry DINOv3 saw). Nothing is reinvented.

Design (an absolute bow number is meaningless alone — the selftest shows a SEVERE k1=0.18 barrel
reads bow_p90 0.048 on a clean grid while real imagery reads ~0.24, i.e. scene content dominates):
  1. PAIRED v1-vs-v2 on the SAME sample_key (identical scene; only the crop recipe differs)
     -> removes the scene-content confound entirely. This is the positive control.
  2. edge/center ratio -> the RADIAL signature (barrel 2.7 vs real ~0.9); the lens diagnostic.
  3. CALIBRATION arm -> inject known barrel k1 into corrected GOOGLE crops (gnomonic Equi2Pers
     from a true equirect = exact by construction) to measure the instrument's DETECTION FLOOR on
     real landscape content. Converts "no difference" into "residual < k1_min (95% CI)".

v1 pixels resolved by the ONLY safe contract (repo memory reference_tar_pt_image_resolution):
manifest row -> embedding_file->tar + sample_key + image_type. NEVER by image_id row-index.

READ-ONLY against the live campaign. CPU-only. Writes graph_pipeline/outputs/qc/geom_check/.
"""
import os, io, sys, json, glob, math, time, tarfile, argparse, random
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, f"{REPO}/graph_pipeline")
OUT = f"{REPO}/graph_pipeline/outputs/qc/geom_check"
CROPS = f"{REPO}/v2_data/corrected_crops"
MANIFEST = f"{REPO}/graph_pipeline/outputs/manifest.parquet"
V1_TAR_DIRS = ["/media/jubooz/Data_1", "/media/jubooz/Data_2", "/media/jubooz/Data_2/Shards",
               "/media/jubooz/EXTERNAL_3", "/media/jubooz/DISK_1/shards", "/media/jubooz/DISK_1"]
SEED = 0
WORKERS = 5


# ----------------------------------------------------------------- worker
def _measure(args):
    """(group, key, jpeg_bytes, k1) -> (per-image bow metrics, per-chain records).
    k1>0 injects a synthetic barrel AFTER the 518 crop (calibration arm)."""
    group, key, blob, k1, extra = args
    import cv2
    cv2.setNumThreads(1)
    from PIL import Image
    from qc_archetype_images import bow_metrics
    from caption_archetypes import center_crop_518
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bow_chains import bow_chains
    try:
        pil = center_crop_518(Image.open(io.BytesIO(blob)).convert("RGB"))
        if k1 and k1 > 0:
            pil = _barrel(pil, k1)
        m = bow_metrics(pil)                     # certified per-image instrument
        m.update(group=group, key=key, k1=float(k1), **extra)
        ch = bow_chains(pil)                     # same extraction, chain level (for pooling)
        chains = dict(group=group, key=key, k1=float(k1),
                      bow=ch["bow"].astype(np.float32),
                      chord=ch["chord"].astype(np.float32),
                      mid_x=ch["mid_x"].astype(np.float32),
                      radius=ch["radius"].astype(np.float32))
        return m, chains
    except Exception as e:
        return {"group": group, "key": key, "k1": float(k1), "error": str(e)[:120]}, None


def _barrel(pil, k1):
    """Same barrel model as the instrument's selftest: r' = r(1 + k1 r^2), normalized radius."""
    from scipy.ndimage import map_coordinates
    from PIL import Image
    a = np.asarray(pil, np.float32)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    xn, yn = (xx - cx) / cx, (yy - cy) / cy
    r2 = xn ** 2 + yn ** 2
    xs, ys = cx + xn * (1 + k1 * r2) * cx, cy + yn * (1 + k1 * r2) * cy
    out = np.stack([map_coordinates(a[..., c], [ys, xs], order=1, mode="nearest")
                    for c in range(3)], -1)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


# ----------------------------------------------------------------- readers
def v1_tar_index():
    idx = {}
    for d in V1_TAR_DIRS:
        for t in glob.glob(f"{d}/*.tar"):
            idx.setdefault(os.path.basename(t), t)
    return idx


def read_v2(source, variant, want, rng):
    """Stream finalized tars + the growing .part (read-only, tolerant of truncation).
    Returns list of (key, blob, extra{resolve,fov_deg})."""
    out = []
    paths = sorted(glob.glob(f"{CROPS}/{source}/{variant}/*.tar"))
    paths += sorted(glob.glob(f"{CROPS}/{source}/{variant}/*.tar.part"))
    for p in paths:
        if len(out) >= want:
            break
        pend, meta = {}, {}
        try:
            with tarfile.open(p, "r|") as tf:      # stream: safe on a file being appended
                for m in tf:
                    if len(out) >= want:
                        break
                    if m.name.endswith(".meta.json"):
                        d = json.load(tf.extractfile(m))
                        sk = d["sample_key"]
                        fov = d.get("fov_deg")
                        meta[sk] = {"resolve": d.get("resolve", "?"),
                                    "fov_deg": float(fov["img1"]) if isinstance(fov, dict)
                                    else float(fov or 0)}
                        if sk in pend:
                            out.append((sk, pend.pop(sk), meta[sk]))
                    elif m.name.endswith(".img1.jpg"):   # img1 only = one view per sample
                        sk = m.name[:-len(".img1.jpg")]
                        blob = tf.extractfile(m).read()
                        if sk in meta:
                            out.append((sk, blob, meta[sk]))
                        else:
                            pend[sk] = blob
        except (tarfile.ReadError, EOFError) as e:
            print(f"  [{os.path.basename(p)}] stream end ({type(e).__name__}) after {len(out)}")
    return out[:want]


def read_v1(keys, man, want, rng, max_tars=8):
    """v1 pixels for the given sample_keys (img1).

    I/O contract: RANDOM-ACCESS mode ("r") — tarfile scans 512B headers and SEEKS over data
    blocks, so we read only the members we want. Stream mode ("r|") reads every byte of a
    multi-GB tar (measured: 17 GB for 160 scattered keys) and starves the live campaign.
    Tars are visited most-keys-first and capped at `max_tars`: each cold open costs ~0.2 GB of
    header scan, so fanout — not member count — is what hurts (google keys hit 414 tars).
    """
    idx = v1_tar_index()
    sub = man[man.sample_key.isin(set(keys)) & (man.image_type == "img1")]
    out = []
    order = sub.groupby("embedding_file").size().sort_values(ascending=False).index[:max_tars]
    for ef in order:
        if len(out) >= want:
            break
        tp = idx.get(ef.replace(".pt", ".tar"))
        if not tp:
            continue
        g = sub[sub.embedding_file == ef]
        try:
            with tarfile.open(tp, "r") as tf:      # random access: header scan + targeted reads
                for k in g.sample_key:
                    if len(out) >= want:
                        break
                    try:
                        m = tf.getmember(f"{k}.img1.jpg")
                    except KeyError:
                        continue
                    out.append((k, tf.extractfile(m).read(), {}))
        except Exception as e:
            print(f"  [v1 {ef}] {type(e).__name__}: {str(e)[:60]}")
    return out


# ----------------------------------------------------------------- stats
def boot_ci(x, fn=np.median, B=2000, rng=None):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return (np.nan, np.nan, np.nan)
    rng = rng or np.random.default_rng(SEED)
    bs = np.array([fn(rng.choice(x, len(x), replace=True)) for _ in range(B)])
    return float(fn(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=900, help="target crops per group")
    ap.add_argument("--n-calib", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    t0 = time.time()

    man = pd.read_parquet(MANIFEST, columns=["source", "sample_key", "image_type",
                                             "embedding_file"])
    jobs, groups = [], {}

    # ---- v2 corrected groups
    for gname, src, var in [("apple_v2_fov_capped", "apple", "fov_capped"),
                            ("google_v2_fov90", "google", "fov90"),
                            ("google_v2_fov72", "google", "fov72"),
                            ("mappano_v2_fov90", "mapillary_pano", "fov90")]:
        s = read_v2(src, var, args.n, rng)
        groups[gname] = s
        print(f"[{gname}] {len(s)} crops")
        jobs += [(gname, k, b, 0.0, e) for k, b, e in s]

    # ---- v1 apple: PAIRED positive control (same sample_key = same pano = same scene).
    # Only the crop recipe differs, so the scene-content confound cancels. Cheap because the
    # apple lane runs tar-sequentially: ~3000 v2 keys land in just 16 v1 tars.
    keys = [k for k, _, _ in groups.get("apple_v2_fov_capped", [])]
    s = read_v1(keys, man[man.source == "apple"], args.n, rng, max_tars=8)
    print(f"[apple_v1_distorted] {len(s)} crops (PAIRED to apple_v2)")
    jobs += [("apple_v1_distorted", k, b, 0.0, {}) for k, b, _ in s]

    # ---- v1 unpaired reference groups. Sample TARS first, then keys within them: a
    # manifest-wide random sample scatters over hundreds of tars (google v2's 900 keys touch
    # 414). These are distributional context, NOT paired controls — reported as such.
    tidx = v1_tar_index()
    for gname, src in [("google_v1_distorted", "google"),
                       ("mapseq_v1_native", "mapillary_sequence")]:
        pool = man[(man.source == src) & (man.image_type == "img1")]
        avail = [f for f in pool.embedding_file.unique() if f.replace(".pt", ".tar") in tidx]
        if not avail:
            print(f"[{gname}] no v1 tars visible — skipped")
            continue
        pick = set(rng.sample(sorted(avail), min(6, len(avail))))
        sel = pool[pool.embedding_file.isin(pick)]
        sel = sel.sample(min(len(sel), args.n * 3), random_state=SEED)
        s = read_v1(list(sel.sample_key), sel, args.n, rng, max_tars=6)
        print(f"[{gname}] {len(s)} crops (unpaired, {len(pick)} tars)")
        jobs += [(gname, k, b, 0.0, {}) for k, b, _ in s]

    # ---- calibration: known barrel injected into EXACT corrected google crops
    calib = groups.get("google_v2_fov90", [])[: args.n_calib]
    for k1 in (0.01, 0.02, 0.05, 0.10, 0.18):
        jobs += [(f"calib_google_k1_{k1:g}", k, b, k1, {}) for k, b, _ in calib]
    print(f"[calibration] {len(calib)} crops x 5 k1 levels")

    print(f"measuring {len(jobs):,} crops on {WORKERS} workers ...")
    rows, crows = [], []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for i, (m, ch) in enumerate(ex.map(_measure, jobs, chunksize=16)):
            rows.append(m)
            if ch is not None and len(ch["bow"]):
                for b, c, mx, r in zip(ch["bow"], ch["chord"], ch["mid_x"], ch["radius"]):
                    crows.append((ch["group"], ch["key"], ch["k1"], float(b), float(c),
                                  float(mx), float(r)))
            if (i + 1) % 1000 == 0:
                print(f"  {i+1}/{len(jobs)}  ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_parquet(f"{OUT}/bow_measurements.parquet", index=False)
    cf = pd.DataFrame(crows, columns=["group", "key", "k1", "bow", "chord", "mid_x", "radius"])
    cf.to_parquet(f"{OUT}/bow_chains.parquet", index=False)
    print(f"wrote {OUT}/bow_measurements.parquet  ({len(df):,} rows, {time.time()-t0:.0f}s)")
    print(f"wrote {OUT}/bow_chains.parquet  ({len(cf):,} chains)")


if __name__ == "__main__":
    main()
