#!/usr/bin/env python
"""Line-bow audit of v1 `mapillary_sequence` crops (the never-audited "clean" 21%).

CLAIM UNDER TEST (v2/CROP_FIX.md): mapillary_sequence is "native perspective
frames, already clean", so D6 re-extracts all 1.53M of them with crops UNCHANGED
(reproject_fix.py: "mapillary_sequence: not processed here"). That claim was never
measured, and Mapillary sequences are USER-CONTRIBUTED — GoPro / action-cam /
fisheye / phone. If a fisheye subpopulation hides inside "clean", that fraction
enters v2 uncorrected.

INSTRUMENT: reused verbatim from graph_pipeline/qc_archetype_images.py
(`bow_metrics`, selftest-certified vs a synthetic barrel). NOT reinvented.

CALIBRATION (measured 2026-07-15 via q._selftest_distortion):
  synthetic straight grid : bow_p90 0.0000, edge/center  n/a
  synthetic barrel k1=0.18: bow_p90 0.0484, edge/center  2.7
  real v1 frames (report) : bow_p90 0.16-0.19, edge/center 0.83-0.96
=> On real photographs bow MAGNITUDE is dominated by scene content (foliage,
   clouds, irregular edges) and sits 3-4x ABOVE a strong synthetic barrel. The
   magnitude therefore carries almost no lens signal. The discriminative statistic
   is **bow_edge_ratio** (barrel bows the PERIPHERY: ratio >> 1; real frames ~0.9).
   Read this audit ratio-first.

WHAT THE TAR ACTUALLY HOLDS (measured over 1,660 rows): seq members are stored at
NATIVE resolution -- 1024x768 (55%), 1024x576 (33%), plus a long tail -- NOT
pre-cropped to 518. CROP_FIX's "1024x768 native frame" is accurate. Two consequences:
  * the frame PERIPHERY, where barrel distortion lives, is present in the tar, so
    the fisheye detector needs no download; and
  * `center_crop_518` is NOT a no-op: 1024x768 -> shortest edge 518 -> 691x518 ->
    center 518 keeps only the middle ~75% horizontally (~56% for 16:9 1024x576).
So we measure BOTH, and the pair is the interesting part:
  full : bow over the whole native frame  = the fisheye DETECTOR.
  crop : bow over the center 518          = what DINOv3 actually saw = the
         EMBEDDING-LEVEL IMPACT (v1-report-comparable geometry).
A frame can be barrel-distorted (full reads bowed) yet have most of that distortion
cropped away before embedding -- which is a finding about impact, not about absence.

Stages:
  tar   : sample v1 seq rows from reachable tars; bow on BOTH the full native frame
          and the center 518. No network.
  orig  : ground-truth camera_type/make/model for the SAME sampled frames via the
          Graph API (manifest pano_id = `{img1_id}_{img2_id}`, both live image ids).
          This is the control the per-image edge-ratio needs: with a median of only
          ~9 usable lines per frame, a ratio-of-medians has a heavy tail under NO
          distortion, so a bare threshold cannot establish a fisheye subpopulation.

POLITENESS: the v2 campaign is hitting Mapillary now; `orig` is capped at --rps
(default 1.0) and is entirely optional.
CPU: capped at --workers (default 5) with cv2 pinned to 1 thread; ~6 cores total.
"""
import argparse
import glob
import io
import os
import sys
import tarfile
import time

import numpy as np
import pandas as pd

ROOT = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(ROOT, "graph_pipeline"))
QC_DIR = os.path.join(ROOT, "graph_pipeline", "outputs", "qc")
MANIFEST = os.path.join(ROOT, "graph_pipeline", "outputs", "manifest.parquet")
OUT_TAR = os.path.join(QC_DIR, "seq_bow_tar.parquet")
OUT_ORIG = os.path.join(QC_DIR, "seq_bow_orig.parquet")
SEED = 0


def log(m):
    print(f"[seq_bow] {m}", flush=True)


def _instrument():
    import cv2
    cv2.setNumThreads(1)
    sys.argv = ["x"]
    import qc_archetype_images as q
    return q


def index_drives():
    """{tar_basename: path} over mounted drives — FULL name (number-only keying
    collides dataset-unified-000004 with dataset-apple-recovery-000004)."""
    idx = {}
    for d in glob.glob("/media/jubooz/*/"):
        for t in glob.glob(os.path.join(d, "*.tar")):
            idx[os.path.basename(t)] = t
    return idx


def sample_rows(n_tars, per_tar, rng):
    """Tar-clustered sample of reachable v1 seq rows.

    Resolution is by the AUTHORITATIVE columns (embedding_file->tar, sample_key
    ->member stem, image_type->view) per reference_tar_pt_image_resolution.
    `image_id` is NEVER used as a key (corruption-shifted, source-collides).
    Tar-clustered because each ~1 GB tar costs a ~7 s header scan; we spread over
    many tars and report the tar-level variance so the clustering is auditable."""
    m = pd.read_parquet(MANIFEST, columns=["global_index", "source",
                                           "embedding_file", "sample_key",
                                           "image_type", "pano_id",
                                           "capture_date", "is_ugc"])
    s = m[(m.source == "mapillary_sequence") & m.sample_key.notna()].copy()
    s["tar"] = s.embedding_file.str.replace(".pt", ".tar", regex=False)
    drives = index_drives()
    s = s[s.tar.isin(drives.keys())]
    log(f"reachable seq rows: {len(s):,} over {s.tar.nunique():,} tars")
    tars = rng.choice(sorted(s.tar.unique()),
                      size=min(n_tars, s.tar.nunique()), replace=False)
    out = []
    for t in tars:
        g = s[s.tar == t]
        k = min(per_tar, len(g))
        out.append(g.iloc[rng.choice(len(g), size=k, replace=False)])
    sam = pd.concat(out, ignore_index=True)
    sam["path"] = sam.tar.map(drives)
    log(f"sampled {len(sam):,} rows from {len(tars)} tars")
    return sam


def stage_tar(a, rng):
    q = _instrument()
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    sam = sample_rows(a.tars, a.per_tar, rng)
    have = pd.read_parquet(OUT_TAR) if os.path.exists(OUT_TAR) else None
    done = set(have.global_index) if have is not None else set()
    sam = sam[~sam.global_index.isin(done)]
    log(f"{len(sam):,} new rows to measure ({len(done):,} cached)")

    rows = []
    for path, grp in sam.groupby("path"):
        t0 = time.time()
        try:
            tf = tarfile.open(path, "r")
            names = set(tf.getnames())
        except Exception as e:
            log(f"  tar open failed {os.path.basename(path)}: {str(e)[:80]}")
            continue
        jobs = []
        for _, r in grp.iterrows():
            member = f"{r.sample_key}.{r.image_type}.jpg"
            if member not in names:
                continue
            try:
                jobs.append((r, tf.extractfile(member).read()))
            except Exception:
                continue

        def work(j):
            r, b = j
            try:
                im = Image.open(io.BytesIO(b)).convert("RGB")
                w, h = im.size
                # FULL native frame — periphery included = the fisheye detector.
                full = q.bow_metrics(im)
                # center 518 — the exact pixels DINOv3 saw = embedding impact,
                # and geometry identical to the 2026-07-03 v1 report.
                crop = q.bow_metrics(q.center_crop_518(im))
                m = {f"full_{k}": v for k, v in full.items()}
                m.update({f"crop_{k}": v for k, v in crop.items()})
                # keep v1-report-comparable bare names on the crop measurement
                m.update(bow_p50=crop["bow_p50"], bow_p90=crop["bow_p90"],
                         bow_edge_ratio=crop["bow_edge_ratio"],
                         n_lines=crop["n_lines"])
                m.update(global_index=int(r.global_index), src_w=w, src_h=h,
                         pano_id=r.pano_id, capture_date=r.capture_date,
                         tar=os.path.basename(r.tar))
                return m
            except Exception as e:
                return {"global_index": int(r.global_index), "error": str(e)[:80]}

        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for m in ex.map(work, jobs):
                if "error" not in m:
                    rows.append(m)
        tf.close()
        log(f"  {os.path.basename(path)}: {len(jobs)} imgs in "
            f"{time.time() - t0:.0f}s (total {len(rows):,})")

    new = pd.DataFrame(rows)
    out = pd.concat([have, new], ignore_index=True) if have is not None and not new.empty else (new if have is None else have)
    if out is None or out.empty:
        log("nothing measured")
        return
    out.to_parquet(OUT_TAR + ".tmp", index=False)
    os.replace(OUT_TAR + ".tmp", OUT_TAR)
    log(f"{len(out):,} rows -> {OUT_TAR}")


def stage_orig(a, rng):
    """Ground-truth camera_type/make/model for the frames measured in `tar`.

    This is the control that turns the bow numbers into evidence: the per-image
    edge-ratio is a ratio of two small-sample medians (~9 lines/frame), so its
    heavy right tail is expected under NO distortion. Only a comparison of the
    ratio distribution across TRUE camera_type strata can establish (or refute) a
    hidden fisheye subpopulation. Uses the batch endpoint at <=--rps req/s."""
    import json
    import re
    import urllib.parse
    import urllib.request
    from PIL import Image
    q = _instrument()

    tok = os.environ.get("MAPILLARY_TOKEN")
    if not tok:
        envf = os.path.join(ROOT, ".env")
        if os.path.exists(envf):
            for line in open(envf):
                if line.startswith("MAPILLARY_TOKEN="):
                    tok = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not tok:
        src = os.path.join(ROOT, "scripts", "archive_ingestion", "mapillary_census.py")
        tok = re.search(r'MAPILLARY_TOKEN\s*=\s*"([^"]+)"',
                        open(src).read()).group(1)
    log("token resolved (value withheld)")

    base = pd.read_parquet(OUT_TAR)
    man = pd.read_parquet(MANIFEST, columns=["global_index", "image_type"])
    base = base.merge(man, on="global_index", how="left")
    k = min(a.n_orig, len(base))
    sub = base.iloc[rng.choice(len(base), size=k, replace=False)].copy()
    parts = sub.pano_id.str.split("_", n=1, expand=True)
    sub["image_id"] = np.where(sub.image_type.to_numpy() == "img1",
                               parts[0].to_numpy(), parts[1].to_numpy())

    have = pd.read_parquet(OUT_ORIG) if os.path.exists(OUT_ORIG) else None
    done = set(have.global_index) if have is not None else set()
    sub = sub[~sub.global_index.isin(done)]
    ids = sub.image_id.astype(str).tolist()
    log(f"orig: {len(ids):,} ids, batch {a.batch} @ <={a.rps} req/s")

    fields = "id,camera_type,make,model,width,height,captured_at"
    rows, gap, t_last = [], 1.0 / a.rps, 0.0
    for bi in range(0, len(ids), a.batch):
        chunk = ids[bi:bi + a.batch]
        dt = time.time() - t_last
        if dt < gap:
            time.sleep(gap - dt)
        t_last = time.time()
        u = "https://graph.mapillary.com/images?" + urllib.parse.urlencode(
            {"image_ids": ",".join(chunk), "fields": fields, "access_token": tok})
        try:
            with urllib.request.urlopen(u, timeout=30) as resp:
                rows.extend(json.load(resp).get("data", []))
        except Exception as e:
            log(f"  batch {bi // a.batch}: {str(e)[:70]}")
        if (bi // a.batch) % 10 == 0:
            log(f"  {bi + len(chunk):,}/{len(ids):,} · {len(rows):,} returned")
    new = pd.DataFrame(rows)
    if not new.empty:
        new["image_id"] = new["id"].astype(str)
        new = new.drop(columns=["id"]).merge(
            sub[["global_index", "image_id"]], on="image_id", how="left")
    if new.empty:
        log("orig: nothing fetched")
        return
    out = pd.concat([have, new], ignore_index=True) if have is not None else new
    out.to_parquet(OUT_ORIG + ".tmp", index=False)
    os.replace(OUT_ORIG + ".tmp", OUT_ORIG)
    log(f"{len(out):,} rows -> {OUT_ORIG}")


def stage_power(a, rng):
    """KNOWN-ANSWER power test: can the line-bow instrument detect a barrel on
    REAL Swiss street scenes (not a synthetic grid)?

    WHY THIS IS THE DECIDING EXPERIMENT. Ground truth says 4.99% of v1 seq frames
    carry fisheye camera metadata, yet the instrument ranks them BELOW perspective
    frames (AUC 0.478, p=0.71). Two rival explanations, opposite consequences:
      (a) INSTRUMENT BLIND  -> pixel evidence is worthless; gate on metadata.
      (b) PIXELS GENUINELY UNDISTORTED (e.g. GoPro in-camera linearization) ->
          the "already clean" claim survives for those frames.
    The selftest only proves detection on a synthetic line grid, where there is no
    scene content to swamp the signal. So: take REAL perspective frames, inject a
    barrel of known k1, and measure the detection AUC vs the un-warped originals.
    The k1 at which AUC crosses ~0.9 is the instrument's detection floor on real
    scenes; if even a strong barrel (k1=0.18, the selftest's) is undetectable, (a)
    holds and no pixel-level conclusion about fisheye is admissible."""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    from scipy.ndimage import map_coordinates
    q = _instrument()
    sam = sample_rows(a.tars, a.per_tar, rng)
    ks = [float(x) for x in a.k1s.split(",")]

    def barrel(im, k1):
        """Same forward model as q._selftest_distortion, applied to a real frame."""
        arr = np.asarray(im.convert("RGB"), np.float64)
        h, w = arr.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        cx, cy = (w - 1) / 2, (h - 1) / 2
        xn, yn = (xx - cx) / cx, (yy - cy) / cy
        r2 = xn ** 2 + yn ** 2
        xs, ys = cx + xn * (1 + k1 * r2) * cx, cy + yn * (1 + k1 * r2) * cy
        out = np.stack([map_coordinates(arr[..., c], [ys, xs], order=1,
                                        mode="nearest") for c in range(3)], -1)
        return Image.fromarray(out.astype(np.uint8))

    rows = []
    for path, grp in sam.groupby("path"):
        try:
            tf = tarfile.open(path, "r")
            names = set(tf.getnames())
        except Exception:
            continue
        jobs = []
        for _, r in grp.iterrows():
            m = f"{r.sample_key}.{r.image_type}.jpg"
            if m in names:
                try:
                    jobs.append((int(r.global_index), tf.extractfile(m).read()))
                except Exception:
                    pass

        def work(j):
            gid, b = j
            try:
                im = Image.open(io.BytesIO(b)).convert("RGB")
                o = []
                for k1 in ks:
                    w = im if k1 == 0 else barrel(im, k1)
                    full = q.bow_metrics(w)
                    crop = q.bow_metrics(q.center_crop_518(w))
                    o.append(dict(global_index=gid, k1=k1,
                                  full_edge_ratio=full["bow_edge_ratio"],
                                  full_bow_p90=full["bow_p90"],
                                  full_n_lines=full["n_lines"],
                                  crop_edge_ratio=crop["bow_edge_ratio"],
                                  crop_bow_p90=crop["bow_p90"]))
                return o
            except Exception:
                return []

        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for o in ex.map(work, jobs):
                rows.extend(o)
        tf.close()
        log(f"  {os.path.basename(path)}: {len(rows):,} measurements")
        if len({r['global_index'] for r in rows}) >= a.n_power:
            break

    d = pd.DataFrame(rows)
    p = os.path.join(QC_DIR, "seq_bow_power.parquet")
    d.to_parquet(p, index=False)
    log(f"{len(d):,} rows ({d.global_index.nunique()} frames x {len(ks)} k1) -> {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tar", "orig", "power"])
    ap.add_argument("--k1s", default="0,0.05,0.1,0.18,0.3")
    ap.add_argument("--n-power", type=int, default=300)
    ap.add_argument("--tars", type=int, default=120)
    ap.add_argument("--per-tar", type=int, default=14)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--n-orig", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--rps", type=float, default=1.0)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    {"tar": stage_tar, "orig": stage_orig, "power": stage_power}[a.stage](a, rng)
