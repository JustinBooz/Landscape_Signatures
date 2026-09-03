#!/usr/bin/env python
"""
undistort_expansion.py — apply OpenSfM Disto24 lens undistortion to the mapillary_expansion tars
(single-frame; M3). Mirrors undistort_seq but for one .img.jpg per sample.

The expansion is camera_type='perspective' frames (the fisheye gate already excluded spherical/null).
Correct the WHOLE perspective pool uniformly (not only action-cams): the earlier verified analysis
showed correcting only action-cams makes output geometry correlate with camera type -> which
correlates with off-road-ness -> a confound routed into the finding. ~66% of estimated perspective
frames carry visible barrel.

PARAMS SOURCE per frame:
  1. meta['camera_parameters'] if present (frames scraped AFTER the FIELDS patch carry it free), OR
  2. the backfill parquet (exp_lens_params.parquet) keyed by image_id (pre-patch frames).
Classify via undistort_lens; estimated|imputed -> undistort (crop_version=3, re-encode q95, recompute
image_uid); unestimated|excluded -> identity (verbatim bytes, crop_version stays 0).

Crash-safe (.tar.part -> fsync -> atomic rename -> done ledger LAST), idempotent (done ledger),
resumable. Reads tars from native/, writes corrected tars to native_corrected/ (a NEW dir so the
raw and corrected never mix and the extractor only ever sees corrected once wired).
"""
import argparse
import glob
import hashlib
import io
import json
import os
import sys
import tarfile
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import undistort_lens as U
from reproject_fix import image_uid

REPO = "/home/jubooz/landscape_signatures"
EXP = f"{REPO}/v2_data/expansion_crops/mapillary_expansion"
# Paths are env-overridable (2026-08-05). The originals were consumed by the D14 deletion and the
# frames re-downloaded to a DIFFERENT volume, so the defaults below now point at an EMPTY dir —
# and, worse, DONE already lists all 1,331 tars, so an unmodified run finds "0 tars to correct"
# and exits 0 having done NOTHING. Always set EXP_SRC/EXP_DST/EXP_DONE explicitly for a re-run.
SRC = os.environ.get("EXP_SRC", f"{EXP}/native")
DST = os.environ.get("EXP_DST", f"{EXP}/native_corrected")
PARAMS = os.environ.get("EXP_PARAMS", f"{EXP}/exp_lens_params.parquet")  # backfill for pre-FIELDS frames
DONE = os.environ.get("EXP_DONE", f"{EXP}/done_tars_undistort.txt")
PROVIDER = "mapillary_expansion"
SUFFIX = "expansion"
IMAGE_TYPE = "img"
VARIANT = "native"
JPEG_Q = 95


def load_done():
    return set(l.strip() for l in open(DONE)) if os.path.exists(DONE) else set()


def _params_for(meta, backfill):
    """Return (camera_type, [focal,k1,k2]|None) for one frame, preferring the frame's own meta."""
    cp = meta.get("camera_parameters")
    if cp and len(cp) == 3 and cp[0] is not None:
        return meta.get("camera_type"), [float(cp[0]), float(cp[1]), float(cp[2])]
    rec = backfill.get(str(meta.get("image_id", "")))
    if rec is not None and rec.get("focal") is not None:
        return meta.get("camera_type"), [float(rec["focal"]), float(rec["k1"]), float(rec["k2"])]
    return meta.get("camera_type"), None


def process_tar(src_tar, backfill):
    name = os.path.basename(src_tar)
    out_path = f"{DST}/{name}"
    part = out_path + ".part"
    os.makedirs(DST, exist_ok=True)
    n_corr = n_ident = 0
    with tarfile.open(src_tar) as tin, open(part, "wb") as fout:
        tout = tarfile.open(fileobj=fout, mode="w")
        keys = sorted(n[:-len(".meta.json")] for n in tin.getnames() if n.endswith(".meta.json"))
        for key in keys:
            meta = json.loads(tin.extractfile(key + ".meta.json").read())
            jb = tin.extractfile(f"{key}.{IMAGE_TYPE}.jpg").read()
            ct, params = _params_for(meta, backfill)
            st, focal, k1, k2 = U.classify_lens(ct, params)
            new = dict(meta)
            if st in ("estimated",) and not U.is_default_prior(k1, k2):
                im = Image.open(io.BytesIO(jb)).convert("RGB")
                bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
                out, m = U.undistort_image(bgr, focal, k1, k2)
                ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
                if not ok:
                    raise RuntimeError(f"imencode failed for {key}")
                ob = buf.tobytes(); cv = 3; corrected = True
                new.update(lens_status=st, lens_focal=focal, lens_k1=k1, lens_k2=k2,
                           output_scale=m["output_scale"], f_out=m["f_out"],
                           fov_h_deg=m["fov_h_deg"], fov_v_deg=m["fov_v_deg"])
            else:
                ob = jb; cv = 0; corrected = False           # unestimated/default/excluded -> identity
                new["lens_status"] = st
            ti = tarfile.TarInfo(f"{key}.{IMAGE_TYPE}.jpg"); ti.size = len(ob)
            tout.addfile(ti, io.BytesIO(ob))
            new["crop_version"] = cv
            new["image_uid"] = image_uid(PROVIDER, str(meta["pano_id"]), SUFFIX, IMAGE_TYPE, VARIANT,
                                         crop_version=cv)
            new["lens_corrected"] = corrected
            new["out_sha1"] = hashlib.sha1(ob).hexdigest()
            new["reprojection"] = "lens_undistort_disto24" if corrected else "none"
            new["clean_native"] = not corrected
            new["lens_model"] = "opensfm_disto24"
            mb = json.dumps(new).encode()
            ti = tarfile.TarInfo(f"{key}.meta.json"); ti.size = len(mb)
            tout.addfile(ti, io.BytesIO(mb))
            n_corr += corrected; n_ident += (not corrected)
        tout.close()
        fout.flush(); os.fsync(fout.fileno())
    os.replace(part, out_path)
    dfd = os.open(DST, os.O_RDONLY); os.fsync(dfd); os.close(dfd)
    # DELETE the raw source tar now that the corrected copy is durable. The expansion is ~6.6M frames
    # (~614 GB); keeping native/ AND native_corrected/ would be a full second copy that does not fit
    # (2026-07-16 disk). The corrected tar is the canonical version; peak extra space is ~1 tar, not
    # a duplicated corpus. Safe because os.replace + fsync above made native_corrected/<name> durable.
    if os.environ.get("KEEP_RAW") != "1":
        try:
            os.remove(src_tar)
        except OSError:
            pass
    return n_corr, n_ident


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    backfill = {}
    if os.path.exists(PARAMS):
        pf = pd.read_parquet(PARAMS)
        backfill = {str(r.image_id): r._asdict() for r in pf.itertuples(index=False)}
        print(f"[undistort-exp] {len(backfill):,} backfilled params loaded")
    tars = sorted(glob.glob(f"{SRC}/*.tar"))
    done = load_done()
    todo = [t for t in tars if os.path.basename(t) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"[undistort-exp] {len(todo)}/{len(tars)} tars to correct")
    tc = ti = 0
    t0 = time.time()
    for i, t in enumerate(todo):
        nc, ni = process_tar(t, backfill)
        with open(DONE, "a") as f:
            f.write(os.path.basename(t) + "\n")
        tc += nc; ti += ni
        if (i + 1) % 20 == 0 or i + 1 == len(todo):
            el = time.time() - t0
            print(f"  {i+1}/{len(todo)} tars · {tc:,} corrected · {ti:,} identity · {el/60:.1f} min",
                  flush=True)
    print(f"[undistort-exp] DONE — {tc:,} corrected + {ti:,} identity across {len(todo)} tars")


if __name__ == "__main__":
    main()
