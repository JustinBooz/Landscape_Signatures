#!/usr/bin/env python
"""
undistort_seq.py — apply lens undistortion to the mapillary_sequence corrected tars and RELEASE them
from the _hold_native staging dir into native/ for extraction. M1, gate-scoring.

Reads seq_lens_params.parquet (built by seq_lens_backfill.py: per mapillary image id -> lens_status,
focal_used, k1_used, k2_used). For each held tar, per image (img1 AND img2 are DIFFERENT mapillary
images with DIFFERENT intrinsics):
  estimated | imputed -> undistort with that image's own/borrowed [focal,k1,k2]; crop_version=3;
                         re-encode JPEG q95; recompute image_uid; lens_corrected=true.
  unestimated | (no lookup) -> IDENTITY: keep the source bytes byte-for-byte; crop_version stays 0;
                         image_uid unchanged; lens_corrected=false (badged, never labelled corrected).

Output tar keeps the SAME shard index (1:1 held->native). Crash-safe: write .tar.part, fsync, atomic
rename, then append to done_tars_undistort.txt LAST (a crash re-does the whole tar, never a partial).
Idempotent: a tar already in the done ledger is skipped.

crop_version=3 = "native camera frame, OpenSfM Disto24 lens distortion removed, no reprojection"
(distinct from 0=verbatim, 1=v1-distorted, 2=reprojected). Part of image_uid, so a corrected row can
never collide with its raw self.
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
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import undistort_lens as U
from reproject_fix import image_uid

REPO = "/home/jubooz/landscape_signatures"
SEQ = f"{REPO}/v2_data/corrected_crops/mapillary_sequence"
PARAMS = f"{SEQ}/seq_lens_params.parquet"
DONE = f"{SEQ}/done_tars_undistort.txt"
QC_DIR = f"{REPO}/graph_pipeline/outputs/qc/v2_visual"
PROVIDER = "mapillary_sequence"
VARIANT = "native"
JPEG_Q = 95


def load_done():
    return set(l.strip() for l in open(DONE)) if os.path.exists(DONE) else set()


def mark_done(name):
    with open(DONE, "a") as f:
        f.write(name + "\n")


def _undistort_one(jpg_bytes, rec):
    """rec: dict row from the params table for THIS image id (or None). Returns (out_bytes,
    corrected: bool, meta_extra). Identity keeps bytes verbatim (no second lossy generation)."""
    status = rec["lens_status"] if rec is not None else "unestimated"
    if status not in ("estimated", "imputed"):
        return jpg_bytes, False, {"lens_status": status, "output_scale": 1.0}
    focal = float(rec["focal_used"]); k1 = float(rec["k1_used"]); k2 = float(rec["k2_used"])
    if U.is_default_prior(k1, k2):                        # defensive: identity if coeffs are zero
        return jpg_bytes, False, {"lens_status": "unestimated", "output_scale": 1.0}
    im = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
    bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    out, meta = U.undistort_image(bgr, focal, k1, k2)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    ex = {"lens_status": status, "focal_used": focal, "k1_used": k1, "k2_used": k2,
          "output_scale": meta["output_scale"], "f_out": meta["f_out"],
          "fov_h_deg": meta["fov_h_deg"], "fov_v_deg": meta["fov_v_deg"],
          "imputed_from": rec.get("imputed_from")}
    return buf.tobytes(), True, ex


def process_tar(src_tar, params, qc_sink):
    name = os.path.basename(src_tar)
    out_path = f"{SEQ}/{VARIANT}/{name}"
    part = out_path + ".part"
    os.makedirs(f"{SEQ}/{VARIANT}", exist_ok=True)
    n_corr = n_ident = 0
    with tarfile.open(src_tar) as tin, open(part, "wb") as fout:
        tout = tarfile.open(fileobj=fout, mode="w")
        names = tin.getnames()
        keys = sorted(set(n[:-len(".meta.json")] for n in names if n.endswith(".meta.json")))
        for key in keys:
            meta = json.loads(tin.extractfile(key + ".meta.json").read())
            pid = meta["pano_id"]; sfx = meta.get("suffix", "seq")
            new = dict(meta)
            for tag in ("img1", "img2"):
                jb = tin.extractfile(f"{key}.{tag}.jpg").read()
                iid = str(meta.get(f"mapillary_image_id_{tag}", ""))
                rec = params.get(iid)
                ob, corrected, ex = _undistort_one(jb, rec)
                cv = 3 if corrected else 0
                ti = tarfile.TarInfo(f"{key}.{tag}.jpg"); ti.size = len(ob)
                tout.addfile(ti, io.BytesIO(ob))
                new[f"crop_version_{tag}"] = cv
                new[f"image_uid_{tag}"] = image_uid(PROVIDER, pid, sfx, tag, VARIANT, crop_version=cv)
                new[f"lens_corrected_{tag}"] = corrected
                new[f"out_sha1_{tag}"] = hashlib.sha1(ob).hexdigest()
                new[f"lens_status_{tag}"] = ex["lens_status"]
                for kk in ("focal_used", "k1_used", "k2_used", "output_scale", "f_out",
                           "fov_h_deg", "fov_v_deg", "imputed_from"):
                    if kk in ex:
                        new[f"{kk}_{tag}"] = ex[kk]
                if corrected:
                    n_corr += 1
                    if ex.get("k1_used", 0) and abs(ex["k1_used"]) > 0.15 and len(qc_sink) < 24:
                        qc_sink.append((ob, jb, iid[-10:], ex["k1_used"]))
                else:
                    n_ident += 1
            cv1, cv2v = new["crop_version_img1"], new["crop_version_img2"]
            new["crop_version"] = cv1 if cv1 == cv2v else -1        # -1 = read per-image
            new["reprojection"] = "lens_undistort_disto24"
            new["clean_native"] = False
            new["resolve"] = "native_lens_undistort"
            new["lens_model"] = "opensfm_disto24"
            new["lens_params_source"] = "mapillary_graph_api.camera_parameters"
            mb = json.dumps(new).encode()
            ti = tarfile.TarInfo(f"{key}.meta.json"); ti.size = len(mb)
            tout.addfile(ti, io.BytesIO(mb))
        tout.close()
        fout.flush(); os.fsync(fout.fileno())
    os.replace(part, out_path)
    dfd = os.open(f"{SEQ}/{VARIANT}", os.O_RDONLY); os.fsync(dfd); os.close(dfd)
    return n_corr, n_ident


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default=f"{SEQ}/_hold_native")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if not os.path.exists(PARAMS):
        raise SystemExit(f"REFUSED: {PARAMS} missing — run seq_lens_backfill.py first")
    pf = pd.read_parquet(PARAMS)
    params = {str(r.image_id): r._asdict() for r in pf.itertuples(index=False)}
    print(f"[undistort-seq] {len(params):,} resolved ids; "
          f"status {pf.lens_status.value_counts().to_dict()}")
    tars = sorted(glob.glob(f"{a.src_dir}/*.tar"))
    done = load_done()
    todo = [t for t in tars if os.path.basename(t) not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"[undistort-seq] {len(todo)}/{len(tars)} tars to correct")
    qc = []
    tot_c = tot_i = 0
    t0 = time.time()
    for i, t in enumerate(todo):
        nc, ni = process_tar(t, params, qc)
        mark_done(os.path.basename(t))
        tot_c += nc; tot_i += ni
        if (i + 1) % 5 == 0 or i + 1 == len(todo):
            el = time.time() - t0
            print(f"  {i+1}/{len(todo)} tars · {tot_c:,} corrected · {tot_i:,} identity · "
                  f"{el/60:.1f} min", flush=True)
    # eye-QC montage of severe corrections (before/after)
    if qc:
        C = 240
        sheet = Image.new("RGB", (2 * C + 20, len(qc) * (C + 18) + 30), (15, 15, 15))
        d = ImageDraw.Draw(sheet)
        d.text((8, 6), f"seq undistort QC — severe |k1|>0.15 — BEFORE (L) vs AFTER (R), n={len(qc)}",
               fill=(255, 255, 0))
        for r, (ob, jb, iid, k1) in enumerate(qc):
            b = Image.open(io.BytesIO(jb)).convert("RGB").resize((C, C), Image.LANCZOS)
            aimg = Image.open(io.BytesIO(ob)).convert("RGB").resize((C, C), Image.LANCZOS)
            sheet.paste(b, (8, 30 + r * (C + 18))); sheet.paste(aimg, (18 + C, 30 + r * (C + 18)))
            d.text((10, 30 + r * (C + 18) + 1), f"{iid} k1={k1:.3f}", fill=(255, 255, 255))
        os.makedirs(QC_DIR, exist_ok=True)
        p = f"{QC_DIR}/seq_undistort_qc.jpg"
        sheet.save(p, quality=92)
        print(f"[undistort-seq] QC montage: {p}")
    print(f"[undistort-seq] DONE — {tot_c:,} corrected + {tot_i:,} identity across {len(todo)} tars")


if __name__ == "__main__":
    main()
