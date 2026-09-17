#!/usr/bin/env python
"""s40c_masked_crops — the masked-crop caption store from the accepted stage-A masks (prereg §4 stage 6): tight bbox
+ 16-px pad, pixels outside the mask filled with the ImageNet mean, JPEG q95, under the s37c store contract
(sample.parquet, frames.parquet, images_manifest.parquet, extract_report.json, crop_check.json with 200 byte-exact
re-derivations), so `_run_targeted_captions.sh`, `s37c_region_crop_terms.py` and `s37d_name_precision.py` run on it
UNCHANGED with CAPTION_STORE pointed at `v2_data/caption_campaign/targeted/region_segments`.
Frames come from the fit-sample sidecars through the stream's decoder (the same pixels the seeds were derived from).
CPU. Usage: python s40c_masked_crops.py build
"""
from __future__ import annotations
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s40_native_seeds as S40   # noqa: E402
import s40b_sam3_masks as S40B   # noqa: E402

REPO = os.path.dirname(HERE)
STORE = "/media/jubooz/DISK_1/v2_caption_stores/region_segments"
LINK = os.path.join(REPO, "v2_data", "caption_campaign", "targeted", "region_segments")
MEAN = np.array([0.485, 0.456, 0.406]) * 255.0
PAD = 16


def log(m):
    print(f"[s40c {time.strftime('%H:%M:%S')}] {m}", flush=True)


def masked_crop(img_arr, mask):
    ys, xs = np.nonzero(mask)
    y0, y1 = max(ys.min() - PAD, 0), min(ys.max() + PAD + 1, mask.shape[0]); x0, x1 = max(xs.min() - PAD, 0), min(xs.max() + PAD + 1, mask.shape[1])
    crop = img_arr[y0:y1, x0:x1].astype(np.float32); m = mask[y0:y1, x0:x1]
    crop[~m] = MEAN
    return Image.fromarray(crop.astype(np.uint8))


def main():
    os.makedirs(os.path.join(STORE, "images"), exist_ok=True)
    if not os.path.islink(LINK):
        os.makedirs(os.path.dirname(LINK), exist_ok=True); os.symlink(STORE, LINK)
    sel = pd.read_parquet(os.path.join(S40.OUT, "stageA_selection.parquet")); masks = pd.read_parquet(os.path.join(S40B.MASK_ROOT, "masks_stageA", "masks.parquet"))
    frames = pd.read_parquet(os.path.join(S40.GATHER, "frames.parquet"), columns=["uid", "stem", "row", "source", "lv95_easting", "lv95_northing", "block5km"])
    man = pd.read_parquet(S40.X.MANIFEST if hasattr(S40.X, "MANIFEST") else os.path.join(HERE, "outputs_v2_7b", "manifest.parquet"), columns=["embedding_file", "row_index_in_file", "image_uid", "global_index"])
    man["stem"] = man.embedding_file.str.replace(r"\.pt$", "", regex=True); man = man.set_index(["stem", "row_index_in_file"])
    m = masks.merge(sel[["seed_id", "caption_draw", "is_control", "seq", "half"]], on="seed_id")
    m = m[m.accepted & m.caption_draw].copy()
    log(f"{len(m):,} accepted masks in the caption draw over {m.fit_idx.nunique():,} frames ({int(m.is_control.sum()):,} controls)")
    sidecars = {}; recs = []; t0 = time.time()
    for fi, g in m.groupby("fit_idx"):
        img = S40B._frame_image(int(fi), frames, sidecars); arr = np.asarray(img)
        fr = frames.iloc[int(fi)]; mi = man.loc[(fr.stem, int(fr.row))]
        for r in g.itertuples():
            rle = json.load(open(os.path.join(S40B.MASK_ROOT, "masks_stageA", r.mask_file))); mask = S40B.rle_decode(rle)
            cid = f"m{int(r.seed_id)}"; out = os.path.join(STORE, "images", f"{cid}.jpg")
            if not os.path.exists(out):
                masked_crop(arr, mask).save(out, "JPEG", quality=95)
            recs.append({"crop_id": cid, "image_uid": cid, "seed_id": int(r.seed_id), "fit_idx": int(fi), "atom": int(r.atom), "atoms": [int(r.atom)] if not r.is_control else [], "n_atoms": 0 if r.is_control else 1,
                         "member_atoms": list(r.member_atoms), "is_control": bool(r.is_control), "area_px": int(r.area_px), "iou_footprint": float(r.iou_footprint), "mask_file": r.mask_file,
                         "frame_uid": mi.image_uid, "global_index": int(mi.global_index), "source": fr.source, "lv95_easting": fr.lv95_easting, "lv95_northing": fr.lv95_northing, "block5km": fr.block5km,
                         "seq_key": int(r.seq), "seq_half": int(r.half), "campaign": "region_segments", "image_path": out, "extracted": True, "row": int(mi.global_index)})
        if len(recs) % 20000 < len(g):
            log(f"  {len(recs):,} crops, {(time.time() - t0) / 60:.1f} min")
    S = pd.DataFrame(recs); S.to_parquet(os.path.join(STORE, "sample.parquet"), index=False); S.to_parquet(os.path.join(STORE, "images_manifest.parquet"), index=False)
    S[["image_uid", "source", "campaign", "frame_uid", "is_control", "n_atoms"]].to_parquet(os.path.join(STORE, "frames.parquet"), index=False)
    # byte-exact re-derivation of 200 crops
    rng = np.random.default_rng(S40.SEED); pick = S.sample(min(200, len(S)), random_state=S40.SEED); exact = 0
    for r in pick.itertuples():
        img = S40B._frame_image(int(r.fit_idx), frames, sidecars); mask = S40B.rle_decode(json.load(open(os.path.join(S40B.MASK_ROOT, "masks_stageA", r.mask_file))))
        b = io.BytesIO(); masked_crop(np.asarray(img), mask).save(b, "JPEG", quality=95); exact += int(b.getvalue() == open(r.image_path, "rb").read())
    chk = {"n": int(len(pick)), "byte_exact": exact, "pass": exact == len(pick), "when": time.strftime("%F %H:%M")}
    json.dump(chk, open(os.path.join(STORE, "crop_check.json"), "w"), indent=2)
    json.dump({"sampled": int(len(S)), "on_disk": int(len(S)), "missing": 0, "geometry": {"fill": "ImageNet mean outside the mask", "pad_px": PAD}, "crop_check": chk, "masks_sha": hashlib.sha1(open(os.path.join(S40B.MASK_ROOT, "masks_stageA", "masks.parquet"), "rb").read()).hexdigest()[:12], "when": chk["when"]},
              open(os.path.join(STORE, "extract_report.json"), "w"), indent=2)
    # the frames' identity check is inherited from the square-crop store (same fit-sample frames): copy it if present
    src_id = os.path.join(REPO, "v2_data", "caption_campaign", "targeted", "region_crops", "identity_check.json")
    if os.path.exists(src_id):
        import shutil; shutil.copy2(src_id, os.path.join(STORE, "identity_check.json"))
    log(f"DONE: {len(S):,} masked crops; re-derivation {exact}/{len(pick)} byte-exact")
    return 0 if chk["pass"] else 4


if __name__ == "__main__":
    sys.exit(main())
