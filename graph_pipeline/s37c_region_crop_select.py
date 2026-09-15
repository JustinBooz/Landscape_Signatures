#!/usr/bin/env python
"""s37c_region_crop_select — SOURCE 3 of element naming (prereg `v2/region_crop_captions_prereg.md`, user 2026-09-15
"ok, build source 3"): captions on REGION CROPS. The prompt-free captioners describe small crops centred on the image
regions where an element atom fires, so the words belong to the element and not to the other 63 regions of the frame.

Stages (each skips when its artifact exists; CPU except the identity check, which the driver runs):
  select   target atoms = the reproducible core of the 40-epoch ViT-L region dictionary (consensus_mutual_best or
           seed_stable in `atoms.parquet`); per atom its top fit-sample regions by activation, at most SEQ_CAP per
           capture sequence (source | day | camera; the s44 key), N_CROP regions; atoms with < MIN_CROP regions after
           the cap are listed as underpowered and still captioned. CONTROL = N_CONTROL regions drawn uniformly at
           random from the fit sample (random frame x random cell): the crop-level reference vocabulary.
           Frames with is_zero_vector / is_low_norm are excluded. A region drawn for several atoms is captioned once.
           -> STORE/sample.parquet (one row per CROP), STORE/frames_full/sample.parquet (unique frames, the
              s30_extract_images schema), STORE/select_report.json
  crop     from the extracted full frames (STORE/frames_full/images, identity-checked by s30_identity_check): the
           patch stream's geometry (shorter side -> 518 bicubic, centre 518 x 518; `extract_vitl_patch_stream`), the
           8 x 8 lattice (64.75 px per region), crop = the 3 x 3 region window centred on the region, clipped at the
           square (194 x 194 px inside, smaller at the border), JPEG q95 -> STORE/images/<crop_id>.jpg;
           STORE/frames.parquet (image_uid = crop_id; what the caption lane reads), STORE/images_manifest.parquet,
           STORE/extract_report.json, STORE/crop_check.json (200 crops re-derived and compared pixel-exact).
Usage: python s37c_region_crop_select.py select | crop [--workers 8]
"""
from __future__ import annotations
import argparse
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s37_region_terms as S37                 # noqa: E402
import s37b_channel_b_validation as S37B       # noqa: E402  (sequence_halves — the capture-sequence key)

REPO = os.path.dirname(HERE)


def primary_cfg():
    """The dictionary config: S36_TAG when set, else the newest budget tag whose fit codes and atom table exist (conv,
    e80, e40, e20 in that order) — never the untagged 2-epoch fit (2026-09-15: an untagged call resolved to the
    2-epoch dictionary silently). s36's TAG is read at import, so the name is built here explicitly."""
    import s36_region_sae as S36
    tag = os.environ.get("S36_TAG", "")
    if not tag:
        for t in ("conv", "e80", "e40", "e20"):
            d = os.path.join(S37.SAE_OUT, f"lattice8_vitl_m32768_k64_s0_{t}")
            if os.path.exists(os.path.join(d, "fit_codes.npz")) and os.path.exists(os.path.join(d, "atoms.parquet")):
                tag = t; break
        if not tag:
            raise SystemExit("[s37] REFUSE: no tagged dictionary with fit_codes + atoms found and S36_TAG unset")
        os.environ["S36_TAG"] = tag
    S36.TAG = tag
    name = f"lattice8_vitl_m32768_k64_s0_{tag}"
    if not os.path.exists(os.path.join(S37.SAE_OUT, name, "fit_codes.npz")):
        raise SystemExit(f"[s37] REFUSE: dictionary {name} has no fit_codes.npz")
    return name
STORE = os.environ.get("CAPTION_STORE", os.path.join(REPO, "v2_data", "caption_campaign", "targeted", "region_crops"))
FULL = os.path.join(STORE, "frames_full")
CROP, L = 518, 8
CELL = CROP / L
N_CROP, SEQ_CAP, MIN_CROP, N_CONTROL, SEED = 100, 2, 30, 5000, 20260915
CAMPAIGN = "region_crops"


def log(m):
    print(f"[s37c {time.strftime('%H:%M:%S')}] {m}", flush=True)


# ----------------------------------------------------------------------------------------------------------------
def cmd_select(a):
    from scipy import sparse
    os.makedirs(FULL, exist_ok=True)
    out = os.path.join(STORE, "sample.parquet")
    if os.path.exists(out):
        log("select present — skip"); return 0
    cfg = os.path.join(S37.SAE_OUT, primary_cfg())
    atoms = pd.read_parquet(os.path.join(cfg, "atoms.parquet")).set_index("atom")
    core = atoms.index[atoms.consensus_mutual_best.fillna(False).astype(bool) | atoms.seed_stable.fillna(False).astype(bool)].to_numpy()
    frames = pd.read_parquet(os.path.join(S37.AXES_OUT, "gather", "frames.parquet"),
                             columns=["uid", "stem", "row", "source", "lv95_easting", "lv95_northing", "block5km"])
    man = pd.read_parquet(S37.MANIFEST, columns=["embedding_file", "row_index_in_file", "image_uid", "sample_key", "image_type",
                                                 "global_index", "is_zero_vector", "is_low_norm"])
    man["stem"] = man.embedding_file.str.replace(r"\.pt$", "", regex=True)
    man = man.set_index(["stem", "row_index_in_file"]).reindex(pd.MultiIndex.from_arrays([frames.stem, frames.row]))
    if man.image_uid.isna().mean() > 0.01:
        raise SystemExit(f"[s37c] REFUSE: manifest join failed ({man.image_uid.isna().mean():.1%} unmatched)")
    for c in ("image_uid", "sample_key", "embedding_file", "image_type", "global_index", "is_zero_vector", "is_low_norm"):
        frames[c] = man[c].to_numpy()
    seq, hbit, n_dated, n_seq = S37B.sequence_halves(frames)
    frames["seq_key"] = seq; frames["seq_half"] = hbit
    bad = frames.is_zero_vector.fillna(False).astype(bool) | frames.is_low_norm.fillna(False).astype(bool)
    log(f"core atoms {len(core):,}; fit frames {len(frames):,} ({n_seq:,} sequences, {int(bad.sum()):,} excluded zero/low-norm)")
    A = sparse.load_npz(os.path.join(cfg, "fit_codes.npz")).tocsc()
    rng = np.random.default_rng(SEED)
    chosen = {}                                   # region row -> dict(atoms=[...], acts=[...])
    per_atom = []
    for at in core:
        col = A.getcol(int(at)); rows, vals = col.indices, col.data
        o = np.argsort(-vals); rows, vals = rows[o], vals[o]
        fr = rows // S37.CELLS
        keep = ~bad.to_numpy()[fr]
        rows, vals, fr = rows[keep], vals[keep], fr[keep]
        cnt, take = {}, []
        for r, v, f in zip(rows, vals, fr):
            k = int(seq[f])
            if cnt.get(k, 0) >= SEQ_CAP:
                continue
            cnt[k] = cnt.get(k, 0) + 1; take.append((int(r), float(v)))
            if len(take) >= N_CROP:
                break
        for r, v in take:
            d = chosen.setdefault(r, {"atoms": [], "acts": []}); d["atoms"].append(int(at)); d["acts"].append(v)
        per_atom.append({"atom": int(at), "n_crops": len(take), "n_sequences": len(cnt), "underpowered": len(take) < MIN_CROP,
                         "n_regions_live": int(len(rows)), "seed_stable": bool(atoms.loc[at, "seed_stable"]),
                         "consensus": bool(atoms.loc[at, "consensus_mutual_best"]), "nuisance_suspect": bool(atoms.loc[at, "nuisance_suspect"]),
                         "layout": bool(atoms.loc[at, "layout"]) if "layout" in atoms.columns else False})
    ok_frames = np.flatnonzero(~bad.to_numpy())
    ctrl = rng.choice(ok_frames, N_CONTROL, replace=True) * S37.CELLS + rng.integers(0, S37.CELLS, N_CONTROL)
    ctrl = np.unique(ctrl)
    for r in ctrl:
        chosen.setdefault(int(r), {"atoms": [], "acts": []})
    recs = []
    for r, d in chosen.items():
        f = r // S37.CELLS; cell = r % S37.CELLS
        recs.append({"crop_id": f"r{r}", "region_row": r, "frame_row": int(f), "cell": int(cell), "cell_r": int(cell // L), "cell_c": int(cell % L),
                     "is_control": r in set(ctrl.tolist()) if False else bool(np.isin(r, ctrl)), "atoms": d["atoms"], "n_atoms": len(d["atoms"]),
                     "act_max": max(d["acts"]) if d["acts"] else 0.0})
    S = pd.DataFrame(recs)
    fcols = ["image_uid", "global_index", "sample_key", "embedding_file", "image_type", "source", "lv95_easting", "lv95_northing", "block5km", "seq_key", "seq_half"]
    S = S.join(frames[fcols].rename(columns={"image_uid": "frame_uid"}), on="frame_row")
    S["image_uid"] = S.crop_id; S["campaign"] = CAMPAIGN
    S.to_parquet(out, index=False)
    uf = frames.loc[np.unique(S.frame_row.to_numpy()), fcols].copy()
    uf["row"] = uf.global_index                     # the identity check compares against embeddings_normed[row] (7B)
    uf["campaign"] = CAMPAIGN
    uf.to_parquet(os.path.join(FULL, "sample.parquet"), index=False)
    pa = pd.DataFrame(per_atom); pa.to_parquet(os.path.join(STORE, "atoms_selected.parquet"), index=False)
    rep = {"n_core_atoms": int(len(core)), "n_atoms_underpowered": int(pa.underpowered.sum()), "crops_per_atom_median": float(pa.n_crops.median()),
           "n_crops": int(len(S)), "n_control": int(len(ctrl)), "n_atom_crops": int((~S.is_control).sum()), "n_unique_frames": int(len(uf)),
           "n_sequences_fit": n_seq, "n_dated_frames": n_dated, "params": {"N_CROP": N_CROP, "SEQ_CAP": SEQ_CAP, "MIN_CROP": MIN_CROP, "N_CONTROL": N_CONTROL},
           "config": os.path.basename(cfg), "when": time.strftime("%F %H:%M")}
    json.dump(rep, open(os.path.join(STORE, "select_report.json"), "w"), indent=2)
    log(f"select: {rep}")
    return 0


# ----------------------------------------------------------------------------------------------------------------
def square518(img):
    """The patch stream's geometry: shorter side -> 518 (bicubic), centre 518 x 518."""
    from PIL import Image
    w, h = img.size
    if (w, h) != (CROP, CROP):
        sc = CROP / min(w, h)
        img = img.resize((max(int(round(w * sc)), CROP), max(int(round(h * sc)), CROP)), Image.BICUBIC)
        w2, h2 = img.size
        dx, dy = (w2 - CROP) // 2, (h2 - CROP) // 2
        img = img.crop((dx, dy, dx + CROP, dy + CROP))
    return img


def crop_box(cell_r, cell_c):
    x0 = int(round(max(0.0, (cell_c - 1) * CELL))); x1 = int(round(min(CROP, (cell_c + 2) * CELL)))
    y0 = int(round(max(0.0, (cell_r - 1) * CELL))); y1 = int(round(min(CROP, (cell_r + 2) * CELL)))
    return x0, y0, x1, y1


def _crop_frame(args):
    frame_path, items, out_dir = args
    from PIL import Image
    try:
        img = square518(Image.open(frame_path).convert("RGB"))
    except Exception as e:
        return [(cid, False, f"decode: {e}") for cid, _, _ in items]
    res = []
    for cid, r, c in items:
        p = os.path.join(out_dir, f"{cid}.jpg")
        if not os.path.exists(p):
            img.crop(crop_box(r, c)).save(p, "JPEG", quality=95)
        res.append((cid, True, ""))
    return res


def cmd_crop(a):
    from multiprocessing import Pool
    from PIL import Image
    S = pd.read_parquet(os.path.join(STORE, "sample.parquet"))
    M = pd.read_parquet(os.path.join(FULL, "images_manifest.parquet"))
    M = M[M.extracted].set_index("image_uid")
    out_dir = os.path.join(STORE, "images"); os.makedirs(out_dir, exist_ok=True)
    jobs = {}
    for r in S.itertuples():
        if r.frame_uid in M.index:
            jobs.setdefault(M.loc[r.frame_uid, "image_path"], []).append((r.crop_id, int(r.cell_r), int(r.cell_c)))
    log(f"{len(S):,} crops over {len(jobs):,} extracted frames ({S.frame_uid.nunique() - len(jobs):,} frames missing)")
    ok, err, t0 = {}, [], time.time()
    with Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_crop_frame, [(p, items, out_dir) for p, items in jobs.items()], chunksize=64)):
            for cid, good, msg in res:
                ok[cid] = good
                if not good:
                    err.append((cid, msg))
            if (i + 1) % 20000 == 0:
                log(f"  {i + 1:,}/{len(jobs):,} frames, {(time.time() - t0) / 60:.1f} min")
    S["extracted"] = S.crop_id.map(ok).fillna(False).astype(bool)
    S["image_path"] = [os.path.join(out_dir, f"{c}.jpg") for c in S.crop_id]
    S["row"] = S.global_index
    S.to_parquet(os.path.join(STORE, "images_manifest.parquet"), index=False)
    S[S.extracted][["image_uid", "source", "campaign", "frame_uid", "is_control", "n_atoms"]].to_parquet(os.path.join(STORE, "frames.parquet"), index=False)
    # pixel-exact re-derivation check on 200 random crops (the identity of the FRAME is the frames_full identity check)
    rng = np.random.default_rng(SEED); pick = S[S.extracted].sample(min(200, int(S.extracted.sum())), random_state=SEED)
    exact = 0
    for r in pick.itertuples():
        img = square518(Image.open(M.loc[r.frame_uid, "image_path"]).convert("RGB")).crop(crop_box(int(r.cell_r), int(r.cell_c)))
        b = io.BytesIO(); img.save(b, "JPEG", quality=95)
        exact += int(b.getvalue() == open(r.image_path, "rb").read())
    chk = {"n": int(len(pick)), "byte_exact": exact, "pass": exact == len(pick), "when": time.strftime("%F %H:%M")}
    json.dump(chk, open(os.path.join(STORE, "crop_check.json"), "w"), indent=2)
    rep = {"sampled": int(len(S)), "on_disk": int(S.extracted.sum()), "missing": int((~S.extracted).sum()), "missing_examples": err[:10],
           "geometry": {"square": CROP, "lattice": L, "cell_px": CELL, "window_regions": 3}, "crop_check": chk, "when": chk["when"]}
    json.dump(rep, open(os.path.join(STORE, "extract_report.json"), "w"), indent=2)
    log(f"crop: {rep['on_disk']:,} on disk, {rep['missing']:,} missing; re-derivation {exact}/{len(pick)} byte-exact")
    return 0 if chk["pass"] else 4


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    p = sub.add_parser("crop"); p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    return {"select": cmd_select, "crop": cmd_crop}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
