#!/usr/bin/env python
"""Close-up / interior share per content-region lineage, and street-level montages (user 2026-09-17: the lineage
montages surface close-ups of plants / animals / fungi and interior shots; "run all three measurements").

Measured from the existing captions (main stratified store, 55,971 frames × 4 families, plus the targeted stores) —
no new captioning, no prompts: a frame is a CLOSE-UP when any family's terms contain one of CLOSEUP_TERMS, an
INTERIOR when any family's terms contain one of INTERIOR_TERMS (both lists are verbatim caption terms, listed in
the report). Frames are placed in lineages by their LV95 cell (the adopted 41-lineage map).
Outputs (`outputs_v2_7b/content_regions/profiles/FD_persistent/`):
  ugc_share.parquet / ugc_share.md — per lineage: captioned frames, close-up share, interior share, share of frames
      from Flickr + Commons, and the same three shares per source corpus-wide;
  L{n}_streetlevel.jpg — 16 frames per lineage drawn (seeded) from the street-level sources only (google, apple,
      mapillary_*), extracted through the sanctioned resolver; the existing all-source montages are untouched.
CPU only.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

REPO = "/home/jubooz/landscape_signatures"
sys.path.insert(0, os.path.join(REPO, "graph_pipeline"))
from interrogation import io as iio  # noqa: E402
import s39d_regional_atom_montages as D  # noqa: E402

CLOSEUP_TERMS = ["close-up", "closeup", "close up", "macro", "close-up shot", "close-up view", "extreme close-up"]
INTERIOR_TERMS = ["indoor", "indoors", "interior", "inside", "room", "ceiling", "living room", "kitchen", "hallway", "indoor setting", "interior space"]
UGC = ("flickr", "commons")
STREET = ("google", "apple", "mapillary_expansion", "mapillary_sequence", "mapillary_pano", "mapillary_pano_ch")
O7 = iio.out_dir("7b_v2")
PROF = os.path.join(O7, "content_regions", "profiles", "FD_persistent")
CACHES = [os.path.join(REPO, "v2_data", "caption_campaign", "caption_terms_cache.parquet")] + \
         [os.path.join(REPO, "v2_data", "caption_campaign", "targeted", s, "caption_terms_cache.parquet") for s in ("regional_atoms", "fd_lineages", "fd_atoms")]


def log(m):
    print(f"[ugc-share {time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    t0 = time.time()
    lin = pd.read_parquet(os.path.join(O7, "content_regions", "persistence", "FD", "cells_persistent.parquet"))
    cell_lin = {(int(gx), int(gy)): int(L) for gx, gy, L in zip(lin.gx, lin.gy, lin.lineage)}
    man = iio.manifest_cols(["image_uid", "source", "lv95_easting", "lv95_northing"], "7b_v2")
    gx = np.floor(man.lv95_easting.to_numpy() / 1000).astype(np.int64); gy = np.floor(man.lv95_northing.to_numpy() / 1000).astype(np.int64)
    man = man.assign(lineage=[cell_lin.get((int(a), int(b)), -1) for a, b in zip(gx, gy)])
    log(f"manifest {len(man):,} frames; {int((man.lineage >= 0).sum()):,} inside an adopted lineage")
    # captions: any-family term presence per frame
    parts = []
    for c in CACHES:
        if os.path.exists(c):
            d = pd.read_parquet(c, columns=["image_uid", "model", "terms"]); d["store"] = os.path.basename(os.path.dirname(c)); parts.append(d)
    cap = pd.concat(parts, ignore_index=True)
    cu = set(CLOSEUP_TERMS); iu = set(INTERIOR_TERMS)
    flags = {}
    for u, t in zip(cap.image_uid, cap.terms):
        s = set(str(x) for x in t); f = flags.setdefault(u, [False, False])
        if s & cu: f[0] = True
        if s & iu: f[1] = True
    fl = pd.DataFrame([(u, a, b) for u, (a, b) in flags.items()], columns=["image_uid", "closeup", "interior"])
    fr = fl.merge(man, on="image_uid", how="inner")
    fr["ugc"] = fr.source.isin(UGC)
    log(f"captioned frames with a manifest row: {len(fr):,} ({int(fr.ugc.sum()):,} from {UGC}); close-up {fr.closeup.mean():.2%}, interior {fr.interior.mean():.2%} overall")
    by_src = fr.groupby("source").agg(n=("image_uid", "size"), closeup=("closeup", "mean"), interior=("interior", "mean")).sort_values("n", ascending=False)
    inl = fr[fr.lineage >= 0]
    by_lin = inl.groupby("lineage").agg(n_captioned=("image_uid", "size"), closeup=("closeup", "mean"), interior=("interior", "mean"), ugc_share=("ugc", "mean"))
    by_lin["closeup_streetlevel_only"] = inl[~inl.ugc].groupby("lineage").closeup.mean()
    by_lin["interior_streetlevel_only"] = inl[~inl.ugc].groupby("lineage").interior.mean()
    # all-frame UGC share per lineage (not only captioned)
    allin = man[man.lineage >= 0]; by_lin["ugc_share_all_frames"] = allin.groupby("lineage").source.apply(lambda s: s.isin(UGC).mean())
    by_lin.reset_index().to_parquet(os.path.join(PROF, "ugc_share.parquet"), index=False)
    by_src.reset_index().to_parquet(os.path.join(PROF, "ugc_share_by_source.parquet"), index=False)
    lines = [f"# Close-ups and interiors in the lineage photographs (measured from captions; {time.strftime('%F %H:%M')})", "",
             f"Close-up = any caption family uses one of: {', '.join(CLOSEUP_TERMS)}. Interior = any family uses one of: {', '.join(INTERIOR_TERMS)}. "
             f"{len(fr):,} captioned frames with a location; rates are shares of captioned frames (the caption stores over-sample zone- and atom-selected frames, so read them as relative).", "",
             "## By source (corpus-wide, captioned frames)", "", "| source | captioned frames | close-up | interior |", "|---|---|---|---|"]
    lines += [f"| {s} | {int(r.n):,} | {r.closeup:.1%} | {r.interior:.1%} |" for s, r in by_src.iterrows()]
    lines += ["", "## By lineage", "", "| lineage | captioned | close-up | interior | close-up, street-level sources only | interior, street-level only | Flickr+Commons share (all frames) |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {int(L)} | {int(r.n_captioned):,} | {r.closeup:.1%} | {r.interior:.1%} | {r.closeup_streetlevel_only:.1%} | {r.interior_streetlevel_only:.1%} | {r.ugc_share_all_frames:.1%} |"
              for L, r in by_lin.sort_values("closeup", ascending=False).iterrows()]
    open(os.path.join(PROF, "ugc_share.md"), "w").write("\n".join(lines) + "\n")
    log(f"shares written ({(time.time() - t0) / 60:.1f} min); montages next")
    # --- street-level montages: 16 frames per lineage from the street-level sources
    fu = pd.read_parquet(os.path.join(O7, "regional_atoms", "units", "frame_units.parquet"), columns=["row", "cell"])
    lin_by_cell = lin.set_index("cell").lineage
    fu["lineage"] = lin_by_cell.reindex(fu.cell).to_numpy()
    fu = fu[fu.lineage.notna()]; fu["lineage"] = fu.lineage.astype(int)
    src_all = iio.manifest_cols(["source"], "7b_v2").source.to_numpy()
    fu = fu[np.isin(src_all[fu.row.to_numpy()], STREET)]
    rng = np.random.default_rng(20260917)
    picks = fu.groupby("lineage", group_keys=False).apply(lambda g: g.sample(min(16, len(g)), random_state=int(rng.integers(1 << 31))))
    tiles = D.resolve(picks[["row", "lineage"]].rename(columns={"lineage": "zone"}).assign(atom=0))
    cache = os.path.join(PROF, "_streetlevel_tiles"); miss, status = D.extract_images(tiles, cache)
    for L, g in tiles.groupby("zone"):
        ims = [Image.open(os.path.join(cache, f"{u}.jpg")).convert("RGB").resize((320, 240)) for u in g.image_uid if os.path.exists(os.path.join(cache, f"{u}.jpg"))]
        if not ims: continue
        W = Image.new("RGB", (320 * 4, 240 * ((len(ims) + 3) // 4)), "white")
        for i, im in enumerate(ims): W.paste(im, ((i % 4) * 320, (i // 4) * 240))
        W.save(os.path.join(PROF, f"L{int(L):02d}_streetlevel.jpg"), quality=82)
    json.dump({"closeup_terms": CLOSEUP_TERMS, "interior_terms": INTERIOR_TERMS, "street_sources": STREET, "n_captioned": int(len(fr)),
               "montage_frames": int(len(tiles)), "unresolved_tiles": int(miss), "when": time.strftime("%F %H:%M")}, open(os.path.join(PROF, "ugc_share_meta.json"), "w"), indent=2)
    log(f"DONE: {tiles.zone.nunique()} street-level montages ({miss} unresolved tiles); {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
