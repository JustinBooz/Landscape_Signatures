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

# word-level rules over the extracted caption terms (the captioners describe the SUBJECT of a close-up far more often
# than the framing: "close-up" as a word occurs in 0.2 % of frames, "mushroom"/"insect"/"petal" in many more)
CLOSEUP_WORDS = {"close-up", "closeup", "macro"}                                   # framing words
CLOSEUP_SUBJECT_WORDS = {"mushroom", "mushrooms", "fungus", "fungi", "insect", "insects", "beetle", "butterfly", "moth", "spider", "petal", "petals", "caterpillar", "snail", "lichen"}
INTERIOR_WORDS = {"indoor", "indoors", "kitchen", "hallway", "bedroom", "living-room", "bathroom", "classroom"}   # STRICT: unambiguous building-interior words
INTERIOR_BROAD = {"interior", "room"}                                                                  # BROAD: bare 'interior' / 'room' (mostly vehicle, tunnel and covered contexts — an upper bound)
INTERIOR_EXCLUDE = {"vehicle", "car", "tunnel", "cockpit", "dashboard", "bus", "train", "tram", "cabin", "parking", "garage", "little", "less", "extra", "enough", "more", "no", "building", "facility", "arena", "stadium"}
# dropped after the first pass (2026-09-17 10:30): 'corridor' (natural / transit corridor = landscape), 'hall' (town hall = a facade),
# bare 'room' as quantity ("little room"), 'interior' / 'indoor' of parking garages, tunnels and vehicles (street-level captures)
def _flags(term_set):
    cu = subj = inter = False; strict = False
    for t in term_set:
        w = set(t.replace("’", "'").split())
        if w & CLOSEUP_WORDS: cu = True
        if w & CLOSEUP_SUBJECT_WORDS: subj = True
        if (w & INTERIOR_WORDS) and not (w & INTERIOR_EXCLUDE): inter = True; strict = True     # strict
        if (w & INTERIOR_BROAD) and not (w & INTERIOR_EXCLUDE): inter = True                    # broad (reported separately)
    return cu, subj, inter, strict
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
    flags = {}
    for u, t in zip(cap.image_uid, cap.terms):
        a, b, c, d_ = _flags(set(str(x) for x in t)); f = flags.setdefault(u, [False, False, False, False])
        f[0] |= a; f[1] |= b; f[2] |= c; f[3] |= d_
    fl = pd.DataFrame([(u, a, b, c, d_) for u, (a, b, c, d_) in flags.items()], columns=["image_uid", "closeup", "closeup_subject", "interior_broad", "interior"])
    fr = fl.merge(man, on="image_uid", how="inner")
    fr["ugc"] = fr.source.isin(UGC)
    log(f"captioned frames with a manifest row: {len(fr):,} ({int(fr.ugc.sum()):,} from {UGC}); close-up framing {fr.closeup.mean():.2%}, close-up subject {fr.closeup_subject.mean():.2%}, interior {fr.interior.mean():.2%} overall")
    by_src = fr.groupby("source").agg(n=("image_uid", "size"), closeup=("closeup", "mean"), closeup_subject=("closeup_subject", "mean"), interior=("interior", "mean"), interior_broad=("interior_broad", "mean")).sort_values("n", ascending=False)
    inl = fr[fr.lineage >= 0]
    by_lin = inl.groupby("lineage").agg(n_captioned=("image_uid", "size"), closeup=("closeup", "mean"), closeup_subject=("closeup_subject", "mean"), interior=("interior", "mean"), interior_broad=("interior_broad", "mean"), ugc_share=("ugc", "mean"))
    by_lin["closeup_subject_streetlevel_only"] = inl[~inl.ugc].groupby("lineage").closeup_subject.mean()
    by_lin["closeup_streetlevel_only"] = inl[~inl.ugc].groupby("lineage").closeup.mean()
    by_lin["interior_streetlevel_only"] = inl[~inl.ugc].groupby("lineage").interior.mean()
    # all-frame UGC share per lineage (not only captioned)
    allin = man[man.lineage >= 0]; by_lin["ugc_share_all_frames"] = allin.groupby("lineage").source.apply(lambda s: s.isin(UGC).mean())
    by_lin.reset_index().to_parquet(os.path.join(PROF, "ugc_share.parquet"), index=False)
    by_src.reset_index().to_parquet(os.path.join(PROF, "ugc_share_by_source.parquet"), index=False)
    lines = [f"# Close-ups and interiors in the lineage photographs (measured from captions; {time.strftime('%F %H:%M')})", "",
             f"Close-up framing = a caption term carries one of the words {sorted(CLOSEUP_WORDS)}; close-up subject = one of {sorted(CLOSEUP_SUBJECT_WORDS)}; "
             f"interior (strict) = one of {sorted(INTERIOR_WORDS)} not qualified by {sorted(INTERIOR_EXCLUDE)}; interior (broad, an upper bound) = bare {sorted(INTERIOR_BROAD)} not so qualified. Any caption family counts. "
             f"{len(fr):,} captioned frames with a location; rates are shares of captioned frames (the caption stores over-sample zone- and atom-selected frames, so read them as relative).", "",
             "## By source (corpus-wide, captioned frames)", "", "| source | captioned frames | close-up framing | close-up subject | interior (strict) | interior (broad) |", "|---|---|---|---|---|---|"]
    lines += [f"| {s} | {int(r.n):,} | {r.closeup:.1%} | {r.closeup_subject:.1%} | {r.interior:.2%} | {r.interior_broad:.1%} |" for s, r in by_src.iterrows()]
    lines += ["", "## By lineage", "", "| lineage | captioned | close-up framing | close-up subject | interior | close-up subject, street-level only | interior, street-level only | Flickr+Commons share (all frames) |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {int(L)} | {int(r.n_captioned):,} | {r.closeup:.1%} | {r.closeup_subject:.1%} | {r.interior:.1%} | {r.closeup_subject_streetlevel_only:.1%} | {r.interior_streetlevel_only:.1%} | {r.ugc_share_all_frames:.1%} |"
              for L, r in by_lin.sort_values("closeup_subject", ascending=False).iterrows()]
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
    picks = pd.concat([g.sample(min(16, len(g)), random_state=int(rng.integers(1 << 31))) for _, g in fu.groupby("lineage")])
    tiles = D.resolve(picks[["row", "lineage"]].rename(columns={"lineage": "zone"}).assign(atom=0))
    cache = os.path.join(PROF, "_streetlevel_tiles"); miss, status = D.extract_images(tiles, cache)
    for L, g in tiles.groupby("zone"):
        ims = [Image.open(os.path.join(cache, f"{u}.jpg")).convert("RGB").resize((320, 240)) for u in g.image_uid if os.path.exists(os.path.join(cache, f"{u}.jpg"))]
        if not ims: continue
        W = Image.new("RGB", (320 * 4, 240 * ((len(ims) + 3) // 4)), "white")
        for i, im in enumerate(ims): W.paste(im, ((i % 4) * 320, (i // 4) * 240))
        W.save(os.path.join(PROF, f"L{int(L):02d}_streetlevel.jpg"), quality=82)
    json.dump({"closeup_words": sorted(CLOSEUP_WORDS), "closeup_subject_words": sorted(CLOSEUP_SUBJECT_WORDS), "interior_words_strict": sorted(INTERIOR_WORDS), "interior_words_broad": sorted(INTERIOR_BROAD), "interior_exclude": sorted(INTERIOR_EXCLUDE), "street_sources": STREET, "n_captioned": int(len(fr)),
               "montage_frames": int(len(tiles)), "unresolved_tiles": int(miss), "when": time.strftime("%F %H:%M")}, open(os.path.join(PROF, "ugc_share_meta.json"), "w"), indent=2)
    log(f"DONE: {tiles.zone.nunique()} street-level montages ({miss} unresolved tiles); {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
