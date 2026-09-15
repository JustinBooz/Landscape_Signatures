#!/usr/bin/env python
"""s47 — ONE PROFILE PER SURVIVING REGION (step 2 of the 2026-09-11 ruling): for every valid content region of the
F3 frame at the coarse rung (K = 12) and the working rung (K = 48):

  identity     cells, frames, capture sequences, source mix, elevation, majority canton / biogeoregion / variety zone,
               validity tests, cross-frame standing (best Jaccard in FD / RAW / composition / probe at any rung)
  axes         mean standardised position on all 35 shared axes; the extreme ones with their verbatim pole terms
  atoms        7B scene atoms enriched in the region (cell incidence vs a torus-shift null of the region's cell set,
               self-masked), each with its DINO.txt top terms (s42) and channel-A caption terms (s39) — annotations
  words        Fightin' Words of caption terms for the region's captioned frames vs all others (union caption set,
               per family, A8 consensus), torus null of the region's cell set, top terms + co-occurrence clusters
               (s43 machinery verbatim)
  geometry     variety field (participation ratio, TwoNN) of the region's 2-km sites vs national
  montage      16 exemplar frames closest to the region's mean axis position, distinct cells and drives, resolved
               through corpus_tars.open_tar (no names on the sheet)

No names: regions are numbered; every word is a measured term verbatim. Outputs `content_regions/profiles/F3/`.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "element_atlas"))
import s44_content_regions as S44  # noqa: E402

STEP = "s47"
FRAME = "F3"
RUNGS = [12, 48]
N_NULL_ATOMS = 200
N_NULL_WORDS = 100
TOP_ATOMS = 12
MIN_INCIDENCE = 0.01                    # an enriched atom must fire in >= 1 % of the region's frames (rare exclusive atoms are single drives)
TOP_TERMS = 40
N_MONTAGE = 16
MONTAGE_CANDIDATES = 3000
TILE, COLS, ROWS = 256, 4, 4


def log(m):
    print(f"[{STEP} {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def out_dir():
    d = os.path.join(S44.out_root(), "profiles", FRAME); os.makedirs(d, exist_ok=True); return d


# =============================================================================
# shared: torus shifts of a cell set on the lattice
# =============================================================================
def shift_cells(gx, gy, sel, rng, min_shift=10):
    """indices of cells covered by the region's cell set shifted on the torus of the lattice bbox."""
    x0, y0 = gx.min(), gy.min(); W = gx.max() - x0 + 1; H = gy.max() - y0 + 1
    key = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(gx, gy))}
    while True:
        dx, dy = int(rng.integers(0, W)), int(rng.integers(0, H))
        if max(min(dx, W - dx), min(dy, H - dy)) >= min_shift:
            break
    sx = x0 + (gx[sel] - x0 + dx) % W; sy = y0 + (gy[sel] - y0 + dy) % H
    hit = [key.get((int(x), int(y))) for x, y in zip(sx, sy)]
    return np.asarray([h for h in hit if h is not None], np.int64)


# =============================================================================
# main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="12,48")
    ap.add_argument("--frame", default="F3", choices=list(S44.FRAMES))
    ap.add_argument("--persistent", action="store_true", help="profile the persistent lineages (s49) of the frame instead of the valid regions at --rungs")
    ap.add_argument("--no-montage", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from interrogation import io as iio
    import s38_environment_axes as S38
    import s43_zone_concept_profiles as S43
    import s39d_regional_atom_montages as S39D
    from element_atlas.ea_common import cell_coords, cell_key
    rng = np.random.default_rng(a.seed)
    global FRAME
    FRAME = a.frame
    d = os.path.join(S44.out_root(), "profiles", FRAME + ("_persistent" if a.persistent else "")); os.makedirs(d, exist_ok=True)
    R = S44.out_root(); F3 = os.path.join(R, FRAME)
    cells = pd.read_parquet(os.path.join(F3, "cells.parquet"))
    regions = pd.read_parquet(os.path.join(F3, "regions.parquet"))
    z = np.load(os.path.join(F3, "fields.npz"))
    fpos = pd.Series(np.arange(len(z["7b_v2__cells"])), index=z["7b_v2__cells"]).reindex(cells.cell).to_numpy(np.int64)
    F = z["7b_v2__resid"][fpos]                                                  # cells x 35, standardised
    gx, gy = cells.gx.to_numpy(np.int64), cells.gy.to_numpy(np.int64)
    lay = pd.read_parquet(os.path.join(F3, "cell_layers.parquet")).set_index("cell").reindex(cells.cell)
    terms_ax = S44._pole_terms(FRAME)
    um = json.load(open(os.path.join(iio.out_dir("7b_v2"), "regional_atoms", "units", "units_meta.json")))
    cant = um["layers"]["canton"]["levels"]; bio = {1: "Jura", 2: "Mittelland", 3: "Northern Alps", 4: "Western Central Alps", 5: "Eastern Central Alps", 6: "Southern Alps"}
    rungs = [int(k) for k in a.rungs.split(",")]
    # ---- other frames for cross-frame standing ----
    others = {}
    for name in [f for f in ("F3", "FD", "RAW") if f != FRAME] + ["composition"]:
        p = os.path.join(R, name, "cells.parquet")
        if os.path.exists(p):
            c = pd.read_parquet(p).set_index("cell").reindex(cells.cell)
            others[name] = {int(k.split("k")[1]): c[k].fillna(-1).to_numpy(np.int32) for k in c.columns if k.startswith("region_k")}
    pb = os.path.join(R, "probe", "blocks.parquet")
    if os.path.exists(pb):
        b = pd.read_parquet(pb); key = pd.Series(np.arange(len(b)), index=b.bx * 100000 + b.by)
        bi = key.reindex((gx // 10) * 100000 + (gy // 10)).to_numpy()
        others["probe"] = {}
        for k in [c for c in b.columns if c.startswith("region_k")]:
            arr = -np.ones(len(gx), np.int32); ok = ~np.isnan(bi); arr[ok] = b[k].to_numpy()[bi[ok].astype(int)]
            others["probe"][int(k.split("k")[1])] = arr
    # ---- atoms: cell incidence field (regional-atoms lane) ----
    ra = os.path.join(iio.out_dir("7b_v2"), "regional_atoms")
    ra_cells = pd.read_parquet(os.path.join(ra, "cells.parquet")).cell.to_numpy()
    rpos = pd.Series(np.arange(len(ra_cells)), index=ra_cells).reindex(cells.cell).to_numpy(np.int64)
    el = pd.read_parquet(os.path.join(ra, "elements.parquet")); powered = np.flatnonzero(el.powered.to_numpy())
    inc_mm = np.load(os.path.join(ra, "fields", "field_incidence.npy"), mmap_mode="r")
    o = np.argsort(rpos); INC = np.asarray(inc_mm[rpos[o]][:, powered], np.float32)[np.argsort(o)]     # cells x powered atoms
    cell_n = cells.n.to_numpy(np.float64)
    corpus_inc = (INC * cell_n[:, None]).sum(0) / cell_n.sum()
    s42 = pd.read_parquet(os.path.join(iio.out_dir("7b_v2"), "interrogation", "dinotxt_atom_pass", "atom_terms.parquet"))
    s42 = s42[s42["rank"] <= 5].groupby("atom").term.apply(lambda s: " · ".join(map(str, s)))
    chA = pd.read_parquet(os.path.join(ra, "terms.parquet"), columns=["atom", "term", "z_consensus"]).sort_values("z_consensus", ascending=False)
    chA = chA.groupby("atom").term.apply(lambda s: " · ".join(map(str, s.head(4))))
    badge = pd.read_parquet(os.path.join(ra, "zone_specific_capture_check.parquet")) if os.path.exists(os.path.join(ra, "zone_specific_capture_check.parquet")) else None
    log(f"atoms: incidence field {INC.shape}; s42 annotations {len(s42):,}; channel A {len(chA):,}")
    # ---- words: union caption set (s43 machinery) ----
    weights = json.load(open(S43.CONCEPT_MARKER))["weights"]
    fdl = os.path.join(S43.MAIN, "targeted", "fd_lineages")
    if os.path.exists(os.path.join(fdl, "TARGETED_CAPTIONS_DONE.marker")):
        S43.EXTRA_STORES[:] = [fdl]; log("union caption set: + targeted/fd_lineages (Amendment 3 floor pass)")
    fda = os.path.join(S43.MAIN, "targeted", "fd_atoms")
    if os.path.exists(os.path.join(fda, "TARGETED_CAPTIONS_DONE.marker")):
        S43.EXTRA_STORES[:] = S43.EXTRA_STORES + [fda]; log("union caption set: + targeted/fd_atoms (lineage-atom caption pass)")
    frames, xy, families, P, captioned, terms, n_fr = S43.load_union()
    cgx, cgy = cell_coords(xy, 1000.0); ccell = cell_key(cgx, cgy)
    cpos = pd.Series(np.arange(len(cells)), index=cells.cell).reindex(ccell).to_numpy()
    cap_ok = ~np.isnan(cpos); cpos_i = np.where(cap_ok, cpos, -1).astype(np.int64)
    cap_list, _ = S38._capture_list(); is_cap = S38.capture_partition(terms, cap_list)
    log(f"words: {int(cap_ok.sum()):,}/{len(frames):,} captioned frames fall in profiled cells; {len(terms):,} terms; families {families}")
    # ---- geometry: variety field sites -> cells ----
    vs = pd.read_parquet(os.path.join(iio.out_dir("7b_v2"), "variety_field", "native4096", "variety_field_sites.parquet"))
    from scipy.spatial import cKDTree
    site_xy = vs[["e", "n"]].to_numpy(np.float64); cell_xy = np.stack([(gx + 0.5) * 1000.0, (gy + 0.5) * 1000.0], 1)
    dist, si = cKDTree(site_xy).query(cell_xy); si = np.where(dist <= 1500.0, si, -1)
    nat = {"variety_pr": float(vs.variety_pr.median()), "twonn": float(vs.twonn.median())}
    # ---- montage inputs ----
    fd = pd.read_parquet(os.path.join(F3, "frame_draw.parquet"))
    fd["ci"] = pd.Series(np.arange(len(cells)), index=cells.cell).reindex(fd.cell).to_numpy()
    fd = fd[fd.ci.notna()]; fd["ci"] = fd.ci.astype(int)
    A_ax, mu_ax, sd_ax = S44._load_axes(FRAME)
    src_all = iio.manifest_cols(["source"], "7b_v2").source.to_numpy()
    cache = os.path.join(d, "_tiles"); os.makedirs(cache, exist_ok=True)
    from PIL import Image, ImageDraw
    index_rows = []
    if a.persistent:
        lin = pd.read_parquet(os.path.join(R, "persistence", FRAME, "lineages.parquet"))
        todo = [(int(x.K_finest), int(x.region_finest), int(x.lineage), str(x.rungs)) for x in lin.itertuples()]
        log(f"persistent mode: {len(todo)} lineages of frame {FRAME}")
    else:
        todo = []
        for K in rungs:
            RK = regions[regions.K == K].set_index("region")
            todo += [(K, int(r), -1, str(K)) for r in sorted(RK.index[RK.valid])]
    for K, r, lineage_id, rungs_str in todo:
        lab = cells[f"region_k{K}"].to_numpy(np.int32)
        RK = regions[regions.K == K].set_index("region")
        if True:
            t0 = time.time()
            m = lab == r; sel = np.flatnonzero(m); rr = RK.loc[r]
            tag = f"lineage {lineage_id} (rungs {rungs_str}), represented at K{K} r{r}" if lineage_id >= 0 else f"K{K} · r{r}"
            L = [f"# Region {tag} (frame {FRAME}; valid at every test; s47 {time.strftime('%Y-%m-%d %H:%M')})", ""]
            # identity
            maj = lambda col: (lambda a: (int(np.bincount(a).argmax()), float(np.bincount(a).max() / len(a))) if len(a) else (-1, np.nan))(lay[col].to_numpy()[m][lay[col].to_numpy()[m] >= 0])
            mc, mcs = maj("canton"); mb, mbs = maj("biogeoregion"); mz, mzs = maj("zone_k48")
            fr_r = fd[fd.ci.isin(sel)]
            smix = pd.Series(src_all[fr_r.row.to_numpy()]).value_counts(normalize=True).round(3)
            L += ["## Identity", "",
                  f"- cells {int(m.sum()):,} · frames {int(rr.n_frames):,} (drawn {len(fr_r):,}) · capture sequences {int(rr.n_sequences) if pd.notna(rr.n_sequences) else '?'} · top sequence share {rr.top_sequence_share:.2f} · 5-km blocks {int(rr.n_eff_blocks5) if pd.notna(rr.n_eff_blocks5) else '?'}",
                  f"- elevation {np.nanmean(lay.elev.to_numpy()[m]):.0f} ± {np.nanstd(lay.elev.to_numpy()[m]):.0f} m · majority canton {cant[mc] if mc >= 0 else '?'} ({mcs:.2f}) · biogeoregion {bio.get(mb, '?')} ({mbs:.2f}) · variety zone {mz} ({mzs:.2f})",
                  f"- source mix: " + ", ".join(f"{k} {v:.2f}" for k, v in smix.items()),
                  f"- tests: boundary contrast {rr.bc:.2f} vs smooth-null q95 {rr.bc_null_q95:.2f} · halves {rr.jaccard_half_A:.2f} / {rr.jaccard_half_B:.2f} · " + " · ".join(f"{c.replace('jaccard_', '')} {rr[c]:.2f}" for c in rr.index if c.startswith("jaccard_") and c not in ("jaccard_half_A", "jaccard_half_B", "jaccard_raw_vs_resid")) + f" · raw-vs-residualised {rr.jaccard_raw_vs_resid:.2f}"]
            cross = {name: float(S44.best_jaccard_any_rung(np.where(m, 0, 1).astype(np.int32), tree)[0]) for name, tree in others.items()}
            L.append("- cross-frame standing (best Jaccard at any rung): " + ", ".join(f"{k} {v:.2f}" for k, v in cross.items()))
            # axes
            zmean = F[m].mean(0); order = np.argsort(-np.abs(zmean))
            L += ["", "## Axes (mean standardised position of the region's cells; verbatim pole terms of the environment-axes table)", "",
                  "| axis | z | pole terms (the side the region sits on) |", "|---|---|---|"]
            for k in order[:6]:
                L.append(f"| {k} | {zmean[k]:+.2f} | {terms_ax.get(int(k), ('', ''))[0 if zmean[k] > 0 else 1]} |")
            L.append(""); L.append("all 35: " + " ".join(f"{k}:{zmean[k]:+.1f}" for k in range(len(zmean))))
            # atoms
            w_in = cell_n[m]; inc_in = (INC[m] * w_in[:, None]).sum(0) / w_in.sum()
            null = np.empty((N_NULL_ATOMS, INC.shape[1]), np.float32)
            for s in range(N_NULL_ATOMS):
                sh = shift_cells(gx, gy, sel, rng); sh = sh[~m[sh]]
                if len(sh) < 5:
                    null[s] = corpus_inc; continue
                w = cell_n[sh]; null[s] = (INC[sh] * w[:, None]).sum(0) / w.sum()
            mu_n, sd_n = null.mean(0), np.maximum(null.std(0), 0.1 * corpus_inc + 1e-6)   # floor: a null that never sees the atom is not evidence
            zat = (inc_in - mu_n) / sd_n; lift = inc_in / np.maximum(corpus_inc, 1e-9)
            top = [i for i in np.argsort(-zat) if lift[i] >= 2.0 and inc_in[i] >= MIN_INCIDENCE][:TOP_ATOMS]
            L += ["", f"## Atoms (7B scene atoms enriched in the region; incidence vs {N_NULL_ATOMS} torus shifts of the region's cell set; lift ≥ 2, incidence ≥ {MIN_INCIDENCE:.0%} of the region's frames; annotations, not names)", "",
                  "| atom | lift | z | incidence in region | DINO.txt top-5 (s42) | caption channel A (s39) |", "|---|---|---|---|---|---|"]
            for i in top:
                at = int(powered[i])
                L.append(f"| a{at} | {lift[i]:.1f} | {zat[i]:.1f} | {inc_in[i]:.4f} | {s42.get(at, '')} | {chA.get(at, '')} |")
            # words
            in_mask = np.zeros(len(frames), bool); in_mask[cap_ok] = m[cpos_i[cap_ok]]
            n_in = int(in_mask.sum())
            L += ["", f"## Words (Fightin' Words of caption terms, {n_in:,} captioned frames in the region vs all other captioned frames; A8 consensus over {families}; null = {N_NULL_WORDS} torus shifts of the cell set)", ""]
            if n_in >= 30:
                Zf, Zc = S43.zone_scores(P, captioned, families, in_mask, weights)
                nullw = np.empty((N_NULL_WORDS, len(terms)), np.float32)
                for s in range(N_NULL_WORDS):
                    sh = shift_cells(gx, gy, sel, rng); mm = np.zeros(len(cells), bool); mm[sh] = True; mm &= ~m
                    nm = np.zeros(len(frames), bool); nm[cap_ok] = mm[cpos_i[cap_ok]]
                    _, nullw[s] = S43.zone_scores(P, captioned, families, nm, weights)
                q95 = np.quantile(nullw, 0.95, axis=0)
                ordw = np.argsort(-Zc)[:TOP_TERMS]
                L += ["| term | Z | null q95 | families ≥ 1.64 | capture |", "|---|---|---|---|---|"]
                for j in ordw:
                    L.append(f"| {terms[j]} | {Zc[j]:.1f} | {q95[j]:.1f} | {int((Zf[j] >= 1.64).sum())} | {'⚑' if is_cap[j] else ''} |")
                Pz = sum(P[f][in_mask] for f in families); Pz = (Pz > 0).astype(np.float32)
                X = Pz[:, ordw].T.tocsr(); inter = (X @ X.T).toarray(); cnt = np.asarray(X.sum(1)).ravel()
                union = cnt[:, None] + cnt[None, :] - inter; S_co = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
                lab_co, k_co, sil = S43.cluster_terms(S_co, rng)
                L += ["", f"Co-occurrence clusters of the top {TOP_TERMS} terms (k = {k_co}, silhouette {sil:.2f}):", ""]
                for c in range(int(lab_co.max()) + 1):
                    ws = [terms[ordw[i]] for i in np.flatnonzero(lab_co == c)]
                    L.append(f"- {' · '.join(ws)}")
            else:
                L.append(f"fewer than 30 captioned frames ({n_in}) — no word profile (the region is described by its axes and atoms only)")
            # geometry
            s_ok = si[m] >= 0
            if s_ok.sum() >= 3:
                v = vs.iloc[si[m][s_ok]]
                L += ["", "## Geometry (variety field of the region's 2-km sites vs national median)", "",
                      f"- participation ratio {v.variety_pr.median():.1f} (national {nat['variety_pr']:.1f}) · TwoNN {v.twonn.median():.1f} (national {nat['twonn']:.1f}) · road density {v.road_density.median():.2f} · sites {int(s_ok.sum())}"]
            # montage
            stem = f"L{lineage_id:02d}_K{K}_r{r}" if lineage_id >= 0 else f"K{K}_r{r}"
            mpath = os.path.join(d, f"{stem}.jpg")
            if not a.no_montage and len(fr_r) >= N_MONTAGE and not os.path.exists(mpath):
                cand = fr_r.sample(min(MONTAGE_CANDIDATES, len(fr_r)), random_state=a.seed)
                rows7 = cand.row.to_numpy(np.int64); o = np.argsort(rows7)
                X7 = S38.load_view("7b_v2", rows7[o]); Sax = ((X7 - mu_ax["7b_v2"]) @ A_ax["7b_v2"]) / sd_ax
                dist_ax = np.linalg.norm(Sax - zmean[None, :], axis=1); cand = cand.iloc[o].assign(dist=dist_ax).sort_values("dist")
                pick, seen_c, seen_s = [], set(), set()
                for t in cand.itertuples():
                    if t.ci in seen_c or t.seq in seen_s:
                        continue
                    pick.append(t); seen_c.add(t.ci); seen_s.add(t.seq)
                    if len(pick) >= N_MONTAGE:
                        break
                tiles = pd.DataFrame({"row": [t.row for t in pick], "dist": [t.dist for t in pick]})
                tiles = S39D.resolve(tiles); unresolved, _ = S39D.extract_images(tiles, cache)
                im = Image.new("RGB", (COLS * TILE, ROWS * TILE + 48), (20, 20, 20)); dr = ImageDraw.Draw(im)
                for k_, t in enumerate(tiles.itertuples()):
                    x, y = (k_ % COLS) * TILE, (k_ // COLS) * TILE
                    p = os.path.join(cache, f"{t.image_uid}.jpg")
                    if os.path.exists(p):
                        try:
                            tile = Image.open(p).convert("RGB"); tile.thumbnail((TILE, TILE)); im.paste(tile, (x + (TILE - tile.width) // 2, y + (TILE - tile.height) // 2))
                        except Exception:  # noqa: BLE001
                            dr.rectangle([x, y, x + TILE, y + TILE], outline=(120, 40, 40))
                    else:
                        dr.rectangle([x + 2, y + 2, x + TILE - 2, y + TILE - 2], outline=(90, 90, 90)); dr.text((x + 8, y + 8), "image not on disk", fill=(160, 160, 160))
                    dr.text((x + 4, y + TILE - 14), f"d {t.dist:.1f} · {t.source[:12]}", fill=(230, 230, 230))
                dr.text((8, ROWS * TILE + 8), f"{FRAME} region K{K} r{r} · 16 frames closest to the region's mean axis position, distinct cells and capture sequences · "
                        f"{int(m.sum()):,} cells · {int(rr.n_frames):,} frames · no name assigned", fill=(240, 240, 240))
                im.save(mpath, quality=88)
                L += ["", f"## Montage", "", f"`{os.path.basename(mpath)}` — 16 exemplar frames ({unresolved} unresolved)"]
            open(os.path.join(d, f"{stem}.md"), "w").write("\n".join(L) + "\n")
            index_rows.append({"lineage": lineage_id, "rungs": rungs_str, "stem": stem, "K": K, "region": r, "cells": int(m.sum()), "frames": int(rr.n_frames), "canton": cant[mc] if mc >= 0 else "?", "biogeoregion": bio.get(mb, "?"),
                               "elev": float(np.nanmean(lay.elev.to_numpy()[m])), "top_axes": "; ".join(f"{k}{zmean[k]:+.1f}" for k in order[:3]),
                               "top_atoms": ", ".join(f"a{int(powered[i])}" for i in top[:4]), "captioned_frames": n_in,
                               **{f"J_{k}": v for k, v in cross.items()}})
            log(f"K{K} r{r}: {int(m.sum()):,} cells, {n_in:,} captioned frames, {len(top)} enriched atoms ({time.time() - t0:.0f}s)")
    idx = pd.DataFrame(index_rows); idx.to_parquet(os.path.join(d, "index.parquet"), index=False)
    L = [f"# Region profiles — frame {FRAME} (s47, {time.strftime('%Y-%m-%d %H:%M')})", "",
         ("One file per persistent lineage (Amendment 2), represented at its finest admitted rung: identity, " if a.persistent else "One file per valid region at the coarse rung (K = 12) and the working rung (K = 48): identity, ") + "axes with verbatim pole terms, enriched atoms with their two-channel term annotations, "
         "caption-term profile with co-occurrence clusters, variety-field geometry, exemplar montage. Regions are numbered, never named.", "",
         "| K | region | cells | frames | canton | biogeoregion | elev | top axes | top atoms | captioned | " + " | ".join(f"J {k}" for k in others) + " |",
         "|" + "---|" * (10 + len(others))]
    for r in idx.itertuples():
        L.append(f"| {r.K} | [{r.stem}]({r.stem}.md) | {r.cells:,} | {r.frames:,} | {r.canton} | {r.biogeoregion} | {r.elev:.0f} | {r.top_axes} | {r.top_atoms} | {r.captioned_frames:,} | " +
                 " | ".join(f"{getattr(r, 'J_' + k):.2f}" for k in others) + " |")
    open(os.path.join(d, "README.md"), "w").write("\n".join(L) + "\n")
    log(f"profiles written: {len(idx)} regions -> {d}")


if __name__ == "__main__":
    main()
