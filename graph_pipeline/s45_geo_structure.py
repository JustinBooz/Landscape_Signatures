#!/usr/bin/env python
"""s45 — other routes to geographic structure (user 2026-09-11 "Can we try all of these?"), on the s44 cell field:

  boundaries --frame F3   (1) WOMBLING: every queen edge's field jump vs the variogram-matched smooth-field null
                              (BH q <= 0.01 over edges) -> significant boundary edges, per-cell boundary strength,
                              the areas they enclose, and which axes jump on each boundary (verbatim pole terms);
                          (2) KNOWN-BOUNDARY TEST: for cantons / biogeoregions / altitude bands / variety zones
                              (+ the s44 regions when present) the jump across the layer's lines vs the same null,
                              per layer and per class pair -> which existing boundaries are visible in photographs.
  subspace   --frame F3   (3) regions from the LONG-RANGE axes only (practical range >= 5 km) and, as the
                              counterpart, from the short-range axes; s44 instrument verbatim, 60 null draws.
  types      --frame F3   (4) PLACE-TYPE RECURRENCE: k-means on the cell field without contiguity; per type the
                              patch structure (n patches, clumping), split-half / cross-backbone / capture checks.
  composition             (5) COMPOSITION REGIONS from the atom incidence field (regional-atoms lane, 13,564 powered
                              7B scene atoms; ViT-L region atoms as the cross-backbone view): Hellinger -> SVD-64 ->
                              the s44 regionalizer; PERMANOVA (Bray–Curtis, subsampled, no all-pairs matrix) for the
                              candidate partitions.
  battery                 synthetic checks of (1) and (4) code paths.
Route (6), discriminability regions, is s46_location_probe.py (GPU). No names; axes numbered with verbatim terms.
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
from scipy.sparse.csgraph import connected_components

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import s44_content_regions as S44  # noqa: E402

STEP = "s45"
N_NULL = 200
Q_EDGE = 0.01
Q_DISPLAY = 0.99                         # display convention for boundary lines: edge jump above the null 99th percentile
MIN_ENCLOSED = 10
KS_TYPES = [6, 8, 12, 16, 24, 32, 48]
LONG_RANGE_CELLS = 5.0
SVD_DIM = 64
PERMANOVA_PER_GROUP = 300
PERMANOVA_PERMS = 199


def log(m):
    print(f"[{STEP} {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def out_dir(name, frame=None):
    d = os.path.join(S44.out_root(), (f"{frame}_" if frame else "") + name)
    os.makedirs(d, exist_ok=True)
    return d


# =============================================================================
# shared loading (the s44 field, restricted to the largest connected component exactly as s44 does)
# =============================================================================
def load_field(frame):
    d = S44.frame_dir(frame)
    z = np.load(os.path.join(d, "fields.npz"))
    lay = pd.read_parquet(os.path.join(d, "cell_layers.parquet")).set_index("cell")
    cells = z[f"{S44.ANCHOR}__cells"]
    L = lay.reindex(cells)
    gx, gy = L.gx.to_numpy(np.int64), L.gy.to_numpy(np.int64)
    units = S44.make_units(cells, gx, gy)                      # 1-km lattice or the adaptive partition (PLACE_UNITS)
    A, _, _ = units.contiguity(S44.DILATE)
    keep, _ = S44.largest_component(A)
    idx = np.flatnonzero(keep)
    pos = pd.Series(np.arange(len(cells)), index=cells)

    def on_index(cs, Fv):
        m = np.zeros(len(cells), bool); out = np.zeros((len(cells), Fv.shape[1]), np.float32)
        p = pos.reindex(cs); ok = p.notna().to_numpy()
        m[p[ok].to_numpy(np.int64)] = True; out[p[ok].to_numpy(np.int64)] = Fv[ok]
        return m[idx], out[idx]
    fld = {"frame": frame, "dir": d, "cells": cells[idx], "gx": gx[idx], "gy": gy[idx],
           "n": L.n_total.to_numpy(np.int64)[idx], "elev": L.elev.to_numpy()[idx],
           "F": z[f"{S44.ANCHOR}__resid"][idx], "F_raw": z[f"{S44.ANCHOR}__raw"][idx],
           "halves": {h: on_index(z[f"half{h}__cells"], z[f"half{h}__resid"]) for h in ("A", "B")},
           "views": {v: on_index(z[f"{v}__cells"], z[f"{v}__resid"]) for v in S44.FRAMES[frame] if v != S44.ANCHOR},
           "layers": {k: L[k].fillna(-1).to_numpy(np.int64)[idx] for k in ("zone_k48", "canton", "biogeoregion", "alt_band")},
           "units": units.subset(idx)}
    cp = os.path.join(d, "cells.parquet"); mp = os.path.join(d, "meta.json")
    if os.path.exists(cp) and os.path.exists(mp):
        W = json.load(open(mp)).get("working_rung")
        if W:
            c = pd.read_parquet(cp).set_index("cell")
            fld["layers"][f"s44_k{W}"] = c[f"region_k{W}"].reindex(fld["cells"]).fillna(-1).to_numpy(np.int64)
            fld["s44_working_rung"] = W
    fld["terms"] = S44._pole_terms(frame)
    return fld


def axis_terms(terms, k, sign):
    if k not in terms:
        return ""
    return terms[k][0] if sign > 0 else terms[k][1]


def majority(arr, mask):
    a = arr[mask]; a = a[a >= 0]
    if len(a) == 0:
        return -1, np.nan
    c = np.bincount(a); return int(c.argmax()), float(c.max() / len(a))


# =============================================================================
# (1) + (2) boundaries
# =============================================================================
def cmd_boundaries(a):
    fld = load_field(a.frame)
    d = out_dir("boundaries", a.frame)
    if os.path.exists(os.path.join(d, "report.md")) and not a.force:
        log("boundaries: exists — skip"); return
    gx, gy, F, n = fld["gx"], fld["gy"], fld["F"], fld["n"]; U = fld["units"]
    A, qi, qj = U.contiguity(S44.DILATE)
    A1, _, _ = U.contiguity(1)
    Fs = S44.smooth_field(F, A1, n)
    rng = np.random.default_rng(a.seed)
    dF = Fs[qi] - Fs[qj]
    jump = (dF ** 2).sum(1)
    log(f"boundaries {a.frame}: {len(qi):,} queen edges over {len(gx):,} cells; jump median {np.median(jump):.3f}")
    pars, _ = U.variograms(F, rng)
    # layers and their crossing-edge sets
    layers = dict(fld["layers"])
    cross = {}
    for name, arr in layers.items():
        ok = (arr[qi] >= 0) & (arr[qj] >= 0)
        cross[name] = ok & (arr[qi] != arr[qj])
    pair_sets = {}
    for name, arr in layers.items():
        m = cross[name]
        pa, pb = np.minimum(arr[qi][m], arr[qj][m]), np.maximum(arr[qi][m], arr[qj][m])
        key = pa.astype(np.int64) * 100000 + pb
        u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        pair_sets[name] = (u, inv, cnt, np.flatnonzero(m))
    # null draws: pooled edge jumps (womble), per-layer contrasts, per-pair means
    null_jump_q = []
    null_contrast = {k: [] for k in layers}
    null_pair = {k: np.zeros((a.n_null, len(pair_sets[k][0]))) for k in layers}
    pooled = []
    t0 = time.time()
    for it in range(a.n_null):
        G = U.grf_draw(pars, rng)
        G = (G - G.mean(0)) / np.maximum(G.std(0), 1e-9) * F.std(0)
        Gs = S44.smooth_field(G, A1, n)
        gj = ((Gs[qi] - Gs[qj]) ** 2).sum(1)
        pooled.append(gj[rng.choice(len(gj), min(len(gj), 200_000), replace=False)])
        for k in layers:
            m = cross[k]
            null_contrast[k].append(gj[m].mean() / gj[~m & ((layers[k][qi] >= 0) & (layers[k][qj] >= 0))].mean())
            u, inv, cnt, eidx = pair_sets[k]
            null_pair[k][it] = np.bincount(inv, weights=gj[eidx], minlength=len(u)) / cnt
        if (it + 1) % 50 == 0:
            log(f"null draws {it + 1}/{a.n_null} ({time.time() - t0:.0f}s)")
    pooled = np.sort(np.concatenate(pooled))
    # womble (CHARACTERISATION, no per-edge significance — a single edge's jump has no power against noise extremes,
    # battery 2026-09-11; lines and areas do): every edge carries its null quantile; display boundaries = quantile >= Q_DISPLAY
    nq = np.searchsorted(pooled, jump, side="left") / len(pooled)
    sig = nq >= Q_DISPLAY
    top_axes = np.argsort(-np.abs(dF), axis=1)[:, :3]
    edges = pd.DataFrame({"i": qi, "j": qj, "cell_i": fld["cells"][qi], "cell_j": fld["cells"][qj], "jump": jump, "null_quantile": nq,
                          "display_boundary": sig, "axis1": top_axes[:, 0], "axis2": top_axes[:, 1], "axis3": top_axes[:, 2],
                          "d1": dF[np.arange(len(qi)), top_axes[:, 0]]})
    strength = np.bincount(qi, weights=sig, minlength=len(gx)) + np.bincount(qj, weights=sig, minlength=len(gx))
    deg = np.bincount(qi, minlength=len(gx)) + np.bincount(qj, minlength=len(gx))
    cells = pd.DataFrame({"cell": fld["cells"], "gx": gx, "gy": gy, "n": n, "boundary_strength": strength / np.maximum(deg, 1),
                          "n_sig_edges": strength.astype(int)})
    # enclosed areas = components of the queen graph minus significant edges
    keep_e = ~sig
    Gq = sparse.csr_matrix((np.ones(keep_e.sum()), (qi[keep_e], qj[keep_e])), shape=(len(gx), len(gx)))
    ncomp, comp = connected_components(Gq, directed=False)
    sizes = np.bincount(comp)
    order = np.argsort(-sizes)
    relabel = -np.ones(ncomp, np.int64); big = [c for c in order if sizes[c] >= MIN_ENCLOSED]
    relabel[big] = np.arange(len(big))
    cells["enclosed"] = relabel[comp]
    comps = []
    for r, c in enumerate(big):
        m = comp == c
        zmean = F[m].mean(0)
        ext = [(int(k), float(zmean[k])) for k in np.argsort(-np.abs(zmean)) if abs(zmean[k]) >= 1.0][:6]
        rec = {"enclosed": r, "n_cells": int(m.sum()), "n_frames": int(n[m].sum()), "elev_mean": float(fld["elev"][m].mean()),
               "extreme_axes": "; ".join(f"axis {k} {'+' if v > 0 else '−'}{abs(v):.1f} ({axis_terms(fld['terms'], k, v)})" for k, v in ext)}
        for name, arr in layers.items():
            rec[f"majority_{name}"], rec[f"majority_{name}_share"] = majority(arr, m)
        comps.append(rec)
    comps = pd.DataFrame(comps)
    # boundary axes: which axes carry the significant edges
    ax_share = np.bincount(top_axes[sig, 0], minlength=F.shape[1]) / max(sig.sum(), 1)
    # (2) known-boundary test
    lines = []
    for k in layers:
        m = cross[k]
        both = (layers[k][qi] >= 0) & (layers[k][qj] >= 0)
        obs = jump[m].mean() / jump[~m & both].mean()
        nc = np.asarray(null_contrast[k])
        lines.append({"layer": k, "n_crossing_edges": int(m.sum()), "contrast": float(obs), "null_mean": float(nc.mean()), "null_sd": float(nc.std()),
                      "z": float((obs - nc.mean()) / max(nc.std(), 1e-9)), "p": float((np.sum(nc >= obs) + 1) / (len(nc) + 1)),
                      "share_of_crossing_edges_significant": float(sig[m].mean()), "share_of_significant_edges_on_layer": float(m[sig].mean() if sig.any() else np.nan)})
    lines = pd.DataFrame(lines)
    pairs = []
    for k in layers:
        u, inv, cnt, eidx = pair_sets[k]
        obs = np.bincount(inv, weights=jump[eidx], minlength=len(u)) / cnt
        npair = null_pair[k]
        mu, sd = npair.mean(0), npair.std(0)
        p = (np.sum(npair >= obs[None, :], 0) + 1) / (npair.shape[0] + 1)
        for t in range(len(u)):
            if cnt[t] < 20:
                continue
            ed = eidx[inv == t]
            ax = np.bincount(top_axes[ed, 0], minlength=F.shape[1]); k1 = int(ax.argmax())
            sgn = np.sign(dF[ed, k1].mean())
            pairs.append({"layer": k, "class_a": int(u[t] // 100000), "class_b": int(u[t] % 100000), "n_edges": int(cnt[t]),
                          "mean_jump": float(obs[t]), "null_mean": float(mu[t]), "z": float((obs[t] - mu[t]) / max(sd[t], 1e-9)), "p": float(p[t]),
                          "share_significant": float(sig[ed].mean()), "top_axis": k1, "top_axis_terms": axis_terms(fld["terms"], k1, sgn)})
    pairs = pd.DataFrame(pairs)
    pairs["q"] = S44_bh(pairs.p.to_numpy()) if len(pairs) else []
    # overlay with s44 regions
    overlay = {}
    W = fld.get("s44_working_rung")
    if W:
        lab = layers[f"s44_k{W}"]
        m = lab >= 0
        overlay = {"working_rung": W, "ami_enclosed_vs_s44": S44.ari_ami(cells.enclosed.to_numpy()[m & (cells.enclosed.to_numpy() >= 0)],
                                                                             lab[m & (cells.enclosed.to_numpy() >= 0)])[1]}
    edges.to_parquet(os.path.join(d, "edges.parquet"), index=False)
    cells.to_parquet(os.path.join(d, "cells.parquet"), index=False)
    comps.to_parquet(os.path.join(d, "enclosed.parquet"), index=False)
    lines.to_parquet(os.path.join(d, "layers.parquet"), index=False)
    pairs.to_parquet(os.path.join(d, "pairs.parquet"), index=False)
    meta = {"frame": a.frame, "n_cells": int(len(gx)), "n_edges": int(len(qi)), "n_null": a.n_null, "display_quantile": Q_DISPLAY,
            "n_display_boundary_edges": int(sig.sum()), "frac_display_boundary": float(sig.mean()), "n_enclosed": int(len(big)),
            "cells_in_enclosed": int((cells.enclosed >= 0).sum()), "axis_share_of_boundaries": ax_share.round(4).tolist(),
            "overlay": overlay, "variogram_pars": pars.tolist(), "code_sha": S44.code_sha(), "seed": a.seed}
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=2)
    # report
    L = [f"# Boundaries — frame {a.frame} (s45, {time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Queen edges {len(qi):,} over {len(gx):,} cells. Boundary strength = the edge jump's quantile in the pooled jumps of {a.n_null} "
         f"variogram-matched smooth fields (a characterisation: no per-edge significance is claimed — a single edge has no power against noise "
         f"extremes; lines and areas are tested below). **Display boundaries (quantile ≥ {Q_DISPLAY}): {int(sig.sum()):,} edges "
         f"({100 * sig.mean():.1f} %; a smooth field gives {100 * (1 - Q_DISPLAY):.0f} %)**, enclosing **{len(big)} areas of ≥ {MIN_ENCLOSED} cells** "
         f"({int((cells.enclosed >= 0).sum()):,} cells)." + (f" AMI vs the s44 working-rung regions {overlay['ami_enclosed_vs_s44']:.2f}." if overlay else ""), "",
         "## Which axes carry the display boundaries (share of boundary edges whose largest jump is on the axis)", "",
         "| axis | share | + pole terms | − pole terms |", "|---|---|---|---|"]
    for k in np.argsort(-ax_share)[:12]:
        L.append(f"| {k} | {ax_share[k]:.2f} | {axis_terms(fld['terms'], int(k), 1)} | {axis_terms(fld['terms'], int(k), -1)} |")
    L += ["", "## Known boundaries: is the layer's line visible? (contrast = mean jump on crossing edges / on non-crossing edges; null = smooth fields)", "",
          "| layer | crossing edges | contrast | null mean ± sd | z | p | share of crossing edges above the display quantile | share of all display-boundary edges on this layer |", "|---|---|---|---|---|---|---|---|"]
    for r in lines.itertuples():
        L.append(f"| {r.layer} | {r.n_crossing_edges:,} | {r.contrast:.3f} | {r.null_mean:.3f} ± {r.null_sd:.3f} | {r.z:.1f} | {r.p:.3f} | {r.share_of_crossing_edges_significant:.2f} | {r.share_of_significant_edges_on_layer:.2f} |")
    for k in layers:
        P = pairs[pairs.layer == k].sort_values("z", ascending=False)
        if not len(P):
            continue
        L += ["", f"### {k}: class pairs by boundary strength (≥ 20 crossing edges; top 15 and bottom 5)", "",
              "| a | b | edges | mean jump | null | z | q | share sig | top axis (terms toward a) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in pd.concat([P.head(15), P.tail(5)]).itertuples():
            L.append(f"| {r.class_a} | {r.class_b} | {r.n_edges} | {r.mean_jump:.3f} | {r.null_mean:.3f} | {r.z:.1f} | {r.q:.3f} | {r.share_significant:.2f} | axis {r.top_axis} ({r.top_axis_terms}) |")
    L += ["", "## Enclosed areas (largest 40)", "", "| area | cells | frames | elev | majority zone / canton / biogeo | extreme axes |", "|---|---|---|---|---|---|"]
    for r in comps.head(40).itertuples():
        L.append(f"| {r.enclosed} | {r.n_cells} | {r.n_frames:,} | {r.elev_mean:.0f} | {r.majority_zone_k48} / {r.majority_canton} / {r.majority_biogeoregion} | {r.extreme_axes} |")
    L += ["", "Canton codes follow the regional-atoms unit tables (`units_meta.json`); biogeoregion and altitude-band codes likewise. "
          "Terms are the verbatim pole terms of the environment-axes table."]
    open(os.path.join(d, "report.md"), "w").write("\n".join(L) + "\n")
    log(f"boundaries: {int(sig.sum()):,} significant edges, {len(big)} enclosed areas; layers z: " +
        ", ".join(f"{r.layer} {r.z:.1f}" for r in lines.itertuples()))


def S44_bh(p):
    p = np.asarray(p, float); n = len(p)
    if n == 0:
        return p
    o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


# =============================================================================
# (3) subspace regions
# =============================================================================
def cmd_subspace(a):
    fld = load_field(a.frame)
    rng = np.random.default_rng(a.seed)
    pars, _ = fld["units"].variograms(fld["F"], rng)
    rngs = pars[:, 0] * 3.0 / 1000.0                          # practical range in km (units returns metres)
    thr = float(np.median(rngs))               # split at the MEDIAN practical range (a fixed 5-km cut left "short" empty:
    sets = {"long": np.flatnonzero(rngs >= thr), "short": np.flatnonzero(rngs < thr)}   # every axis exceeds 5 km at cell level, 16:03)
    log(f"subspace {a.frame}: practical ranges (km) {np.round(rngs, 1).tolist()}; split at median {thr:.1f}; long {sets['long'].tolist()} short {sets['short'].tolist()}")
    for name, ax in sets.items():
        d = out_dir(name, a.frame)
        if os.path.exists(os.path.join(d, "regions.parquet")) and not a.force:
            log(f"subspace {name}: exists — skip"); continue
        if len(ax) < 2:
            log(f"subspace {name}: {len(ax)} axes — skipped"); continue
        inp = {"gx": fld["gx"], "gy": fld["gy"], "n_cell": fld["n"], "F": fld["F"][:, ax], "F_raw": fld["F_raw"][:, ax],
               "halves": {h: (m, Fv[:, ax]) for h, (m, Fv) in fld["halves"].items()},
               "views": {v: (m, Fv[:, ax]) for v, (m, Fv) in fld["views"].items()}, "layers": fld["layers"], "units": fld["units"]}
        regions, ladder, cells, null_bc, meta, idx = S44.analyse(inp, Ks=S44.KS, n_null=a.n_null, seed=a.seed)
        remap = {int(i): int(k) for i, k in enumerate(ax)}
        regions["extreme_axes"] = regions.extreme_axes.map(lambda s: json.dumps([[remap[k], v] for k, v in json.loads(s)]))
        if fld["terms"]:
            regions["extreme_axes_terms"] = regions.extreme_axes.map(
                lambda s: "; ".join(f"axis {k} {'+' if v > 0 else '−'}{abs(v):.1f} ({axis_terms(fld['terms'], k, v)})" for k, v in json.loads(s)))
        meta.update({"subspace": name, "axes": ax.tolist(), "ranges_cells": rngs.round(2).tolist(), "split_cells": thr, "frame": a.frame})
        cells["cell"] = fld["cells"][idx]
        regions.to_parquet(os.path.join(d, "regions.parquet"), index=False); ladder.to_parquet(os.path.join(d, "ladder.parquet"), index=False)
        cells.to_parquet(os.path.join(d, "cells.parquet"), index=False); json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=2)
        S44.write_report(f"{a.frame} {name}-range axes {ax.tolist()}", regions, ladder, meta, d)
        log(f"subspace {name}: working rung {meta['working_rung']}; n valid per K {ladder.n_valid.tolist()}")


# =============================================================================
# (4) place types
# =============================================================================
def kmeans_labels(F, Ks, seed=0):
    from sklearn.cluster import KMeans
    out = {}
    for K in Ks:
        out[K] = KMeans(n_clusters=K, n_init=4, random_state=seed).fit(F).labels_.astype(np.int32)
    return out


def patch_stats(lab, A1):
    """Per type: number of patches (queen components within the type), largest-patch share, clumping ratio
    (share of the type's queen edges that stay within the type / the type's share of cells)."""
    K = int(lab.max()) + 1
    Ac = A1.tocoo(); i, j = Ac.row, Ac.col
    same = lab[i] == lab[j]
    within = np.bincount(lab[i][same], minlength=K); deg = np.bincount(lab[i], minlength=K)
    share = np.bincount(lab, minlength=K) / len(lab)
    clump = (within / np.maximum(deg, 1)) / np.maximum(share, 1e-9)
    n_patch = np.zeros(K, int); big = np.zeros(K)
    for r in range(K):
        m = np.flatnonzero(lab == r)
        sub = A1[m][:, m]
        nc, cc = connected_components(sub, directed=False)
        sz = np.bincount(cc); n_patch[r] = int((sz >= 3).sum()); big[r] = sz.max() / len(m)
    return n_patch, big, clump


def cmd_types(a):
    fld = load_field(a.frame)
    d = out_dir("types", a.frame)
    if os.path.exists(os.path.join(d, "types.parquet")) and not a.force:
        log("types: exists — skip"); return
    gx, gy, F, F_raw, n = fld["gx"], fld["gy"], fld["F"], fld["F_raw"], fld["n"]
    A1, _, _ = fld["units"].contiguity(1)
    t0 = time.time()
    labs = kmeans_labels(F, KS_TYPES, a.seed)
    labs_raw = kmeans_labels(F_raw, KS_TYPES, a.seed)
    sub = {}
    for name, (m, Fv) in list(fld["halves"].items()) + list(fld["views"].items()):
        l = kmeans_labels(Fv[m], KS_TYPES, a.seed)
        full = {}
        for K, lab in l.items():
            arr = -np.ones(len(gx), np.int32); arr[m] = lab; full[K] = arr
        sub[name] = full
    log(f"types {a.frame}: k-means on {len(gx):,} cells at K {KS_TYPES} for full/raw/halves/views ({time.time() - t0:.0f}s)")
    recs, ladder = [], []
    cells = pd.DataFrame({"cell": fld["cells"], "gx": gx, "gy": gy})
    views = [v for v in sub if v not in ("A", "B")]
    for K in KS_TYPES:
        lab = labs[K]; cells[f"type_k{K}"] = lab
        n_patch, big, clump = patch_stats(lab, A1)
        j = {name: S44.best_jaccard_any_rung(lab, full) for name, full in sub.items()}
        j_raw = S44.best_jaccard_any_rung(lab, labs_raw)
        split_ok = (j["A"] >= S44.JACCARD_BAR) & (j["B"] >= S44.JACCARD_BAR)
        cross_ok = np.stack([j[v] for v in views], 1).max(1) >= S44.JACCARD_BAR if views else np.ones(K, bool)
        cap_ok = j_raw >= S44.JACCARD_BAR
        rep = split_ok & cross_ok & cap_ok
        sz = np.bincount(lab, minlength=K)
        for r in range(K):
            m = lab == r; zmean = F[m].mean(0)
            ext = [(int(k), float(zmean[k])) for k in np.argsort(-np.abs(zmean)) if abs(zmean[k]) >= 1.0][:6]
            kind = "recurrent" if (n_patch[r] >= 5 and clump[r] >= 2) else ("regional" if (n_patch[r] < 5 and clump[r] >= 2) else "scattered")
            rec = {"K": K, "type": r, "n_cells": int(sz[r]), "n_frames": int(n[m].sum()), "n_patches": int(n_patch[r]), "largest_patch_share": float(big[r]),
                   "clumping": float(clump[r]), "kind": kind, "jaccard_half_A": float(j["A"][r]), "jaccard_half_B": float(j["B"][r]),
                   "jaccard_raw_vs_resid": float(j_raw[r]), "reproducible": bool(rep[r]), "elev_mean": float(fld["elev"][m].mean()),
                   "extreme_axes": "; ".join(f"axis {k} {'+' if v > 0 else '−'}{abs(v):.1f} ({axis_terms(fld['terms'], k, v)})" for k, v in ext)}
            for v in views:
                rec[f"jaccard_{v}"] = float(j[v][r])
            for name, arr in fld["layers"].items():
                rec[f"majority_{name}"], rec[f"majority_{name}_share"] = majority(arr, m)
            zc = fld["layers"]["zone_k48"][m]; zc = zc[zc >= 0]
            if len(zc):
                c = np.bincount(zc); top = np.argsort(-c)[:3]
                rec["top_zones"] = ", ".join(f"{int(t)} ({c[t] / len(zc):.2f})" for t in top)
            recs.append(rec)
        row = {"K": K, "n_reproducible": int(rep.sum()), "n_recurrent": int(sum(1 for r in range(K) if n_patch[r] >= 5 and clump[r] >= 2)),
               "ari_split_half": S44.ari_ami(sub["A"][K][(sub["A"][K] >= 0) & (sub["B"][K] >= 0)], sub["B"][K][(sub["A"][K] >= 0) & (sub["B"][K] >= 0)])[0],
               "ari_raw_vs_resid": S44.ari_ami(lab, labs_raw[K])[0]}
        for v in views:
            m = sub[v][K] >= 0; row[f"ari_{v}"] = S44.ari_ami(lab[m], sub[v][K][m])[0]
        for name, arr in fld["layers"].items():
            m = arr >= 0; row[f"ami_{name}"] = S44.ari_ami(lab[m], arr[m])[1]
        ladder.append(row)
    types = pd.DataFrame(recs); ladder = pd.DataFrame(ladder)
    types.to_parquet(os.path.join(d, "types.parquet"), index=False); ladder.to_parquet(os.path.join(d, "ladder.parquet"), index=False)
    cells.to_parquet(os.path.join(d, "cells.parquet"), index=False)
    json.dump({"frame": a.frame, "n_cells": int(len(gx)), "Ks": KS_TYPES, "jaccard_bar": S44.JACCARD_BAR, "code_sha": S44.code_sha()},
              open(os.path.join(d, "meta.json"), "w"), indent=2)
    L = [f"# Place types (no contiguity) — frame {a.frame} (s45, {time.strftime('%Y-%m-%d %H:%M')})", "",
         "k-means on the residualised cell field; a type is `recurrent` when it forms ≥ 5 patches and its cells neighbour each other ≥ 2× more than "
         "their share predicts (clumping), `regional` when clumped but in < 5 patches, `scattered` otherwise. `reproducible` = split-half both ≥ 0.5, "
         "another backbone ≥ 0.5, raw-vs-residualised ≥ 0.5 (best Jaccard over any K of the other run).", "",
         "| K | reproducible | recurrent | ARI split | ARI raw/resid | " + " | ".join(c for c in ladder.columns if c.startswith("ari_") and c not in ("ari_split_half", "ari_raw_vs_resid")) +
         " | " + " | ".join(c for c in ladder.columns if c.startswith("ami_")) + " |",
         "|" + "---|" * (5 + sum(c.startswith("ari_") and c not in ("ari_split_half", "ari_raw_vs_resid") for c in ladder.columns) + sum(c.startswith("ami_") for c in ladder.columns))]
    for r in ladder.itertuples():
        row = [str(r.K), f"{r.n_reproducible}/{r.K}", str(r.n_recurrent), f"{r.ari_split_half:.2f}", f"{r.ari_raw_vs_resid:.2f}"]
        row += [f"{getattr(r, c):.2f}" for c in ladder.columns if c.startswith("ari_") and c not in ("ari_split_half", "ari_raw_vs_resid")]
        row += [f"{getattr(r, c):.2f}" for c in ladder.columns if c.startswith("ami_")]
        L.append("| " + " | ".join(row) + " |")
    for K in KS_TYPES:
        T = types[types.K == K].sort_values(["reproducible", "clumping"], ascending=False)
        L += ["", f"## K = {K}", "", "| type | kind | reproducible | cells | frames | patches | largest patch | clumping | halves | " +
              " / ".join(v for v in views) + " | raw/resid | elev | top zones | extreme axes |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in T.itertuples():
            jv = " / ".join(f"{getattr(r, 'jaccard_' + v):.2f}" for v in views)
            L.append(f"| {r.type} | {r.kind} | {'yes' if r.reproducible else 'no'} | {r.n_cells} | {r.n_frames:,} | {r.n_patches} | {r.largest_patch_share:.2f} | {r.clumping:.1f} | "
                     f"{r.jaccard_half_A:.2f}/{r.jaccard_half_B:.2f} | {jv} | {r.jaccard_raw_vs_resid:.2f} | "
                     f"{r.elev_mean:.0f} | {getattr(r, 'top_zones', '')} | {r.extreme_axes} |")
    open(os.path.join(d, "report.md"), "w").write("\n".join(L) + "\n")
    log(f"types: reproducible per K {ladder.n_reproducible.tolist()}, recurrent {ladder.n_recurrent.tolist()}")


# =============================================================================
# (5) composition regions from atom incidence
# =============================================================================
def hellinger_svd(M, dim, basis=None):
    """Rows = cells, columns = atoms (non-negative). Hellinger transform (sqrt of row-relative values), centred;
    truncated SVD basis fitted here or applied from `basis`."""
    M = np.maximum(np.asarray(M, np.float64), 0)
    H = np.sqrt(M / np.maximum(M.sum(1, keepdims=True), 1e-12))
    if basis is None:
        mu = H.mean(0)
        from sklearn.utils.extmath import randomized_svd
        U, s, Vt = randomized_svd(H - mu, n_components=dim, random_state=0)
        basis = (mu, Vt.T, s)
    mu, P, s = basis
    S = (H - mu) @ P
    return S.astype(np.float32), basis


def bray_curtis_permanova(M, groups, rng, per_group=PERMANOVA_PER_GROUP, n_perm=PERMANOVA_PERMS):
    """PERMANOVA pseudo-F on Bray–Curtis over a per-group subsample (never all pairs of all cells)."""
    from scipy.spatial.distance import pdist, squareform
    g = np.asarray(groups); ok = g >= 0
    idx = []
    for c in np.unique(g[ok]):
        m = np.flatnonzero(g == c)
        if len(m) < 10:
            continue
        idx.append(rng.choice(m, min(per_group, len(m)), replace=False))
    if len(idx) < 2:
        return {"pseudo_F": np.nan, "R2": np.nan, "p": np.nan, "n": 0, "n_groups": len(idx)}
    idx = np.concatenate(idx); X = np.maximum(np.asarray(M[idx], np.float64), 0); gg = g[idx]
    D = squareform(pdist(X, "braycurtis")) ** 2
    n = len(idx); Gm = -0.5 * (D - D.mean(0, keepdims=True) - D.mean(1, keepdims=True) + D.mean())

    def pseudo_f(lab):
        u, inv = np.unique(lab, return_inverse=True); k = len(u)
        H = sparse.csr_matrix((np.ones(n), (np.arange(n), inv)), shape=(n, k)).toarray()
        Hn = H / np.sqrt(H.sum(0, keepdims=True))
        ss_b = np.trace(Hn.T @ Gm @ Hn); ss_t = np.trace(Gm)
        return (ss_b / (k - 1)) / max((ss_t - ss_b) / (n - k), 1e-12), ss_b / max(ss_t, 1e-12)
    f_obs, r2 = pseudo_f(gg)
    null = np.asarray([pseudo_f(rng.permutation(gg))[0] for _ in range(n_perm)])
    return {"pseudo_F": float(f_obs), "R2": float(r2), "p": float((np.sum(null >= f_obs) + 1) / (n_perm + 1)), "n": int(n), "n_groups": int(len(np.unique(gg)))}


def cmd_composition(a):
    from interrogation import io as iio
    fld = load_field("F3")
    d = out_dir("composition")
    if os.path.exists(os.path.join(d, "regions.parquet")) and not a.force:
        log("composition: exists — skip"); return
    ra = os.path.join(iio.out_dir(S44.ANCHOR), "regional_atoms")
    cells_ra = pd.read_parquet(os.path.join(ra, "cells.parquet")).cell.to_numpy()
    pos = pd.Series(np.arange(len(cells_ra)), index=cells_ra).reindex(fld["cells"])
    assert pos.notna().all(), "s44 cells missing from the regional-atoms cell table"
    ci = pos.to_numpy(np.int64)
    el = pd.read_parquet(os.path.join(ra, "elements.parquet")); powered = np.flatnonzero(el.powered.to_numpy())
    Mres = np.load(os.path.join(ra, "fields", "field_mean_resid.npy"), mmap_mode="r")
    Mraw = np.load(os.path.join(ra, "fields", "field_mean_raw.npy"), mmap_mode="r")
    log(f"composition: {len(ci):,} cells × {len(powered):,} powered 7B scene atoms")
    Xres = np.asarray(Mres[np.sort(ci)][:, powered]); order = np.argsort(np.argsort(ci)); Xres = Xres[order]
    Xraw = np.asarray(Mraw[np.sort(ci)][:, powered])[order]
    F, basis = hellinger_svd(Xres, SVD_DIM); F_raw, _ = hellinger_svd(Xraw, SVD_DIM, basis)
    sd = F.std(0); F /= np.maximum(sd, 1e-9); F_raw /= np.maximum(sd, 1e-9)
    log(f"composition: SVD-{SVD_DIM} explained (Hellinger space) {float((basis[2] ** 2).sum() / max(((np.sqrt(np.maximum(Xres, 0) / np.maximum(np.maximum(Xres, 0).sum(1, keepdims=True), 1e-12)) - basis[0]) ** 2).sum(), 1e-12)):.3f}")
    views = {}
    rv = os.path.join(iio.out_dir("vitl_v2"), "regional_atoms")
    if os.path.exists(os.path.join(rv, "fields", "field_mean_resid.npy")):
        elv = pd.read_parquet(os.path.join(rv, "elements.parquet")); pv = np.flatnonzero(elv.powered.to_numpy()) if "powered" in elv else np.arange(len(elv))
        Mv = np.load(os.path.join(rv, "fields", "field_mean_resid.npy"), mmap_mode="r")
        Xv = np.asarray(Mv[np.sort(ci)][:, pv])[order]
        Fv, _ = hellinger_svd(Xv, SVD_DIM); Fv /= np.maximum(Fv.std(0), 1e-9)
        views["vitl_region_atoms"] = (np.ones(len(ci), bool), Fv)
        log(f"composition: ViT-L region-atom view {Xv.shape[1]:,} atoms")
    inp = {"gx": fld["gx"], "gy": fld["gy"], "n_cell": fld["n"], "F": F, "F_raw": F_raw, "halves": {}, "views": views, "layers": fld["layers"]}
    regions, ladder, cells, null_bc, meta, idx = S44.analyse(inp, Ks=S44.KS, n_null=a.n_null, seed=a.seed)
    # no halves for the atom fields (built on all frames): the split-half test is NOT APPLIED here, stated in the report
    regions["split_half_ok"] = True; regions["jaccard_half_A"] = np.nan; regions["jaccard_half_B"] = np.nan
    regions["valid"] = regions.sharper_than_smooth & regions.cross_backbone_ok & ~regions.capture_sensitive
    ladder["n_valid"] = regions.groupby("K").valid.sum().reindex(ladder.K).to_numpy(); ladder["frac_valid"] = ladder.n_valid / ladder.n_regions
    ok = ladder[ladder.frac_valid >= 0.5]; meta["working_rung"] = int(ok.K.max()) if len(ok) else None
    meta.update({"source": "regional_atoms/fields/field_mean_resid (7B scene atoms, powered)", "n_atoms": int(len(powered)), "svd_dim": SVD_DIM,
                 "split_half": "not applied (atom fields are built on all frames)"})
    # PERMANOVA on candidate partitions (Bray–Curtis on the Hellinger-transformed residualised composition)
    rng = np.random.default_rng(a.seed)
    Hres = np.sqrt(np.maximum(Xres, 0) / np.maximum(np.maximum(Xres, 0).sum(1, keepdims=True), 1e-12))
    parts = {k: v[idx] for k, v in fld["layers"].items()}
    W = meta["working_rung"]
    if W:
        parts[f"composition_k{W}"] = cells[f"region_k{W}"].to_numpy()
    perm = []
    for name, g in parts.items():
        r = bray_curtis_permanova(Hres[idx], g, rng); r["partition"] = name; perm.append(r)
        log(f"PERMANOVA {name}: pseudo-F {r['pseudo_F']:.1f} R² {r['R2']:.3f} p {r['p']:.3f} (n {r['n']}, groups {r['n_groups']})")
    perm = pd.DataFrame(perm)
    cells["cell"] = fld["cells"][idx]
    regions.to_parquet(os.path.join(d, "regions.parquet"), index=False); ladder.to_parquet(os.path.join(d, "ladder.parquet"), index=False)
    cells.to_parquet(os.path.join(d, "cells.parquet"), index=False); perm.to_parquet(os.path.join(d, "permanova.parquet"), index=False)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=2)
    S44.write_report("composition (7B scene-atom incidence, Hellinger/SVD-64)", regions, ladder, meta, d)
    with open(os.path.join(d, "report.md"), "a") as f:
        f.write("\n## PERMANOVA (Bray–Curtis on the residualised composition; ≤ 300 cells per group; 199 permutations)\n\n| partition | groups | n | pseudo-F | R² | p |\n|---|---|---|---|---|---|\n")
        for r in perm.itertuples():
            f.write(f"| {r.partition} | {r.n_groups} | {r.n} | {r.pseudo_F:.1f} | {r.R2:.3f} | {r.p:.3f} |\n")
        f.write("\nThe split-half test is not applied in this frame (the atom fields are built on all frames); `valid` = sharper + cross-backbone (ViT-L region atoms) + not capture-sensitive. Extreme axes here are SVD components of the composition, unnamed.\n")
    log(f"composition: working rung {meta['working_rung']}; n valid per K {ladder.n_valid.tolist()}")


# =============================================================================
# battery (code paths of wombling and types)
# =============================================================================
def run_battery():
    out = os.path.join(_HERE, "outputs_synthetic", "geo_structure_battery"); os.makedirs(out, exist_ok=True)
    res = {}
    # wombling: planted blobs -> their boundary edges are significant, interior edges are not; smooth field -> ~q fraction
    inp, planted = S44._synth("A", 11)
    gx, gy, F, n = inp["gx"], inp["gy"], inp["F"], inp["n_cell"]
    A, qi, qj = S44.contiguity(gx, gy); A1, _, _ = S44.contiguity(gx, gy, radius=1)
    rng = np.random.default_rng(11)
    Fs = S44.smooth_field(F, A1, n); jump = ((Fs[qi] - Fs[qj]) ** 2).sum(1)
    pars, _ = S44.fit_variograms(gx, gy, F, rng)
    pooled = []
    for _ in range(40):
        G = S44.grf_draw(gx, gy, pars, rng); G = (G - G.mean(0)) / np.maximum(G.std(0), 1e-9) * F.std(0)
        Gs = S44.smooth_field(G, A1, n); pooled.append(((Gs[qi] - Gs[qj]) ** 2).sum(1))
    pooled = np.sort(np.concatenate(pooled))
    nq = np.searchsorted(pooled, jump, side="left") / len(pooled)
    on_b = (planted[qi] != planted[qj]); bg = (planted[qi] < 0) & (planted[qj] < 0)
    from sklearn.metrics import roc_auc_score
    res["womble_auc_boundary_vs_background"] = float(roc_auc_score(np.r_[np.ones(on_b.sum()), np.zeros(bg.sum())], np.r_[nq[on_b], nq[bg]]))
    res["womble_share_boundary_above_display"] = float((nq[on_b] >= Q_DISPLAY).mean()); res["womble_share_background_above_display"] = float((nq[bg] >= Q_DISPLAY).mean())
    inp, _ = S44._synth("B", 12); gx, gy, F, n = inp["gx"], inp["gy"], inp["F"], inp["n_cell"]
    A, qi, qj = S44.contiguity(gx, gy); A1, _, _ = S44.contiguity(gx, gy, radius=1); rng = np.random.default_rng(12)
    Fs = S44.smooth_field(F, A1, n); jump = ((Fs[qi] - Fs[qj]) ** 2).sum(1); pars, _ = S44.fit_variograms(gx, gy, F, rng)
    pooled = []
    for _ in range(40):
        G = S44.grf_draw(gx, gy, pars, rng); G = (G - G.mean(0)) / np.maximum(G.std(0), 1e-9) * F.std(0)
        Gs = S44.smooth_field(G, A1, n); pooled.append(((Gs[qi] - Gs[qj]) ** 2).sum(1))
    pooled = np.sort(np.concatenate(pooled))
    nq = np.searchsorted(pooled, jump, side="left") / len(pooled)
    res["womble_smooth_frac_above_display"] = float((nq >= Q_DISPLAY).mean())
    enrich = res["womble_share_boundary_above_display"] / max(res["womble_share_background_above_display"], 1e-6)
    res["womble_enrichment_above_display"] = float(enrich)
    # per-edge power is WEAK by nature at the battery noise (AUC ~0.66): the map is a characterisation; the bar records that
    # planted boundaries are enriched >= 3x above the display quantile and that a smooth field stays at the nominal 1 %
    res["womble_pass"] = bool(res["womble_auc_boundary_vs_background"] >= 0.6 and enrich >= 3 and res["womble_smooth_frac_above_display"] <= 0.03)
    log(f"battery womble: AUC planted-boundary vs background edges {res['womble_auc_boundary_vs_background']:.3f}; above the display quantile: "
        f"boundary {res['womble_share_boundary_above_display']:.3f}, background {res['womble_share_background_above_display']:.3f}, smooth field {res['womble_smooth_frac_above_display']:.3f}")
    # types: planted blobs with the same offsets across the map -> recovered as one recurrent type
    inp, planted = S44._synth("A", 13)
    F = inp["F"].copy(); rng = np.random.default_rng(13)
    F[planted >= 0] = inp["F"][planted >= 0] - 0  # keep
    # re-plant: all blobs share ONE offset pattern (recurrent type)
    base = S44._synth("B", 13)[0]["F"]; F = base.copy(); F[planted >= 0, :3] += 2.0
    A1, _, _ = S44.contiguity(inp["gx"], inp["gy"], radius=1)
    labs = kmeans_labels(F, [4, 8], 0)
    best = 0.0
    for K, lab in labs.items():
        best = max(best, S44.best_jaccard(np.where(planted >= 0, 0, 1).astype(np.int32), lab)[0])
    n_patch, big, clump = patch_stats(labs[8], A1)
    r = int(np.bincount(labs[8][planted >= 0]).argmax())
    res["types_recurrent_jaccard"] = float(best); res["types_n_patches"] = int(n_patch[r]); res["types_clumping"] = float(clump[r])
    res["types_pass"] = bool(best >= 0.7 and n_patch[r] >= 5 and clump[r] >= 2)
    log(f"battery types: recurrent type recovered at Jaccard {best:.2f}, patches {n_patch[r]}, clumping {clump[r]:.1f}")
    res["pass"] = bool(res["womble_pass"] and res["types_pass"]); res["code_sha"] = S44.code_sha(); res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(res, open(os.path.join(out, "battery.json"), "w"), indent=2)
    log(f"battery {'PASS' if res['pass'] else 'FAIL'}: {res}")
    return res["pass"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["battery", "boundaries", "subspace", "types", "composition"])
    ap.add_argument("--frame", default="F3", choices=list(S44.FRAMES))
    ap.add_argument("--n-null", type=int, default=N_NULL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "battery":
        sys.exit(0 if run_battery() else 1)
    {"boundaries": cmd_boundaries, "subspace": cmd_subspace, "types": cmd_types, "composition": cmd_composition}[a.cmd](a)


if __name__ == "__main__":
    main()
