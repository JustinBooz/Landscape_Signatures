#!/usr/bin/env python
"""s44 — content regionalization: VALID REGIONS from the per-place field of the shared content axes.

Instrument: `v2/content_regionalization_prereg.md` (registered 2026-09-11 12:10; user ruling ~11:45 — the
deliverable is a set of valid regions, each characterised by embeddings, geometry and words).

  fields   --frame F3|FD|RAW   per 1-km cell: capture-residualised mean axis scores (ea_common.cell_fields
                               verbatim) for every view of the frame, the raw means, and the two capture-
                               sequence halves of the anchor view; frames capped at 120 per cell (seeded).
  regions  --frame F3|FD|RAW   contiguity-constrained Ward on the sampled lattice, K ladder, the four validity
                               tests per region (smooth-field null, split-half, cross-backbone, capture),
                               comparison with zones / cantons / biogeoregions / altitude, report.
  battery                      synthetic code-path certification (A planted regions, B smooth field, C capture
                               region) -> CONTENT_REGIONS_CERTIFIED.marker (sha-pinned); `regions` refuses
                               on real data without it.

No names are produced: axes are numbered and carry their verbatim pole terms; regions are numbered.
Every threshold is printed beside the raw value. Checkpointed, resumable, CPU only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "element_atlas"))

STEP = "s44"
REPO = os.path.dirname(_HERE)
ANCHOR = "7b_v2"
FRAMES = {"F3": ["7b_v2", "aim_v2", "vjepa2_v2"], "FD": ["7b_v2", "vitl_v2"], "RAW": ["7b_v2"]}
FRAME_K = {"F3": 35, "FD": 76}          # axes to the floor (RESULTS §3c / §3d)
KS = [6, 8, 12, 16, 24, 32, 48, 64, 96]
CAP_PER_CELL = 120
MIN_CELL_N = 8
MIN_HALF_N = 4
DILATE = 3                              # cells — contiguity radius (Chebyshev)
N_NULL = 200
JACCARD_BAR = 0.5
RAW_PCA = 64
REFINE_ITERS = 10
MARKER = "CONTENT_REGIONS_CERTIFIED.marker"
BATTERY_NOISE = 0.45                    # per-cell noise sd relative to a unit-variance field (cell means at n >= 8; the real
                                        # split-half reliability per axis is measured in `fields` and printed beside this)


def log(m):
    print(f"[{STEP} {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


def code_sha():
    return hashlib.sha1(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:12]


PLACE_UNITS = os.environ.get("PLACE_UNITS", "lattice")     # "lattice" (1-km comparison layer) | "partition" (ruling 2026-09-16)
UNITS_SUFFIX = "" if PLACE_UNITS == "lattice" else "_P"


def out_root():
    from interrogation import io as iio
    d = os.path.join(iio.out_dir(ANCHOR), "content_regions" + UNITS_SUFFIX)
    os.makedirs(d, exist_ok=True)
    return d


def make_units(cells_ids, gx, gy):
    """the place-unit geometry for the given cells: the 1-km lattice (gx, gy integer) or the adaptive partition."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v2", "partition"))
    from units import LatticeUnits, PartitionUnits
    if PLACE_UNITS == "lattice":
        return LatticeUnits(gx, gy)
    from partition import Partition
    P = Partition.load(); pos = pd.Series(np.arange(len(P.cells)), index=P.cells.cell_id).reindex(np.asarray(cells_ids)).to_numpy()
    assert np.isfinite(pos).all(), "cells not in the registered partition"
    return PartitionUnits(P.cells.iloc[pos.astype(np.int64)].reset_index(drop=True))


def frame_dir(frame):
    d = os.path.join(out_root(), frame)
    os.makedirs(d, exist_ok=True)
    return d


# =============================================================================
# Lattice, contiguity, regionalization
# =============================================================================
def contiguity(gx, gy, radius=DILATE):
    """Symmetric sparse adjacency over cells within Chebyshev `radius`; plus the radius-1 (queen) edge list."""
    key = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(gx, gy))}
    rows, cols, q_i, q_j = [], [], [], []
    for i, (x, y) in enumerate(zip(gx, gy)):
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if dx == 0 and dy == 0:
                    continue
                j = key.get((int(x) + dx, int(y) + dy))
                if j is not None:
                    rows.append(i); cols.append(j)
                    if max(abs(dx), abs(dy)) == 1 and j > i:
                        q_i.append(i); q_j.append(j)
    n = len(gx)
    A = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, n))
    return A, np.asarray(q_i, np.int64), np.asarray(q_j, np.int64)


def largest_component(A):
    from scipy.sparse.csgraph import connected_components
    nc, lab = connected_components(A, directed=False)
    big = np.bincount(lab).argmax()
    return lab == big, nc


def refine_boundaries(F, lab, A1, n_iter=REFINE_ITERS):
    """Boundary relaxation after the Ward cut: a cell moves to an adjacent region whose mean is closer than its
    own region's mean, provided it has >= 2 queen neighbours there (keeps contiguity) and its region keeps >= 3
    cells. Applied identically to observed fields and null draws (the tree alone localises boundaries to ~0.7
    Jaccard on planted blobs; battery 2026-09-11)."""
    lab = lab.copy(); K = int(lab.max()) + 1
    Ac = A1.tocoo(); ei, ej = Ac.row, Ac.col
    for _ in range(n_iter):
        cnt = np.bincount(lab, minlength=K).astype(np.float64)
        mean = np.zeros((K, F.shape[1]))
        np.add.at(mean, lab, F); mean /= np.maximum(cnt, 1)[:, None]
        diff = lab[ei] != lab[ej]
        if not diff.any():
            break
        bi, bj = ei[diff], ej[diff]                   # boundary cell bi with neighbour bj in another region
        cand = sparse.coo_matrix((np.ones(len(bi)), (bi, lab[bj])), shape=(len(lab), K)).tocsr()   # neighbour counts per region
        cand.sum_duplicates()
        own = ((F - mean[lab]) ** 2).sum(1)
        moved = 0
        cells = np.unique(bi)
        d_all = ((F[cells, None, :] - mean[None, :, :]) ** 2).sum(2)          # (n_b, K)
        nb = cand[cells].toarray()
        d_all[nb < 2] = np.inf
        best = d_all.argmin(1); bd = d_all[np.arange(len(cells)), best]
        order = np.argsort(bd - own[cells])
        for c, r, d in zip(cells[order], best[order], bd[order]):
            if d < own[c] and cnt[lab[c]] > 3 and r != lab[c]:
                cnt[lab[c]] -= 1; cnt[r] += 1; lab[c] = r; moved += 1
        if moved == 0:
            break
    return lab


def ward_labels(F, A, Ks, A1=None):
    """Contiguity-constrained Ward tree cut at every K (+ boundary refinement when A1 given) -> {K: labels}."""
    from sklearn.cluster._agglomerative import ward_tree, _hc_cut
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = ward_tree(np.ascontiguousarray(F, np.float64), connectivity=A, n_clusters=None)
    children, n_leaves = out[0], out[2]
    res = {}
    for K in Ks:
        if K >= n_leaves:
            continue
        lab = _hc_cut(K, children, n_leaves).astype(np.int32)
        if A1 is not None:
            lab = refine_boundaries(F, lab, A1)
        res[K] = lab
    return res


def smooth_field(F, A1, n=None):
    """Precision-pooled smoothing: each cell's field replaced by the frame-weighted mean over itself and its queen
    neighbours (radius 1). Applied identically to the observed fields and to every null draw before the Ward tree
    (battery 2026-09-11: raw-cell Ward cut planted blobs on a sloping background; pooling recovers them)."""
    n = np.ones(F.shape[0]) if n is None else np.asarray(n, np.float64)
    W = (A1 + sparse.eye(A1.shape[0], format="csr")).multiply(n[None, :]).tocsr()
    d = np.asarray(W.sum(1)).ravel()
    return np.asarray(W @ F) / np.maximum(d, 1e-9)[:, None]


def boundary_contrast(F, lab, qi, qj):
    """Per region: mean squared feature distance over boundary edges / over interior edges (queen edges)."""
    d2 = ((F[qi] - F[qj]) ** 2).sum(1)
    li, lj = lab[qi], lab[qj]
    K = int(lab.max()) + 1
    inner = li == lj
    s_in = np.bincount(li[inner], weights=d2[inner], minlength=K); n_in = np.bincount(li[inner], minlength=K)
    s_b = np.bincount(li[~inner], weights=d2[~inner], minlength=K) + np.bincount(lj[~inner], weights=d2[~inner], minlength=K)
    n_b = np.bincount(li[~inner], minlength=K) + np.bincount(lj[~inner], minlength=K)
    with np.errstate(divide="ignore", invalid="ignore"):
        bc = (s_b / np.maximum(n_b, 1)) / (s_in / np.maximum(n_in, 1))
    bc[(n_in == 0) | (n_b == 0)] = np.nan
    return bc, n_in, n_b


def best_jaccard(lab_ref, lab_other, mask=None):
    """Per region of lab_ref: best Jaccard against any region of lab_other (over cells in mask)."""
    if mask is not None:
        a, b = lab_ref[mask], lab_other[mask]
    else:
        a, b = lab_ref, lab_other
    Ka, Kb = int(lab_ref.max()) + 1, int(b.max()) + 1 if len(b) else 1
    C = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(Ka, Kb)).toarray()
    na = C.sum(1, keepdims=True); nb = C.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        J = C / (na + nb - C)
    J[np.isnan(J)] = 0
    return J.max(1)


def best_jaccard_any_rung(lab_ref, tree_labels):
    """Per region of lab_ref: best Jaccard against any region at ANY rung of another tree (dict K -> labels;
    -1 = cell absent in that view). A region is reproducible if some cut of the other tree contains it."""
    best = np.zeros(int(lab_ref.max()) + 1)
    for K, other in tree_labels.items():
        m = other >= 0
        if m.sum() == 0:
            continue
        best = np.maximum(best, best_jaccard(lab_ref, other, m))
    return best


def ari_ami(a, b):
    from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
    return float(adjusted_rand_score(a, b)), float(adjusted_mutual_info_score(a, b))


# =============================================================================
# Variogram-matched Gaussian random fields (the smooth-field null)
# =============================================================================
def fit_variograms(gx, gy, F, rng, max_cells=30.0, nlag=16, n_seeds=3000):
    """Per axis: exponential variogram on the cell lattice -> (a cells, nugget c0, partial sill c1)."""
    import s38_environment_axes as S38
    xy = np.stack([gx, gy], 1).astype(np.float64)
    h, g, cnt = S38.variogram(xy, F, rng, n_seeds=n_seeds, max_m=max_cells, min_m=1.0, nlag=nlag)
    pars = []
    for k in range(F.shape[1]):
        rng_, nug = S38.fit_exponential(h, g[:, k], cnt)
        var = float(F[:, k].var())
        if not np.isfinite(rng_) or not np.isfinite(nug):
            rng_, nug = 3.0 * 5.0, 0.5
        a = max(rng_ / 3.0, 0.5)
        c0 = min(max(nug, 0.0), 0.95) * var
        pars.append((a, c0, max(var - c0, 1e-9)))
    return np.asarray(pars), (h, g, cnt)


def grf_draw(gx, gy, pars, rng):
    """Exponential-covariance GRF per axis by circulant embedding on the padded lattice, sampled at the cells."""
    gx = gx - gx.min(); gy = gy - gy.min()          # origin-shifted: the field is stationary; absolute lattice indices
    W = int(gx.max()) + 1; H = int(gy.max()) + 1     # (LV95 km) had made the FFT grid ~60x larger than the extent (15:50 fix)
    P, Q = 2 * W, 2 * H
    ix = np.minimum(np.arange(P), P - np.arange(P)); iy = np.minimum(np.arange(Q), Q - np.arange(Q))
    h = np.sqrt(ix[:, None] ** 2 + iy[None, :] ** 2)
    out = np.empty((len(gx), len(pars)), np.float32)
    for k, (a, c0, c1) in enumerate(pars):
        cov = c1 * np.exp(-h / a)
        lam = np.fft.fft2(cov).real
        lam[lam < 0] = 0
        z = rng.standard_normal((P, Q)) + 1j * rng.standard_normal((P, Q))
        f = np.fft.fft2(np.sqrt(lam) * z).real / np.sqrt(P * Q)
        out[:, k] = f[gx, gy] + rng.standard_normal(len(gx)) * np.sqrt(c0)
    return out


def size_bin(n):
    return np.floor(np.log2(np.maximum(n, 1))).astype(int)


# =============================================================================
# The analysis (shared by battery and real data)
# =============================================================================
def analyse(inp, Ks=KS, n_null=N_NULL, seed=0, log_every=25):
    """inp: dict with
         gx, gy (int arrays, sampled cells), n_cell (frames per cell),
         F (cells x K resid field, anchor view, standardised), F_raw (same, unresidualised),
         halves: {"A": (mask, F_A), "B": (mask, F_B)}  (fields on the same cell index, mask = cells present),
         views: {name: (mask, F_v)} other backbones' views of the same field,
         layers: {name: int array per cell} (optional; -1 = unassigned),
         frame_extras: optional callable(labels) -> DataFrame per region (capture share etc.)
       Returns regions (DataFrame), ladder (DataFrame), cells (DataFrame), null_bc dict, meta."""
    rng = np.random.default_rng(seed)
    gx, gy, F, F_raw = inp["gx"], inp["gy"], inp["F"], inp["F_raw"]
    units = inp.get("units")
    if units is None:                                   # battery / legacy callers: the integer lattice
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v2", "partition"))
        from units import LatticeUnits
        units = LatticeUnits(gx, gy)
    A, qi, qj = units.contiguity(DILATE)
    keep, n_comp = largest_component(A)
    if not keep.all():
        log(f"units: {n_comp} components; keeping the largest ({keep.sum():,} of {len(keep):,} cells)")
    idx = np.flatnonzero(keep)
    remap = -np.ones(len(keep), np.int64); remap[idx] = np.arange(len(idx))
    gx, gy, F, F_raw = gx[idx], gy[idx], F[idx], F_raw[idx]
    units = units.subset(idx)
    A, qi, qj = units.contiguity(DILATE)
    A1, _, _ = units.contiguity(1)
    n_cell = inp["n_cell"][idx]
    Fs, Fs_raw = smooth_field(F, A1, n_cell), smooth_field(F_raw, A1, n_cell)
    t0 = time.time()
    labs = ward_labels(Fs, A, Ks, A1)
    Ks = [K for K in Ks if K in labs]
    log(f"ward tree on {len(gx):,} cells x {F.shape[1]} axes ({time.time() - t0:.0f}s); rungs {Ks}")
    labs_raw = ward_labels(Fs_raw, A, Ks, A1)
    sub = {}
    for name, (mask, Fv) in list(inp["halves"].items()) + list(inp["views"].items()):
        m = mask[idx]
        if m.sum() < 50:
            log(f"view {name}: only {m.sum()} cells — skipped"); continue
        sidx = np.flatnonzero(m)
        uv = units.subset(sidx); Av, _, _ = uv.contiguity(DILATE)
        kv, _ = largest_component(Av)
        sidx = sidx[kv]
        uv = units.subset(sidx); Av, _, _ = uv.contiguity(DILATE)
        Av1, _, _ = uv.contiguity(1)
        lv = ward_labels(smooth_field(Fv[idx][sidx], Av1, n_cell[sidx]), Av, Ks, Av1)
        full = {}
        for K, l in lv.items():
            arr = -np.ones(len(gx), np.int32); arr[sidx] = l; full[K] = arr
        sub[name] = full
        log(f"view {name}: regionalised on {len(sidx):,} cells")
    # ---- smooth-field null ----
    pars, vg = units.variograms(F, rng)                 # (a [m], nugget, partial sill) per axis
    log(f"variograms: practical range median {np.median(pars[:, 0] * 3) / 1000:.1f} km, nugget share median "
        f"{np.median(pars[:, 1] / (pars[:, 1] + pars[:, 2])):.2f}")
    null_bc = {K: [] for K in Ks}      # list of (bc, size) arrays
    t0 = time.time()
    for d in range(n_null):
        G = units.grf_draw(pars, rng)
        G = (G - G.mean(0)) / np.maximum(G.std(0), 1e-9) * F.std(0)
        Gs = smooth_field(G, A1, n_cell)
        ln = ward_labels(Gs, A, Ks, A1)
        for K in Ks:
            bc, n_in, n_b = boundary_contrast(Gs, ln[K], qi, qj)
            sz = np.bincount(ln[K], minlength=K)
            null_bc[K].append(np.stack([bc, sz], 1))
        if (d + 1) % log_every == 0:
            log(f"null draws {d + 1}/{n_null} ({time.time() - t0:.0f}s)")
    for K in Ks:
        null_bc[K] = np.concatenate(null_bc[K], 0)
    # ---- per-region tests ----
    recs, ladder, cells = [], [], pd.DataFrame({"gx": gx, "gy": gy, "n": n_cell})
    layers = {k: v[idx] for k, v in inp.get("layers", {}).items()}
    for K in Ks:
        lab = labs[K]
        cells[f"region_k{K}"] = lab
        bc, n_in, n_b = boundary_contrast(Fs, lab, qi, qj)
        sz = np.bincount(lab, minlength=K)
        nb = null_bc[K]; nb = nb[np.isfinite(nb[:, 0])]
        nbin = size_bin(nb[:, 1]); obin = size_bin(sz)
        q95 = np.full(K, np.nan)
        for r in range(K):
            sel = nbin == obin[r]
            if sel.sum() < 20:                      # widen to neighbouring bins
                sel = np.abs(nbin - obin[r]) <= 1
            if sel.sum() < 20:
                sel = np.ones(len(nb), bool)
            q95[r] = np.quantile(nb[sel, 0], 0.95)
        sharper = np.isfinite(bc) & (bc > q95)
        j = {}
        for name, full in sub.items():
            j[name] = best_jaccard_any_rung(lab, full)
        j_raw = best_jaccard_any_rung(lab, labs_raw)
        jA, jB = j.get("A", np.full(K, np.nan)), j.get("B", np.full(K, np.nan))
        views = [v for v in sub if v not in ("A", "B")]
        jv = np.stack([j[v] for v in views], 1) if views else np.full((K, 0), np.nan)
        split_ok = (jA >= JACCARD_BAR) & (jB >= JACCARD_BAR)
        cross_ok = (jv >= JACCARD_BAR).any(1) if views else np.ones(K, bool)
        capture_ok = j_raw >= JACCARD_BAR
        valid = sharper & split_ok & cross_ok & capture_ok
        zmean = np.stack([F[lab == r].mean(0) for r in range(K)])
        for r in range(K):
            rec = {"K": K, "region": r, "n_cells": int(sz[r]), "n_frames": int(n_cell[lab == r].sum()),
                   "bc": float(bc[r]), "bc_null_q95": float(q95[r]), "sharper_than_smooth": bool(sharper[r]),
                   "jaccard_half_A": float(jA[r]), "jaccard_half_B": float(jB[r]), "split_half_ok": bool(split_ok[r]),
                   "jaccard_raw_vs_resid": float(j_raw[r]), "capture_sensitive": bool(~capture_ok[r]),
                   "cross_backbone_ok": bool(cross_ok[r]), "valid": bool(valid[r]),
                   "n_interior_edges": int(n_in[r]), "n_boundary_edges": int(n_b[r]),
                   "extreme_axes": json.dumps([[int(k), round(float(zmean[r, k]), 2)] for k in np.argsort(-np.abs(zmean[r])) if abs(zmean[r, k]) >= 1.0][:8])}
            for v in views:
                rec[f"jaccard_{v}"] = float(j[v][r])
            for name, arr in layers.items():
                a = arr[lab == r]; a = a[a >= 0]
                rec[f"majority_{name}"] = int(np.bincount(a).argmax()) if len(a) else -1
                rec[f"majority_{name}_share"] = float(np.bincount(a).max() / len(a)) if len(a) else np.nan
            recs.append(rec)
        row = {"K": K, "n_regions": K, "n_valid": int(valid.sum()), "frac_valid": float(valid.mean()),
               "n_sharper": int(sharper.sum()), "n_split_ok": int(split_ok.sum()), "n_cross_ok": int(cross_ok.sum()),
               "n_capture_sensitive": int((~capture_ok).sum()), "cells_valid_frac": float(sz[valid].sum() / sz.sum()),
               "ari_raw_vs_resid": ari_ami(lab, labs_raw[K])[0]}
        if "A" in sub and "B" in sub and K in sub["A"] and K in sub["B"]:
            m = (sub["A"][K] >= 0) & (sub["B"][K] >= 0)
            row["ari_split_half"] = ari_ami(sub["A"][K][m], sub["B"][K][m])[0]
        for v in views:
            if K in sub[v]:
                m = sub[v][K] >= 0
                row[f"ari_{v}"] = ari_ami(lab[m], sub[v][K][m])[0]
        for name, arr in layers.items():
            m = arr >= 0
            row[f"ami_{name}"] = ari_ami(lab[m], arr[m])[1]
        ladder.append(row)
    regions = pd.DataFrame(recs); ladder = pd.DataFrame(ladder)
    ok = ladder[ladder.frac_valid >= 0.5]
    working = int(ok.K.max()) if len(ok) else None
    meta = {"n_cells": int(len(gx)), "n_axes": int(F.shape[1]), "rungs": Ks, "n_null": n_null, "dilate": DILATE,
            "jaccard_bar": JACCARD_BAR, "working_rung": working, "variogram_pars": pars.tolist(),
            "n_components_dropped": int(n_comp - 1), "seed": seed, "code_sha": code_sha()}
    return regions, ladder, cells, null_bc, meta, idx


# =============================================================================
# Battery (synthetic)
# =============================================================================
def _blob(W, H, n_cells, rng, occupied):
    """A contiguous blob of ~n_cells grown by random walk on the free lattice."""
    for _ in range(200):
        x, y = int(rng.integers(5, W - 5)), int(rng.integers(5, H - 5))
        if occupied[x, y]:
            continue
        cells = {(x, y)}; frontier = [(x, y)]
        while len(cells) < n_cells and frontier:
            cx, cy = frontier[int(rng.integers(len(frontier)))]
            dx, dy = [(1, 0), (-1, 0), (0, 1), (0, -1)][int(rng.integers(4))]
            nx_, ny_ = cx + dx, cy + dy
            if 0 <= nx_ < W and 0 <= ny_ < H and not occupied[nx_, ny_] and (nx_, ny_) not in cells:
                cells.add((nx_, ny_)); frontier.append((nx_, ny_))
        if len(cells) >= n_cells * 0.7:
            for c in cells:
                occupied[c] = True
            return np.asarray(sorted(cells))
    raise RuntimeError("blob placement failed")


def _synth(kind, seed, W=120, H=90, K=6, n_planted=12, blob=150, offset=1.5, noise=BATTERY_NOISE, nugget=0.3, rng_cells=8.0):
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(W), np.arange(H), indexing="ij")
    gx, gy = gx.ravel(), gy.ravel()
    keep = rng.random(len(gx)) < 0.9                                  # 10 % unsampled holes
    gx, gy = gx[keep], gy[keep]
    var = 1.0
    pars = np.asarray([(rng_cells / 3.0, nugget * var, (1 - nugget) * var)] * K)
    truth = grf_draw(gx, gy, pars, rng)
    truth = (truth - truth.mean(0)) / truth.std(0)
    planted = np.full(len(gx), -1, np.int32)
    occupied = np.zeros((W, H), bool)
    key = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(gx, gy))}
    if kind in ("A", "C"):
        for p in range(n_planted if kind == "A" else 1):
            cells = _blob(W, H, blob, rng, occupied)
            ii = np.asarray([key[(int(x), int(y))] for x, y in cells if (int(x), int(y)) in key])
            planted[ii] = p
            axes = rng.choice(K, 3, replace=False)
            if kind == "A":
                truth[np.ix_(ii, axes)] += offset * rng.choice([-1, 1], 3)
    def obs(scale=1.0):
        return truth * scale + rng.standard_normal(truth.shape) * noise
    F = obs(); F_raw = F.copy()
    if kind == "C":                     # region carried only by capture: present in the raw field, absent after residualisation
        ii = np.flatnonzero(planted == 0)
        F_raw[ii, :3] += 2.5
    n_cell = np.full(len(gx), 30)
    hA = rng.random(len(gx)) < 0.97; hB = rng.random(len(gx)) < 0.97
    inp = {"gx": gx, "gy": gy, "n_cell": n_cell, "F": F, "F_raw": F_raw,
           "halves": {"A": (hA, obs()), "B": (hB, obs())},
           "views": {"other1": (np.ones(len(gx), bool), obs(0.8)), "other2": (np.ones(len(gx), bool), obs(0.8))},
           "layers": {}}
    return inp, planted


def run_battery(out=None):
    out = out or os.path.join(_HERE, "outputs_synthetic", "content_regions_battery")
    os.makedirs(out, exist_ok=True)
    res = {}
    # A: planted regions recovered (Jaccard >= 0.7 at SOME rung of the ladder — the rung where their scale lives) and valid there
    inp, planted = _synth("A", 1)
    KA = [8, 12, 16, 24, 32, 48, 64]
    regions, ladder, cells, _, meta, idx = analyse(inp, Ks=KA, n_null=40, seed=1, log_every=20)
    pl = planted[idx]
    rec = 0; valid_rec = 0; per_k = {K: 0 for K in meta["rungs"]}; best_j = []
    for p in range(12):
        m = pl == p
        if m.sum() == 0:
            continue
        best = (0.0, None, None)
        for K in meta["rungs"]:
            lab = cells[f"region_k{K}"].to_numpy()
            jb = best_jaccard(np.where(m, 0, 1).astype(np.int32), lab)[0]
            if jb >= 0.7:
                per_k[K] += 1
            if jb > best[0]:
                best = (jb, K, int(np.bincount(lab[m]).argmax()))
        best_j.append(best[0])
        if best[0] >= 0.5:
            rec += 1
            rK = regions[(regions.K == best[1]) & (regions.region == best[2])].iloc[0]
            valid_rec += int(rK.valid)
            fails = [t for t, ok in (("smooth", rK.sharper_than_smooth), ("split", rK.split_half_ok),
                                     ("cross", rK.cross_backbone_ok), ("capture", not rK.capture_sensitive)) if not ok]
            log(f"  planted {p}: best Jaccard {best[0]:.2f} at K={best[1]} region {best[2]} — "
                f"{'valid' if rK.valid else 'fails ' + ','.join(fails)} (BC {rK.bc:.2f} vs null {rK.bc_null_q95:.2f}; "
                f"halves {rK.jaccard_half_A:.2f}/{rK.jaccard_half_B:.2f}; raw {rK.jaccard_raw_vs_resid:.2f})")
    res["A_recovered_of_12"] = rec; res["A_recovered_valid"] = valid_rec; res["A_recovered_per_K"] = per_k
    res["A_best_jaccard"] = [round(float(b), 2) for b in best_j]
    res["A_resolution_median_jaccard"] = float(np.median(best_j))
    res["A_pass"] = bool(rec >= 10 and valid_rec >= 8)
    log(f"battery A: recovered {rec}/12 at their best rung (Jaccard >= 0.5; median {np.median(best_j):.2f} = boundary "
        f"resolution), valid there {valid_rec}; at >= 0.7 per rung {per_k}; ladder n_valid {ladder.n_valid.tolist()}")
    # B: smooth fields — sharper-than-smooth must not over-reject (pooled over six independent fields)
    n_sh, n_tot, aris = 0, 0, []
    for sd_ in range(2, 8):
        inp, _ = _synth("B", sd_)
        regions, ladder, cells, _, meta, idx = analyse(inp, Ks=[8, 16, 32], n_null=30, seed=sd_, log_every=1000)
        n_sh += int(regions.sharper_than_smooth.sum()); n_tot += len(regions)
        aris.append(round(float(ladder.ari_split_half.median()), 2))
    fs = n_sh / n_tot
    res["B_frac_sharper"] = fs; res["B_n"] = [n_sh, n_tot]; res["B_pass"] = bool(fs <= 0.10)
    log(f"battery B: sharper-than-smooth {n_sh}/{n_tot} = {fs:.3f} over six smooth fields (bar 0.10; nominal 0.05); "
        f"split-half ARI medians {aris} (no privileged partition on a smooth field)")
    # C: capture-only region flagged capture-sensitive, never valid
    inp, planted = _synth("C", 3)
    regions, ladder, cells, _, meta, idx = analyse(inp, Ks=[8, 12, 16], n_null=20, seed=3, log_every=20)
    pl = planted[idx]; flagged = True
    m = pl == 0
    for K in (8, 12, 16):
        lab = cells[f"region_k{K}"].to_numpy()
        J = best_jaccard(np.where(m, 0, 1).astype(np.int32), lab)[0]
        r = int(np.bincount(lab[m]).argmax())
        rr = regions[(regions.K == K) & (regions.region == r)].iloc[0]
        log(f"battery C K={K}: capture blob vs residualised regions best Jaccard {J:.2f}; overlapping region raw-vs-resid "
            f"{rr.jaccard_raw_vs_resid:.2f}, capture_sensitive {rr.capture_sensitive}, valid {rr.valid}")
        if J >= 0.5:                                # the blob survives residualisation as a region -> it must be flagged, never valid
            flagged &= bool(rr.capture_sensitive) and not bool(rr.valid)
    res["C_pass"] = bool(flagged)
    res["pass"] = bool(res["A_pass"] and res["B_pass"] and res["C_pass"])
    res["code_sha"] = code_sha(); res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(res, open(os.path.join(out, "battery.json"), "w"), indent=2)
    mp = os.path.join(out, MARKER)
    if res["pass"]:
        json.dump({"verdict": "PASS", "code_sha": res["code_sha"], "time": res["time"]}, open(mp, "w"))
    elif os.path.exists(mp):
        os.remove(mp)
    log(f"battery {'PASS' if res['pass'] else 'FAIL'}: {res}")
    return res["pass"]


def marker_valid():
    mp = os.path.join(_HERE, "outputs_synthetic", "content_regions_battery", MARKER)
    if not os.path.exists(mp):
        return False
    m = json.load(open(mp))
    return m.get("verdict") == "PASS" and m.get("code_sha") == code_sha()


# =============================================================================
# Real data: fields
# =============================================================================
def _parse_day(cd):
    """Capture DAY per frame from the manifest's mixed date formats: ISO strings (apple, expansion, flickr, commons),
    epoch milliseconds (mapillary pano / pano_ch / sequence), month-only 'YYYY-MM' (google) -> None (no day)."""
    cd = cd.astype(str)
    out = np.full(len(cd), None, object)
    is_ms = cd.str.fullmatch(r"\d{12,13}")
    if is_ms.any():
        out[is_ms.to_numpy()] = pd.to_datetime(cd[is_ms].astype(np.int64), unit="ms", errors="coerce").dt.strftime("%Y-%m-%d").to_numpy()
    iso = (~is_ms) & (cd.str.len() >= 10)
    if iso.any():
        # F19 (2026-09-17): pandas infers ONE format from the first element of a mixed series, so whichever ISO style came
        # second ('2019-08-09 13:15:39' Flickr/Commons vs '2020-09-01T09:45:31…' Apple) was coerced to NaT and those frames
        # were split at FRAME level. format="mixed" parses each element on its own.
        out[iso.to_numpy()] = pd.to_datetime(cd[iso].str.slice(0, 19), format="mixed", errors="coerce", utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    return pd.Series(out, index=cd.index)


def _sequence_key(rows):
    """Capture-sequence key = source | day | camera make|model; frames WITHOUT a day (google: month only) or with a
    NaT date carry no drive identity and are split at frame level (their own row) — never pooled into one giant key."""
    from interrogation import io as iio
    m = iio.manifest_cols(["source", "capture_date", "camera_make", "camera_model"], ANCHOR).iloc[rows]
    day = _parse_day(m.capture_date)
    has = day.notna() & (day.astype(str) != "None") & (day.astype(str) != "NaT")
    cam = m.camera_make.fillna("?").astype(str) + "|" + m.camera_model.fillna("?").astype(str)
    key = np.where(has.to_numpy(), (m.source.astype(str) + "|" + day.astype(str) + "|" + cam).to_numpy(),
                   ("row|" + pd.Series(rows).astype(str)).to_numpy())
    codes, uniq = pd.factorize(pd.Series(key))
    h = np.asarray([int(hashlib.sha1(u.encode()).hexdigest()[:8], 16) & 1 for u in uniq], np.int8)
    return codes, h[codes], int(has.sum())


def _draw_rows(seed=20260911):
    """Capped, seeded draw of selector rows per cell (frame_units of s39)."""
    from interrogation import io as iio
    fu = pd.read_parquet(os.path.join(iio.out_dir(ANCHOR), "regional_atoms" + UNITS_SUFFIX, "units", "frame_units.parquet"),
                         columns=["row", "cell", "gx", "gy", "block5", "elevation_m", "zone_k48", "canton", "biogeoregion", "alt_band"])
    rng = np.random.default_rng(seed)
    u = rng.random(len(fu))
    fu["u"] = u
    fu = fu.sort_values(["cell", "u"], kind="stable")
    fu["rank"] = fu.groupby("cell").cumcount()
    n_cell = fu.groupby("cell").size()
    fu = fu[fu["rank"] < CAP_PER_CELL].drop(columns=["u", "rank"]).reset_index(drop=True)
    fu["n_cell_total"] = fu.cell.map(n_cell).astype(np.int64)
    return fu


def _load_axes(frame):
    import s38_environment_axes as S38
    d = os.path.join(S38.out_root(), frame)
    K = FRAME_K[frame]
    A = {v: np.load(os.path.join(d, f"axes_{v}.npy"))[:, :K].astype(np.float32) for v in FRAMES[frame]}
    mu = {v: np.load(os.path.join(d, f"mu_{v}.npy")).astype(np.float32) for v in FRAMES[frame]}
    sd = np.load(os.path.join(d, "score_sd_7b.npy"))[:K].astype(np.float32)
    return A, mu, sd


def _scores_for(v, rows7, A, mu, sd, chunk=100_000):
    """Axis scores of variant v for the given 7B rows (partner rows via the uid alignment); NaN where absent."""
    import s38_environment_axes as S38
    pr = S38.partners([v])[v][rows7] if v != ANCHOR else rows7
    ok = pr >= 0
    S = np.full((len(rows7), A.shape[1]), np.nan, np.float32)
    order = np.argsort(pr[ok]); tgt = np.flatnonzero(ok)[order]; src = pr[ok][order]
    for c0 in range(0, len(src), chunk):
        X = S38.load_view(v, src[c0:c0 + chunk])
        S[tgt[c0:c0 + chunk]] = ((X - mu) @ A) / sd
    return S, ok


def _cell_field(S, cid, X, ok, min_n):
    from element_atlas.ea_common import cell_fields
    m = ok & np.isfinite(S).all(1)
    codes = sparse.csr_matrix(S[m])
    res = cell_fields(codes, cid[m], X[m], step=STEP)
    keep = res["n"] >= min_n
    return res["cells"][keep], res["n"][keep], np.asarray(res["mean_resid"])[keep], np.asarray(res["mean_raw"])[keep], res["r2_within"]


def cmd_fields(a):
    from element_atlas.ea_common import capture_design, load_registration
    from element_atlas import ea02_fields as EA02
    frame = a.frame
    d = frame_dir(frame)
    if os.path.exists(os.path.join(d, "fields.npz")) and not a.force:
        log(f"fields {frame}: exists — skip"); return
    fu = _draw_rows()
    rows7 = fu.row.to_numpy(np.int64); cid = fu.cell.to_numpy(np.int64)
    log(f"fields {frame}: {len(rows7):,} drawn rows over {fu.cell.nunique():,} cells (cap {CAP_PER_CELL})")
    reg = load_registration()
    fac = EA02.capture_factors(ANCHOR, rows7, reg)
    X, names = capture_design(fac, max_levels=int(reg["capture_factors"]["max_levels"]))
    seq, half, n_dated = _sequence_key(rows7)
    log(f"capture design {X.shape[1]} columns; {len(np.unique(seq)):,} sequence keys ({n_dated:,} frames with a capture day, "
        f"{len(rows7) - n_dated:,} split at frame level); half A {int((half == 0).sum()):,} / B {int((half == 1).sum()):,}")
    meta_seq = {"n_keys": int(len(np.unique(seq))), "n_frames_with_day": int(n_dated)}
    out = {"cells_all": np.unique(cid)}
    meta = {"frame": frame, "n_rows": int(len(rows7)), "cap": CAP_PER_CELL, "min_cell_n": MIN_CELL_N, "design": names,
            "views": {}, "sequence_keys": meta_seq, "code_sha": code_sha()}
    if frame == "RAW":
        from interrogation import io as iio
        # pass 1: cell means of the 7B embedding; PCA over cells; pass 2: frame projections -> residualised field
        order = np.argsort(rows7); D = iio.native_dim(ANCHOR)
        cells, inv = np.unique(cid, return_inverse=True)
        M = np.zeros((len(cells), D), np.float64); n = np.bincount(inv, minlength=len(cells)).astype(np.float64)
        for c0 in range(0, len(order), 100_000):
            o = order[c0:c0 + 100_000]
            Xe = iio.load_rows(ANCHOR, rows7[o])
            M += sparse.csr_matrix((np.ones(len(o)), (inv[o], np.arange(len(o)))), shape=(len(cells), len(o))) @ Xe
            if (c0 // 100_000) % 5 == 0:
                log(f"RAW pass 1: {c0 + len(o):,}/{len(order):,}")
        M /= np.maximum(n, 1)[:, None]
        mu = M.mean(0)
        U, s, Vt = np.linalg.svd(M - mu, full_matrices=False)
        P = Vt[:RAW_PCA].T.astype(np.float32)                                   # D x 64
        S = np.empty((len(rows7), RAW_PCA), np.float32)
        for c0 in range(0, len(order), 100_000):
            o = order[c0:c0 + 100_000]
            S[o] = (iio.load_rows(ANCHOR, rows7[o]) - mu.astype(np.float32)) @ P
        sd = S.std(0); S /= sd
        ok = np.ones(len(rows7), bool)
        meta["raw_pca_explained"] = (s[:RAW_PCA] ** 2 / (s ** 2).sum()).sum().item()
        views = {ANCHOR: (S, ok)}
    else:
        A, mu, sd = _load_axes(frame)
        views = {}
        for v in FRAMES[frame]:
            t0 = time.time()
            views[v] = _scores_for(v, rows7, A[v], mu[v], sd)
            log(f"scores {v}: {int(views[v][1].sum()):,} rows present ({time.time() - t0:.0f}s)")
    for v, (S, ok) in views.items():
        cells, n, Fr, Fw, r2 = _cell_field(S, cid, X, ok, MIN_CELL_N)
        out[f"{v}__cells"], out[f"{v}__n"], out[f"{v}__resid"], out[f"{v}__raw"] = cells, n, Fr.astype(np.float32), Fw.astype(np.float32)
        meta["views"][v] = {"n_cells": int(len(cells)), "r2_within_median": float(np.median(r2)), "r2_within_max": float(r2.max())}
        log(f"field {v}: {len(cells):,} cells (>= {MIN_CELL_N}); within-cell capture R² median {np.median(r2):.4f} max {r2.max():.3f}")
    S, ok = views[ANCHOR]
    for h, name in ((0, "A"), (1, "B")):
        m = ok & (half == h)
        cells, n, Fr, Fw, _ = _cell_field(S, cid, X, m, MIN_HALF_N)
        out[f"half{name}__cells"], out[f"half{name}__n"], out[f"half{name}__resid"] = cells, n, Fr.astype(np.float32)
        log(f"half {name}: {len(cells):,} cells (>= {MIN_HALF_N})")
    ca, cb = out["halfA__cells"], out["halfB__cells"]
    common, ia, ib = np.intersect1d(ca, cb, return_indices=True)
    FA, FB = out["halfA__resid"][ia], out["halfB__resid"][ib]
    rel = np.asarray([np.corrcoef(FA[:, k], FB[:, k])[0, 1] for k in range(FA.shape[1])])
    meta["split_half_reliability"] = {"n_common_cells": int(len(common)), "r_median": float(np.median(rel)), "r_min": float(rel.min()),
                                      "r_max": float(rel.max()), "per_axis": rel.round(3).tolist(),
                                      "noise_share_median": float(np.median(1 - rel))}
    log(f"split-half reliability of the cell field over {len(common):,} common cells: r median {np.median(rel):.3f} "
        f"(min {rel.min():.3f}, max {rel.max():.3f}); battery noise {BATTERY_NOISE} ~ noise share {BATTERY_NOISE**2/(1+BATTERY_NOISE**2):.2f}")
    # per-cell layers + capture extras (frame level)
    fu["seq"] = seq
    g = fu.groupby("cell")
    lay = pd.DataFrame({"cell": g.size().index, "n_total": g.n_cell_total.first().to_numpy(), "n_drawn": g.size().to_numpy(),
                        "gx": g.gx.first().to_numpy(), "gy": g.gy.first().to_numpy(), "elev": g.elevation_m.mean().to_numpy(),
                        "zone_k48": g.zone_k48.agg(lambda s: s[s >= 0].mode().iloc[0] if (s >= 0).any() else -1).to_numpy(),
                        "canton": g.canton.agg(lambda s: s[s >= 0].mode().iloc[0] if (s >= 0).any() else -1).to_numpy(),
                        "biogeoregion": g.biogeoregion.agg(lambda s: s[s >= 0].mode().iloc[0] if (s >= 0).any() else -1).to_numpy(),
                        "alt_band": g.alt_band.agg(lambda s: s[s >= 0].mode().iloc[0] if (s >= 0).any() else -1).to_numpy(),
                        "n_blocks5": g.block5.nunique().to_numpy()})
    lay.to_parquet(os.path.join(d, "cell_layers.parquet"), index=False)
    fu[["row", "cell", "block5", "seq"]].to_parquet(os.path.join(d, "frame_draw.parquet"), index=False)
    np.savez(os.path.join(d, "fields.npz"), **out)
    json.dump(meta, open(os.path.join(d, "fields_meta.json"), "w"), indent=2)
    log(f"fields {frame}: written")


# =============================================================================
# Real data: regions
# =============================================================================
def _pole_terms(frame):
    import s38_environment_axes as S38
    p = os.path.join(S38.out_root(), frame, "env_axes_table.parquet")
    if not os.path.exists(p):
        return {}
    t = pd.read_parquet(p)
    return {int(r.axis): (str(r.pos_terms), str(r.neg_terms)) for r in t.itertuples()}


def cmd_regions(a):
    frame = a.frame
    if not marker_valid():
        raise SystemExit(f"[{STEP}] battery marker missing or stale for code sha {code_sha()} — run `battery` first")
    d = frame_dir(frame)
    if os.path.exists(os.path.join(d, "regions.parquet")) and not a.force:
        log(f"regions {frame}: exists — skip"); return
    z = np.load(os.path.join(d, "fields.npz"))
    lay = pd.read_parquet(os.path.join(d, "cell_layers.parquet")).set_index("cell")
    cells = z[f"{ANCHOR}__cells"]
    L = lay.reindex(cells)
    gx, gy = L.gx.to_numpy(np.int64), L.gy.to_numpy(np.int64)
    F, F_raw, n_cell = z[f"{ANCHOR}__resid"], z[f"{ANCHOR}__raw"], L.n_total.to_numpy(np.int64)
    pos = pd.Series(np.arange(len(cells)), index=cells)

    def on_index(cs, Fv):
        m = np.zeros(len(cells), bool); out = np.zeros((len(cells), Fv.shape[1]), np.float32)
        p = pos.reindex(cs); ok = p.notna().to_numpy()
        m[p[ok].to_numpy(np.int64)] = True; out[p[ok].to_numpy(np.int64)] = Fv[ok]
        return m, out
    halves = {h: on_index(z[f"half{h}__cells"], z[f"half{h}__resid"]) for h in ("A", "B")}
    views = {v: on_index(z[f"{v}__cells"], z[f"{v}__resid"]) for v in FRAMES[frame] if v != ANCHOR}
    layers = {k: L[k].fillna(-1).to_numpy(np.int64) for k in ("zone_k48", "canton", "biogeoregion", "alt_band")}
    inp = {"gx": gx, "gy": gy, "n_cell": n_cell, "F": F, "F_raw": F_raw, "halves": halves, "views": views, "layers": layers,
           "units": make_units(cells, gx, gy)}
    regions, ladder, cdf, null_bc, meta, idx = analyse(inp, Ks=KS, n_null=a.n_null, seed=a.seed)
    cdf["cell"] = cells[idx]; cdf["elev"] = L.elev.to_numpy()[idx]
    # frame-level capture extras: top capture-sequence share and source entropy per region
    fd = pd.read_parquet(os.path.join(d, "frame_draw.parquet"))
    from interrogation import io as iio
    src = iio.manifest_cols(["source"], ANCHOR).source.to_numpy()[fd.row.to_numpy()]
    fd["src"] = pd.factorize(src)[0]
    cell_pos = pd.Series(np.arange(len(cdf)), index=cdf.cell.to_numpy())
    fd["ci"] = cell_pos.reindex(fd.cell).to_numpy()
    fd = fd[fd.ci.notna()]; fd["ci"] = fd.ci.astype(int)
    nat = np.bincount(fd.src) / len(fd); H_nat = -(nat[nat > 0] * np.log(nat[nat > 0])).sum()
    extras = []
    for K in meta["rungs"]:
        lab = cdf[f"region_k{K}"].to_numpy()[fd.ci.to_numpy()]
        for r in range(K):
            m = lab == r
            if not m.any():
                extras.append({"K": K, "region": r}); continue
            s = fd.seq.to_numpy()[m]; top = np.bincount(s).max() / m.sum()
            sc = np.bincount(fd.src.to_numpy()[m], minlength=len(nat)) / m.sum(); Hs = -(sc[sc > 0] * np.log(sc[sc > 0])).sum()
            blk = len(np.unique(fd.block5.to_numpy()[m]))
            extras.append({"K": K, "region": r, "top_sequence_share": float(top), "n_sequences": int(len(np.unique(s))),
                           "source_entropy": float(Hs), "source_entropy_national": float(H_nat), "n_eff_blocks5": int(blk),
                           "elev_mean": float(cdf.elev.to_numpy()[cdf[f"region_k{K}"].to_numpy() == r].mean()),
                           "elev_sd": float(cdf.elev.to_numpy()[cdf[f"region_k{K}"].to_numpy() == r].std())})
    regions = regions.merge(pd.DataFrame(extras), on=["K", "region"], how="left")
    regions["single_drive"] = regions.top_sequence_share > 0.5
    regions.loc[regions.single_drive, "valid"] = False
    ladder["n_valid"] = regions.groupby("K").valid.sum().reindex(ladder.K).to_numpy()
    ladder["frac_valid"] = ladder.n_valid / ladder.n_regions
    ok = ladder[ladder.frac_valid >= 0.5]; meta["working_rung"] = int(ok.K.max()) if len(ok) else None
    terms = _pole_terms(frame)
    if terms:
        def name_axes(s):
            return "; ".join(f"axis {k} {'+' if v > 0 else '−'}{abs(v):.1f} ({terms[k][0] if v > 0 else terms[k][1]})" for k, v in json.loads(s) if k in terms)
        regions["extreme_axes_terms"] = regions.extreme_axes.map(name_axes)
    regions.to_parquet(os.path.join(d, "regions.parquet"), index=False)
    ladder.to_parquet(os.path.join(d, "ladder.parquet"), index=False)
    cdf.to_parquet(os.path.join(d, "cells.parquet"), index=False)
    np.savez(os.path.join(d, "null_bc.npz"), **{f"k{K}": v for K, v in null_bc.items()})
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=2)
    write_report(frame, regions, ladder, meta, d)
    log(f"regions {frame}: written; working rung {meta['working_rung']}")


def write_report(frame, regions, ladder, meta, d):
    L = [f"# Content regions — frame {frame} (s44, {time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Cells {meta['n_cells']:,} (largest connected component; {meta['n_components_dropped']} components dropped), "
         f"axes {meta['n_axes']}, smooth-field null draws {meta['n_null']}, Jaccard bar {meta['jaccard_bar']}. "
         f"**Working rung (finest K with ≥ half of regions valid): {meta['working_rung']}.**", "",
         "## Ladder", "", "| K | valid | sharper | split-half ok | cross-backbone ok | capture-sensitive | cells in valid regions | ARI split | " +
         " | ".join(c for c in ladder.columns if c.startswith("ari_") and c not in ("ari_split_half",)) + " | " +
         " | ".join(c for c in ladder.columns if c.startswith("ami_")) + " |",
         "|" + "---|" * (8 + sum(c.startswith("ari_") and c != "ari_split_half" for c in ladder.columns) + sum(c.startswith("ami_") for c in ladder.columns))]
    for r in ladder.itertuples():
        row = [str(r.K), f"{r.n_valid}/{r.n_regions}", str(r.n_sharper), str(r.n_split_ok), str(r.n_cross_ok), str(r.n_capture_sensitive),
               f"{r.cells_valid_frac:.2f}", f"{getattr(r, 'ari_split_half', float('nan')):.2f}"]
        row += [f"{getattr(r, c):.2f}" for c in ladder.columns if c.startswith("ari_") and c != "ari_split_half"]
        row += [f"{getattr(r, c):.2f}" for c in ladder.columns if c.startswith("ami_")]
        L.append("| " + " | ".join(row) + " |")
    W = meta["working_rung"]
    for K in ([W] if W else []) + [k for k in meta["rungs"] if k != W]:
        R = regions[regions.K == K].sort_values("valid", ascending=False)
        L += ["", f"## K = {K}{' (working rung)' if K == W else ''}", "",
              "| region | valid | cells | frames | BC / null q95 | half A / B | " +
              " / ".join(c.replace("jaccard_", "") for c in R.columns if c.startswith("jaccard_") and c not in ("jaccard_half_A", "jaccard_half_B", "jaccard_raw_vs_resid")) +
              " | raw/resid | top seq | elev | zone / canton / biogeo | extreme axes |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in R.itertuples():
            fails = []
            if not r.sharper_than_smooth: fails.append("smooth")
            if not r.split_half_ok: fails.append("split")
            if not r.cross_backbone_ok: fails.append("cross")
            if r.capture_sensitive: fails.append("capture")
            if getattr(r, "single_drive", False): fails.append("single-drive")
            jv = " / ".join(f"{getattr(r, c):.2f}" for c in R.columns if c.startswith("jaccard_") and c not in ("jaccard_half_A", "jaccard_half_B", "jaccard_raw_vs_resid"))
            L.append(f"| {r.region} | {'**valid**' if r.valid else 'fails: ' + ', '.join(fails)} | {r.n_cells} | {r.n_frames:,} | "
                     f"{r.bc:.2f} / {r.bc_null_q95:.2f} | {r.jaccard_half_A:.2f} / {r.jaccard_half_B:.2f} | {jv} | {r.jaccard_raw_vs_resid:.2f} | "
                     f"{getattr(r, 'top_sequence_share', float('nan')):.2f} | {getattr(r, 'elev_mean', float('nan')):.0f}±{getattr(r, 'elev_sd', float('nan')):.0f} | "
                     f"{getattr(r, 'majority_zone_k48', -1)} / {getattr(r, 'majority_canton', -1)} / {getattr(r, 'majority_biogeoregion', -1)} | "
                     f"{getattr(r, 'extreme_axes_terms', r.extreme_axes)} |")
    L += ["", "Tests: sharper = boundary contrast above the 95th quantile of variogram-matched Gaussian random fields (same tree, same K, "
          "same size bin); split = Jaccard ≥ 0.5 against both capture-sequence halves; cross = Jaccard ≥ 0.5 against at least one other "
          "backbone's regionalisation of the same axes; capture = Jaccard raw-vs-residualised < 0.5; single-drive = one capture day × camera "
          "> 50 % of the region's frames. Axes are numbered; the terms are the verbatim pole terms of the environment-axes table."]
    open(os.path.join(d, "report.md"), "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["battery", "fields", "regions"])
    ap.add_argument("--frame", default="F3", choices=list(FRAMES))
    ap.add_argument("--n-null", type=int, default=N_NULL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "battery":
        sys.exit(0 if run_battery() else 1)
    elif a.cmd == "fields":
        cmd_fields(a)
    else:
        cmd_regions(a)


if __name__ == "__main__":
    main()
