#!/usr/bin/env python
"""s35_region_axes — the region-level interpretive frame (prereg
`v2/region_axis_discovery_prereg.md`, REGISTERED 2026-09-02 17:15).

Two lattices, the fit sample only for fitting (200,000 frames; the ONLY subsample):
  4x4  four views joined by uid x cell — ViT-L aligned 8x8 pooled 2x2 (1024-d) + the three
       Layer-A sidecars 7B / AIM / V-JEPA2 (256-d projected). MAXVAR MCCA + the registered
       CLS dimension rule (`s32_axis_discovery.discover`, imported — never re-implemented):
       stepwise-deflated 5 km-block permutation null, HALF-vs-FULL subspace containment,
       in-sample + held-out pairwise floors; K as a CURVE (0.8 = operating convention).
  8x8  ViT-L aligned only (user decision Q2): the single-view REPRODUCIBILITY rule (s31-B):
       PCA on two disjoint 5 km-block halves; component k reproducible iff the mean canonical
       cosine between half-A and half-B top-k score subspaces >= bar; K(bar) curve; the
       shipped projector = full-fit PCA truncated at K(0.8). The 7B fit-sample 8x8 is a
       REPORTED two-view cross-check, never part of the frame.
Both lattices in two variants: RAW (default the atlas consumes; `layout` badge = cell-index
R^2 >= 0.5, never filtered) and CELL-CENTERED (per-cell corpus mean subtracted).
Reported, no gate: 8x8<->4x4 map (pooling is linear), CLS-frame containment both directions
(held-out blocks), per-source / per-image_type score distributions.

Battery FIRST (`battery`): (a) 4-view and 2-view planted truth, (a') single-view planted
truth + pure noise -> K = 0, (b) nested rows frame c cell c block with a planted position
factor: block null at lambda ~ 1 and the layout badge fires only on the position factor,
(c) containment R^2 ~ 1 / ~ 0, (d) pool-then-project == project-then-pool. Marker
`outputs_synthetic/region_axis_battery/REGION_AXIS_BATTERY_CERTIFIED.marker` (module-sha
pinned); `gather`/`derive`/`score` REFUSE without it and without
`PATCH_STREAM_CERTIFIED.marker`. Standalone, NOT in run_pipeline.STEPS. CPU (covariance
path; the views are fp16 memmaps written by `gather`).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(R, "scripts/archive_ingestion"))
import s32_axis_discovery as S32                       # noqa: E402  (certified instrument)

BATTERY_DIR = os.path.join(HERE, "outputs_synthetic", "region_axis_battery")
MARKER = os.path.join(BATTERY_DIR, "REGION_AXIS_BATTERY_CERTIFIED.marker")
OUT_META = os.path.join(HERE, "outputs_v2_vitl")
STREAM_MARKER = os.path.join(OUT_META, "PATCH_STREAM_CERTIFIED.marker")
SAMPLE_7B_INDEX = os.path.join(OUT_META, "patch_sample_7b_index.json")
OUT = os.path.join(OUT_META, "region_axes")
CLS_AXES = os.path.join(HERE, "outputs_v2_7b/axis_discovery/axes_7b_v2.npy")
CLS_REPORT = os.path.join(HERE, "outputs_v2_7b/axis_discovery/discovery_report.json")
MANIFEST = os.path.join(HERE, "outputs_v2_7b/manifest.parquet")
LAYER_A = {"7b": os.path.join(R, "training_data_v2_7b"),
           "aim": os.path.join(R, "training_data_v2_aim"),
           "vjepa2": os.path.join(R, "training_data_v2_vjepa2")}
BLOCK_M = 5000                # user decision Q1: 5 km blocks (500 m = reported sensitivity)
BAR_GRID = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5]
OPERATING_BAR = 0.8
LAYOUT_R2 = 0.5
SEED = 20260902


def log(m):
    print(f"[s35 {time.strftime('%H:%M:%S')}] {m}", flush=True)


def module_sha():
    return hashlib.sha1(open(__file__, "rb").read()).hexdigest()


# =============================================================================
# Single-view reproducibility rule (8x8; s31-B machinery)
# =============================================================================
def pca_axes(X, k_max, chunk=65536):
    """Top-k_max PCA loadings (d, k) + eigenvalues via the covariance path (chunked; X may
    be an fp16 memmap). Returns (mu, V, eigvals)."""
    n, d = X.shape
    mu = np.zeros(d, np.float64)
    for s in range(0, n, chunk):
        mu += X[s:s + chunk].astype(np.float64).sum(0)
    mu /= n
    C = np.zeros((d, d), np.float64)
    for s in range(0, n, chunk):
        B = X[s:s + chunk].astype(np.float64) - mu
        C += B.T @ B
    C /= max(n - 1, 1)
    w, V = np.linalg.eigh(C)
    o = np.argsort(w)[::-1][:k_max]
    return mu, V[:, o], w[o]


def cancor(A, B, reduce=np.mean):
    """Canonical correlations between the column spaces of A and B (n x k), reduced by
    `reduce` — mean (the s31 report statistic) or MIN (cos of the largest principal angle;
    the sequential rule uses MIN: the battery showed the mean over-counts, K 16 vs 12
    planted, because k perfect dims dilute one unreproducible one)."""
    Qa, _ = np.linalg.qr(A - A.mean(0))
    Qb, _ = np.linalg.qr(B - B.mean(0))
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return float(reduce(np.clip(s, 0, 1)))


def project(X, mu, V, chunk=262144):
    out = np.empty((len(X), V.shape[1]), np.float32)
    for s in range(0, len(X), chunk):
        out[s:s + chunk] = ((X[s:s + chunk].astype(np.float32) - mu.astype(np.float32)) @ V.astype(np.float32))
    return out


def repro_discover(X, blocks, k_max=64, seed=SEED, n_eval=200_000, stab_margin=3):
    """Single-view reproducibility: PCA on two disjoint block halves; c_k = mean canonical
    cos between the half-A and half-B top-k SCORE subspaces on a common evaluation set of
    rows (seeded, block-stratified draw from all rows); K(bar) = largest contiguous prefix
    with c_j >= bar for all j <= k. Shipped projector = full-fit PCA truncated at K(0.8)."""
    rng = np.random.default_rng(seed)
    blocks = np.asarray(blocks)
    uniq = np.unique(blocks)
    hb = rng.permutation(uniq)
    ha = np.isin(blocks, hb[:len(uniq) // 2])
    ia, ib = np.flatnonzero(ha), np.flatnonzero(~ha)
    mu_a, Va, _ = pca_axes(X[ia], k_max)
    mu_b, Vb, _ = pca_axes(X[ib], k_max)
    mu, V, ev = pca_axes(X, k_max)
    ev_all = ev
    ie = np.sort(rng.choice(len(X), size=min(n_eval, len(X)), replace=False))
    Sa, Sb, Sf = project(X[ie], mu_a, Va), project(X[ie], mu_b, Vb), project(X[ie], mu, V)
    # Amendment 2 (2026-09-05, data-forced): HALF-vs-FULL CONTAINMENT with margin — the shipped
    # full-fit top-k score span must lie inside EACH half's top-(k+margin) span (min canonical cos);
    # a plain half-A/half-B top-k comparison collapses at near-tied eigenvalues (measured: ratio
    # 1.009 at 8/9 -> min cos 0.08 at k=8, 0.905 at k=9), the ordering-jitter failure the CLS rule
    # already guards against (s32 Amendments 2+4, stab_margin 3).
    def contain(k):
        kh = min(k + stab_margin, k_max)
        return min(cancor(Sf[:, :k], Sa[:, :kh], np.min), cancor(Sf[:, :k], Sb[:, :kh], np.min))
    curve = [contain(k) for k in range(1, k_max + 1)]
    curve_halfhalf_min = [cancor(Sa[:, :k], Sb[:, :k], np.min) for k in range(1, k_max + 1)]
    curve_mean = [cancor(Sa[:, :k], Sb[:, :k], np.mean) for k in range(1, k_max + 1)]

    def prefix(bar):
        K = 0
        for k, c in enumerate(curve, 1):
            if c >= bar:
                K = k
            else:
                break
        return K
    k_curve = {str(b): prefix(b) for b in BAR_GRID}
    K = k_curve[str(OPERATING_BAR)]
    rep = {"rule": "single-view reproducibility: HALF-vs-FULL containment — min canonical cos between the full-fit "
                   f"top-k score span and each half's top-(k+{stab_margin}) span (Amendment 2; margin absorbs near-tie ordering jitter)",
           "repro_curve_min": curve, "repro_curve_halfhalf_min_reported": curve_halfhalf_min,
           "repro_curve_mean_reported": curve_mean, "K_curve": k_curve, "K": K, "k_max": k_max, "stab_margin": stab_margin,
           "ceiling_reached": bool(K >= k_max), "n": int(len(X)), "n_blocks": int(len(uniq)),
           "n_half_a": int(ia.size), "n_half_b": int(ib.size), "n_eval": int(ie.size),
           "eigvals": ev_all.tolist(),
           "explained_frac_topK": float(ev_all[:K].sum() / max(ev_all.sum(), 1e-12)) if K else 0.0}
    return K, (mu, V), rep


# =============================================================================
# Nested-row null (battery-forced amendment, 2026-09-02): block-permute FRAMES and shuffle
# the CELL ORDER within each frame in the permuted views. A plain block permutation keeps
# every frame's cells in order, so a per-cell position factor is invariant under it and the
# null saturates (battery: null95 2.98 of max 3 -> nothing certifiable past component 1).
# The cell shuffle keeps rows of one frame together (within-frame dependence preserved)
# while breaking the cross-view alignment of position — which is then tested like any
# other shared structure (and badged `layout`, never filtered).
# =============================================================================
def _use_gpu():
    if os.environ.get("S35_GPU", "0") != "1":
        return False
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _top_eig_from_cross(Rs, dims):
    off = np.concatenate([[0], np.cumsum(dims)]).astype(int)
    M = np.eye(off[-1], dtype=np.float64)
    for (i, j), Rij in Rs.items():
        M[off[i]:off[i + 1], off[j]:off[j + 1]] = Rij
        M[off[j]:off[j + 1], off[i]:off[i + 1]] = Rij.T
    return float(np.linalg.eigvalsh(M)[-1])


def nested_null_factory(cells_per_frame):
    def deflated_null_nested(Zd, blocks, n_perm, rng):
        order_of, by_size = S32._blocks_index(blocks)
        n = len(blocks)
        assert n % cells_per_frame == 0, "rows must be frame-major with a constant cell count"
        nf = n // cells_per_frame
        tops = np.empty(n_perm, dtype=np.float64)

        n_bad = [0]

        def perm_once():
            for attempt in range(8):
                perm = S32._block_perm(order_of, by_size, rng, n)
                bad0 = np.flatnonzero((perm < 0) | (perm >= n))
                out = rng.permuted(perm.reshape(nf, cells_per_frame), axis=1).reshape(-1)
                bad1 = np.flatnonzero((out < 0) | (out >= n))
                if bad0.size == 0 and bad1.size == 0:
                    return out
                # rare host-side corruption of the permutation (seen 2026-09-05, ~1 in 1e4 draws:
                # values like 7.2e16 where a row index belongs) — log provenance and redraw
                n_bad[0] += 1
                src = "block_perm" if bad0.size else "cell_shuffle"
                pos = (bad0 if bad0.size else bad1)[:5]
                vals = (perm if bad0.size else out)[pos]
                log(f"  null: corrupt permutation ({src}) — {bad0.size + bad1.size} bad entries, e.g. pos {pos.tolist()} "
                    f"vals {vals.tolist()} (n {n}); redraw {attempt + 1}")
                try:                                   # citable event log (host single-bit flips, 2026-09-05)
                    with open(os.path.join(OUT_META, "host_bitflip_events.jsonl"), "a") as fh:
                        fh.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": "s35 null", "source": src,
                                             "n_bad": int(bad0.size + bad1.size), "pos": pos.tolist(), "vals": [int(v) for v in vals],
                                             "n": int(n), "pid": os.getpid()}) + "\n")
                except Exception:
                    pass
            raise RuntimeError("permutation corrupt 8 times in a row")
        if not _use_gpu():
            for p in range(n_perm):
                Zp = [Zd[0]] + [Z[perm_once()] for Z in Zd[1:]]
                tops[p] = S32.concat_top_eig(Zp)
            return tops
        # GPU path (identical statistic): views resident on the GPU in fp16, permutation
        # gather on the GPU, cross blocks accumulated in fp32 over row chunks
        import torch
        import torch.nn.functional as Fnn
        dev = torch.device("cuda")
        # Rows are PADDED to a multiple of 8 columns (zeros): torch's vectorized fp16 gather kernel
        # asserted intermittently on 255-wide views (a deflated null direction) — rows of 255 halfs
        # are not 16-byte aligned (device-side asserts at k = 1/27/44/60 on both cards, never on the
        # 256-wide raw variant; the permutation itself verified clean 1,500x). Zero columns add zero
        # cross blocks and cannot change the top MAXVAR eigenvalue (accumulation slices them off).
        m, dims = len(Zd), [Z.shape[1] for Z in Zd]
        # host-data integrity check (single high-byte writes were seen in fresh int64 arrays in this
        # process): a hit on the whitened views would show as non-finite or absurd magnitudes
        for vi, Z in enumerate(Zd):
            if not np.isfinite(Z).all() or float(np.abs(Z).max()) > 1e4:
                log(f"  null: WARNING whitened view {vi} has non-finite/absurd entries (max {float(np.nanmax(np.abs(Z))):.3g}) — host memory integrity suspect")
        G = []
        for Z in Zd:
            pad = (-Z.shape[1]) % 8
            Zp = np.ascontiguousarray(np.pad(Z, ((0, 0), (0, pad))) if pad else Z)
            G.append(torch.from_numpy(Zp).to(dev, torch.float16))
        chunk = 1 << 17                                  # small fp32 temporaries: the card is shared
        pin = torch.empty(n, dtype=torch.int64).pin_memory()
        p = 0
        while p < n_perm:
            try:
                P = [None]
                for _ in range(m - 1):
                    pm = np.ascontiguousarray(perm_once())
                    # upload through a persistent PINNED buffer with explicit synchronization: the pure-numpy
                    # generator is clean over 20k draws, so the host-side garbage (seen only inside the CUDA
                    # process) is a late async transfer landing in freed, reused pageable memory
                    pin.copy_(torch.from_numpy(pm))
                    t = torch.empty(n, dtype=torch.int64, device=dev)
                    t.copy_(pin, non_blocking=False)
                    torch.cuda.synchronize()
                    lo, hi = int(t.min()), int(t.max())               # guard: the gather kernel asserted on
                    if lo < 0 or hi >= n or t.numel() != n:            # indices that are valid on the host
                        raise RuntimeError(f"index tensor corrupt after upload: min {lo} max {hi} n {n} "
                                           f"(host min {pm.min()} max {pm.max()})")
                    P.append(t)
                Rs = {(i, j): torch.zeros(dims[i], dims[j], device=dev, dtype=torch.float32)
                      for i in range(m) for j in range(i + 1, m)}
                for s0 in range(0, n, chunk):
                    sl = slice(s0, min(n, s0 + chunk))
                    # row gather via F.embedding (a different kernel from the vectorized index gather,
                    # which asserted on host-valid indices in this torch nightly)
                    Zc = [G[0][sl, :dims[0]].float()] + \
                         [Fnn.embedding(P[v][sl], G[v])[:, :dims[v]].float() for v in range(1, m)]
                    for (i, j), R in Rs.items():
                        R.addmm_(Zc[i].T, Zc[j])
                torch.cuda.synchronize()
                cross = {k: (R / (n - 1)).double().cpu().numpy().copy() for k, R in Rs.items()}
                torch.cuda.synchronize()
                tops[p] = _top_eig_from_cross(cross, dims)
                p += 1
            except torch.cuda.OutOfMemoryError:          # a co-tenant burst: free, wait, retry the same permutation
                del P, Rs
                torch.cuda.empty_cache()
                log("  GPU null: CUDA OOM (shared card) — retrying this permutation in 60 s")
                time.sleep(60)
        del G, pin
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if n_bad[0]:
            log(f"  null: {n_bad[0]} corrupt permutation draw(s) redrawn in this call")
        return tops
    return deflated_null_nested


def discover_nested(views, blocks, cells_per_frame, **kw):
    """`s32.discover` (the certified rule, verbatim) under the nested-row null. The null is
    swapped for the duration of the call only; s32 itself is never edited."""
    orig = S32.deflated_null
    S32.deflated_null = nested_null_factory(cells_per_frame)
    try:
        return S32.discover(views, blocks, **kw)
    finally:
        S32.deflated_null = orig


# =============================================================================
# Position / containment / pooling
# =============================================================================
def position_r2(scores, cell):
    """One-way R^2 of each score column on cell index (n, K) x (n,) -> (K,)."""
    cell = np.asarray(cell)
    cells = np.unique(cell)
    tot = ((scores - scores.mean(0)) ** 2).sum(0)
    between = np.zeros(scores.shape[1])
    for c in cells:
        m = cell == c
        between += m.sum() * (scores[m].mean(0) - scores.mean(0)) ** 2
    return between / np.maximum(tot, 1e-12)


def cell_means(X, cell, n_cells, chunk=262144):
    """Per-cell corpus mean (n_cells, d) — the fixed linear operator of the cell-centered
    variant (fitted on the fit sample)."""
    d = X.shape[1]
    S = np.zeros((n_cells, d), np.float64)
    cnt = np.zeros(n_cells)
    cell = np.asarray(cell)
    for s in range(0, len(X), chunk):
        B = X[s:s + chunk].astype(np.float64)
        c = cell[s:s + chunk]
        np.add.at(S, c, B)
        np.add.at(cnt, c, 1)
    return (S / np.maximum(cnt, 1)[:, None]).astype(np.float32)


def containment(cls_scores, region_mean_scores, blocks, seed=SEED, n_folds=5):
    """Held-out-block linear R^2 in both directions + canonical correlations.
    cls_scores (n_frames, Kc), region_mean_scores (n_frames, Kr), blocks (n_frames,)."""
    rng = np.random.default_rng(seed)
    blocks = np.asarray(blocks)
    uniq = rng.permutation(np.unique(blocks))
    fold_of = {b: i % n_folds for i, b in enumerate(uniq)}
    fold = np.array([fold_of[b] for b in blocks])

    def r2_dir(Xs, Y):
        pred = np.zeros_like(Y)
        for f in range(n_folds):
            tr, te = fold != f, fold == f
            A = np.c_[Xs[tr], np.ones(tr.sum())]
            W, *_ = np.linalg.lstsq(A, Y[tr], rcond=None)
            pred[te] = np.c_[Xs[te], np.ones(te.sum())] @ W
        ss_res = ((Y - pred) ** 2).sum(0)
        ss_tot = ((Y - Y.mean(0)) ** 2).sum(0)
        return 1 - ss_res / np.maximum(ss_tot, 1e-12)
    return {"r2_cls_from_region_means": r2_dir(region_mean_scores, cls_scores).tolist(),
            "r2_region_from_cls": r2_dir(cls_scores, region_mean_scores).tolist(),
            "canonical_corrs": np.linalg.svd(
                np.linalg.qr(cls_scores - cls_scores.mean(0))[0].T
                @ np.linalg.qr(region_mean_scores - region_mean_scores.mean(0))[0],
                compute_uv=False).tolist(),
            "n_frames": int(len(blocks)), "n_folds": n_folds}


def pool_8_to_4(T8):
    """(n, 64, d) -> (n, 16, d) exact 2x2 means (== Layer-A 4x4 from 8x8)."""
    n, _, d = T8.shape
    return T8.reshape(n, 4, 2, 4, 2, d).mean((2, 4)).reshape(n, 16, d)


# =============================================================================
# Battery
# =============================================================================
def gen_views(n, dims, k_shared, n_private, noise=0.10, seed=0, scales=None):
    """s32.gen_three_views generalized to any number of views (same generator)."""
    rng = np.random.default_rng(seed)
    if scales is None:
        scales = 1.0 / np.sqrt(np.arange(1, k_shared + 1))
    L = rng.standard_normal((n, k_shared)) * scales
    views, true_axes = [], []
    for d in dims:
        Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
        M, P = Q[:, :k_shared], Q[:, k_shared:k_shared + n_private]
        cp = rng.standard_normal((n, n_private))
        X = L @ M.T + 0.8 * cp @ P.T + noise * rng.standard_normal((n, d))
        views.append(X.astype(np.float32)); true_axes.append(M)
    return views, true_axes, L


def gen_nested(n_frames=1500, cells=16, k_frame=6, k_cell=4, dims=(64, 64, 48), noise=0.10,
               seed=0, frames_per_block=25):
    """Rows = frame x cell. Latents: frame latent (shared by all cells of a frame, shared
    across views), per-row private, a planted POSITION factor (deterministic per cell,
    shared across views), noise. Blocks group frames (frame c block)."""
    rng = np.random.default_rng(seed)
    n = n_frames * cells
    frame = np.repeat(np.arange(n_frames), cells)
    cell = np.tile(np.arange(cells), n_frames)
    Lf = (rng.standard_normal((n_frames, k_frame)) / np.sqrt(np.arange(1, k_frame + 1)))[frame]
    pos = np.eye(cells)[cell][:, :cells - 1] - 1.0 / cells         # position factor (rank cells-1)
    pos = pos @ np.linalg.qr(rng.standard_normal((cells - 1, cells - 1)))[0][:, :3] * 4.0   # unit-ish std
    views, true_frame_axes = [], []
    for d in dims:
        Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
        M, Ppos, Ppriv = Q[:, :k_frame], Q[:, k_frame:k_frame + 3], Q[:, k_frame + 3:k_frame + 3 + k_cell]
        priv = rng.standard_normal((n, k_cell))
        X = Lf @ M.T + pos @ Ppos.T + 0.8 * priv @ Ppriv.T + noise * rng.standard_normal((n, d))
        views.append(X.astype(np.float32)); true_frame_axes.append(M)
    blocks = frame // frames_per_block
    return views, true_frame_axes, blocks, cell, {"k_frame": k_frame, "k_pos": 3, "pos": pos}


def run_battery():
    os.makedirs(BATTERY_DIR, exist_ok=True)
    res, gates = {}, {}
    n = 6000
    blocks = np.arange(n) // 200
    # (a) four views + two views, planted K_true = 12
    for m, dims in (("4view", (96, 96, 64, 64)), ("2view", (96, 64))):
        views, true_axes, _ = gen_views(n, dims, 12, 6, seed=0)
        K, axes, rep = S32.discover(views, blocks, ranks=(32, 64), n_perm=100)
        Q, _ = np.linalg.qr(true_axes[0])
        incl = [float(np.linalg.norm(Q.T @ axes[0][:, k])) for k in range(max(K, 1))]
        rng = np.random.default_rng(9)
        iv = [rng.standard_normal((n, d)).astype(np.float32) for d in dims]
        K0, _, _ = S32.discover(iv, blocks, ranks=(32, 64), n_perm=100)
        res[f"a_{m}"] = {"K_true": 12, "K_found": int(K), "min_subspace_alignment": float(min(incl)) if K else 0.0,
                         "K_curve": rep["K_curve"], "K_independent": int(K0)}
        gates[f"a_{m}_dimension_exact"] = K == 12
        gates[f"a_{m}_axes_in_planted_subspace"] = (float(min(incl)) if K else 0.0) >= 0.9
        gates[f"a_{m}_negative_control_zero"] = K0 == 0
        log(f"(a) {m}: K {K}/12, align {min(incl) if K else 0:.3f}, independent {K0}")
    # (a') single-view reproducibility, planted K_true = 12 in d = 96; pure noise -> 0
    rng = np.random.default_rng(1)
    Lt = rng.standard_normal((n, 12)) * np.linspace(3.0, 1.2, 12)
    M = np.linalg.qr(rng.standard_normal((96, 96)))[0][:, :12]
    X1 = (Lt @ M.T + 0.35 * rng.standard_normal((n, 96))).astype(np.float32)
    K1, (mu1, V1), rep1 = repro_discover(X1, blocks, k_max=40, n_eval=n)
    Q, _ = np.linalg.qr(M)
    align1 = float(min(np.linalg.norm(Q.T @ V1[:, k]) for k in range(max(K1, 1))))
    Xn = rng.standard_normal((n, 96)).astype(np.float32)
    Kn, _, repn = repro_discover(Xn, blocks, k_max=40, n_eval=n)
    # near-tie: two planted latents with EQUAL scale (ordering jitter between halves) inside 12
    sc = np.linspace(3.0, 1.2, 12); sc[7] = sc[8]
    Lt2 = rng.standard_normal((n, 12)) * sc
    X2 = (Lt2 @ M.T + 0.35 * rng.standard_normal((n, 96))).astype(np.float32)
    K2, (_mu2, V2), rep2 = repro_discover(X2, blocks, k_max=40, n_eval=n)
    align2 = float(min(np.linalg.norm(Q.T @ V2[:, k]) for k in range(max(K2, 1))))
    res["a1_near_tie"] = {"K_true": 12, "K_found": int(K2), "min_alignment": align2, "K_curve": rep2["K_curve"],
                          "halfhalf_min_head": rep2["repro_curve_halfhalf_min_reported"][:12]}
    gates["a1_near_tie_dimension_exact"] = K2 == 12
    gates["a1_near_tie_axes_in_planted_subspace"] = align2 >= 0.9
    log(f"(a') near-tie: K {K2}/12, align {align2:.3f}, half-half min at the tie {rep2['repro_curve_halfhalf_min_reported'][7]:.3f}")
    res["a1_single_view"] = {"K_true": 12, "K_found": int(K1), "min_alignment": align1,
                             "K_curve": rep1["K_curve"], "repro_curve_head": rep1["repro_curve_min"][:16],
                             "K_noise": int(Kn), "noise_curve_head": repn["repro_curve_min"][:6]}
    gates["a1_dimension_exact"] = K1 == 12
    gates["a1_axes_in_planted_subspace"] = align1 >= 0.9
    gates["a1_noise_zero"] = Kn == 0
    log(f"(a') single-view: K {K1}/12, align {align1:.3f}, noise K {Kn}")
    # (b) nested rows: block null ~ 1, layout badge only on the position factor
    views, true_frame_axes, nb, cell, meta = gen_nested(seed=2)
    cells = len(np.unique(cell))
    Kb, axes_b, repb = discover_nested(views, nb, cells, ranks=(32, 48), n_perm=100)
    # the plain block null on the same data, for the record (saturates on position)
    _, _, rep_plain = S32.discover(views, nb, ranks=(32, 48), n_perm=100)
    null95 = [c["deflated_null95"] for c in repb["per_component"]]
    scores_b = views[0] @ axes_b[0][:, :max(Kb, 1)]
    r2 = position_r2(scores_b, cell)
    # MCCA components are rotation-ambiguous inside the (near-degenerate) shared subspace,
    # so the badge is tested at SUBSPACE level: canonical variates are ~unit-variance and
    # ~uncorrelated, so sum_k R^2_k ~= rank of the planted position factor (3) and the
    # position factor must lie inside the recovered score span (min canonical cos >= 0.9).
    # the planted 3-d position factor must lie inside the recovered score span (MIN canonical cos)
    pos_cc = cancor(scores_b, meta["pos"], np.min) if Kb else 0.0
    res["b_nested"] = {"K_found": int(Kb), "K_planted_shared": meta["k_frame"] + meta["k_pos"],
                       "deflated_null95_head": null95[:6],
                       "position_r2_per_component": r2.tolist(), "position_r2_sum": float(r2.sum()),
                       "n_layout_badged": int((r2 >= LAYOUT_R2).sum()),
                       "position_in_score_span_cancor": float(pos_cc)}
    # cell-centered variant under the same nested null: frame latents only
    Xc = [v - cell_means(v, cell, cells)[cell] for v in views]
    Kc, _, repc = discover_nested(Xc, nb, cells, ranks=(32, 48), n_perm=100)
    null95_c = [c["deflated_null95"] for c in repc["per_component"]]
    res["b_nested"].update({"K_found_cell_centered": int(Kc), "K_planted_frame": meta["k_frame"],
                            "deflated_null95_head_cell_centered": null95_c[:6],
                            "plain_block_null95_head_for_record": [c["deflated_null95"] for c in rep_plain["per_component"]][:3],
                            "plain_block_null_K": int(rep_plain["K"])})
    gates["b_raw_recovers_frame_plus_position"] = Kb == meta["k_frame"] + meta["k_pos"]
    gates["b_position_r2_sum_is_rank"] = bool(abs(float(r2.sum()) - meta["k_pos"]) <= 0.5)
    gates["b_position_in_score_span"] = bool(pos_cc >= 0.9)
    gates["b_cell_centered_recovers_frame_only"] = Kc == meta["k_frame"]
    gates["b_cell_centered_null_near_one"] = bool(0.8 <= float(np.median(null95_c[:6])) <= 1.6)
    gates["b_raw_null_near_one"] = bool(0.8 <= float(np.median(null95[:6])) <= 1.6)
    log(f"(b) nested: K {Kb} (planted shared {meta['k_frame']}+{meta['k_pos']}), null95 head "
        f"{[round(x, 3) for x in null95[:4]]}, badged {int((r2 >= LAYOUT_R2).sum())}, r2 sum {r2.sum():.2f}, "
        f"pos cancor {pos_cc:.3f}; cell-centered K {Kc}, null95 head {[round(x, 3) for x in null95_c[:4]]}")
    # (b'') GPU null path == CPU null path (same permutations -> same statistic) when available
    if _use_gpu():
        Zd = [np.random.default_rng(5).standard_normal((2400, 12)).astype(np.float32) for _ in range(3)]
        f = nested_null_factory(16)
        os.environ["S35_GPU"] = "0"; t_cpu = f(Zd, np.arange(2400) // 160, 5, np.random.default_rng(7))
        os.environ["S35_GPU"] = "1"; t_gpu = f(Zd, np.arange(2400) // 160, 5, np.random.default_rng(7))
        res["b_gpu_null_identity_maxdiff"] = float(np.abs(t_cpu - t_gpu).max())
        gates["b_gpu_null_identity"] = bool(np.abs(t_cpu - t_gpu).max() < 1e-3)
    # (c) containment
    rng = np.random.default_rng(3)
    nf = 4000
    fb = np.arange(nf) // 40
    Rm = rng.standard_normal((nf, 10)).astype(np.float32)
    Wc = rng.standard_normal((10, 6))
    cls_lin = (Rm @ Wc + 0.05 * rng.standard_normal((nf, 6))).astype(np.float32)
    cls_ind = rng.standard_normal((nf, 6)).astype(np.float32)
    c_lin, c_ind = containment(cls_lin, Rm, fb), containment(cls_ind, Rm, fb)
    res["c_containment"] = {"r2_linear": c_lin["r2_cls_from_region_means"],
                            "r2_independent": c_ind["r2_cls_from_region_means"]}
    gates["c_linear_r2_high"] = bool(min(c_lin["r2_cls_from_region_means"]) >= 0.95)
    gates["c_independent_r2_low"] = bool(max(c_ind["r2_cls_from_region_means"]) <= 0.05)
    log(f"(c) containment: linear min R2 {min(c_lin['r2_cls_from_region_means']):.3f}, "
        f"independent max R2 {max(c_ind['r2_cls_from_region_means']):.3f}")
    # (d) pooling / projection commute
    T8 = rng.standard_normal((5, 64, 32)).astype(np.float32)
    P = rng.standard_normal((32, 7)).astype(np.float32)
    d_err = float(np.abs(pool_8_to_4(T8) @ P - pool_8_to_4(T8 @ P)).max())
    res["d_pool_project_commute_maxerr"] = d_err
    gates["d_pool_project_commute"] = d_err < 1e-5
    res["gates"] = gates
    res["verdict"] = "PASS" if all(gates.values()) else "FAIL"
    for g, v in gates.items():
        log(f"gate {g}: {'PASS' if v else 'FAIL'}")
    log(f"battery verdict: {res['verdict']}")
    json.dump(res, open(os.path.join(BATTERY_DIR, "battery_report.json"), "w"), indent=1, default=float)
    if res["verdict"] == "PASS":
        json.dump({"verdict": "PASS", "module_sha1": module_sha(), "s32_sha1": S32.marker_valid() and
                   json.load(open(S32.MARKER))["module_sha1"], "at": time.strftime("%Y-%m-%dT%H:%M:%S")},
                  open(MARKER, "w"))
        log(f"marker written: {MARKER}")
    elif os.path.exists(MARKER):
        os.remove(MARKER)
    return 0 if res["verdict"] == "PASS" else 1


def marker_valid():
    if not os.path.exists(MARKER):
        return False
    return json.load(open(MARKER)).get("module_sha1") == module_sha()


# =============================================================================
# Real data — gather (fit-sample memmaps), derive (the frames), score (corpus-wide)
# =============================================================================
PARTIAL = os.environ.get("S35_ALLOW_PARTIAL") == "1"     # plumbing dry-run on whatever shards exist
if PARTIAL:
    OUT = os.path.join(OUT_META, "region_axes_PARTIAL_DRYRUN")
GATHER = os.path.join(OUT, "gather")
CELLS = {"8": 64, "4": 16}
BACKBONES = ("7b", "aim", "vjepa2")


def _refuse_unless_ready():
    if not marker_valid():
        raise SystemExit("REFUSED: region-axis battery marker missing/stale — run `battery`")
    if not PARTIAL and not os.path.exists(STREAM_MARKER):
        raise SystemExit("REFUSED: PATCH_STREAM_CERTIFIED.marker missing (set S35_ALLOW_PARTIAL=1 "
                         "for a labelled plumbing dry-run)")


def _mm(path, shape, mode):
    return np.lib.format.open_memmap(path, mode=mode, dtype=np.float16, shape=shape)


def block_ids(e, n, size_m):
    return (np.floor(e / size_m).astype(np.int64) * 100_000 + np.floor(n / size_m).astype(np.int64))


def cmd_gather(a):
    """Fit-sample memmaps, frame-major (cell fastest), one row order for every view:
      fit8_aligned/f16 (F*64, 1024), fit8_raw (F*64, 1024), fit4_vitl (F*16, 1024) [pooled],
      fit4_<bk> (F*16, 256) from Layer-A by uid, fit8_7b (F*64, 4096) when the 7B pass exists,
      frames.parquet (uid, stem, row, source, image_type, lv95 e/n, block5km, block500m,
      cls_scores...). Resumable per stem via gather_progress.json."""
    import torch
    import pandas as pd
    import extract_vitl_patch_stream as X
    import patch_token_layers as PTL
    _refuse_unless_ready()
    os.makedirs(GATHER, exist_ok=True)
    vidx = X.load_index()
    stems = sorted(s for s in vidx if os.path.exists(os.path.join(vidx[s], s + X.SAMPLE_SUFFIX)))
    if a.max_stems:
        stems = stems[:a.max_stems]
    s7idx = json.load(open(SAMPLE_7B_INDEX)) if os.path.exists(SAMPLE_7B_INDEX) else {}
    have_7b = bool(s7idx) and all(s in s7idx for s in stems)
    # pass 0: sizes + frame table
    log(f"gather: {len(stems)} stems with sample sidecars; 7B 8x8 sample {'present' if have_7b else 'ABSENT (cross-check skipped)'}")
    man = pd.read_parquet(MANIFEST, columns=["sample_key", "image_type", "source", "lv95_easting",
                                             "lv95_northing", "embedding_file", "row_index_in_file"])
    man["uid"] = man.sample_key + X.UID_SEP + man.image_type
    man = man.set_index("uid")
    cls_axes = np.load(CLS_AXES)
    Kc = json.load(open(CLS_REPORT))["K"]
    cls_axes = cls_axes[:, :Kc].astype(np.float32)
    rows = []
    for st in stems:
        smp = torch.load(os.path.join(vidx[st], st + X.SAMPLE_SUFFIX), map_location="cpu", weights_only=False)
        for u, r in zip(smp["uids"], smp["rows"]):
            rows.append((u, st, int(r)))
    fr = pd.DataFrame(rows, columns=["uid", "stem", "row"])
    fr = fr.join(man[["source", "image_type", "lv95_easting", "lv95_northing"]], on="uid")
    assert fr.source.notna().all(), "fit-sample uid not in manifest"
    fr["block5km"] = block_ids(fr.lv95_easting.values, fr.lv95_northing.values, BLOCK_M)
    fr["block500m"] = block_ids(fr.lv95_easting.values, fr.lv95_northing.values, 500)
    F = len(fr)
    log(f"gather: {F:,} fit frames -> {F * 64:,} 8x8 rows, {F * 16:,} 4x4 rows")
    mode = "r+" if os.path.exists(os.path.join(GATHER, "fit8_aligned.npy")) else "w+"
    M = {"fit8_aligned": _mm(os.path.join(GATHER, "fit8_aligned.npy"), (F * 64, 1024), mode),
         "fit8_raw": _mm(os.path.join(GATHER, "fit8_raw.npy"), (F * 64, 1024), mode),
         "fit4_vitl": _mm(os.path.join(GATHER, "fit4_vitl.npy"), (F * 16, 1024), mode)}
    for bk in BACKBONES:
        M[f"fit4_{bk}"] = _mm(os.path.join(GATHER, f"fit4_{bk}.npy"), (F * 16, 256), mode)
    if have_7b:
        M["fit8_7b"] = _mm(os.path.join(GATHER, "fit8_7b.npy"), (F * 64, 4096), mode)
    prog_p = os.path.join(GATHER, "gather_progress.json")
    prog = json.load(open(prog_p)) if os.path.exists(prog_p) else {}
    cls_scores = np.full((F, Kc), np.nan, np.float32)
    part = os.path.join(GATHER, "cls_scores_partial.npy")
    if os.path.exists(part):                                # resume: keep the CLS scores already gathered
        prev = np.load(part)
        if prev.shape == cls_scores.shape:
            cls_scores = prev
    layer_a_missing = {bk: 0 for bk in BACKBONES}
    off = 0
    t0 = time.time()
    for k, st in enumerate(stems):
        n_st = int((fr.stem == st).sum())
        sl8, sl4 = slice(off * 64, (off + n_st) * 64), slice(off * 16, (off + n_st) * 16)
        if prog.get(st) == n_st and not np.isnan(cls_scores[off:off + n_st]).all():
            off += n_st
            continue
        smp = torch.load(os.path.join(vidx[st], st + X.SAMPLE_SUFFIX), map_location="cpu", weights_only=False)
        al = smp["aligned"].numpy(); rw = smp["raw"].numpy()          # (n, 64, 1024) fp16
        assert al.shape[0] == n_st
        M["fit8_aligned"][sl8] = al.reshape(-1, 1024)
        M["fit8_raw"][sl8] = rw.reshape(-1, 1024)
        M["fit4_vitl"][sl4] = pool_8_to_4(al.astype(np.float32)).reshape(-1, 1024).astype(np.float16)
        uids = np.array(smp["uids"])
        for bk in BACKBONES:
            la = torch.load(PTL.layer_a_path(LAYER_A[bk], st), map_location="cpu", weights_only=False)
            lu = np.array([X.uid_for(x, y) for x, y in zip(la["sample_keys"], la["image_type"])])
            pos = pd.Index(lu).get_indexer(uids)
            miss = pos < 0
            layer_a_missing[bk] += int(miss.sum())
            tok = la["tokens"].numpy()[np.where(miss, 0, pos)]           # (n, 16, 256)
            tok[miss] = 0
            M[f"fit4_{bk}"][sl4] = tok.reshape(-1, 256)
        if have_7b:
            s7 = torch.load(os.path.join(s7idx[st], st + ".7b.sample8x8_fp16.pt"), map_location="cpu", weights_only=False)
            pos = pd.Index(np.array(s7["uids"])).get_indexer(uids)
            assert (pos >= 0).all(), "7B sample uid mismatch"
            M["fit8_7b"][sl8] = s7["tokens"].numpy()[pos].reshape(-1, 4096)
        # CLS scores from the 7B CLS shard (bf16 L2-normed) @ the registered CLS axes
        cls = torch.load(os.path.join(X.CLS_DIR, st + ".pt"), map_location="cpu", weights_only=False)
        E = cls["embeddings"][torch.as_tensor(smp["rows"])].float().numpy()
        cls_scores[off:off + n_st] = E @ cls_axes
        np.save(os.path.join(GATHER, "cls_scores_partial.npy"), cls_scores)
        prog[st] = n_st
        json.dump(prog, open(prog_p, "w"))
        off += n_st
        if (k + 1) % 25 == 0 or k + 1 == len(stems):
            log(f"  gather {k + 1}/{len(stems)} stems, {off:,} frames, {(time.time() - t0) / 60:.1f} min")
    for m in M.values():
        m.flush()
    for j in range(Kc):
        fr[f"cls{j:02d}"] = cls_scores[:, j]
    fr.to_parquet(os.path.join(GATHER, "frames.parquet"), index=False)
    json.dump({"n_frames": F, "n_stems": len(stems), "have_7b": have_7b, "K_cls": Kc,
               "layer_a_missing": layer_a_missing, "partial": PARTIAL, "cells": CELLS,
               "row_order": "frame-major, cell fastest; frames in sorted-stem then sample order",
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(GATHER, "gather_meta.json"), "w"), indent=1)
    log(f"gather DONE: {F:,} frames; Layer-A rows not joined: {layer_a_missing}")
    return 0


def _blocks_rows(fr, col, cells):
    return np.repeat(fr[col].values, cells)


def _cell_index(F, cells):
    return np.tile(np.arange(cells), F)


def _centered_copy(path_in, path_out, cell, n_cells):
    X = np.load(path_in, mmap_mode="r")
    cm = cell_means(X, cell, n_cells)
    Y = _mm(path_out, X.shape, "w+")
    for s in range(0, len(X), 262144):
        Y[s:s + 262144] = (X[s:s + 262144].astype(np.float32) - cm[cell[s:s + 262144]]).astype(np.float16)
    Y.flush()
    return cm


def _report_common(scores, cell, fr, cells, K):
    r2 = position_r2(scores[:, :K], cell) if K else np.zeros(0)
    per_src = {}
    src_rows = np.repeat(fr.source.values, cells)
    for sname in np.unique(src_rows):
        m = src_rows == sname
        per_src[str(sname)] = {"n": int(m.sum()), "mean": scores[m, :K].mean(0).tolist(),
                               "std": scores[m, :K].std(0).tolist()}
    return {"position_r2": r2.tolist(), "layout_badge": (r2 >= LAYOUT_R2).tolist(),
            "n_layout": int((r2 >= LAYOUT_R2).sum()), "per_source": per_src}


def cmd_derive(a):
    """The frames. 4x4: discover_nested over [vitl, 7b, aim, vjepa2] (raw + cell-centered).
    8x8: repro_discover on ViT-L aligned (raw + cell-centered); ViT-L raw-token sensitivity;
    7B two-view cross-check when present. Then position R^2, containment, 8x8<->4x4 map."""
    import pandas as pd
    _refuse_unless_ready()
    meta = json.load(open(os.path.join(GATHER, "gather_meta.json")))
    fr = pd.read_parquet(os.path.join(GATHER, "frames.parquet"))
    F = len(fr)
    Kc = meta["K_cls"]
    cls_scores = fr[[f"cls{j:02d}" for j in range(Kc)]].values.astype(np.float32)
    n_perm = a.n_perm
    rep_all = {"partial": PARTIAL, "n_frames": F, "n_perm": n_perm, "module_sha1": module_sha(),
               "battery_marker": json.load(open(MARKER)), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    results = {}
    for lat, cells in (("4", 16), ("8", 64)):
        if lat not in a.lattices:
            continue
        cell = _cell_index(F, cells)
        blocks = _blocks_rows(fr, "block5km", cells)
        for variant in ("raw", "centered"):
            od = os.path.join(OUT, f"lattice{lat}", variant)
            os.makedirs(od, exist_ok=True)
            rp = os.path.join(od, "discovery_report.json")
            if os.path.exists(rp):
                prev = json.load(open(rp))
                done_at_max = (prev.get("max_k_requested") == a.max_k
                               or (lat == "4" and len(prev.get("per_component", [])) > 64 and prev.get("K", 0) < a.max_k)
                               or (lat == "8" and len(prev.get("repro_curve_min", [])) == a.max_k))
                if done_at_max:
                    results[f"lattice{lat}/{variant}"] = {"K": int(prev["K"]), "K_curve": prev["K_curve"],
                                                         "n_layout": prev["common"]["n_layout"], "seconds": prev.get("seconds"), "resumed": True}
                    log(f"lattice{lat}/{variant}: already derived at max_k {a.max_k} (K = {prev['K']}) — kept")
                    continue
            names = (["fit4_vitl"] + [f"fit4_{b}" for b in BACKBONES]) if lat == "4" else ["fit8_aligned"]
            paths = []
            for nm in names:
                p_in = os.path.join(GATHER, nm + ".npy")
                if variant == "centered":
                    p_c = os.path.join(GATHER, nm + ".centered.npy")
                    if not os.path.exists(p_c):
                        cm = _centered_copy(p_in, p_c, cell, cells)
                        np.save(os.path.join(GATHER, nm + ".cell_means.npy"), cm)
                    paths.append(p_c)
                else:
                    paths.append(p_in)
            views = [np.load(p, mmap_mode="r") for p in paths]
            t0 = time.time()
            if lat == "4":
                K, axes, rep = discover_nested(views, blocks, cells, ranks=tuple(a.ranks), n_perm=n_perm,
                                               max_k=a.max_k, seed=SEED, progress=True)
                for nm, ax in zip(names, axes):
                    np.save(os.path.join(od, f"axes_{nm}.npy"), ax)
                scores = project(views[0], np.zeros(views[0].shape[1], np.float32), axes[0][:, :max(K, 1)])
                rep["view_names"] = names
            else:
                K, (mu, V), rep = repro_discover(views[0], blocks, k_max=a.max_k, seed=SEED)
                np.savez(os.path.join(od, "projector_vitl8.npz"), mu=mu, V=V, K=K)
                scores = project(views[0], mu, V[:, :max(K, 1)])
            rep["seconds"] = time.time() - t0
            rep["max_k_requested"] = a.max_k
            rep["common"] = _report_common(scores, cell, fr, cells, K)
            # containment vs the CLS frame (frame means of the region scores)
            if K:
                rm = scores[:, :K].reshape(F, cells, K).mean(1)
                ok = np.isfinite(cls_scores).all(1)
                rep["containment"] = containment(cls_scores[ok], rm[ok], fr.block5km.values[ok])
            np.save(os.path.join(od, "fit_scores.npy"), scores[:, :max(K, 1)].astype(np.float16))
            json.dump(rep, open(os.path.join(od, "discovery_report.json"), "w"), indent=1, default=float)
            results[f"lattice{lat}/{variant}"] = {"K": int(K), "K_curve": rep["K_curve"],
                                                 "n_layout": rep["common"]["n_layout"],
                                                 "seconds": rep["seconds"]}
            log(f"lattice{lat}/{variant}: K = {K} (curve {rep['K_curve']}), layout-badged "
                f"{rep['common']['n_layout']}, {rep['seconds'] / 60:.1f} min")
    if "8" not in a.lattices:
        rep_all["results"] = results
        prev = os.path.join(OUT, "derive_report.json")
        if os.path.exists(prev):
            old_res = json.load(open(prev)).get("results", {}); old_res.update(results); rep_all["results"] = old_res
        json.dump(rep_all, open(prev, "w"), indent=1, default=float)
        log(f"derive DONE (lattices {a.lattices}) -> {OUT}")
        return 0
    # 500 m block sensitivity (8x8 raw, the frame of record) — reported
    cell = _cell_index(F, 64)
    K5, _, rep5 = repro_discover(np.load(os.path.join(GATHER, "fit8_aligned.npy"), mmap_mode="r"),
                                 _blocks_rows(fr, "block500m", 64), k_max=a.max_k, seed=SEED)
    results["lattice8/raw/sensitivity_block500m"] = {"K": int(K5), "K_curve": rep5["K_curve"]}
    # ViT-L raw-token sensitivity view (8x8)
    Kr, _, repr_ = repro_discover(np.load(os.path.join(GATHER, "fit8_raw.npy"), mmap_mode="r"),
                                  _blocks_rows(fr, "block5km", 64), k_max=a.max_k, seed=SEED)
    results["lattice8/rawtokens_sensitivity"] = {"K": int(Kr), "K_curve": repr_["K_curve"]}
    # 8x8 <-> 4x4 map: cosines between the 8x8 PCA loadings and the 4x4 ViT-L-side axes
    V8 = np.load(os.path.join(OUT, "lattice8/raw/projector_vitl8.npz"))
    A4 = np.load(os.path.join(OUT, "lattice4/raw/axes_fit4_vitl.npy"))
    K8 = int(V8["K"])
    K4 = results["lattice4/raw"]["K"] if "lattice4/raw" in results else int(json.load(open(os.path.join(OUT, "lattice4/raw/discovery_report.json")))["K"])
    if K8 and K4:
        a4 = A4[:, :K4] / np.linalg.norm(A4[:, :K4], axis=0, keepdims=True)
        C = np.abs(V8["V"][:, :K8].T @ a4)
        results["map_8to4"] = {"best_cos_per_8x8_axis": C.max(1).tolist(),
                               "best_4x4_axis": C.argmax(1).tolist(),
                               "n_inheriting_cross_family_standing": int((C.max(1) >= 0.8).sum())}
    # 7B two-view cross-check (fit sample only) — its own heavier stage unless asked here
    if meta["have_7b"] and a.with_crosscheck:
        v = [np.load(os.path.join(GATHER, "fit8_aligned.npy"), mmap_mode="r"),
             np.load(os.path.join(GATHER, "fit8_7b.npy"), mmap_mode="r")]
        K7, _, rep7 = discover_nested(v, _blocks_rows(fr, "block5km", 64), 64, ranks=tuple(a.ranks),
                                      n_perm=n_perm, max_k=a.max_k, seed=SEED, progress=True)
        results["lattice8/crosscheck_7b_twoview"] = {"K": int(K7), "K_curve": rep7["K_curve"]}
        json.dump(rep7, open(os.path.join(OUT, "lattice8", "crosscheck_7b_report.json"), "w"), indent=1, default=float)
    prev = os.path.join(OUT, "derive_report.json")
    if os.path.exists(prev) and "4" not in a.lattices:       # 8x8-only re-run keeps the 4x4 results
        old_res = json.load(open(prev)).get("results", {}); old_res.update(results); results = old_res
    rep_all["results"] = results
    json.dump(rep_all, open(prev, "w"), indent=1, default=float)
    if not PARTIAL:
        json.dump({"module_sha1": module_sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "results": results}, open(os.path.join(OUT, "REGION_AXES_DERIVED.marker"), "w"), indent=1)
    log(f"derive DONE -> {OUT}: " + json.dumps({k: v.get('K') for k, v in results.items()}))
    return 0


def cmd_crosscheck(a):
    """The 7B two-view 8x8 cross-check as a separate (RAM-heavy: 12.8M x 4096) stage."""
    import pandas as pd
    _refuse_unless_ready()
    meta = json.load(open(os.path.join(GATHER, "gather_meta.json")))
    if not meta["have_7b"]:
        raise SystemExit("no 7B 8x8 fit-sample view gathered (patch_sample_7b_index.json absent at gather time)")
    fr = pd.read_parquet(os.path.join(GATHER, "frames.parquet"), columns=["block5km"])
    # 2026-09-06: the native-4096 7B view (12.8M x 4096 fp16 = 105 GB) streamed through the MCCA several
    # times was oomd-killed twice under co-tenancy. The whitening ranks are <= 256, and PCA-whitening at
    # rank r of X equals PCA-whitening at rank r of the top-256 PCA projection of X (r <= 256), so the
    # view is projected ONCE to its top-256 principal components (chunked covariance path, cached
    # fp32 memmap, 13 GB) — the same convention as the 256-d Layer-A sidecars of the 4x4 arm. Identical
    # result, one pass over the 105 GB instead of three.
    kmax = max(a.ranks)
    assert kmax <= 256, "the cached 256-d projections cover ranks <= 256 only"

    def p256(stem):
        """Cache the top-256 PCA projection of a fit-sample view (chunked covariance path). The MCCA
        whitens each view to rank <= 256, and PCA-whitening at rank r of X equals PCA-whitening at rank
        r of its top-256 PCA projection (r <= 256), so this is rank-equivalent — and it is what makes the
        arm runnable: `discover()` copies each view three times (fit/holdout + two block halves), which on
        the native views peaked ~90 GB and was oomd-killed five times (2026-09-06/07)."""
        src = np.load(os.path.join(GATHER, stem + ".npy"), mmap_mode="r")
        pp = os.path.join(GATHER, stem + "_p256.npy")
        if not os.path.exists(pp):
            mu, V, ev = pca_axes(src, 256)
            # fp16 store (2026-09-08): `discover()` copies each view for the fit/holdout split and both block
            # halves, so the view's dtype sets the peak; fp32 peaked 66 GB and was oomd-killed a 6th time.
            # The whitening covariance path casts each chunk to float64 anyway, and the tokens themselves are
            # int8-quantised upstream, so fp16 costs nothing this arm can resolve.
            P = np.lib.format.open_memmap(pp + ".tmp.npy", mode="w+", dtype=np.float16, shape=(src.shape[0], 256))
            for s0 in range(0, src.shape[0], 262144):
                P[s0:s0 + 262144] = (src[s0:s0 + 262144].astype(np.float32) - mu) @ V
            P.flush(); del P
            os.replace(pp + ".tmp.npy", pp)
            np.savez(pp + ".meta.npz", mu=mu, V=V, ev=ev)
            log(f"{stem} projected to its top-256 PCs (eigenvalue sum {float(ev[:256].sum()):.4g}; "
                f"256th/1st {float(ev[255] / max(ev[0], 1e-12)):.2e})")
        if np.load(pp, mmap_mode="r").dtype != np.float16:      # supersede an fp32 cache from an earlier attempt
            os.remove(pp)
            return p256(stem)
        return np.load(pp, mmap_mode="r")

    v = [p256("fit8_aligned"), p256("fit8_7b")]
    rows = _blocks_rows(fr, "block5km", 64)
    ranks = tuple(r for r in a.ranks if r <= a.max_rank)
    # Documented approximation for this REPORTED-ONLY arm (2026-09-09, after seven oomd kills): the certified
    # `discover()` holds ~4 full-size copies of each view (fit/holdout split, both block halves, the whitened
    # Zs and one deflated copy per component), which on 12.8M rows peaks 45-65 GB — unrunnable beside the other
    # lanes on this box. The arm therefore runs on a seeded fraction of the 5 km BLOCKS (whole blocks, so the
    # block null and the half-split stay valid) and with the whitening rank capped. Both are recorded in the
    # report; the registered full-data instrument is unchanged for every other lattice/variant.
    if a.blocks_frac < 1.0:
        bl = np.asarray(rows)
        uniq = np.unique(bl)
        keep = np.random.default_rng(SEED).choice(uniq, size=max(1, int(round(len(uniq) * a.blocks_frac))), replace=False)
        m = np.isin(bl, keep)
        v = [np.ascontiguousarray(x[m]) for x in v]
        rows = bl[m]
        log(f"crosscheck: {a.blocks_frac:.2f} of the 5 km blocks -> {len(keep):,} blocks, {m.sum():,} of {len(bl):,} rows")
    K7, _, rep7 = discover_nested(v, rows, 64, ranks=ranks,
                                  n_perm=a.n_perm, max_k=a.max_k, seed=SEED, progress=True)
    rep7["approximation"] = {"blocks_frac": a.blocks_frac, "n_rows": int(len(rows)), "ranks": list(ranks),
                             "max_rank": a.max_rank, "reason": "reported-only arm; the full-data run was oomd-killed 7x (45-65 GB peak)"}
    rep7["views"] = "both views as their top-256 PCA projections (ViT-L aligned 1024-d, 7B native 4096-d) — rank-equivalent for ranks <= 256"
    os.makedirs(os.path.join(OUT, "lattice8"), exist_ok=True)
    json.dump(rep7, open(os.path.join(OUT, "lattice8", "crosscheck_7b_report.json"), "w"), indent=1, default=float)
    rp = os.path.join(OUT, "derive_report.json")
    if os.path.exists(rp):
        rep_all = json.load(open(rp))
        rep_all.setdefault("results", {})["lattice8/crosscheck_7b_twoview"] = {"K": int(K7), "K_curve": rep7["K_curve"]}
        json.dump(rep_all, open(rp, "w"), indent=1, default=float)
    log(f"7B two-view cross-check: K = {K7} (curve {rep7['K_curve']})")
    return 0


def _rows(prog):
    return sum(v for k, v in prog.items() if not k.startswith("_"))


def cmd_score(a):
    """Corpus-wide region-axis scores at the 0.8 operating convention, indexed by manifest
    global_index x cell (fp16 memmaps under the SSD root, symlinked into OUT):
      scores8_<variant>.npy (N, 64, K8) from the ViT-L 8x8 stream;
      scores4_<view>_<variant>.npy (N, 16, K4) for vitl (pooled) + 7b/aim/vjepa2 (Layer-A).
    Streams every shard once; resumable via score_progress.json."""
    import torch
    import pandas as pd
    import extract_vitl_patch_stream as X
    import patch_token_layers as PTL
    _refuse_unless_ready()
    if not PARTIAL and not os.path.exists(os.path.join(OUT, "REGION_AXES_DERIVED.marker")):
        raise SystemExit("REFUSED: derive has not completed (REGION_AXES_DERIVED.marker)")
    bar = str(getattr(a, "bar", str(OPERATING_BAR)))
    P8 = {v: np.load(os.path.join(OUT, f"lattice8/{v}/projector_vitl8.npz")) for v in ("raw", "centered")}
    r8 = {v: json.load(open(os.path.join(OUT, f"lattice8/{v}/discovery_report.json"))) for v in ("raw", "centered")}
    K8 = int(r8["raw"]["K_curve"][bar]); K8c = int(r8["centered"]["K_curve"][bar])
    r4 = {v: json.load(open(os.path.join(OUT, f"lattice4/{v}/discovery_report.json"))) for v in ("raw", "centered")}
    K4 = {v: int(r4[v]["K_curve"][bar]) for v in r4}
    log(f"score: bar {bar} -> K8 raw {K8} / centered {K8c}; K4 {K4}")
    sel_views = [x.strip() for x in getattr(a, "views4", "vitl,7b,aim,vjepa2").split(",") if x.strip()]
    sel_vars = [x.strip() for x in getattr(a, "variants", "raw,centered").split(",") if x.strip()]
    names4 = [f"fit4_{b}" for b in ["vitl"] + list(BACKBONES) if b in sel_views]
    r4 = {v: r4[v] for v in r4 if v in sel_vars}
    K4 = {v: K4[v] for v in r4}
    int8 = getattr(a, "dtype", "fp16") == "int8"
    A4 = {v: {nm: np.load(os.path.join(OUT, f"lattice4/{v}/axes_{nm}.npy"))[:, :max(K4[v], 1)].astype(np.float32)
              for nm in names4} for v in r4}
    cm8 = np.load(os.path.join(GATHER, "fit8_aligned.cell_means.npy"))
    cm4 = {nm: np.load(os.path.join(GATHER, f"{nm}.cell_means.npy")) for nm in names4}
    man = pd.read_parquet(MANIFEST, columns=["global_index", "embedding_file", "row_index_in_file"])
    N = int(man.global_index.max()) + 1
    man["stem"] = man.embedding_file.str.replace(r"\.pt$", "", regex=True)
    root = getattr(a, "root", None) or X.pick_root()
    os.makedirs(root, exist_ok=True)
    # disk guard (2026-09-05): K(0.8) came out at 128 (8x8) / 80-84 (4x4), far above the ~30 the prereg
    # sized for; refuse rather than fill a drive. Bytes = fp16 x cells x K x N per memmap.
    bpe = 1 if int8 else 2
    need = 0
    if "8" in getattr(a, "lattices", ["4", "8"]):
        need += N * 64 * ((max(K8, 1) if "raw" in sel_vars else 0) + (max(K8c, 1) if "centered" in sel_vars else 0)) * bpe
    if "4" in getattr(a, "lattices", ["4", "8"]):
        need += N * 16 * sum(max(K4[v], 1) for v in r4) * bpe * len(names4)
    need = int(need * (1.02 if int8 else 1.0))                 # int8: + fp16 scale sidecars
    # resume (2026-09-06): memmaps already on this root count against the projection, otherwise a
    # completed lattice is refused on re-entry (the 8x8 root had 64 GiB free after its own 256 GiB)
    sd0 = os.path.join(root, "region_scores" + ("_PARTIAL_DRYRUN" if PARTIAL else ""))
    pref = tuple(f"scores{l}" for l in getattr(a, "lattices", ["4", "8"]))
    existing = sum(os.path.getsize(os.path.join(sd0, f)) for f in os.listdir(sd0)
                   if f.startswith(pref) and f.endswith(".npy")) if os.path.isdir(sd0) else 0
    need = max(need - existing, 0)
    free = X.free_gb(root) - X.FLOOR_GB
    log(f"score: projected {need / 2**30:.0f} GiB of fp16 score memmaps (after {existing / 2**30:.0f} GiB already on disk); "
        f"root {root} has {free:.0f} GiB above its floor")
    if need / 2**30 > free:
        raise SystemExit(f"REFUSED: projected {need / 2**30:.0f} GiB exceeds the {free:.0f} GiB available on {root} — "
                         "reduce K / precision / views per the user's decision before scoring")
    sd = os.path.join(root, "region_scores" + ("_PARTIAL_DRYRUN" if PARTIAL else ""))
    os.makedirs(sd, exist_ok=True)
    link = os.path.join(OUT, "scores")
    if not os.path.islink(link):
        os.symlink(sd, link)
    lats = getattr(a, "lattices", ["4", "8"])
    prog_p = os.path.join(sd, f"score_progress_{''.join(lats)}.json")
    prog = json.load(open(prog_p)) if os.path.exists(prog_p) else {}
    mode = "r+" if any(not k.startswith("_") for k in prog) else "w+"
    M, SC = {}, {}
    dt = np.int8 if int8 else np.float16

    def mm(name, shape):
        M[name] = np.lib.format.open_memmap(os.path.join(sd, name + ".npy"), mode=mode, dtype=dt, shape=shape)
        if int8:
            SC[name] = np.lib.format.open_memmap(os.path.join(sd, name + ".scale.npy"), mode=mode, dtype=np.float16, shape=shape[:2])

    def put(name, gi_sl, val):                                   # val (b, cells, K) fp32
        if int8:
            sc_ = np.abs(val).max(-1, keepdims=True) / 127.0
            sc_ = np.maximum(sc_, 1e-8)
            M[name][gi_sl] = np.clip(np.rint(val / sc_), -127, 127).astype(np.int8)
            SC[name][gi_sl] = sc_[..., 0].astype(np.float16)
        else:
            M[name][gi_sl] = val.astype(np.float16)
    if "8" in lats:
        if "raw" in sel_vars:
            mm("scores8_raw", (N, 64, max(K8, 1)))
        if "centered" in sel_vars:
            mm("scores8_centered", (N, 64, max(K8c, 1)))
    if "4" in lats:
        for v in r4:
            for nm in names4:
                mm(f"scores4_{nm[5:]}_{v}", (N, 16, max(K4[v], 1)))
    vidx = X.load_index()
    stems = sorted(vidx) if not a.max_stems else sorted(vidx)[:a.max_stems]
    grp = man.groupby("stem")
    t0 = time.time()
    for k, st in enumerate(stems):
        if prog.get(st):
            continue
        sh = torch.load(os.path.join(vidx[st], st + X.PATCH_SUFFIX), map_location="cpu", weights_only=False)
        q, sc = sh["q"].numpy(), sh["scale"].numpy()
        n = len(q)
        g = grp.get_group(st).sort_values("row_index_in_file")
        assert len(g) == n and (g.row_index_in_file.values == np.arange(n)).all(), f"{st}: manifest rows != shard rows"
        gi = g.global_index.values
        # Layer-A rows follow THEIR backbone's shard order, which differs from the 7B/ViT-L
        # order for aim/vjepa2 (the F8 lesson): join by uid, never by position
        uids = np.array([X.uid_for(x, y) for x, y in zip(sh["sample_keys"], sh["image_type"])])
        la, la_missing = {}, {}
        for bk in (BACKBONES if "4" in lats else ()):
            d = torch.load(PTL.layer_a_path(LAYER_A[bk], st), map_location="cpu", weights_only=False)
            lu = np.array([X.uid_for(x, y) for x, y in zip(d["sample_keys"], d["image_type"])])
            pos = pd.Index(lu).get_indexer(uids)
            miss = pos < 0
            la_missing[bk] = int(miss.sum())
            tok = d["tokens"].numpy()[np.where(miss, 0, pos)]
            if miss.any():
                tok[miss] = np.float16(np.nan)                       # absent rows scored NaN
            la[bk] = tok
        for s0 in range(0, n, 2048):
            sl = slice(s0, min(n, s0 + 2048))
            T = X.dequantize_np(q[sl], sc[sl])                       # (b, 64, 1024) fp32
            if "8" in lats:
                if "scores8_raw" in M:
                    put("scores8_raw", gi[sl], (T - P8["raw"]["mu"].astype(np.float32)) @ P8["raw"]["V"][:, :max(K8, 1)].astype(np.float32))
                if "scores8_centered" in M:
                    Tc = T - cm8[None, :, :]
                    put("scores8_centered", gi[sl], (Tc - P8["centered"]["mu"].astype(np.float32)) @ P8["centered"]["V"][:, :max(K8c, 1)].astype(np.float32))
            if "4" in lats:
                T4 = pool_8_to_4(T)                                  # (b, 16, 1024)
                views = {"fit4_vitl": T4}
                for bk in BACKBONES:
                    views[f"fit4_{bk}"] = la[bk][sl].astype(np.float32)
                for v in r4:
                    for nm in names4:
                        Xv = views[nm] if v == "raw" else views[nm] - cm4[nm][None, :, :]
                        put(f"scores4_{nm[5:]}_{v}", gi[sl], Xv @ A4[v][nm])
        prog[st] = n
        prog.setdefault("_layer_a_missing", {})
        for bk, mcount in la_missing.items():
            prog["_layer_a_missing"][bk] = prog["_layer_a_missing"].get(bk, 0) + mcount
        json.dump(prog, open(prog_p, "w"))
        if (k + 1) % 25 == 0 or k + 1 == len(stems):
            log(f"  score {k + 1}/{len(stems)} shards, {_rows(prog):,} rows, {(time.time() - t0) / 60:.1f} min")
    for m in list(M.values()) + list(SC.values()):
        m.flush()
    # self-check: fit-sample frames scored through the corpus (int8 stream) path must reproduce
    # the derive (fp16 sample sidecar) path within int8 tolerance (arm D level)
    fr = pd.read_parquet(os.path.join(GATHER, "frames.parquet"), columns=["stem", "row"])
    # the check runs on a lattice scored in THIS run (the two lattices may live on different roots):
    # 8x8 -> scores8_raw vs lattice8/raw fit scores (64 cells); 4x4-only -> scores4_vitl_raw vs
    # lattice4/raw fit scores (view 0 = ViT-L, zero-mean projection on the raw variant; 16 cells)
    if "8" in lats:
        ck_name, ck_fit, ck_cells = "scores8_raw", "lattice8/raw/fit_scores.npy", 64
    else:
        ck_name, ck_fit, ck_cells = "scores4_vitl_raw", "lattice4/raw/fit_scores.npy", 16
    if ck_name not in M:
        M[ck_name] = np.load(os.path.join(sd, ck_name + ".npy"), mmap_mode="r")
        if os.path.exists(os.path.join(sd, ck_name + ".scale.npy")):
            SC[ck_name] = np.load(os.path.join(sd, ck_name + ".scale.npy"), mmap_mode="r"); int8 = True
    fit_ck = np.load(os.path.join(OUT, ck_fit), mmap_mode="r")
    mi = man.set_index(["stem", "row_index_in_file"]).global_index
    done = {k for k in prog if not k.startswith("_")}
    sel = fr[fr.stem.isin(done)]
    rel = []
    for idx, r in sel.head(2000).iterrows():
        gi = int(mi.loc[(r.stem, int(r.row))])
        a = fit_ck[idx * ck_cells:(idx + 1) * ck_cells].astype(np.float32)
        b = M[ck_name][gi].astype(np.float32)
        if int8 and ck_name in SC:
            b = b * SC[ck_name][gi].astype(np.float32)[:, None]
        rel.append(float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-6)))
    rel = np.array(rel)
    check = {"lattice_checked": ck_name, "n_frames": int(rel.size), "rel_err_p50": float(np.median(rel)) if rel.size else None,
             "rel_err_p99": float(np.percentile(rel, 99)) if rel.size else None,
             "pass": bool(rel.size and np.percentile(rel, 99) < 0.02)}
    log(f"score self-check (corpus path vs derive path, {rel.size} fit frames): p50 {check['rel_err_p50']}, "
        f"p99 {check['rel_err_p99']} -> {'PASS' if check['pass'] else 'FAIL'}")
    json.dump({"N": N, "K8": K8, "K8_centered": K8c, "K4": K4, "views4": [n[5:] for n in names4],
               "variants": sel_vars, "dtype": "int8" if int8 else "fp16", "bar": bar, "root": root,
               "fit_identity_check": check,
               "rows_scored": _rows(prog), "layer_a_missing": prog.get("_layer_a_missing"),
               "partial": PARTIAL, "dir": sd,
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(OUT, f"score_meta_{''.join(lats)}.json"), "w"), indent=1)
    merged = {}
    for f in sorted(os.listdir(OUT)):
        if f.startswith("score_meta_") and f.endswith(".json"):
            merged[f[len("score_meta_"):-5]] = json.load(open(os.path.join(OUT, f)))
    json.dump(merged, open(os.path.join(OUT, "score_meta.json"), "w"), indent=1)
    both = all(any(k in merged and merged[k].get("rows_scored") for k in keys) for keys in (("8", "48"), ("4", "48")))
    if not PARTIAL and check["pass"] and sum(1 for k in prog if not k.startswith("_")) == len(vidx) and both:
        json.dump({"module_sha1": module_sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rows": _rows(prog)},
                  open(os.path.join(OUT, "REGION_AXES_DONE.marker"), "w"), indent=1)
        log("REGION_AXES_DONE.marker written")
    log(f"score DONE: {_rows(prog):,} rows -> {sd}; Layer-A rows absent: {prog.get('_layer_a_missing')}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("battery")
    p = sub.add_parser("gather"); p.add_argument("--max-stems", type=int, default=0)
    p = sub.add_parser("derive")
    p.add_argument("--n-perm", type=int, default=100)
    p.add_argument("--max-k", type=int, default=64)
    p.add_argument("--ranks", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--with-crosscheck", action="store_true")
    p.add_argument("--lattices", default="4,8", help="which lattices to (re)derive, e.g. 8")
    p = sub.add_parser("crosscheck")
    p.add_argument("--n-perm", type=int, default=100)
    p.add_argument("--max-k", type=int, default=64)
    p.add_argument("--ranks", type=int, nargs="+", default=[64, 128, 256])
    p.add_argument("--blocks-frac", type=float, default=1.0); p.add_argument("--max-rank", type=int, default=256)
    p = sub.add_parser("score"); p.add_argument("--max-stems", type=int, default=0)
    p.add_argument("--lattices", default="4,8", help="which score memmaps to (re)write, e.g. 8")
    p.add_argument("--dtype", choices=["fp16", "int8"], default="fp16", help="int8 = per-region max-abs scale (fp16 sidecar)")
    p.add_argument("--bar", default=str(OPERATING_BAR), help="stability bar whose K(bar) truncates each frame (user 2026-09-05: 0.9)")
    p.add_argument("--root", default=None, help="explicit SSD root for the score memmaps (default: pick_root)")
    p.add_argument("--views4", default="vitl,7b,aim,vjepa2", help="4x4 views to score corpus-wide")
    p.add_argument("--variants", default="raw,centered", help="variants to score corpus-wide")
    a = ap.parse_args()
    if hasattr(a, "lattices"):
        a.lattices = [x.strip() for x in a.lattices.split(",") if x.strip()]
    return {"battery": lambda a: run_battery(), "gather": cmd_gather, "derive": cmd_derive,
            "crosscheck": cmd_crosscheck, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
