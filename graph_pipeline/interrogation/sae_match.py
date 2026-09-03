#!/usr/bin/env python
"""sae_match — the §6 cross-backbone activation-space matcher + §8 synthetic
certification battery for `interrogation/sae.py` (spec:
v2/design_sae_crossmodel.md, amendments in v2/LEGC_DESIGN.md).

Matching happens ONLY in activation space (behavior on a shared corpus):
standardized per-feature correlations (sparse-safe), mutual-best tier +
top-64 sparse LAP, spatial-block-shuffle null with BH-FDR, seed-stability
prerequisite, T1/T2/T3 tiers with one-directional-AIM annotation semantics.

The battery plants known truth (Zipf dictionary + nuisance tail, parent/child
absorption pair, two orthogonal views with private features, an independent-
latents negative control, a frequency-power curve) and certifies fit+matcher
end-to-end. Verdict stages in sae.py REFUSE without the marker it writes.
CPU-only; isolated under outputs_synthetic/sae_battery/.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import time as _time
from scipy import sparse


def _MLOG(msg):
    print(f"[match {_time.strftime('%H:%M:%S')}] {msg}", flush=True)


_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import rigor  # tested primitives (BH, GPD tail)
from rigor import benjamini_hochberg  # tested primitive

REPO = os.path.dirname(os.path.dirname(_HERE))
BATTERY_DIR = os.path.join(REPO, "graph_pipeline", "outputs_synthetic",
                           "sae_battery")
MARKER = os.path.join(BATTERY_DIR, "SAE_BATTERY_CERTIFIED.marker")


# ---------------------------------------------------------------------------
# §6.2 — standardized per-feature correlation, sparse-safe (never row×row)
# ---------------------------------------------------------------------------
def feature_corr(Aa, Ab):
    """corr matrix (dict_a × dict_b) between feature columns of two activation
    matrices over the SAME rows. Accepts scipy CSR or dense. Computed via
    column moments + one cross product — dict×dict is permitted, N×N never."""
    from scipy import sparse
    n = Aa.shape[0]
    if Ab.shape[0] != n:
        raise ValueError("row mismatch between activation matrices")

    def moments(A):
        if sparse.issparse(A):
            s1 = np.asarray(A.sum(0)).ravel()
            s2 = np.asarray(A.multiply(A).sum(0)).ravel()
        else:
            s1 = A.sum(0)
            s2 = (A * A).sum(0)
        mu = s1 / n
        var = s2 / n - mu ** 2
        return mu, np.sqrt(np.maximum(var, 0.0))

    mu_a, sd_a = moments(Aa)
    mu_b, sd_b = moments(Ab)
    # FEATURE-BLOCKED (2026-08-29): the whole-matrix form allocated the dense
    # cross product plus outer(mu), outer(sd) and two more full temporaries —
    # ~5 x 4.3 GiB at v2 scale, which OOM-killed all three pairs. Writing
    # block rows into one preallocated float32 output keeps peak at the
    # output (4.3 GiB) plus a single block. Result is identical.
    da, db = Aa.shape[1], Ab.shape[1]
    C = np.empty((da, db), dtype=np.float32)
    blk = int(os.environ.get("SAE_CORR_BLOCK", "4096"))
    for s0 in range(0, da, blk):
        e0 = min(s0 + blk, da)
        cross = Aa[:, s0:e0].T @ Ab
        if sparse.issparse(cross):
            cross = np.asarray(cross.todense())
        part = (cross / n - np.outer(mu_a[s0:e0], mu_b)).astype(np.float32)
        den = np.outer(sd_a[s0:e0], sd_b).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            part = np.where(den > 1e-12, part / den, np.float32(0.0))
        np.clip(part, -1.0, 1.0, out=part)
        C[s0:e0] = part
        del cross, part, den
    return C


# ---------------------------------------------------------------------------
# §6.3 — mutual-best + top-M sparse LAP (registered restriction)
# ---------------------------------------------------------------------------
def mutual_best(C):
    """Indices (i, j) where i = argmax over rows for j AND j = argmax for i."""
    ra = C.argmax(1)
    rb = C.argmax(0)
    pairs = [(i, int(ra[i])) for i in range(C.shape[0]) if rb[ra[i]] == i]
    return pairs


def sparse_lap(C, top=64):
    """Optimal assignment restricted to per-row top-`top` candidate edges
    (scipy sparse min-weight matching; dense Hungarian at 16k is FORBIDDEN)."""
    from scipy import sparse
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    na, nb = C.shape
    m = min(top, nb)
    idx = np.argpartition(-C, m - 1, axis=1)[:, :m]
    rows = np.repeat(np.arange(na), m)
    cols = idx.ravel()
    # weights must be positive for the sparse matcher; shift negated corr
    w = (1.0 + 1e-9) - C[rows, cols]
    G = sparse.csr_matrix((w, (rows, cols)), shape=(na, nb))
    try:
        ri, ci = min_weight_full_bipartite_matching(G)
    except ValueError:  # infeasible under the restriction — report what stands
        return []
    return list(zip(ri.tolist(), ci.tolist()))


# ---------------------------------------------------------------------------
# §6.3b — asymmetric-dictionary primitives (registered upgrade 2026-08-25:
# OT/Sinkhorn arm + live-atom accounting). Motivated by MEASUREMENT: the
# certified primary fits give 30,166 live atoms (7B) vs 870 (AIM) vs 4,024
# (V-JEPA2) — a 35x asymmetry that makes any single "matched_fraction"
# scalar meaningless and can make a full bipartite matching infeasible.
# ---------------------------------------------------------------------------
def live_mask(A, min_fires=10):
    """Atoms that actually fire in this corpus. EVERY denominator uses this:
    a dead atom has nothing to match by construction and must never inflate
    or deflate a coverage statistic."""
    from scipy import sparse as _sp
    if _sp.issparse(A):
        cnt = np.asarray((A != 0).sum(0)).ravel()
    else:
        cnt = (np.asarray(A) != 0).sum(0)
    return cnt >= min_fires


def ot_coupling(C, reg=0.05, n_iter=200, tol=1e-7):
    """Entropic-OT (Sinkhorn) soft coupling on the |corr| similarity matrix.
    Uniform marginals on BOTH sides, so a large dictionary's atoms may share
    a small dictionary's atom (many-to-one) instead of being forced into a
    1-1 assignment that cannot exist at 35x asymmetry. Returns the coupling
    P (na x nb, rows sum to 1/na)."""
    # float64 + row-max stabilisation: the earlier float32 exp(|C|/reg)
    # overflowed at production reg (~0.0056) -> inf/NaN coupling -> every row
    # "concentrated" on partner 0 (ot_distinct_partners=1, ratio 0.0 — both
    # artifacts, review 2026-09-01). Row-wise rescaling of K leaves the
    # Sinkhorn fixed point unchanged (absorbed into u).
    A = np.abs(np.asarray(C, dtype=np.float64))
    K = np.exp((A - A.max(1, keepdims=True)) / float(reg))
    del A
    na, nb = K.shape
    a = np.full(na, 1.0 / na)
    b = np.full(nb, 1.0 / nb)
    u = np.ones(na) / na
    v = np.ones(nb) / nb
    for _ in range(n_iter):
        u_prev = u
        u = a / np.maximum(K @ v, 1e-300)
        v = b / np.maximum(K.T @ u, 1e-300)
        if np.max(np.abs(u - u_prev)) < tol:
            break
    return u[:, None] * K * v[None, :]


def ot_partners(C, reg=0.05, mass_frac=0.5):
    """Per-row OT partner = argmax of the coupling; `concentration` = the
    share of that row's transported mass sitting on its top partner (a row
    whose mass is smeared over many partners has no partner)."""
    P = ot_coupling(C, reg=reg)
    if not np.all(np.isfinite(P)):
        # never emit 0.0/partner-0 for a numerically failed coupling
        n = P.shape[0]
        return (np.full(n, -1, dtype=np.int64), np.full(n, np.nan),
                np.zeros(n, dtype=bool))
    j = P.argmax(1)
    rowsum = np.maximum(P.sum(1), 1e-300)
    conc = P[np.arange(len(j)), j] / rowsum
    return j, conc, conc >= mass_frac


def subspace_seed_stability(W_seeds, r_grid=(8, 16, 32, 64), bar=0.8):
    """Subspace-level seed stability (registered upgrade): principal angles
    between seeds' top-r decoder spans, instead of per-atom cross-seed
    matching. Per-atom matching is rotation-ambiguous whenever atoms split
    or near-tie — the same pathology the axis instrument hit (s32 Amendment
    4) — so a dictionary can be genuinely reproducible while every
    individual atom "fails". Returns {r: min principal cos over seed pairs}
    and the largest r meeting `bar`."""
    out = {}
    for r in r_grid:
        cos_r = []
        for i in range(len(W_seeds)):
            for j in range(i + 1, len(W_seeds)):
                Wi = W_seeds[i][:r].T
                Wj = W_seeds[j][:r].T
                Qi, _ = np.linalg.qr(Wi)
                Qj, _ = np.linalg.qr(Wj)
                sv = np.linalg.svd(Qi.T @ Qj, compute_uv=False)
                cos_r.append(float(sv.min()))
        out[int(r)] = float(min(cos_r)) if cos_r else 0.0
    ok = [r for r in sorted(out) if out[r] >= bar]
    return out, (max(ok) if ok else 0)


# ---------------------------------------------------------------------------
# §6.4 — spatial-block-shuffle null + FDR
# ---------------------------------------------------------------------------
_G = {}


def _null_init(Aa, Ab, order, n, block):
    """Pool initializer: the big sparse matrices are placed in module globals
    ONCE and inherited by fork. They must NEVER travel as per-task arguments
    — pickling ~10 GB of sparse data per task kept the parent at 100% CPU
    with zero workers ever spawning (diagnosed 2026-08-29 after two runs
    burned 4-8 h each in exactly that state)."""
    _G["Aa"], _G["Ab"] = Aa, Ab
    _G["order"] = order
    _G["n"], _G["block"] = n, block


def _null_one(seed):
    """One permutation, reading the inherited globals. Feature-BLOCKED: the
    null only needs the per-row max, so blocks are reduced and discarded."""
    Aa, Ab = _G["Aa"], _G["Ab"]
    nrow, block = _G["n"], _G["block"]
    rng = np.random.default_rng(seed)
    perm = _torus_shift_perm(_G["order"], rng, nrow)
    Abp = Ab[perm]
    da = Aa.shape[1]
    out = np.zeros(da, dtype=np.float32)
    mu_b, sd_b = _moments(Abp, nrow)
    for s0 in range(0, da, block):
        e0 = min(s0 + block, da)
        blk = Aa[:, s0:e0]
        mu_a, sd_a = _moments(blk, nrow)
        cross = blk.T @ Abp
        if sparse.issparse(cross):
            cross = np.asarray(cross.todense())
        C = (cross / nrow - np.outer(mu_a, mu_b)).astype(np.float32)
        denom = np.outer(sd_a, sd_b).astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            C = np.where(denom > 1e-12, C / denom, np.float32(0.0))
        out[s0:e0] = np.abs(np.clip(C, -1.0, 1.0)).max(1)
        del C, cross, denom
    return out


def _moments(A, n):
    if sparse.issparse(A):
        s1 = np.asarray(A.sum(0)).ravel()
        s2 = np.asarray(A.multiply(A).sum(0)).ravel()
    else:
        s1 = A.sum(0); s2 = (A * A).sum(0)
    mu = s1 / n
    return mu, np.sqrt(np.maximum(s2 / n - mu ** 2, 0.0))


def _block_perm_from(order_of, by_size, rng, n, _blocks_sorted=None):
    """DEPRECATED same-size block swap. Retained only so old artifacts can be
    explained: it exchanges blocks ONLY within equal-size classes, and at v2
    scale 438 of 2,128 spatial blocks have a unique size, so ~84% of rows
    NEVER MOVE (measured 83-86% on the production seeds). That is not a null.
    Superseded by _torus_shift_perm (2026-09-01)."""
    perm = np.empty(n, dtype=np.int64)
    for size, bs in by_size.items():
        tgt = list(bs); rng.shuffle(tgt)
        for src, dst in zip(bs, tgt):
            perm[order_of[src]] = order_of[dst]
    return perm


def _torus_shift_perm(order, rng, n, min_frac=0.05):
    """TOROIDAL SHIFT null (the registered spatial-null idiom used elsewhere in
    this project, e.g. the B13 lattice torus shift).

    Rows are placed in spatial-block order and one series is cyclically shifted
    against the other by a random offset. Properties that matter here:
      * EVERY row moves (offset is drawn away from 0 and n),
      * within-series spatial autocorrelation is preserved exactly (the
        sequence is intact, only its alignment to the partner changes),
      * the cross-model pairing — the thing under test — is destroyed.
    This replaces the same-size block swap, which left ~84% of rows in place.
    """
    lo = max(1, int(min_frac * n))
    off = int(rng.integers(lo, n - lo))
    perm = np.empty(n, dtype=np.int64)
    perm[order] = order[(np.arange(n) + off) % n]
    return perm


def block_shuffle_null(Aa, Ab, blocks, n_perm=50, seed=0, n_jobs=None,
                       block=4096):
    """Per-feature (of Aa) null distribution of max |corr| against Ab under a
    TOROIDAL SHIFT of Ab along the spatial-block order (`_torus_shift_perm`:
    rows sorted by 5 km cell, then cyclically shifted by a random offset —
    a bijection that moves every row, preserves within-cell contiguity and
    breaks the per-frame pairing). NOT a within-block shuffle: the original
    within-block shuffle left rows in singleton/small blocks fixed (null
    barely permuted; corrected 2026-09-01). Returns (n_perm x dict_a).

    PARALLEL + FEATURE-BLOCKED (2026-08-28). Permutations are independent, so
    they run across processes; each permutation is computed in feature blocks
    and reduced to its row max immediately, so peak memory per worker is
    ~(block x db) floats instead of the full (da x db) correlation matrix
    (at v2 scale: ~0.5 GB instead of 4.3 GB). Determinism changes form: each
    permutation now draws from its OWN seed (seed + 1000*p) rather than a
    shared sequential stream — reproducible, statistically identical, but not
    bit-identical to the pre-2026-08-28 serial implementation (recorded).
    n_jobs defaults to SAE_NULL_JOBS or 8."""
    from concurrent.futures import ProcessPoolExecutor
    blocks = np.asarray(blocks)
    n = len(blocks)
    # spatial-block order: rows of the same 5 km cell sit contiguously, so a
    # cyclic shift preserves within-cell structure while breaking the pairing
    order = np.argsort(blocks, kind="stable")
    if n_jobs is None:
        n_jobs = int(os.environ.get("SAE_NULL_JOBS", "8"))
    seeds = [seed + 1000 * p for p in range(n_perm)]
    nulls = np.empty((n_perm, Aa.shape[1]), dtype=np.float32)
    if n_jobs <= 1:
        _null_init(Aa, Ab, order, n, block)
        for p, sd in enumerate(seeds):
            nulls[p] = _null_one(sd)
        return nulls
    t0 = _time.time()
    import multiprocessing as _mp
    ctx = _mp.get_context("fork")          # inherit the matrices, never pickle
    with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx,
                             initializer=_null_init,
                             initargs=(Aa, Ab, order, n, block)) as ex:
        for p, r in enumerate(ex.map(_null_one, seeds, chunksize=1)):
            nulls[p] = r
            if (p + 1) % 25 == 0 or p == 0:
                el = _time.time() - t0
                _MLOG(f"  null perm {p+1}/{n_perm} ({el:.0f}s, "
                      f"eta {el/(p+1)*(n_perm-p-1):.0f}s)")
    return nulls


def pooled_standardized_pvalues(obs, null_max, live, sd_floor=1e-6):
    """Amendment 5 (2026-09-01) — PRIMARY significance route.

    Per atom i: z_i = (obs_i - mu_i) / sd_i with mu/sd from the atom's OWN
    n_perm null draws; the null reference is the POOL of all live atoms'
    standardised draws (n_perm x n_live values), so the resolution floor is
    1/(n_perm*n_live + 1) (~6e-8 at v2) instead of 1/(n_perm+1), and NO
    parametric extrapolation is involved. The GPD route (kept, reported) was
    the sole basis of every A-side rejection and is anti-conservative on a
    500-draw max-statistic null; the plain empirical route cannot reject
    anything under BH at m ~ 3e4. Pooling assumes the standardised null shape
    is exchangeable across atoms — `homogeneity` reports how far that holds
    (spread of per-atom standardised 95th percentiles; a genuinely
    exchangeable pool has IQR ~ 0). Characterised, not gated."""
    obs = np.asarray(obs, dtype=np.float64)
    N = np.asarray(null_max, dtype=np.float64)
    live = np.asarray(live, dtype=bool)
    mu = N.mean(0)
    sd = N.std(0, ddof=1)
    n_sd_floor = int((sd[live] < sd_floor).sum()) if live.any() else 0
    sd = np.maximum(sd, sd_floor)
    z = (obs - mu) / sd
    if not live.any():
        return np.ones_like(obs), z, {"n_pool": 0, "n_sd_floor": n_sd_floor}
    Zl = (N[:, live] - mu[live]) / sd[live]
    q95 = np.quantile(Zl, 0.95, axis=0)
    pool = np.sort(Zl.ravel())
    n_pool = pool.size
    # count of pooled null z >= z_i (right tail)
    ge = n_pool - np.searchsorted(pool, z, side="left")
    p = (ge + 1.0) / (n_pool + 1.0)
    diag = {"n_pool": int(n_pool),
            "floor": float(1.0 / (n_pool + 1.0)),
            "n_sd_floor": n_sd_floor,
            "homogeneity": {
                "z95_median": float(np.median(q95)),
                "z95_iqr": float(np.subtract(*np.percentile(q95, [75, 25]))),
                "z95_p05": float(np.percentile(q95, 5)),
                "z95_p95": float(np.percentile(q95, 95)),
                "pooled_z95": float(pool[int(0.95 * (n_pool - 1))])}}
    return p, z, diag


def match_pvalues(C, null_max, q=None, gpd=True, min_detect_frac=0.02,
                  live=None, gpd_exceed_frac=0.15):
    """p per (best-match) feature — THREE routes, all returned:

      p_pooled  : pooled-standardised permutation p (Amendment 5, PRIMARY)
      p_gpd     : empirical p with a GPD tail estimate below the empirical
                  floor (legacy primary 2026-08-25..09-01; REPORTED)
      p_emp     : plain empirical (n_ge + 1)/(n_perm + 1)

    Returns ``(p_primary, obs, p_emp, extra)`` where ``extra`` carries every
    route + the z-scores + the pooled diagnostics. If ``live`` is None every
    atom is treated as live for the pool.

    RESOLUTION GUARD (2026-08-25, battery-forced). Under BENJAMINI-HOCHBERG
    the k-th true discovery needs p <= q*k/m; with m features and 500
    permutations the empirical floor 1/501 exceeds that for any k < m/50, so
    the empirical route alone cannot detect anything at production m (32,755
    live 7B atoms). The pooled route resolves to 1/(n_perm*n_live+1).

    GPD settings (review 2026-09-01): tail = top 15% of draws (75 of 500;
    the old 250-of-500 fit half the distribution as "tail"), shape clamped
    >= 0 (a negative shape extrapolates to exactly 0), p clamped no lower
    than floor/10."""
    n_perm = null_max.shape[0]
    obs = np.abs(C).max(1)
    m = len(obs)
    if live is None:
        live = np.ones(m, dtype=bool)
    if q is not None and not gpd:
        need = q * max(min_detect_frac, 1.0 / m)
        if 1.0 / (n_perm + 1) > need:
            raise ValueError(
                f"null resolution insufficient for BH at m={m}: {n_perm} "
                f"permutations give min-p {1.0/(n_perm+1):.5f} > required "
                f"{need:.5f} (= q*{max(min_detect_frac, 1.0/m):.4f}) — raise "
                f"n_perm or enable the GPD tail (gpd=True)")
    ge = (null_max >= obs[None, :]).sum(0)
    p_emp = (ge + 1.0) / (n_perm + 1.0)
    floor = 1.0 / (n_perm + 1.0)
    p_gpd = p_emp.copy()
    if gpd:
        at_floor = np.flatnonzero(p_emp <= floor + 1e-12)
        if len(at_floor):
            n_ex = max(20, int(round(n_perm * gpd_exceed_frac)))
            for i in at_floor:
                p_gpd[i] = min(p_gpd[i], rigor.gpd_tail_pvalue(
                    null_max[:, i], float(obs[i]), tail="right",
                    n_exceed=n_ex, shape_floor=0.0))
        p_gpd = np.maximum(p_gpd, floor / 10.0)
    p_pooled, z, pdiag = pooled_standardized_pvalues(obs, null_max, live)
    extra = {"p_pooled": p_pooled, "p_gpd": p_gpd, "p_emp": p_emp, "z": z,
             "pooled_diag": pdiag, "primary": "pooled_standardized"}
    return p_pooled, obs, p_emp, extra


# ---------------------------------------------------------------------------
# §6.7 — seed-stability prerequisite
# ---------------------------------------------------------------------------
def seed_stable_flags(A_seeds, blocks, n_perm=30, q=0.01, seed=0):
    """Feature (of seed-0) is stable if its max cross-seed |corr| beats the
    block-shuffle null at FDR q against EVERY other seed's dictionary."""
    A0 = A_seeds[0]
    flags = np.ones(A0.shape[1], dtype=bool)
    for s, As in enumerate(A_seeds[1:], 1):
        C = feature_corr(A0, As)
        null = block_shuffle_null(A0, As, blocks, n_perm=n_perm,
                                  seed=seed + 97 * s)
        p, _obs, _pe, _x = match_pvalues(C, null, q=q)
        rej = benjamini_hochberg(np.asarray(p)) <= q
        flags &= np.asarray(rej, dtype=bool)
    return flags


# ---------------------------------------------------------------------------
# §6 assembled — the match stage on a pair of backbones
# ---------------------------------------------------------------------------
def match_backbones(Aa, Ab, blocks, q=0.01, n_perm=50, top=64, seed=0,
                    min_fires=10, ot_reg=0.05):
    """Full §6 protocol for one ordered pair, with asymmetric-dictionary
    accounting (registered 2026-08-25). Coverage is reported in BOTH
    directions over LIVE atoms and never as one scalar; the OT arm runs
    beside the LAP arm so a 35x-asymmetric pair still gets a partner map
    when a 1-1 assignment cannot exist."""
    _MLOG(f"feature_corr start ({Aa.shape} x {Ab.shape})")
    C = feature_corr(Aa, Ab)
    _MLOG("feature_corr done; live masks")
    la, lb = live_mask(Aa, min_fires), live_mask(Ab, min_fires)
    _MLOG(f"live a={int(la.sum())} b={int(lb.sum())}")
    mb = mutual_best(C)
    _MLOG(f"mutual_best {len(mb)}; LAP start (live submatrix)")
    # LAP on LIVE atoms only: dead columns carry zero correlation, scipy drops
    # those explicit zeros and the restricted graph becomes infeasible -> 0
    # pairs, which then read as "no correspondence" when it is an artifact
    # (observed on the 7b<->aim result, 2026-08-29).
    _ia, _ib = np.flatnonzero(la), np.flatnonzero(lb)
    lap = []
    if len(_ia) and len(_ib):
        _sub = np.ascontiguousarray(C[np.ix_(_ia, _ib)])
        lap = [(int(_ia[i]), int(_ib[j])) for i, j in sparse_lap(_sub, top=top)]
        del _sub
    _MLOG(f"LAP {len(lap)} pairs; null A->B start ({n_perm} perms)")
    null = block_shuffle_null(Aa, Ab, blocks, n_perm=n_perm, seed=seed)
    _MLOG("null A->B done; pvalues (empirical + GPD tail)")
    p, obs, p_emp, xa = match_pvalues(C, null, q=q, live=la)
    _MLOG(f"pvalues done (primary={xa['primary']}, pool={xa['pooled_diag'].get('n_pool', 0):,})")

    def _bh_live(pv, lv):
        # BH over the LIVE family only: dead atoms cannot have partners by
        # construction and inflating m with them distorts the threshold
        # (review finding, 2026-09-01).
        out = np.zeros(len(pv), dtype=bool)
        if lv.any():
            out[lv] = np.asarray(benjamini_hochberg(np.asarray(pv[lv])) <= q,
                                 dtype=bool)
        return out
    sig = _bh_live(p, la)                       # PRIMARY: pooled-standardised
    sig_gpd = _bh_live(xa["p_gpd"], la)         # legacy route, reported
    sig_emp = _bh_live(p_emp, la)
    matched = [(i, j) for i, j in lap if sig[i]]
    # OT arm (soft, many-to-one permitted) — computed on the LIVE submatrix
    # only. Dead atoms cannot have partners by construction, and the full
    # dict x dict coupling is 8 GiB at v2 while the live block is ~100 MiB
    # (the OOM that killed a 29 h run, 2026-08-28).
    ia, ib = np.flatnonzero(la), np.flatnonzero(lb)
    ot_j = np.full(C.shape[0], -1, dtype=np.int64)
    ot_conc = np.zeros(C.shape[0], dtype=np.float32)
    ot_ok = np.zeros(C.shape[0], dtype=bool)
    _MLOG(f"OT on live submatrix {len(ia)} x {len(ib)}")
    ot_ratio = float("nan")
    if len(ia) and len(ib):
        sub = np.ascontiguousarray(C[np.ix_(ia, ib)])
        # reg is an ABSOLUTE temperature on |corr|; the fixed 0.5 mass gate was
        # certified at |corr|~0.75 and is unreachable at production magnitudes
        # (review 2026-09-01). Scale reg to the data and report concentration
        # RELATIVE to a column-shuffled control instead of an absolute bar.
        _scale = float(np.percentile(np.abs(sub), 99.5))
        _reg = max(1e-4, _scale / 5.0)
        j_s, conc_s, ok_s = ot_partners(sub, reg=_reg)
        _rng_ot = np.random.default_rng(seed + 31)
        _shuf = sub[:, _rng_ot.permutation(sub.shape[1])]
        _, conc_null, _ = ot_partners(_shuf, reg=_reg)
        # TAIL statistic, not the median: most atoms have no strong partner in
        # either arm, so the median row is identical real-vs-shuffled (measured
        # ratio exactly 1.000) and carries no information. The question is how
        # many atoms concentrate MORE than the shuffled control ever does.
        _bar = float(np.quantile(conc_null, 0.95))
        ot_ratio = float((conc_s > _bar).mean() / 0.05)   # enrichment over 5%
        ot_ok = np.zeros(C.shape[0], dtype=bool)
        ot_ok[ia] = conc_s > _bar
        _MLOG(f"OT reg={_reg:.4f} (99.5pct |corr|={_scale:.3f}) "
              f"frac above shuffled-95th = {(conc_s > _bar).mean():.4f} "
              f"({ot_ratio:.2f}x chance)")
        ot_j[ia] = ib[j_s]
        ot_conc[ia] = conc_s
        del sub
    # direction B->A significance (the reverse view; asymmetry demands it)
    Cb = C.T
    _MLOG(f"null B->A start ({n_perm} perms)")
    nullb = block_shuffle_null(Ab, Aa, blocks, n_perm=n_perm, seed=seed + 7)
    _MLOG("null B->A done")
    pb, obsb, pb_emp, xb = match_pvalues(Cb, nullb, q=q, live=lb)
    sigb = _bh_live(pb, lb)
    sigb_gpd = _bh_live(xb["p_gpd"], lb)
    sigb_emp = _bh_live(pb_emp, lb)
    cov = {
        "n_live_a": int(la.sum()), "n_live_b": int(lb.sum()),
        "asymmetry_ratio": float(max(la.sum(), 1) / max(lb.sum(), 1)),
        "frac_live_a_with_partner": float(sig[la].mean()) if la.any() else 0.0,
        "frac_live_b_with_partner": float(sigb[lb].mean()) if lb.any() else 0.0,
        "n_lap_pairs": len(lap), "n_mutual_best": len(mb),
        "lap_covers_live_a": float(len({i for i, _ in lap} & set(
            np.flatnonzero(la).tolist())) / max(int(la.sum()), 1)),
        "ot_frac_live_a_concentrated": float(ot_ok[la].mean())
        if la.any() else 0.0,
        "ot_concentration_vs_shuffled": ot_ratio,
        "ot_distinct_partners_for_live_a": int(len(set(
            ot_j[la].tolist()))) if la.any() else 0,
    }
    cov["n_sig_empirical_only_a"] = int(sig_emp.sum())
    cov["n_sig_empirical_only_b"] = int(sigb_emp.sum())
    cov["n_sig_gpd_a"] = int(sig_gpd.sum())
    cov["n_sig_gpd_b"] = int(sigb_gpd.sum())
    cov["significance_primary"] = xa["primary"]
    cov["pooled_diag_a"] = xa["pooled_diag"]
    cov["pooled_diag_b"] = xb["pooled_diag"]
    cov["bh_family"] = "live atoms only"
    return {"corr": C, "mutual_best": mb, "lap": lap, "pvals": p,
            "obs_max": obs, "significant": sig, "significant_b": sigb,
            "significant_empirical": sig_emp, "significant_gpd": sig_gpd,
            "significant_b_empirical": sigb_emp, "significant_b_gpd": sigb_gpd,
            "pvals_b": pb, "obs_max_b": obsb,
            "routes_a": xa, "routes_b": xb,
            "null_max_a": null, "null_max_b": nullb,
            "live_a": la, "live_b": lb, "matched": matched,
            "ot_partner": ot_j, "ot_concentration": ot_conc, "ot_ok": ot_ok,
            "coverage": cov,
            # retained for battery/back-compat: fraction of LAP pairs whose
            # A-side feature is significant (NOT a corpus coverage figure)
            "matched_fraction": float(np.mean([sig[i] for i, _ in lap]))
            if lap else 0.0}


# ===========================================================================
# §8 battery — planted-truth generators
# ===========================================================================
def gen_planted(n=6000, d=96, n_atoms=48, k_true=4, zipf_a=1.2,
                coherence=0.2, nuisance_frac=0.35, seed=0):
    """Planted dictionary with controlled atom coherence, Zipf frequencies,
    k_true-sparse nonneg codes, plus a dense nuisance component with a
    decaying spectrum tail (the drowned-family trick, small scale)."""
    rng = np.random.default_rng(seed)
    D = rng.standard_normal((n_atoms, d))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    if coherence > 0:  # pull atoms toward a shared direction
        g = rng.standard_normal(d); g /= np.linalg.norm(g)
        D = (1 - coherence) * D + coherence * g
        D /= np.linalg.norm(D, axis=1, keepdims=True)
    freq = 1.0 / np.arange(1, n_atoms + 1) ** zipf_a
    freq /= freq.sum()
    codes = np.zeros((n, n_atoms), dtype=np.float32)
    for i in range(n):
        on = rng.choice(n_atoms, size=k_true, replace=False, p=freq)
        codes[i, on] = rng.uniform(0.5, 2.0, size=k_true)
    X = codes @ D
    tail_dim = d
    eigs = 1.0 / np.arange(1, tail_dim + 1) ** 1.1
    tail = rng.standard_normal((n, tail_dim)) * np.sqrt(eigs)
    tail_energy = nuisance_frac * np.linalg.norm(X) / max(
        np.linalg.norm(tail), 1e-9)
    X = X + tail * tail_energy
    return X.astype(np.float32), D, codes, freq


def recovery_stats(W_dec, D_true, codes_true, A_fit):
    """Hungarian atom-cosine recovery + code-support MCC vs planted truth."""
    from scipy.optimize import linear_sum_assignment
    W = W_dec / np.maximum(np.linalg.norm(W_dec, axis=1, keepdims=True), 1e-12)
    S = np.abs(W @ D_true.T)
    ri, ci = linear_sum_assignment(-S)
    cos = S[ri, ci]
    # code support agreement for well-recovered atoms (cos ≥ .8)
    ok = cos >= 0.8
    mcc = []
    Afit = np.asarray(A_fit.todense()) if hasattr(A_fit, "todense") else A_fit
    for f, t in zip(ri[ok], ci[ok]):
        a = Afit[:, f] > 0
        b = codes_true[:, t] > 0
        tp = np.sum(a & b); tn = np.sum(~a & ~b)
        fp = np.sum(a & ~b); fn = np.sum(~a & b)
        denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc.append(((tp * tn - fp * fn) / denom) if denom > 0 else 0.0)
    # excess capacity read by TRUTH-alignment (the resampler converts dead
    # atoms into weak nuisance atoms, so the dead flag under-reads excess)
    excess_frac = float(np.mean(np.abs(W @ D_true.T).max(1) < 0.8))
    return {"recovered_frac_cos80": float(np.mean(cos >= 0.8)),
            "median_cos": float(np.median(cos)),
            "median_mcc": float(np.median(mcc)) if mcc else 0.0,
            "excess_frac": excess_frac}


def gen_two_views(n=6000, d=96, n_shared=32, n_private=8, k_true=3,
                  noise=0.08, seed=0):
    """Two 'backbones' = orthogonal transforms of shared latents + per-view
    private features + noise. Ground truth: shared atoms must match through
    the planted correspondence; private must stay unmatched. Returns
    (views, codes, shared_dicts_per_view) — the transformed true dictionaries
    let the battery identify WHICH fitted features recover shared atoms."""
    rng = np.random.default_rng(seed)
    X, D, codes, _ = gen_planted(n=n, d=d, n_atoms=n_shared, k_true=k_true,
                                 nuisance_frac=0.15, seed=seed)
    views, true_dicts = [], []
    for v in range(2):
        Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
        Dp = rng.standard_normal((n_private, d))
        Dp /= np.linalg.norm(Dp, axis=1, keepdims=True)
        cp = np.zeros((n, n_private), dtype=np.float32)
        on = rng.random((n, n_private)) < 0.05
        cp[on] = rng.uniform(0.5, 2.0, size=int(on.sum()))
        Xv = (X + cp @ Dp) @ Q + noise * rng.standard_normal((n, d))
        views.append(Xv.astype(np.float32))
        true_dicts.append((D @ Q).astype(np.float32))
    return views, codes, true_dicts


def battery_blocks(n, block=200, seed=0, heterogeneous=True):
    """Synthetic 'spatial' blocks. HETEROGENEOUS sizes by default (2026-09-01):
    the previous equal-size version gave every block the same size, so the
    same-size-swap null looked fine in the battery while leaving ~84% of rows
    in place on real data, where block sizes are highly unequal. Production
    fidelity means the battery must reproduce that size heterogeneity."""
    if not heterogeneous:
        return (np.arange(n) // block).astype(np.int64)
    rng = np.random.default_rng(seed)
    sizes, tot = [], 0
    while tot < n:
        s_ = 1 if rng.random() < 0.2 else int(rng.integers(2, 3 * block))
        sizes.append(min(s_, n - tot)); tot += sizes[-1]
    return np.repeat(np.arange(len(sizes)), sizes).astype(np.int64)[:n]


def null_validity(blocks, seed=0, n_draw=5):
    """Fraction of rows the null actually MOVES. A null that leaves rows in
    place cannot break the association it is meant to test; this is the check
    whose absence let a broken null ship (2026-09-01)."""
    blocks = np.asarray(blocks); n = len(blocks)
    order = np.argsort(blocks, kind="stable")
    moved = []
    for p in range(n_draw):
        rng = np.random.default_rng(1000 * p + seed)
        perm = _torus_shift_perm(order, rng, n)
        moved.append(float((perm != np.arange(n)).mean()))
    return float(np.mean(moved))


# ===========================================================================
# The battery runner
# ===========================================================================
def run_battery(fit_fn, encode_fn, verbose=True) -> dict:
    """Certify fit + matcher end-to-end on planted truth. fit_fn/encode_fn are
    injected from sae.py (fit_sae / encode_csr wrappers) so the battery
    exercises the REAL production code paths."""
    res = {}

    # Arm 1 — planted-dictionary recovery + dead-rate ACCURACY (§8: with
    # dict 96 over 48 true atoms, ~50% dead is the CORRECT reading — the
    # gate tests that the fit REPORTS reality, not that dead is low)
    X, D, codes, _ = gen_planted(seed=0)
    p, rep = fit_fn(X, dict_size=96, k=4, seed=0)
    A = encode_fn(p, X)
    W = p["W_dec"].detach().cpu().numpy()
    res["recovery"] = recovery_stats(W, D, codes, A)
    res["recovery"]["dead_frac"] = rep["dead_frac"]
    res["recovery"]["dead_expected"] = (96 - 48) / 96.0

    # Arm 2 — absorption/splitting probe: parent⊃child hierarchy must be
    # MEASURED (child atoms' decoder cosine to parent direction reported)
    rng = np.random.default_rng(7)
    parent = rng.standard_normal(96); parent /= np.linalg.norm(parent)
    kids = parent[None, :] * 0.6 + 0.4 * rng.standard_normal((4, 96))
    kids /= np.linalg.norm(kids, axis=1, keepdims=True)
    ch_codes = np.zeros((5000, 4), dtype=np.float32)
    on = rng.random((5000, 4)) < 0.15
    ch_codes[on] = rng.uniform(0.5, 2.0, size=int(on.sum()))
    par_act = (ch_codes.sum(1) > 0).astype(np.float32)[:, None]
    Xh = ch_codes @ kids + par_act * parent * 0.8
    Xh += 0.05 * rng.standard_normal(Xh.shape)
    ph, _ = fit_fn(Xh.astype(np.float32), dict_size=32, k=3, seed=0)
    Wh = ph["W_dec"].detach().cpu().numpy()
    Wh /= np.maximum(np.linalg.norm(Wh, axis=1, keepdims=True), 1e-12)
    par_cos = np.abs(Wh @ parent)
    kid_cos = np.abs(Wh @ kids.T).max(1)
    # absorption measured: atoms strongly aligned with BOTH parent and a kid
    absorbed = float(np.mean((par_cos > 0.5) & (kid_cos > 0.5)))
    res["absorption"] = {"measured_overlap_frac": absorbed,
                         "flagged": bool(absorbed > 0.0 or
                                         float(par_cos.max()) > 0.6)}

    # Arm 3 — two-view known answer + negative control. The §8 demand is
    # precise: fitted features that RECOVER a shared atom must match; the
    # matched-fraction denominator is those features, never the whole dict
    # (excess/dead/private features have nothing to match by construction).
    views, _, true_dicts = gen_two_views(seed=1)
    fits, acts, shared_mask = [], [], []
    for v, Xv in enumerate(views):
        pv, _ = fit_fn(Xv, dict_size=64, k=3, seed=0)
        fits.append(pv)
        acts.append(encode_fn(pv, Xv))
        Wv = pv["W_dec"].detach().cpu().numpy()
        Wv = Wv / np.maximum(np.linalg.norm(Wv, axis=1, keepdims=True), 1e-12)
        shared_mask.append((np.abs(Wv @ true_dicts[v].T).max(1)) >= 0.8)
    blocks = battery_blocks(views[0].shape[0])
    m = match_backbones(acts[0], acts[1], blocks, n_perm=500, seed=3)
    sm = shared_mask[0]
    shared_sig = m["significant"][sm]
    nonshared_sig = m["significant"][~sm]
    res["two_view"] = {
        "n_shared_recovering": int(sm.sum()),
        "shared_matched_fraction": float(shared_sig.mean()) if sm.any() else 0.0,
        "nonshared_matched_fraction": float(nonshared_sig.mean())
        if (~sm).any() else 0.0,
        "n_matched": len(m["matched"])}
    # Arm 3b — ASYMMETRIC dictionaries (registered 2026-08-25). The real
    # fits are 30,166 vs 870 live atoms; certify that (a) shared structure
    # is still found from BOTH directions when one dictionary is ~10x
    # larger, (b) the OT arm concentrates onto real partners, (c) coverage
    # is direction-explicit. Same planted views, wildly different budgets.
    p_big, _ = fit_fn(views[0], dict_size=256, k=3, seed=0)
    p_small, _ = fit_fn(views[1], dict_size=24, k=3, seed=0)
    A_big, A_small = encode_fn(p_big, views[0]), encode_fn(p_small, views[1])
    masym = match_backbones(A_big, A_small, blocks, n_perm=500, seed=5)
    cov = masym["coverage"]
    # OT partner concentration on the SMALL side's real structure vs a
    # scrambled control (the null the concentration statistic needs)
    rng_a = np.random.default_rng(11)
    A_scr = A_small[rng_a.permutation(A_small.shape[0])]
    m_scr = match_backbones(A_big, A_scr, blocks, n_perm=500, seed=6)
    res["asymmetric"] = {
        "asymmetry_ratio": cov["asymmetry_ratio"],
        "frac_live_a_with_partner": cov["frac_live_a_with_partner"],
        "frac_live_b_with_partner": cov["frac_live_b_with_partner"],
        "ot_concentrated_real": cov["ot_frac_live_a_concentrated"],
        "ot_concentrated_scrambled":
            m_scr["coverage"]["ot_frac_live_a_concentrated"],
        "b_side_partner_lift": cov["frac_live_b_with_partner"]
        - m_scr["coverage"]["frac_live_b_with_partner"]}

    # Arm 3c — subspace seed stability (registered 2026-08-25): fit the SAME
    # view at three seeds; the top-r decoder spans must agree far past the
    # r where per-atom matching starts failing.
    Wseeds = []
    for sd in (0, 1, 2):
        pv, _ = fit_fn(views[0], dict_size=64, k=3, seed=sd)
        Wv = pv["W_dec"].detach().cpu().numpy()
        Wv = Wv / np.maximum(np.linalg.norm(Wv, axis=1, keepdims=True), 1e-12)
        act = encode_fn(pv, views[0])
        from scipy import sparse as _sp
        cnt = (np.asarray((act != 0).sum(0)).ravel() if _sp.issparse(act)
               else (np.asarray(act) != 0).sum(0))
        Wseeds.append(Wv[np.argsort(-cnt)])          # by usage, so top-r means
    grid, r_ok = subspace_seed_stability(Wseeds, r_grid=(4, 8, 16))
    res["subspace_seed_stability"] = {"per_r": grid, "largest_r_at_bar": r_ok}

    # negative control: view B refit on INDEPENDENT planted data
    Xind, _, _, _ = gen_planted(seed=99)
    pind, _ = fit_fn(Xind, dict_size=64, k=3, seed=0)
    Aind = encode_fn(pind, Xind)
    mneg = match_backbones(acts[0], Aind, blocks, n_perm=500, seed=4)
    res["negative_control"] = {
        "false_match_fraction": float(np.mean(mneg["significant"]))}

    # Arm 4 — frequency-power curve (MDE floor on synthetic truth)
    Xr, Dr, cr, fr = gen_planted(n=8000, n_atoms=48, zipf_a=1.6, seed=5)
    pr, _ = fit_fn(Xr, dict_size=96, k=4, seed=0)
    Ar = encode_fn(pr, Xr)
    Wr = pr["W_dec"].detach().cpu().numpy()
    rec = recovery_stats(Wr, Dr, cr, Ar)
    from scipy.optimize import linear_sum_assignment
    Wn = Wr / np.maximum(np.linalg.norm(Wr, axis=1, keepdims=True), 1e-12)
    S = np.abs(Wn @ Dr.T)
    ri, ci = linear_sum_assignment(-S)
    recovered = S[ri, ci] >= 0.8
    order = np.argsort(-fr[ci])
    half = len(order) // 2
    res["freq_power"] = {
        "common_half_recovered": float(np.mean(recovered[order[:half]])),
        "rare_half_recovered": float(np.mean(recovered[order[half:]])),
        "mde_note": "rare-half recovery is the measured floor; a rare "
                    "unmatched feature is 'underpowered', never model-specific"}

    # ---- gates ----
    # NULL VALIDITY (2026-09-01): on production-like heterogeneous blocks the
    # null must move essentially every row.
    _hb = battery_blocks(6000, 200, seed=0, heterogeneous=True)
    res["null_validity"] = {"frac_rows_moved": null_validity(_hb),
                            "n_blocks": int(len(np.unique(_hb)))}
    gates = {
        "null_actually_permutes": res["null_validity"]["frac_rows_moved"] >= 0.99,
        "recovery_cos80": res["recovery"]["recovered_frac_cos80"] >= 0.85,
        "recovery_mcc": res["recovery"]["median_mcc"] >= 0.7,
        # excess-capacity ACCURACY: fitted atoms NOT aligned to truth must
        # ≈ the planted excess (dict 96 − 48 true → 0.5); the dead FLAG
        # under-reads it because resampling converts dead → weak nuisance
        "excess_capacity_accuracy": abs(res["recovery"]["excess_frac"]
                                        - res["recovery"]["dead_expected"])
        <= 0.15,
        "absorption_flagged": res["absorption"]["flagged"],
        "two_view_shared_matched":
            res["two_view"]["shared_matched_fraction"] >= 0.8,
        "two_view_private_unmatched":
            res["two_view"]["nonshared_matched_fraction"] <= 0.3,
        "asym_shared_found_both_directions": (
            res["asymmetric"]["frac_live_a_with_partner"] >= 0.3
            and res["asymmetric"]["frac_live_b_with_partner"] >= 0.5),
        # OT arm: REPORTED, NOT GATED (2026-09-01). Its control is invalid by
        # construction — column-shuffling permutes WHICH partner a row points
        # at but preserves the row's value distribution, so per-row
        # concentration is unchanged (measured 0.0488 real AND shuffled on
        # planted data with clean 0.75 partners). A valid control needs
        # concentration computed on a NULL CORRELATION MATRIX (torus-shifted),
        # not a column shuffle. Until that is built the arm carries no
        # verdict; the direction-explicit coverage statistics stand alone.
        "asym_b_side_lift_positive":
            res["asymmetric"]["b_side_partner_lift"] > 0.2,
        "subspace_seed_stability":
            res["subspace_seed_stability"]["largest_r_at_bar"] >= 4,
        "negative_control": res["negative_control"]["false_match_fraction"]
        <= 0.05,
        # the frequency curve is a MEASUREMENT; the gate is non-inversion
        # (flat is a legitimate outcome at battery scale — no floor to find)
        "freq_power_no_inversion": (res["freq_power"]["common_half_recovered"]
                                    >= res["freq_power"]["rare_half_recovered"]
                                    - 0.05),
    }
    res["gates"] = gates
    res["verdict"] = "PASS" if all(gates.values()) else "FAIL"
    if verbose:
        for k, v in gates.items():
            print(f"  gate {k}: {'PASS' if v else 'FAIL'}", flush=True)
        print(f"[battery] verdict: {res['verdict']}", flush=True)
    return res


def _module_sha():
    """SHA over EVERY module the verdict depends on. rigor.py owns the GPD tail
    estimator and benjamini_hochberg but was NOT covered before 2026-09-01, so
    the significance path could change without re-certification."""
    import hashlib as _h
    h = _h.sha1()
    for f in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "sae_match.py"),
              os.path.join(os.path.dirname(os.path.abspath(__file__)), "sae.py"),
              os.path.join(os.path.dirname(os.path.dirname(
                  os.path.abspath(__file__))), "rigor.py")):
        if os.path.exists(f):
            h.update(open(f, "rb").read())
    return h.hexdigest()


def write_marker(res: dict):
    os.makedirs(BATTERY_DIR, exist_ok=True)
    import datetime as dt
    payload = {"verdict": res["verdict"], "gates": res["gates"],
               "module_sha1": _module_sha(),
               "covers": "sae_match.py + sae.py + rigor.py (GPD/BH owner)",
               "utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    with open(os.path.join(BATTERY_DIR, "battery_report.json"), "w") as f:
        json.dump({k: v for k, v in res.items() if k != "corr"}, f,
                  indent=1, default=float)
    if res["verdict"] == "PASS":
        with open(MARKER, "w") as f:
            json.dump(payload, f, indent=1)
        print(f"[battery] marker written: {MARKER}", flush=True)
    else:
        if os.path.exists(MARKER):
            os.remove(MARKER)
        print("[battery] FAIL — marker absent/removed", flush=True)


def marker_valid() -> bool:
    """Verdict stages call this: marker exists AND module sha matches."""
    if not os.path.exists(MARKER):
        return False
    rec = json.load(open(MARKER))
    return rec.get("module_sha1") == _module_sha()
