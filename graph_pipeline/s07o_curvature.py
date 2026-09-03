"""
Step 07o: Local manifold curvature — second-order geometry at sampled points  (standalone)
==========================================================================================
The clusterability suite (s07g/s07i/s07j/s07m) characterises the embedding manifold's
FIRST-order structure (connectivity, density modes, intrinsic dimension). This step adds
the SECOND order: local extrinsic curvature proxies at a stratified sample of points —
where does the manifold bend? High-curvature loci are candidate TRANSITION ZONES of the
continuum (the geometric complement to the s16 spatial gradient field: s16 measures change
across geographic space, s07o measures bending in embedding space).

At each sampled point (stratified spatial sample, default 50k, NEVER all points) the
k-neighborhood comes from the s04 kNN artifacts; local PCA runs at TWO scales (k and k/2)
and three residual-based proxies are computed:
  1. **residual-variance ratio** beyond the local tangent dimension d_t (per scale) —
     the classic local-PCA flatness descriptor. CAVEAT (the drowned/dispersion lesson,
     results_1_audit + gap V2): in high ambient D this ratio is diluted by isotropic
     noise identically at both scales — reported as a DESCRIPTOR.
  2. **scale-dependence of the tangent fit** — slope of log(residual variance in the top
     m_normal normal PCs) vs log(tangent radius) between the k/2 and k scales. Noise is
     scale-free (slope ~ 0); curvature displacement grows ~ radius^2, its variance
     ~ radius^4 (slope -> 4). Restricted to the top normal PCs precisely so ambient-noise
     dilution cannot flatten it (the v1-dispersion failure mode, avoided by construction).
     BOTH scales are measured in the k-scale PC FRAME (fixed directions): re-estimating
     the frame at k/2 re-selects the Marchenko-Pastur edge at the smaller n and biases
     the slope negative even on a true sphere (battery-discovered defect of the naive
     two-eigendecomposition form).
  3. **quadratic-fit normal curvature** kappa — regress the neighborhood's displacement
     along the top m_normal normal PCs on the quadratic monomials of the top d_q tangent
     coordinates; kappa = sqrt(sum_nu ||H_nu||_F^2 / d_q) from the fitted Hessians (a
     2-sphere of radius r reads kappa = 1/r; a saddle with principal curvatures +-1/r
     reads the same 1/r — magnitude, not sign). Coefficients are DEBIASED by their exact
     least-squares sampling variance (per-normal, clipped at 0), so pure noise reads ~0
     instead of a sigma/R^2 floor; `kappa_raw` keeps the undebiased value as a
     diagnostic. `umbilicity` = |trace H_0| / (||H_0||_F sqrt(d_q)) in [0,1] separates
     sphere-like (~1) from saddle-like (~0) bending.
Tangent dimension d_t: per-point max-eigengap rule by default (searched over
1..dt_search, default 40 so intrinsic dims up to the measured full-scale IDs ~25 are
REACHABLE), or fixed via --tangent-dim. A point whose auto-selected d_t hits the
search boundary is marked INVALID (`dt_boundary`): the true tangent dim may lie
beyond the range, and an under-selected d_t turns tangent variance into fake
curvature (the review-measured flat-20 inversion). d_q = min(d_t, d_cap) keeps the
quadratic design solvable at n = k+1 points. Near-duplicate twins are masked at the
project's tol=0.05 convention (s07g/s07j) in TWO layers: base-point prefix mask
(chord d = sqrt(2-2S) from the s04 similarity artifacts) AND neighbor-neighbor
greedy dedup inside each candidate list (two sequence frames of the same scene that
are far from the base but ~0 from each other would otherwise duplicate design rows
and bias sig2/the debias — the s07j prefix-vs-dedup lesson). A neighborhood is
valid only with a FULL HOUSE of k_hi surviving candidates.

INTERPRETATION CONTRACT:
  * Absolute kappa on the real data includes the unit-sphere ambient baseline (all
    embeddings are L2-normed, so the great sphere alone contributes curvature ~1).
    The exported field is interpreted RELATIVELY (quantiles); never quote absolute
    kappa as "the manifold's curvature".
  * High-curvature region extraction yields CANDIDATE transition zones — a
    characterisation to be cross-read with s16 and the soft-mixture entropy, not a gate.

CERTIFICATION IS THE GATE (known-answer battery, synthetic_validation.py doctrine):
`certify` generates in-script synthetics with KNOWN curvature — 2-spheres of radii
0.5/1/2 (recovered kappa must rank-order and scale ~1/r), a flat plane (~0), a saddle
(nonzero, correct relative magnitude), PLUS flat + curved manifolds at intrinsic dims
13/20/25 (the REAL operating regime: full-scale IDs are 7B~25 / vith~20 / vjepa2~13,
s07m) — all embedded in high dim under ambient noise plus a drowned-archipelago-style
nuisance tail (7B-like power-law spectrum lambda_i ~ i^-1.016, mass parameterized by
tau) — and scores the SAME estimator code used on the real data. The high-ID gate is
`flat_K must read FAR below curved_K` at every K (and curved_K must actually be
detected): a battery certified only on 2-manifolds cannot see the high-ID inversion
(flat-20 reading MORE curvature than a true curved-20 — the measured pre-fix defect)
and would certify an instrument that misreads the data it actually runs on. The REAL
neighbor-construction path (`_compute_shard`: s04 sims->chord conversion, prefix twin
mask, neighbor-neighbor dedup, full-house rule) is exercised by a dedicated gated
check on a twin-injected dataset in s04 artifact format, and is part of the estimator
fingerprint. If any gate tolerance fails, the instrument records `certified: false`
and every real-data aggregate runs REPORT-ONLY: distributions and the field parquet
are still exported, but `verdict` is null and an UNCERTIFIED banner heads the report —
a graceful, ACCEPTABLE outcome, never a silent fallback (project decision: curvature
ships only if certified; a failing battery is the honest record that local quadratic
curvature is not readable in the operating regime, e.g. because k-neighborhoods on an
ID~20+ manifold at any feasible n subtend O(1)-radian patches). The certification
report pins TWO source fingerprints — the estimator set (whose change stales real-data
caches) and the battery set incl. tolerances (whose change stales certification);
verdicts are refused until the battery is re-run. Real (non-synthetic) variants get a
verdict ONLY from a FULL-scale certification; tiny-scale certification is a smoke
qualification. NOTE the iid tail is the WORST-case nuisance model for a *local*
instrument (position-independent variance at global scale vs signal at neighborhood
scale); the real 7B tail is spatially structured, so the certified tau understates the
tolerable structured-tail mass. The tau frontier is characterised (INFO, never gated)
by the built-in sweep.

NOT in run_pipeline.STEPS; run explicitly (per variant):
    REDUCTION_TAG=native4096 conda run -n baukultur_vpr python s07o_curvature.py certify
    REDUCTION_TAG=native4096 conda run -n baukultur_vpr python s07o_curvature.py run
Stages (checkpoint-driven, each skips existing outputs; --force rebuilds):
    certify | sample | estimate | aggregate | run (= sample+estimate+aggregate) | status
Outputs (variant/tag-scoped, config conventions):
    curvature_sample_{tag}.npz          stratified sample (indices + coords)
    curvature_points_{tag}.parquet      per-point proxies (+ .meta.json provenance)
    curvature_field_{tag}.parquet       exportable spatial field (+ flags/region ids)
    curvature_regions_{tag}.json        high-curvature regions (candidate transitions)
    curvature_report_{tag}.{json,md}    distribution + (certified-only) verdict
Certification artifacts: $CURVATURE_CERT_DIR (default outputs_synthetic/curvature_battery/)
    curvature_certification.{json,md} + CURVATURE_BATTERY_CERTIFIED.marker (marker is
    informational only — the GATE reads the json + fingerprint, never the marker).
Selftest (CPU-only, tiny synthetic, no real artifacts, n<=3000 per dataset):
    python s07o_curvature.py --selftest
"""

from __future__ import annotations

import os
import sys
import json
import time
import shutil
import hashlib
import inspect
import argparse
import tempfile
import subprocess
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import config  # noqa: E402

# --- instrument defaults ----------------------------------------------------
DEFAULT_SAMPLE_SIZE = 50_000
DEFAULT_K_HI = 64            # neighborhood scale k (k_lo = k//2 unless overridden)
DEFAULT_TOL = 0.05           # twin-mask distance (project convention, s07g/s07j)
DEFAULT_D_CAP = 8            # max tangent dims entering the quadratic fit
DEFAULT_M_NORMAL = 3         # normal PCs fitted / used for the slope proxy
DEFAULT_DT_SEARCH = 40       # max-eigengap search range for the tangent dim.
                             # MUST cover the real operating IDs (7B~25/vith~20/
                             # vjepa2~13, s07m): at 16 the rule could not even
                             # reach d_t=20 and read tangent variance as fake
                             # curvature (review-measured flat-20 inversion).
                             # Auto-selected d_t hitting this boundary => the
                             # point is marked INVALID (dt_boundary).
DEFAULT_SHARD = 4096         # points per resumable estimate shard
DEFAULT_SUBBATCH = 256       # points per in-memory einsum/gather block
DEFAULT_STRATA_CELL_M = 5_000.0
DEFAULT_REGION_CELL_M = 2_000.0
DEFAULT_HIGH_Q = 0.90        # high-curvature quantile (points AND cell medians)
DEFAULT_MIN_CELL_COUNT = 5

# --- certification (the gate) ----------------------------------------------
CERT_DIR_DEFAULT = os.path.join(BASE, "outputs_synthetic", "curvature_battery")
CERT_REPORT_NAME = "curvature_certification.json"
CERT_MARKER_NAME = "CURVATURE_BATTERY_CERTIFIED.marker"

# Registered battery operating points. noise_sigma is per-ambient-coordinate;
# tail_tau = tail/signal TOTAL variance ratio with the drowned power-law spectrum.
# tau is small BY NECESSITY for a local second-order instrument: an iid tail at
# global variance is pure position-independent noise at neighborhood scale (see
# module docstring); the frontier sweep characterises degradation beyond it.
# n is chosen so the k-neighborhood patch stays in the operating regime
# (theta ~ 2 sqrt(k/n) ~ 0.18 rad): the battery certifies the ESTIMATOR at a
# meaningful patch scale — inflating n only shrinks the second-order signal
# below any fixed noise floor, a scale statement, not an estimator property.
CERT_PARAMS_FULL = dict(scale="full", n=8_000, D=64, k_hi=64, k_lo=32,
                        n_eval=2_000, noise_sigma=0.001, tail_tau=3e-4, seed=0)
CERT_PARAMS_TINY = dict(scale="tiny", n=2_500, D=48, k_hi=48, k_lo=24,
                        n_eval=600, noise_sigma=0.001, tail_tau=3e-4, seed=0)
CERT_TAU_SWEEP = (3e-4, 1e-3, 3e-3, 1e-2, 1e-1)   # INFO frontier, never gated

SPHERE_RADII = (0.5, 1.0, 2.0)
PLANE_DOMAIN_R = 3.0         # disk radius; patch regime ~ the larger spheres (a
                             # denser flat control only raises its OWN fit floor)
SADDLE_RS = 2.5              # z = (x^2 - y^2) / (2 * SADDLE_RS): center kappa 1/2.5
SADDLE_DOMAIN_R = 1.5        # max |grad z| = 0.6 (keeps graph-metric attenuation mild)

# High-intrinsic-dim battery family (the REAL operating regime, s07m: 7B~25,
# vith~20, vjepa2~13): flat K-balls vs curved K-spheres at matched ID. The gate
# is flat_K << curved_K — the exact contrast the pre-fix estimator inverted.
HIGHID_DIMS = (13, 20, 25)
HIGHID_SPHERE_R = 4.0        # curved_K = K-sphere radius 4 -> truth kappa 0.25
HIGHID_FLAT_R = 3.0          # flat_K = uniform K-ball radius 3 -> truth kappa 0

# Gate tolerances (registered; part of the certification fingerprint).
CERT_TOL = dict(
    sphere_abs_band=(0.5, 2.0),      # median kappa within this x of 1/r
    sphere_ratio_band=(1.4, 2.8),    # adjacent-radius kappa ratio (true 2.0)
    plane_max_rel=0.4,               # plane kappa < this x sphere_r20 kappa
    saddle_abs_band=(0.4, 1.8),      # saddle median kappa vs 1/SADDLE_RS (domain-
                                     # median graph attenuation ~0.8 is expected)
    saddle_plane_min_ratio=1.5,      # saddle must clearly exceed the flat floor
    slope_contrast_min=0.25,         # slope(sphere_r050) - slope(plane). Plane
                                     # reads 0.00 at both scales; the sphere
                                     # contrast is patch-regime-dependent
                                     # (~1.5 at theta~0.28, ~0.4 at theta~0.18
                                     # where the registered tail reaches the
                                     # top-normal scale) and seed-stable —
                                     # 0.25 clears both regimes with margin;
                                     # the tau sweep owns the frontier beyond.
    min_valid_frac=0.95,
    # --- high-ID gates (the review-mandated regime; tuned on probe seeds
    # 1001/2002, certified ONLY at the registered battery seed — disjoint) ---
    highid_flat_curved_max_ratio=0.4,  # kappa(flat_K) <= this x kappa(curved_K)
                                       # for EVERY K in HIGHID_DIMS ("flat reads
                                       # FAR below curved"); the pre-fix code
                                       # measured ratio 1.6 at K=20 (inverted)
    highid_curved_min=0.10,            # curved_K must be DETECTED (>= 40% of
                                       # truth 0.25) or the ratio is vacuous —
                                       # an estimator blind at high ID cannot
                                       # certify by reading 0 everywhere
    # --- real-path (s04-format) neighbor-construction gate -------------------
    real_path_kappa_band=(0.75, 1.33), # _compute_shard on the twin-injected
                                       # cloud (tol=0.05) vs brute twin-free
    real_path_min_infiltration=0.30,   # with tol=0 the twins MUST reach the
                                       # neighborhoods (the check has teeth)
    real_path_min_valid=0.90,
)


# ===========================================================================
# Core estimator (FINGERPRINTED — touching these invalidates certification)
# ===========================================================================
def _tangent_dim_maxgap(lam, d_max):
    """Max-eigengap tangent dimension: d_t = argmax_i lam_i/lam_{i+1} over
    i in [1, d_max] (1-based). Standard local-PCA rule; on the battery's known
    2-manifolds the gap at i=2 is decisive (tangent variance ~ rho^2/4 vs
    curvature/noise variance orders below). Gaps INTO the numerical-rank floor
    are excluded: on noise-free data the largest gap is always the rank
    boundary (lam ~ 0), which would swallow the normal/curvature directions
    into the tangent block."""
    m = int(min(d_max, len(lam) - 1))
    if m < 1:
        return 1
    eps = max(float(lam[0]), 1e-300) * 1e-12
    valid = lam[1:m + 1] > lam[0] * 1e-9
    if not valid.any():
        return 1
    r = np.where(valid, (lam[:m] + eps) / (lam[1:m + 1] + eps), -np.inf)
    return int(np.argmax(r)) + 1


def _quad_normal_curvature(scores, d_t, d_q, m_n):
    """Quadratic fit of normal displacement on tangent coordinates.

    scores: (n, rank) PC coordinates of the centered neighborhood (columns are
    principal directions, descending variance). Tangent block = the first d_t
    columns (fit uses the top d_q of them, standardized for conditioning);
    normal block = columns d_t .. d_t+m_n-1. For each normal column, least
    squares on [1, t_a, t_a t_b (a<=b)] yields the Hessian H (h_aa = 2 c_aa,
    h_ab = c_ab, unscaled back through the standardization). Sampling variance
    of every coefficient (sigma_hat^2 * diag((A'A)^-1), sigma_hat from the fit
    residual) debiases ||H||_F^2 per normal (clipped at 0) so pure noise reads
    ~0 rather than a sigma/R^2 floor.

    Returns (fro2_deb_sum, fro2_raw_sum, trace0, fro0) or None if unfittable.
    """
    n = scores.shape[0]
    T = scores[:, :d_q]
    s = T.std(axis=0)
    if not np.all(s > 0):
        return None
    Tn = T / s
    cols = [np.ones(n)]
    cols += [Tn[:, a] for a in range(d_q)]
    pairs = [(a, b) for a in range(d_q) for b in range(a, d_q)]
    cols += [Tn[:, a] * Tn[:, b] for a, b in pairs]
    A = np.stack(cols, axis=1)
    p = A.shape[1]
    if n < p + 4:
        return None
    Nrm = scores[:, d_t:d_t + m_n]
    AtA = A.T @ A
    AtA += np.eye(p) * (np.trace(AtA) / p * 1e-10)   # ridge for exact ties only
    try:
        AtA_inv = np.linalg.inv(AtA)
    except np.linalg.LinAlgError:
        return None
    C = AtA_inv @ (A.T @ Nrm)                        # (p, m_n)
    resid = Nrm - A @ C
    sig2 = (resid ** 2).sum(axis=0) / max(n - p, 1)  # per-normal residual var
    dinv = np.diag(AtA_inv)
    off = 1 + d_q
    fro2_raw_nu = np.zeros(m_n)
    fro2_noise_nu = np.zeros(m_n)
    trace0 = 0.0
    fro0_sq = 0.0
    for j, (a, b) in enumerate(pairs):
        c = C[off + j, :]                            # (m_n,)
        var_c = sig2 * dinv[off + j]
        if a == b:
            h = 2.0 * c / (s[a] * s[a])
            var_h = 4.0 * var_c / (s[a] ** 4)
            w = 1.0
        else:
            h = c / (s[a] * s[b])
            var_h = var_c / (s[a] ** 2 * s[b] ** 2)
            w = 2.0                                  # symmetric off-diagonal pair
        fro2_raw_nu += w * h * h
        fro2_noise_nu += w * var_h
        if a == b:
            trace0 += h[0]
        fro0_sq += w * h[0] * h[0]
    fro2_deb = float(np.clip(fro2_raw_nu - fro2_noise_nu, 0.0, None).sum())
    return fro2_deb, float(fro2_raw_nu.sum()), float(trace0), float(np.sqrt(fro0_sq))


def curvature_proxies_batch(nbh, k_lo, tangent_dim=0, d_cap=DEFAULT_D_CAP,
                            m_normal=DEFAULT_M_NORMAL, dt_search=DEFAULT_DT_SEARCH):
    """Curvature proxies for a batch of neighborhoods.

    nbh: (B, n_hi, D) — row 0 the base point, rows 1.. its nearest valid
    neighbors ASCENDING by distance (so nbh[:, :k_lo+1] is the k/2-scale
    neighborhood). The SAME function serves the real-data path and the
    certification battery — that identity is what certification certifies.

    The k/2-scale statistics are measured in the k-scale PC FRAME (the inner
    subset's variance along the FIXED tangent/normal directions found at scale
    k): a second eigendecomposition at n_lo re-selects the Marchenko-Pastur
    edge of the smaller sample and reads MORE noise variance at the smaller
    scale, driving the slope negative even on a true sphere (battery finding).

    Auto-selected d_t hitting the dt_search boundary marks the point INVALID
    (`dt_boundary` True, ok False): the true tangent dim may lie beyond the
    search range, and an under-selected d_t reads tangent variance as fake
    curvature (the flat-20 inversion the battery now gates on).

    Returns a dict of (B,) arrays: ok, kappa (debiased), kappa_raw,
    kappa_mean_abs, umbilicity, d_tangent, d_quad, dt_boundary,
    resid_frac_hi/lo, resvar_normal_hi/lo, r_tan_hi/lo, scale_slope.
    """
    nbh = np.asarray(nbh, dtype=np.float64)
    B, n_hi, D = nbh.shape
    n_lo = int(k_lo) + 1
    if not (3 <= n_lo < n_hi):
        raise ValueError(f"k_lo={k_lo} incompatible with n_hi={n_hi}")
    f = lambda: np.full(B, np.nan)
    out = {"ok": np.zeros(B, bool), "kappa": f(), "kappa_raw": f(),
           "kappa_mean_abs": f(), "umbilicity": f(),
           "d_tangent": np.full(B, -1, np.int16), "d_quad": np.full(B, -1, np.int16),
           "dt_boundary": np.zeros(B, bool),
           "resid_frac_hi": f(), "resid_frac_lo": f(),
           "resvar_normal_hi": f(), "resvar_normal_lo": f(),
           "r_tan_hi": f(), "r_tan_lo": f(), "scale_slope": f()}
    # Gram matrices batched (n x n, never n x D eigendecompositions): local PCA
    # via the Gram trick — eigvecs of X_c X_c^T give PC scores U sqrt(lam)
    # directly, no D-dim basis is ever formed (D can be 4096).
    Xc = nbh - nbh.mean(axis=1, keepdims=True)
    G = np.einsum("bnd,bmd->bnm", Xc, Xc, optimize=True)
    for b in range(B):
        lam, U = np.linalg.eigh(G[b])
        lam = np.clip(lam[::-1], 0.0, None)
        U = U[:, ::-1]
        tot = float(lam.sum())
        if tot <= 0:
            continue
        rank = int((lam > lam[0] * 1e-12).sum())
        d_max = int(min(dt_search, n_hi - 3))
        auto = int(tangent_dim) < 1
        d_t = _tangent_dim_maxgap(lam, d_max) if auto else int(tangent_dim)
        d_t = int(min(d_t, n_hi - 3))
        out["d_tangent"][b] = d_t
        if auto and d_t >= d_max:
            # search-boundary hit: the true tangent dim may lie beyond the
            # range -> INVALID (never let tangent variance read as curvature)
            out["dt_boundary"][b] = True
            continue
        m_n = int(min(m_normal, max(rank - d_t, 0)))
        scores = U[:, :rank] * np.sqrt(lam[:rank])
        # k/2 scale in the FIXED k-scale frame (see docstring): variance of the
        # inner subset along the same PC directions, about the subset mean.
        var_lo = scores[:n_lo].var(axis=0)
        tot_lo = float(var_lo.sum())
        out["resid_frac_hi"][b] = float(lam[d_t:].sum() / tot)
        out["r_tan_hi"][b] = float(np.sqrt(lam[:d_t].sum() / n_hi))
        if tot_lo > 0 and d_t <= min(rank, n_lo - 2):
            out["resid_frac_lo"][b] = float(var_lo[d_t:].sum() / tot_lo)
            out["r_tan_lo"][b] = float(np.sqrt(var_lo[:d_t].sum()))
        if m_n >= 1:
            rv_hi = float(lam[d_t:d_t + m_n].sum() / n_hi)
            out["resvar_normal_hi"][b] = rv_hi
            if tot_lo > 0 and d_t + m_n <= rank and d_t + 1 <= n_lo - 1:
                rv_lo = float(var_lo[d_t:d_t + m_n].sum())
                out["resvar_normal_lo"][b] = rv_lo
                r_hi, r_lo = out["r_tan_hi"][b], out["r_tan_lo"][b]
                if rv_hi > 0 and rv_lo > 0 and r_hi > r_lo * 1.02:
                    out["scale_slope"][b] = float(
                        np.log(rv_hi / rv_lo) / np.log(r_hi / r_lo))
        # quadratic normal-curvature fit
        d_q = int(min(d_t, d_cap))
        while d_q >= 1 and (1 + d_q + d_q * (d_q + 1) // 2) > n_hi - 4:
            d_q -= 1
        if d_q < 1:
            continue
        if m_n < 1:
            # no normal variance above numerical rank: a flat reading, valid
            out["kappa"][b] = 0.0
            out["kappa_raw"][b] = 0.0
            out["kappa_mean_abs"][b] = 0.0
            out["d_quad"][b] = d_q
            out["ok"][b] = True
            continue
        q = _quad_normal_curvature(scores, d_t, d_q, m_n)
        if q is None:
            continue
        fro2_deb, fro2_raw, trace0, fro0 = q
        out["kappa"][b] = float(np.sqrt(fro2_deb / d_q))
        out["kappa_raw"][b] = float(np.sqrt(fro2_raw / d_q))
        out["kappa_mean_abs"][b] = float(abs(trace0) / d_q)
        if fro0 > 0:
            out["umbilicity"][b] = float(abs(trace0) / (fro0 * np.sqrt(d_q)))
        out["d_quad"][b] = d_q
        out["ok"][b] = True
    return out


def _brute_neighborhoods(X, eval_idx, k_hi, chunk=512):
    """Exact Euclidean neighborhoods for the battery (NO FAISS, no N x N held at
    once: eval-chunk x n distance blocks only). Returns (B, k_hi+1, D) with the
    base point first, neighbors ascending."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    sq = (X ** 2).sum(axis=1)
    out = np.empty((len(eval_idx), k_hi + 1, X.shape[1]), dtype=np.float64)
    for s in range(0, len(eval_idx), chunk):
        idx = eval_idx[s:s + chunk]
        E = X[idx]
        d2 = sq[idx][:, None] + sq[None, :] - 2.0 * (E @ X.T)
        d2[np.arange(len(idx)), idx] = np.inf          # exclude self as neighbor
        part = np.argpartition(d2, k_hi, axis=1)[:, :k_hi]
        row = np.arange(len(idx))[:, None]
        order = np.argsort(d2[row, part], axis=1)
        nb = part[row, order]
        out[s:s + len(idx), 0] = E
        out[s:s + len(idx), 1:] = X[nb]
    return out


def _gen_signal_cloud(kind, n, rng):
    """Known-curvature manifold in its minimal signal coordinates. Returns
    (S (n, ds), kappa_truth) — kappa as the estimator defines it:
    sqrt(||H_sub||_F^2 / d_q), i.e. 1/r for spheres of ANY dimension (H = I/r on
    every tangent subspace) and the saddle (H = diag(1/r,-1/r)). 2-manifold
    kinds: plane / saddle / sphere_rXXX. High-ID kinds (the real operating
    regime): flat{K} = uniform K-ball radius HIGHID_FLAT_R (truth 0), curved{K}
    = K-sphere radius HIGHID_SPHERE_R (truth 1/R)."""
    if kind.startswith("flat"):
        K = int(kind[len("flat"):])
        v = rng.standard_normal((n, K))
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        r = HIGHID_FLAT_R * rng.uniform(0.0, 1.0, n) ** (1.0 / K)
        return v * r[:, None], 0.0
    if kind.startswith("curved"):
        K = int(kind[len("curved"):])
        v = rng.standard_normal((n, K + 1))
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        return HIGHID_SPHERE_R * v, 1.0 / HIGHID_SPHERE_R
    if kind == "plane":
        r = PLANE_DOMAIN_R * np.sqrt(rng.uniform(0.0, 1.0, n))
        th = rng.uniform(0.0, 2 * np.pi, n)
        S = np.stack([r * np.cos(th), r * np.sin(th), np.zeros(n)], axis=1)
        return S, 0.0
    if kind == "saddle":
        r = SADDLE_DOMAIN_R * np.sqrt(rng.uniform(0.0, 1.0, n))
        th = rng.uniform(0.0, 2 * np.pi, n)
        x, y = r * np.cos(th), r * np.sin(th)
        S = np.stack([x, y, (x * x - y * y) / (2.0 * SADDLE_RS)], axis=1)
        return S, 1.0 / SADDLE_RS
    if kind.startswith("sphere_r"):
        rad = float(kind[len("sphere_r"):]) / 100.0
        v = rng.standard_normal((n, 3))
        S = rad * v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        return S, 1.0 / rad
    raise ValueError(f"unknown battery dataset kind {kind!r}")


def _embed_with_tail(S, D, noise_sigma, tail_tau, rng):
    """Rotate the 3 signal coords into D dims and add (a) the drowned-style
    nuisance tail — power-law spectrum lambda_i ~ (i+3)^-1.016 (the fitted 7B
    tail law, gen_drowned), iid across points, total variance = tau x signal
    variance — and (b) isotropic ambient noise (noise_sigma per coordinate).
    Rotation/translation leave the truth curvature unchanged."""
    n, ds = S.shape
    m = D - ds
    Q = np.linalg.qr(rng.standard_normal((D, D)))[0]
    X = S @ Q[:, :ds].T
    if tail_tau > 0 and m > 0:
        lam = (np.arange(1, m + 1, dtype=np.float64) + ds) ** -1.016
        sig_var = float(S.var(axis=0).sum())
        lam *= tail_tau * sig_var / lam.sum()
        X += (rng.standard_normal((n, m)) * np.sqrt(lam)) @ Q[:, ds:].T
    if noise_sigma > 0:
        X += noise_sigma * rng.standard_normal((n, D))
    return X


# Fingerprinted sets (resolved by NAME at call time so functions defined later
# in the file — the real-data _compute_shard — are included).
#  * ESTIMATOR set: the code that produces real-data numbers. Changing it stales
#    both the certification AND the estimate-stage caches.
#  * BATTERY set (+ tolerances + registered geometry): the code that JUDGES the
#    estimator. Changing it stales the certification (a weakened battery must
#    never keep an old CERTIFIED verdict alive) without invalidating caches.
_ESTIMATOR_FUNC_NAMES = ("curvature_proxies_batch", "_tangent_dim_maxgap",
                         "_quad_normal_curvature", "_compute_shard")
_BATTERY_FUNC_NAMES = ("_brute_neighborhoods", "_embed_with_tail",
                       "_gen_signal_cloud", "_battery_dataset",
                       "_battery_real_path_check", "_cert_checks")


def _estimator_fingerprint():
    h = hashlib.sha1()
    for name in _ESTIMATOR_FUNC_NAMES:
        h.update(inspect.getsource(globals()[name]).encode())
    return h.hexdigest()


def _battery_fingerprint():
    h = hashlib.sha1(_estimator_fingerprint().encode())
    for name in _BATTERY_FUNC_NAMES:
        h.update(inspect.getsource(globals()[name]).encode())
    h.update(repr(sorted(CERT_TOL.items())).encode())
    h.update(repr((SPHERE_RADII, HIGHID_DIMS, HIGHID_SPHERE_R, HIGHID_FLAT_R,
                   PLANE_DOMAIN_R, SADDLE_RS, SADDLE_DOMAIN_R,
                   DEFAULT_DT_SEARCH)).encode())
    return h.hexdigest()


# --- atomic artifact writes (kill mid-write must never leave a truncated
# final-path file that a later skip/gate would trust) ------------------------
def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _atomic_text(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_savez(path, **arrays):
    tmp = path + ".tmp.npz"          # keep .npz suffix so np.savez won't append
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ===========================================================================
# Certification battery
# ===========================================================================
def _cert_dir():
    return os.environ.get("CURVATURE_CERT_DIR", CERT_DIR_DEFAULT)


def _sphere_kind(r):
    return f"sphere_r{int(round(r * 100)):03d}"


def _row(check, status, measured, expected, note=""):
    return {"check": check, "status": status, "measured": measured,
            "expected": expected, "note": note}


def _battery_dataset(kind, params, seed_shift=0, n_override=None,
                     tau_override=None):
    """Generate one battery dataset, run the REAL estimator over brute-force
    neighborhoods, return summary stats."""
    p = params
    n = int(n_override or p["n"])
    tau = p["tail_tau"] if tau_override is None else float(tau_override)
    rng = np.random.default_rng(p["seed"] + seed_shift)
    S, kappa_true = _gen_signal_cloud(kind, n, rng)
    X = _embed_with_tail(S, p["D"], p["noise_sigma"], tau, rng)
    n_eval = int(min(p["n_eval"], n))
    eval_idx = rng.choice(n, n_eval, replace=False)
    res = {k: [] for k in ("ok", "kappa", "kappa_raw", "scale_slope",
                           "umbilicity", "d_tangent", "dt_boundary")}
    for s in range(0, n_eval, DEFAULT_SUBBATCH):
        nbh = _brute_neighborhoods(X, eval_idx[s:s + DEFAULT_SUBBATCH], p["k_hi"])
        r = curvature_proxies_batch(nbh, p["k_lo"])
        for k in res:
            res[k].append(r[k])
    res = {k: np.concatenate(v) for k, v in res.items()}
    ok = res["ok"]
    med = lambda a: float(np.nanmedian(a[ok])) if ok.any() else float("nan")
    return {"kind": kind, "n": n, "kappa_true": kappa_true, "tau": tau,
            "valid_frac": float(ok.mean()),
            "dt_boundary_frac": float(res["dt_boundary"].mean()),
            "kappa_median": med(res["kappa"]),
            "kappa_raw_median": med(res["kappa_raw"]),
            "slope_median": med(res["scale_slope"]),
            "umbilicity_median": med(res["umbilicity"]),
            "d_tangent_median": med(res["d_tangent"].astype(float))}


def _battery_real_path_check(params):
    """Exercise the REAL neighbor-construction path (`_compute_shard`) on a
    twin-injected dataset in s04 artifact format: unit-normed embeddings,
    inner-product 'distances' (sims -> chord d = sqrt(2-2S)), col 0 = self,
    every point given a near-duplicate twin (chord ~1e-4 << tol). Verifies
    (a) at tol=0.05 NO selected neighborhood contains any pair (incl. the base)
    within tol — base prefix mask AND neighbor-neighbor dedup both work;
    (b) kappa through the real path matches the brute twin-free reference;
    (c) TEETH: at tol=0 the twins demonstrably infiltrate the neighborhoods;
    (d) the full-house rule still yields enough valid points."""
    p = params
    rng = np.random.default_rng(p["seed"] + 977)
    n_u, D, K, k_hi, k_lo = 600, 32, 96, 24, 12
    S, _ = _gen_signal_cloud(_sphere_kind(1.0), n_u, rng)
    X = _embed_with_tail(S, D, 0.005, 0.0, rng)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    T = X + 3e-5 * rng.standard_normal(X.shape)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    Xall = np.concatenate([X, T]).astype(np.float32)     # rows n_u.. are twins
    n = 2 * n_u
    G = (Xall @ Xall.T).astype(np.float32)
    A = G.copy()
    A[np.arange(n), np.arange(n)] = np.inf               # force col 0 = self
    order = np.argsort(-A, axis=1)[:, :K].astype(np.int64)
    sims = G[np.arange(n)[:, None], order]               # s04 stores sims
    rows = np.sort(rng.choice(n_u, 200, replace=False)).astype(np.int64)
    zero = np.zeros(len(rows))
    prm = {"k_hi": k_hi, "k_lo": k_lo, "tol": DEFAULT_TOL, "tangent_dim": 0,
           "d_cap": DEFAULT_D_CAP, "m_normal": DEFAULT_M_NORMAL,
           "dt_search": DEFAULT_DT_SEARCH}

    def _min_pair_chords(res):
        """Per usable row: min chord over all pairs among {base} + selected."""
        out = []
        for b in range(len(rows)):
            if res["n_neighbors"][b] <= 0:
                continue
            ids = np.concatenate([[rows[b]], res["sel"][b]])
            P = Xall[ids].astype(np.float64)
            GG = np.clip(2.0 - 2.0 * (P @ P.T), 0.0, None)
            np.fill_diagonal(GG, np.inf)
            out.append(float(np.sqrt(GG.min())))
        return np.asarray(out)

    res_m = _compute_shard(rows, zero, zero, order, sims, Xall, prm, 64,
                           return_sel=True)
    minc_m = _min_pair_chords(res_m)
    frac_clean = float((minc_m > prm["tol"]).mean()) if minc_m.size else 0.0
    valid_frac = float(res_m["valid"].mean())
    km = res_m["kappa"][res_m["valid"]]
    kappa_real = float(np.nanmedian(km)) if km.size else float("nan")
    # brute twin-free reference on the SAME base points (unique half only)
    nbh = _brute_neighborhoods(X, rows, k_hi)
    rb = curvature_proxies_batch(nbh, k_lo)
    kb = rb["kappa"][rb["ok"]]
    kappa_brute = float(np.nanmedian(kb)) if kb.size else float("nan")
    ratio = kappa_real / kappa_brute if kappa_brute else float("nan")
    # teeth: tol=0 must let the twins in
    prm0 = dict(prm, tol=0.0)
    res_0 = _compute_shard(rows, zero, zero, order, sims, Xall, prm0, 64,
                           return_sel=True)
    minc_0 = _min_pair_chords(res_0)
    infiltration = float((minc_0 <= DEFAULT_TOL).mean()) if minc_0.size else 0.0
    return {"kind": "real_path", "n": n, "k_hi": k_hi,
            "frac_clean": frac_clean, "valid_frac": valid_frac,
            "kappa_real": kappa_real, "kappa_brute": kappa_brute,
            "kappa_ratio": float(ratio), "infiltration": infiltration}


def _cert_checks(stats):
    """Gate rows from the battery stats. certified <=> zero FAIL rows."""
    rows = []
    t = CERT_TOL
    order = [_sphere_kind(r) for r in SPHERE_RADII]
    ks = [stats[o]["kappa_median"] for o in order]
    truths = [1.0 / r for r in SPHERE_RADII]
    rows.append(_row(
        "sphere_kappa_rank_orders", "PASS" if ks[0] > ks[1] > ks[2] else "FAIL",
        f"kappa(r=0.5)={ks[0]:.3f} > kappa(r=1)={ks[1]:.3f} > kappa(r=2)={ks[2]:.3f}"
        if ks[0] > ks[1] > ks[2] else f"kappas={[round(k, 3) for k in ks]}",
        "strict decrease with radius"))
    lo_r, hi_r = t["sphere_ratio_band"]
    ratios = [ks[0] / max(ks[1], 1e-12), ks[1] / max(ks[2], 1e-12)]
    rows.append(_row(
        "sphere_kappa_scales_inverse_radius",
        "PASS" if all(lo_r <= r <= hi_r for r in ratios) else "FAIL",
        f"adjacent ratios={[round(r, 2) for r in ratios]}",
        f"each in [{lo_r}, {hi_r}] (true 2.0 — kappa ~ 1/r)"))
    lo_a, hi_a = t["sphere_abs_band"]
    rel = [k / tr for k, tr in zip(ks, truths)]
    rows.append(_row(
        "sphere_kappa_absolute_accuracy",
        "PASS" if all(lo_a <= r <= hi_a for r in rel) else "FAIL",
        f"measured/truth={[round(r, 2) for r in rel]}",
        f"each in [{lo_a}, {hi_a}] x truth under noise+tail"))
    kp = stats["plane"]["kappa_median"]
    rows.append(_row(
        "plane_kappa_near_zero",
        "PASS" if kp < t["plane_max_rel"] * ks[2] else "FAIL",
        f"kappa(plane)={kp:.4f} vs kappa(sphere_r20)={ks[2]:.3f}",
        f"< {t['plane_max_rel']} x the flattest sphere (debiased noise floor)"))
    ksad = stats["saddle"]["kappa_median"]
    sph_mid, sph_small = order[1], order[0]
    lo_s, hi_s = t["saddle_abs_band"]
    sad_rel = ksad / (1.0 / SADDLE_RS)
    rows.append(_row(
        "saddle_kappa_correct_magnitude",
        "PASS" if (lo_s <= sad_rel <= hi_s
                   and ksad >= t["saddle_plane_min_ratio"] * max(kp, 1e-12))
        else "FAIL",
        f"kappa(saddle)={ksad:.3f} = {sad_rel:.2f} x truth {1.0 / SADDLE_RS:.2f}; "
        f"saddle/plane={ksad / max(kp, 1e-12):.1f}",
        f"in [{lo_s}, {hi_s}] x truth AND >= {t['saddle_plane_min_ratio']} x plane "
        f"(nonzero, correct relative magnitude)"))
    sl_c = stats[sph_small]["slope_median"]
    sl_p = stats["plane"]["slope_median"]
    rows.append(_row(
        "scale_slope_separates_curvature_from_noise",
        "PASS" if (np.isfinite(sl_c) and np.isfinite(sl_p)
                   and sl_c - sl_p >= t["slope_contrast_min"]) else "FAIL",
        f"slope({sph_small})={sl_c:.2f} vs slope(plane)={sl_p:.2f}",
        f"contrast >= {t['slope_contrast_min']} (curvature resvar grows ~R^4; "
        f"noise is scale-free)"))
    # --- high-ID gates: flat_K must read FAR below curved_K at the REAL
    # operating intrinsic dims, and curved_K must actually be detected.
    # (The pre-fix estimator read flat-20 kappa 0.398 vs curved-20 0.247 —
    # inverted — and a 2-manifold-only battery certified it anyway.)
    for K in HIGHID_DIMS:
        kf = stats[f"flat{K}"]["kappa_median"]
        kc = stats[f"curved{K}"]["kappa_median"]
        detected = np.isfinite(kc) and kc >= t["highid_curved_min"]
        far_below = (np.isfinite(kf) and detected
                     and kf <= t["highid_flat_curved_max_ratio"] * kc)
        rows.append(_row(
            f"highid{K}_flat_reads_far_below_curved",
            "PASS" if far_below else "FAIL",
            f"kappa(flat{K})={kf:.3f} vs kappa(curved{K})={kc:.3f} "
            f"(truth 0 vs {stats[f'curved{K}']['kappa_true']:.2f}; "
            f"ratio={kf / kc if (np.isfinite(kc) and kc > 0) else float('nan'):.2f})",
            f"curved{K} detected >= {t['highid_curved_min']} AND flat{K} <= "
            f"{t['highid_flat_curved_max_ratio']} x curved{K} (an instrument "
            f"blind or inverted at ID {K} must not certify)"))
    # --- real-data neighbor-construction path (s04 format, twins injected) ---
    rp = stats["real_path"]
    b_lo, b_hi = t["real_path_kappa_band"]
    rp_ok = (rp["frac_clean"] == 1.0
             and rp["valid_frac"] >= t["real_path_min_valid"]
             and rp["infiltration"] >= t["real_path_min_infiltration"]
             and np.isfinite(rp["kappa_ratio"])
             and b_lo <= rp["kappa_ratio"] <= b_hi)
    rows.append(_row(
        "real_path_neighbor_construction", "PASS" if rp_ok else "FAIL",
        f"clean_pairs={rp['frac_clean']:.2f}, valid={rp['valid_frac']:.2f}, "
        f"kappa real/brute={rp['kappa_ratio']:.2f} "
        f"({rp['kappa_real']:.3f}/{rp['kappa_brute']:.3f}), "
        f"tol=0 infiltration={rp['infiltration']:.2f}",
        f"_compute_shard (sims->chord, prefix mask, neighbor-neighbor dedup, "
        f"full house): all pairs > tol, valid >= {t['real_path_min_valid']}, "
        f"kappa ratio in [{b_lo}, {b_hi}], infiltration >= "
        f"{t['real_path_min_infiltration']} (teeth)"))
    bad_valid = {k: v["valid_frac"] for k, v in stats.items()
                 if k != "real_path" and v["valid_frac"] < t["min_valid_frac"]}
    rows.append(_row(
        "estimator_validity", "PASS" if not bad_valid else "FAIL",
        f"valid_frac per dataset ok" if not bad_valid else f"low: {bad_valid}",
        f">= {t['min_valid_frac']} everywhere (real_path gated separately)"))
    rows.append(_row(
        "umbilicity_separates_sphere_from_saddle", "INFO",
        f"{sph_mid}={stats[sph_mid]['umbilicity_median']:.2f} vs "
        f"saddle={stats['saddle']['umbilicity_median']:.2f}",
        "characterisation: |trace|/(||H||_F sqrt(d)) ~1 sphere-like, ~0 saddle-like"))
    rows.append(_row(
        "tangent_dim_recovery", "INFO",
        f"median d_t per dataset: "
        f"{ {k: v['d_tangent_median'] for k, v in stats.items() if k != 'real_path'} }",
        "2-manifold kinds -> 2; flatK -> K; curvedK -> K (K+1 = the curvature "
        "normal absorbed into the tangent block — high-ID blindness, not bias)"))
    rows.append(_row(
        "dt_boundary_fractions", "INFO",
        f"{ {k: round(v['dt_boundary_frac'], 3) for k, v in stats.items() if k != 'real_path'} }",
        "auto d_t hitting the dt_search boundary is INVALID by contract"))
    return rows


def run_certify(out_dir=None, scale="full", seed=None, force=False,
                tau_sweep=None):
    """Known-answer certification battery. Writes curvature_certification.{json,md}
    (+ marker when certified) and returns the report dict. Idempotent: an
    existing report with the current fingerprint + params is not recomputed."""
    out_dir = out_dir or _cert_dir()
    os.makedirs(out_dir, exist_ok=True)
    params = dict(CERT_PARAMS_FULL if scale == "full" else CERT_PARAMS_TINY)
    if seed is not None:
        params["seed"] = int(seed)
    if tau_sweep is None:
        tau_sweep = (scale == "full")
    fp = _estimator_fingerprint()
    bfp = _battery_fingerprint()
    rp = os.path.join(out_dir, CERT_REPORT_NAME)
    if os.path.exists(rp) and not force:
        try:
            prev = json.load(open(rp))
        except (json.JSONDecodeError, OSError):
            prev = None                       # corrupt/truncated -> recompute
        if (prev and prev.get("estimator_fingerprint") == fp
                and prev.get("battery_fingerprint") == bfp
                and prev.get("params") == params):
            print(f"[s07o] SKIP (exists, fingerprint match): {rp} "
                  f"(certified={prev.get('certified')})")
            return prev
    t0 = time.time()
    kinds = (["plane", "saddle"] + [_sphere_kind(r) for r in SPHERE_RADII]
             + [f"flat{K}" for K in HIGHID_DIMS]
             + [f"curved{K}" for K in HIGHID_DIMS])
    print(f"[s07o] certification battery ({scale}: n={params['n']:,}/dataset, "
          f"D={params['D']}, k={params['k_hi']}/{params['k_lo']}, "
          f"sigma={params['noise_sigma']}, tau={params['tail_tau']})")
    stats = {}
    for i, kind in enumerate(kinds):
        stats[kind] = _battery_dataset(kind, params, seed_shift=i)
        s = stats[kind]
        print(f"[s07o]   {kind}: kappa_med={s['kappa_median']:.4f} "
              f"(raw {s['kappa_raw_median']:.4f}, truth {s['kappa_true']:.3f}), "
              f"slope_med={s['slope_median']:.2f}, valid={s['valid_frac']:.2%}, "
              f"d_t_med={s['d_tangent_median']:.0f}, "
              f"boundary={s['dt_boundary_frac']:.1%}")
    stats["real_path"] = _battery_real_path_check(params)
    s = stats["real_path"]
    print(f"[s07o]   real_path: clean_pairs={s['frac_clean']:.2f}, "
          f"valid={s['valid_frac']:.2f}, kappa ratio={s['kappa_ratio']:.2f}, "
          f"infiltration(tol=0)={s['infiltration']:.2f}")
    rows = _cert_checks(stats)
    sweep = []
    if tau_sweep:
        # INFO frontier: where does the iid tail drown local curvature? Reduced
        # n keeps this cheap; NEVER a gate ("characterize, don't gate").
        n_sw = max(params["n"] // 2, 4 * params["k_hi"])
        sw_kinds = ["plane", _sphere_kind(SPHERE_RADII[0]),
                    _sphere_kind(SPHERE_RADII[-1])]
        for tau in CERT_TAU_SWEEP:
            row = {"tau": tau}
            for j, kind in enumerate(sw_kinds):
                st = _battery_dataset(kind, params, seed_shift=100 + j,
                                      n_override=n_sw, tau_override=tau)
                row[kind] = round(st["kappa_median"], 4)
            row["rank_holds"] = bool(row[sw_kinds[1]] > row[sw_kinds[2]]
                                     > row["plane"])
            sweep.append(row)
            print(f"[s07o]   tau-sweep tau={tau:g}: {row}")
        rows.append(_row(
            "tau_frontier_characterisation", "INFO",
            "; ".join(f"tau={r['tau']:g}: rank_holds={r['rank_holds']}"
                      for r in sweep),
            "iid-tail degradation frontier (worst-case nuisance model for a "
            "LOCAL instrument; the real tail is spatially structured)"))
    certified = not any(r["status"] == "FAIL" for r in rows)
    report = {"certified": certified, "params": params,
              "estimator_fingerprint": fp,
              "battery_fingerprint": bfp,
              "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
              "minutes": round((time.time() - t0) / 60.0, 2),
              "stats": stats, "checks": rows, "tau_sweep": sweep,
              "tolerances": {k: list(v) if isinstance(v, tuple) else v
                             for k, v in CERT_TOL.items()}}
    _atomic_json(rp, report)
    md = [f"# Curvature-instrument certification — {'CERTIFIED' if certified else 'FAILED (instrument refuses verdicts)'}",
          "",
          f"- scale **{scale}** (n={params['n']:,}/dataset, D={params['D']}, "
          f"k={params['k_hi']}/{params['k_lo']}, sigma={params['noise_sigma']}, "
          f"tau={params['tail_tau']}); estimator `{fp[:12]}`, battery `{bfp[:12]}`",
          "", "| check | status | measured | expected |", "|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['check']} | **{r['status']}** | {r['measured']} | "
                  f"{r['expected']} |")
    _atomic_text(rp.replace(".json", ".md"), "\n".join(md) + "\n")
    marker = os.path.join(out_dir, CERT_MARKER_NAME)
    if certified:
        _atomic_text(marker, f"{report['timestamp']} fingerprint={fp} "
                             f"battery={bfp}\n")
    elif os.path.exists(marker):
        os.remove(marker)                 # no stale CERTIFIED marker on failure
    n_fail = sum(r["status"] == "FAIL" for r in rows)
    print(f"[s07o] certification: {'CERTIFIED' if certified else f'FAILED ({n_fail} gate rows)'}"
          f" -> {rp}  ({report['minutes']:.1f} min)")
    return report


def certification_status():
    """(certified, message, report|None). The GATE for real-data verdicts:
    report must exist, say certified, and match the CURRENT estimator source
    fingerprint (stale certification refuses verdicts). Reads the json — never
    the marker (marker != validated completion)."""
    rp = os.path.join(_cert_dir(), CERT_REPORT_NAME)
    if not os.path.exists(rp):
        return False, (f"no certification report at {rp} — run "
                       f"`python s07o_curvature.py certify` first"), None
    try:
        rep = json.load(open(rp))
    except (json.JSONDecodeError, OSError) as e:
        return False, (f"certification report unreadable/corrupt ({e}) — "
                       f"treat as UNCERTIFIED; re-run certify"), None
    if not rep.get("certified"):
        return False, ("certification battery FAILED — instrument UNCERTIFIED, "
                       "real-data output is report-only (no verdict)"), rep
    if (rep.get("estimator_fingerprint") != _estimator_fingerprint()
            or rep.get("battery_fingerprint") != _battery_fingerprint()):
        return False, ("STALE certification: estimator/battery code or "
                       "tolerances changed since the battery ran — re-run "
                       "certify before quoting verdicts"), rep
    return True, (f"certified ({rep['params']['scale']} scale, "
                  f"{rep.get('timestamp')})"), rep


# ===========================================================================
# Real-data paths (variant/tag-scoped via config)
# ===========================================================================
def sample_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"curvature_sample_{tag}.npz")


def points_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"curvature_points_{tag}.parquet")


def points_meta_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"curvature_points_{tag}.meta.json")


def field_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"curvature_field_{tag}.parquet")


def regions_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"curvature_regions_{tag}.json")


def report_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"curvature_report_{tag}.json")


def work_dir(tag):
    return os.path.join(config.OUTPUT_DIR, f"curvature_work_{tag}")


def _die(msg):
    print(f"[s07o] FATAL: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def _manifest_fingerprint(east, north):
    """Content fingerprint of the manifest's coordinate columns (order-
    sensitive: an F8-class same-n REORDER changes it)."""
    h = hashlib.sha1()
    h.update(np.int64(east.size).tobytes())
    h.update(np.ascontiguousarray(east, np.float64).tobytes())
    h.update(np.ascontiguousarray(north, np.float64).tobytes())
    return h.hexdigest()


def _strided_fingerprint(arr, n_probe=1024):
    """Cheap content fingerprint of a large 2-D array/memmap: shape + dtype +
    sha1 over a deterministic stride of full rows (first/last always included).
    Not a full hash (multi-GB artifacts), but any resize, reorder or rewrite
    touching >~0.1% of rows changes it."""
    n = arr.shape[0]
    ridx = np.unique(np.linspace(0, n - 1, min(n, n_probe)).astype(np.int64))
    h = hashlib.sha1()
    h.update(repr((tuple(arr.shape), str(arr.dtype))).encode())
    h.update(np.ascontiguousarray(np.asarray(arr[ridx])).tobytes())
    return h.hexdigest()


# --- stage: sample ----------------------------------------------------------
def stage_sample(tag, k_file, sample_size, cell_m, seed, force=False,
                 no_stratify=False):
    out = sample_path(tag)
    requested = int(sample_size)
    want = {"tag": tag, "k_file": int(k_file), "sample_requested": requested,
            "cell_m": float(cell_m), "seed": int(seed),
            "stratified": not no_stratify}
    nbr_p = config.knn_neighbors_path_tag(tag, k_file)
    if not os.path.exists(nbr_p):
        _die(f"{nbr_p} not found — run s04 for tag '{tag}' first.")
    n = np.load(nbr_p, mmap_mode="r").shape[0]
    if os.path.exists(out) and not force:
        # skip ONLY if the existing sample was built with the SAME sampling
        # params against the SAME-size artifacts — a tag-only path key would
        # silently alias different --sample/--seed/--strata runs.
        try:
            with np.load(out, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
        except Exception as e:
            _die(f"existing sample {out} is unreadable ({e}) — delete it or "
                 f"re-run with --force.")
        got = {k: meta.get(k) for k in want}
        if got != want:
            _die(f"{out} exists but was built with DIFFERENT sampling params "
                 f"(recorded {got} != requested {want}). Re-run with --force "
                 f"to rebuild, or restore the matching flags.")
        if meta.get("n_rows") != n:
            _die(f"{out} was sampled from n_rows={meta.get('n_rows'):,} but "
                 f"the s04 artifacts now have {n:,} rows — stale sample "
                 f"(rebuild with --force).")
        print(f"[s07o] SKIP (exists, params match): {out}")
        return
    import pandas as pd
    mp = config.manifest_path()
    if not os.path.exists(mp):
        _die(f"manifest {mp} not found — run s01 first.")
    man = pd.read_parquet(mp, columns=["lv95_easting", "lv95_northing"])
    if len(man) != n:
        _die(f"manifest rows ({len(man):,}) != kNN rows ({n:,}) — stale/"
             f"mismatched artifacts for tag '{tag}'. Rebuild before sampling.")
    east = man["lv95_easting"].to_numpy(np.float64)
    north = man["lv95_northing"].to_numpy(np.float64)
    mfp = _manifest_fingerprint(east, north)
    sample_size = int(min(sample_size, n))
    rng = np.random.default_rng(seed)
    fin = np.isfinite(east) & np.isfinite(north)
    if not fin.all():
        print(f"[s07o]   {(~fin).sum():,} rows lack coords — excluded from "
              f"the sampling pool (they cannot join a spatial field)")
    if no_stratify:
        pool_all = np.flatnonzero(fin)
        idx = np.sort(rng.choice(pool_all, min(sample_size, pool_all.size),
                                 replace=False)).astype(np.int64)
        strat = False
    else:
        # Spatial stratification: allocation per occupied cell ~ sqrt(n_cell)
        # (largest-remainder rounding, capped at the cell population) so hyper-
        # dense capture areas cannot dominate the curvature field sample.
        pool = np.flatnonzero(fin)
        cx = np.floor(east[pool] / cell_m).astype(np.int64)
        cy = np.floor(north[pool] / cell_m).astype(np.int64)
        cell = cx * 1_000_003 + cy
        uniq, inv, counts = np.unique(cell, return_inverse=True,
                                      return_counts=True)
        w = np.sqrt(counts.astype(np.float64))
        quota = w / w.sum() * sample_size
        base = np.minimum(np.floor(quota).astype(np.int64), counts)
        deficit = sample_size - int(base.sum())
        if deficit > 0:
            frac_order = np.argsort(-(quota - base))
            spare = counts - base
            for c in np.tile(frac_order, 1 + deficit // max(len(uniq), 1)):
                if deficit <= 0:
                    break
                if spare[c] > 0:
                    base[c] += 1
                    spare[c] -= 1
                    deficit -= 1
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
        picks = []
        for c in range(len(uniq)):
            members = pool[order[bounds[c]:bounds[c + 1]]]
            take = int(base[c])
            if take >= len(members):
                picks.append(members)
            elif take > 0:
                picks.append(rng.choice(members, take, replace=False))
        idx = np.sort(np.concatenate(picks)).astype(np.int64)
        strat = True
        print(f"[s07o]   stratified over {len(uniq):,} cells of {cell_m:.0f} m "
              f"(sqrt-allocation)")
    sha = hashlib.sha1(idx.tobytes()).hexdigest()
    meta = {"tag": tag, "variant": config.VARIANT, "k_file": int(k_file),
            "n_rows": int(n), "sample_requested": requested,
            "sample_size": int(idx.size),
            "cell_m": float(cell_m), "seed": int(seed), "stratified": strat,
            "sample_sha1": sha, "manifest_fingerprint": mfp}
    _atomic_savez(out, indices=idx, easting=east[idx], northing=north[idx],
                  meta=np.array(json.dumps(meta)))
    print(f"[s07o] wrote {out} ({idx.size:,} sampled rows, sha1 {sha[:12]}, "
          f"manifest fp {mfp[:12]})")


# --- stage: estimate --------------------------------------------------------
def _estimate_params(tag, sparams, k_file, k_hi, k_lo, tol, tangent_dim, d_cap,
                     m_normal, dt_search, knn_fp, emb_fp):
    """Checkpoint key for the estimate stage: every input that affects the
    output is bound by content — the sample (sha1 of the index bytes), the
    manifest coordinates (content fingerprint, via the sample), the s04 kNN
    artifacts and the embedding memmap (strided content fingerprints), and the
    estimator source itself."""
    return {"tag": tag, "k_file": int(k_file), "k_hi": int(k_hi),
            "k_lo": int(k_lo), "tol": float(tol),
            "tangent_dim": int(tangent_dim), "d_cap": int(d_cap),
            "m_normal": int(m_normal), "dt_search": int(dt_search),
            "sample_sha1": sparams["sample_sha1"],
            "manifest_fingerprint": sparams.get("manifest_fingerprint"),
            "knn_fingerprint": knn_fp, "emb_fingerprint": emb_fp,
            "estimator_fingerprint": _estimator_fingerprint()}


def _compute_shard(rows, east, north, nbr, sims, emb, prm, subbatch,
                   return_sel=False):
    """Real-data neighborhood construction + estimation (FINGERPRINTED and
    battery-exercised via the `real_path_neighbor_construction` gate).

    s04 artifacts store inner-product similarities of L2-normed embeddings;
    chord distance d = sqrt(2 - 2S). Candidates (ascending distance) survive if
    (a) valid id, not self; (b) d > tol from the BASE point (prefix twin mask,
    s07g/s07j convention); (c) at tol > 0, > tol from EVERY already-accepted
    neighbor (greedy neighbor-neighbor dedup from the embedding vectors —
    sequence frames of the same scene that are far from the base but ~0 from
    each other would otherwise duplicate design rows, shrink the effective n
    and bias sig2/the debias). Fixed-k estimator: FULL HOUSE of k_hi accepted
    candidates or the point is invalid. `return_sel` additionally returns the
    selected neighbor ids (battery/verification use; never persisted)."""
    B = len(rows)
    k_hi, k_lo, tol = prm["k_hi"], prm["k_lo"], prm["tol"]
    J = np.asarray(nbr[rows])
    S = np.asarray(sims[rows], dtype=np.float64)
    d = np.sqrt(np.clip(2.0 - 2.0 * S, 0.0, None))
    bad = (J < 0) | (J == rows[:, None]) | (d <= tol) | ~np.isfinite(d)
    sel = np.full((B, k_hi), -1, np.int64)
    usable = np.zeros(B, bool)
    res = {k: np.full(B, np.nan) for k in
           ("kappa", "kappa_raw", "kappa_mean_abs", "umbilicity",
            "resid_frac_hi", "resid_frac_lo", "resvar_normal_hi",
            "resvar_normal_lo", "r_tan_hi", "r_tan_lo", "scale_slope")}
    res["d_tangent"] = np.full(B, -1, np.int16)
    res["d_quad"] = np.full(B, -1, np.int16)
    res["dt_boundary"] = np.zeros(B, bool)
    res["valid"] = np.zeros(B, bool)
    D = emb.shape[1]
    for s0 in range(0, B, subbatch):
        sub = np.arange(s0, min(s0 + subbatch, B))
        cand = [J[b][~bad[b]] for b in sub]
        need = np.unique(np.concatenate([rows[sub]] + cand))
        vecs = np.asarray(emb[need], dtype=np.float32)   # sorted gather; only
        for i, b in enumerate(sub):                      # needed rows read
            c = cand[i]
            if c.size < k_hi:
                continue
            if tol > 0:
                V = vecs[np.searchsorted(need, c)].astype(np.float64)
                dd = np.sqrt(np.clip(2.0 - 2.0 * (V @ V.T), 0.0, None))
                keep = np.ones(c.size, bool)
                take = []
                for j in range(c.size):
                    if not keep[j]:
                        continue
                    take.append(j)
                    if len(take) == k_hi:
                        break
                    keep[j + 1:] &= dd[j, j + 1:] > tol
                if len(take) < k_hi:
                    continue                 # full house or invalid
                sel[b] = c[np.asarray(take)]
            else:
                sel[b] = c[:k_hi]            # tol=0 disables all twin masking
            usable[b] = True
        uu = sub[usable[sub]]
        if uu.size == 0:
            continue
        nbh = np.empty((len(uu), k_hi + 1, D), np.float32)
        nbh[:, 0] = vecs[np.searchsorted(need, rows[uu])]
        nbh[:, 1:] = vecs[np.searchsorted(need, sel[uu])]
        r = curvature_proxies_batch(nbh, k_lo, tangent_dim=prm["tangent_dim"],
                                    d_cap=prm["d_cap"],
                                    m_normal=prm["m_normal"],
                                    dt_search=prm["dt_search"])
        for k in res:
            if k == "valid":
                res[k][uu] = r["ok"]
            else:
                res[k][uu] = r[k]
    res["global_index"] = rows.astype(np.int64)
    res["easting"] = east
    res["northing"] = north
    res["n_neighbors"] = np.where(usable, k_hi, 0).astype(np.int32)
    if return_sel:
        res["sel"] = sel
    return res


def stage_estimate(tag, k_file, k_hi, k_lo, tol, tangent_dim, d_cap, m_normal,
                   dt_search, shard, subbatch, force=False):
    sp = sample_path(tag)
    if not os.path.exists(sp):
        _die(f"{sp} not found — run the `sample` stage first.")
    z = np.load(sp, allow_pickle=False)
    sparams = json.loads(str(z["meta"]))
    idx, east, north = z["indices"], z["easting"], z["northing"]
    nbr_p = config.knn_neighbors_path_tag(tag, k_file)
    dst_p = config.knn_distances_path_tag(tag, k_file)
    for p in (nbr_p, dst_p):
        if not os.path.exists(p):
            _die(f"{p} not found — run s04 for tag '{tag}' first.")
    nbr = np.load(nbr_p, mmap_mode="r")
    sims = np.load(dst_p, mmap_mode="r")
    if nbr.shape != sims.shape:
        _die(f"neighbors {nbr.shape} != distances {sims.shape} — stale s04 "
             f"artifacts.")
    K = nbr.shape[1]
    if not (2 <= k_lo < k_hi <= K - 1):
        _die(f"need 2 <= k_lo({k_lo}) < k_hi({k_hi}) <= K-1({K - 1}); the s04 "
             f"k={k_file} file stores {K} columns (col 0 = self).")
    emb = config.load_reduced(tag, mode="r")
    if emb.shape[0] != nbr.shape[0]:
        _die(f"embedding rows ({emb.shape[0]:,}) != kNN rows "
             f"({nbr.shape[0]:,}) — stale artifacts for tag '{tag}'.")
    # --- stale-sample binding: the sample must describe the CURRENT artifacts
    # (F8 failure class: rebuilt/reordered s04+manifest with a lingering old
    # sample would silently index new rows with old indices).
    if int(sparams.get("n_rows", -1)) != nbr.shape[0]:
        _die(f"sample {sp} was built against n_rows={sparams.get('n_rows')} "
             f"but the s04 artifacts now have {nbr.shape[0]:,} rows — stale "
             f"sample (F8 class). Re-run the `sample` stage (--force).")
    if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= nbr.shape[0]):
        _die(f"sample indices out of range for the current artifacts "
             f"([{idx.min()}, {idx.max()}] vs {nbr.shape[0]:,} rows) — stale "
             f"sample. Re-run the `sample` stage (--force).")
    import pandas as pd
    mp = config.manifest_path()
    if not os.path.exists(mp):
        _die(f"manifest {mp} not found — run s01 first.")
    man = pd.read_parquet(mp, columns=["lv95_easting", "lv95_northing"])
    if len(man) != nbr.shape[0]:
        _die(f"manifest rows ({len(man):,}) != kNN rows ({nbr.shape[0]:,}) — "
             f"stale/mismatched artifacts for tag '{tag}'.")
    mfp_now = _manifest_fingerprint(
        man["lv95_easting"].to_numpy(np.float64),
        man["lv95_northing"].to_numpy(np.float64))
    if mfp_now != sparams.get("manifest_fingerprint"):
        _die(f"manifest CONTENT changed since the sample was drawn "
             f"(fingerprint {str(sparams.get('manifest_fingerprint'))[:12]} -> "
             f"{mfp_now[:12]}; F8 class: rebuild or same-n reorder). Re-run "
             f"the `sample` stage (--force).")
    del man
    prm = _estimate_params(tag, sparams, k_file, k_hi, k_lo, tol, tangent_dim,
                           d_cap, m_normal, dt_search,
                           knn_fp=_strided_fingerprint(nbr),
                           emb_fp=_strided_fingerprint(emb))
    pp, pmp, wd = points_path(tag), points_meta_path(tag), work_dir(tag)
    if force:
        for p in (pp, pmp):
            if os.path.exists(p):
                os.remove(p)
        if os.path.isdir(wd):
            shutil.rmtree(wd)
    if os.path.exists(pp):
        if not os.path.exists(pmp):
            _die(f"{pp} exists without its meta sidecar {pmp} — provenance "
                 f"unverifiable. Delete the parquet (or --force) and re-run.")
        prev = json.load(open(pmp))
        if prev.get("params") == prm:
            print(f"[s07o] SKIP (exists): {pp}")
            return
        _die(f"{pp} was computed with different params/sample/artifacts/"
             f"estimator (recorded {prev.get('params')} != current {prm}). "
             f"Re-run with --force to rebuild, or restore the matching "
             f"sample/flags.")
    os.makedirs(wd, exist_ok=True)
    wm = os.path.join(wd, "work_meta.json")
    if os.path.exists(wm):
        if json.load(open(wm)).get("params") != prm:
            _die(f"stale work dir {wd} (params changed). Delete it (or --force) "
                 f"and re-run.")
    else:
        with open(wm, "w") as f:
            json.dump({"params": prm}, f, indent=2)
    n_shards = (len(idx) + shard - 1) // shard
    t0 = time.time()
    print(f"[s07o] estimate: {len(idx):,} points, {n_shards} shards of {shard} "
          f"(k_hi={k_hi}, k_lo={k_lo}, tol={tol}, d_cap={d_cap}, "
          f"m_normal={m_normal}, tangent_dim="
          f"{'auto-maxgap' if tangent_dim == 0 else tangent_dim})")
    for i in range(n_shards):
        sf = os.path.join(wd, f"shard_{i:05d}.npz")
        if os.path.exists(sf):
            continue
        lo, hi = i * shard, min((i + 1) * shard, len(idx))
        res = _compute_shard(idx[lo:hi], east[lo:hi], north[lo:hi],
                             nbr, sims, emb, prm, subbatch)
        tmp = sf + ".tmp.npz"
        np.savez(tmp, **res)
        os.replace(tmp, sf)
        print(f"[s07o]   shard {i + 1}/{n_shards} done "
              f"({(time.time() - t0) / 60:.1f} min elapsed, "
              f"valid {res['valid'].mean():.1%})", flush=True)
    parts = []
    for i in range(n_shards):
        with np.load(os.path.join(wd, f"shard_{i:05d}.npz")) as zz:
            parts.append({k: zz[k] for k in zz.files})
    df = pd.DataFrame({k: np.concatenate([p[k] for p in parts])
                       for k in parts[0]})
    tmp_pp = pp + ".tmp.parquet"
    df.to_parquet(tmp_pp, index=False)
    os.replace(tmp_pp, pp)
    _atomic_json(pmp, {"params": prm, "n_points": int(len(df)),
                       "valid_frac": float(df["valid"].mean()),
                       "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
    shutil.rmtree(wd)
    print(f"[s07o] wrote {pp} ({len(df):,} rows, valid "
          f"{df['valid'].mean():.1%}, {(time.time() - t0) / 60:.1f} min)")


# --- stage: aggregate -------------------------------------------------------
def _extract_regions(df, cell_m, high_q, min_count):
    """High-curvature region extraction: per-cell median kappa (cells with >=
    min_count valid samples), flag cells whose median clears the high_q
    quantile of cell medians, merge 8-connected flagged cells. Returns
    (regions list, per-point region_id int32 (-1 outside))."""
    v = df[df["valid"] & np.isfinite(df["kappa"])
           & np.isfinite(df["easting"]) & np.isfinite(df["northing"])]
    region_id = np.full(len(df), -1, np.int32)
    if len(v) == 0:
        return [], region_id
    cx = np.floor(v["easting"].to_numpy() / cell_m).astype(np.int64)
    cy = np.floor(v["northing"].to_numpy() / cell_m).astype(np.int64)
    import pandas as pd
    cells = pd.DataFrame({"cx": cx, "cy": cy, "kappa": v["kappa"].to_numpy()})
    g = cells.groupby(["cx", "cy"])["kappa"].agg(["median", "count"])
    g = g[g["count"] >= min_count]
    if len(g) < 4:
        return [], region_id
    thr = float(g["median"].quantile(high_q))
    flagged = set(g[g["median"] >= thr].index)
    comp = {}
    cid = 0
    for c in sorted(flagged):
        if c in comp:
            continue
        stack = [c]
        comp[c] = cid
        while stack:
            x, y = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (x + dx, y + dy)
                    if nb in flagged and nb not in comp:
                        comp[nb] = cid
                        stack.append(nb)
        cid += 1
    vi = v.index.to_numpy()
    keys = list(zip(cx.tolist(), cy.tolist()))
    for j, key in enumerate(keys):
        if key in comp:
            region_id[vi[j]] = comp[key]
    regions = []
    for r in range(cid):
        m = region_id == r
        pts = df[m]
        cells_r = [c for c, i in comp.items() if i == r]
        regions.append({
            "region_id": r, "n_cells": len(cells_r), "n_samples": int(m.sum()),
            "kappa_median": float(np.nanmedian(pts["kappa"])),
            "centroid_easting": float(pts["easting"].mean()),
            "centroid_northing": float(pts["northing"].mean()),
            "bbox_lv95": [float(pts["easting"].min()), float(pts["northing"].min()),
                          float(pts["easting"].max()), float(pts["northing"].max())],
        })
    regions.sort(key=lambda x: -x["kappa_median"])
    return regions[:100], region_id


def _verdict_allowed(certified, cert_rep):
    """Real (non-synthetic) variants get a verdict ONLY from FULL-scale
    certification; tiny-scale certification is a smoke qualification, not a
    licence for publication-path verdicts. Returns (allowed, refusal_note)."""
    if not certified:
        return False, None
    scale = (cert_rep or {}).get("params", {}).get("scale")
    if config.VARIANT != "synthetic" and scale != "full":
        return False, ("certification ran at TINY scale — verdict REFUSED for "
                       "real variants. Re-run `certify --scale full` before "
                       "any publication-grade use.")
    return True, None


def stage_aggregate(tag, region_cell_m, high_q, min_cell_count, force=False):
    import pandas as pd
    pp, pmp = points_path(tag), points_meta_path(tag)
    if not (os.path.exists(pp) and os.path.exists(pmp)):
        _die(f"{pp} (+ meta) not found — run the `estimate` stage first.")
    pmeta = json.load(open(pmp))
    certified, cert_msg, cert_rep = certification_status()
    skip_key = hashlib.sha1(json.dumps(
        [pmeta, bool(certified), (cert_rep or {}).get("estimator_fingerprint"),
         (cert_rep or {}).get("battery_fingerprint"),
         (cert_rep or {}).get("params", {}).get("scale"),
         region_cell_m, high_q, min_cell_count], sort_keys=True).encode()).hexdigest()
    rp = report_path(tag)
    if (os.path.exists(rp) and os.path.exists(field_path(tag))
            and os.path.exists(regions_path(tag)) and not force):
        # skip only when the report AND its side artifacts (field parquet +
        # regions json) are all present — a crash that lost one must regenerate
        try:
            prev = json.load(open(rp))
        except (json.JSONDecodeError, OSError):
            prev = None
        if prev and prev.get("skip_key") == skip_key:
            print(f"[s07o] SKIP (exists, inputs+cert unchanged): {rp}")
            return prev
    df = pd.read_parquet(pp)
    valid = df["valid"] & np.isfinite(df["kappa"])
    vk = df.loc[valid, "kappa"].to_numpy()
    if vk.size == 0:
        _die("no valid curvature estimates — inspect the estimate stage output.")
    qs = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)

    def _qdict(a):
        a = a[np.isfinite(a)]
        if a.size == 0:
            return None
        return {f"q{int(q * 100):02d}": float(np.quantile(a, q)) for q in qs}

    slope = df.loc[valid, "scale_slope"].to_numpy()
    slope_f = slope[np.isfinite(slope)]
    dist = {
        "n_points": int(len(df)), "n_valid": int(valid.sum()),
        "valid_frac": float(valid.mean()),
        "kappa": _qdict(vk),
        "kappa_raw": _qdict(df.loc[valid, "kappa_raw"].to_numpy()),
        "umbilicity": _qdict(df.loc[valid, "umbilicity"].to_numpy()),
        "resid_frac_hi": _qdict(df.loc[valid, "resid_frac_hi"].to_numpy()),
        "resid_frac_lo": _qdict(df.loc[valid, "resid_frac_lo"].to_numpy()),
        "scale_slope": _qdict(slope),
        "frac_slope_curvature_dominated_ge2": float((slope_f >= 2.0).mean())
        if slope_f.size else None,
        "frac_slope_noise_dominated_le05": float((slope_f <= 0.5).mean())
        if slope_f.size else None,
        "d_tangent_hist": {int(k): int(c) for k, c in zip(
            *np.unique(df.loc[valid, "d_tangent"], return_counts=True))},
    }
    thr_pt = float(np.quantile(vk, high_q))
    high = valid.to_numpy() & (df["kappa"].to_numpy() >= thr_pt)
    regions, region_id = _extract_regions(df, region_cell_m, high_q,
                                          min_cell_count)
    out_df = df.copy()
    out_df["high_curvature"] = high
    out_df["region_id"] = region_id
    tmp_fp = field_path(tag) + ".tmp.parquet"
    out_df.to_parquet(tmp_fp, index=False)
    os.replace(tmp_fp, field_path(tag))
    _atomic_json(regions_path(tag),
                 {"tag": tag, "variant": config.VARIANT,
                  "cell_m": region_cell_m, "high_q": high_q,
                  "certified_instrument": bool(certified),
                  "regions": regions})
    banner = None
    verdict = None
    allowed, refusal_note = _verdict_allowed(certified, cert_rep)
    if certified and not allowed:
        banner = refusal_note
    if allowed:
        scale = cert_rep["params"]["scale"]
        verdict = (
            f"CERTIFIED characterisation ({cert_msg}): local curvature field over "
            f"{dist['n_valid']:,} valid sampled points — kappa median "
            f"{dist['kappa']['q50']:.3f} (IQR {dist['kappa']['q25']:.3f}-"
            f"{dist['kappa']['q75']:.3f}); scale-slope median "
            f"{(dist['scale_slope'] or {}).get('q50', float('nan')):.2f} "
            f"({(dist['frac_slope_curvature_dominated_ge2'] or 0) * 100:.0f}% "
            f"curvature-dominated >=2, "
            f"{(dist['frac_slope_noise_dominated_le05'] or 0) * 100:.0f}% "
            f"noise-dominated <=0.5); {int(high.sum()):,} high-curvature samples "
            f"(top {100 - high_q * 100:.0f}%) concentrate in {len(regions)} "
            f"spatial regions (CANDIDATE transition zones — cross-read with s16/"
            f"soft-mixture entropy, not a gate). Battery bands: sphere kappa "
            f"within x{list(CERT_TOL['sphere_abs_band'])} of 1/r at sigma="
            f"{cert_rep['params']['noise_sigma']}, tau="
            f"{cert_rep['params']['tail_tau']} ({scale} scale). Absolute kappa "
            f"includes the unit-sphere ambient baseline (~1): interpret the "
            f"field RELATIVELY.")
        if scale != "full":
            # only reachable for the synthetic variant (selftest plumbing)
            banner = ("NOTE: certification ran at TINY scale — synthetic-"
                      "variant plumbing only; real variants refuse verdicts "
                      "below full scale.")
    elif not certified:
        banner = (f"UNCERTIFIED INSTRUMENT — REPORT-ONLY. {cert_msg}. "
                  f"Distributions and the field export below are descriptive; "
                  f"NO verdict is rendered and region extraction is labelled "
                  f"candidate-only until the known-answer battery passes.")
    report = {
        "tag": tag, "variant": config.VARIANT,
        "certified_instrument": bool(certified),
        "certification": cert_msg, "banner": banner, "verdict": verdict,
        "params": pmeta["params"],
        "aggregate_params": {"region_cell_m": region_cell_m, "high_q": high_q,
                             "min_cell_count": min_cell_count},
        "distribution": dist,
        "high_curvature_threshold": thr_pt,
        "n_high_curvature": int(high.sum()),
        "n_regions": len(regions),
        "top_regions": regions[:10],
        "instrument_semantics": [
            "absolute kappa includes the unit-sphere ambient baseline (~1); "
            "interpret RELATIVELY (quantiles)",
            "resid_frac_* is ambient-noise-diluted in high D (descriptor only); "
            "scale_slope uses the top m_normal normal PCs by construction",
            "kappa is variance-debiased (kappa_raw keeps the noise floor)",
            "the certification tail is iid (worst case for a local instrument); "
            "the tau frontier is characterised, never gated",
            "high-curvature regions are CANDIDATE transition zones, not gated "
            "signatures"],
        "skip_key": skip_key,
    }
    _atomic_json(rp, report)
    md = [f"# Local curvature report — {tag} (variant {config.VARIANT})", ""]
    if banner:
        md += [f"> **{banner}**", ""]
    md += [f"- sample: {dist['n_points']:,} stratified points, "
           f"{dist['n_valid']:,} valid ({dist['valid_frac']:.1%}); "
           f"k={pmeta['params']['k_hi']}/{pmeta['params']['k_lo']}, "
           f"twin tol={pmeta['params']['tol']}",
           f"- kappa (debiased): median {dist['kappa']['q50']:.4f}, "
           f"IQR [{dist['kappa']['q25']:.4f}, {dist['kappa']['q75']:.4f}], "
           f"p95 {dist['kappa']['q95']:.4f}",
           f"- scale slope: median "
           f"{(dist['scale_slope'] or {}).get('q50', float('nan')):.2f} "
           f"(0 ~ noise-like, 4 ~ curvature-dominated)",
           f"- high-curvature: {int(high.sum()):,} points >= "
           f"{thr_pt:.4f} (q{int(high_q * 100)}), {len(regions)} candidate "
           f"transition regions (see curvature_regions_{tag}.json)", ""]
    if verdict:
        md += [f"**Verdict: {verdict}**", ""]
    else:
        md += ["**Verdict: none (uncertified instrument or certification "
               "scale insufficient — report-only).**", ""]
    _atomic_text(rp.replace(".json", ".md"), "\n".join(md) + "\n")
    print(f"[s07o] {'VERDICT rendered' if verdict else 'REPORT-ONLY (uncertified)'}"
          f" -> {rp}")
    return report


# ===========================================================================
# Selftest (CPU-only, tiny synthetic, no real artifacts)
# ===========================================================================
def _write_e2e_dataset(dset, n=1500, D=32, k_file=100, seed=0, twin_frac=1 / 3):
    """Tiny s02-contract dataset + brute-force s04-format kNN artifacts, so the
    real stages run end-to-end in an isolated SYNTH_OUT dir (never touching
    production artifacts). A `twin_frac` share of rows are near-duplicate
    TWINS (chord ~1e-4) of earlier rows, so the e2e run exercises the tol=0.05
    twin mask + dedup on the real path (not a no-op tol=0)."""
    import pandas as pd
    os.makedirs(os.path.join(dset, "logs"), exist_ok=True)
    rng = np.random.default_rng(seed)
    n_t = int(n * twin_frac)
    n_u = n - n_t
    S, _ = _gen_signal_cloud(_sphere_kind(1.0), n_u, rng)
    X = _embed_with_tail(S, D, 0.01, 0.0, rng)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    T = X[:n_t] + 3e-5 * rng.standard_normal((n_t, D))
    X = np.concatenate([X, T])                      # rows n_u.. twin rows 0..n_t
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    mm = np.memmap(os.path.join(dset, "embeddings_normed.mmap"),
                   dtype=np.float16, mode="w+", shape=(n, D))
    mm[:] = X
    mm.flush()
    del mm
    with open(os.path.join(dset, "embeddings_normed_shape.json"), "w") as f:
        json.dump({"shape": [n, D], "dtype": "float16"}, f)
    E0, E1, N0, N1 = 2_400_000.0, 2_900_000.0, 1_000_000.0, 1_350_000.0
    pd.DataFrame({
        "image_id": [f"e2e_{i:06d}" for i in range(n)],
        "lv95_easting": rng.uniform(E0, E1, n),
        "lv95_northing": rng.uniform(N0, N1, n),
    }).to_parquet(os.path.join(dset, "manifest.parquet"), index=False)
    Xs = np.asarray(np.memmap(os.path.join(dset, "embeddings_normed.mmap"),
                              dtype=np.float16, mode="r", shape=(n, D)),
                    dtype=np.float32)
    Ssim = Xs @ Xs.T
    A = Ssim.copy()
    A[np.arange(n), np.arange(n)] = np.inf          # force col 0 = self
    order = np.argsort(-A, axis=1)[:, :k_file]
    sims_out = Ssim[np.arange(n)[:, None], order].astype(np.float32)
    tag = f"native{D}"
    np.save(os.path.join(dset, f"neighbors_k{k_file}_{tag}.npy"),
            order.astype(np.int64))
    np.save(os.path.join(dset, f"distances_k{k_file}_{tag}.npy"), sims_out)


def _run_stage_subprocess(dset, cert_dir, args_list):
    env = dict(os.environ,
               LANDSCAPE_VARIANT="synthetic", SYNTH_OUT=dset, SYNTH_DIM="32",
               REDUCTION_TAG="native32", CUDA_VISIBLE_DEVICES="",
               CURVATURE_CERT_DIR=cert_dir,
               LANDSCAPE_LOG_DIR=os.path.join(dset, "logs"),
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               MKL_NUM_THREADS="4")
    r = subprocess.run([sys.executable, os.path.abspath(__file__), *args_list],
                       cwd=BASE, env=env, capture_output=True, text=True,
                       timeout=1800)
    if r.returncode != 0:
        print(r.stdout[-4000:])
        print(r.stderr[-4000:], file=sys.stderr)
    return r


def run_selftest():
    t0 = time.time()
    fails = []

    def _check(name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        print(f"[selftest] {status}: {name}" + (f" ({detail})" if detail else ""))
        if not cond:
            fails.append(name)

    tmp = tempfile.mkdtemp(prefix="s07o_selftest_")
    print(f"[selftest] tmp dir: {tmp}")
    try:
        # 0. numeric canary: clean sphere r=1 must read kappa ~ 1
        rng = np.random.default_rng(7)
        S, _ = _gen_signal_cloud(_sphere_kind(1.0), 1200, rng)
        X = _embed_with_tail(S, 16, 0.0, 0.0, rng)
        nbh = _brute_neighborhoods(X, np.arange(200), 32)
        r = curvature_proxies_batch(nbh, 16)
        kmed = float(np.nanmedian(r["kappa"][r["ok"]]))
        _check("clean_sphere_kappa_within_15pct", 0.85 <= kmed <= 1.15,
               f"kappa_med={kmed:.3f}")

        # 0b. dt_search boundary hits must be marked INVALID (never read
        # tangent variance as curvature). Deterministic: a neighborhood with
        # prescribed singular spectrum whose consecutive eigen-RATIOS increase
        # toward the cut, so the max-gap argmax provably sits at the search
        # boundary — the true gap lies beyond the range.
        rng = np.random.default_rng(11)
        n_b, D_b, r_b = 33, 16, 12
        A = rng.standard_normal((n_b, D_b))
        Ac = A - A.mean(axis=0)
        U, _s, Vt = np.linalg.svd(Ac, full_matrices=False)
        s_new = np.zeros_like(_s)
        s_new[:r_b] = 2.0 ** (-(np.arange(r_b) ** 2) / 8.0)
        Xb = (U * s_new) @ Vt                    # zero-mean by construction
        rb_ = curvature_proxies_batch(Xb[None, :, :], 16, dt_search=4)
        _check("dt_boundary_marks_invalid",
               bool(rb_["dt_boundary"][0]) and not bool(rb_["ok"][0])
               and int(rb_["d_tangent"][0]) == 4,
               f"d_t={int(rb_['d_tangent'][0])}, "
               f"boundary={bool(rb_['dt_boundary'][0])}, "
               f"ok={bool(rb_['ok'][0])}")
        rb2_ = curvature_proxies_batch(Xb[None, :, :], 16, tangent_dim=4,
                                       dt_search=4)
        _check("dt_boundary_not_applied_to_fixed_dt",
               not bool(rb2_["dt_boundary"][0]),
               "explicit --tangent-dim bypasses the auto-only boundary rule")

        # 1. tiny known-answer battery: complete, self-consistent, HONEST.
        #    Low-ID + real-path rows MUST pass (regressions); the high-ID rows
        #    report the estimator's true competence — a FAIL there is an
        #    acceptable verdict (curvature ships only if certified) and must
        #    flow through to `certified` and the gate.
        cert_dir = os.path.join(tmp, "cert")
        rep = run_certify(out_dir=cert_dir, scale="tiny")
        for row in rep["checks"]:
            print(f"[selftest]   battery {row['status']}: {row['check']} — "
                  f"{row['measured']}")
        status = {r_["check"]: r_["status"] for r_ in rep["checks"]}
        expected = ({"sphere_kappa_rank_orders",
                     "sphere_kappa_scales_inverse_radius",
                     "sphere_kappa_absolute_accuracy", "plane_kappa_near_zero",
                     "saddle_kappa_correct_magnitude",
                     "scale_slope_separates_curvature_from_noise",
                     "estimator_validity", "real_path_neighbor_construction"}
                    | {f"highid{K}_flat_reads_far_below_curved"
                       for K in HIGHID_DIMS})
        missing = expected - set(status)
        _check("battery_has_all_gate_rows", not missing, f"missing: {missing}")
        must_pass = {"sphere_kappa_rank_orders",
                     "sphere_kappa_scales_inverse_radius",
                     "sphere_kappa_absolute_accuracy", "plane_kappa_near_zero",
                     "saddle_kappa_correct_magnitude",
                     "scale_slope_separates_curvature_from_noise",
                     "real_path_neighbor_construction"}
        bad_rows = [c for c in sorted(must_pass) if status.get(c) != "PASS"]
        _check("battery_lowid_and_realpath_rows_pass", not bad_rows,
               f"failing: {bad_rows}")
        _check("battery_certified_consistent",
               rep["certified"] == (not any(r_["status"] == "FAIL"
                                           for r_ in rep["checks"])))
        hi_out = {c: s for c, s in status.items() if c.startswith("highid")}
        print(f"[selftest] high-ID gate outcome (honest, may FAIL): {hi_out}"
              f" -> certified={rep['certified']}")
        rep2 = run_certify(out_dir=cert_dir, scale="tiny")
        _check("certify_idempotent", rep2 is not None
               and rep2["timestamp"] == rep["timestamp"])
        marker = os.path.join(cert_dir, CERT_MARKER_NAME)
        _check("marker_matches_verdict",
               os.path.exists(marker) == bool(rep["certified"]))

        # 2. the gate honors failure, staleness, and corruption
        bad_dir = os.path.join(tmp, "cert_bad")
        os.makedirs(bad_dir, exist_ok=True)
        with open(os.path.join(bad_dir, CERT_REPORT_NAME), "w") as f:
            json.dump({"certified": False, "params": {"scale": "tiny"}}, f)
        os.environ["CURVATURE_CERT_DIR"] = bad_dir
        ok, msg, _ = certification_status()
        _check("gate_refuses_failed_battery", ok is False and "UNCERTIFIED" in msg)
        stale_dir = os.path.join(tmp, "cert_stale")
        os.makedirs(stale_dir, exist_ok=True)
        stale = dict(rep, estimator_fingerprint="deadbeef", certified=True)
        with open(os.path.join(stale_dir, CERT_REPORT_NAME), "w") as f:
            json.dump(stale, f)
        os.environ["CURVATURE_CERT_DIR"] = stale_dir
        ok, msg, _ = certification_status()
        _check("gate_refuses_stale_fingerprint", ok is False and "STALE" in msg)
        corrupt_dir = os.path.join(tmp, "cert_corrupt")
        os.makedirs(corrupt_dir, exist_ok=True)
        with open(os.path.join(corrupt_dir, CERT_REPORT_NAME), "w") as f:
            f.write('{"certified": true, "par')     # truncated mid-write
        os.environ["CURVATURE_CERT_DIR"] = corrupt_dir
        ok, msg, _ = certification_status()
        _check("gate_refuses_corrupt_report",
               ok is False and "corrupt" in msg.lower())
        os.environ.pop("CURVATURE_CERT_DIR", None)

        # 2b. real variants refuse verdicts below full-scale certification
        old_variant = config.VARIANT
        try:
            config.VARIANT = "unit_test_real"
            a1, _n1 = _verdict_allowed(True, {"params": {"scale": "tiny"}})
            a2, _n2 = _verdict_allowed(True, {"params": {"scale": "full"}})
            a3, _n3 = _verdict_allowed(False, {"params": {"scale": "full"}})
        finally:
            config.VARIANT = old_variant
        _check("verdict_requires_full_scale_for_real_variants",
               a1 is False and _n1 and a2 is True and a3 is False)

        # 3. end-to-end real-data path (TWIN-INJECTED dataset, tol=0.05 — the
        #    real mask/dedup path, not a tol=0 no-op) in an isolated
        #    synthetic-variant dir, first UNCERTIFIED -> report-only, graceful
        dset = os.path.join(tmp, "e2e")
        _write_e2e_dataset(dset, n=1500, D=32, k_file=100, seed=0)
        empty_cert = os.path.join(tmp, "cert_empty")
        os.makedirs(empty_cert, exist_ok=True)
        stage_args = ["run", "--sample", "400", "--k-hi", "48", "--k-lo", "24",
                      "--tol", "0.05", "--shard", "256",
                      "--strata-cell-m", "50000",
                      "--region-cell-m", "20000", "--min-cell-count", "3"]
        r1 = _run_stage_subprocess(dset, empty_cert, stage_args)
        _check("e2e_uncertified_run_rc0", r1.returncode == 0)
        rp = os.path.join(dset, "curvature_report_native32.json")
        fp = os.path.join(dset, "curvature_field_native32.parquet")
        _check("e2e_outputs_exist", os.path.exists(rp) and os.path.exists(fp))
        if os.path.exists(rp):
            rj = json.load(open(rp))
            _check("e2e_uncertified_no_verdict",
                   rj["certified_instrument"] is False and rj["verdict"] is None
                   and "UNCERTIFIED" in (rj["banner"] or ""))
            mdp = rp.replace(".json", ".md")
            _check("e2e_uncertified_banner_in_md",
                   os.path.exists(mdp) and "UNCERTIFIED" in open(mdp).read())
        if os.path.exists(fp):
            import pandas as pd
            fdf = pd.read_parquet(fp)
            _check("e2e_field_has_kappa",
                   "kappa" in fdf.columns and fdf["valid"].sum() > 100
                   and np.isfinite(fdf.loc[fdf["valid"], "kappa"]).all(),
                   f"{int(fdf['valid'].sum())} valid rows (twins masked)")

        # 4. idempotency: a second run skips every stage
        r2 = _run_stage_subprocess(dset, empty_cert, stage_args)
        n_skip = r2.stdout.count("SKIP")
        _check("e2e_second_run_skips", r2.returncode == 0 and n_skip >= 3,
               f"{n_skip} SKIP lines")

        # 4b. checkpoint-key honesty: a sample re-run with DIFFERENT sampling
        # params must die loudly, never silently reuse the old sample
        r_alias = _run_stage_subprocess(
            dset, empty_cert, ["sample", "--sample", "300",
                               "--strata-cell-m", "50000"])
        _check("sample_alias_dies_loudly",
               r_alias.returncode != 0
               and "DIFFERENT sampling params" in (r_alias.stdout + r_alias.stderr))

        # 4c. aggregate skip must verify its side artifacts: delete the field
        # parquet -> a paramless re-run must REGENERATE, not skip
        os.remove(fp)
        r_regen = _run_stage_subprocess(
            dset, empty_cert, ["aggregate", "--region-cell-m", "20000",
                               "--min-cell-count", "3"])
        _check("aggregate_regenerates_side_artifacts",
               r_regen.returncode == 0 and os.path.exists(fp))

        # 5. the verdict path renders when the gate is satisfied. If the tiny
        # battery honestly failed, test the PLUMBING with a fabricated
        # certified report carrying the CURRENT fingerprints (clearly labeled;
        # synthetic variant is exempt from the full-scale rule by design).
        if rep["certified"]:
            verdict_cert = cert_dir
        else:
            verdict_cert = os.path.join(tmp, "cert_forced")
            os.makedirs(verdict_cert, exist_ok=True)
            with open(os.path.join(verdict_cert, CERT_REPORT_NAME), "w") as f:
                json.dump(dict(rep, certified=True), f)
            print("[selftest] tiny battery honestly FAILED — verdict PLUMBING "
                  "tested via a fabricated certified report (current "
                  "fingerprints); this does NOT certify the instrument")
        r3 = _run_stage_subprocess(dset, verdict_cert,
                                   ["aggregate", "--force",
                                    "--region-cell-m", "20000",
                                    "--min-cell-count", "3"])
        _check("e2e_certified_aggregate_rc0", r3.returncode == 0)
        if os.path.exists(rp):
            rj = json.load(open(rp))
            _check("e2e_certified_verdict_rendered",
                   rj["certified_instrument"] is True
                   and rj["verdict"] is not None)

        # 6. stale-sample binding (F8 class): tamper the sample's recorded
        # n_rows -> estimate must die loudly, even though its parquet exists.
        # (Run LAST — it leaves the e2e sample deliberately inconsistent.)
        spz = os.path.join(dset, "curvature_sample_native32.npz")
        with np.load(spz, allow_pickle=False) as z:
            arrs = {k: z[k] for k in z.files}
        meta = json.loads(str(arrs["meta"]))
        meta["n_rows"] = int(meta["n_rows"]) + 7
        arrs["meta"] = np.array(json.dumps(meta))
        np.savez(spz, **arrs)
        r4 = _run_stage_subprocess(
            dset, empty_cert, ["estimate", "--k-hi", "48", "--k-lo", "24",
                               "--tol", "0.05"])
        _check("estimate_stale_sample_dies_loudly",
               r4.returncode != 0
               and "stale" in (r4.stdout + r4.stderr).lower())
    finally:
        if fails:
            print(f"[selftest] keeping tmp dir for inspection: {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    mins = (time.time() - t0) / 60.0
    if fails:
        print(f"[selftest] FAILED ({len(fails)}): {fails}  ({mins:.1f} min)")
        sys.exit(1)
    print(f"[selftest] ALL PASS  ({mins:.1f} min)")


# ===========================================================================
# CLI
# ===========================================================================
def main():
    argv = sys.argv[1:]
    # flag-form aliases (repo convention: every script answers --selftest)
    if "--selftest" in argv:
        run_selftest()
        return
    if argv and argv[0] == "--certify":
        argv[0] = "certify"
    ap = argparse.ArgumentParser(
        description="s07o: local manifold curvature (certification-gated)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    stage = argparse.ArgumentParser(add_help=False)
    stage.add_argument("--tag", default=None,
                       help="reduction tag (default: active, e.g. native4096)")
    stage.add_argument("--k", type=int, default=None,
                       help="which s04 k-file (default REF_K)")
    stage.add_argument("--force", action="store_true")

    sp = sub.add_parser("sample", parents=[stage],
                        help="stratified spatial sample of points")
    est = sub.add_parser("estimate", parents=[stage],
                         help="per-point curvature proxies (resumable shards)")
    agg = sub.add_parser("aggregate", parents=[stage],
                         help="distribution + field export + regions + report")
    run_p = sub.add_parser("run", parents=[stage],
                           help="sample -> estimate -> aggregate")
    for p in (sp, run_p):
        p.add_argument("--sample", type=int, default=DEFAULT_SAMPLE_SIZE)
        p.add_argument("--strata-cell-m", type=float,
                       default=DEFAULT_STRATA_CELL_M)
        p.add_argument("--no-stratify", action="store_true")
        p.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    for p in (est, run_p):
        p.add_argument("--k-hi", type=int, default=DEFAULT_K_HI)
        p.add_argument("--k-lo", type=int, default=None,
                       help="default k_hi // 2")
        p.add_argument("--tol", type=float, default=DEFAULT_TOL,
                       help="twin-mask distance (project convention 0.05)")
        p.add_argument("--tangent-dim", type=int, default=0,
                       help="0 = per-point max-eigengap (default)")
        p.add_argument("--d-cap", type=int, default=DEFAULT_D_CAP)
        p.add_argument("--m-normal", type=int, default=DEFAULT_M_NORMAL)
        p.add_argument("--dt-search", type=int, default=DEFAULT_DT_SEARCH)
        p.add_argument("--shard", type=int, default=DEFAULT_SHARD)
        p.add_argument("--subbatch", type=int, default=DEFAULT_SUBBATCH)
    for p in (agg, run_p):
        p.add_argument("--region-cell-m", type=float,
                       default=DEFAULT_REGION_CELL_M)
        p.add_argument("--high-q", type=float, default=DEFAULT_HIGH_Q)
        p.add_argument("--min-cell-count", type=int,
                       default=DEFAULT_MIN_CELL_COUNT)

    cert = sub.add_parser("certify", help="known-answer battery (THE gate)")
    cert.add_argument("--scale", choices=("full", "tiny"), default="full")
    cert.add_argument("--seed", type=int, default=None)
    cert.add_argument("--force", action="store_true")
    cert.add_argument("--out", default=None,
                      help="cert dir (default $CURVATURE_CERT_DIR or "
                           "outputs_synthetic/curvature_battery)")

    sub.add_parser("status", help="certification + artifact status")
    sub.add_parser("selftest", help="tiny CPU battery + e2e plumbing test")

    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        run_selftest()
        return
    if a.cmd == "certify":
        rep = run_certify(out_dir=a.out, scale=a.scale, seed=a.seed,
                          force=a.force)
        # rc mirrors the battery VERDICT: artifact-gated drivers (`certify &&
        # run`) must not proceed believing a FAILED battery succeeded.
        sys.exit(0 if rep.get("certified") else 1)
    if a.cmd == "status":
        ok, msg, _ = certification_status()
        print(f"[s07o] certification: {'CERTIFIED' if ok else 'NOT CERTIFIED'} — {msg}")
        tag = config.active_reduction_tag()
        for p in (sample_path(tag), points_path(tag), field_path(tag),
                  report_path(tag)):
            print(f"[s07o]   {'present' if os.path.exists(p) else 'absent '}: {p}")
        return

    tag = a.tag or config.active_reduction_tag()
    k_file = a.k or config.REF_K
    if a.cmd in ("sample", "run"):
        stage_sample(tag, k_file, a.sample, a.strata_cell_m, a.seed,
                     force=a.force, no_stratify=a.no_stratify)
    if a.cmd in ("estimate", "run"):
        k_lo = a.k_lo if a.k_lo else a.k_hi // 2
        stage_estimate(tag, k_file, a.k_hi, k_lo, a.tol, a.tangent_dim,
                       a.d_cap, a.m_normal, a.dt_search, a.shard, a.subbatch,
                       force=a.force)
    if a.cmd in ("aggregate", "run"):
        stage_aggregate(tag, a.region_cell_m, a.high_q, a.min_cell_count,
                        force=a.force and a.cmd == "aggregate")


if __name__ == "__main__":
    main()
