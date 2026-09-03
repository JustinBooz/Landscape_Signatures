"""
Step 15: Localizability Field  (WS2a — standalone, NOT in run_pipeline.STEPS)
==============================================================================
Per-image **localizability** = inverse geographic dispersion of the image's
appearance-nearest neighbors (raw embedding-kNN from s04, raw native tag — NOT
the SNN graph). Tight neighbor geography ⇒ distinctive/localizable; scattered ⇒
generic. The native operationalization of *distinctiveness as a field* for the
continuum reframe. Spec: `s15_localizability_spec.md`.

Core contract (spec §2-§5):
  * k ∈ {50,100,200} (whichever s04 artifacts exist for the active tag).
  * Neighbor masking: self, embedding-near-duplicates (dist ≤ dup_tol, the
    s07g/s07j tol=0.05 convention), same `pano_id` (REPAIRED manifest only —
    refuses to run without the generation's alignment attestation marker —
    v1 META_ALIGNMENT_REPAIRED / *_v2 V2_ALIGNMENT_ATTESTED, B19),
    and geographic near-field (< min_geo_m, covers same-burst frames).
  * Spread stats per image: standard_distance (primary), median_pairwise
    (exact, numba), radius_p90; localizability_raw = -log(standard_distance).
  * Density correction 3a: residualize log(std_dist) on log(local_density)
    (density from the m-th geographic neighbor radius). corrected = -residual.
  * Density correction 3b: density-equalized resampling (cap per cell), report
    Spearman agreement with 3a.
  * Negative control: under coordinate permutation, an image's n_used neighbor
    coords are an iid draw from the global coordinate pool, so the null spread
    depends ONLY on n_used. We therefore build the exact permutation null per
    n_used by Monte-Carlo draws from the pool (equivalent to, and far cheaper
    than, recomputing the field under 100 full permutations), plus 3 explicit
    full-permutation passes on a subsample to demonstrate residual collapse.
    The 16.6M simultaneous tests carry BH-FDR q-values AND a registered effect
    floor (`negative_control_qvalue` / `_effect_log` / `_significant`), with the
    n_eff block count reported beside them (L5, 2026-08-10).
  * ZERO-SPREAD CENSORING (L5, 2026-08-10): standard_distance == 0 (every
    retained neighbor at ONE LV95 coordinate) is left-censored at `--sd-floor-m`
    and flagged in `standard_distance_censored_k*`. Before the fix `log(0)` made
    `localizability_corrected` literally +inf on those rows (8,116 at k=50 in
    v2 7B) while `localizability_raw` was NaN on the same rows, and one +inf was
    enough to make the field's own validity diagnostic read `Infinity`.
  * multiscale_slope: d log(std_dist) / d log(k) across the available k.

Outputs (per variant dir): localizability_per_image.parquet,
localizability_grid.parquet, localizability_by_structure.parquet,
localizability_report.json. Checkpoint: skips if the per-image parquet exists
(--force to rebuild). CPU-only.

Run:
  LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
    conda run -n baukultur_vpr python s15_localizability.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
import interp_common  # noqa: E402

logger = config.setup_logging("s15_localizability")

# accepted synonyms for the same-pano/burst mask column (a silent rename would
# silently DISABLE the registered mask — WSF §2 WS1 major); which one actually
# fed the mask is recorded in the report.
PANO_COL_SYNONYMS = ("pano_id", "source_pano_id")


# ---------------------------------------------------------------------------
# numba kernels
# ---------------------------------------------------------------------------
def _kernels():
    from numba import njit, prange

    @njit(parallel=True, cache=True)
    def spread_stats(nbrs, dists, ex, ey, pano, dup_tol, min_geo, out):
        """Per row: mask neighbors, then spread stats over survivors.
        out columns: n_used, std_dist, median_pairwise, radius_p90, cx, cy."""
        n, k = nbrs.shape
        for i in prange(n):
            xs = np.empty(k, np.float64)
            ys = np.empty(k, np.float64)
            m = 0
            xi = ex[i]
            yi = ey[i]
            pi = pano[i]
            for j in range(k):
                nb = nbrs[i, j]
                if nb < 0 or nb == i:
                    continue
                if dists[i, j] <= dup_tol:           # embedding near-duplicate
                    continue
                if pi >= 0 and pano[nb] == pi:        # same pano/burst
                    continue
                dx = ex[nb] - xi
                dy = ey[nb] - yi
                if dx * dx + dy * dy < min_geo * min_geo:   # few-meter co-location
                    continue
                xs[m] = ex[nb]
                ys[m] = ey[nb]
                m += 1
            out[i, 0] = m
            if m < 2:
                out[i, 1] = np.nan
                out[i, 2] = np.nan
                out[i, 3] = np.nan
                out[i, 4] = np.nan
                out[i, 5] = np.nan
                continue
            cx = 0.0
            cy = 0.0
            for t in range(m):
                cx += xs[t]
                cy += ys[t]
            cx /= m
            cy /= m
            # standard distance + radius_p90 (distance to centroid)
            dc = np.empty(m, np.float64)
            s2 = 0.0
            for t in range(m):
                dx = xs[t] - cx
                dy = ys[t] - cy
                d2 = dx * dx + dy * dy
                s2 += d2
                dc[t] = np.sqrt(d2)
            out[i, 1] = np.sqrt(s2 / m)
            dc.sort()
            p = 0.9 * (m - 1)
            lo = int(p)
            hi = min(lo + 1, m - 1)
            out[i, 3] = dc[lo] + (p - lo) * (dc[hi] - dc[lo])
            # exact median pairwise distance
            npair = m * (m - 1) // 2
            pw = np.empty(npair, np.float64)
            c = 0
            for a in range(m):
                for b in range(a + 1, m):
                    dx = xs[a] - xs[b]
                    dy = ys[a] - ys[b]
                    pw[c] = np.sqrt(dx * dx + dy * dy)
                    c += 1
            pw.sort()
            out[i, 2] = pw[npair // 2] if npair % 2 == 1 else \
                0.5 * (pw[npair // 2 - 1] + pw[npair // 2])
            out[i, 4] = cx
            out[i, 5] = cy

    return spread_stats


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def available_ks(tag):
    return [k for k in tuple(config.KNN_K_VALUES)
            if os.path.exists(config.knn_neighbors_path_tag(tag, k))
            and os.path.exists(config.knn_distances_path_tag(tag, k))]


def load_manifest():
    import pyarrow.parquet as pq
    names = set(pq.ParquetFile(config.manifest_path()).schema_arrow.names)
    pano_col = next((c for c in PANO_COL_SYNONYMS if c in names), None)
    if pano_col is None:
        logger.warning(f"manifest has none of {PANO_COL_SYNONYMS} — the "
                       f"registered same-pano mask is DISABLED for this run")
    elif pano_col != "pano_id":
        logger.warning(f"same-pano mask fed by synonym column {pano_col!r} "
                       f"(canonical name is 'pano_id')")
    cols = [c for c in ("global_index", "lv95_easting", "lv95_northing")
            if c in names] + ([pano_col] if pano_col else [])
    man = pd.read_parquet(config.manifest_path(), columns=cols)
    ex = man["lv95_easting"].to_numpy(np.float64)
    ey = man["lv95_northing"].to_numpy(np.float64)
    if pano_col is not None:
        s = man[pano_col].astype("string")
        # "", "None", "nan" are NON-pano placeholders (the enrichment stored
        # str(meta.get('pano_id','')) -> "" for sequence sources) — treat as null,
        # else every sequence frame would mask every neighbor as "same pano".
        null = s.isna() | s.isin(["", "None", "nan", "<NA>"])
        codes = pd.factorize(s.fillna("__NA__"))[0]
        pano = np.where(null.to_numpy(), -1, codes).astype(np.int64)
    else:
        pano = np.full(len(man), -1, np.int64)
    return ex, ey, pano, pano_col


def compute_k_pass(tag, k, ex, ey, pano, dup_tol, min_geo, chunk):
    spread_stats = _kernels()
    nbrs = np.load(config.knn_neighbors_path_tag(tag, k), mmap_mode="r")
    dists = np.load(config.knn_distances_path_tag(tag, k), mmap_mode="r")
    # a stale s04 kNN vs a new/rebuilt manifest = silent numba garbage (the
    # kernel does no bounds check) — refuse instead (WSF §2 WS1 major)
    if nbrs.shape[0] != len(ex) or dists.shape[0] != len(ex):
        raise SystemExit(
            f"kNN rows (nbrs {nbrs.shape[0]:,} / dists {dists.shape[0]:,}) != "
            f"manifest rows {len(ex):,} for tag={tag} k={k} — stale s04 "
            f"artifacts vs this manifest; rebuild s04 before s15")
    n = nbrs.shape[0]
    out = np.empty((n, 6), np.float64)
    t0 = time.time()
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        spread_stats(np.ascontiguousarray(nbrs[s:e]).astype(np.int64),
                     np.ascontiguousarray(dists[s:e]).astype(np.float64),
                     ex, ey, pano, dup_tol, min_geo, out[s:e])
        logger.info(f"  k={k}: {e:,}/{n:,} rows ({time.time()-t0:.0f}s)")
    return out  # n_used, std_dist, median_pw, radius_p90, cx, cy


def local_density(ex, ey, m_density):
    """Density via the m-th geographic neighbor radius: rho = m / (pi r_m^2)."""
    from scipy.spatial import cKDTree
    pts = np.column_stack([ex, ey])
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=m_density + 1, workers=-1)   # includes self at 0
    r_m = np.maximum(d[:, m_density], 1.0)                # >= 1 m, avoids /0
    rho = m_density / (np.pi * r_m ** 2)
    return rho, r_m


def censor_standard_distance(std_dist, floor_m):
    """LEFT-CENSOR the neighbor spread at `floor_m` metres. Returns (sd, censored).

    WHY (geometry audit A5 / L5 fix, 2026-08-10). `standard_distance` is exactly
    0 when every retained appearance-neighbor sits at ONE LV95 coordinate — a
    whole co-located capture (a different `pano_id` at the same point, ≥ the
    50 m near-field mask away from the query, so neither mask removes it). The
    spread is then not "infinitely tight", it is BELOW THE RESOLUTION of the
    estimator: with all mass at a single point the log is undefined. `log(0)`
    silently produced −inf, so `localizability_corrected = -(log sd - pred)` came
    out **+inf** while `localizability_raw` (which guarded the same expression
    with `np.where(sd > 0, sd, nan)`) came out NaN — the two fields disagreed on
    the same rows, and one +inf anywhere makes every downstream mean, weight and
    diagnostic infinite (that is precisely how `real_mean_abs_dev` read
    `Infinity`). The censoring floor makes the statement explicit: "spread below
    `floor_m` is unresolvable", 1 m matching the identical floor already used for
    the density radius (`local_density`). Every censored row is flagged in
    `standard_distance_censored_k*` and counted in the report; any weighting must
    consult the flag, because a censored row sits at the very top of the field by
    construction. `--sd-floor-m 0` disables censoring and yields NaN instead.
    """
    sd = np.asarray(std_dist, np.float64)
    censored = np.isfinite(sd) & (sd <= 0)
    if floor_m and floor_m > 0:
        out = np.where(censored, float(floor_m), sd)
    else:
        out = np.where(censored, np.nan, sd)
    # anything still non-positive/non-finite is NaN, never ±inf
    out = np.where(np.isfinite(out) & (out > 0), out, np.nan)
    return out, censored


def finite_mean_abs_dev(x):
    """Mean |x - mean(x)| over FINITE entries only, plus the non-finite count.

    `np.nanmean` propagates ±inf (mean -> inf -> every deviation inf), which is
    how a 34-row contamination in a 200k subsample turned the permutation
    residual-collapse diagnostic into a literal `Infinity`. Never use nanmean on
    a field that can carry an infinity.
    """
    x = np.asarray(x, np.float64)
    fin = np.isfinite(x)
    n_bad = int((~fin).sum())
    if not fin.any():
        return float("nan"), n_bad, 0
    v = x[fin]
    return float(np.mean(np.abs(v - v.mean()))), n_bad, int(fin.sum())


def residualize(std_dist, rho):
    """3a: corrected = -(log std_dist - fit(log rho)). Returns corrected, fit info.

    Non-positive / non-finite `std_dist` yields NaN (never ±inf) — see
    `censor_standard_distance` for the policy that decides which rows get here.
    """
    ok = np.isfinite(std_dist) & (std_dist > 0) & np.isfinite(rho) & (rho > 0)
    if ok.sum() < 100:
        logger.warning(f"residualize: only {int(ok.sum())} usable rows — masks too "
                       f"aggressive (check dup_tol/min_geo/pano)? returning NaN field")
        return np.full(len(std_dist), np.nan), {"slope": None, "n_fit": int(ok.sum())}
    x = np.log(rho[ok])
    y = np.log(std_dist[ok])
    slope, intercept = np.polyfit(x, y, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        pred = slope * np.log(np.where(rho > 0, rho, np.nan)) + intercept
        sd_ok = np.isfinite(std_dist) & (std_dist > 0)
        resid = np.where(sd_ok, np.log(np.where(sd_ok, std_dist, 1.0)) - pred, np.nan)
    corrected = -resid
    n_nonfinite = int((~np.isfinite(corrected)).sum())
    r2 = 1.0 - np.nanvar(y - (slope * x + intercept)) / np.nanvar(y)
    assert not np.isinf(corrected).any(), "residualize emitted an infinity"
    return corrected, {"slope": float(slope), "intercept": float(intercept),
                       "r2": float(r2), "n_fit": int(ok.sum()),
                       "n_nonfinite_out": n_nonfinite}


def negative_control(out_k, ex, ey, pool_size, draws, seed):
    """Per-image empirical p via the per-n_used permutation null (see header).

    Pure numpy: for each distinct n_used, draw `draws` random coordinate sets of
    that size from the pool and compute their standard distance — exactly the
    coordinate-permutation null, built once per size instead of per image.

    SCOPE NOTE (geometry audit A5, 2026-08-05 — verified, and the audit's proposed
    "fix" rejected). These p-values test the RAW std_dist, but they apply to the
    published `corrected` field IDENTICALLY: corrected = -(log std_dist - pred_i)
    where pred_i = slope*log(rho_i)+intercept is a PER-IMAGE constant under this
    null (rho_i is the image's own location density, untouched by the neighbor-
    coordinate draw), and a per-image monotone transform leaves a per-image
    permutation p-value invariant. Recomputing the null on `corrected` would
    produce byte-identical p-values at higher cost.
    What these p-values do NOT validate is the CROSS-IMAGE comparability of the
    corrected field (whether the density residualization makes values comparable
    across density regimes) — that currently rests only on the 3-permutation,
    200k-row, i.i.d.-null collapse demo, and its proper validation is registered
    as Wave-0/1 work in v2/GEOMETRY_TEST_PROGRAMME.md, not claimed here."""
    rng = np.random.default_rng(seed)
    pool_idx = rng.choice(len(ex), size=min(pool_size, len(ex)), replace=False)
    px = ex[pool_idx]
    py = ey[pool_idx]
    n_used = out_k[:, 0].astype(np.int64)
    obs = out_k[:, 1]
    pvals = np.full(len(n_used), np.nan)
    null_med = np.full(len(n_used), np.nan)     # null median spread at that n
    sizes = np.unique(n_used[n_used >= 2])
    for n in sizes:
        idx = rng.integers(0, len(px), size=(draws, int(n)))
        xs = px[idx]
        ys = py[idx]
        sd = np.sqrt(((xs - xs.mean(1, keepdims=True)) ** 2
                      + (ys - ys.mean(1, keepdims=True)) ** 2).mean(1))
        sd.sort()
        m = (n_used == n) & np.isfinite(obs)
        if m.any():
            pvals[m] = (np.searchsorted(sd, obs[m], side="right") + 1) / (draws + 1)
            null_med[m] = 0.5 * (sd[(draws - 1) // 2] + sd[draws // 2])
    return pvals, null_med, {"null_sizes": int(len(sizes)), "draws": int(draws),
                             "pool": int(len(px)),
                             "p_floor": float(1.0 / (draws + 1))}


def equalized_check(out_k, ex, ey, nbr_path, dist_path, pano, dup_tol, min_geo,
                    cell_m, cap, seed, chunk):
    """3b: cap images per cell -> recompute spread counting only RETAINED neighbors;
    Spearman vs the 3a-corrected field on retained rows is reported by caller."""
    rng = np.random.default_rng(seed)
    cellx = np.floor(ex / cell_m).astype(np.int64)
    celly = np.floor(ey / cell_m).astype(np.int64)
    cell = cellx * 1_000_003 + celly
    order = rng.permutation(len(cell))
    seen = {}
    keep = np.zeros(len(cell), bool)
    for i in order:
        c = cell[i]
        cnt = seen.get(c, 0)
        if cnt < cap:
            keep[i] = True
            seen[c] = cnt + 1
    # recompute spread counting only RETAINED neighbors: flag dropped neighbors'
    # distance as 0 so the kernel's dup_tol mask removes them (0 <= dup_tol always).
    spread_stats = _kernels()
    nbrs = np.load(nbr_path, mmap_mode="r")
    dists = np.load(dist_path, mmap_mode="r")
    n = nbrs.shape[0]
    out = np.full((n, 6), np.nan)
    drop = ~keep
    t0 = time.time()
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        nb = np.ascontiguousarray(nbrs[s:e]).astype(np.int64)
        dd = np.ascontiguousarray(dists[s:e]).astype(np.float64)
        # force-drop non-retained neighbors by flagging their distance as dup
        dd[drop[nb]] = 0.0
        spread_stats(nb, dd, ex, ey, pano, dup_tol, min_geo, out[s:e])
    logger.info(f"  3b equalized pass done ({time.time()-t0:.0f}s; retained "
                f"{int(keep.sum()):,}/{n:,})")
    return out[:, 1], keep


# ---------------------------------------------------------------------------
def run(args):
    tag = config.active_reduction_tag()
    sfx = args.out_suffix or ""
    if sfx:
        logger.warning(f"writing to SUFFIXED artifacts '{sfx}' — the registered "
                       f"localizability_* artifacts are left untouched")
    out_pi = os.path.join(config.OUTPUT_DIR,
                          f"localizability_per_image{sfx}.parquet")
    out_grid = os.path.join(config.OUTPUT_DIR, f"localizability_grid{sfx}.parquet")
    out_struct = os.path.join(config.OUTPUT_DIR,
                              f"localizability_by_structure{sfx}.parquet")
    out_rep = os.path.join(config.OUTPUT_DIR, f"localizability_report{sfx}.json")
    if os.path.exists(out_pi) and not args.force:
        logger.info(f"[CHECKPOINT] {out_pi} exists — skip (--force to rebuild)")
        return

    # data-integrity gate: pano-mask + sidecars are only valid once this
    # generation's alignment attestation exists (B19: v1 repair marker /
    # *_v2 V2_ALIGNMENT_ATTESTED.marker)
    interp_common.alignment_marker_gate()

    t_start = time.time()
    ks = available_ks(tag)
    if not ks:
        raise SystemExit(f"no s04 kNN artifacts for tag {tag}")
    logger.info(f"STEP 15: localizability | variant={config.VARIANT} tag={tag} "
                f"k={ks} dup_tol={args.dup_tol} min_geo={args.min_geo_m}m")

    ex, ey, pano, pano_col = load_manifest()
    report = {"variant": config.VARIANT, "tag": tag, "ks": ks,
              "dup_tol": args.dup_tol, "min_geo_m": args.min_geo_m,
              "pano_mask_column": pano_col,   # which column fed the same-pano mask
              "started": time.strftime("%F %T")}

    per_k = {}
    for k in ks:
        logger.info(f"k={k}: spread stats (masked)…")
        per_k[k] = compute_k_pass(tag, k, ex, ey, pano,
                                  args.dup_tol, args.min_geo_m, args.chunk)

    logger.info(f"local density (m={args.m_density})…")
    rho, r_m = local_density(ex, ey, args.m_density)

    df = pd.DataFrame({"global_index": np.arange(len(ex), dtype=np.int64),
                       "local_density": rho, "density_radius_m": r_m})
    log_sd = {}
    sd_cens = {}
    report["standard_distance_censoring"] = {
        "floor_m": float(args.sd_floor_m),
        "policy": ("spread of exactly 0 (every retained neighbor at ONE LV95 "
                   "coordinate) is BELOW the estimator's resolution, not "
                   "infinite localizability: it is left-censored at floor_m and "
                   "flagged in standard_distance_censored_k*; floor 0 -> NaN. "
                   "Censored rows sit at the top of the field by construction — "
                   "any weighting MUST consult the flag."),
        "per_k": {}}
    for k in ks:
        o = per_k[k]
        sd_raw = o[:, 1]
        sd, censored = censor_standard_distance(sd_raw, args.sd_floor_m)
        sd_cens[k] = sd
        n_cens = int(censored.sum())
        n_nan = int((~np.isfinite(sd)).sum())
        report["standard_distance_censoring"]["per_k"][f"k{k}"] = {
            "n_zero_spread_censored": n_cens,
            "frac_censored": float(n_cens / max(len(sd), 1)),
            "n_nan_after": n_nan}
        if n_cens:
            logger.warning(f"k={k}: {n_cens:,} rows have standard_distance == 0 "
                           f"(all retained neighbors at ONE coordinate) — "
                           f"left-censored at {args.sd_floor_m} m and flagged in "
                           f"standard_distance_censored_k{k}; they are NOT "
                           f"infinitely localizable and must not be weighted as if "
                           f"they were")
        df[f"n_neighbors_used_k{k}"] = o[:, 0].astype(np.int32)
        df[f"standard_distance_k{k}"] = sd_raw          # unmodified measurement
        df[f"standard_distance_censored_k{k}"] = censored
        df[f"median_pairwise_k{k}"] = o[:, 2]
        df[f"radius_p90_k{k}"] = o[:, 3]
        df[f"localizability_raw_k{k}"] = -np.log(sd)
        corrected, fit = residualize(sd, rho)
        df[f"localizability_corrected_k{k}"] = corrected
        report[f"density_fit_k{k}"] = fit
        log_sd[k] = np.log(sd)
        assert not np.isinf(corrected).any(), \
            f"localizability_corrected_k{k} still carries an infinity"

    # multiscale slope: d log(std) / d log(k)
    if len(ks) >= 2:
        lk = np.log(np.array(ks, dtype=np.float64))
        Y = np.vstack([log_sd[k] for k in ks])            # (nk, N)
        lkc = lk - lk.mean()
        denom = float((lkc ** 2).sum())
        Yc = Y - np.nanmean(Y, axis=0, keepdims=True)
        df["multiscale_slope"] = np.nansum(Yc * lkc[:, None], axis=0) / denom

    # negative control on the primary k (largest)
    k0 = max(ks)
    logger.info(f"negative control (per-n_used permutation null, k={k0})…")
    pvals, null_med, ncinfo = negative_control(per_k[k0], ex, ey,
                                              args.null_pool, args.null_draws,
                                              args.seed)
    df["negative_control_pvalue"] = pvals
    # FDR + an effect floor: 16.6M simultaneous tests without either is not a
    # control (L5). The effect is the log-ratio of the chance spread at the same
    # n_used to the observed (censored) spread — "how many log units tighter
    # than chance"; it is written out so any floor can be re-applied downstream
    # without recomputing the null.
    import rigor
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = np.log(null_med) - np.log(sd_cens[k0])
    eff = np.where(np.isfinite(eff), eff, np.nan)
    q = np.full(len(pvals), np.nan)
    fin = np.isfinite(pvals)
    if fin.any():
        q[fin] = rigor.benjamini_hochberg(pvals[fin])
    sig = fin & (np.where(np.isfinite(q), q, 1.0) <= args.nc_alpha) \
        & (np.where(np.isfinite(eff), eff, -np.inf) >= args.nc_effect_floor)
    df["negative_control_qvalue"] = q.astype(np.float32)
    df["negative_control_effect_log"] = eff.astype(np.float32)
    df["negative_control_significant"] = sig
    report["negative_control"] = ncinfo
    report["negative_control_summary"] = {
        "median_p": float(np.nanmedian(pvals)),
        "frac_p_lt_05": float((pvals[fin] < 0.05).mean()) if fin.any() else None,
        "alpha": float(args.nc_alpha),
        "effect_floor_log_units": float(args.nc_effect_floor),
        "frac_q_le_alpha": float((q[fin] <= args.nc_alpha).mean()) if fin.any() else None,
        "frac_significant_q_and_effect": float(sig.sum() / max(int(fin.sum()), 1)),
        "median_effect_log": float(np.nanmedian(eff)),
        "n_tests": int(fin.sum()),
        "n_eff_blocks_25km": int(rigor.neff_blocks(
            np.column_stack([ex[fin], ey[fin]]), 25_000.0)) if fin.any() else 0,
        "dependence_note": ("these are 16.6M spatially dependent per-image tests; "
                            "BH assumes independence/PRDS and the blocks count is "
                            "the honest deflation — quote it beside any fraction"),
        "direction_note": ("p is LEFT-tailed on the spread: small p = the image's "
                           "appearance-neighbors are TIGHTER in geography than a "
                           "chance draw of the same size, i.e. localizable"),
    }
    logger.info(f"negative control: {report['negative_control_summary']['frac_significant_q_and_effect']:.4f} "
                f"of {int(fin.sum()):,} images pass BH q<={args.nc_alpha:g} AND "
                f"effect>={args.nc_effect_floor:g} log-units "
                f"(n_eff 25km blocks {report['negative_control_summary']['n_eff_blocks_25km']:,})")

    # explicit full-permutation residual-collapse demo (3 perms, subsample):
    # recompute the REAL kernel on permuted coordinates for a 200k subsample —
    # corrected localizability must collapse toward 0 under permutation.
    rng = np.random.default_rng(args.seed)
    sub = np.sort(rng.choice(len(ex), size=min(200_000, len(ex)), replace=False))
    spread_stats = _kernels()
    nbrs0 = np.load(config.knn_neighbors_path_tag(tag, k0), mmap_mode="r")
    dst0 = np.load(config.knn_distances_path_tag(tag, k0), mmap_mode="r")
    assert nbrs0.shape[0] == len(ex), \
        f"k0 kNN rows {nbrs0.shape[0]:,} != manifest {len(ex):,} (stale s04)"
    nb_sub = np.ascontiguousarray(nbrs0[sub]).astype(np.int64)
    dd_sub = np.ascontiguousarray(dst0[sub]).astype(np.float64)
    collapse, perm_bad = [], []
    for p in range(3):
        perm = rng.permutation(len(ex))
        exp, eyp, panop = ex[perm], ey[perm], pano[perm]
        op = np.empty((len(sub), 6), np.float64)
        spread_stats(nb_sub, dd_sub, exp, eyp, panop,
                     args.dup_tol, args.min_geo_m, op)
        sd_perm, _ = censor_standard_distance(op[:, 1], args.sd_floor_m)
        corr_perm, _ = residualize(sd_perm, rho[perm][sub])
        mad_p, nbad_p, _ = finite_mean_abs_dev(corr_perm)
        collapse.append(mad_p)
        perm_bad.append(nbad_p)
    real = df[f"localizability_corrected_k{k0}"].to_numpy()[sub]
    real_mad, real_bad, real_n = finite_mean_abs_dev(real)
    ratio = (real_mad / np.mean(collapse)) if np.isfinite(real_mad) \
        and np.mean(collapse) > 0 else float("nan")
    report["permutation_residual_collapse"] = {
        "perm_mean_abs_dev": collapse,
        "real_mean_abs_dev": real_mad,
        "real_over_perm_ratio": float(ratio),
        "n_subsample": int(len(sub)), "n_finite_real": real_n,
        "n_nonfinite_real": real_bad, "n_nonfinite_perm": perm_bad,
        "note": ("permuted corrected-field dispersion should be far below the "
                 "real one; the statistic is computed over FINITE rows only and "
                 "the excluded count is reported — a single +inf used to make "
                 "this diagnostic read Infinity and silently void the check")}
    if not np.isfinite(real_mad) or not np.isfinite(ratio):
        logger.warning("permutation residual-collapse diagnostic is NOT VALID "
                       "(non-finite) — do not treat the density correction as "
                       "checked")
    else:
        logger.info(f"permutation residual collapse: real {real_mad:.4f} vs perm "
                    f"{np.mean(collapse):.4f} (ratio {ratio:.1f}×; "
                    f"{real_bad} non-finite rows excluded)")

    # 3b density-equalized cross-check on the primary k
    logger.info("3b density-equalized resampling cross-check…")
    sd_bal, keep = equalized_check(per_k[k0], ex, ey,
                                   config.knn_neighbors_path_tag(tag, k0),
                                   config.knn_distances_path_tag(tag, k0),
                                   pano, args.dup_tol, args.min_geo_m,
                                   args.eq_cell_m, args.eq_cap, args.seed, args.chunk)
    from scipy import stats as sps
    # sd_bal == 0 is finite but -log(0) is +inf: exclude it explicitly (an inf
    # here does not NaN the Spearman, it silently piles rows onto the top rank)
    sd_bal_c, bal_cens = censor_standard_distance(sd_bal, args.sd_floor_m)
    m = (keep & np.isfinite(sd_bal_c) & (sd_bal_c > 0)
         & np.isfinite(df[f"localizability_corrected_k{k0}"]))
    if m.sum() > 1000:
        rho_s = sps.spearmanr(-np.log(sd_bal_c[m]),
                              df.loc[m, f"localizability_corrected_k{k0}"]).statistic
        report["equalized_vs_corrected_spearman"] = float(rho_s)
        report["equalized_check"] = {
            "n_compared": int(m.sum()),
            "n_zero_spread_in_equalized": int(bal_cens.sum()),
            "note": ("3a (density residualization) vs 3b (density-equalized "
                     "resampling) on retained rows; a LOW value means the two "
                     "density compensations do not agree and the corrected "
                     "field is not robust to how density is compensated")}
        logger.info(f"  3a-vs-3b Spearman = {rho_s:.3f} over {int(m.sum()):,} rows")

    df.to_parquet(out_pi + ".tmp", index=False)
    os.rename(out_pi + ".tmp", out_pi)
    logger.info(f"wrote {out_pi}")

    # grid raster
    g = args.grid_m
    cellx = np.floor(ex / g).astype(np.int64)
    celly = np.floor(ey / g).astype(np.int64)
    gd = pd.DataFrame({"cell_x": cellx, "cell_y": celly,
                       "loc": df[f"localizability_corrected_k{k0}"],
                       "cens": df[f"standard_distance_censored_k{k0}"]})
    grid = (gd.groupby(["cell_x", "cell_y"], observed=True)
            .agg(localizability_corrected=("loc", "mean"), n=("loc", "size"),
                 n_censored=("cens", "sum"))
            .reset_index())
    assert np.isfinite(grid["localizability_corrected"]).all() \
        or args.sd_floor_m == 0, "localizability grid carries a non-finite cell"
    grid["e_center"] = (grid.cell_x + 0.5) * g
    grid["n_center"] = (grid.cell_y + 0.5) * g
    grid.to_parquet(out_grid + ".tmp", index=False)
    os.rename(out_grid + ".tmp", out_grid)
    logger.info(f"wrote {out_grid} ({len(grid):,} cells @ {g} m)")

    # per-structure summary (reference Leiden labels, if present)
    lp = config.leiden_labels_path_tag(tag, config.REF_K, config.REF_GRAPH,
                                       config.REF_RES, config.REF_SEED)
    if os.path.exists(lp):
        lab = np.load(lp)
        sd = pd.DataFrame({"cluster": lab,
                           "loc": df[f"localizability_corrected_k{k0}"]})
        st = (sd.groupby("cluster", observed=True)["loc"]
              .agg(["mean", "median",
                    lambda x: x.quantile(0.1), lambda x: x.quantile(0.9), "size"]))
        st.columns = ["mean", "median", "q10", "q90", "n"]
        st.reset_index().to_parquet(out_struct + ".tmp", index=False)
        os.rename(out_struct + ".tmp", out_struct)
        logger.info(f"wrote {out_struct}")

    # opportunistic cross-backbone grid Spearman (grids are geographic — no row map needed)
    for ov, od in config.all_variant_output_dirs().items():
        if od == config.OUTPUT_DIR:
            continue
        og = next((c for c in (os.path.join(od, f"localizability_grid{sfx}.parquet"),
                               os.path.join(od, "localizability_grid.parquet"))
                   if os.path.exists(c)), os.path.join(od, "none"))
        if os.path.exists(og):
            logger.info(f"  cross-backbone comparison vs {ov} reads {og}")
            other = pd.read_parquet(og)
            mrg = grid.merge(other, on=["cell_x", "cell_y"], suffixes=("", "_o"))
            if len(mrg) > 100:
                r = sps.spearmanr(mrg.localizability_corrected,
                                  mrg.localizability_corrected_o).statistic
                report.setdefault("cross_backbone_grid_spearman", {})[ov] = float(r)
                logger.info(f"  cross-backbone grid Spearman vs {ov}: {r:.3f}")

    report["elapsed_s"] = round(time.time() - t_start, 1)
    with open(out_rep, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"wrote {out_rep}")


# ---------------------------------------------------------------------------
# known-answer self-test (no real data, no kNN artifacts, CPU-only, seconds)
# ---------------------------------------------------------------------------
def selftest():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")

    print("s15 --selftest: zero-spread censoring + diagnostic validity")

    # --- the exact defect: sd == 0 -> +inf in `corrected`, NaN in `raw` -----
    r0 = np.random.default_rng(11)
    sd0 = np.concatenate([[0.0, 0.0, np.nan],
                          np.exp(r0.normal(np.log(800.0), 0.8, 997))])
    rho = np.exp(r0.normal(np.log(1e-4), 1.0, len(sd0)))
    with np.errstate(divide="ignore"):
        legacy = -(np.log(sd0) - (0.3 * np.log(rho) + 2.0))   # the pre-fix form
    check("reproduces the defect: unguarded log(0) gives +inf",
          np.isposinf(legacy[0]) and np.isposinf(legacy[1]))
    sd_c, cens = censor_standard_distance(sd0, 1.0)
    check("censoring flags exactly the zero-spread rows",
          cens.sum() == 2 and cens[0] and cens[1] and not cens[2])
    check("censored spread is the floor, others untouched",
          sd_c[0] == 1.0 and np.isnan(sd_c[2]) and sd_c[3] == sd0[3])
    corr, fitinfo = residualize(sd_c, rho)
    check("corrected field carries no infinity after censoring",
          not np.isinf(corr).any() and fitinfo["n_nonfinite_out"] == 1)
    sd_n, _ = censor_standard_distance(sd0, 0.0)
    check("floor 0 yields NaN instead of a value", np.isnan(sd_n[0]))
    corr_n, _ = residualize(sd_n, rho)
    check("NaN policy also produces no infinity",
          not np.isinf(corr_n).any() and np.isnan(corr_n[:3]).all())
    check("censored rows sit at the TOP of the field (must be flagged, not hidden)",
          int(np.nanargmax(corr)) in (0, 1))

    # --- residualize is defensive on its own ------------------------------
    big = np.concatenate([np.zeros(5), np.linspace(1, 1000, 200)])
    rbig = np.linspace(1e-5, 1e-3, len(big))
    cb, _ = residualize(big, rbig)
    check("residualize never emits ±inf even on raw zeros",
          not np.isinf(cb).any() and np.isnan(cb[:5]).all())

    # --- the diagnostic that read Infinity --------------------------------
    x = np.concatenate([np.random.default_rng(0).normal(size=200_000)])
    mad_clean, nbad, nfin = finite_mean_abs_dev(x)
    x_bad = x.copy()
    x_bad[:34] = np.inf                      # exactly the v2 contamination rate
    with np.errstate(invalid="ignore"):
        legacy_mad = np.nanmean(np.abs(x_bad - np.nanmean(x_bad)))
    check("nanmean is destroyed by 34 infinities in 200k rows",
          not np.isfinite(legacy_mad))
    mad_bad, nbad2, _ = finite_mean_abs_dev(x_bad)
    check("finite_mean_abs_dev survives and reports the exclusions",
          np.isfinite(mad_bad) and nbad2 == 34
          and abs(mad_bad - mad_clean) < 0.01, f"n_nonfinite={nbad2}")
    check("finite_mean_abs_dev on an all-inf array is NaN, not a number",
          not np.isfinite(finite_mean_abs_dev(np.full(10, np.inf))[0]))

    # --- negative control: p direction, null medians, effect, FDR ---------
    rng = np.random.default_rng(1)
    n = 4000
    ex = rng.uniform(0, 200_000, n)
    ey = rng.uniform(0, 100_000, n)
    out_k = np.zeros((6, 6))
    out_k[:, 0] = [10, 10, 10, 10, 10, 10]
    # the pool spans 200x100 km, so the chance standard distance at n=10 is
    # ~64 km: the last two rows are deliberately at/above it
    out_k[:, 1] = [1.0, 50.0, 500.0, 5_000.0, 64_500.0, 120_000.0]
    pv, nm, info = negative_control(out_k, ex, ey, pool_size=n, draws=999, seed=3)
    check("null median spread is finite and shared per n_used",
          np.isfinite(nm).all() and np.allclose(nm, nm[0]))
    check("tight neighborhoods get small p, scattered ones large p",
          pv[0] < 0.01 and pv[3] < 0.05 and pv[-1] > 0.9,
          f"p={np.round(pv, 4).tolist()} null_median={nm[0]:.0f} m")
    check("p never below its 1/(draws+1) floor",
          pv.min() >= info["p_floor"] - 1e-12)
    eff = np.log(nm) - np.log(out_k[:, 1])
    check("effect is positive when tighter than chance, negative when looser",
          eff[0] > 0 and eff[-1] < 0)

    import rigor
    q = rigor.benjamini_hochberg(pv)
    check("BH q >= p and an effect floor can veto a significant p",
          np.all(q >= pv - 1e-12)
          and not bool((q[0] <= 0.05) and (eff[0] >= 100.0)))

    print("s15 --selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true",
                    help="known-answer checks on synthetic data; touches no outputs")
    ap.add_argument("--dup-tol", type=float, default=0.05)
    ap.add_argument("--min-geo-m", type=float, default=50.0)   # LOC_GRID_M burst scale
    ap.add_argument("--m-density", type=int, default=32)
    ap.add_argument("--grid-m", type=float, default=1000.0)
    ap.add_argument("--eq-cell-m", type=float, default=500.0)
    ap.add_argument("--eq-cap", type=int, default=5)
    ap.add_argument("--null-pool", type=int, default=2_000_000)
    ap.add_argument("--null-draws", type=int, default=2000)
    ap.add_argument("--chunk", type=int, default=500_000)
    ap.add_argument("--sd-floor-m", type=float, default=1.0,
                    help="left-censor standard_distance at this many metres "
                         "(spread of exactly 0 = all retained neighbors at ONE "
                         "coordinate = below the estimator's resolution). 0 "
                         "disables the floor and yields NaN on those rows. "
                         "Either way the rows are flagged and counted — they are "
                         "NOT infinitely localizable.")
    ap.add_argument("--nc-alpha", type=float, default=0.05,
                    help="FDR level for the per-image negative control")
    ap.add_argument("--nc-effect-floor", type=float, default=0.693,
                    help="minimum log-ratio of the chance spread to the observed "
                         "spread for a per-image control to count (0.693 = the "
                         "neighborhood is at least 2x tighter than chance)")
    ap.add_argument("--out-suffix", default="",
                    help="write to SUFFIXED artifacts (e.g. '_fixed') instead of\n"
                         "the registered names — the house rule for a changed\n"
                         "analysis beside a registered one (s19x precedent)")
    ap.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    ap.add_argument("--force", action="store_true")
    _a = ap.parse_args()
    if _a.selftest:
        sys.exit(selftest())
    run(_a)
