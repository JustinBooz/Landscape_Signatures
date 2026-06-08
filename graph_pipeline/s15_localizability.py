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
    refuses to run without META_ALIGNMENT_REPAIRED.marker on real variants),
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

logger = config.setup_logging("s15_localizability")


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
    return [k for k in (50, 100, 200)
            if os.path.exists(config.knn_neighbors_path_tag(tag, k))
            and os.path.exists(config.knn_distances_path_tag(tag, k))]


def load_manifest():
    import pyarrow.parquet as pq
    names = set(pq.ParquetFile(config.manifest_path()).schema_arrow.names)
    cols = [c for c in ("global_index", "lv95_easting", "lv95_northing", "pano_id")
            if c in names]
    man = pd.read_parquet(config.manifest_path(), columns=cols)
    ex = man["lv95_easting"].to_numpy(np.float64)
    ey = man["lv95_northing"].to_numpy(np.float64)
    if "pano_id" in man.columns:
        s = man["pano_id"].astype("string")
        # "", "None", "nan" are NON-pano placeholders (the enrichment stored
        # str(meta.get('pano_id','')) -> "" for sequence sources) — treat as null,
        # else every sequence frame would mask every neighbor as "same pano".
        null = s.isna() | s.isin(["", "None", "nan", "<NA>"])
        codes = pd.factorize(s.fillna("__NA__"))[0]
        pano = np.where(null.to_numpy(), -1, codes).astype(np.int64)
    else:
        pano = np.full(len(man), -1, np.int64)
    return ex, ey, pano


def compute_k_pass(tag, k, ex, ey, pano, dup_tol, min_geo, chunk):
    spread_stats = _kernels()
    nbrs = np.load(config.knn_neighbors_path_tag(tag, k), mmap_mode="r")
    dists = np.load(config.knn_distances_path_tag(tag, k), mmap_mode="r")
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


def residualize(std_dist, rho):
    """3a: corrected = -(log std_dist - fit(log rho)). Returns corrected, fit info."""
    ok = np.isfinite(std_dist) & (std_dist > 0) & np.isfinite(rho) & (rho > 0)
    if ok.sum() < 100:
        logger.warning(f"residualize: only {int(ok.sum())} usable rows — masks too "
                       f"aggressive (check dup_tol/min_geo/pano)? returning NaN field")
        return np.full(len(std_dist), np.nan), {"slope": None, "n_fit": int(ok.sum())}
    x = np.log(rho[ok])
    y = np.log(std_dist[ok])
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * np.log(np.where(rho > 0, rho, np.nan)) + intercept
    resid = np.log(std_dist) - pred
    corrected = -resid
    r2 = 1.0 - np.nanvar(y - (slope * x + intercept)) / np.nanvar(y)
    return corrected, {"slope": float(slope), "intercept": float(intercept),
                       "r2": float(r2), "n_fit": int(ok.sum())}


def negative_control(out_k, ex, ey, pool_size, draws, seed):
    """Per-image empirical p via the per-n_used permutation null (see header).

    Pure numpy: for each distinct n_used, draw `draws` random coordinate sets of
    that size from the pool and compute their standard distance — exactly the
    coordinate-permutation null, built once per size instead of per image."""
    rng = np.random.default_rng(seed)
    pool_idx = rng.choice(len(ex), size=min(pool_size, len(ex)), replace=False)
    px = ex[pool_idx]
    py = ey[pool_idx]
    n_used = out_k[:, 0].astype(np.int64)
    obs = out_k[:, 1]
    pvals = np.full(len(n_used), np.nan)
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
    return pvals, {"null_sizes": int(len(sizes)), "draws": int(draws),
                   "pool": int(len(px))}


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
    out_pi = os.path.join(config.OUTPUT_DIR, "localizability_per_image.parquet")
    out_grid = os.path.join(config.OUTPUT_DIR, "localizability_grid.parquet")
    out_struct = os.path.join(config.OUTPUT_DIR, "localizability_by_structure.parquet")
    out_rep = os.path.join(config.OUTPUT_DIR, "localizability_report.json")
    if os.path.exists(out_pi) and not args.force:
        logger.info(f"[CHECKPOINT] {out_pi} exists — skip (--force to rebuild)")
        return

    # data-integrity gate: pano-mask + sidecars are only valid post-repair
    marker = os.path.join(config.OUTPUT_DIR, "META_ALIGNMENT_REPAIRED.marker")
    if config.VARIANT != "synthetic" and not os.path.exists(marker):
        raise SystemExit(f"{marker} missing — run repair_meta_alignment.py first "
                         f"(pre-repair pano_id/nuisance are invalid)")

    t_start = time.time()
    ks = available_ks(tag)
    if not ks:
        raise SystemExit(f"no s04 kNN artifacts for tag {tag}")
    logger.info(f"STEP 15: localizability | variant={config.VARIANT} tag={tag} "
                f"k={ks} dup_tol={args.dup_tol} min_geo={args.min_geo_m}m")

    ex, ey, pano = load_manifest()
    report = {"variant": config.VARIANT, "tag": tag, "ks": ks,
              "dup_tol": args.dup_tol, "min_geo_m": args.min_geo_m,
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
    for k in ks:
        o = per_k[k]
        df[f"n_neighbors_used_k{k}"] = o[:, 0].astype(np.int32)
        df[f"standard_distance_k{k}"] = o[:, 1]
        df[f"median_pairwise_k{k}"] = o[:, 2]
        df[f"radius_p90_k{k}"] = o[:, 3]
        df[f"localizability_raw_k{k}"] = -np.log(np.where(o[:, 1] > 0, o[:, 1], np.nan))
        corrected, fit = residualize(o[:, 1], rho)
        df[f"localizability_corrected_k{k}"] = corrected
        report[f"density_fit_k{k}"] = fit
        log_sd[k] = np.log(np.where(o[:, 1] > 0, o[:, 1], np.nan))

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
    pvals, ncinfo = negative_control(per_k[k0], ex, ey,
                                     args.null_pool, args.null_draws, args.seed)
    df["negative_control_pvalue"] = pvals
    report["negative_control"] = ncinfo
    fin = np.isfinite(pvals)
    report["negative_control_summary"] = {
        "median_p": float(np.nanmedian(pvals)),
        "frac_p_lt_05": float((pvals[fin] < 0.05).mean()) if fin.any() else None}

    # explicit full-permutation residual-collapse demo (3 perms, subsample):
    # recompute the REAL kernel on permuted coordinates for a 200k subsample —
    # corrected localizability must collapse toward 0 under permutation.
    rng = np.random.default_rng(args.seed)
    sub = np.sort(rng.choice(len(ex), size=min(200_000, len(ex)), replace=False))
    spread_stats = _kernels()
    nbrs0 = np.load(config.knn_neighbors_path_tag(tag, k0), mmap_mode="r")
    dst0 = np.load(config.knn_distances_path_tag(tag, k0), mmap_mode="r")
    nb_sub = np.ascontiguousarray(nbrs0[sub]).astype(np.int64)
    dd_sub = np.ascontiguousarray(dst0[sub]).astype(np.float64)
    collapse = []
    for p in range(3):
        perm = rng.permutation(len(ex))
        exp, eyp, panop = ex[perm], ey[perm], pano[perm]
        op = np.empty((len(sub), 6), np.float64)
        spread_stats(nb_sub, dd_sub, exp, eyp, panop,
                     args.dup_tol, args.min_geo_m, op)
        corr_perm, _ = residualize(op[:, 1], rho[perm][sub])
        collapse.append(float(np.nanmean(np.abs(corr_perm
                                                - np.nanmean(corr_perm)))))
    real = df[f"localizability_corrected_k{k0}"].to_numpy()[sub]
    report["permutation_residual_collapse"] = {
        "perm_mean_abs_dev": collapse,
        "real_mean_abs_dev": float(np.nanmean(np.abs(real - np.nanmean(real)))),
        "note": "permuted corrected-field dispersion should be far below the real one"}

    # 3b density-equalized cross-check on the primary k
    logger.info("3b density-equalized resampling cross-check…")
    sd_bal, keep = equalized_check(per_k[k0], ex, ey,
                                   config.knn_neighbors_path_tag(tag, k0),
                                   config.knn_distances_path_tag(tag, k0),
                                   pano, args.dup_tol, args.min_geo_m,
                                   args.eq_cell_m, args.eq_cap, args.seed, args.chunk)
    from scipy import stats as sps
    m = keep & np.isfinite(sd_bal) & np.isfinite(df[f"localizability_corrected_k{k0}"])
    if m.sum() > 1000:
        rho_s = sps.spearmanr(-np.log(sd_bal[m]),
                              df.loc[m, f"localizability_corrected_k{k0}"]).statistic
        report["equalized_vs_corrected_spearman"] = float(rho_s)
        logger.info(f"  3a-vs-3b Spearman = {rho_s:.3f}")

    df.to_parquet(out_pi + ".tmp", index=False)
    os.rename(out_pi + ".tmp", out_pi)
    logger.info(f"wrote {out_pi}")

    # grid raster
    g = args.grid_m
    cellx = np.floor(ex / g).astype(np.int64)
    celly = np.floor(ey / g).astype(np.int64)
    gd = pd.DataFrame({"cell_x": cellx, "cell_y": celly,
                       "loc": df[f"localizability_corrected_k{k0}"]})
    grid = (gd.groupby(["cell_x", "cell_y"], observed=True)
            .agg(localizability_corrected=("loc", "mean"), n=("loc", "size"))
            .reset_index())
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
        og = os.path.join(od, "localizability_grid.parquet")
        if os.path.exists(og):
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dup-tol", type=float, default=0.05)
    ap.add_argument("--min-geo-m", type=float, default=50.0)   # LOC_GRID_M burst scale
    ap.add_argument("--m-density", type=int, default=32)
    ap.add_argument("--grid-m", type=float, default=1000.0)
    ap.add_argument("--eq-cell-m", type=float, default=500.0)
    ap.add_argument("--eq-cap", type=int, default=5)
    ap.add_argument("--null-pool", type=int, default=2_000_000)
    ap.add_argument("--null-draws", type=int, default=2000)
    ap.add_argument("--chunk", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    ap.add_argument("--force", action="store_true")
    run(ap.parse_args())
