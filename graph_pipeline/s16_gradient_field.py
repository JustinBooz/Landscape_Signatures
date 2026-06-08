"""
Step 16: Geographic Gradient / Perceptual-Edge Field  (WS2b — standalone)
==========================================================================
Local rate of change of manifold position per unit geographic distance,
estimated as the above-nugget slope of a local variogram (spec:
`s16_gradient_field_spec.md`). High corrected gradient = perceptual edge.

Spatially-blocked: embeddings are loaded tile-by-tile (tile + halo) so the
~20-60GB raw memmap is read ~once, sequentially per tile. CPU-only.

Run:
  LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
    conda run -n baukultur_vpr python s16_gradient_field.py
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

logger = config.setup_logging("s16_gradient_field")


def load_coords():
    import pyarrow.parquet as pq
    names = set(pq.ParquetFile(config.manifest_path()).schema_arrow.names)
    cols = [c for c in ("lv95_easting", "lv95_northing") if c in names]
    man = pd.read_parquet(config.manifest_path(), columns=cols)
    return (man["lv95_easting"].to_numpy(np.float64),
            man["lv95_northing"].to_numpy(np.float64))


def tile_ids(ex, ey, tile_m):
    tx = np.floor(ex / tile_m).astype(np.int64)
    ty = np.floor(ey / tile_m).astype(np.int64)
    return tx, ty


def run(args):
    tag = config.active_reduction_tag()
    out_pi = os.path.join(config.OUTPUT_DIR, "gradient_per_image.parquet")
    out_grid = os.path.join(config.OUTPUT_DIR, "gradient_field_grid.parquet")
    out_rep = os.path.join(config.OUTPUT_DIR, "gradient_report.json")
    if os.path.exists(out_pi) and not args.force:
        logger.info(f"[CHECKPOINT] {out_pi} exists — skip (--force to rebuild)")
        return
    marker = os.path.join(config.OUTPUT_DIR, "META_ALIGNMENT_REPAIRED.marker")
    if config.VARIANT != "synthetic" and not os.path.exists(marker):
        raise SystemExit(f"{marker} missing — run repair_meta_alignment.py first")

    t0 = time.time()
    logger.info(f"STEP 16: gradient field | variant={config.VARIANT} tag={tag} "
                f"tile={args.tile_m}m halo={args.h_max}m m_geo={args.m_geo} "
                f"h=[{args.h_min},{args.h_max}]m nugget<h{args.h_nug}m")

    ex, ey = load_coords()
    n = len(ex)
    emb = config.load_reduced(tag)            # raw native memmap (fl16/fl32)
    assert emb.shape[0] == n, f"memmap rows {emb.shape[0]} != manifest {n}"

    from scipy.spatial import cKDTree
    rng = np.random.default_rng(args.seed)

    g_raw = np.full(n, np.nan, np.float32)
    n_pairs = np.zeros(n, np.int32)
    nugget_used = np.full(n, np.nan, np.float32)
    p_high = np.full(n, np.nan, np.float32)
    density_r = np.full(n, np.nan, np.float32)

    tx, ty = tile_ids(ex, ey, args.tile_m)
    tiles = pd.DataFrame({"tx": tx, "ty": ty}).groupby(["tx", "ty"]).indices
    logger.info(f"{len(tiles)} tiles over {n:,} rows")

    # global nugget fallback from a coordinate-stratified sample of near-zero pairs
    def pair_dists(rows_a, rows_b, X):
        d = np.einsum("ij,ij->i", X[rows_a], X[rows_b])
        return np.sqrt(np.maximum(2.0 - 2.0 * d, 0.0))

    global_nugget = None
    tile_nuggets = []
    done = 0
    for ti, ((tix, tiy), core_idx) in enumerate(tiles.items()):
        core_idx = np.asarray(core_idx)
        # halo: all points within the tile bbox expanded by h_max
        x0, x1 = tix * args.tile_m - args.h_max, (tix + 1) * args.tile_m + args.h_max
        y0, y1 = tiy * args.tile_m - args.h_max, (tiy + 1) * args.tile_m + args.h_max
        halo_mask = (ex >= x0) & (ex < x1) & (ey >= y0) & (ey < y1)
        halo_idx = np.nonzero(halo_mask)[0]
        if len(core_idx) == 0 or len(halo_idx) < 3:
            continue
        # load embeddings for the halo (sorted rows -> ~sequential IO)
        order = np.argsort(halo_idx)
        hs = halo_idx[order]
        X = np.asarray(emb[hs], dtype=np.float32)
        pos_in_halo = {int(g): i for i, g in enumerate(hs)}
        pts = np.column_stack([ex[hs], ey[hs]])
        tree = cKDTree(pts)

        # geographic neighbors for core rows
        core_local = np.array([pos_in_halo[int(g)] for g in core_idx])
        kq = min(args.m_geo + args.m_density + 8, len(hs))
        dist, idx = tree.query(pts[core_local], k=kq, workers=-1)

        # density radius (m-th neighbor) for the core rows
        mcol = min(args.m_density, kq - 1)
        density_r[core_idx] = np.maximum(dist[:, mcol], 1.0)

        # tile nugget from near-zero pairs (h < h_nug), any pair in the tile
        nz_a, nz_b = [], []
        sub = rng.choice(len(core_local), size=min(len(core_local), 4000), replace=False)
        for ci in sub:
            for jj in range(1, kq):
                if dist[ci, jj] < args.h_nug:
                    nz_a.append(core_local[ci]); nz_b.append(idx[ci, jj])
        if len(nz_a) >= args.min_nugget_pairs:
            nug = float(np.median(pair_dists(np.array(nz_a), np.array(nz_b), X)))
        else:
            if global_nugget is None and len(nz_a) >= 8:
                global_nugget = float(np.median(pair_dists(np.array(nz_a),
                                                           np.array(nz_b), X)))
            nug = global_nugget if global_nugget is not None else np.nan
        tile_nuggets.append(nug)

        # per-image gradient + pool null
        # collect valid pairs per core row: h in [h_min, h_max], cap m_geo
        h = dist.copy()
        valid = (h >= args.h_min) & (h <= args.h_max)
        valid[:, 0] = False                       # self
        # embedding distances for the (row, j) valid pairs, computed row-block-wise
        d_pool = []                               # tile pool for the null
        for ci in range(len(core_local)):
            js = np.nonzero(valid[ci])[0][:args.m_geo]
            if len(js) < args.min_pairs or not np.isfinite(nug):
                continue
            de = pair_dists(np.full(len(js), core_local[ci]), idx[ci, js], X)
            hh = h[ci, js]
            gi = float(np.median(np.maximum(de - nug, 0.0) / hh))
            gidx = core_idx[ci]
            g_raw[gidx] = gi
            n_pairs[gidx] = len(js)
            nugget_used[gidx] = nug
            if len(d_pool) < 20000:
                d_pool.extend(de.tolist())
        # pool null: redraw each image's de from the tile pool
        if d_pool and args.null_draws > 0:
            pool = np.asarray(d_pool, np.float32)
            csel = rng.choice(len(core_local),
                              size=min(len(core_local), args.null_per_tile),
                              replace=False)
            for ci in csel:
                js = np.nonzero(valid[ci])[0][:args.m_geo]
                if len(js) < args.min_pairs or not np.isfinite(nug):
                    continue
                hh = h[ci, js]
                draws = pool[rng.integers(0, len(pool),
                                          size=(args.null_draws, len(js)))]
                gn = np.median(np.maximum(draws - nug, 0.0) / hh[None, :], axis=1)
                gidx = core_idx[ci]
                p_high[gidx] = float(((gn >= g_raw[gidx]).sum() + 1)
                                     / (args.null_draws + 1))
        done += len(core_idx)
        if (ti + 1) % 50 == 0:
            logger.info(f"  tile {ti+1}/{len(tiles)} — {done:,}/{n:,} rows "
                        f"({time.time()-t0:.0f}s)")
        del X, tree

    # density correction: residual of log g on log density (global fit)
    rho = args.m_density / (np.pi * density_r.astype(np.float64) ** 2)
    ok = np.isfinite(g_raw) & (g_raw > 0) & np.isfinite(rho) & (rho > 0)
    report = {"variant": config.VARIANT, "tag": tag, "tiles": int(len(tiles)),
              "n_estimated": int(np.isfinite(g_raw).sum()),
              "nugget_global": global_nugget,
              "nugget_tile_median": float(np.nanmedian(np.asarray(tile_nuggets, float))),
              "params": vars(args)}
    if ok.sum() > 100:
        slope, intercept = np.polyfit(np.log(rho[ok]), np.log(g_raw[ok]), 1)
        pred = slope * np.log(np.where(rho > 0, rho, np.nan)) + intercept
        g_corr = (np.log(np.where(g_raw > 0, g_raw, np.nan)) - pred).astype(np.float32)
        report["density_fit"] = {"slope": float(slope), "intercept": float(intercept),
                                 "n_fit": int(ok.sum())}
    else:
        g_corr = np.full(n, np.nan, np.float32)
        report["density_fit"] = {"n_fit": int(ok.sum())}

    df = pd.DataFrame({"global_index": np.arange(n, dtype=np.int64),
                       "gradient_raw": g_raw, "gradient_corrected": g_corr,
                       "n_pairs": n_pairs, "nugget_used": nugget_used,
                       "local_density": rho.astype(np.float32),
                       "null_p_high": p_high})
    df.to_parquet(out_pi + ".tmp", index=False)
    os.rename(out_pi + ".tmp", out_pi)
    logger.info(f"wrote {out_pi}")

    # grid + edges
    g = args.grid_m
    cellx = np.floor(ex / g).astype(np.int64)
    celly = np.floor(ey / g).astype(np.int64)
    gd = pd.DataFrame({"cell_x": cellx, "cell_y": celly, "g": g_corr})
    grid = (gd.groupby(["cell_x", "cell_y"], observed=True)
            .agg(gradient_corrected=("g", "mean"),
                 gradient_p90=("g", lambda x: x.quantile(0.9)),
                 n=("g", "size")).reset_index())
    thr = grid["gradient_corrected"].quantile(1 - args.edge_pct / 100.0)
    grid["is_edge"] = grid["gradient_corrected"] >= thr
    grid["e_center"] = (grid.cell_x + 0.5) * g
    grid["n_center"] = (grid.cell_y + 0.5) * g
    grid.to_parquet(out_grid + ".tmp", index=False)
    os.rename(out_grid + ".tmp", out_grid)
    report["edge_threshold"] = float(thr)
    report["n_edge_cells"] = int(grid.is_edge.sum())
    logger.info(f"wrote {out_grid} ({len(grid):,} cells; {int(grid.is_edge.sum())} edge cells)")

    fin = np.isfinite(p_high)
    report["null_summary"] = {"median_p_high": float(np.nanmedian(p_high)),
                              "frac_p_lt_05": float((p_high[fin] < 0.05).mean())
                              if fin.any() else None}

    # opportunistic cross-backbone grid Spearman (geographic cells — no row map)
    from scipy import stats as sps
    for ov, od in config.all_variant_output_dirs().items():
        if od == config.OUTPUT_DIR:
            continue
        og = os.path.join(od, "gradient_field_grid.parquet")
        if os.path.exists(og):
            other = pd.read_parquet(og)
            mrg = grid.merge(other, on=["cell_x", "cell_y"], suffixes=("", "_o"))
            if len(mrg) > 100:
                r = sps.spearmanr(mrg.gradient_corrected,
                                  mrg.gradient_corrected_o,
                                  nan_policy="omit").statistic
                report.setdefault("cross_backbone_grid_spearman", {})[ov] = float(r)
                logger.info(f"  cross-backbone grid Spearman vs {ov}: {r:.3f}")

    report["elapsed_s"] = round(time.time() - t0, 1)
    with open(out_rep, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"wrote {out_rep} ({report['elapsed_s']}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile-m", type=float, default=8000.0)
    ap.add_argument("--h-min", type=float, default=30.0)
    ap.add_argument("--h-max", type=float, default=2000.0)
    ap.add_argument("--h-nug", type=float, default=15.0)
    ap.add_argument("--m-geo", type=int, default=24)
    ap.add_argument("--m-density", type=int, default=32)
    ap.add_argument("--min-pairs", type=int, default=6)
    ap.add_argument("--min-nugget-pairs", type=int, default=50)
    ap.add_argument("--null-draws", type=int, default=200)
    ap.add_argument("--null-per-tile", type=int, default=2000)
    ap.add_argument("--grid-m", type=float, default=1000.0)
    ap.add_argument("--edge-pct", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    ap.add_argument("--force", action="store_true")
    run(ap.parse_args())
