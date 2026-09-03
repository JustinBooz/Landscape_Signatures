"""
Step 16: Geographic Gradient / Perceptual-Edge Field  (WS2b — standalone)
==========================================================================
Local rate of change of manifold position per unit geographic distance,
estimated as the above-nugget slope of a local variogram (spec:
`s16_gradient_field_spec.md`). High corrected gradient = fast appearance change.

Spatially-blocked: embeddings are loaded tile-by-tile (tile + halo) so the
~20-60GB raw memmap is read ~once, sequentially per tile. CPU-only.

TWO CELL FLAGS ARE WRITTEN AND THEY ANSWER DIFFERENT QUESTIONS (A5 / L6 fix,
2026-08-10) — see `edge_criteria` in the report and the loud log block:

  `gradient_quantile_flag`  (was `is_edge`, renamed — SAME numbers, honest name)
      top `--edge-pct`% of cells by construction. It flags that fraction of
      cells whatever the data look like, so it is a RANKING, never a test.

  `gradient_excess_significant`
      the cell's rate of change exceeds its own local background by more than
      sampling noise: balanced-pool permutation null (per cell, matched n,
      matched block composition, zero geographic lag) -> one-sided empirical p
      -> BH-FDR across cells -> plus a registered effect floor in log units.
      Zero surviving cells is a legitimate outcome. Sampling unit is the SCENE
      (exact-LV95-coordinate group, the registered primary estimand) by default,
      so a cell is not decided by whichever road was photographed most.

NEITHER is a measured BOUNDARY (an oriented contrast carrying a normal
direction). That criterion is owed by the region lane (s21_region_discovery /
B13); until it lands, do not quote these cells as "measured perceptual
boundaries". The significance flag also does NOT discriminate a break from a
smooth ramp — it is the region lane's N1 family; the ramp discriminator is that
lane's N2 variogram-matched smooth-field simulation.

Run:
  LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
    conda run -n baukultur_vpr python s16_gradient_field.py
  python s16_gradient_field.py --selftest      # known-answer, no real data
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


# ---------------------------------------------------------------------------
# Significance-based edge determination  (A5 / L6)
# ---------------------------------------------------------------------------
class Reservoir:
    """Uniform fixed-size sample of a stream of arrays (batched Algorithm R).

    The tile null pool is otherwise the PREFIX of the tile's pair distances (the
    first ~20k), i.e. whichever rows the manifest happens to order first — in v2
    the manifest is shard-major, so that prefix can be one source/capture. This
    keeps the same budget but samples the whole tile.
    """

    def __init__(self, cap, rng):
        self.cap = int(cap)
        self.rng = rng
        self.buf = np.empty(self.cap, np.float64)
        self.seen = 0
        self.filled = 0

    def push(self, arr):
        arr = np.asarray(arr, np.float64).ravel()
        if arr.size == 0:
            return
        if self.filled < self.cap:
            take = min(self.cap - self.filled, arr.size)
            self.buf[self.filled:self.filled + take] = arr[:take]
            self.filled += take
            self.seen += take
            arr = arr[take:]
            if arr.size == 0:
                return
        j = self.seen + np.arange(arr.size, dtype=np.float64)   # 0-based index
        keep = self.rng.random(arr.size) < (self.cap / (j + 1.0))
        if keep.any():
            pos = self.rng.integers(0, self.cap, int(keep.sum()))
            self.buf[pos] = arr[keep]
        self.seen += arr.size

    def values(self):
        return self.buf[:self.filled]


def scene_ids(ex, ey):
    """Exact-LV95-coordinate groups = SCENES (the registered primary estimand).

    Returns (scene_id per row, n_scenes). Pure lexsort, no dense structures.
    """
    ex = np.asarray(ex, np.float64)
    ey = np.asarray(ey, np.float64)
    n = ex.size
    if n == 0:
        return np.zeros(0, np.int64), 0
    order = np.lexsort((ey, ex))
    xs, ys = ex[order], ey[order]
    new = np.empty(n, bool)
    new[0] = True
    new[1:] = (xs[1:] != xs[:-1]) | (ys[1:] != ys[:-1])
    sid_sorted = np.cumsum(new) - 1
    sid = np.empty(n, np.int64)
    sid[order] = sid_sorted
    return sid, int(sid_sorted[-1]) + 1


def aggregate_units(values, ex, ey, unit):
    """Collapse rows with a finite `values` entry to sampling units.

    unit='scene' -> one unit per exact-LV95-coordinate group, value = the mean
    over that scene's finite frames (so a 400-frame capture counts once, which
    is the capture-density compensation D3 asks for).
    unit='frame' -> one unit per finite row (the legacy, frame-weighted view).

    Returns (unit_value, unit_ex, unit_ey, unit_n_frames).
    """
    values = np.asarray(values, np.float64)
    fin = np.isfinite(values)
    if unit == "frame":
        return values[fin], ex[fin], ey[fin], np.ones(int(fin.sum()), np.int64)
    if unit != "scene":
        raise ValueError(f"unit must be 'scene' or 'frame', got {unit!r}")
    sid, n_sc = scene_ids(ex, ey)
    if n_sc == 0:
        return (np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, np.int64))
    cnt = np.bincount(sid[fin], minlength=n_sc)
    tot = np.bincount(sid[fin], weights=values[fin], minlength=n_sc)
    keep = cnt > 0
    # a scene's coordinates are identical across its frames by construction
    first = np.zeros(n_sc, np.int64)
    first[sid[::-1]] = np.arange(len(sid) - 1, -1, -1)
    return (tot[keep] / cnt[keep], ex[first[keep]], ey[first[keep]],
            cnt[keep].astype(np.int64))


def balanced_pool_null(vals, cell_idx, block_idx, n_cells, rounds, rng,
                       keep_null=False):
    """Per-cell empirical p for "this cell's mean exceeds its local background".

    THE NULL (same family as the region lane's per-site balanced split null):
    each cell's n_c unit values are replaced by n_c i.i.d. draws from the pool of
    unit values in the cell's OWN BLOCK — matched n, matched local composition,
    zero geographic lag. Cell size and the local level are therefore held fixed
    and only the within-block geographic arrangement is destroyed, so a cell can
    only fire by being genuinely elevated relative to its surroundings, never by
    being big or by sitting in a globally busy part of the country.

    Requires every unit of a cell to live in one block (keep block_m an integer
    multiple of grid_m); violations raise instead of being averaged away.

    Returns dict of per-cell arrays: obs_mean, cell_n, pool_mean, pool_n, p.
    """
    vals = np.asarray(vals, np.float64)
    cell_idx = np.asarray(cell_idx, np.int64)
    block_idx = np.asarray(block_idx, np.int64)
    n = vals.size
    cell_n = np.bincount(cell_idx, minlength=n_cells).astype(np.int64)
    cell_sum = np.bincount(cell_idx, weights=vals, minlength=n_cells)
    with np.errstate(invalid="ignore", divide="ignore"):
        obs_mean = np.where(cell_n > 0, cell_sum / np.maximum(cell_n, 1), np.nan)

    # block pools: units sorted by block -> contiguous runs, O(n) draws per round
    bo = np.argsort(block_idx, kind="stable")
    vals_b = vals[bo]
    ubl, starts, counts = np.unique(block_idx[bo], return_index=True,
                                    return_counts=True)
    code = np.searchsorted(ubl, block_idx)
    ustart = starts[code].astype(np.int64)
    usize = counts[code].astype(np.int64)

    # per-cell block (and the loud check that a cell is not split across blocks)
    cell_block = np.full(n_cells, -1, np.int64)
    cell_block[cell_idx] = code
    code_sum = np.bincount(cell_idx, weights=code.astype(np.float64),
                           minlength=n_cells)
    bad = (cell_n > 0) & (np.abs(code_sum - cell_block * cell_n) > 1e-6)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} cells straddle a block boundary — "
                         f"block_m must be an integer multiple of grid_m")
    blk_sum = np.bincount(code, weights=vals, minlength=len(ubl))
    pool_mean = np.where(cell_n > 0, blk_sum[cell_block] / counts[cell_block],
                         np.nan)
    pool_n = np.where(cell_n > 0, counts[cell_block], 0).astype(np.int64)

    rounds = int(rounds)
    ge = np.zeros(n_cells, np.int64)
    null_mat = np.empty((n_cells, rounds), np.float32) if keep_null else None
    for r in range(rounds):
        pos = ustart + (rng.random(n) * usize).astype(np.int64)
        s = np.bincount(cell_idx, weights=vals_b[pos], minlength=n_cells)
        with np.errstate(invalid="ignore"):
            nm = s / np.maximum(cell_n, 1)
        ge += (nm >= obs_mean)
        if null_mat is not None:
            null_mat[:, r] = nm
    p = (ge + 1.0) / (float(rounds) + 1.0)
    out = {"obs_mean": obs_mean, "cell_n": cell_n, "pool_mean": pool_mean,
           "pool_n": pool_n, "p": p, "n_at_floor": int((ge == 0).sum())}
    if null_mat is not None:
        out["null_mat"] = null_mat
        out["at_floor"] = (ge == 0)
    return out


def by_from_bh(q_bh, m):
    """Benjamini-Yekutieli q from BH q: valid under ARBITRARY dependence.

    Grid cells are spatially autocorrelated, so BH's independence/PRDS premise
    is not met; the BY column is the dependence-valid bound reported beside it.
    """
    if m <= 0:
        return np.asarray(q_bh, np.float64)
    harmonic = float(np.log(m) + np.euler_gamma + 1.0 / (2.0 * m))
    return np.clip(np.asarray(q_bh, np.float64) * harmonic, 0.0, 1.0)


def significance_edges(g_corr, ex, ey, grid_m, args, seed):
    """Balanced-pool significance for every grid cell -> per-cell DataFrame.

    Conservative over TWO staggered block lattices (offset 0 and half a block):
    p = max, excess = min. A block lattice has edges; a cell that only fires
    because it sits at one is not an edge.
    """
    import rigor  # local import: keeps the module importable without scipy deps

    unit = args.sig_unit
    uv, uex, uey, unf = aggregate_units(g_corr, ex, ey, unit)
    n_units = len(uv)
    if n_units == 0:
        return None, {"skipped": "no finite gradient values"}
    block_m = float(np.round(args.sig_block_m / grid_m) * grid_m)
    if block_m <= grid_m:
        raise ValueError("--sig-block-m must be larger than the grid pitch")

    cx = np.floor(uex / grid_m).astype(np.int64)
    cy = np.floor(uey / grid_m).astype(np.int64)
    ckey = np.stack([cx, cy], 1)
    cells, cell_idx = np.unique(ckey, axis=0, return_inverse=True)
    cell_idx = np.asarray(cell_idx, np.int64).ravel()
    n_cells = len(cells)

    # a cell must sit wholly inside a block on BOTH lattices
    if abs(block_m / 2.0 / grid_m - round(block_m / 2.0 / grid_m)) > 1e-9:
        raise ValueError("--sig-block-m/2 must also be a multiple of --grid-m "
                         "(the staggered lattice would split cells)")
    half = block_m / 2.0
    eligible_hint = None
    per_offset = []
    n_gpd = 0
    for oi, off in enumerate((0.0, half)):
        bx = np.floor((uex + off) / block_m).astype(np.int64)
        by = np.floor((uey + off) / block_m).astype(np.int64)
        bkey = np.unique(np.stack([bx, by], 1), axis=0, return_inverse=True)[1]
        res = balanced_pool_null(uv, cell_idx, np.asarray(bkey, np.int64).ravel(),
                                 n_cells, args.sig_rounds,
                                 np.random.default_rng(seed + 7919 * oi),
                                 keep_null=True)
        # p-floor escalation: a cell that beats EVERY draw reports 1/(R+1), and
        # BH over ~40k cells cannot reject a floor p unless ~R^-1*m/alpha cells
        # fire at once. Fit the GPD tail of that cell's OWN null instead (the
        # house pattern) so a small, genuine transition set is not structurally
        # invisible. Every escalated cell is counted in the report.
        if eligible_hint is None:
            eligible_hint = res["cell_n"] >= args.sig_min_units
        floor_cells = np.nonzero(res["at_floor"] & eligible_hint
                                 & np.isfinite(res["obs_mean"]))[0]
        n_exceed = int(max(20, min(250, args.sig_rounds // 4)))
        p_floor = 1.0 / (args.sig_rounds + 1.0)
        for ci in floor_cells:
            res["p"][ci] = rigor.gpd_tail_pvalue(res["null_mat"][ci],
                                                 float(res["obs_mean"][ci]),
                                                 tail="right", n_exceed=n_exceed)
        n_gpd += int((res["p"][floor_cells] < p_floor).sum()) if len(floor_cells) else 0
        res.pop("null_mat", None)
        per_offset.append(res)
        logger.info(f"  significance lattice offset {off:.0f} m: "
                    f"{n_cells:,} cells, {args.sig_rounds} rounds, "
                    f"{len(floor_cells):,} cells escalated to the GPD tail")

    obs = per_offset[0]["obs_mean"]
    cell_n = per_offset[0]["cell_n"]
    p = np.maximum(per_offset[0]["p"], per_offset[1]["p"])
    excess = np.minimum(per_offset[0]["obs_mean"] - per_offset[0]["pool_mean"],
                        per_offset[1]["obs_mean"] - per_offset[1]["pool_mean"])
    pool_n = np.minimum(per_offset[0]["pool_n"], per_offset[1]["pool_n"])

    tested = (cell_n >= args.sig_min_units) & (pool_n >= args.sig_min_pool) \
        & np.isfinite(obs) & np.isfinite(excess)
    reason = np.where(cell_n < args.sig_min_units, "min_units",
                      np.where(pool_n < args.sig_min_pool, "min_pool", ""))
    reason = np.where(tested, "", reason)

    q_bh = np.full(n_cells, np.nan)
    q_by = np.full(n_cells, np.nan)
    if tested.any():
        q_bh[tested] = rigor.benjamini_hochberg(p[tested])
        q_by[tested] = by_from_bh(q_bh[tested], int(tested.sum()))
    # NaN q / NaN excess must NEVER pass a threshold silently
    qb = np.where(np.isfinite(q_bh), q_bh, 1.0)
    qy = np.where(np.isfinite(q_by), q_by, 1.0)
    ef = np.where(np.isfinite(excess), excess, -np.inf)
    sig = tested & (qb <= args.sig_alpha) & (ef >= args.sig_effect_floor)
    sig_by = tested & (qy <= args.sig_alpha) & (ef >= args.sig_effect_floor)

    df = pd.DataFrame({
        "cell_x": cells[:, 0], "cell_y": cells[:, 1],
        "sig_n_units": cell_n.astype(np.int32),
        "sig_pool_n": pool_n.astype(np.int32),
        "sig_unit_mean": obs.astype(np.float32),
        "gradient_local_excess": excess.astype(np.float32),
        "gradient_excess_p": p.astype(np.float32),
        "gradient_excess_q_bh": q_bh.astype(np.float32),
        "gradient_excess_q_by": q_by.astype(np.float32),
        "gradient_excess_significant": sig,
        "sig_skip_reason": reason,
    })
    ctr = np.column_stack([(cells[tested, 0] + 0.5) * grid_m,
                           (cells[tested, 1] + 0.5) * grid_m]) \
        if tested.any() else np.zeros((0, 2))
    info = {
        "criterion": "balanced-pool permutation null + BH-FDR + effect floor",
        "unit": unit, "n_units": int(n_units),
        "unit_frames_median": float(np.median(unf)) if n_units else None,
        "grid_m": float(grid_m), "block_m": block_m,
        "block_lattice_offsets_m": [0.0, half],
        "combine_over_offsets": "p=max, excess=min (conservative)",
        "rounds": int(args.sig_rounds),
        "p_floor_empirical": float(1.0 / (args.sig_rounds + 1.0)),
        "n_gpd_escalated": int(n_gpd),
        "bh_floor_detection_limit_cells": int(np.ceil(
            (1.0 / (args.sig_rounds + 1.0)) * max(int(tested.sum()), 1)
            / max(args.sig_alpha, 1e-12))),
        "bh_floor_detection_limit_note": (
            "without the GPD escalation, BH over m tested cells cannot reject "
            "ANY cell whose empirical p sits at the 1/(R+1) floor unless at "
            "least this many cells fire together — quote it as the instrument's "
            "sparse-signal detection limit"),
        "alpha": float(args.sig_alpha),
        "effect_floor_log_units": float(args.sig_effect_floor),
        "min_units": int(args.sig_min_units), "min_pool": int(args.sig_min_pool),
        "n_cells": int(n_cells), "n_tested": int(tested.sum()),
        "n_skipped_min_units": int((reason == "min_units").sum()),
        "n_skipped_min_pool": int((reason == "min_pool").sum()),
        "n_significant_bh": int(sig.sum()),
        "n_significant_by": int(sig_by.sum()),
        "exceedance_fraction": float(sig.sum() / max(int(tested.sum()), 1)),
        "n_eff_blocks_25km": int(rigor.neff_blocks(ctr, 25_000.0)) if len(ctr) else 0,
        "null_family": ("N1-family (per-site balanced split, s21_region_discovery): "
                        "same n, same local population, zero geographic lag"),
        "what_it_cannot_do": ("like N1 alone, this answers 'is this cell above "
                             "its local background beyond sampling noise', NOT "
                             "'is this a BREAK rather than a smooth ramp' — a "
                             "ramp fires wherever it peaks. The ramp "
                             "discriminator is the region lane's N2 "
                             "variogram-matched smooth-field simulation; do not "
                             "read these cells as breaks"),
        "n_eff_note": ("p-values over grid cells are spatially dependent: BH "
                       "assumes independence/PRDS, the BY column is the "
                       "dependence-valid bound, and n_eff_blocks_25km is the "
                       "count of independent 25 km blocks the tested cells "
                       "actually occupy — quote it beside any cell count"),
    }
    return df, info


def run(args):
    tag = config.active_reduction_tag()
    sfx = args.out_suffix or ""
    if sfx:
        logger.warning(f"writing to SUFFIXED artifacts '{sfx}' — the registered "
                       f"gradient_* artifacts are left untouched")
    out_pi = os.path.join(config.OUTPUT_DIR, f"gradient_per_image{sfx}.parquet")
    out_grid = os.path.join(config.OUTPUT_DIR, f"gradient_field_grid{sfx}.parquet")
    out_rep = os.path.join(config.OUTPUT_DIR, f"gradient_report{sfx}.json")
    if os.path.exists(out_pi) and not args.force:
        logger.info(f"[CHECKPOINT] {out_pi} exists — skip (--force to rebuild)")
        return
    # generation-scoped data-integrity gate (B19)
    interp_common.alignment_marker_gate()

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
        # tile pool for the null: prefix (registered default) or reservoir
        d_pool = [] if args.null_pool_mode == "prefix" \
            else Reservoir(args.null_pool_cap, rng)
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
            if args.null_pool_mode == "prefix":
                if len(d_pool) < args.null_pool_cap:
                    d_pool.extend(de.tolist())
            else:
                d_pool.push(de)
        # pool null: redraw each image's de from the tile pool
        pool_vals = np.asarray(d_pool, np.float32) \
            if args.null_pool_mode == "prefix" \
            else d_pool.values().astype(np.float32)
        if len(pool_vals) and args.null_draws > 0:
            pool = pool_vals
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
    # --- flag 1: the top-percentile RANKING (registered numbers, honest name) --
    thr = grid["gradient_corrected"].quantile(1 - args.edge_pct / 100.0)
    grid["gradient_quantile_flag"] = grid["gradient_corrected"] >= thr
    grid["e_center"] = (grid.cell_x + 0.5) * g
    grid["n_center"] = (grid.cell_y + 0.5) * g
    n_quant = int(grid.gradient_quantile_flag.sum())

    # --- flag 2: the significance-based determination (A5 / L6) ---------------
    sig_info = {"enabled": bool(not args.no_significance)}
    if not args.no_significance:
        logger.info(f"significance edges: unit={args.sig_unit} "
                    f"block={args.sig_block_m}m rounds={args.sig_rounds}…")
        t_sig = time.time()
        sdf, sig_info_run = significance_edges(g_corr, ex, ey, g, args,
                                               args.seed + 1000)
        sig_info.update(sig_info_run)
        if sdf is not None:
            before = len(grid)
            grid = grid.merge(sdf, on=["cell_x", "cell_y"], how="left")
            assert len(grid) == before, "significance merge changed the cell count"
            grid["gradient_excess_significant"] = \
                grid["gradient_excess_significant"].fillna(False).astype(bool)
            grid["sig_skip_reason"] = grid["sig_skip_reason"].fillna("no_units")
            sig_info["cells_without_units"] = \
                int((grid.sig_skip_reason == "no_units").sum())
        sig_info["elapsed_s"] = round(time.time() - t_sig, 1)
    else:
        logger.warning("significance edge determination DISABLED "
                       "(--no-significance): only the quantile RANKING is written")

    grid.to_parquet(out_grid + ".tmp", index=False)
    os.rename(out_grid + ".tmp", out_grid)
    report["edge_threshold"] = float(thr)
    report["n_edge_cells"] = n_quant          # legacy key = the QUANTILE flag
    report["edge_criteria"] = {
        "gradient_quantile_flag": {
            "column": "gradient_quantile_flag (was `is_edge` — renamed 2026-08-10)",
            "edge_pct": float(args.edge_pct), "threshold": float(thr),
            "n_flagged": n_quant,
            "nature": ("top-X% of cells BY CONSTRUCTION — a ranking, not a test; "
                       "it flags this fraction whatever the data look like, and "
                       "it applies no minimum support (a 1-frame cell can rank "
                       "in the top decile)"),
        },
        "gradient_excess_significant": sig_info,
        "neither_is_a_boundary": ("both flags mark cells with a locally elevated "
                                  "RATE OF CHANGE; neither is an oriented "
                                  "contrast with a normal direction, so neither "
                                  "is a measured perceptual boundary — that "
                                  "criterion is owed by the region lane "
                                  "(s21_region_discovery / B13)"),
    }
    logger.info(f"wrote {out_grid} ({len(grid):,} cells)")
    # loud, unmissable: which flag is which
    logger.warning("EDGE CRITERIA WRITTEN TO THIS GRID — THEY ARE NOT THE SAME THING:")
    logger.warning(f"  [1] gradient_quantile_flag       = {n_quant:,} cells "
                   f"= top {args.edge_pct:g}% BY CONSTRUCTION (ranking, NOT a test)")
    if sig_info.get("n_tested") is not None:
        logger.warning(f"  [2] gradient_excess_significant  = "
                       f"{sig_info['n_significant_bh']:,} cells of "
                       f"{sig_info['n_tested']:,} tested "
                       f"(BH q<={args.sig_alpha:g}, effect>={args.sig_effect_floor:g} "
                       f"log-units, unit={sig_info['unit']}, "
                       f"BY-valid count {sig_info['n_significant_by']:,}, "
                       f"n_eff 25km blocks {sig_info['n_eff_blocks_25km']:,})")
    else:
        logger.warning("  [2] gradient_excess_significant  = NOT COMPUTED")
    logger.warning("  neither flag is a measured BOUNDARY (no orientation); do not "
                   "quote them as perceptual boundaries.")

    fin = np.isfinite(p_high)
    report["null_summary"] = {"median_p_high": float(np.nanmedian(p_high)),
                              "frac_p_lt_05": float((p_high[fin] < 0.05).mean())
                              if fin.any() else None}

    # opportunistic cross-backbone grid Spearman (geographic cells — no row map)
    from scipy import stats as sps
    for ov, od in config.all_variant_output_dirs().items():
        if od == config.OUTPUT_DIR:
            continue
        og = next((c for c in (os.path.join(od, f"gradient_field_grid{sfx}.parquet"),
                               os.path.join(od, "gradient_field_grid.parquet"))
                   if os.path.exists(c)), os.path.join(od, "none"))
        if os.path.exists(og):
            logger.info(f"  cross-backbone comparison vs {ov} reads {og}")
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


# ---------------------------------------------------------------------------
# known-answer self-test (no real data touched, CPU-only, seconds)
# ---------------------------------------------------------------------------
def selftest():
    import types
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")

    print("s16 --selftest: edge criteria")
    rng = np.random.default_rng(0)

    # --- scenes / units ----------------------------------------------------
    ex = np.array([10.0, 10.0, 10.0, 25.0, 25.0, 900.0])
    ey = np.array([5.0, 5.0, 5.0, 7.0, 7.0, 3.0])
    v = np.array([1.0, 3.0, np.nan, 10.0, 10.0, 5.0])
    sid, nsc = scene_ids(ex, ey)
    check("scene_ids groups exact coordinates", nsc == 3 and sid[0] == sid[1] == sid[2])
    uv, uex, uey, unf = aggregate_units(v, ex, ey, "scene")
    check("scene units collapse a burst to one value",
          len(uv) == 3 and np.isclose(sorted(uv)[0], 2.0),
          f"values={sorted(np.round(uv, 3).tolist())}")
    check("scene unit keeps its coordinates", set(np.round(uex).tolist()) == {10, 25, 900})
    fv, _, _, _ = aggregate_units(v, ex, ey, "frame")
    check("frame units drop only non-finite rows", len(fv) == 5)

    # --- the null on a FLAT field: the quantile flag fires 10%, the test ~0 --
    pitch, ncell = 1000.0, 30
    per_cell = 12
    gx, gy = np.meshgrid(np.arange(ncell), np.arange(ncell))
    cxs = np.repeat(gx.ravel(), per_cell) * pitch + 500.0
    cys = np.repeat(gy.ravel(), per_cell) * pitch + 500.0
    n = cxs.size
    flat = rng.normal(0.0, 1.0, n)
    args = types.SimpleNamespace(sig_unit="frame", sig_block_m=6000.0,
                                 sig_rounds=199, sig_alpha=0.05,
                                 sig_effect_floor=0.0, sig_min_units=5,
                                 sig_min_pool=50)
    df, info = significance_edges(flat, cxs, cys, pitch, args, 7)
    thr = np.quantile(pd.Series(flat).groupby(
        [np.floor(cxs / pitch), np.floor(cys / pitch)]).mean(), 0.9)
    check("flat field: quantile flag still fires ~10% by construction",
          abs(0.10 - float((pd.Series(flat).groupby(
              [np.floor(cxs / pitch), np.floor(cys / pitch)]).mean() >= thr).mean())) < 0.02)
    frac = df.gradient_excess_significant.mean()
    check("flat field: significance flag fires on ~no cells (FDR held)",
          frac <= 0.02, f"{frac:.4f} of {info['n_tested']} tested")

    # --- planted hot patch (small vs its background block) must be recovered -
    def _hot_mask(x0, x1):
        return (cxs >= x0) & (cxs < x1) & (cys >= x0) & (cys < x1)

    hot = _hot_mask(12_000, 14_000)          # 2 km patch inside a 6 km block
    planted = flat + 3.0 * hot
    df2, info2 = significance_edges(planted, cxs, cys, pitch, args, 7)
    key = (df2.cell_x.to_numpy() * 1000 + df2.cell_y.to_numpy())
    hot_cells = np.unique(np.floor(cxs[hot] / pitch).astype(int) * 1000
                          + np.floor(cys[hot] / pitch).astype(int))
    is_hot = np.isin(key, hot_cells)
    rec = df2.gradient_excess_significant.to_numpy()[is_hot].mean()
    fp = df2.gradient_excess_significant.to_numpy()[~is_hot].mean()
    check("planted patch recovered", rec > 0.8, f"recall={rec:.3f}")
    check("planted patch: outside cells stay quiet", fp < 0.02, f"fpr={fp:.4f}")
    check("GPD escalation fired on the floor cells", info2["n_gpd_escalated"] > 0,
          f"n={info2['n_gpd_escalated']}")

    # --- REGISTERED SEMANTICS: the test is LOCAL by construction -----------
    # a patch that fills its own background block IS its own background, so it
    # is not "locally elevated" and must not fire. This is the price of a local
    # criterion and is why the quantile ranking is kept beside it.
    wide = flat + 3.0 * _hot_mask(12_000, 18_000)
    df5, _ = significance_edges(wide, cxs, cys, pitch, args, 7)
    key5 = (df5.cell_x.to_numpy() * 1000 + df5.cell_y.to_numpy())
    wide_cells = np.unique(np.floor(cxs[_hot_mask(13_000, 17_000)] / pitch)
                           .astype(int) * 1000
                           + np.floor(cys[_hot_mask(13_000, 17_000)] / pitch)
                           .astype(int))
    inner = np.isin(key5, wide_cells)
    check("a patch that fills its own block is NOT locally elevated",
          df5.gradient_excess_significant.to_numpy()[inner].mean() < 0.2,
          f"interior fire rate="
          f"{df5.gradient_excess_significant.to_numpy()[inner].mean():.3f}")

    # --- support guard: thin cells are not tested --------------------------
    thin_args = types.SimpleNamespace(**{**vars(args), "sig_min_units": 20})
    df3, info3 = significance_edges(flat, cxs, cys, pitch, thin_args, 7)
    check("cells below min_units are skipped, not flagged",
          info3["n_tested"] == 0 and not df3.gradient_excess_significant.any(),
          f"skipped={info3['n_skipped_min_units']}")

    # --- effect floor actually bites ---------------------------------------
    floor_args = types.SimpleNamespace(**{**vars(args), "sig_effect_floor": 10.0})
    df4, _ = significance_edges(planted, cxs, cys, pitch, floor_args, 7)
    check("effect floor suppresses a real but small effect",
          not df4.gradient_excess_significant.any())

    # --- block straddling must raise, never be averaged away ---------------
    try:
        balanced_pool_null(np.zeros(4), np.array([0, 0, 1, 1]),
                           np.array([0, 1, 0, 1]), 2, 5, np.random.default_rng(0))
        check("cell straddling two blocks raises", False)
    except ValueError:
        check("cell straddling two blocks raises", True)

    # --- BY is the conservative bound --------------------------------------
    p = np.array([0.001, 0.02, 0.3])
    import rigor
    qb = rigor.benjamini_hochberg(p)
    check("BY >= BH", np.all(by_from_bh(qb, 3) >= qb - 1e-12))

    # --- reservoir is uniform over the whole stream ------------------------
    res = Reservoir(500, np.random.default_rng(1))
    for blk in np.array_split(np.arange(20000, dtype=np.float64), 400):
        res.push(blk)
    vals = res.values()
    check("reservoir samples the whole tile, not its prefix",
          len(vals) == 500 and abs(vals.mean() - 9999.5) < 900,
          f"mean={vals.mean():.0f} vs prefix-mean 250")

    print("s16 --selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true",
                    help="known-answer checks on synthetic data; touches no outputs")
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
    ap.add_argument("--edge-pct", type=float, default=10.0,
                    help="quantile RANKING flag (gradient_quantile_flag): the "
                         "top X%% of cells, by construction — not a test")
    ap.add_argument("--null-pool-mode", choices=("prefix", "reservoir"),
                    default="prefix",
                    help="per-tile null pool for null_p_high: 'prefix' is the "
                         "registered behaviour (first ~20k pair distances = "
                         "whichever rows the manifest orders first, which in v2 "
                         "is shard-major, so the pool can be one source); "
                         "'reservoir' samples the whole tile at the same budget")
    ap.add_argument("--null-pool-cap", type=int, default=20000)
    # --- significance-based edge determination (A5 / L6) --------------------
    ap.add_argument("--no-significance", action="store_true",
                    help="skip the significance flag (leaves only the ranking)")
    ap.add_argument("--sig-unit", choices=("scene", "frame"), default="scene",
                    help="sampling unit for the cell statistic and the null; "
                         "'scene' = exact-LV95-coordinate group (registered "
                         "primary estimand, one vote per capture location)")
    ap.add_argument("--sig-block-m", type=float, default=8000.0,
                    help="local background block (rounded to a multiple of "
                         "--grid-m); the null redraws a cell's units from this")
    ap.add_argument("--sig-rounds", type=int, default=999)
    ap.add_argument("--sig-alpha", type=float, default=0.05)
    ap.add_argument("--sig-effect-floor", type=float, default=0.10,
                    help="minimum cell-minus-background excess in LOG units "
                         "(the field is a log residual); 0.10 ~ 10.5%% faster "
                         "change than the local background")
    ap.add_argument("--sig-min-units", type=int, default=5)
    ap.add_argument("--sig-min-pool", type=int, default=200)
    ap.add_argument("--out-suffix", default="",
                    help="write to SUFFIXED artifacts (e.g. '_fixed') instead of\n"
                         "the registered names — the house rule for a changed\n"
                         "analysis beside a registered one (s19x precedent)")
    ap.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    ap.add_argument("--force", action="store_true")
    _a = ap.parse_args()
    if _a.selftest:
        sys.exit(selftest())
    if _a.null_pool_mode == "prefix":
        logger.warning("null_p_high pool = PREFIX of each tile's pair distances "
                       "(registered default). In a shard-major manifest that "
                       "prefix can be dominated by one source/capture — pass "
                       "--null-pool-mode reservoir for a whole-tile sample.")
    run(_a)
