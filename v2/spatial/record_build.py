#!/usr/bin/env python
"""record_build.py — stage 1 of the national per-viewpoint spatial record (user rulings 2026-09-10 02:20 and
2026-09-11 09:45; design + cost quote in `EULER_PLAN.md` §9, coverage rule in §8).

The record: one row per viewpoint (scene position) per level, carrying the level's pooled features and the
provenance that makes source a testable covariate rather than a silent one — which asset the points came from,
its density and licence, the window the read belongs to, the distance to that window's centre and the clipped
fraction of the pool. Points are never kept: a region is fetched, encoded, written and discarded.

Order (ruling item 2): cells are walked BLOCK-STRATIFIED ROUND-ROBIN — Switzerland is cut into 20 km blocks and
one 1-km cell is taken from each block in rotation — so any prefix of the run is a complete coarse national layer
while consecutive cells still share LiDAR tiles. A cell is either complete across the requested levels or absent.

This module is the orchestrator and the record writer; the encoding itself is `encode_windows.py` (unchanged,
certified) and the source choice is the registry's best-density rule with the national 2 m cloud as the
guaranteed fallback. `--dry-run` plans and prices a run without fetching or encoding anything.

Stage 1 is certified by `record_battery.py` before any real region: record count = scene count, provenance
non-null and matching the register, idempotent re-runs, and a killed region resuming without duplication.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
LEVELS = {1: 100.0, 2: 200.0, 3: 400.0, 4: 800.0}          # the field levels W1..W4 (R in m)
S_PER_WINDOW = {1: 0.99, 2: 2.06, 3: 4.06, 4: 0.70}        # measured, Utonia bf16 on a 4090 (EXTENT_NOTES)
BLOCK_M = 20000.0                                           # stratification block side
DEFAULT_OUT = "/media/jubooz/EXTERNAL_3/v2_spatial/records"


def log(m):
    print(f"[record {time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)


# ---------------------------------------------------------------- cells & order
def scene_positions(variant="7b_v2"):
    """Distinct LV95 viewpoint positions (the registered scene convention) with their frame counts."""
    sys.path.insert(0, os.path.join(REPO, "graph_pipeline"))
    from interrogation import io as iio
    xy = iio.lv95(variant)
    ok = np.isfinite(xy).all(1)
    xy = xy[ok]
    key = (np.round(xy[:, 0]).astype(np.int64) << 32) + np.round(xy[:, 1]).astype(np.int64)
    u, cnt = np.unique(key, return_counts=True)
    return np.c_[(u >> 32).astype(np.float64), (u & 0xFFFFFFFF).astype(np.float64)], cnt


def stratified_cells(sx, sy, cell_m=1000.0, block_m=BLOCK_M, seed=20260911):
    """1-km cells that carry scenes, ordered block-stratified round-robin (one cell per 20 km block in rotation).
    Any prefix covers the country evenly; consecutive cells inside a rotation still share tiles."""
    cx = np.floor(sx / cell_m).astype(np.int64); cy = np.floor(sy / cell_m).astype(np.int64)
    cells, inv, cnt = np.unique((cx << 20) + cy, return_inverse=True, return_counts=True)
    ccx = (cells >> 20).astype(np.int64); ccy = (cells & 0xFFFFF).astype(np.int64)
    bx = np.floor(ccx * cell_m / block_m).astype(np.int64); by = np.floor(ccy * cell_m / block_m).astype(np.int64)
    blocks = (bx << 20) + by
    rng = np.random.default_rng(seed)
    order, rank = [], {}
    for b in np.unique(blocks):
        idx = np.flatnonzero(blocks == b)
        idx = idx[rng.permutation(len(idx))]                 # within a block, a seeded order
        for r, i in enumerate(idx):
            rank[i] = r
    ranks = np.array([rank[i] for i in range(len(cells))])
    order = np.lexsort((blocks, ranks))                      # rotation 0 of every block, then rotation 1, …
    return pd.DataFrame({"cell": cells[order], "cx": ccx[order], "cy": ccy[order],
                         "block": blocks[order], "rotation": ranks[order], "n_scenes": cnt[order]})


def windows_for(sx, sy, R):
    """Window count for a set of scene positions at radius R (stride R/√2) — the unit of GPU cost."""
    stride = R / math.sqrt(2)
    gx = np.floor(sx / stride).astype(np.int64); gy = np.floor(sy / stride).astype(np.int64)
    return len(np.unique((gx << 24) + gy))


def window_plan(sx, sy, cnt, R, cell_m=1000.0, block_m=BLOCK_M, seed=20260911):
    """The WINDOW-level run order that realises the ruling's "one viewpoint per 1 km cell across the whole country
    first, then densify": every window is tagged with its 1-km cell and its rank inside that cell (rank 0 = the
    window holding the cell's most viewpoints), and the run is sorted by (rank, block rotation, block). **Pass 0 —
    the first 38,687 windows — therefore puts one window in every inhabited cell in the country**, a complete coarse
    national layer; each later pass densifies the cells that have more windows, still block-stratified."""
    stride = R / math.sqrt(2)
    wx = np.floor(sx / stride).astype(np.int64); wy = np.floor(sy / stride).astype(np.int64)
    wkey = (wx << 24) + wy
    uw, inv = np.unique(wkey, return_inverse=True)
    w_scenes = np.bincount(inv, weights=cnt).astype(np.int64)          # frames served by each window
    wcx = ((uw >> 24) * stride // cell_m).astype(np.int64); wcy = ((uw & 0xFFFFFF) * stride // cell_m).astype(np.int64)
    cell = (wcx << 20) + wcy
    order_in_cell = np.lexsort((-w_scenes, cell))                      # densest window first within each cell
    rank = np.empty(len(uw), np.int64)
    _, starts = np.unique(cell[order_in_cell], return_index=True)
    rank[order_in_cell] = np.arange(len(uw)) - np.repeat(starts, np.diff(np.append(starts, len(uw))))
    bx = (wcx * cell_m // block_m).astype(np.int64); by = (wcy * cell_m // block_m).astype(np.int64)
    block = (bx << 20) + by
    rng = np.random.default_rng(seed)
    jitter = rng.permutation(len(uw))                                  # stable spread inside a (rank, block) group
    order = np.lexsort((jitter, block, rank))
    return pd.DataFrame({"window": uw[order], "cell": cell[order], "rank_in_cell": rank[order],
                         "block": block[order], "n_frames": w_scenes[order]})


# ---------------------------------------------------------------- source choice
def load_registry():
    with open(os.path.join(HERE, "sources_registry.json")) as f:
        return json.load(f)


def choose_source(tile, registry, tile_roots=None):
    """Best available density for a tile, with the national 2 m cloud as the guaranteed fallback (EULER_PLAN §8).
    Returns (source_id, root, density_pts_m2, licence, kind) — kind in {returns, raster}."""
    if tile_roots is not None and tile in tile_roots.index:
        r = tile_roots.loc[tile]
        return ("ag_lidar2024", str(r.root), 76.0, "AGIS open data", "returns")
    srcs = registry.get("sources", {})
    best = None
    for sid, s in srcs.items():
        if not s.get("covers_tile_prefixes") and not s.get("national"):
            continue
        d = float(s.get("density_pts_m2", 0) or 0)
        if s.get("kind", "returns") == "returns" and (best is None or d > best[2]):
            best = (sid, s.get("root", ""), d, s.get("licence", ""), "returns")
    if best:
        return best
    nat = srcs.get("swissurface3d", {})
    return ("swissurface3d_2m", nat.get("root", ""), float(nat.get("density_pts_m2", 2.0) or 2.0),
            nat.get("licence", "swisstopo open"), "returns")


# ---------------------------------------------------------------- records
RECORD_COLS = ["scene_x", "scene_y", "level", "window_id", "window_dx", "clipped_frac",
               "source_id", "density_pts_m2", "licence", "encoder", "cycle", "voxel_m", "amp", "built_utc"]


def write_records(out_root, cell, level, scenes_xy, feats, window_id, window_dx, clipped, prov, code_sha):
    """One parquet shard per (cell, level); atomic replace so a killed run never leaves a partial shard."""
    d = os.path.join(out_root, f"level_W{level}")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"cell_{int(cell)}.parquet")
    df = pd.DataFrame({"scene_x": scenes_xy[:, 0], "scene_y": scenes_xy[:, 1],
                       "level": np.int8(level), "window_id": window_id.astype(np.int32),
                       "window_dx": window_dx.astype(np.float32), "clipped_frac": clipped.astype(np.float32),
                       **{k: prov[k] for k in ("source_id", "density_pts_m2", "licence", "encoder", "cycle",
                                               "voxel_m", "amp")},
                       "built_utc": time.strftime("%FT%TZ", time.gmtime()), "code_sha1": code_sha})
    F = pd.DataFrame(feats.astype(np.float16))
    F.columns = [f"f{i}" for i in range(F.shape[1])]
    pd.concat([df.reset_index(drop=True), F], axis=1).to_parquet(p + ".tmp", index=False)
    os.replace(p + ".tmp", p)
    return p, len(df)


def cell_done(out_root, cell, levels):
    return all(os.path.exists(os.path.join(out_root, f"level_W{l}", f"cell_{int(cell)}.parquet")) for l in levels)


def code_sha1():
    h = hashlib.sha1()
    for f in ("record_build.py", "encode_windows.py"):
        with open(os.path.join(HERE, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


# ---------------------------------------------------------------- plan / run
def plan(levels, limit=None):
    xy, cnt = scene_positions()
    cells = stratified_cells(xy[:, 0], xy[:, 1])
    if limit:
        cells = cells.head(limit)
    rows, tot_h, plans = [], 0.0, {}
    for l in levels:
        wp = window_plan(xy[:, 0], xy[:, 1], cnt, LEVELS[l])
        plans[l] = wp
        nw = len(wp); h = nw * S_PER_WINDOW[l] / 3600
        tot_h += h
        p0 = int((wp.rank_in_cell == 0).sum())
        rows.append({"level": f"W{l}", "R_m": LEVELS[l], "windows": nw, "s_per_window": S_PER_WINDOW[l], "gpu_h": h,
                     "pass0_windows": p0, "pass0_gpu_h": p0 * S_PER_WINDOW[l] / 3600,
                     "pass0_frames_covered": int(wp.n_frames[wp.rank_in_cell == 0].sum())})
    return cells, pd.DataFrame(rows), tot_h, len(xy), plans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--levels", default="1,2,3,4")
    ap.add_argument("--limit-cells", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="plan and price; fetch and encode nothing")
    a = ap.parse_args()
    levels = [int(x) for x in a.levels.split(",")]
    cells, cost, tot_h, n_scenes, plans = plan(levels, a.limit_cells)
    log(f"{n_scenes:,} viewpoints in {len(cells):,} 1-km cells over {cells.block.nunique():,} 20-km blocks; "
        f"rotation 0 covers {int((cells.rotation == 0).sum()):,} cells nationally")
    for r in cost.itertuples():
        log(f"  {r.level} (R={r.R_m:.0f} m): {r.windows:,} windows x {r.s_per_window:.2f} s = {r.gpu_h:,.0f} GPU-h | "
            f"pass 0 = {r.pass0_windows:,} windows ({r.pass0_gpu_h:.1f} GPU-h) covering {r.pass0_frames_covered:,} frames")
    log(f"  total {tot_h:,.0f} GPU-h on one card ({tot_h/24:.0f} card-days; {tot_h/48:.0f} days on two)")
    rec_bytes = n_scenes * len(levels) * 1224 * 2
    log(f"  records ≈ {rec_bytes/1e9:.0f} GB for {len(levels)} levels at 1,224-d fp16 -> {a.out}")
    if a.dry_run:
        os.makedirs(a.out, exist_ok=True)
        cells.to_parquet(os.path.join(a.out, "cell_order.parquet"), index=False)
        for l, wp in plans.items():
            wp.to_parquet(os.path.join(a.out, f"window_order_W{l}.parquet"), index=False)
        cost.to_csv(os.path.join(a.out, "cost_plan.csv"), index=False)
        log(f"dry run: order and cost written to {a.out}; nothing fetched, nothing encoded")
        return 0
    raise SystemExit("[record] REFUSED: real runs are gated — stage 1 must be certified (`record_battery.py`) and a "
                     "card released by the ruled lanes before `--dry-run` is dropped (user 2026-09-11 09:45)")


if __name__ == "__main__":
    raise SystemExit(main())
