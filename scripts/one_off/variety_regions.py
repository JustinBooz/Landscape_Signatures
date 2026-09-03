#!/usr/bin/env python
"""variety_regions.py — per-place VARIETY field, then regions.

Variety = how many dimensions the imagery OF A PLACE spans, computed from a
MATCHED number of scenes per place so places are comparable (an unmatched count
would make the number track coverage instead of the place). This is the quantity
that reproduces the v1 urban/rural result: on a 283-cell pilot it correlated
+0.54 with road density, while the per-point manifold-thickness measure was flat
(+0.003).

Steps: matched-n variety per spatial cell -> quantile levels -> connected
components -> regions, with a road-density readout as the sanity check.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

GP = "/home/jubooz/landscape_signatures/graph_pipeline"
sys.path.insert(0, GP)
import config  # noqa: E402


def variety(X, tor):
    """PCs to reach 90% of variance, and participation ratio, at matched n.
    Gram trick (n << d)."""
    n = X.shape[0]
    if tor is not None:
        t = tor.from_numpy(X).cuda().float()
        t = t - t.mean(0, keepdim=True)
        G = (t @ t.T) / max(n - 1, 1)
        w = tor.linalg.eigvalsh(G).flip(0).clamp(min=0).cpu().numpy().astype(np.float64)
        del t, G
        tor.cuda.empty_cache()
    else:
        Xc = X - X.mean(0, keepdims=True)
        G = (Xc @ Xc.T) / max(n - 1, 1)
        w = np.linalg.eigvalsh(G)[::-1].clip(min=0)
    s = w.sum()
    if s <= 0:
        return np.nan, np.nan
    p = w / s
    return float(np.searchsorted(np.cumsum(p), 0.90) + 1), float(1.0 / np.sum(p ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-col", default="h3_r6")
    ap.add_argument("--n-scenes", type=int, default=400)
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--min-region-cells", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260811)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    try:
        import torch
        tor = torch if torch.cuda.is_available() else None
    except Exception:
        tor = None

    units = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "ws1_units.parquet"),
                            columns=[a.cell_col])
    man = pd.read_parquet(config.manifest_path(),
                          columns=["lv95_easting", "lv95_northing"])
    n_rows = len(man)
    d = int(json.load(open(os.path.join(
        config.OUTPUT_DIR, "embeddings_normed_shape.json")))["shape"][1])
    emb = np.memmap(os.path.join(config.OUTPUT_DIR, "embeddings_normed.mmap"),
                    dtype=np.float16, mode="r", shape=(n_rows, d))

    cell = units[a.cell_col].to_numpy()
    e_all = man.lv95_easting.to_numpy()
    n_all = man.lv95_northing.to_numpy()
    scene = pd.util.hash_pandas_object(
        man[["lv95_easting", "lv95_northing"]].round(3), index=False).to_numpy()
    del units, man

    rd_all = None
    gp = os.path.join(config.OUTPUT_DIR, "geodata_enriched.parquet")
    if os.path.exists(gp):
        try:
            rd_all = pd.to_numeric(
                pd.read_parquet(gp, columns=["road_density_250m"])["road_density_250m"],
                errors="coerce").to_numpy()
        except Exception as exc:
            print(f"[variety] road density unavailable: {exc}", flush=True)

    # one sort, then contiguous slices per cell (no repeated full-table scans)
    order = np.argsort(cell, kind="stable")
    cs = cell[order]
    bounds = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1], True])
    keys = cs[bounds[:-1]]
    print(f"[variety] cell={a.cell_col} matched_n={a.n_scenes} "
          f"cells={len(keys):,} device={'cuda' if tor else 'cpu'}", flush=True)

    rng = np.random.default_rng(a.seed)
    recs, excluded = [], 0
    rng_lim = len(keys) if not a.limit else min(a.limit, len(keys))
    for i in range(rng_lim):
        rows = order[bounds[i]:bounds[i + 1]]
        # one representative frame per scene (exact-coordinate group)
        _, first = np.unique(scene[rows], return_index=True)
        sc_rows = rows[first]
        if len(sc_rows) < a.n_scenes:
            excluded += 1
            continue
        idx = np.sort(rng.choice(sc_rows, a.n_scenes, replace=False))
        X = np.asarray(emb[idx], dtype=np.float32)
        r90, pr = variety(X, tor)
        rec = {"cell": str(keys[i]), "variety_rank90": r90, "variety_pr": pr,
               "n_scenes": int(len(sc_rows)), "n_frames": int(len(rows)),
               "e": float(e_all[rows].mean()), "n_coord": float(n_all[rows].mean())}
        if rd_all is not None:
            rec["road_density"] = float(np.nanmedian(rd_all[rows]))
        recs.append(rec)
        if (i + 1) % 250 == 0:
            print(f"[variety]   {len(recs)} kept / {i+1} cells seen", flush=True)

    F = pd.DataFrame(recs).sort_values("cell").reset_index(drop=True)
    print(f"[variety] {len(F)} cells measured, {excluded} below matched n", flush=True)
    if len(F) < 20:
        raise SystemExit("too few cells to segment")

    # levels over the variety field, then spatial connectivity within a level
    v = F["variety_rank90"].to_numpy()
    qs = np.quantile(v, np.linspace(0, 1, a.levels + 1))
    F["level"] = np.clip(np.searchsorted(qs, v, side="right") - 1, 0, a.levels - 1)

    from scipy.spatial import cKDTree
    P = F[["e", "n_coord"]].to_numpy()
    tree = cKDTree(P)
    step = float(np.median(tree.query(P, k=2)[0][:, 1]))
    pairs = tree.query_pairs(r=1.6 * step, output_type="ndarray")
    parent = np.arange(len(F))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    lev = F["level"].to_numpy()
    for i, j in pairs:
        if lev[i] == lev[j]:
            ra, rb = find(i), find(j)
            if ra != rb:
                parent[rb] = ra
    F["region"] = [find(i) for i in range(len(F))]
    sizes = F.region.value_counts()
    F["region"] = np.where(F.region.isin(sizes[sizes >= a.min_region_cells].index),
                           F.region, -1)

    out = os.path.join(config.OUTPUT_DIR, "variety_regions_cells.parquet")
    F.to_parquet(out, index=False)
    agg = {"cells": ("cell", "size"), "level": ("level", "first"),
           "variety": ("variety_rank90", "mean"), "e": ("e", "mean"),
           "n": ("n_coord", "mean")}
    if "road_density" in F:
        agg["road_density"] = ("road_density", "median")
    reg = (F[F.region >= 0].groupby("region").agg(**agg)
           .sort_values("cells", ascending=False))
    reg.to_parquet(os.path.join(config.OUTPUT_DIR, "variety_regions.parquet"))

    print(f"\n[variety] {len(reg)} regions (>= {a.min_region_cells} cells); "
          f"{(F.region < 0).sum()} cells unassigned")
    print("level variety ranges: " +
          " | ".join(f"L{i}: {qs[i]:.0f}-{qs[i+1]:.0f}" for i in range(a.levels)))
    print("\nTOP 15 REGIONS:")
    print(reg.head(15).round(1).to_string())

    if "road_density" in F:
        ok = np.isfinite(F.road_density) & np.isfinite(F.variety_rank90)
        if ok.sum() > 10:
            print(f"\nURBANITY CHECK ({ok.sum()} cells)  "
                  f"corr(variety, road density) = "
                  f"{np.corrcoef(F.variety_rank90[ok], F.road_density[ok])[0,1]:+.3f}")
            print(F[ok].groupby("level")[["variety_rank90", "road_density"]]
                  .median().round(1).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
