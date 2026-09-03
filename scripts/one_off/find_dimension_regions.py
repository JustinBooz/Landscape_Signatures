#!/usr/bin/env python
"""find_dimension_regions.py — discover regions from the per-point local-dimension field.

Input: pointwise local dimension (Levina-Bickel over each point's 50 manifold
neighbours) + LV95 coordinates. Steps: aggregate to a spatial grid (median per
cell, minimum count enforced), light smoothing, quantile levels, connected
components of each level -> regions. Then check the regions against road density
(urbanity proxy from the geodata sidecar).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pitch-m", type=float, default=2000.0)
    ap.add_argument("--min-points", type=int, default=30)
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--smooth", type=int, default=1, help="box-smoothing radius in cells")
    ap.add_argument("--min-region-cells", type=int, default=5)
    a = ap.parse_args()

    dim = np.load(os.path.join(config.OUTPUT_DIR, "pointwise_local_dim.npy"),
                  mmap_mode="r")[:, 0]                      # Levina-Bickel
    man = pd.read_parquet(config.manifest_path(),
                          columns=["lv95_easting", "lv95_northing"])
    n = len(man)
    assert len(dim) == n, f"dim {len(dim)} != manifest {n}"
    e = man.lv95_easting.to_numpy(); nn = man.lv95_northing.to_numpy()
    ok = np.isfinite(dim) & np.isfinite(e) & np.isfinite(nn)
    p = a.pitch_m
    ix = np.floor((e - e[ok].min()) / p).astype(np.int32)
    iy = np.floor((nn - nn[ok].min()) / p).astype(np.int32)
    W, H = ix[ok].max() + 1, iy[ok].max() + 1
    print(f"[regions] grid {W} x {H} @ {p:.0f} m; {ok.sum():,} usable points", flush=True)

    flat = iy.astype(np.int64) * W + ix
    df = pd.DataFrame({"c": flat[ok], "d": np.asarray(dim)[ok]})
    g = df.groupby("c")["d"].agg(["median", "size"])
    g = g[g["size"] >= a.min_points]
    print(f"[regions] {len(g):,} cells with >= {a.min_points} points", flush=True)

    D = np.full(W * H, np.nan, np.float32)
    D[g.index.to_numpy()] = g["median"].to_numpy()
    D = D.reshape(H, W)

    if a.smooth:
        from scipy.ndimage import generic_filter
        k = 2 * a.smooth + 1
        D = generic_filter(D, np.nanmedian, size=k, mode="constant", cval=np.nan)

    val = D[np.isfinite(D)]
    qs = np.quantile(val, np.linspace(0, 1, a.levels + 1))
    lvl = np.full(D.shape, -1, np.int16)
    for i in range(a.levels):
        m = np.isfinite(D) & (D >= qs[i]) & (D <= qs[i + 1] if i == a.levels - 1
                                             else D < qs[i + 1])
        lvl[m] = i

    from scipy.ndimage import label
    recs = []
    lab_all = np.zeros(D.shape, np.int32)
    nxt = 1
    for i in range(a.levels):
        lab, nl = label(lvl == i)
        for r in range(1, nl + 1):
            m = lab == r
            if m.sum() < a.min_region_cells:
                continue
            lab_all[m] = nxt
            ys, xs = np.nonzero(m)
            recs.append({"region": nxt, "level": i, "cells": int(m.sum()),
                         "dim_mean": float(np.nanmean(D[m])),
                         "dim_min": float(np.nanmin(D[m])),
                         "dim_max": float(np.nanmax(D[m])),
                         "e_mean": float(e[ok].min() + xs.mean() * p),
                         "n_mean": float(nn[ok].min() + ys.mean() * p),
                         "area_km2": float(m.sum() * (p / 1000) ** 2)})
            nxt += 1
    reg = pd.DataFrame(recs).sort_values("cells", ascending=False)
    out = os.path.join(config.OUTPUT_DIR, "dimension_regions.parquet")
    reg.to_parquet(out, index=False)
    np.save(os.path.join(config.OUTPUT_DIR, "dimension_regions_grid.npy"), lab_all)
    np.save(os.path.join(config.OUTPUT_DIR, "dimension_field_grid.npy"), D)

    print(f"\n[regions] {len(reg)} regions (>= {a.min_region_cells} cells)")
    print(f"level dimension ranges: " +
          " | ".join(f"L{i}: {qs[i]:.2f}-{qs[i+1]:.2f}" for i in range(a.levels)))
    print("\nTOP 12 REGIONS BY SIZE:")
    print(reg.head(12)[["region", "level", "cells", "area_km2", "dim_mean",
                        "e_mean", "n_mean"]].round(2).to_string(index=False))

    # urbanity check: road density per cell vs the region's dimension level
    gp = os.path.join(config.OUTPUT_DIR, "geodata_enriched.parquet")
    if os.path.exists(gp):
        rd = pd.read_parquet(gp, columns=["road_density_250m"])["road_density_250m"]
        rd = pd.to_numeric(rd, errors="coerce").to_numpy()
        dd = pd.DataFrame({"c": flat[ok], "rd": rd[ok]}).groupby("c")["rd"].median()
        R = np.full(W * H, np.nan); R[dd.index.to_numpy()] = dd.to_numpy()
        R = R.reshape(H, W)
        print("\nURBANITY CHECK — road density by dimension level:")
        for i in range(a.levels):
            m = (lvl == i) & np.isfinite(R)
            if m.sum():
                print(f"  L{i} (dim {qs[i]:.2f}-{qs[i+1]:.2f}): "
                      f"road_density median {np.nanmedian(R[m]):.1f}  cells {m.sum()}")
        fin = np.isfinite(D) & np.isfinite(R)
        print(f"  correlation(dimension, road density) over cells: "
              f"{np.corrcoef(D[fin], R[fin])[0,1]:+.3f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
