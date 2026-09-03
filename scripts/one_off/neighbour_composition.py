#!/usr/bin/env python
"""neighbour_composition.py — what ARE a point's 50 manifold neighbours?

Reads the stored k=50 kNN (ids + similarities) for a random sample of points and
classifies each neighbour by how far away it was actually taken: same panorama,
same exact coordinate, then geographic distance bands. Also reports the embedding
distance to the first neighbour, which is what breaks the local estimators when
it collapses to ~0.

Read-only, CPU, no artifact written.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

GP = "/home/jubooz/landscape_signatures/graph_pipeline"
sys.path.insert(0, GP)
import config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=20000)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20260811)
    a = ap.parse_args()

    tag = config.active_reduction_tag()
    NB = np.load(config.knn_neighbors_path_tag(tag, a.k), mmap_mode="r")
    DS = np.load(config.knn_distances_path_tag(tag, a.k), mmap_mode="r")
    n, k = NB.shape
    man = pd.read_parquet(config.manifest_path(),
                          columns=["lv95_easting", "lv95_northing", "pano_id",
                                   "source"])
    e = man.lv95_easting.to_numpy(np.float64)
    nn = man.lv95_northing.to_numpy(np.float64)
    pano = pd.factorize(man.pano_id.astype("string").fillna("__NA__"))[0].astype(np.int64)
    has_pano = (man.pano_id.notna() & (man.pano_id.astype(str) != "")).to_numpy()
    src = man.source.astype(str).to_numpy()
    del man

    rng = np.random.default_rng(a.seed)
    rows = np.sort(rng.choice(n, size=min(a.sample, n), replace=False))
    print(f"[nbr] {n:,} points, k={k}; sampling {len(rows):,}", flush=True)

    ids = np.asarray(NB[rows], dtype=np.int64)          # (S, k)
    sims = np.asarray(DS[rows], dtype=np.float64)

    self_mask = ids == rows[:, None]
    d_geo = np.hypot(e[ids] - e[rows, None], nn[ids] - nn[rows, None])
    same_pano = (pano[ids] == pano[rows, None]) & has_pano[rows, None]
    same_coord = d_geo < 1.0
    valid = ~self_mask
    tot = valid.sum()

    def pct(m):
        return 100.0 * (m & valid).sum() / tot

    print(f"\nNEIGHBOUR COMPOSITION  ({tot:,} neighbour slots, self excluded)")
    print(f"  same panorama                 {pct(same_pano):6.2f}%")
    print(f"  same exact spot, other pano   {pct(same_coord & ~same_pano):6.2f}%")
    bands = [(0, 25), (25, 100), (100, 500), (500, 2000), (2000, 10000),
             (10000, 50000), (50000, np.inf)]
    rest = ~same_pano & ~same_coord
    for lo, hi in bands:
        m = rest & (d_geo >= lo) & (d_geo < hi)
        lab = f"{lo/1000:g}-{hi/1000:g} km" if np.isfinite(hi) else f">{lo/1000:g} km"
        print(f"  elsewhere, {lab:>14s}   {pct(m):6.2f}%")

    within = {t: pct(d_geo < t) for t in (25, 100, 500, 2000)}
    print("\n  cumulative within 25 m / 100 m / 500 m / 2 km: " +
          " / ".join(f"{within[t]:.1f}%" for t in (25, 100, 500, 2000)))

    # per-point view: how many of the 50 are far-away landscape matches
    far = ((d_geo >= 2000) & valid).sum(1)
    print(f"\n  neighbours >2 km away, per point: median {np.median(far):.0f}, "
          f"mean {far.mean():.1f}; points with none: {(far == 0).mean()*100:.1f}%")

    # embedding side: what the first neighbour distance looks like
    ch = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * sims))
    ch_v = np.where(valid, ch, np.nan)
    r1 = np.nanmin(ch_v, axis=1)
    print(f"\nEMBEDDING DISTANCE TO NEAREST NEIGHBOUR")
    print(f"  median {np.median(r1):.4f}   p1 {np.percentile(r1,1):.5f}   "
          f"p25 {np.percentile(r1,25):.4f}")
    for t in (1e-4, 1e-3, 1e-2):
        print(f"  points with nearest-neighbour distance < {t:g}: "
              f"{(r1 < t).mean()*100:.2f}%")

    print("\nBY SOURCE (share of neighbours within 25 m)")
    for s in pd.unique(src[rows])[:8]:
        m = src[rows] == s
        if m.sum() < 50:
            continue
        print(f"  {s:<16s} n={m.sum():6d}   "
              f"{100.0*((d_geo[m] < 25) & valid[m]).sum()/valid[m].sum():5.1f}%")


if __name__ == "__main__":
    main()
