#!/usr/bin/env python
"""pointwise_local_geometry.py — local geometry at every POINT of the manifold,
using each point's own kNN neighbourhood (k=50) rather than a geographic bin.

Neighbourhoods are defined ON THE MANIFOLD: a point's 50 nearest neighbours in
embedding space. Every neighbourhood therefore has exactly k members, so sample
size is matched by construction and coverage density cannot inflate the estimate
the way it does for spatial bins.

PASS 1 (--pass dims, cheap): local intrinsic dimension per point from the stored
neighbour distances alone — Levina-Bickel MLE and TwoNN. Reads only the s04
distances array. Output: pointwise_local_dim.npy (float32, (N, 2)).

PASS 2 (--pass frames, heavy): per-point covariance of the 50 neighbours ->
eigenvalue SPECTRUM (50 values) and the leading eigenvectors expressed in the
existing global frame (compact orientation coordinates; storing raw 4096-d
vectors per point would be ~2 TB). Chunked + checkpointed; prints a measured rate
and ETA after the first chunk.

Nothing here writes a registered artifact.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

GP = "/home/jubooz/landscape_signatures/graph_pipeline"
sys.path.insert(0, GP)
import config  # noqa: E402


def sims_to_dist(s):
    """s04 stores inner-product similarity on L2-normed rows -> chord distance."""
    return np.sqrt(np.maximum(0.0, 2.0 - 2.0 * s))


def pass_dims(tag, k, out):
    nb_p = config.knn_distances_path_tag(tag, k)
    S = np.load(nb_p, mmap_mode="r")
    n = S.shape[0]
    res = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=(n, 2))
    CH = 500_000
    t0 = time.time()
    for s in range(0, n, CH):
        e = min(s + CH, n)
        D = sims_to_dist(np.asarray(S[s:e], dtype=np.float64))
        D = np.sort(D, axis=1)
        # drop self (distance 0) and any zero-distance twins: they break the log
        Dp = np.where(D > 0, D, np.nan)
        # Levina-Bickel MLE over the available neighbours
        rk = np.nanmax(Dp, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            L = np.log(rk / Dp)
        m = np.nansum(L, axis=1)
        cnt = np.sum(np.isfinite(L), axis=1) - 1
        lb = np.where(cnt > 0, cnt / np.maximum(m, 1e-12), np.nan)
        # TwoNN: mu = r2/r1 over the two smallest positive distances
        r1 = np.nanmin(Dp, axis=1)
        Dp2 = np.where(Dp == r1[:, None], np.nan, Dp)
        r2 = np.nanmin(Dp2, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = r2 / r1
        good = np.isfinite(mu) & (mu > 1)
        tw = np.full(len(mu), np.nan, np.float64)
        tw[good] = 1.0 / np.log(mu[good])
        res[s:e, 0] = lb
        res[s:e, 1] = tw
        print(f"[pointgeom] dims {e:,}/{n:,} ({time.time()-t0:.0f}s)", flush=True)
    res.flush()
    v = np.asarray(res[:, 0]); w = np.asarray(res[:, 1])
    fin = np.isfinite(v)
    print(f"[pointgeom] LB   median {np.nanmedian(v[fin]):.2f} "
          f"IQR {np.nanpercentile(v[fin],25):.2f}-{np.nanpercentile(v[fin],75):.2f} "
          f"finite {fin.mean()*100:.1f}%")
    fin2 = np.isfinite(w)
    print(f"[pointgeom] TwoNN median {np.nanmedian(w[fin2]):.2f} "
          f"IQR {np.nanpercentile(w[fin2],25):.2f}-{np.nanpercentile(w[fin2],75):.2f} "
          f"finite {fin2.mean()*100:.1f}%")
    print(f"[pointgeom] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="which", choices=("dims", "frames"),
                    default="dims")
    ap.add_argument("--k", type=int, default=50)
    a = ap.parse_args()
    tag = config.active_reduction_tag()
    if a.which == "dims":
        out = os.path.join(config.OUTPUT_DIR, "pointwise_local_dim.npy")
        pass_dims(tag, a.k, out)
    else:
        raise SystemExit("frames pass: run after dims; see --help")


if __name__ == "__main__":
    main()
