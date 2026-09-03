#!/usr/bin/env python
"""interrogation.hubness — the Tier-1 hubness audit (INTERROGATION_METHODS.md #4; oversight O5).

Question: is the continuum reading a HUBNESS artifact? High-dimensional kNN graphs grow
hubs (points appearing in disproportionately many k-neighborhoods) that can glue genuine
modes into an apparent continuum. Two parts:

1. **N_k audit (full-data, streamed):** k-occurrence counts over the existing s04 kNN
   arrays — N_k skewness (the standard hubness measure), hub / antihub counts, Gini.
   int64 accumulation throughout: k=200 @ 13.8M rows = 2.76e9 directed edges > int32
   (the WSF B11 scale guard).

2. **Secondary-distance re-test (sample):** mutual proximity (empirical, rank-based) and
   local scaling (Zelnik-Manor) secondary distances on a seeded sample; re-measure
   hubness skew, TwoNN intrinsic dimension and the dip statistic before/after. If the
   continuum indicators persist after hubness-neutralizing transforms, the continuum is
   not a hubness artifact; if structure appears, THAT is the finding. (This module emits
   the re-tested indicator inputs — it never edits s07g or the canonical verdicts.)

Outputs: <outputs>/interrogation/hubness_{tag}_k{k}.json (+ optional N_k npy).
CPU-only. Heavy only in the full-data N_k pass (one stream over the kNN npy).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse
import json

import numpy as np

try:  # package/script dual use
    from . import io as iio
except ImportError:  # pragma: no cover
    import io_ as iio  # type: ignore


# ---------------------------------------------------------------------------
# Part 1 — N_k audit (streamed, int64)
# ---------------------------------------------------------------------------
def nk_counts(neighbors, n: int | None = None, k: int | None = None,
              chunk: int = 500_000) -> np.ndarray:
    """In-degree N_k per point from a (N, >=k) neighbor-id array. int64 throughout."""
    neighbors = np.asarray(neighbors) if not hasattr(neighbors, "shape") else neighbors
    n = int(n if n is not None else neighbors.shape[0])
    k = int(k if k is not None else neighbors.shape[1])
    counts = np.zeros(n, dtype=np.int64)
    for s in range(0, neighbors.shape[0], chunk):
        blk = np.asarray(neighbors[s:s + chunk, :k], dtype=np.int64).ravel()
        if blk.size:
            if blk.min() < 0 or blk.max() >= n:
                raise ValueError(
                    f"neighbor id out of range [0,{n}) in rows {s}:{s+chunk} — stale kNN "
                    f"vs manifest (silent-garbage class); refusing")
            counts += np.bincount(blk, minlength=n)
    return counts


def hubness_stats(nk: np.ndarray, k: int) -> dict:
    from scipy.stats import skew
    nk = np.asarray(nk, dtype=np.int64)
    n = len(nk)
    order = np.sort(nk)
    cum = np.cumsum(order, dtype=np.int64)
    gini = float(1 + 1 / n - 2 * (cum.sum() / (cum[-1] * n))) if cum[-1] > 0 else 0.0
    return {
        "n": int(n), "k": int(k),
        "skewness_nk": float(skew(nk)),
        "antihubs_nk0": int((nk == 0).sum()),
        "antihub_frac": float((nk == 0).mean()),
        "hubs_nk_ge_2k": int((nk >= 2 * k).sum()),
        "hubs_nk_ge_5k": int((nk >= 5 * k).sum()),
        "max_nk": int(nk.max()), "max_nk_over_k": float(nk.max() / k),
        "gini_nk": gini,
    }


# ---------------------------------------------------------------------------
# Part 2 — secondary distances (sample)
# ---------------------------------------------------------------------------
def pairwise_cosine_dist(X: np.ndarray) -> np.ndarray:
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    d = 1.0 - Xn @ Xn.T
    np.fill_diagonal(d, 0.0)
    return np.maximum(d, 0.0)


def mutual_proximity(D: np.ndarray) -> np.ndarray:
    """Empirical (rank-based) mutual proximity secondary distance.

    MP(i,j) = 1 - P(d_i,rand > d_ij) * P(d_j,rand > d_ji); estimated from row ranks."""
    n = D.shape[0]
    ranks = np.argsort(np.argsort(D, axis=1), axis=1).astype(np.float64)  # 0..n-1 per row
    p_gt = 1.0 - ranks / (n - 1)          # fraction of row entries larger than d_ij
    mp = 1.0 - p_gt * p_gt.T
    np.fill_diagonal(mp, 0.0)
    return mp


def local_scaling(D: np.ndarray, k: int = 10) -> np.ndarray:
    """Zelnik-Manor local scaling: d' = 1 - exp(-d^2 / (sigma_i * sigma_j))."""
    part = np.partition(D + np.eye(len(D)) * D.max(), k, axis=1)
    sigma = np.maximum(part[:, k], 1e-12)
    ls = 1.0 - np.exp(-(D ** 2) / np.outer(sigma, sigma))
    np.fill_diagonal(ls, 0.0)
    return ls


def _knn_from_dense(D: np.ndarray, k: int):
    idx = np.argsort(D, axis=1)[:, 1:k + 1]
    dist = np.take_along_axis(D, idx, axis=1)
    return idx, dist


def secondary_retest(X: np.ndarray, k: int = 20, ls_k: int = 10) -> dict:
    """Hubness skew + TwoNN ID + dip before/after MP and LS on a sample matrix."""
    import sys
    sys.path.insert(0, os.path.join(iio._REPO, "graph_pipeline"))
    import rigor
    from scipy.stats import skew
    out = {}
    D0 = pairwise_cosine_dist(np.asarray(X, dtype=np.float64))
    n = len(D0)
    for name, D in (("primary", D0), ("mutual_proximity", mutual_proximity(D0)),
                    ("local_scaling", local_scaling(D0, k=ls_k))):
        idx, dist = _knn_from_dense(D, k)
        nk = np.bincount(idx.ravel(), minlength=n)
        r1 = np.maximum(dist[:, 0], 1e-15)
        r2 = np.maximum(dist[:, 1], 1e-15)
        twonn = rigor.twonn_from_neighbor_distances(r1, r2)
        tri = D[np.triu_indices(n, 1)]
        samp = np.random.default_rng(0).choice(tri, size=min(20_000, len(tri)),
                                               replace=False)
        dip_p = rigor.dip_test_pvalue(samp)  # {dip, pvalue} or None (dep-guarded)
        out[name] = {
            "skewness_nk": float(skew(nk)),
            "antihub_frac": float((nk == 0).mean()),
            "twonn_id": float(twonn) if np.isfinite(twonn) else None,
            "dip_pvalue_distances": None if dip_p is None else float(dip_p["pvalue"]),
        }
    out["skew_reduction_mp"] = out["primary"]["skewness_nk"] - \
        out["mutual_proximity"]["skewness_nk"]
    out["skew_reduction_ls"] = out["primary"]["skewness_nk"] - \
        out["local_scaling"]["skewness_nk"]
    return out


# ---------------------------------------------------------------------------
# Run + selftest
# ---------------------------------------------------------------------------
def run(args) -> int:
    variant = args.variant
    tag = args.tag or iio.native_tag(variant)
    nbrs, _ = iio.knn_arrays(variant, k=args.k, tag=tag)
    print(f"[hubness] N_k pass over {nbrs.shape} ({variant}/{tag})", flush=True)
    nk = nk_counts(nbrs, k=args.k)
    stats = {"variant": variant, "tag": tag, **hubness_stats(nk, args.k)}
    if args.retest_sample:
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(nbrs.shape[0], size=args.retest_sample, replace=False))
        X = iio.load_rows(variant, idx)
        stats["secondary_retest"] = secondary_retest(X, k=min(20, args.k))
    d = os.path.join(iio.out_dir(variant), "interrogation")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"hubness_{tag}_k{args.k}.json")
    with open(out, "w") as f:
        json.dump(stats, f, indent=1)
    if args.save_nk:
        np.save(os.path.join(d, f"nk_{tag}_k{args.k}.npy"), nk)
    print(f"[hubness] wrote {out}: skew={stats['skewness_nk']:.3f} "
          f"antihubs={stats['antihub_frac']:.4f}", flush=True)
    return 0


def _selftest() -> int:
    print("[selftest] hubness.py")
    rng = np.random.default_rng(0)
    # int64 accumulation + bounds guard
    nbrs = rng.integers(0, 1000, size=(1000, 10))
    nk = nk_counts(nbrs)
    assert nk.dtype == np.int64 and nk.sum() == nbrs.size
    try:
        bad = nbrs.copy(); bad[0, 0] = 5000
        nk_counts(bad)
        raise AssertionError("out-of-range neighbor id did not raise")
    except ValueError:
        pass
    st = hubness_stats(nk, 10)
    assert set(st) >= {"skewness_nk", "antihubs_nk0", "hubs_nk_ge_2k", "gini_nk"}

    # high-D data hubs; MP/LS reduce the skew; low-D data barely skewed
    n, k = 1200, 15
    X_hi = rng.standard_normal((n, 100))
    X_lo = rng.standard_normal((n, 3))
    res_hi = secondary_retest(X_hi, k=k)
    res_lo = secondary_retest(X_lo, k=k)
    assert res_hi["primary"]["skewness_nk"] > res_lo["primary"]["skewness_nk"], \
        (res_hi["primary"], res_lo["primary"])
    assert res_hi["skew_reduction_mp"] > 0, res_hi
    assert res_hi["mutual_proximity"]["skewness_nk"] < res_hi["primary"]["skewness_nk"]
    # TwoNN should read roughly the right order (3-d vs high-d)
    assert res_lo["primary"]["twonn_id"] < res_hi["primary"]["twonn_id"]
    assert 1.5 < res_lo["primary"]["twonn_id"] < 6.0, res_lo["primary"]
    # secondary distances are valid dissimilarities
    D = pairwise_cosine_dist(X_lo)
    mp = mutual_proximity(D)
    ls = local_scaling(D)
    for M in (mp, ls):
        assert np.allclose(np.diag(M), 0) and (M >= -1e-12).all() and (M <= 1 + 1e-9).all()
    print("[selftest] hubness.py OK "
          f"(hi-D skew {res_hi['primary']['skewness_nk']:.2f} -> "
          f"MP {res_hi['mutual_proximity']['skewness_nk']:.2f}; "
          f"lo-D skew {res_lo['primary']['skewness_nk']:.2f})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--variant", default="7b")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--retest-sample", type=int, default=8000,
                    help="rows for the secondary-distance re-test (0 = skip)")
    ap.add_argument("--save-nk", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
