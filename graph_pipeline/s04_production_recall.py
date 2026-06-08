"""
Step 04 (recall): Production-Index Recall vs Exact kNN  (standalone)
=====================================================================
Measures the recall of the ACTUAL saved production neighbors (the IVFFlat index's
output that the graph is built from) against exact brute-force kNN — the thing the
in-step diagnostic in s04 explicitly does NOT measure (it builds a different,
smaller IVF on a 100k sample). Approximate-kNN errors propagate directly into the
SNN-Jaccard graph and thus into the communities, so the production recall is the
number that licenses trusting the graph.

Method: take a bounded query sample, compute their EXACT top-k against the full
reduced base by chunked brute force (same L2-normalized cosine s04 uses), and
compare to the saved neighbors_k*.npy. Bounded by the query count, so it is far
cheaper than re-searching all 7.2M — but it still scans the base, so run it when
the GPU/CPU is free.

    conda run -n baukultur_vpr python -m s04_production_recall --n-query 2000
Output: faiss_production_recall.csv  (recall@{10,50,100} for the active tag).
"""

from __future__ import annotations

import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def _exact_topk_chunked(base, queries, k, chunk=200_000):
    """Exact top-k (cosine) of queries vs the full base, base scanned in chunks.

    base, queries assumed L2-normalized. Returns (n_query, k) neighbor indices.
    Maintains a running top-k across chunks without materializing the full
    (n_query x n_base) score matrix.
    """
    nq = queries.shape[0]
    nb = base.shape[0]
    best_idx = np.full((nq, k), -1, dtype=np.int64)
    best_sim = np.full((nq, k), -np.inf, dtype=np.float32)
    for s in range(0, nb, chunk):
        e = min(s + chunk, nb)
        blk = np.ascontiguousarray(base[s:e], dtype=np.float32)
        sims = queries @ blk.T                     # (nq, e-s)
        # merge this chunk's local top-k with the running top-k
        cand_sim = np.concatenate([best_sim, sims], axis=1)
        cand_idx = np.concatenate(
            [best_idx, np.broadcast_to(np.arange(s, e), (nq, e - s))], axis=1)
        part = np.argpartition(-cand_sim, k, axis=1)[:, :k]
        rows = np.arange(nq)[:, None]
        best_sim = cand_sim[rows, part]
        best_idx = cand_idx[rows, part]
    # final sort within the kept k
    order = np.argsort(-best_sim, axis=1)
    return best_idx[np.arange(nq)[:, None], order]


def run(n_query=2000, seed=None):
    seed = config.RANDOM_STATE if seed is None else seed
    tag = config.active_reduction_tag()
    red = config.load_reduced(tag, mode="r")
    n, d = red.shape
    print(f"[recall] tag={tag} base={n:,}x{d}")

    base = np.array(red, dtype=np.float32)
    norms = np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    base /= norms                                  # match s04's normalize-then-IP

    rng = np.random.default_rng(seed)
    q_idx = np.sort(rng.choice(n, min(n_query, n), replace=False))
    queries = base[q_idx]

    kmax = max(config.KNN_K_VALUES)
    print(f"[recall] exact top-{kmax} for {len(q_idx):,} queries (chunked brute force)...")
    exact = _exact_topk_chunked(base, queries, kmax + 1)[:, 1:]  # drop self

    rows = []
    for k in [kk for kk in (10, 50, 100) if kk <= kmax]:
        npath = config.knn_neighbors_path_tag(tag, k if k in config.KNN_K_VALUES else kmax)
        # production neighbors were saved per-k; prefer the exact k file if present.
        kfile = config.knn_neighbors_path_tag(tag, k)
        use_k = k if os.path.exists(kfile) else kmax
        npath = config.knn_neighbors_path_tag(tag, use_k)
        if not os.path.exists(npath):
            print(f"[recall] no saved neighbors for k={use_k}; skip k={k}")
            continue
        prod = np.load(npath, mmap_mode="r")[q_idx][:, :k]
        rec = np.array([len(set(exact[i, :k]) & set(prod[i])) / k for i in range(len(q_idx))])
        rows.append({"reduction": tag, "k": k, "from_k_file": use_k,
                     "nlist": config.FAISS_NLIST, "nprobe": config.FAISS_NPROBE,
                     "mean_recall": float(rec.mean()),
                     "median_recall": float(np.median(rec)),
                     "p10_recall": float(np.percentile(rec, 10)),
                     "n_query": int(len(q_idx))})
        print(f"[recall] PRODUCTION recall@{k}: mean={rec.mean():.4f} "
              f"(nprobe={config.FAISS_NPROBE}/nlist={config.FAISS_NLIST})")

    if rows:
        out = config.production_recall_path()
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"[recall] wrote {out}")
        print("[recall] If mean recall < ~0.95, raise FAISS_NPROBE and re-run s04 "
              "before trusting the graph.")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-query", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    run(n_query=args.n_query, seed=args.seed)
