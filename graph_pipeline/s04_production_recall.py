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


def _exact_topk_chunked(base, queries, k, chunk=100_000):
    """Exact top-k (cosine) of queries vs the full base, base scanned in chunks.

    `base` may be the raw reduced MEMMAP (un-normalized, float16 for native
    tags): each chunk is cast to float32 and L2-normalized in place, so the full
    base is never materialized (21M x 4096 f32 would be ~344 GB). Peak RAM =
    one f32 chunk + the (nq, chunk) sims + its argpartition indices — ~4.5 GB
    at chunk=100k / d=4096 / nq=2000. `queries` must already be float32 and
    L2-normalized. Returns (n_query, k) neighbor indices, similarity-sorted.
    """
    nq = queries.shape[0]
    nb = base.shape[0]
    best_idx = np.full((nq, k), -1, dtype=np.int64)
    best_sim = np.full((nq, k), -np.inf, dtype=np.float32)
    rows = np.arange(nq)[:, None]
    for s in range(0, nb, chunk):
        e = min(s + chunk, nb)
        # np.array(copy=True): when the reduced memmap is ALREADY float32
        # (pca*/umap*/pacmap* tags — config.load_reduced opens mode="r"),
        # ascontiguousarray returns an aliased READ-ONLY view and the in-place
        # normalize below raises "output array is read-only". Same trap + fix
        # as s04_faiss_knn._normed (fp16 native tags copied implicitly via the
        # dtype change, so this only bit the float32 paths).
        blk = np.array(base[s:e], dtype=np.float32, order="C", copy=True)
        blk /= np.maximum(np.linalg.norm(blk, axis=1, keepdims=True), 1e-12)
        sims = queries @ blk.T                     # (nq, e-s)
        # chunk-local top-k FIRST so the merge is over <=2k columns, never k+chunk
        kk = min(k, e - s)
        part = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        cand_sim = np.concatenate([best_sim, sims[rows, part]], axis=1)
        cand_idx = np.concatenate(
            [best_idx, (part + s).astype(np.int64)], axis=1)
        sel = np.argpartition(-cand_sim, k - 1, axis=1)[:, :k]
        best_sim = cand_sim[rows, sel]
        best_idx = cand_idx[rows, sel]
    # final sort within the kept k
    order = np.argsort(-best_sim, axis=1)
    return best_idx[np.arange(nq)[:, None], order]


def _drop_self(rows, q_idx, k):
    """Per row, remove the query's OWN index wherever it sits, keep the first
    k survivors. Production neighbor files retain self (queries are index
    members; typically column 0 but exact-duplicate ties can rank a twin
    above self, so drop by VALUE, not position). Give `rows` >= k+1 columns
    so k columns survive when self is present. Returns a list of 1-D arrays."""
    return [row[row != q][:k] for row, q in zip(np.asarray(rows), np.asarray(q_idx))]


def run(n_query=2000, seed=None, chunk=100_000):
    seed = config.RANDOM_STATE if seed is None else seed
    tag = config.active_reduction_tag()
    red = config.load_reduced(tag, mode="r")
    n, d = red.shape
    print(f"[recall] tag={tag} base={n:,}x{d}")

    rng = np.random.default_rng(seed)
    q_idx = np.sort(rng.choice(n, min(n_query, n), replace=False))
    # gather ONLY the query rows; the base stays a memmap, streamed + normalized
    # per chunk inside _exact_topk_chunked (never materialized).
    queries = np.ascontiguousarray(red[q_idx], dtype=np.float32)
    queries /= np.maximum(np.linalg.norm(queries, axis=1, keepdims=True),
                          1e-12)                   # match s04's normalize-then-IP

    kmax = max(config.KNN_K_VALUES)
    print(f"[recall] exact top-{kmax} for {len(q_idx):,} queries (chunked brute force)...")
    exact = _drop_self(_exact_topk_chunked(red, queries, kmax + 1, chunk=chunk),
                       q_idx, kmax)

    rows = []
    avail = [kk for kk in sorted(config.KNN_K_VALUES)
             if os.path.exists(config.knn_neighbors_path_tag(tag, kk))]
    for k in [kk for kk in (10, 50, 100) if kk <= kmax]:
        # Production files retain SELF as a column (queries are index members),
        # so a k-column file holds only k-1 true neighbors — comparing its raw
        # first k columns caps recall@k at (k-1)/k and makes the nprobe
        # advisory below fire even on a perfect index. Prefer the smallest
        # saved file with > k columns (per-k files are prefixes of the same
        # search: sharded path saves best_idx[:, :k]; the IVF path re-searches
        # the same index/nprobe, prefix-consistent), drop self by value, keep
        # the first k — honest recall@k over k true neighbors.
        use_k = next((a for a in avail if a > k),
                     next((a for a in avail if a >= k), None))
        if use_k is None:
            print(f"[recall] no saved neighbors with >= {k} columns; skip k={k}")
            continue
        npath = config.knn_neighbors_path_tag(tag, use_k)
        if use_k <= k:
            print(f"[recall] note: only the k={use_k} file exists; after "
                  f"self-exclusion recall@{k} is capped at {(k - 1)}/{k} on "
                  f"self-containing rows")
        prod = _drop_self(np.load(npath, mmap_mode="r")[q_idx][:, :k + 1],
                          q_idx, k)
        rec = np.array([len(set(exact[i][:k]) & set(prod[i])) / k
                        for i in range(len(q_idx))])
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


def _selftest():
    """Synthetic-memmap certification: the streamed path must reproduce the
    pre-fix materialize-everything path EXACTLY (tie-free random data; ragged
    final chunk, single-chunk, and chunk=1 all exercised)."""
    import tempfile
    rng = np.random.default_rng(0)
    n, d, k, nq = 3000, 32, 17, 64
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "reduced.mmap")
        mm = np.memmap(path, dtype=np.float16, mode="w+", shape=(n, d))
        mm[:] = rng.standard_normal((n, d)).astype(np.float16)
        mm.flush()
        mm = np.memmap(path, dtype=np.float16, mode="r", shape=(n, d))

        # naive path (pre-fix semantics): materialize + normalize + full argsort
        base = np.array(mm, dtype=np.float32)
        base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
        q_idx = np.sort(rng.choice(n, nq, replace=False))
        q_naive = base[q_idx]
        naive = np.argsort(-(q_naive @ base.T), axis=1)[:, :k]

        # streamed path (the fixed semantics)
        q_stream = np.ascontiguousarray(mm[q_idx], dtype=np.float32)
        q_stream /= np.maximum(
            np.linalg.norm(q_stream, axis=1, keepdims=True), 1e-12)
        assert np.array_equal(q_naive, q_stream), "query normalization diverged"
        for chunk in (n + 1, 1024, 613, 1):
            got = _exact_topk_chunked(mm, q_stream, k, chunk=chunk)
            assert np.array_equal(got, naive), f"top-k mismatch at chunk={chunk}"

        # float32 READ-ONLY memmap (the pca*/umap*/pacmap* tag class opened by
        # config.load_reduced(mode="r")): ascontiguousarray would alias the
        # read-only slice and the in-place normalize would raise "output array
        # is read-only" — certify the copy=True path on this dtype too.
        path32 = os.path.join(td, "reduced32.mmap")
        mm32 = np.memmap(path32, dtype=np.float32, mode="w+", shape=(n, d))
        mm32[:] = rng.standard_normal((n, d)).astype(np.float32)
        mm32.flush()
        mm32 = np.memmap(path32, dtype=np.float32, mode="r", shape=(n, d))
        assert not mm32.flags.writeable, "f32 memmap unexpectedly writable"
        base32 = np.array(mm32, dtype=np.float32)
        base32 /= np.maximum(np.linalg.norm(base32, axis=1, keepdims=True), 1e-12)
        q32 = np.array(mm32[q_idx], dtype=np.float32, copy=True)
        q32 /= np.maximum(np.linalg.norm(q32, axis=1, keepdims=True), 1e-12)
        naive32 = np.argsort(-(q32 @ base32.T), axis=1)[:, :k]
        for chunk in (n + 1, 613):
            got = _exact_topk_chunked(mm32, q32, k, chunk=chunk)
            assert np.array_equal(got, naive32), \
                f"f32 read-only top-k mismatch at chunk={chunk}"

    # self-exclusion helper: self at col 0 (the production norm), self absent
    # (exact-duplicate tie displaced it), self mid-row (exact-side tie order).
    rows = np.array([[7, 1, 2, 3], [9, 8, 5, 4], [1, 6, 0, 2]])
    got = _drop_self(rows, np.array([7, 6, 0]), 3)
    want = [[1, 2, 3], [9, 8, 5], [1, 6, 2]]
    assert [list(map(int, g)) for g in got] == want, f"_drop_self wrong: {got}"

    print(f"[recall] selftest OK: streamed == naive (n={n}, d={d}, k={k}, "
          f"chunks tried: {n + 1}/1024/613/1; f32 read-only memmap OK; "
          f"self-exclusion OK)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-query", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=100_000,
                    help="base rows per brute-force block (bounds peak RAM)")
    ap.add_argument("--selftest", action="store_true",
                    help="synthetic-memmap check: streamed == naive, then exit")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
        sys.exit(0)
    run(n_query=args.n_query, seed=args.seed, chunk=args.chunk)
