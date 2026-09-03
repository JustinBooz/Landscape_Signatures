"""
s09 GPU MST stage  (runs in rapids_umap — cuGraph)
==================================================
The bottleneck of full-data HDBSCAN-on-the-kNN-graph is the minimum spanning tree
of the mutual-reachability graph. This stage does exactly that ON THE GPU and writes
the (tiny) sorted MST so the cheap condense/extract can run on CPU (baukultur_vpr,
where the `hdbscan` package lives — it is NOT in rapids_umap).

Given the s04 kNN for a tag and a min_samples value:
  1. core distance κ_ms(i) = i's ms-th nearest-neighbor distance (Euclidean-on-sphere).
  2. mutual reachability d_mr(i,j) = max(κ_ms(i), κ_ms(j), d(i,j)) on each kNN edge.
  3. bridge disconnected components (high-weight edges) so the MST spans all 7.2M.
  4. cuGraph minimum_spanning_tree (Borůvka, GPU).
  5. save the MST as a sorted (n-1, 3) [a, b, dist] array for hdbscan's linkage.

FULL-DATA, no subsample, no PCA — reuses the canonical s04 kNN.

Usage (driven by s09_hdbscan_aux):
  conda run -n rapids_umap python s09_gpu_mst.py --tag native4096 --k 100 --min-samples 50 --out <mst.npy>
"""

import os
import sys
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

CH = 500_000


def _core_distances(sim, n, k, ms):
    """κ_ms(i): i's ms-th smallest non-self distance, from s04 IP similarities."""
    core = np.empty(n, dtype=np.float32)
    for s in range(0, n, CH):
        e = min(s + CH, n)
        d = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.asarray(sim[s:e], np.float32)))
        d.sort(axis=1)                       # ascending; col 0 ≈ self (dist 0)
        core[s:e] = d[:, min(ms, k - 1)]     # ms-th neighbor distance
    return core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--min-samples", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()

    import cudf
    import cugraph
    import cupy as cp
    import rmm
    rmm.reinitialize(managed_memory=True)    # UVM headroom for the big edgelist

    nbr = np.load(config.knn_neighbors_path_tag(a.tag, a.k), mmap_mode="r")  # (n,k)
    sim = np.load(config.knn_distances_path_tag(a.tag, a.k), mmap_mode="r")  # (n,k) IP
    n, k = nbr.shape
    ms = min(a.min_samples, k - 1)
    print(f"[gpu-mst] tag={a.tag} k={k} min_samples={ms} n={n:,}", flush=True)

    # cuGraph edge machinery is int32-bound: > ~2.1B directed edges (13.8M x
    # k=200 = 2.76B) overflows it and the failure mode downstream is not a
    # clean error. Refuse loudly; k=100 is the pinned maximum feasible scale
    # (WSF_READINESS: s07i pinned --k 100 at M3).
    if n * k > np.iinfo(np.int32).max:
        raise SystemExit(
            f"[gpu-mst] {n:,} x k={k} = {n*k:,} directed edges exceeds int32 — "
            f"cuGraph cannot represent this edge list. Use the k=100 kNN graph "
            f"(HDBSCAN_KNN_K=100 / --k 100), the pinned maximum feasible scale.")
    # v2-scale caveat (2026-07): the guard above counts DIRECTED input edges, but an
    # internally SYMMETRIZED undirected edgelist is worst-case 2*n*k — over int32 at
    # 13.8M x k=100 (2.76B) and 17M x k=100 (3.39B), and both are ~2x beyond the
    # proven envelope (0.72B directed = 7.2M x k=100, every MST meta on disk). cuGraph's
    # int32 failure mode is silent garbage, not a clean error, so the MST result is
    # additionally n-1 edge-count-asserted below (tripping the CPU-Kruskal fallback).
    if 2 * n * k > np.iinfo(np.int32).max:
        print(f"[gpu-mst] WARNING: symmetrized worst-case edge count {2*n*k:,} exceeds "
              f"int32 (directed input {n*k:,} passes the guard) — beyond the proven "
              f"0.72B-edge envelope; relying on the n-1 MST edge assert + CPU fallback.",
              flush=True)

    core = _core_distances(sim, n, k, ms)

    # Mutual-reachability directed edges from the kNN (drop self + invalid).
    # Built CHUNKED into pre-counted arrays: the old whole-array path held
    # rows+cols+dist+keep+mr concurrently (~60 GB host at 13.8M x k=100);
    # chunking bounds the transients to one CH-row slab.
    n_keep = 0
    for s in range(0, n, CH):
        e = min(s + CH, n)
        nb = np.asarray(nbr[s:e], np.int64)
        rid = np.arange(s, e, dtype=np.int64)[:, None]
        n_keep += int(((nb >= 0) & (nb != rid)).sum())
    rows = np.empty(n_keep, dtype=np.int32)
    cols = np.empty(n_keep, dtype=np.int32)
    mr = np.empty(n_keep, dtype=np.float32)
    w = 0
    for s in range(0, n, CH):
        e = min(s + CH, n)
        nb = np.asarray(nbr[s:e], np.int64)
        rid = np.arange(s, e, dtype=np.int64)[:, None]
        keep = (nb >= 0) & (nb != rid)
        cnt = int(keep.sum())
        if cnt == 0:
            continue
        r_chunk = np.broadcast_to(rid, nb.shape)[keep].astype(np.int32)
        c_chunk = nb[keep].astype(np.int32)
        d_chunk = np.sqrt(np.maximum(
            0.0, 2.0 - 2.0 * np.asarray(sim[s:e], np.float32)))[keep]
        rows[w:w + cnt] = r_chunk
        cols[w:w + cnt] = c_chunk
        mr[w:w + cnt] = np.maximum(
            np.maximum(core[r_chunk], core[c_chunk]), d_chunk)
        w += cnt
    assert w == n_keep
    print(f"[gpu-mst] {mr.size:,} mutual-reachability edges built ({time.time()-t0:.0f}s)", flush=True)

    del core
    # cuGraph MST requires int32 vertices (int64 -> UNSUPPORTED_TYPE_COMBINATION) and the
    # weight column named 'weight'. Use FLOAT64 weights: the RAFT MST solver fails
    # ("invalid number of edges ... loss in precision") on float32 because mutual-
    # reachability has many TIED weights (hub points share a core distance). A tiny
    # deterministic per-edge jitter additionally breaks exact ties.
    # (rows/cols are already int32 from the chunked build above.)
    # Distinct per-edge jitter to break the exact ties (hub points share a core
    # distance; fp16-quantized distances collide) that crash the RAFT MST solver.
    # 2026-06-07 (vjepa2 ms=99/ms=0, "Number of edges found by MST is invalid ...
    # loss in precision"): the old step (1e-6/m ~ 1.4e-15) sat below RAFT's
    # effective tie resolution once the x10 bridge weights stretched the range.
    # Step 1e-13 separates ties robustly at float64 across the bridged range while
    # the max total perturbation (m * 1e-13 ~ 7e-5) stays ~10x below the fp16
    # distance quantum (~1e-3) — semantically negligible for HDBSCAN/H0, since tie
    # order among exactly-equal weights is arbitrary anyway.
    # Offset starts at 1, not 0: at ms=0 raw distances contain EXACT 0.0 weights
    # (fp16 twins), and scipy.sparse.csgraph treats zero entries as NON-edges — the
    # index-0 edge kept weight 0.0 and the CPU-fallback MST came up one edge short
    # of spanning (observed 2026-06-07, vjepa2 ms=0: 7215130 != n-1). Every weight
    # must be strictly positive.
    mr = mr.astype(np.float64) + (np.arange(mr.size, dtype=np.float64) + 1.0) * 1e-13
    gdf = cudf.DataFrame({"src": rows, "dst": cols, "weight": mr})
    big = float(mr.max()) * 10.0
    del rows, cols, mr
    G = cugraph.Graph(directed=False)
    G.from_cudf_edgelist(gdf, source="src", destination="dst", edge_attr="weight", renumber=False)

    # Bridge disconnected components so the MST spans ALL points (cuGraph MST of a
    # disconnected graph is a forest; HDBSCAN needs one tree). Connect each component's
    # representative to component 0's with a high-weight edge — a top-of-hierarchy merge.
    cc = cugraph.connected_components(G)            # columns: vertex, labels
    nlab = int(cc["labels"].nunique())
    n_components_raw = nlab                          # raw (pre-bridge) component count
    print(f"[gpu-mst] {nlab:,} connected components", flush=True)
    if nlab > 1:
        reps = cc.groupby("labels").min().reset_index()   # one vertex per component
        rv = reps["vertex"].astype("int32").to_cupy()
        bw = big + cp.arange(rv.size - 1, dtype=cp.float64) * 1e-6   # distinct bridge weights
        bdf = cudf.DataFrame({
            "src": rv[1:].astype(cp.int32),
            "dst": cp.full(int(rv.size - 1), int(rv[0].item()), dtype=cp.int32),
            "weight": bw})
        gdf = cudf.concat([gdf, bdf], ignore_index=True)
        G = cugraph.Graph(directed=False)
        G.from_cudf_edgelist(gdf, source="src", destination="dst", edge_attr="weight",
                             renumber=False)
        n2 = int(cugraph.connected_components(G)["labels"].nunique())
        print(f"[gpu-mst] bridged {nlab} -> {n2} components", flush=True)
        if n2 != 1:
            raise RuntimeError(f"bridging failed: still {n2} components")
    try:
        mst = cugraph.minimum_spanning_tree(G)
        el = mst.view_edge_list().sort_values("weight")
        # A spanning tree of the (bridged, connected) graph has EXACTLY n-1 edges.
        # Any other count means the edge machinery corrupted (the int32 overflow
        # symptom at v2 scale, see the 2*n*k warning above) — raise into the CPU
        # fallback rather than hand downstream a wrong barcode/hierarchy.
        if len(el) != n - 1:
            raise RuntimeError(
                f"GPU MST returned {len(el):,} edges != n-1 = {n-1:,} — suspected "
                f"int32 edge-count overflow at {n:,} x k={k} (directed {n*k:,}, "
                f"symmetrized worst-case {2*n*k:,})")
        arr = np.empty((len(el), 3), dtype=np.float64)
        arr[:, 0] = el["src"].to_numpy()
        arr[:, 1] = el["dst"].to_numpy()
        arr[:, 2] = el["weight"].to_numpy()
        del gdf
    except RuntimeError as e:
        # RAFT can still reject pathological tie structure; fall back to scipy's
        # CPU Kruskal on the IDENTICAL (jittered + bridged) edge list — same graph,
        # same semantics, ~10-30 min at ~7e8 edges (added 2026-06-07).
        print(f"[gpu-mst] cuGraph MST failed ({e}) — scipy CPU fallback…", flush=True)
        mst = el = None            # drop any partial GPU MST result (n-1 assert path)
        del G
        import scipy.sparse as sp
        from scipy.sparse.csgraph import minimum_spanning_tree as cpu_mst
        # Peak-RAM discipline (v2 scale: 1.38B edges at 13.8M / 1.70B at 17M, k=100):
        # u/v STAY int32 (vertex ids < ~17M) and the post-sort reindex is SEQUENTIAL
        # with del — the old int64-everything simultaneous tuple fancy-index held
        # ~9 full-edge 8-byte arrays at once (~99 GB at 13.8M, ~122 GB at 17M,
        # over the 125 GB box); this path peaks ~55/68 GB instead.
        src = gdf["src"].to_numpy()          # int32
        dst = gdf["dst"].to_numpy()          # int32
        w = gdf["weight"].to_numpy()         # float64
        del gdf
        u = np.minimum(src, dst); v = np.maximum(src, dst)
        del src, dst
        # canonical dedup (the kNN list carries both directions): min weight per pair
        key = u.astype(np.int64) * np.int64(n) + v
        order = np.argsort(key, kind="stable")
        key = key[order]
        u = u[order]
        v = v[order]
        w = w[order]
        del order
        first = np.ones(key.size, bool); first[1:] = key[1:] != key[:-1]
        starts = np.flatnonzero(first)
        wmin = np.minimum.reduceat(w, starts)
        u, v = u[first], v[first]
        del key, w, first, starts
        T = cpu_mst(sp.coo_matrix((wmin, (u, v)), shape=(n, n)).tocsr()).tocoo()
        del u, v, wmin
        arr = np.empty((T.nnz, 3), dtype=np.float64)
        arr[:, 0] = T.row; arr[:, 1] = T.col; arr[:, 2] = T.data
        arr = arr[np.argsort(arr[:, 2])]
        if arr.shape[0] != n - 1:
            raise RuntimeError(f"CPU-fallback MST has {arr.shape[0]} edges != n-1={n-1}")
    np.save(a.out + ".tmp.npy", arr)
    os.replace(a.out + ".tmp.npy", a.out)
    # Sidecar metadata so callers (e.g. s07i persistent homology) can reuse the GPU
    # run's raw connected-component count without re-running scipy CC on the huge graph.
    import json
    with open(a.out + ".meta.json", "w") as f:
        json.dump({"n": int(n), "n_components_raw": int(n_components_raw),
                   "tag": a.tag, "k": int(k), "min_samples": int(ms)}, f)
    print(f"[gpu-mst] saved MST {arr.shape} to {a.out} ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
