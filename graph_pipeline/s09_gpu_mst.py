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

    core = _core_distances(sim, n, k, ms)

    # mutual-reachability directed edges from the kNN (drop self + invalid).
    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = np.asarray(nbr, np.int32).ravel()
    dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.asarray(sim, np.float32).ravel()))
    keep = (rows != cols) & (cols >= 0)
    rows, cols, dist = rows[keep], cols[keep], dist[keep]
    mr = np.maximum(np.maximum(core[rows], core[cols]), dist).astype(np.float32)
    print(f"[gpu-mst] {mr.size:,} mutual-reachability edges built ({time.time()-t0:.0f}s)", flush=True)

    # cuGraph MST requires int32 vertices (int64 -> UNSUPPORTED_TYPE_COMBINATION) and the
    # weight column named 'weight'. Use FLOAT64 weights: the RAFT MST solver fails
    # ("invalid number of edges ... loss in precision") on float32 because mutual-
    # reachability has many TIED weights (hub points share a core distance). A tiny
    # deterministic per-edge jitter additionally breaks exact ties.
    rows = rows.astype(np.int32); cols = cols.astype(np.int32)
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
    del dist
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
        del G
        import scipy.sparse as sp
        from scipy.sparse.csgraph import minimum_spanning_tree as cpu_mst
        src = gdf["src"].to_numpy().astype(np.int64)
        dst = gdf["dst"].to_numpy().astype(np.int64)
        w = gdf["weight"].to_numpy()
        del gdf
        u = np.minimum(src, dst); v = np.maximum(src, dst)
        del src, dst
        # canonical dedup (the kNN list carries both directions): min weight per pair
        key = u * np.int64(n) + v
        order = np.argsort(key, kind="stable")
        key, u, v, w = key[order], u[order], v[order], w[order]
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
