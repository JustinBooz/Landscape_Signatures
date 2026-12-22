"""
Parallel Leiden Runner — Runs multiple resolution/seed combos simultaneously.
Each worker loads the graph ONCE and runs multiple Leiden calls sequentially.
Skips existing checkpoints. Uses multiprocessing to saturate CPU cores.
Retries segfaulted runs with reduced n_iterations (two-tier cascade).

Optimizations vs naive approach:
  - Group-aware batching: 9 snn_jaccard jobs → 3 workers × 3 jobs each
    instead of 9 workers × 1 job each. Cuts graph loads from 9 to 3.
  - Staggered launches: 3-second delay between worker starts to avoid
    simultaneous igraph conversion memory spikes.
  - Per-run 45-minute timeout to prevent infinite hangs.
"""

import os
import sys
import time
import numpy as np
import scipy.sparse as sp
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

try:
    import cugraph
    import cudf
    import cupy as cp
    HAS_GPU = True
except ImportError:
    HAS_GPU = False

logger = config.setup_logging("leiden_parallel")

# Reference configuration — single source of truth lives in config.py.
# Re-exported here so existing `from leiden_parallel import REF_*` imports keep
# working.
from config import REF_PCA, REF_K, REF_GRAPH, REF_RES, REF_SEED


def _should_prune(n_edges):
    """Whether to apply weak-edge pruning, identically on the GPU and CPU paths.

    PRUNE_ALWAYS=True prunes every graph at config.PRUNE_JACCARD_MIN (consistent
    across all k — the methodologically clean choice for the k-stability
    comparison). Otherwise pruning is the legacy memory-driven rule (only graphs
    above PRUNE_EDGE_THRESHOLD), preserved as the default to avoid silently
    changing existing results.
    """
    return bool(config.PRUNE_ALWAYS) or n_edges > config.PRUNE_EDGE_THRESHOLD

# Active reduction tag (env REDUCTION_TAG, else f"pca{selected_dim}"). When unset
# this is "pca{REF_PCA}" so the legacy PCA job grid is reproduced exactly.
ACTIVE_TAG = config.active_reduction_tag()

# Fractional grid based on the reference configuration
JOBS = []

if config.reference_only():
    # Fast DR-comparison sweep: only the single reference clustering per tag.
    JOBS.append((ACTIVE_TAG, REF_K, REF_GRAPH, REF_RES, REF_SEED))
elif config.lean_comparison():
    # Lean benchmark sweep: the reference config across the seed grid only (no
    # k/graph/resolution perturbations) — exactly what s07f/s07e consume per tag
    # (reference labeling + seed-ARI). Full grid is run for the canonical winner.
    for seed in [REF_SEED, 1, 2, 3, 4]:
        JOBS.append((ACTIVE_TAG, REF_K, REF_GRAPH, REF_RES, seed))
else:
    # 1. Seed perturbations (reference parameters, varying seed)
    for seed in [REF_SEED, 1, 2, 3, 4]:
        JOBS.append((ACTIVE_TAG, REF_K, REF_GRAPH, REF_RES, seed))

    # 2. k perturbations (reference seed, varying k)
    for k in [50, 200]:
        JOBS.append((ACTIVE_TAG, k, REF_GRAPH, REF_RES, REF_SEED))

    # 3. Graph perturbations (reference seed, varying graph)
    for g in ['mutual', 'mutual_snn_jaccard']:
        JOBS.append((ACTIVE_TAG, REF_K, g, REF_RES, REF_SEED))

    # 4. Resolution perturbations (reference seed, varying resolution)
    for res in [0.25, 0.5, 2.0, 4.0]:
        JOBS.append((ACTIVE_TAG, REF_K, REF_GRAPH, res, REF_SEED))

# Note: 'mutual_knn' from instructions matches our 'mutual' string in config

# Concurrent worker count — sourced from config.LEIDEN_MAX_PARALLEL
MAX_PARALLEL = config.LEIDEN_MAX_PARALLEL

# Maximum Leiden runs per worker (higher = fewer graph loads, lower parallelism)
MAX_RUNS_PER_WORKER = 3

# Per-run timeout in minutes. The k=200 SNN graph is much larger than the
# reference graph, so a 45-minute cap can kill a valid run before convergence.
RUN_TIMEOUT_MIN = 720

# Above this size, constructing rows/cols arrays manually is too memory hungry.
# Let python-igraph convert directly from the scipy sparse matrix instead.
SPARSE_ADJACENCY_CONVERSION_NNZ = 1_000_000_000


try:
    import numba
except ImportError:  # pragma: no cover - numba is present in the pipeline env
    numba = None


if numba is not None:
    # thr semantics (identical to the COO-path pruning): thr <= 0 -> keep every
    # stored nonzero; thr > 0 -> keep only weights >= thr (mirrors
    # `coo.data >= config.PRUNE_JACCARD_MIN`).
    @numba.njit
    def _count_upper_nonzero(indptr, indices, data, counts, thr):
        n = len(indptr) - 1
        for i in range(n):
            c = 0
            for p in range(indptr[i], indptr[i + 1]):
                v = data[p]
                if indices[p] > i and v != 0 and (thr <= 0.0 or v >= thr):
                    c += 1
            counts[i] = c

    @numba.njit(parallel=True)
    def _fill_upper_edges(indptr, indices, data, offsets, edges, weights, thr):
        n = len(indptr) - 1
        for i in numba.prange(n):
            out = offsets[i]
            for p in range(indptr[i], indptr[i + 1]):
                j = indices[p]
                v = data[p]
                if j > i and v != 0 and (thr <= 0.0 or v >= thr):
                    edges[out, 0] = i
                    edges[out, 1] = j
                    weights[out] = v
                    out += 1


def _run_one_leiden(res, seed, graph_path, tag, k, graph_type, n_iterations=-1):
    """Run a single Leiden community detection in its own process.
    Convenience wrapper around _run_multi_leiden for retries."""
    _run_multi_leiden([(res, seed)], graph_path, tag, k, graph_type, n_iterations)


def _large_csr_to_igraph_upper(mat):
    """Build an igraph graph from only the nonzero upper triangle of a huge CSR.

    This avoids scipy COO conversion on the full symmetric matrix (the COO path
    duplicates row+col+data — for the k=200 SNN graph with >2.2B stored entries
    that is the CPU-path peak; the upper-triangle fill halves it). Applies the
    SAME pruning rule as the COO path via _should_prune/PRUNE_JACCARD_MIN.

    Returns (g, weight_array): an UNWEIGHTED igraph Graph plus a separate
    float64 weight array aligned with g.es — the memory-lean convention the
    COO path uses (no g.es['weight'] attribute; pass weights= to leidenalg).
    """
    if numba is None:
        raise RuntimeError("numba is required for large CSR conversion")

    import igraph as ig
    import gc

    n = mat.shape[0]
    counts = np.empty(n, dtype=np.int64)
    print("  [worker] Counting upper-triangle nonzero edges...", flush=True)
    _count_upper_nonzero(mat.indptr, mat.indices, mat.data, counts, -1.0)
    m = int(counts.sum())
    print(f"  [worker] Upper-triangle edge count: {m:,}", flush=True)

    thr = -1.0
    if _should_prune(m):
        thr = float(config.PRUNE_JACCARD_MIN)
        print(f"  [worker] Pruning weak edges with weight < {thr} "
              f"(PRUNE_ALWAYS={config.PRUNE_ALWAYS})...", flush=True)
        _count_upper_nonzero(mat.indptr, mat.indices, mat.data, counts, thr)
        m = int(counts.sum())
        print(f"  [worker] New pruned edge count: {m:,}", flush=True)

    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])

    edges = np.empty((m, 2), dtype=np.int32)
    weights = np.empty(m, dtype=np.float32)
    print("  [worker] Materializing upper-triangle edges...", flush=True)
    _fill_upper_edges(mat.indptr, mat.indices, mat.data, offsets, edges,
                      weights, thr)
    del counts, offsets, mat
    gc.collect()

    print("  [worker] Constructing igraph from upper-triangle edges...", flush=True)
    g = ig.Graph(n=n, edges=edges, directed=False)
    weight_array = weights.astype(np.float64)
    del edges, weights
    gc.collect()
    return g, weight_array


def _run_multi_leiden(runs, graph_path, tag, k, graph_type, n_iterations=-1):
    """Load graph ONCE, then run multiple (res, seed) Leiden calls sequentially.

    This is the key optimization: for 9 snn_jaccard jobs, instead of loading
    the 6 GB graph 9 times, we load it 2-3 times (across 2-3 workers).
    Each worker processes its assigned subset of (res, seed) pairs.

    Memory-lean conversion: builds an UNWEIGHTED igraph Graph and keeps
    weights as a separate numpy array. Weights are passed directly to
    leidenalg.find_partition(weights=array) instead of storing them as
    igraph edge attributes. This saves ~32 GB for k=200 graphs.
    """
    import json
    import signal
    import gc

    # Skip any runs that already have checkpoints
    actual_runs = []
    for res, seed in runs:
        out_path = config.leiden_labels_path_tag(tag, k, graph_type, res, seed)
        if os.path.exists(out_path):
            print(f"  [res={res}, seed={seed}] CHECKPOINT exists, skipping", flush=True)
        else:
            actual_runs.append((res, seed))

    if not actual_runs:
        return

    # Stat fingerprint of the input graph, recorded in every run's meta.json so
    # a resume can detect a swapped-at-same-N graph (B3 M-ladder staleness).
    graph_fp = config.pt_set_fingerprint([graph_path])

    if HAS_GPU:
        print(f"  [worker] Loading graph for {len(actual_runs)} runs on GPU... (cuGraph)", flush=True)
        t0 = time.time()
        import rmm
        rmm.reinitialize(managed_memory=True)
        # NOTE: do NOT re-import scipy.sparse here. A function-local
        # `import ... as sp` makes `sp` local to the WHOLE function, so the CPU
        # branch's sp.load_npz below would hit UnboundLocalError whenever
        # HAS_GPU is False (2026-06-05 synthetic-battery finding: every CPU
        # worker crashed and s06's phase-2 fallback silently recomputed the
        # runs without .meta.json). The module-level import (line 19) suffices.

        # Load scipy CSR matrix
        mat = sp.load_npz(graph_path)
        n = mat.shape[0]
        print(f"  [worker] CSR loaded: shape={mat.shape}, nnz={mat.nnz:,}", flush=True)
        
        # CSR -> COO
        coo = mat.tocoo()
        del mat
        gc.collect()
        
        # Upper-triangle mask and similarity threshold pruning
        mask = coo.row < coo.col
        n_edges = int(mask.sum())
        print(f"  [worker] Upper-tri edges: {n_edges:,}", flush=True)
        
        if _should_prune(n_edges):
            thr = config.PRUNE_JACCARD_MIN
            print(f"  [worker] Pruning weak edges with weight < {thr} "
                  f"(PRUNE_ALWAYS={config.PRUNE_ALWAYS})...", flush=True)
            mask = mask & (coo.data >= thr)
            n_edges = int(mask.sum())
            print(f"  [worker] New pruned edge count: {n_edges:,}", flush=True)

        # --- VRAM guard (config.GPU_LEIDEN_MAX_EDGES; see config.py) ---
        # Device peak is ~28-36 B/edge (cuDF edge frame + renumbered internal
        # graph coexist during from_cudf_edgelist); above the budget the rmm
        # managed pool oversubscribes into host RAM and the worker wedges.
        # Escalate the Jaccard floor (config-pinned, logged, recorded in
        # meta.json); if still over budget, fall back to the CPU igraph path.
        prune_escalated = False
        if n_edges > int(config.GPU_LEIDEN_MAX_EDGES):
            esc_thr = float(config.GPU_PRUNE_JACCARD_ESCALATED)
            print(f"  [worker] VRAM GUARD: {n_edges:,} post-prune edges exceed "
                  f"GPU_LEIDEN_MAX_EDGES={int(config.GPU_LEIDEN_MAX_EDGES):,} "
                  f"(est. device peak > VRAM). Escalating Jaccard floor to "
                  f"{esc_thr} (config.GPU_PRUNE_JACCARD_ESCALATED, GPU path "
                  f"only)...", flush=True)
            mask = mask & (coo.data >= esc_thr)
            n_edges = int(mask.sum())
            prune_escalated = True
            print(f"  [worker] Escalated pruned edge count: {n_edges:,}",
                  flush=True)
            if n_edges > int(config.GPU_LEIDEN_MAX_EDGES):
                print(f"  [worker] VRAM GUARD: still {n_edges:,} edges after "
                      f"escalation — GPU load would oversubscribe. Falling "
                      f"back to the CPU igraph path for this graph (standard "
                      f"prune rule; escalated floor NOT applied on CPU).",
                      flush=True)
                del coo, mask
                gc.collect()
                try:
                    import igraph  # noqa: F401
                    import leidenalg  # noqa: F401
                except ImportError as e:
                    print(f"  [worker] CPU fallback unavailable in this env "
                          f"({e}). Run this k via the CPU route (env with "
                          f"igraph+leidenalg, e.g. baukultur_vpr).", flush=True)
                    sys.exit(1)
                return _run_multi_leiden_cpu(actual_runs, graph_path, tag, k,
                                             graph_type, graph_fp, n_iterations)

        # Create cuDF DataFrame directly on GPU!
        df = cudf.DataFrame({
            'src': coo.row[mask].astype(np.int32),
            'dst': coo.col[mask].astype(np.int32),
            'weight': coo.data[mask].astype(np.float32)
        })
        del coo, mask
        gc.collect()
        
        # Construct cuGraph Graph with isolated vertices preserved
        vertices_series = cudf.Series(cp.arange(n, dtype=cp.int32))
        g_gpu = cugraph.Graph(directed=False)
        g_gpu.from_cudf_edgelist(
            df, 
            source='src', 
            destination='dst', 
            edge_attr='weight', 
            renumber=True,
            vertices=vertices_series
        )
        del df, vertices_series
        gc.collect()
        
        t_load = time.time() - t0
        print(f"  [worker] GPU Graph loaded ({t_load:.0f}s). Starting {len(actual_runs)} Leiden runs on GPU...", flush=True)
        
        failed = False
        parts = None  # keep the post-loop cleanup safe if no run assigns it
        for res, seed in actual_runs:
            out_path = config.leiden_labels_path_tag(tag, k, graph_type, res, seed)
            label = f"res={res}, seed={seed}"

            if os.path.exists(out_path):
                print(f"  [{label}] CHECKPOINT exists, skipping", flush=True)
                continue

            print(f"  [{label}] Running cuGraph Leiden...", flush=True)
            t1 = time.time()
            
            try:
                # Run cuGraph Leiden
                parts, modularity_score = cugraph.leiden(
                    g_gpu,
                    resolution=res,
                    max_iter=100,
                    random_state=seed
                )
                
                # Align labels via direct index writing
                labels = np.zeros(n, dtype=np.int32)
                vertex_ids = parts['vertex'].to_numpy().astype(np.int32)
                partition_ids = parts['partition'].to_numpy().astype(np.int32)
                labels[vertex_ids] = partition_ids
                
                n_comm = len(np.unique(labels))
                elapsed = time.time() - t1
                
                # Save label .npy atomically
                tmp_path = out_path + ".tmp.npy"
                np.save(tmp_path, labels)
                os.rename(tmp_path, out_path)
                
                # Compute metadata
                sizes = np.bincount(labels)
                singleton_count = int(np.sum(sizes == 1))
                largest_cluster_size = int(sizes.max())
                sorted_sizes = np.sort(sizes)[::-1]
                top10_percent = float(sorted_sizes[:10].sum() / n * 100) if len(sizes) >= 10 else 100.0
                
                meta = {
                    "reduction": tag, "pca_dim": config.dim_from_tag(tag),
                    "k": k, "graph_type": graph_type,
                    "resolution": res, "seed": seed,
                    "variant": config.VARIANT,
                    "num_clusters": n_comm, "singleton_count": singleton_count,
                    "largest_cluster_size": largest_cluster_size,
                    "percent_in_top10_clusters": top10_percent,
                    "modularity": float(modularity_score), "runtime_seconds": float(elapsed),
                    "graph_used": graph_path,
                    "input_fingerprint": graph_fp,
                }
                if prune_escalated:
                    # VRAM-guard provenance — present ONLY when the escalated
                    # floor was applied (v1-scale meta stays byte-identical).
                    meta["prune_jaccard_escalated"] = float(
                        config.GPU_PRUNE_JACCARD_ESCALATED)
                    meta["vram_guard"] = "escalated"
                meta_path = out_path.replace(".npy", ".meta.json")
                with open(meta_path + ".tmp", "w") as f:
                    json.dump(meta, f, indent=2)
                os.rename(meta_path + ".tmp", meta_path)
                
                print(
                    f"  [{label}] GPU DONE: {n_comm} communities, mod={modularity_score:.4f}, "
                    f"max={largest_cluster_size}, singletons={singleton_count}, "
                    f"top10%={top10_percent:.1f}%, time={elapsed:.0f}s",
                    flush=True
                )
            except Exception as e:
                print(f"  [{label}] GPU ERROR: {e}", flush=True)
                failed = True
                
        # Clean up GPU variables
        del g_gpu, parts
        gc.collect()

        if failed:
            sys.exit(1)
        return

    return _run_multi_leiden_cpu(actual_runs, graph_path, tag, k, graph_type,
                                 graph_fp, n_iterations)


def _run_multi_leiden_cpu(actual_runs, graph_path, tag, k, graph_type,
                          graph_fp, n_iterations=-1):
    """CPU (igraph + leidenalg) load-and-run path. Factored out of
    _run_multi_leiden verbatim (2026-07-17) so the GPU VRAM guard can fall
    back to it when a graph exceeds config.GPU_LEIDEN_MAX_EDGES even after
    the escalated prune. Behavior is byte-identical to the pre-refactor
    inline tail (standard _should_prune rule; NO escalated floor on CPU —
    host RAM, not VRAM, is the constraint here)."""
    import gc

    # Load and convert graph (the expensive part — done ONCE per worker)
    import igraph as ig
    import leidenalg
    t0 = time.time()
    iter_str = f"n_iter={n_iterations}" if n_iterations > 0 else "n_iter=∞"
    print(f"  [worker] Loading graph for {len(actual_runs)} runs... ({iter_str})", flush=True)

    # --- Lean CSR → igraph conversion ---
    # 1. Load CSR
    mat = sp.load_npz(graph_path)
    n = mat.shape[0]
    print(f"  [worker] CSR loaded: shape={mat.shape}, nnz={mat.nnz:,}", flush=True)

    if mat.nnz > SPARSE_ADJACENCY_CONVERSION_NNZ and numba is not None:
        # Huge graph: skip the COO conversion entirely — the numba upper-tri
        # converter reads the CSR in place (same pruning rule inside) and
        # halves the CPU-path peak vs duplicating row+col+data through COO.
        print(f"  [worker] nnz > {SPARSE_ADJACENCY_CONVERSION_NNZ:,} — using "
              f"numba upper-triangle converter (halves the conversion peak)",
              flush=True)
        g, weight_array = _large_csr_to_igraph_upper(mat)
        del mat
        gc.collect()

        t_load = time.time() - t0
        print(f"  [worker] Graph loaded ({t_load:.0f}s): {g.vcount():,} vertices, "
              f"{g.ecount():,} edges. Starting {len(actual_runs)} Leiden runs...",
              flush=True)
        return _run_leiden_loop(g, weight_array, actual_runs, graph_path, tag,
                                k, graph_type, graph_fp, n_iterations)

    coo = mat.tocoo()
    del mat
    gc.collect()

    # 2. Upper-triangle mask (avoid duplicate edges in symmetric matrix)
    mask = coo.row < coo.col
    n_edges = int(mask.sum())
    print(f"  [worker] Upper-tri edges: {n_edges:,}", flush=True)

    # Prune weak SNN-Jaccard edges — identical logic/threshold to the GPU path.
    if _should_prune(n_edges):
        thr = config.PRUNE_JACCARD_MIN
        print(f"  [worker] Pruning weak edges with weight < {thr} "
              f"(PRUNE_ALWAYS={config.PRUNE_ALWAYS})...", flush=True)
        mask = mask & (coo.data >= thr)
        n_edges = int(mask.sum())
        print(f"  [worker] New pruned edge count: {n_edges:,}", flush=True)

    # 3. Pre-allocate edges array and extract rows/columns directly to avoid intermediate copies
    edges = np.empty((n_edges, 2), dtype=np.int32)
    edges[:, 0] = coo.row[mask]
    edges[:, 1] = coo.col[mask]

    # 4. Extract weight array
    weight_array = coo.data[mask].astype(np.float64)

    # 5. Free coo and mask immediately
    del coo, mask
    gc.collect()

    # 6. Construct UNWEIGHTED igraph Graph (no g.es['weight'] — saves ~32 GB for k=200)
    g = ig.Graph(n=n, edges=edges, directed=False)
    del edges
    gc.collect()

    t_load = time.time() - t0
    print(f"  [worker] Graph loaded ({t_load:.0f}s): {g.vcount():,} vertices, "
          f"{g.ecount():,} edges. Starting {len(actual_runs)} Leiden runs...",
          flush=True)

    return _run_leiden_loop(g, weight_array, actual_runs, graph_path, tag, k,
                            graph_type, graph_fp, n_iterations)


def _run_leiden_loop(g, weight_array, actual_runs, graph_path, tag, k,
                     graph_type, graph_fp, n_iterations=-1):
    """CPU leidenalg run loop over (res, seed) pairs on an already-converted
    igraph Graph + separate weight array (shared by the COO and upper-tri
    conversion paths)."""
    import json
    import signal
    import leidenalg

    # Run each (res, seed) pair on the same graph
    failed = False
    for res, seed in actual_runs:
        out_path = config.leiden_labels_path_tag(tag, k, graph_type, res, seed)
        label = f"res={res}, seed={seed}"

        # Double-check checkpoint (another worker might have finished it)
        if os.path.exists(out_path):
            print(f"  [{label}] CHECKPOINT exists (written by another worker), skipping",
                  flush=True)
            continue

        print(f"  [{label}] Running Leiden...", flush=True)
        t1 = time.time()

        # Timeout protection
        def _timeout_handler(signum, frame):
            raise TimeoutError(f"Leiden run {label} exceeded {RUN_TIMEOUT_MIN}-minute timeout")

        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(RUN_TIMEOUT_MIN * 60)

        try:
            # Pass weight_array directly — no igraph edge attribute needed
            partition = leidenalg.find_partition(
                g, leidenalg.RBConfigurationVertexPartition,
                resolution_parameter=res,
                weights=weight_array,
                seed=seed,
                n_iterations=n_iterations,
            )

            labels = np.array(partition.membership, dtype=np.int32)
            mod = partition.modularity
            n_comm = len(set(labels))
            elapsed = time.time() - t1

            # Atomic save — labels
            tmp_path = out_path + ".tmp.npy"
            np.save(tmp_path, labels)
            os.rename(tmp_path, out_path)

            # Compute metadata
            sizes = np.bincount(labels)
            singleton_count = int(np.sum(sizes == 1))
            largest_cluster_size = int(sizes.max())
            sorted_sizes = np.sort(sizes)[::-1]
            n = len(labels)   # F39 (2026-09-26): was undefined in the worker; the meta was never written
            top10_percent = float(sorted_sizes[:10].sum() / n * 100) if len(sizes) >= 10 else 100.0

            meta = {
                "reduction": tag, "pca_dim": config.dim_from_tag(tag),
                "k": k, "graph_type": graph_type,
                "resolution": res, "seed": seed,
                "variant": config.VARIANT,
                "num_clusters": n_comm, "singleton_count": singleton_count,
                "largest_cluster_size": largest_cluster_size,
                "percent_in_top10_clusters": top10_percent,
                "modularity": float(mod), "runtime_seconds": float(elapsed),
                "graph_used": graph_path,
                "input_fingerprint": graph_fp,
            }
            meta_path = out_path.replace(".npy", ".meta.json")
            with open(meta_path + ".tmp", "w") as f:
                json.dump(meta, f, indent=2)
            os.rename(meta_path + ".tmp", meta_path)

            print(
                f"  [{label}] DONE: {n_comm} communities, mod={mod:.4f}, "
                f"max={largest_cluster_size}, singletons={singleton_count}, "
                f"top10%={top10_percent:.1f}%, time={elapsed:.0f}s",
                flush=True
            )

        except TimeoutError as e:
            print(f"  [{label}] TIMEOUT: {e}", flush=True)
            failed = True
        except Exception as e:
            print(f"  [{label}] ERROR: {e}", flush=True)
            failed = True
        finally:
            signal.alarm(0)  # cancel timeout
            signal.signal(signal.SIGALRM, old_handler)

        if not os.path.exists(out_path):
            failed = True

    if failed:
        sys.exit(1)


def _gpu_worker_timeout_sec(n_runs):
    """Wall-clock budget for a GPU worker (graph load + per-run cap).

    A genuine GPU wedge makes zero progress for hours, so this only ever fires
    on a hang — never on a legitimately slow run. Used only to bound the parent
    join so a hung worker can be killed instead of freezing the whole pipeline.
    """
    return int((30 + 30 * n_runs) * 60)


def _join_worker(p, n_runs, k, graph_type):
    """Join a worker; on GPU, bound the wait and kill if it wedges.

    Forked CUDA contexts (or managed-memory oversubscription on the largest
    graphs) can hang a cuGraph worker indefinitely. On the GPU path we cap the
    join and SIGKILL a wedged worker; its exitcode then reads as failed, so the
    existing missing-output retry logic re-runs it in a fresh process. The CPU
    path keeps its unbounded join (it already has an in-process per-run alarm).
    """
    if not HAS_GPU:
        p.join()
        return
    budget = _gpu_worker_timeout_sec(n_runs)
    p.join(budget)
    if p.is_alive():
        logger.error(
            f"  Worker k={k}, g={graph_type} WEDGED (no exit in "
            f"{budget // 60} min) — sending SIGKILL; runs will be retried."
        )
        p.kill()
        # Bounded: a process stuck in uninterruptible (D) state on a
        # hardware-wedged GPU (Xid) CANNOT be reaped by SIGKILL, so this join
        # must NOT be unbounded or the parent re-freezes on the exact worst
        # case. If it won't die, abandon it and keep going — the step finishes
        # (with this run marked failed) instead of hanging forever.
        p.join(120)
        if p.is_alive():
            logger.error(
                f"  Worker k={k}, g={graph_type} UNREAPABLE after SIGKILL — the "
                f"GPU is almost certainly hardware-wedged. Abandoning this worker "
                f"and continuing; remaining GPU runs will likely fail until the "
                f"GPU is reset (`nvidia-smi --gpu-reset`) or the host is rebooted."
            )


def main():
    from collections import defaultdict

    # GPU workers MUST use 'spawn', not the Linux-default 'fork'. cugraph/cudf/
    # cupy are imported at module top level, which initialises a CUDA context in
    # THIS (parent) process; CUDA contexts are not fork-safe, so a forked child
    # inherits a poisoned context and hangs inside rmm.reinitialize/cuGraph
    # (the Step-6 "wedge"). 'spawn' gives each worker a fresh interpreter with
    # its own clean CUDA context. The CPU path keeps 'fork' (tuned, fork-safe).
    mp_ctx = mp.get_context('spawn' if HAS_GPU else 'fork')

    # Filter to pending jobs. Existing checkpoints are VERIFIED against the
    # current graph file's stat fingerprint (B3): the v2 M-ladder swaps
    # embeddings at the same N / same filenames, so an existence check alone
    # would silently reuse a previous milestone's labels. Legacy label files
    # (no fingerprint in meta) warn-and-proceed; a mismatch RAISES.
    pending = []
    for tag, k, graph_type, res, seed in JOBS:
        out_path = config.leiden_labels_path_tag(tag, k, graph_type, res, seed)
        if os.path.exists(out_path):
            graph_path = config.graph_path_tag(graph_type, k, tag)
            if os.path.exists(graph_path):
                recorded = None
                meta_path = out_path.replace(".npy", ".meta.json")
                if os.path.exists(meta_path):
                    try:
                        import json as _json
                        with open(meta_path) as f:
                            recorded = _json.load(f).get("input_fingerprint")
                    except Exception:
                        recorded = None
                config.check_input_fingerprint(
                    recorded, config.pt_set_fingerprint([graph_path]),
                    f"leiden labels k={k} g={graph_type} res={res} seed={seed}",
                    log=logger,
                    rebuild_hint=f"delete {os.path.basename(out_path)} "
                                 f"(+ .meta.json) and re-run step 6")
            # graph already consumed+deleted (orchestrator disk hygiene):
            # nothing to compare against — the checkpoint stands.
            logger.info(f"  [CHECKPOINT] k={k}, g={graph_type}, res={res}, seed={seed} exists")
        else:
            pending.append((tag, k, graph_type, res, seed))

    if not pending:
        logger.info(f"All {len(JOBS)} Leiden runs complete!")
        return

    logger.info(f"Pending: {len(pending)} runs, max parallel: {MAX_PARALLEL}")
    for tag, k, graph_type, res, seed in pending:
        logger.info(f"  → k={k}, g={graph_type}, res={res}, seed={seed}")

    # --- Group-aware batching ---
    # Group pending jobs by (tag, k, graph_type) so workers sharing a
    # graph load it only once and run multiple (res, seed) pairs sequentially.
    grouped = defaultdict(list)
    for tag, k, graph_type, res, seed in pending:
        grouped[(tag, k, graph_type)].append((res, seed))

    # Create worker units: each unit = one process that loads a graph once
    # and runs up to MAX_RUNS_PER_WORKER Leiden calls.
    worker_units = []
    for (tag, k, graph_type), runs in grouped.items():
        graph_path = config.graph_path_tag(graph_type, k, tag)
        if not os.path.exists(graph_path):
            logger.warning(f"  Graph not found: {graph_path}. Skipping {len(runs)} runs.")
            continue

        # Split runs into chunks of MAX_RUNS_PER_WORKER
        for chunk_start in range(0, len(runs), MAX_RUNS_PER_WORKER):
            chunk = runs[chunk_start:chunk_start + MAX_RUNS_PER_WORKER]
            worker_units.append((tag, k, graph_type, graph_path, chunk))

    n_graph_loads = len(worker_units)
    naive_loads = len(pending)
    logger.info(f"Created {n_graph_loads} worker units from {len(pending)} jobs "
                f"(saved {naive_loads - n_graph_loads} redundant graph loads)")

    # Run worker units in batches of MAX_PARALLEL with staggered launches
    i = 0
    while i < len(worker_units):
        batch = worker_units[i:i + MAX_PARALLEL]
        procs = []

        for tag, k, graph_type, graph_path, runs in batch:
            run_desc = ", ".join(f"r{r}s{s}" for r, s in runs)
            p = mp_ctx.Process(
                target=_run_multi_leiden,
                args=(runs, graph_path, tag, k, graph_type),
                name=f"leiden_k{k}_g{graph_type}_{run_desc}"
            )
            p.start()
            logger.info(f"  Started PID {p.pid}: k={k}, g={graph_type}, runs=[{run_desc}]")
            procs.append((p, tag, k, graph_type, graph_path, runs))

            # Stagger launches: 3-second delay between workers to avoid
            # simultaneous igraph conversion memory spikes
            if len(batch) > 1:
                time.sleep(3)

        # Wait for all in batch to complete
        failed_runs = []
        for p, tag, k, graph_type, graph_path, runs in procs:
            _join_worker(p, len(runs), k, graph_type)
            if p.exitcode != 0:
                logger.warning(f"  Worker k={k}, g={graph_type} exited with code {p.exitcode}")
                # Check which runs from this worker actually failed
                for res, seed in runs:
                    out_path = config.leiden_labels_path_tag(tag, k, graph_type, res, seed)
                    if not os.path.exists(out_path):
                        failed_runs.append((tag, k, graph_type, res, seed))
            else:
                run_desc = ", ".join(f"r{r}s{s}" for r, s in runs)
                logger.info(f"  Worker k={k}, g={graph_type} [{run_desc}] completed successfully")

        # Retry 1: failed runs one at a time with n_iterations=10
        still_failed = []
        for tag, k, graph_type, res, seed in failed_runs:
            graph_path = config.graph_path_tag(graph_type, k, tag)
            out_path = config.leiden_labels_path_tag(tag, k, graph_type, res, seed)
            if os.path.exists(out_path):
                continue
            logger.info(f"  Retrying res={res}, seed={seed} with n_iterations=10")
            p = mp_ctx.Process(
                target=_run_one_leiden,
                args=(res, seed, graph_path, tag, k, graph_type, 10),
                name=f"leiden_retry_k{k}_g{graph_type}_r{res}_s{seed}"
            )
            p.start()
            _join_worker(p, 1, k, graph_type)
            if p.exitcode != 0:
                logger.warning(f"  res={res}, seed={seed} failed retry 1 (exit={p.exitcode})")
                still_failed.append((tag, k, graph_type, res, seed))
            else:
                logger.info(f"  res={res}, seed={seed} retry 1 succeeded")

        # Retry 2: ultra-conservative, one at a time, n_iterations=5
        for tag, k, graph_type, res, seed in still_failed:
            graph_path = config.graph_path_tag(graph_type, k, tag)
            out_path = config.leiden_labels_path_tag(tag, k, graph_type, res, seed)
            if os.path.exists(out_path):
                continue
            logger.info(f"  Retry 2: res={res}, seed={seed} with n_iterations=5")
            p = mp_ctx.Process(
                target=_run_one_leiden,
                args=(res, seed, graph_path, tag, k, graph_type, 5),
                name=f"leiden_retry2_k{k}_g{graph_type}_r{res}_s{seed}"
            )
            p.start()
            _join_worker(p, 1, k, graph_type)
            if p.exitcode != 0:
                logger.error(f"  res={res}, seed={seed} FAILED after 2 retries (exit={p.exitcode})")
            else:
                logger.info(f"  res={res}, seed={seed} retry 2 succeeded")

        i += len(batch)

    # Summary
    done = 0
    for tag, k, graph_type, res, seed in JOBS:
        if os.path.exists(config.leiden_labels_path_tag(tag, k, graph_type, res, seed)):
            done += 1
    logger.info(f"\nLeiden complete: {done}/{len(JOBS)} runs saved")


if __name__ == "__main__":
    main()
