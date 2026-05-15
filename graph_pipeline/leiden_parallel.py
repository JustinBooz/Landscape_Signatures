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
from multiprocessing import Process, Queue

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

logger = config.setup_logging("leiden_parallel")

# Reference configuration — single source of truth lives in config.py.
# Re-exported here so existing `from leiden_parallel import REF_*` imports keep
# working.
from config import REF_PCA, REF_K, REF_GRAPH, REF_RES, REF_SEED

# Fractional grid based on the reference configuration
JOBS = []

# 1. Seed perturbations (reference parameters, varying seed)
for seed in [REF_SEED, 1, 2, 3, 4]:
    JOBS.append((REF_PCA, REF_K, REF_GRAPH, REF_RES, seed))

# 2. k perturbations (reference seed, varying k)
for k in [50, 200]:
    JOBS.append((REF_PCA, k, REF_GRAPH, REF_RES, REF_SEED))

# 3. Graph perturbations (reference seed, varying graph)
for g in ['mutual', 'mutual_snn_jaccard']:
    JOBS.append((REF_PCA, REF_K, g, REF_RES, REF_SEED))

# 4. Resolution perturbations (reference seed, varying resolution)
for res in [0.25, 0.5, 2.0, 4.0]:
    JOBS.append((REF_PCA, REF_K, REF_GRAPH, res, REF_SEED))

# Note: 'mutual_knn' from instructions matches our 'mutual' string in config

# Concurrent worker count — sourced from config.LEIDEN_MAX_PARALLEL
MAX_PARALLEL = config.LEIDEN_MAX_PARALLEL

# Maximum Leiden runs per worker (higher = fewer graph loads, lower parallelism)
MAX_RUNS_PER_WORKER = 3

# Per-run timeout in minutes
RUN_TIMEOUT_MIN = 45


def _run_one_leiden(res, seed, graph_path, pca_dim, k, graph_type, n_iterations=-1):
    """Run a single Leiden community detection in its own process.
    Convenience wrapper around _run_multi_leiden for retries."""
    _run_multi_leiden([(res, seed)], graph_path, pca_dim, k, graph_type, n_iterations)


def _run_multi_leiden(runs, graph_path, pca_dim, k, graph_type, n_iterations=-1):
    """Load graph ONCE, then run multiple (res, seed) Leiden calls sequentially.

    This is the key optimization: for 9 snn_jaccard jobs, instead of loading
    the 6 GB graph 9 times, we load it 2-3 times (across 2-3 workers).
    Each worker processes its assigned subset of (res, seed) pairs.
    """
    import igraph as ig
    import leidenalg
    import json
    import signal

    # Skip any runs that already have checkpoints
    actual_runs = []
    for res, seed in runs:
        out_path = config.leiden_labels_path(pca_dim, k, graph_type, res, seed)
        if os.path.exists(out_path):
            print(f"  [res={res}, seed={seed}] CHECKPOINT exists, skipping", flush=True)
        else:
            actual_runs.append((res, seed))

    if not actual_runs:
        return

    # Load and convert graph (the expensive part — done ONCE per worker)
    t0 = time.time()
    iter_str = f"n_iter={n_iterations}" if n_iterations > 0 else "n_iter=∞"
    print(f"  [worker] Loading graph for {len(actual_runs)} runs... ({iter_str})", flush=True)

    mat = sp.load_npz(graph_path)
    n = mat.shape[0]

    # Convert to igraph — build edge list via numpy (single C-speed copy)
    coo = sp.triu(mat, k=1).tocoo()
    edges = np.column_stack((coo.row, coo.col)).tolist()
    weights = coo.data.tolist()
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es['weight'] = weights
    del coo, edges, mat

    t_load = time.time() - t0
    print(f"  [worker] Graph loaded ({t_load:.0f}s), starting {len(actual_runs)} Leiden runs...",
          flush=True)

    # Run each (res, seed) pair on the same graph
    for res, seed in actual_runs:
        out_path = config.leiden_labels_path(pca_dim, k, graph_type, res, seed)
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
            partition = leidenalg.find_partition(
                g, leidenalg.RBConfigurationVertexPartition,
                resolution_parameter=res,
                weights='weight',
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
            top10_percent = float(sorted_sizes[:10].sum() / n * 100) if len(sizes) >= 10 else 100.0

            meta = {
                "pca_dim": pca_dim, "k": k, "graph_type": graph_type,
                "resolution": res, "seed": seed,
                "num_clusters": n_comm, "singleton_count": singleton_count,
                "largest_cluster_size": largest_cluster_size,
                "percent_in_top10_clusters": top10_percent,
                "modularity": float(mod), "runtime_seconds": float(elapsed),
                "graph_used": graph_path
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
        except Exception as e:
            print(f"  [{label}] ERROR: {e}", flush=True)
        finally:
            signal.alarm(0)  # cancel timeout
            signal.signal(signal.SIGALRM, old_handler)


def main():
    from collections import defaultdict

    # Filter to pending jobs
    pending = []
    for pca_dim, k, graph_type, res, seed in JOBS:
        out_path = config.leiden_labels_path(pca_dim, k, graph_type, res, seed)
        if os.path.exists(out_path):
            logger.info(f"  [CHECKPOINT] k={k}, g={graph_type}, res={res}, seed={seed} exists")
        else:
            pending.append((pca_dim, k, graph_type, res, seed))

    if not pending:
        logger.info(f"All {len(JOBS)} Leiden runs complete!")
        return

    logger.info(f"Pending: {len(pending)} runs, max parallel: {MAX_PARALLEL}")
    for pca_dim, k, graph_type, res, seed in pending:
        logger.info(f"  → k={k}, g={graph_type}, res={res}, seed={seed}")

    # --- Group-aware batching ---
    # Group pending jobs by (pca_dim, k, graph_type) so workers sharing a
    # graph load it only once and run multiple (res, seed) pairs sequentially.
    grouped = defaultdict(list)
    for pca_dim, k, graph_type, res, seed in pending:
        grouped[(pca_dim, k, graph_type)].append((res, seed))

    # Create worker units: each unit = one process that loads a graph once
    # and runs up to MAX_RUNS_PER_WORKER Leiden calls.
    worker_units = []
    for (pca_dim, k, graph_type), runs in grouped.items():
        graph_path = config.graph_path(graph_type, k, pca_dim)
        if not os.path.exists(graph_path):
            logger.warning(f"  Graph not found: {graph_path}. Skipping {len(runs)} runs.")
            continue

        # Split runs into chunks of MAX_RUNS_PER_WORKER
        for chunk_start in range(0, len(runs), MAX_RUNS_PER_WORKER):
            chunk = runs[chunk_start:chunk_start + MAX_RUNS_PER_WORKER]
            worker_units.append((pca_dim, k, graph_type, graph_path, chunk))

    n_graph_loads = len(worker_units)
    naive_loads = len(pending)
    logger.info(f"Created {n_graph_loads} worker units from {len(pending)} jobs "
                f"(saved {naive_loads - n_graph_loads} redundant graph loads)")

    # Run worker units in batches of MAX_PARALLEL with staggered launches
    i = 0
    while i < len(worker_units):
        batch = worker_units[i:i + MAX_PARALLEL]
        procs = []

        for pca_dim, k, graph_type, graph_path, runs in batch:
            run_desc = ", ".join(f"r{r}s{s}" for r, s in runs)
            p = Process(
                target=_run_multi_leiden,
                args=(runs, graph_path, pca_dim, k, graph_type),
                name=f"leiden_k{k}_g{graph_type}_{run_desc}"
            )
            p.start()
            logger.info(f"  Started PID {p.pid}: k={k}, g={graph_type}, runs=[{run_desc}]")
            procs.append((p, pca_dim, k, graph_type, graph_path, runs))

            # Stagger launches: 3-second delay between workers to avoid
            # simultaneous igraph conversion memory spikes
            if len(batch) > 1:
                time.sleep(3)

        # Wait for all in batch to complete
        failed_runs = []
        for p, pca_dim, k, graph_type, graph_path, runs in procs:
            p.join()
            if p.exitcode != 0:
                logger.warning(f"  Worker k={k}, g={graph_type} exited with code {p.exitcode}")
                # Check which runs from this worker actually failed
                for res, seed in runs:
                    out_path = config.leiden_labels_path(pca_dim, k, graph_type, res, seed)
                    if not os.path.exists(out_path):
                        failed_runs.append((pca_dim, k, graph_type, res, seed))
            else:
                run_desc = ", ".join(f"r{r}s{s}" for r, s in runs)
                logger.info(f"  Worker k={k}, g={graph_type} [{run_desc}] completed successfully")

        # Retry 1: failed runs one at a time with n_iterations=10
        still_failed = []
        for pca_dim, k, graph_type, res, seed in failed_runs:
            graph_path = config.graph_path(graph_type, k, pca_dim)
            out_path = config.leiden_labels_path(pca_dim, k, graph_type, res, seed)
            if os.path.exists(out_path):
                continue
            logger.info(f"  Retrying res={res}, seed={seed} with n_iterations=10")
            p = Process(
                target=_run_one_leiden,
                args=(res, seed, graph_path, pca_dim, k, graph_type, 10),
                name=f"leiden_retry_k{k}_g{graph_type}_r{res}_s{seed}"
            )
            p.start()
            p.join()
            if p.exitcode != 0:
                logger.warning(f"  res={res}, seed={seed} failed retry 1 (exit={p.exitcode})")
                still_failed.append((pca_dim, k, graph_type, res, seed))
            else:
                logger.info(f"  res={res}, seed={seed} retry 1 succeeded")

        # Retry 2: ultra-conservative, one at a time, n_iterations=5
        for pca_dim, k, graph_type, res, seed in still_failed:
            graph_path = config.graph_path(graph_type, k, pca_dim)
            out_path = config.leiden_labels_path(pca_dim, k, graph_type, res, seed)
            if os.path.exists(out_path):
                continue
            logger.info(f"  Retry 2: res={res}, seed={seed} with n_iterations=5")
            p = Process(
                target=_run_one_leiden,
                args=(res, seed, graph_path, pca_dim, k, graph_type, 5),
                name=f"leiden_retry2_k{k}_g{graph_type}_r{res}_s{seed}"
            )
            p.start()
            p.join()
            if p.exitcode != 0:
                logger.error(f"  res={res}, seed={seed} FAILED after 2 retries (exit={p.exitcode})")
            else:
                logger.info(f"  res={res}, seed={seed} retry 2 succeeded")

        i += len(batch)

    # Summary
    done = 0
    for pca_dim, k, graph_type, res, seed in JOBS:
        if os.path.exists(config.leiden_labels_path(pca_dim, k, graph_type, res, seed)):
            done += 1
    logger.info(f"\nLeiden complete: {done}/{len(JOBS)} runs saved")


if __name__ == "__main__":
    main()
