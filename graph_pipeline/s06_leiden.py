"""
Step 06: Leiden Community Detection
=====================================
Runs Leiden clustering at multiple resolutions and seeds on the
mutual kNN graph. Uses igraph + leidenalg.

Outputs:
  - leiden_pca{dim}_k{k}_{type}_res{res}_seed{seed}.npy (per-run labels)
  - cluster_labels_leiden.parquet (consolidated)
"""

import os
import sys
import time
import gc
import numpy as np
import pandas as pd
from scipy import sparse
# igraph and leidenalg are imported inside CPU helper functions to allow running in GPU-only environments

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

logger = config.setup_logging("s06_leiden")


def _sparse_to_igraph(graph_sparse):
    """Convert scipy sparse CSR to igraph Graph (unweighted) + weight array.

    Returns (g, weight_array) where g is an unweighted igraph.Graph and
    weight_array is a numpy float64 array of edge weights aligned with g.es.
    Weights are NOT stored as igraph edge attributes to save ~32 GB for
    large graphs. Instead, pass weight_array directly to leidenalg.
    """
    import igraph as ig
    logger.info("  Converting sparse matrix to igraph...")
    t0 = time.time()

    n = graph_sparse.shape[0]

    # CSR → COO (scipy does this in C, minimal extra memory)
    coo = graph_sparse.tocoo()
    del graph_sparse
    gc.collect()

    # Upper-triangle mask (avoid duplicate edges in symmetric matrix)
    mask = coo.row < coo.col
    n_edges = int(mask.sum())

    # Prune weak edges (similarity < 0.08) for extremely large graphs to ensure memory stability
    if n_edges > 800_000_000:
        logger.info(f"  Large graph detected. Pruning weak edges with weight < 0.08...")
        mask = mask & (coo.data >= 0.08)
        n_edges = int(mask.sum())
        logger.info(f"  New pruned edge count: {n_edges:,}")

    # Pre-allocate edges array and extract rows/columns directly to avoid intermediate copies
    edges = np.empty((n_edges, 2), dtype=np.int32)
    edges[:, 0] = coo.row[mask]
    edges[:, 1] = coo.col[mask]

    # Extract weight array
    weight_array = coo.data[mask].astype(np.float64)

    # Free coo and mask immediately
    del coo, mask
    gc.collect()

    # Construct UNWEIGHTED igraph Graph
    g = ig.Graph(n=n, edges=edges, directed=False)
    del edges
    gc.collect()

    elapsed = time.time() - t0
    logger.info(f"    igraph: {g.vcount():,} vertices, {g.ecount():,} edges "
                f"({elapsed:.0f}s)")
    return g, weight_array


def _run_leiden_single(g, weight_array, resolution, seed, tag, k, graph_type):
    """Run a single Leiden partition and return labels."""
    import leidenalg
    label_path = config.leiden_labels_path_tag(tag, k, graph_type,
                                            resolution, seed)
    if os.path.exists(label_path):
        logger.info(f"    [CHECKPOINT] res={resolution}, seed={seed} exists")
        return np.load(label_path)

    logger.info(f"    Leiden: res={resolution}, seed={seed}")
    t0 = time.time()

    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=resolution,
        weights=weight_array,
        seed=seed,
        n_iterations=-1,  # iterate until convergence
    )

    labels = np.array(partition.membership, dtype=np.int32)
    n_clusters = len(set(labels))
    modularity = partition.modularity

    elapsed = time.time() - t0
    logger.info(f"      → {n_clusters} communities, "
                f"modularity={modularity:.4f} ({elapsed:.0f}s)")

    # Size distribution summary
    sizes = np.bincount(labels)
    logger.info(f"      sizes: min={sizes.min()}, median={np.median(sizes):.0f}, "
                f"max={sizes.max()}, mean={sizes.mean():.0f}")

    np.save(label_path, labels)
    return labels


def run():
    logger.info("=" * 60)
    logger.info("STEP 6: Leiden Community Detection")
    logger.info("=" * 60)

    t0 = time.time()

    # --- Phase 1: Parallel Leiden computation ---
    # leiden_parallel.main() runs up to LEIDEN_MAX_PARALLEL workers
    # simultaneously, with checkpoint skipping and crash retry logic.
    # All label .npy files are saved atomically; the consolidation
    # phase below will pick them up as cached.
    import leiden_parallel
    logger.info(f"Running parallel Leiden ({config.LEIDEN_MAX_PARALLEL} workers)...")
    leiden_parallel.main()

    # --- Phase 2: Consolidation ---
    # Import fractional grid
    from leiden_parallel import JOBS

    # Load manifest for image_ids
    manifest = pd.read_parquet(config.manifest_path(),
                                columns=['image_id'])

    # Group jobs by (tag, k, graph_type) so we load each graph at most once.
    from collections import defaultdict
    grouped_jobs = defaultdict(list)
    for tag_j, k_j, graph_type_j, res, seed in JOBS:
        grouped_jobs[(tag_j, k_j, graph_type_j)].append((res, seed))

    all_labels = {}
    meta_records = []

    for (tag_j, k_j, graph_type_j), runs in grouped_jobs.items():
        # Figure out which runs in this group still need computation
        pending = []
        cached = []
        for res, seed in runs:
            label_path = config.leiden_labels_path_tag(tag_j, k_j, graph_type_j, res, seed)
            if os.path.exists(label_path):
                cached.append((res, seed, label_path))
            else:
                pending.append((res, seed, label_path))

        g = None
        weight_array = None
        if pending:
            graph_file = config.graph_path_tag(graph_type_j, k_j, tag_j)
            if not os.path.exists(graph_file):
                logger.warning(f"  Graph file not found: {graph_file}. "
                               f"Skipping {len(pending)} Leiden runs for "
                               f"k={k_j}, g={graph_type_j}.")
                pending = []  # clear pending so we only process cached
            else:
                logger.info(f"Loading graph: {graph_file}")
                graph_sparse = sparse.load_npz(graph_file)
                g, weight_array = _sparse_to_igraph(graph_sparse)
                del graph_sparse

        for res, seed, label_path in pending:
            labels = _run_leiden_single(g, weight_array, res, seed, tag_j, k_j, graph_type_j)
            res_str = f"{res:.2f}".replace(".", "")
            col_name = f"leiden_{tag_j}_k{k_j}_g{graph_type_j}_res{res_str}_seed{seed}"
            all_labels[col_name] = labels

            meta_path = label_path.replace(".npy", ".meta.json")
            if os.path.exists(meta_path):
                import json
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                    meta['config_id'] = col_name
                    meta_records.append(meta)

        if g is not None:
            del g, weight_array
            gc.collect()

        for res, seed, label_path in cached:
            labels = np.load(label_path)
            res_str = f"{res:.2f}".replace(".", "")
            col_name = f"leiden_{tag_j}_k{k_j}_g{graph_type_j}_res{res_str}_seed{seed}"
            all_labels[col_name] = labels

            meta_path = label_path.replace(".npy", ".meta.json")
            if os.path.exists(meta_path):
                import json
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                    meta['config_id'] = col_name
                    meta_records.append(meta)

    # Build consolidated parquet
    consolidated_path = config.leiden_parquet_path()
    if os.path.exists(consolidated_path):
        logger.info(f"Consolidated parquet exists. Merging new columns...")
        df = pd.read_parquet(consolidated_path)
        modified = False
        for col_name, labels in all_labels.items():
            if col_name not in df.columns or not np.array_equal(df[col_name].values, labels):
                df[col_name] = labels
                modified = True
        if modified:
            df.to_parquet(consolidated_path + ".tmp", index=False)
            os.rename(consolidated_path + ".tmp", consolidated_path)
            logger.info(f"  Merged and updated: {consolidated_path}")
        else:
            logger.info("  No new columns or changes to merge.")
    else:
        logger.info("\nBuilding consolidated Leiden parquet...")
        df = manifest.copy()
        for col_name, labels in all_labels.items():
            df[col_name] = labels

        df.to_parquet(consolidated_path + ".tmp", index=False)
        os.rename(consolidated_path + ".tmp", consolidated_path)
        logger.info(f"  Saved: {consolidated_path}")

        # Summary
        for col_name in all_labels:
            nc = df[col_name].nunique()
            logger.info(f"  {col_name}: {nc} communities")
        
    # Save consolidated metadata
    if meta_records:
        meta_df = pd.DataFrame(meta_records)
        meta_out = config.leiden_parquet_path().replace(".parquet", "_metadata.csv")
        if os.path.exists(meta_out):
            meta_old = pd.read_csv(meta_out)
            meta_combined = pd.concat([meta_old, meta_df], ignore_index=True)
            meta_combined = meta_combined.drop_duplicates(subset=['config_id'], keep='last')
            meta_combined.to_csv(meta_out, index=False)
            logger.info(f"  Merged and saved metadata: {meta_out}")
        else:
            # same config_id dedup as the merge path (defensive: a run appearing
            # in both the pending and cached bookkeeping must not double-count)
            meta_df = meta_df.drop_duplicates(subset=['config_id'], keep='last')
            meta_df.to_csv(meta_out, index=False)
            logger.info(f"  Saved metadata: {meta_out}")

    elapsed = time.time() - t0
    logger.info(f"\nLeiden clustering complete in {elapsed / 60:.1f} min")


if __name__ == "__main__":
    run()
