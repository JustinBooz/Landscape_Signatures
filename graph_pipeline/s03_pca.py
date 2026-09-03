"""
Step 03: PCA Compression & Neighbor Preservation Diagnostics
==============================================================
Runs IncrementalPCA at 128/256/512 dimensions on normalized embeddings.
Then runs neighbor preservation diagnostics to select the optimal dimension.

Outputs:
  - pca_{128,256,512}.mmap + shape files
  - pca_variance_report.csv
  - pca_neighbor_preservation.csv
  - pca_selected_dim.txt
"""

import os
import sys
import json
import time
import pickle
import gc
import numpy as np
import pandas as pd
from sklearn.decomposition import IncrementalPCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

logger = config.setup_logging("s03_pca")


def _load_normed_embeddings():
    """Load the normalized embedding memmap."""
    return config.load_memmap(
        config.normed_embeddings_path(),
        config.normed_embeddings_shape_path(),
        dtype='float16', mode='r'
    )


def _input_fp():
    """Fingerprint of s03's INPUT: the s02 mmap + its shape sidecar
    (size/mtime_ns — reading them never changes either, so a same-data resume
    can never trip the check). Audit V2-07 / D16."""
    return config.pt_set_fingerprint([
        config.normed_embeddings_path(),
        config.normed_embeddings_shape_path(),
    ])


def _run_pca_for_dim(dim, emb_mmap):
    """Fit IncrementalPCA and transform all data for a given dimension."""
    pca_mmap_path = config.pca_path(dim)
    pca_shape_path = config.pca_shape_path(dim)
    pca_model_file = config.pca_model_path(dim)
    input_fp = _input_fp()

    # Check if already done
    if os.path.exists(pca_mmap_path) and os.path.exists(pca_shape_path):
        with open(pca_shape_path, 'r') as f:
            meta = json.load(f)
        if meta.get('complete', False):
            # Fingerprint guard on the skip path (V2-07): legacy (absent) =
            # warn-and-proceed; recorded-but-mismatched = raise.
            config.check_input_fingerprint(
                meta.get('input_fingerprint'), input_fp,
                f"PCA-{dim} output ({os.path.basename(pca_shape_path)})",
                log=logger,
                rebuild_hint=f"pca_{dim}.mmap + shape json + model pkl")
            logger.info(f"  [CHECKPOINT] PCA-{dim} already complete")
            return meta.get('explained_variance_ratio_sum', None)

    n = emb_mmap.shape[0]
    batch_size = config.PCA_BATCH_SIZE
    logger.info(f"  PCA-{dim}: fitting on {n:,} × {config.EMBEDDING_DIM}D")
    t0 = time.time()

    # ---- Phase 1: Fit ----
    n_seen = 0
    if os.path.exists(pca_model_file):
        with open(pca_model_file, 'rb') as f:
            ipca = pickle.load(f)
        # Fingerprint guard on BOTH resume paths (fit-complete skip and partial
        # resume): a partially-fit model resumed over a changed s02 mmap would
        # silently mix input generations (V2-07). Legacy pickles (no attribute
        # recorded) warn and proceed; mismatches raise.
        config.check_input_fingerprint(
            getattr(ipca, '_input_fingerprint', None), input_fp,
            f"PCA-{dim} model checkpoint ({os.path.basename(pca_model_file)})",
            log=logger,
            rebuild_hint=f"pca_{dim}_model.pkl (+ pca_{dim}.mmap if present)")
        n_seen = getattr(ipca, 'n_samples_seen_', 0)

        if n_seen >= n:
            logger.info(f"    PCA-{dim} fit already complete ({n_seen:,} samples)")
        else:
            logger.info(f"    Resuming PCA-{dim} fit from {n_seen:,}/{n:,} samples")
    else:
        ipca = IncrementalPCA(n_components=dim)
    # Record the input fingerprint on the model so every checkpoint save
    # (intermediate + final) carries it.
    ipca._input_fingerprint = input_fp

    if n_seen < n:
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            
            # Skip batches already seen in a previous partial run
            if end <= n_seen:
                continue
                
            batch = emb_mmap[start:end].astype(np.float32)
            ipca.partial_fit(batch)
            
            if (start // batch_size) % 20 == 0:
                logger.info(f"    PCA-{dim} fit: {end:,}/{n:,}")
                # Save intermediate checkpoint
                with open(pca_model_file + ".tmp", 'wb') as f:
                    pickle.dump(ipca, f)
                os.replace(pca_model_file + ".tmp", pca_model_file)

        explained = ipca.explained_variance_ratio_.sum()
        logger.info(f"    PCA-{dim} fit done: {explained:.4f} variance explained "
                     f"({time.time() - t0:.0f}s)")

        # Save model
        with open(pca_model_file, 'wb') as f:
            pickle.dump(ipca, f)
        logger.info(f"    PCA model saved: {pca_model_file}")

    explained = ipca.explained_variance_ratio_.sum()

    # ---- Phase 2: Transform ----
    shape_out = (n, dim)
    logger.info(f"    PCA-{dim} transform: {n:,} → {shape_out}")

    pca_mmap = np.memmap(pca_mmap_path, dtype='float32', mode='w+',
                         shape=shape_out)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = emb_mmap[start:end].astype(np.float32)
        pca_mmap[start:end] = ipca.transform(batch)
        if (start // batch_size) % 20 == 0:
            logger.info(f"    PCA-{dim} transform: {end:,}/{n:,}")

    pca_mmap.flush()
    del pca_mmap

    # Save shape metadata (input_fingerprint: V2-07 checkpoint safety)
    with open(pca_shape_path, 'w') as f:
        json.dump({
            'shape': list(shape_out),
            'dtype': 'float32',
            'complete': True,
            'explained_variance_ratio_sum': float(explained),
            'input_fingerprint': input_fp,
        }, f)

    elapsed = time.time() - t0
    logger.info(f"    PCA-{dim} complete in {elapsed / 60:.1f} min "
                f"(explained={explained:.4f})")

    return explained


def _run_neighbor_preservation(emb_mmap):
    """kNN-overlap (recall) of PCA compressions vs the original embedding space.

    Methodological notes (audit 2026-05-31, items 7/8):
      * Ground-truth neighbors are the QUERY points' nearest neighbors within a
        large reference POOL (default 1M), NOT within the query sample itself.
        A 100k within-sample kNN is ~70x too sparse vs the 7.2M graph the
        pipeline actually builds, which biases dim selection. A 1M pool brings
        the "true" k=50 neighborhood ~10x closer to the global one.
      * Both spaces are L2-normalized before inner-product search, exactly as the
        production kNN (s04) does, so the diagnostic measures the SAME (cosine)
        neighbor structure the graph is built on. Previously the original space
        used cosine but PCA used raw inner-product, conflating metric with DR.
    """
    output_path = config.pca_neighbor_preservation_path()
    if os.path.exists(output_path):
        logger.info(f"[CHECKPOINT] Neighbor preservation already exists")
        return pd.read_csv(output_path)

    import faiss

    n = emb_mmap.shape[0]
    n_pool = min(config.PCA_NEIGHBOR_POOL_SIZE, n)
    n_query = min(config.PCA_NEIGHBOR_SAMPLE_SIZE, n_pool)
    k_eval = 100

    logger.info(f"Neighbor preservation: pool={n_pool:,} query={n_query:,} "
                f"(cosine / normalized, pool-based ground truth)")
    rng = np.random.RandomState(config.RANDOM_STATE)
    pool_idx = np.sort(rng.choice(n, n_pool, replace=False))
    # Queries are a subset of the pool so their true neighbors live in the pool.
    query_pos = np.sort(rng.choice(n_pool, n_query, replace=False))

    def _exact_knn_norm(pool_vecs, query_vecs, dim):
        v = np.ascontiguousarray(pool_vecs, dtype=np.float32)
        q = np.ascontiguousarray(query_vecs, dtype=np.float32)
        faiss.normalize_L2(v)
        faiss.normalize_L2(q)
        idx = faiss.IndexFlatIP(dim)
        idx.add(v)
        _, nbr = idx.search(q, k_eval + 1)
        del idx
        return nbr[:, 1:]  # drop self (query is in the pool)

    logger.info("  Loading original-space pool + computing ground-truth kNN...")
    orig_pool = emb_mmap[pool_idx].astype(np.float32)
    truth = _exact_knn_norm(orig_pool, orig_pool[query_pos], config.EMBEDDING_DIM)
    del orig_pool
    gc.collect()

    results = []
    for dim in config.PCA_DIMS:
        pca_shape_path = config.pca_shape_path(dim)
        if not os.path.exists(pca_shape_path):
            logger.warning(f"  PCA-{dim} not yet computed, skipping")
            continue

        pca_mmap = config.load_memmap(config.pca_path(dim), pca_shape_path,
                                      dtype='float32', mode='r')
        pca_pool = pca_mmap[pool_idx].copy()
        logger.info(f"  Computing kNN in PCA-{dim} (normalized)...")
        approx = _exact_knn_norm(pca_pool, pca_pool[query_pos], dim)
        del pca_pool

        for k in [10, 50, 100]:
            ov = np.fromiter(
                (len(set(truth[i, :k]) & set(approx[i, :k])) / k
                 for i in range(n_query)), dtype=np.float64, count=n_query)
            results.append({
                'pca_dim': dim, 'k': k,
                'mean_overlap': float(ov.mean()),
                'median_overlap': float(np.median(ov)),
                'std_overlap': float(ov.std()),
                'min_overlap': float(ov.min()),
                'p10_overlap': float(np.percentile(ov, 10)),
                'n_pool': int(n_pool), 'n_query': int(n_query),
            })
            logger.info(f"    PCA-{dim} recall@{k}: mean={ov.mean():.4f} "
                        f"median={np.median(ov):.4f}")
        del approx
        gc.collect()

    del truth
    gc.collect()

    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    logger.info(f"  Saved: {output_path}")
    return df


def _select_pca_dim(preservation_df):
    """Designate the legacy PCA baseline anchor dimension (written to pca_selected_dim.txt).
    Note: The canonical pipeline clusters raw embeddings directly; this selection is only
    to define the reference PCA tier used for secondary diagnostic comparisons."""
    output_path = config.pca_selected_dim_path()

    # Check PCA-128 recall@50
    row_128_50 = preservation_df[
        (preservation_df['pca_dim'] == 128) &
        (preservation_df['k'] == 50)
    ]

    if len(row_128_50) > 0:
        recall_128 = row_128_50.iloc[0]['mean_overlap']
        if recall_128 >= config.PCA_RECALL_THRESHOLD:
            selected = 128
            logger.info(f"PCA-128 recall@50 = {recall_128:.4f} >= "
                        f"{config.PCA_RECALL_THRESHOLD} → designating PCA-128 baseline")
        else:
            selected = 256
            logger.info(f"PCA-128 recall@50 = {recall_128:.4f} < "
                        f"{config.PCA_RECALL_THRESHOLD} → designating PCA-256 baseline")
    else:
        selected = config.PCA_DEFAULT_DIM
        logger.info(f"No PCA-128 data found → defaulting to PCA-{selected} baseline")

    with open(output_path, 'w') as f:
        f.write(str(selected))
    logger.info(f"Designated PCA baseline anchor dimension: {selected} → {output_path}")
    return selected


def run():
    logger.info("=" * 60)
    logger.info("STEP 3: PCA Compression & Neighbor Preservation")
    logger.info("=" * 60)

    t0 = time.time()

    # Load normalized embeddings
    emb_mmap = _load_normed_embeddings()
    logger.info(f"Loaded normalized embeddings: {emb_mmap.shape}")

    # ---- Phase 1: Run PCA for each dimension ----
    variance_records = []
    for dim in config.PCA_DIMS:
        logger.info(f"\n--- PCA-{dim} ---")
        explained = _run_pca_for_dim(dim, emb_mmap)
        if explained is not None:
            variance_records.append({
                'pca_dim': dim,
                'explained_variance_ratio_sum': explained
            })

    # Save variance report
    if variance_records:
        var_df = pd.DataFrame(variance_records)
        var_df.to_csv(config.pca_variance_report_path(), index=False)
        logger.info(f"Variance report saved: {config.pca_variance_report_path()}")

    gc.collect()

    # ---- Phase 2: Neighbor preservation ----
    logger.info("\n--- Neighbor Preservation Diagnostics ---")
    pres_df = _run_neighbor_preservation(emb_mmap)

    # ---- Phase 3: Select PCA dimension ----
    selected = _select_pca_dim(pres_df)

    elapsed = time.time() - t0
    logger.info(f"\nPCA step complete in {elapsed / 60:.1f} min")
    logger.info(f"Selected dimension: {selected}")

    return selected


if __name__ == "__main__":
    run()
