"""
Step 09: Auxiliary HDBSCAN
==========================
FULL-DATA ONLY (no subsample, no PCA fallback):

FULL-DATA (default) — cluster ALL corpus points (7.2M at v1, ~13.8M at v2 M3) by
running HDBSCAN on the FAISS kNN
graph already produced by s04 for the active tag (`neighbors/distances_k{k}_{tag}.npy`,
the same artifact the canonical run computes). The kNN similarities are converted to a
sparse mutual-reachability distance graph. The MST of that graph (the HDBSCAN bottleneck) is computed ON THE GPU
via cuGraph (`s09_gpu_mst.py`, run in rapids_umap), then HDBSCAN's cheap condense/extract
runs on CPU — one GPU MST per min_samples, reused across min_cluster_size. CPU
`hdbscan(metric='precomputed')` is the automatic fallback (HDBSCAN_CPU=1 forces it).
No subsample, no 1-NN lift, no PCA. `min_samples` capped at k-1.

Outputs (same filenames in both modes, so s07h is unaffected):
  - hdbscan_pointwise_labels.parquet
  - hdbscan_noise_summary.csv
  - hdbscan_vs_leiden_contingency.csv
"""

import os
import shutil
import sys
import json
import time
import gc
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import hdbscan
import faiss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from leiden_parallel import REF_SEED  # noqa: F401  (kept for backward-compat callers)

logger = config.setup_logging("s09_hdbscan_aux")


# ---------------------------------------------------------------------------
# Full-data kNN-graph path
# ---------------------------------------------------------------------------
def _best_available_k(tag):
    """Largest k for which the s04 kNN artifact exists for this tag (prefers k=200
    so higher min_samples settings are satisfiable). Returns None if none exist."""
    for k in sorted(config.KNN_K_VALUES, reverse=True):
        if (os.path.exists(config.knn_neighbors_path_tag(tag, k))
                and os.path.exists(config.knn_distances_path_tag(tag, k))):
            return k
    # also honour a lean run that only built REF_K
    k = config.REF_K
    if (os.path.exists(config.knn_neighbors_path_tag(tag, k))
            and os.path.exists(config.knn_distances_path_tag(tag, k))):
        return k
    return None


def _knn_distance_graph(tag, k):
    """Build a symmetric sparse CSR distance graph from the s04 kNN artifact.

    s04 stores inner-product similarities (cosine, on L2-normed vectors). Convert to
    euclidean-on-sphere distance d = sqrt(max(0, 2-2*sim)) — monotonic, same metric
    space as the legacy euclidean path. Self-edges and invalid (-1) neighbours dropped.
    Symmetrised with elementwise max (union of directed kNN edges; the true distance is
    symmetric so max just fills the missing direction without doubling)."""
    nbr = np.load(config.knn_neighbors_path_tag(tag, k), mmap_mode='r')   # (n, k) int
    sim = np.load(config.knn_distances_path_tag(tag, k), mmap_mode='r')   # (n, k) float (IP sim)
    n = nbr.shape[0]
    logger.info(f"  kNN artifact: neighbors {nbr.shape}, k={k}, tag={tag}")

    rows = np.repeat(np.arange(n, dtype=np.int32), k)
    cols = np.asarray(nbr, dtype=np.int32).ravel()
    sims = np.asarray(sim, dtype=np.float32).ravel()
    dist = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * sims)).astype(np.float64)

    keep = (rows != cols) & (cols >= 0)
    rows, cols, dist = rows[keep], cols[keep], dist[keep]
    del sims, nbr, sim, keep
    gc.collect()

    M = sp.csr_matrix((dist, (rows, cols)), shape=(n, n))
    del rows, cols, dist
    gc.collect()
    M = M.maximum(M.T).tocsr()
    logger.info(f"  sparse distance graph: {n:,} nodes, {M.nnz:,} edges "
                f"(~{M.data.nbytes / 1e9 + M.indices.nbytes / 1e9:.1f} GB)")
    return M, n


def _bridge_components(M):
    """hdbscan rejects disconnected sparse graphs. Connect each extra component to
    component 0 with a single high-distance edge (= 10x the max real distance) so the
    graph is one piece; these bridges become top-of-hierarchy merges and do not alter
    the within-component density structure HDBSCAN extracts."""
    n = M.shape[0]
    ncc, lbl = connected_components(M, directed=False)
    if ncc == 1:
        logger.info("  graph already connected (1 component)")
        return M
    logger.info(f"  graph has {ncc:,} components -> bridging with high-distance edges")
    # one representative node per component
    order = np.argsort(lbl, kind='stable')
    first = order[np.concatenate(([True], lbl[order][1:] != lbl[order][:-1]))]
    reps = first[np.argsort(lbl[first])]            # reps[c] is a node in component c
    big = float(M.data.max()) * 10.0 if M.nnz else 1.0
    bi = reps[1:]
    bj = np.full(len(bi), reps[0], dtype=bi.dtype)
    data = np.full(len(bi) * 2, big, dtype=np.float64)
    Bridge = sp.csr_matrix((data, (np.r_[bi, bj], np.r_[bj, bi])), shape=(n, n))
    M = M.maximum(Bridge).tocsr()
    ncc2, _ = connected_components(M, directed=False)
    logger.info(f"  components after bridge: {ncc2}")
    return M


def _contingency_vs_leiden(all_full_labels, tag, leiden_k):
    """ARI/NMI of each HDBSCAN labelling vs the tag's reference Leiden runs (non-noise
    HDBSCAN points only). `leiden_k` must be the REFERENCE Leiden k (config.REF_K) —
    the HDBSCAN kNN k is an unrelated graph parameter (a former conflation compared
    against whatever Leiden run happened to share HDBSCAN's k)."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    gt = config.GRAPH_DEFAULT_TYPE
    records = []
    for res in config.LEIDEN_RESOLUTIONS:
        lp = config.leiden_labels_path_tag(tag, leiden_k, gt, res, config.REF_SEED)
        if not os.path.exists(lp):
            continue
        leiden_labels = np.load(lp)
        for col_name, hdb in all_full_labels.items():
            mask = hdb >= 0
            if mask.sum() < 100:
                continue
            ari = adjusted_rand_score(leiden_labels[mask], hdb[mask])
            nmi = normalized_mutual_info_score(leiden_labels[mask], hdb[mask])
            records.append({'hdbscan_setting': col_name, 'leiden_resolution': res,
                            'ari': ari, 'nmi': nmi, 'n_compared': int(mask.sum())})
            logger.info(f"  {col_name} vs leiden_res{res}: ARI={ari:.4f}, NMI={nmi:.4f}")
    if records:
        pd.DataFrame(records).to_csv(config.hdbscan_vs_leiden_path(), index=False)
        logger.info(f"Contingency saved: {config.hdbscan_vs_leiden_path()}")


def _gpu_mst(tag, k, ms):
    """GPU mutual-reachability MST for a given min_samples (cached on disk). Runs the
    cuGraph stage in rapids_umap as a subprocess; returns the sorted (n-1,3) MST array
    or None if unavailable (caller falls back to the CPU precomputed path)."""
    import subprocess
    mst_path = os.path.join(config.OUTPUT_DIR, f"hdbscan_mst_{tag}_k{k}_ms{ms}.npy")
    if not os.path.exists(mst_path):
        # absolute conda path: systemd units don't carry the interactive PATH
        _conda = os.environ.get("CONDA_EXE") or shutil.which("conda") \
            or "/home/jubooz/anaconda3/bin/conda"
        cmd = [_conda, "run", "--no-capture-output", "-n", "rapids_umap", "python",
               os.path.join(config.BASE_DIR, "s09_gpu_mst.py"),
               "--tag", tag, "--k", str(k), "--min-samples", str(ms), "--out", mst_path]
        logger.info(f"  [GPU MST] ms={ms}: launching cuGraph MST stage (rapids_umap)...")
        r = subprocess.run(cmd)
        if r.returncode != 0 or not os.path.exists(mst_path):
            logger.warning(f"  [GPU MST] ms={ms} failed (rc={r.returncode}) — CPU fallback.")
            return None
    return np.load(mst_path)


def _refuse_cpu_at_scale(n):
    """The hdbscan precomputed CPU path materializes mutual-reachability copies of the
    ~1B-edge kNN graph — at 7.2M rows that exceeds host RAM and got the vjepa2 chain
    cgroup OOM-killed (2026-06-07). Fail loudly instead of dying silently; the fix is
    always to rebuild the cached MST via s09_gpu_mst.py (GPU, or its internal scipy
    fallback), never to fit hdbscan on the precomputed graph at full scale."""
    lim = int(os.environ.get("HDBSCAN_CPU_MAX_N", 2_000_000))
    if n > lim:
        raise RuntimeError(
            f"refusing CPU precomputed HDBSCAN at n={n:,} > {lim:,} (memory-unsafe; "
            f"OOM-killed the chain 2026-06-07). Rebuild the cached MST via "
            f"s09_gpu_mst.py --min-samples <ms>, then re-run s09.")


def _run_full_data(tag):
    # GPU-MST path uses k=100 by default: the mutual-reachability graph (~1.17B edges)
    # fits VRAM comfortably and supports min_samples up to k-1=99. HDBSCAN_KNN_K overrides.
    env_k = os.environ.get("HDBSCAN_KNN_K")
    best = _best_available_k(tag)
    if env_k:
        k = int(env_k)
    elif best is not None:
        k = min(100, best)
    else:
        raise FileNotFoundError(
            f"No s04 kNN graph for tag '{tag}'. Run step 4 first. s09 is FULL-DATA "
            f"only — it never subsamples and never uses a PCA configuration.")
    if not os.path.exists(config.knn_neighbors_path_tag(tag, k)):
        raise FileNotFoundError(f"kNN graph for k={k} tag={tag} missing.")
    use_gpu = os.environ.get("HDBSCAN_CPU", "").lower() not in ("1", "true", "yes")
    n_full = np.load(config.knn_neighbors_path_tag(tag, k), mmap_mode="r").shape[0]
    logger.info(f"FULL-DATA HDBSCAN (tag={tag}, k={k}, "
                f"{'GPU-MST (cuGraph) + CPU extract' if use_gpu else 'CPU precomputed'})")

    # Input-fingerprint guard (B3): ONE guard file per (tag, k) covers every
    # per-setting cache below it (MST, single-linkage, full/leaf label npys) —
    # the v2 M-ladder swaps embeddings at the same N and same kNN filenames, so
    # existence-based checkpoints alone would silently reuse stale state.
    fp_inputs = [config.knn_neighbors_path_tag(tag, k),
                 config.knn_distances_path_tag(tag, k)]
    current_fp = config.pt_set_fingerprint(fp_inputs)
    fp_path = os.path.join(config.OUTPUT_DIR,
                           f"hdbscan_input_fingerprint_{tag}_k{k}.json")
    if os.path.exists(fp_path):
        try:
            with open(fp_path) as f:
                recorded_fp = json.load(f).get("input_fingerprint")
        except Exception:
            recorded_fp = None
        config.check_input_fingerprint(
            recorded_fp, current_fp, f"s09 HDBSCAN caches tag={tag} k={k}",
            log=logger,
            rebuild_hint=f"delete hdbscan_mst_{tag}_k{k}_*, hdbscan_sl_{tag}_k{k}_*, "
                         f"hdbscan_full_{tag}_* and this guard file")
    else:
        with open(fp_path + ".tmp", "w") as f:
            json.dump({"input_fingerprint": current_fp,
                       "inputs": [os.path.basename(p) for p in fp_inputs],
                       "variant": config.VARIANT, "tag": tag, "k": int(k)}, f,
                      indent=2)
        os.replace(fp_path + ".tmp", fp_path)

    # image_uid (the v2 join key) is carried through when the manifest has it;
    # under *_v2 its absence is a contract violation (B1 schema).
    import pyarrow.parquet as pq
    schema_names = set(pq.read_schema(config.manifest_path()).names)
    id_cols = ['image_id'] + (['image_uid'] if 'image_uid' in schema_names else [])
    if config.VARIANT.endswith("_v2") and 'image_uid' not in schema_names:
        raise RuntimeError(
            f"s09: manifest {config.manifest_path()} has no image_uid column "
            f"under v2 variant {config.VARIANT!r} — rebuild it with "
            f"build_corrected_manifest.py (image_id alone is not a safe key).")
    manifest_df = pd.read_parquet(config.manifest_path(), columns=id_cols)
    all_full_labels = {}
    noise_records = []

    # Group settings by effective min_samples — one (GPU) MST per min_samples, then a
    # cheap condense/extract per min_cluster_size on that MST.
    from collections import OrderedDict
    by_ms = OrderedDict()
    for params in config.HDBSCAN_SETTINGS:
        ms = min(params['min_samples'], k - 1)
        by_ms.setdefault(ms, []).append(params)

    M = None  # lazy CPU precomputed graph (only built if GPU MST is unavailable)
    for ms, plist in by_ms.items():
        single_linkage = None
        if use_gpu:
            # The single-linkage tree (label of the MST) is the expensive step
            # (~10 min/ms on 7.2M points); cache it per ms so re-runs and added
            # min_cluster_size tiers at the same ms reuse it instead of recomputing.
            sl_path = os.path.join(config.OUTPUT_DIR, f"hdbscan_sl_{tag}_k{k}_ms{ms}.npy")
            if os.path.exists(sl_path):
                single_linkage = np.load(sl_path)
                logger.info(f"  [CHECKPOINT] single-linkage ms={ms} loaded from cache")
            else:
                mst = _gpu_mst(tag, k, ms)
                if mst is not None:
                    from hdbscan._hdbscan_linkage import label
                    t1 = time.time()
                    single_linkage = label(mst)
                    np.save(sl_path, single_linkage)
                    logger.info(f"  [GPU MST] ms={ms}: single-linkage built + cached "
                                f"({time.time()-t1:.0f}s)")

        for params in plist:
            mcs = params['min_cluster_size']
            if mcs >= n_full:
                logger.info(f"  skip mcs={mcs} >= n={n_full:,} (degenerate: no cluster "
                            f"can satisfy min_cluster_size)")
                continue
            col_name = f"hdbscan_mcs{params['min_cluster_size']}_ms{params['min_samples']}"
            full_ckpt = os.path.join(config.OUTPUT_DIR,
                                     f"hdbscan_full_{tag}_{col_name}_labels.npy")
            if os.path.exists(full_ckpt):
                logger.info(f"  [CHECKPOINT] {col_name} exists")
                full_labels = np.load(full_ckpt)
            elif single_linkage is not None:
                from hdbscan._hdbscan_tree import condense_tree, compute_stability, get_clusters
                t1 = time.time()
                cond = condense_tree(single_linkage, min_cluster_size=mcs)
                full_labels, _, _ = get_clusters(cond, compute_stability(cond))
                full_labels = full_labels.astype(np.int32)
                logger.info(f"  [GPU] {col_name}: extracted in {time.time()-t1:.0f}s")
                np.save(full_ckpt, full_labels)
            else:  # CPU fallback: build the precomputed graph once, run hdbscan
                if M is None:
                    _refuse_cpu_at_scale(n_full)
                    M, _ = _knn_distance_graph(tag, k); M = _bridge_components(M)
                t1 = time.time()
                clusterer = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms,
                                            metric='precomputed',
                                            core_dist_n_jobs=config.HDBSCAN_N_JOBS)
                full_labels = clusterer.fit_predict(M).astype(np.int32)
                logger.info(f"  [CPU] {col_name}: {(time.time()-t1)/60:.1f} min")
                np.save(full_ckpt, full_labels); del clusterer; gc.collect()

            unique_labels = np.unique(full_labels)
            n_clusters = len(unique_labels) - (1 if (unique_labels == -1).any() else 0)
            n_noise = int((full_labels == -1).sum())
            pct_noise = n_noise / n_full * 100
            logger.info(f"    {col_name}: {n_clusters} clusters, {n_noise:,} noise ({pct_noise:.1f}%)")
            all_full_labels[col_name] = full_labels
            noise_records.append({
                'setting': col_name, 'min_cluster_size': params['min_cluster_size'],
                'min_samples': params['min_samples'], 'effective_min_samples': ms,
                'knn_k': k, 'tag': tag,
                'mode': 'gpu_mst' if single_linkage is not None else 'cpu_precomputed',
                'n_clusters': n_clusters, 'n_noise': n_noise, 'pct_noise': pct_noise,
            })

            # LEAF extraction (in addition to the default EOM): on a continuum-like
            # mutual-reachability hierarchy, EOM ("most stable") collapses to a few
            # giant chained clusters (observed: 2-3 clusters / ARI~0 vs Leiden on
            # native4096) — leaf extracts the FINE density modes instead, giving the
            # density paradigm a fair shot at Leiden-scale structure. The extra
            # hdbscan_*_leaf columns are consumed automatically by s07h (best-match
            # across all settings), s07e (paradigm labelings) and s14.
            # CPU parity (2026-06-05): the CPU fallback (used by the synthetic
            # validation battery) emits the same *_leaf columns via a second fit.
            leaf_col = col_name + "_leaf"
            leaf_ckpt = os.path.join(config.OUTPUT_DIR,
                                     f"hdbscan_full_{tag}_{leaf_col}_labels.npy")
            leaf_mode = 'gpu_mst_leaf' if single_linkage is not None else 'cpu_precomputed_leaf'
            if os.path.exists(leaf_ckpt):
                leaf_labels = np.load(leaf_ckpt)
            elif single_linkage is not None:
                from hdbscan._hdbscan_tree import condense_tree, compute_stability, get_clusters
                t1 = time.time()
                cond = condense_tree(single_linkage, min_cluster_size=mcs)
                leaf_labels, _, _ = get_clusters(cond, compute_stability(cond),
                                                 cluster_selection_method='leaf')
                leaf_labels = leaf_labels.astype(np.int32)
                logger.info(f"  [GPU] {leaf_col}: extracted in {time.time()-t1:.0f}s")
                np.save(leaf_ckpt, leaf_labels)
            else:
                if M is None:   # e.g. EOM restored from checkpoint, leaf not yet built
                    _refuse_cpu_at_scale(n_full)
                    M, _ = _knn_distance_graph(tag, k); M = _bridge_components(M)
                t1 = time.time()
                clusterer = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms,
                                            metric='precomputed',
                                            cluster_selection_method='leaf',
                                            core_dist_n_jobs=config.HDBSCAN_N_JOBS)
                leaf_labels = clusterer.fit_predict(M).astype(np.int32)
                logger.info(f"  [CPU] {leaf_col}: {(time.time()-t1)/60:.1f} min")
                np.save(leaf_ckpt, leaf_labels); del clusterer; gc.collect()
            u = np.unique(leaf_labels)
            ncl = len(u) - (1 if (u == -1).any() else 0)
            nnz = int((leaf_labels == -1).sum())
            logger.info(f"    {leaf_col}: {ncl} clusters, {nnz:,} noise ({nnz/n_full*100:.1f}%)")
            all_full_labels[leaf_col] = leaf_labels
            noise_records.append({
                'setting': leaf_col, 'min_cluster_size': params['min_cluster_size'],
                'min_samples': params['min_samples'], 'effective_min_samples': ms,
                'knn_k': k, 'tag': tag, 'mode': leaf_mode,
                'n_clusters': ncl, 'n_noise': nnz, 'pct_noise': nnz / n_full * 100,
            })
    if M is not None:
        del M
    gc.collect()

    df = manifest_df.copy()
    for col_name, labels in all_full_labels.items():
        df[col_name] = labels
    df.to_parquet(config.hdbscan_pointwise_labels_path(), index=False)
    logger.info(f"\nHDBSCAN full-data labels saved: {config.hdbscan_pointwise_labels_path()}")

    pd.DataFrame(noise_records).to_csv(config.hdbscan_noise_summary_path(), index=False)
    logger.info(f"Noise summary saved: {config.hdbscan_noise_summary_path()}")

    logger.info("\n--- HDBSCAN vs Leiden Contingency ---")
    # Compare against the REFERENCE Leiden k, not HDBSCAN's own kNN k.
    _contingency_vs_leiden(all_full_labels, tag, config.REF_K)


# (The legacy sample + 1-NN-lift path was removed 2026-06-03: s09 is FULL-DATA
# only — it never subsamples and never uses a PCA configuration.)


def run():
    logger.info("=" * 60)
    logger.info("STEP 9: Auxiliary HDBSCAN")
    logger.info("=" * 60)
    t0 = time.time()

    # Whole-step skip is v1-only (keeps registered v1 artifacts byte-untouched).
    # Under *_v2 the step ALWAYS runs _run_full_data: the per-setting label
    # caches make a resume cheap, the (tag,k) input-fingerprint guard inside
    # catches M-ladder staleness, and the pointwise parquet is re-consolidated
    # so newly added settings/columns are never silently missing (WSF minors).
    if (os.path.exists(config.hdbscan_pointwise_labels_path())
            and not config.VARIANT.endswith("_v2")):
        logger.info(f"[CHECKPOINT] HDBSCAN labels already exist: "
                    f"{config.hdbscan_pointwise_labels_path()}")
        return

    # s09 NEVER subsamples and NEVER uses a PCA configuration. It clusters ALL
    # 7.2M points via HDBSCAN on the canonical kNN graph of the ACTIVE (raw native)
    # tag. A missing graph is an ERROR — not a reason to silently coarsen the data.
    tag = config.active_reduction_tag()
    if _best_available_k(tag) is None and not os.environ.get("HDBSCAN_KNN_K"):
        raise FileNotFoundError(
            f"s09 HDBSCAN needs the s04 kNN graph for the canonical tag '{tag}' "
            f"(neighbors/distances_k*_{tag}.npy) — run step 4 first. s09 does NOT fall "
            f"back to subsampling or a PCA configuration.")
    _run_full_data(tag)

    logger.info(f"\nAuxiliary HDBSCAN complete in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    run()
