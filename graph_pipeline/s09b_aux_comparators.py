"""
Step 09b: FINCH comparator  (FULL-DATA, no microclusters)
=========================================================
FINCH (First Integer Neighbor Clustering Hierarchy, Sarfraz et al. 2019) as a
parameter-free hierarchical comparator for the reference Leiden partition — run on
ALL 7.2M points, NOT on coarsened microcluster centroids.

FINCH builds a partition from the first-nearest-neighbor relation: points i and j
are linked if j = κ(i), or i = κ(j), or κ(i) = κ(j) (shared first neighbor); the
connected components are the first partition. Each next level applies the same rule
to the current clusters' centroids, merging them — a parameter-free hierarchy of
partitions with geometrically decreasing cluster counts.

This native implementation reuses the s04 kNN (κ = each point's first non-self
neighbor) and computes the linkage with **connected-components over an O(n)-edge
graph** (a star per shared-κ group instead of an O(m²) clique), so the shared-
neighbor rule scales to 7.2M with no hub blow-up. Centroids at each level are
accumulated by streaming scatter-add (never materialized in full). NO subsample, NO
PCA, NO microcluster coarsening — consistent with the full-data canonical principle.

Outputs:
  - finch_labels.parquet   (global_index + finch_level{L}_label per hierarchy level)
  - finch_vs_leiden.csv    (per-level ARI/NMI vs the reference Leiden partition)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from s09_hdbscan_aux import _best_available_k

logger = config.setup_logging("s09b_aux_comparators")

CHUNK = 200_000
MIN_CLUSTERS = 2          # stop the hierarchy when a level reaches this few clusters
MAX_LEVELS = 12


def _first_neighbor_full(tag):
    """κ(i) = first NON-self s04 neighbor of every point i (full 7.2M)."""
    k = _best_available_k(tag)
    if k is None:
        raise FileNotFoundError(
            f"s09b FINCH needs the s04 kNN for tag '{tag}' — run step 4 first. "
            f"It is FULL-DATA and never falls back to microclusters/PCA.")
    nbr = np.load(config.knn_neighbors_path_tag(tag, k), mmap_mode="r")   # (n, k)
    n = nbr.shape[0]
    kappa = np.empty(n, dtype=np.int64)
    rows = np.arange(n)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        block = np.asarray(nbr[s:e])
        self_id = rows[s:e][:, None]
        valid = (block != self_id) & (block >= 0)              # first non-self, valid id
        first = np.argmax(valid, axis=1)
        kappa[s:e] = block[np.arange(e - s), first]
    return kappa, n


def _components_finch(kappa, n):
    """Connected components of the FINCH linkage (i~κ(i), plus a star per shared-κ
    group so points with the same first neighbor are linked) — O(n) edges."""
    idx = np.arange(n)
    order = np.argsort(kappa, kind="stable")
    ks = kappa[order]
    grp_start = np.concatenate(([True], ks[1:] != ks[:-1]))
    reps = np.empty(n, dtype=np.int64)
    reps[order] = order[np.maximum.accumulate(np.where(grp_start, np.arange(n), 0))]
    rows = np.concatenate([idx, idx])
    cols = np.concatenate([kappa, reps])
    A = sp.csr_matrix((np.ones(rows.size, np.int8), (rows, cols)), shape=(n, n))
    ncomp, labels = connected_components(A, directed=False)
    return ncomp, labels.astype(np.int64)


def _centroids_streamed(red, labels, n_clusters):
    """L2-normed centroid per cluster via streaming scatter-add (no full matrix).
    float32 accumulator so a large first-level partition (up to ~millions of
    clusters x d) stays memory-bounded — never materializes the 7.2M x d matrix."""
    n, d = red.shape
    logger.info(f"    accumulating {n_clusters:,} centroids "
                f"({n_clusters * d * 4 / 1e9:.1f} GB float32)...")
    S = np.zeros((n_clusters, d), dtype=np.float32)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        X = np.asarray(red[s:e], dtype=np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        np.add.at(S, labels[s:e], X)
    S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)
    return S


def _first_neighbor_matrix(C):
    """κ for a small centroid matrix (faiss, GPU if available)."""
    import faiss
    m, d = C.shape
    index = faiss.IndexFlatIP(d)
    if faiss.get_num_gpus() > 0:
        index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
    Cc = np.ascontiguousarray(C, dtype=np.float32)
    index.add(Cc)
    _, I = index.search(Cc, 2)               # self + first neighbor
    return np.where(I[:, 0] != np.arange(m), I[:, 0], I[:, 1]).astype(np.int64)


def run():
    logger.info("=" * 60)
    logger.info("STEP 9b: FINCH comparator (full-data)")
    logger.info("=" * 60)
    t0 = time.time()
    out = config.finch_labels_path()
    if os.path.exists(out):
        logger.info(f"[CHECKPOINT] FINCH labels exist: {out}")
        return

    tag = config.active_reduction_tag()
    red = config.load_reduced(tag, mode="r")
    n = red.shape[0]
    logger.info(f"  tag={tag}, {n:,} points (full-data, no microclusters)")

    # Level 1: first-neighbor connected components over ALL points.
    kappa, _ = _first_neighbor_full(tag)
    ncomp, labels = _components_finch(kappa, n)
    levels = [labels.copy()]
    logger.info(f"  FINCH level 1: {ncomp:,} clusters")

    # MEMORY GUARD: the level-2 merge needs an (ncomp, d) float32 centroid array. If
    # level 1 is so granular that this would blow the RAM budget, bail out CLEANLY
    # (FINCH is a secondary comparator) instead of OOM-ing the box mid-run.
    d = red.shape[1]
    need_gb = ncomp * d * 4 / 1e9
    budget_gb = float(os.environ.get("FINCH_MEM_BUDGET_GB", "60"))
    if need_gb > budget_gb:
        raise MemoryError(
            f"s09b FINCH: level-1 has {ncomp:,} clusters; centroids would need "
            f"{need_gb:.0f} GB (> {budget_gb:.0f} GB budget). Skipping FINCH — it is a "
            f"secondary comparator; raise FINCH_MEM_BUDGET_GB to force it.")

    # Higher levels: merge current clusters via their centroids' first-neighbor graph.
    cur = labels; ncur = ncomp
    for lvl in range(2, MAX_LEVELS + 1):
        if ncur <= MIN_CLUSTERS:
            break
        C = _centroids_streamed(red, cur, ncur)
        kc = _first_neighbor_matrix(C)
        nmerged, merge = _components_finch(kc, ncur)
        if nmerged >= ncur:                  # no further merging possible
            break
        cur = merge[cur]                     # lift cluster-merge back to points
        ncur = nmerged
        levels.append(cur.copy())
        logger.info(f"  FINCH level {lvl}: {ncur:,} clusters")

    manifest = pd.read_parquet(config.manifest_path(), columns=["image_id"])
    df = manifest.copy()
    for i, lab in enumerate(levels, start=1):
        df[f"finch_level{i}_label"] = lab.astype(np.int32)
    df.to_parquet(out + ".tmp", index=False); os.replace(out + ".tmp", out)
    logger.info(f"FINCH labels saved: {out}")

    # Agreement vs the reference Leiden partition.
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    lp = config.leiden_labels_path_tag(tag, config.REF_K, config.REF_GRAPH,
                                       config.REF_RES, config.REF_SEED)
    if os.path.exists(lp):
        leiden = np.load(lp)
        rows = []
        for i, lab in enumerate(levels, start=1):
            ari = float(adjusted_rand_score(leiden, lab))
            nmi = float(normalized_mutual_info_score(leiden, lab))
            rows.append({"finch_level": i, "n_clusters": int(np.unique(lab).size),
                         "ari_vs_leiden": ari, "nmi_vs_leiden": nmi})
            logger.info(f"  level {i} vs Leiden: ARI={ari:.4f}, NMI={nmi:.4f}, "
                        f"clusters={np.unique(lab).size}")
        pd.DataFrame(rows).to_csv(os.path.join(config.OUTPUT_DIR, "finch_vs_leiden.csv"),
                                  index=False)
    logger.info(f"\nFINCH comparator complete in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    run()
