"""
Step 07b: Per-Cluster Confidence
================================
For each cluster in the reference clustering, computes the best-matching cluster 
Jaccard against every perturbation run. Aggregates into seed, k, graph, and resolution stability.

Outputs:
  - cluster_confidence.parquet
"""

import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import rigor
from leiden_parallel import REF_PCA, REF_K, REF_GRAPH, REF_RES, REF_SEED

logger = config.setup_logging("s07b_cluster_confidence")

def get_labels(pca_dim, k, graph_type, res, seed):
    path = config.leiden_labels_path_tag(config.active_reduction_tag(), k, graph_type, res, seed)
    if not os.path.exists(path):
        return None
    return np.load(path)

def compute_best_jaccard(ref_labels, pert_labels, ref_clusters):
    """Best matching Jaccard per ref cluster. Delegates to the sparse-safe
    audit primitive (numerically identical to the dense crosstab it replaces
    — a dense K x K crosstab allocates 282 GiB at v2's fragment-heavy
    K=194,577 and can never be materialized)."""
    j = rigor.best_match_jaccard(ref_labels, pert_labels)
    return {c: float(j.get(c, 0.0)) for c in ref_clusters}

def run():
    logger.info("=" * 60)
    logger.info("STEP 7b: Per-Cluster Confidence")
    logger.info("=" * 60)

    t0 = time.time()

    # Load reference labels
    ref_labels = get_labels(REF_PCA, REF_K, REF_GRAPH, REF_RES, REF_SEED)
    if ref_labels is None:
        logger.error("Reference clustering not found. Cannot compute confidence.")
        return

    ref_clusters = np.unique(ref_labels)
    n_clusters = len(ref_clusters)
    logger.info(f"Computing confidence for {n_clusters} reference clusters.")

    # Data structures to accumulate scores. We keep the original one-sided
    # best-match Jaccard AND add the bidirectional (split+merge-penalizing)
    # stability from rigor.bidirectional_stability (audit item 10), so the
    # candidate flag can use the stricter metric.
    seed_scores = {c: [] for c in ref_clusters}
    k_scores = {c: [] for c in ref_clusters}
    graph_scores = {c: [] for c in ref_clusters}
    res_scores = {c: [] for c in ref_clusters}
    seed_bd = {c: [] for c in ref_clusters}
    k_bd = {c: [] for c in ref_clusters}
    graph_bd = {c: [] for c in ref_clusters}
    res_bd = {c: [] for c in ref_clusters}

    def _accumulate(l2, score_store, bd_store):
        j_dict = compute_best_jaccard(ref_labels, l2, ref_clusters)
        bd = rigor.bidirectional_stability(ref_labels, l2)
        for c in ref_clusters:
            score_store[c].append(j_dict[c])
            bd_store[c].append(bd.get(c, {}).get("stability", 0.0))

    # 1. Seed stability
    for seed in [1, 2, 3, 4]:
        l2 = get_labels(REF_PCA, REF_K, REF_GRAPH, REF_RES, seed)
        if l2 is not None:
            _accumulate(l2, seed_scores, seed_bd)

    # 2. k stability
    for k in [50, 200]:
        l2 = get_labels(REF_PCA, k, REF_GRAPH, REF_RES, REF_SEED)
        if l2 is not None:
            _accumulate(l2, k_scores, k_bd)

    # 3. graph stability
    for g in ['mutual', 'mutual_snn_jaccard']:
        l2 = get_labels(REF_PCA, REF_K, g, REF_RES, REF_SEED)
        if l2 is not None:
            _accumulate(l2, graph_scores, graph_bd)

    # 4. resolution stability
    for res in [0.25, 0.5, 2.0, 4.0]:
        l2 = get_labels(REF_PCA, REF_K, REF_GRAPH, res, REF_SEED)
        if l2 is not None:
            _accumulate(l2, res_scores, res_bd)

    # Aggregate. An axis with ZERO perturbation runs is UNMEASURED, not
    # perfectly unstable: it must be NaN, never 0.0 (a silent 0.0 k_stability
    # from missing k=50/200 graphs poisoned the overall confidence downstream —
    # WSF_READINESS §2 core). The overall confidence averages only the MEASURED
    # axes (nanmean); it is NaN iff no axis was measured at all.
    missing_axes = [name for name, store in
                    (("seed", seed_scores), ("k_value", k_scores),
                     ("graph", graph_scores), ("resolution", res_scores))
                    if not store[ref_clusters[0]]]
    for name in missing_axes:
        logger.warning(
            f"AXIS '{name}' HAS ZERO PERTURBATION RUNS — emitting NaN (not 0.0) "
            f"for its per-cluster stability; overall_cluster_confidence averages "
            f"the measured axes only. Run the missing perturbation configs "
            f"before treating confidence as complete.")

    records = []
    for c in ref_clusters:
        s_seed = np.mean(seed_scores[c]) if seed_scores[c] else float('nan')
        s_k = np.mean(k_scores[c]) if k_scores[c] else float('nan')
        s_graph = np.mean(graph_scores[c]) if graph_scores[c] else float('nan')
        s_res = np.mean(res_scores[c]) if res_scores[c] else float('nan')
        overall = float(np.nanmean([s_seed, s_k, s_graph, s_res]))

        b_seed = np.mean(seed_bd[c]) if seed_bd[c] else float('nan')
        b_k = np.mean(k_bd[c]) if k_bd[c] else float('nan')
        b_graph = np.mean(graph_bd[c]) if graph_bd[c] else float('nan')
        b_res = np.mean(res_bd[c]) if res_bd[c] else float('nan')
        overall_bd = float(np.nanmean([b_seed, b_k, b_graph, b_res]))

        records.append({
            'cluster_id': c,
            'seed_stability': float(s_seed),
            'k_stability': float(s_k),
            'graph_stability': float(s_graph),
            'resolution_stability': float(s_res),
            'overall_cluster_confidence': float(overall),
            'seed_stability_bidir': float(b_seed),
            'k_stability_bidir': float(b_k),
            'graph_stability_bidir': float(b_graph),
            'resolution_stability_bidir': float(b_res),
            'overall_cluster_confidence_bidir': float(overall_bd),
        })

    df = pd.DataFrame(records)
    out_path = config.cluster_confidence_path()
    df.to_parquet(out_path, index=False)
    
    logger.info(f"Saved cluster confidence scores: {out_path}")
    logger.info(f"Time: {(time.time() - t0) / 60:.1f} min")

if __name__ == "__main__":
    run()
