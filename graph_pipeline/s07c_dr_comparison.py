"""
Step 07c: DR Method Comparison (PCA vs UMAP vs PaCMAP)
======================================================
Quantifies how clustering structure differs across dimensionality-reduction
methods by computing ARI / NMI between the clusterings each reduction produces
at the reference Leiden configuration (REF_K / REF_GRAPH / REF_RES / REF_SEED).

This is the deliverable that answers "non-linear DR for comparison": it scores
every reduction against the PCA reference and pairwise against each other.

Variant-aware (LANDSCAPE_VARIANT). Output: dr_method_comparison.csv
"""

import os
import sys
import glob
import re
import argparse
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

logger = config.setup_logging("s07c_dr_comparison")


def _discover_ref_tags():
    """Find reduction tags that have a Leiden run at the reference config."""
    # Build the reference filename pattern and reverse out the tag.
    res_str = f"{config.REF_RES:.2f}".replace(".", "")
    suffix = f"_k{config.REF_K}_{config.REF_GRAPH}_res{res_str}_seed{config.REF_SEED}.npy"
    prefix = "leiden_"
    tags = []
    for p in glob.glob(os.path.join(config.OUTPUT_DIR, f"{prefix}*{suffix}")):
        base = os.path.basename(p)
        tag = base[len(prefix):-len(suffix)]
        if tag:
            tags.append(tag)
    return sorted(set(tags))


def _load_labels(tag):
    p = config.leiden_labels_path_tag(tag, config.REF_K, config.REF_GRAPH,
                                      config.REF_RES, config.REF_SEED)
    if not os.path.exists(p):
        return None
    return np.load(p)


def run(reference_tag, tags, sample):
    logger.info("=" * 60)
    logger.info(f"STEP 7c: DR comparison (variant={config.VARIANT})")
    logger.info("=" * 60)

    if not tags:
        tags = _discover_ref_tags()
    logger.info(f"reference: {reference_tag} | tags: {tags}")

    labels = {}
    for t in sorted(set(tags) | {reference_tag}):
        lab = _load_labels(t)
        if lab is None:
            logger.warning(f"  no reference-config Leiden labels for tag '{t}', skipping")
            continue
        labels[t] = lab
    if reference_tag not in labels:
        logger.warning(f"reference tag '{reference_tag}' has no labels; "
                       f"pairwise only.")

    # optional subsample (ARI/NMI are O(n); full is fine but allow speed-up)
    idx = None
    if sample:
        n = len(next(iter(labels.values())))
        rng = np.random.RandomState(config.RANDOM_STATE)
        idx = rng.choice(n, min(sample, n), replace=False)

    def _pair(a, b):
        la = labels[a] if idx is None else labels[a][idx]
        lb = labels[b] if idx is None else labels[b][idx]
        return (adjusted_rand_score(la, lb),
                normalized_mutual_info_score(la, lb))

    rows = []
    present = list(labels.keys())
    for a, b in itertools.combinations(present, 2):
        ari, nmi = _pair(a, b)
        vs_ref = reference_tag in (a, b)
        rows.append({"reduction_a": a, "reduction_b": b,
                     "ari": ari, "nmi": nmi, "vs_reference": vs_ref,
                     "n_clusters_a": int(len(np.unique(labels[a]))),
                     "n_clusters_b": int(len(np.unique(labels[b])))})
        logger.info(f"  {a} vs {b}: ARI={ari:.4f} NMI={nmi:.4f}")

    df = pd.DataFrame(rows)
    out = config.dr_method_comparison_path()
    df.to_csv(out, index=False)
    logger.info(f"\nwrote {out} ({len(df)} pairs)")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference-tag", default=config.active_reduction_tag())
    ap.add_argument("--tags", nargs="*", default=None,
                    help="reduction tags to compare (default: auto-discover)")
    ap.add_argument("--sample", type=int, default=0,
                    help="optional subsample size for ARI/NMI (0 = use all rows)")
    args = ap.parse_args()
    run(reference_tag=args.reference_tag, tags=args.tags, sample=(args.sample or None))
