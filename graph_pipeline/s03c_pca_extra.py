"""
Step 03c: Extra PCA dimension(s)
=================================
Computes PCA at additional dimension(s) (default 1024) by reusing the tested
IncrementalPCA fit/transform from s03_pca, WITHOUT touching pca_selected_dim.txt
or the selection logic — so the in-flight PCA-512 run is unaffected.

Variant-aware (LANDSCAPE_VARIANT). Produces pca_{dim}.mmap (+ shape json), which
the downstream stages reach via REDUCTION_TAG=pca{dim}.
"""

import os
import sys
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import s03_pca

logger = config.setup_logging("s03c_pca_extra")


def run(dims):
    emb = s03_pca._load_normed_embeddings()
    logger.info(f"variant={config.VARIANT} dim_in={config.EMBEDDING_DIM} "
                f"rows={emb.shape[0]:,}; extra PCA dims={dims}")
    for dim in dims:
        if dim > config.EMBEDDING_DIM:
            logger.warning(f"  skipping PCA-{dim}: exceeds input dim "
                           f"{config.EMBEDDING_DIM}")
            continue
        t0 = time.time()
        logger.info(f"\n--- PCA-{dim} ---")
        explained = s03_pca._run_pca_for_dim(dim, emb)
        logger.info(f"  PCA-{dim} explained_variance={explained} "
                    f"({(time.time()-t0)/60:.1f} min)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", nargs="+", type=int, default=[1024])
    args = ap.parse_args()
    run(args.dims)
