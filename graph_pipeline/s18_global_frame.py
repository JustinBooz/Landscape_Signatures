"""
Step 18: Global Measurement Frame for WS1  (standalone, NOT in run_pipeline.STEPS)
===================================================================================
The single global low-rank frame of `embedding_structure_experiment.md` §3.1 —
a **ruler, not a representation**: a rank-r PCA basis fit ONCE on a spatially-
uniform sample of the raw embeddings, in which every unit's subspace geometry is
then measured (small-n covariances are hopeless in raw 4096-D). r is set where
the global spectrum crosses the Marchenko–Pastur noise edge (capped). The first
`c_G` components define **G**, the global common mode (dashcam grammar), removed
first in the §3.2 G/R/L decomposition.

Outputs: ws1_global_frame_{tag}.npz  {mean, components (r×d), eigvals (d),
         r, c_G, n_sample, mp_edge}  +  ws1_global_frame_report.json.
Checkpointed. CPU-only (one streaming pass + one d×d eigh).

Run: LANDSCAPE_VARIANT=7b REDUCTION_TAG=native4096 \
       conda run -n baukultur_vpr python s18_global_frame.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

logger = config.setup_logging("s18_global_frame")


def frame_path(tag):
    return os.path.join(config.OUTPUT_DIR, f"ws1_global_frame_{tag}.npz")


def spatially_uniform_sample(n_target, seed):
    """Sample rows ~uniform over space: cap per h3_r7 cell (from s17), then top
    up randomly. Falls back to plain uniform if s17 hasn't run."""
    rng = np.random.default_rng(seed)
    up = os.path.join(config.OUTPUT_DIR, "ws1_units.parquet")
    man_n = pd.read_parquet(config.manifest_path(),
                            columns=["lv95_easting"]).shape[0]
    if not os.path.exists(up):
        logger.warning("ws1_units.parquet absent — plain uniform sample")
        return np.sort(rng.choice(man_n, size=min(n_target, man_n), replace=False))
    cells = pd.read_parquet(up, columns=["h3_r7"])["h3_r7"].to_numpy()
    order = rng.permutation(len(cells))
    # greedy per-cell cap chosen so the capped total ~ n_target
    df = pd.DataFrame({"cell": cells[order], "idx": order})
    ranks = df.groupby("cell").cumcount()
    n_cells = df.cell.nunique()
    cap = max(1, int(np.ceil(n_target / max(n_cells, 1))))
    take = df.idx.to_numpy()[(ranks < cap).to_numpy()]
    if len(take) > n_target:
        take = rng.choice(take, size=n_target, replace=False)
    logger.info(f"spatial sample: {len(take):,} rows from {n_cells:,} r7 cells "
                f"(cap {cap}/cell)")
    return np.sort(take)


def run(args):
    tag = config.active_reduction_tag()
    out = frame_path(tag)
    rep = os.path.join(config.OUTPUT_DIR, "ws1_global_frame_report.json")
    if os.path.exists(out) and not args.force:
        logger.info(f"[CHECKPOINT] {out} exists — skip (--force to rebuild)")
        return
    t0 = time.time()
    emb = config.load_reduced(tag)
    n, d = emb.shape
    rows = spatially_uniform_sample(min(args.n_sample, n), args.seed)
    ns = len(rows)
    logger.info(f"STEP 18: global frame | tag={tag} d={d} sample={ns:,}")

    # streaming mean + second moment
    mean = np.zeros(d, np.float64)
    M2 = np.zeros((d, d), np.float64)
    for s in range(0, ns, args.chunk):
        X = np.asarray(emb[rows[s:s + args.chunk]], dtype=np.float64)
        mean += X.sum(0)
        M2 += X.T @ X
        logger.info(f"  {min(s+args.chunk, ns):,}/{ns:,} ({time.time()-t0:.0f}s)")
    mean /= ns
    cov = M2 / ns - np.outer(mean, mean)
    logger.info("eigh…")
    w, V = np.linalg.eigh(cov)
    w = w[::-1]
    V = V[:, ::-1]

    # Marchenko–Pastur noise edge: sigma^2 from the bulk (median eigenvalue /
    # MP median for gamma), edge = sigma^2 (1+sqrt(gamma))^2
    gamma = d / ns
    bulk = np.median(w[w > 0])
    sigma2 = bulk / (1.0 - gamma) if gamma < 1 else bulk      # 1st-order bulk calib
    mp_edge = sigma2 * (1.0 + np.sqrt(gamma)) ** 2
    r = int(min(max(int((w > mp_edge).sum()), args.r_min), args.r_max, d))
    logger.info(f"MP edge={mp_edge:.3e} (gamma={gamma:.4f}) -> r={r} "
                f"(eigs>edge={(w > mp_edge).sum()}, cap [{args.r_min},{args.r_max}])")

    np.savez_compressed(out,
                        mean=mean.astype(np.float32),
                        components=V[:, :r].T.astype(np.float32),
                        eigvals=w.astype(np.float64),
                        r=r, c_G=args.c_g, n_sample=ns, mp_edge=mp_edge)
    var_r = float(w[:r].sum() / w.sum())
    var_G = float(w[:args.c_g].sum() / w.sum())
    report = {"variant": config.VARIANT, "tag": tag, "d": int(d), "r": r,
              "c_G": args.c_g, "n_sample": int(ns), "mp_edge": float(mp_edge),
              "gamma": float(gamma), "var_captured_r": var_r,
              "var_in_G": var_G,
              "top10_eigvals": w[:10].round(6).tolist(),
              "elapsed_s": round(time.time() - t0, 1)}
    with open(rep, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"wrote {out} (r={r} captures {var_r:.3f} of var; "
                f"G={args.c_g} comps = {var_G:.3f}) in {report['elapsed_s']}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sample", type=int, default=2_000_000)
    ap.add_argument("--chunk", type=int, default=100_000)
    ap.add_argument("--r-min", type=int, default=64)
    ap.add_argument("--r-max", type=int, default=384)
    ap.add_argument("--c-g", type=int, default=8,
                    help="components defining the global common mode G (pre-reg)")
    ap.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    ap.add_argument("--force", action="store_true")
    run(ap.parse_args())
