#!/usr/bin/env python
"""local_frames.py — persist the LOCAL FRAME of each spatial cell, and how fast
the frame rotates between neighbouring cells.

The per-cell outputs in the pipeline store only how many directions a place
varies along (rank/participation-ratio columns). This stores WHICH directions:
the eigenvalue spectrum and the leading eigenvectors of each cell's own
covariance, computed at a MATCHED sample size so cells are comparable, and the
principal angles between neighbouring cells' subspaces.

Sampling: one frame per scene (exact-LV95-coordinate group), a fixed number of
scenes per cell; cells that cannot supply that number are excluded and counted.

Outputs (variant OUTPUT_DIR):
  local_frames.npz            cell keys, spectra, bases (R x d, float32)
  local_frames_cells.parquet  per-cell: n available, spectrum summaries
  local_frames_angles.parquet neighbour pairs: principal angles + summary distance
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

GP = "/home/jubooz/landscape_signatures/graph_pipeline"
sys.path.insert(0, GP)
import config  # noqa: E402


def gpu():
    try:
        import torch
        if torch.cuda.is_available():
            return torch
    except Exception:
        pass
    return None


def frame_of(X, tor, R):
    """Top-R eigenvectors + full eigenvalue spectrum of the cell covariance.
    Gram trick: n << d here, so eigendecompose the n x n matrix."""
    n = X.shape[0]
    if tor is not None:
        t = tor.from_numpy(X).cuda().float()
        t = t - t.mean(0, keepdim=True)
        G = (t @ t.T) / max(n - 1, 1)
        w, U = tor.linalg.eigh(G)
        w = tor.flip(w, [0]).clamp(min=0)
        U = tor.flip(U, [1])
        V = t.T @ U[:, :R]
        V = V / V.norm(dim=0, keepdim=True).clamp(min=1e-9)
        out = w.cpu().numpy().astype(np.float32), V.T.cpu().numpy().astype(np.float32)
        del t, G, w, U, V
        tor.cuda.empty_cache()
        return out
    Xc = X - X.mean(0, keepdims=True)
    G = (Xc @ Xc.T) / max(n - 1, 1)
    w, U = np.linalg.eigh(G)
    w = w[::-1].clip(min=0)
    U = U[:, ::-1]
    V = Xc.T @ U[:, :R]
    V /= np.maximum(np.linalg.norm(V, axis=0, keepdims=True), 1e-9)
    return w.astype(np.float32), V.T.astype(np.float32)


def principal_angles(A, B):
    """A, B: (R, d) orthonormal-ish row bases -> angles in radians, ascending."""
    Qa = np.linalg.qr(A.T)[0]
    Qb = np.linalg.qr(B.T)[0]
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return np.arccos(np.clip(s, -1.0, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-col", default="h3_r6")
    ap.add_argument("--n-scenes", type=int, default=400,
                    help="matched scenes per cell (cells below this are excluded)")
    ap.add_argument("--rank", type=int, default=32, help="eigenvectors persisted")
    ap.add_argument("--seed", type=int, default=20260811)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N cells")
    a = ap.parse_args()

    out_npz = os.path.join(config.OUTPUT_DIR, "local_frames.npz")
    out_cells = os.path.join(config.OUTPUT_DIR, "local_frames_cells.parquet")
    out_ang = os.path.join(config.OUTPUT_DIR, "local_frames_angles.parquet")

    units = pd.read_parquet(os.path.join(config.OUTPUT_DIR, "ws1_units.parquet"),
                            columns=[a.cell_col])
    man = pd.read_parquet(config.manifest_path(),
                          columns=["lv95_easting", "lv95_northing"])
    n_rows = len(man)
    d = int(json.load(open(os.path.join(
        config.OUTPUT_DIR, "embeddings_normed_shape.json")))["shape"][1])
    emb = np.memmap(os.path.join(config.OUTPUT_DIR, "embeddings_normed.mmap"),
                    dtype=np.float16, mode="r", shape=(n_rows, d))
    scene = pd.util.hash_pandas_object(
        man[["lv95_easting", "lv95_northing"]].round(3), index=False).to_numpy()
    df = pd.DataFrame({"cell": units[a.cell_col].to_numpy(), "scene": scene,
                       "row": np.arange(n_rows),
                       "e": man.lv95_easting.to_numpy(),
                       "n": man.lv95_northing.to_numpy()})
    tor = gpu()
    rng = np.random.default_rng(a.seed)
    print(f"[frames] cell={a.cell_col} matched_n={a.n_scenes} rank={a.rank} "
          f"d={d} device={'cuda' if tor else 'cpu'}", flush=True)

    keys, spectra, bases, rows = [], [], [], []
    cells = df.cell.unique()
    if a.limit:
        cells = cells[:a.limit]
    excluded = 0
    for i, c in enumerate(cells):
        sub = df[df.cell == c]
        sc = sub.groupby("scene")["row"].first()
        if len(sc) < a.n_scenes:
            excluded += 1
            continue
        idx = np.sort(rng.choice(sc.to_numpy(), a.n_scenes, replace=False))
        X = np.asarray(emb[idx], dtype=np.float32)
        w, V = frame_of(X, tor, a.rank)
        p = w / max(w.sum(), 1e-12)
        keys.append(str(c)); spectra.append(w[:256]); bases.append(V)
        rows.append({"cell": str(c), "n_scenes_available": int(len(sc)),
                     "n_frames": int(len(sub)),
                     "pr_id": float(1.0 / np.sum(p ** 2)),
                     "rank90": int(np.searchsorted(np.cumsum(p), 0.90) + 1),
                     "top1_share": float(p[0]),
                     "e": float(sub.e.mean()), "n_coord": float(sub.n.mean())})
        if (i + 1) % 100 == 0:
            print(f"[frames]   {len(keys)} cells kept / {i+1} seen", flush=True)

    cells_df = pd.DataFrame(rows)
    cells_df.to_parquet(out_cells, index=False)
    L = max(len(s) for s in spectra)
    np.savez_compressed(out_npz, keys=np.array(keys),
                        spectra=np.array([np.pad(s, (0, L - len(s))) for s in spectra],
                                         np.float32),
                        bases=np.stack(bases).astype(np.float32))
    print(f"[frames] kept {len(keys)} cells, excluded {excluded} below matched n",
          flush=True)

    # neighbour pairs: cells within 1.6x the median nearest-neighbour spacing
    P = cells_df[["e", "n_coord"]].to_numpy()
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    dists, _ = tree.query(P, k=2)
    step = float(np.median(dists[:, 1]))
    pairs = tree.query_pairs(r=1.6 * step, output_type="ndarray")
    arec = []
    for i, j in pairs:
        ang = principal_angles(bases[i], bases[j])
        arec.append({"cell_a": keys[i], "cell_b": keys[j],
                     "dist_m": float(np.hypot(*(P[i] - P[j]))),
                     "theta1_deg": float(np.degrees(ang[0])),
                     "theta_mean_deg": float(np.degrees(ang).mean()),
                     "chordal": float(np.sqrt(np.sum(np.sin(ang) ** 2)))})
    ang_df = pd.DataFrame(arec)
    ang_df.to_parquet(out_ang, index=False)
    print(f"[frames] {len(ang_df)} neighbour pairs (spacing {step:.0f} m)")
    if len(ang_df):
        print(ang_df[["theta1_deg", "theta_mean_deg", "chordal"]]
              .describe().round(2).to_string())


if __name__ == "__main__":
    main()
