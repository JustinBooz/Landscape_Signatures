#!/usr/bin/env python3
"""Map the semantic-subspace fields over Switzerland (project_semantic_subspaces.md).

For every one of the 7.2M frames, project z_img onto the saved architecture and
vegetation subspaces, assign each to a style/biome cluster, and render the
DOMINANT cluster per 2 km LV95 cell. This visualizes the F-1 finding: the arch
subspace carries regional signal at the frame/cell level (canton lift 3.35x)
even though amplifying it did not reorganize the global Leiden typology.

Outputs (repo): outputs/subspaces/maps/{arch_style_field,veg_field}.png + .json.
CPU-only, read-only inputs (streams embeddings_normed once).
"""
import argparse
import json
import os
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

import numpy as np

from . import data as _data

GP = _data.gp_config.OUTPUT_DIR
SUB = f"{GP}/subspaces"
MAPS = f"{SUB}/maps"
CELL_M = 2000.0


def _coords():
    import pyarrow.parquet as pq
    m = pq.read_table(_data.gp_config.manifest_path(),
                      columns=["global_index", "lv95_easting", "lv95_northing"])
    assert np.array_equal(m.column("global_index").to_numpy(zero_copy_only=False),
                          np.arange(m.num_rows))
    return (m.column("lv95_easting").to_numpy(zero_copy_only=False).astype(np.float64),
            m.column("lv95_northing").to_numpy(zero_copy_only=False).astype(np.float64))


def _project_and_cluster(mm, B, zmean, k, sample_n, chunk, seed):
    """Fit MiniBatchKMeans on a projected sample, then assign every row's cluster."""
    from sklearn.cluster import MiniBatchKMeans
    N = mm.shape[0]
    samp = np.sort(np.random.default_rng(seed).choice(N, sample_n, replace=False))
    zs = np.ascontiguousarray(mm[samp]).astype(np.float32)
    zs /= np.clip(np.linalg.norm(zs, axis=1, keepdims=True), 1e-8, None)
    proj_s = (zs - zmean) @ B
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=10,
                         batch_size=4096).fit(proj_s)
    labels = np.empty(N, dtype=np.int16)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        z = np.ascontiguousarray(mm[s:e]).astype(np.float32)
        z /= np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-8, None)
        labels[s:e] = km.predict((z - zmean) @ B).astype(np.int16)
    return labels


def _dominant_grid(labels, E, N, k):
    gp = _data.gp_config
    ncol = int((gp.MAX_EASTING - gp.MIN_EASTING) / CELL_M) + 1
    nrow = int((gp.MAX_NORTHING - gp.MIN_NORTHING) / CELL_M) + 1
    col = np.clip(((E - gp.MIN_EASTING) / CELL_M).astype(np.int64), 0, ncol - 1)
    row = np.clip(((N - gp.MIN_NORTHING) / CELL_M).astype(np.int64), 0, nrow - 1)
    cell = row * ncol + col
    counts = np.zeros((nrow * ncol, k), dtype=np.int32)
    np.add.at(counts, (cell, labels), 1)
    total = counts.sum(1)
    dom = np.where(total > 0, counts.argmax(1), -1).reshape(nrow, ncol)
    return dom, total.reshape(nrow, ncol)


def _render(dom, total, k, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import colors as mcolors
    base = plt.get_cmap("tab20" if k > 10 else "tab10")(np.arange(k))
    cmap = mcolors.ListedColormap(np.vstack([[0.92, 0.92, 0.92, 1.0], base]))
    img = np.where(total > 0, dom + 1, 0)
    fig, ax = plt.subplots(figsize=(12, 8), dpi=120)
    gp = _data.gp_config
    ax.imshow(img, origin="lower", cmap=cmap, vmin=0, vmax=k,
              extent=(gp.MIN_EASTING/1000, gp.MAX_EASTING/1000,
                      gp.MIN_NORTHING/1000, gp.MAX_NORTHING/1000),
              interpolation="nearest")
    ax.set_title(title); ax.set_xlabel("LV95 easting (km)"); ax.set_ylabel("northing (km)")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch-k", type=int, default=10)
    ap.add_argument("--veg-k", type=int, default=8)
    ap.add_argument("--sample-n", type=int, default=300000)
    ap.add_argument("--chunk", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(MAPS, exist_ok=True)
    t0 = time.time()
    mm = _data.open_embedding_memmap()
    zmean = np.load(f"{SUB}/z_mean.npy").astype(np.float32)
    E, Nn = _coords()

    for name, basis_file, k in [("arch_style_field", "B_arch_perp.npy", args.arch_k),
                                ("veg_field", "B_veg.npy", args.veg_k)]:
        B = np.load(f"{SUB}/{basis_file}").astype(np.float32)
        print(f"[map] {name}: projecting + clustering (k={k}) ...", flush=True)
        lab = _project_and_cluster(mm, B, zmean, k, args.sample_n, args.chunk, args.seed)
        dom, total = _dominant_grid(lab, E, Nn, k)
        title = ("Architectural-style field (dominant style cluster / 2 km cell)"
                 if "arch" in name else
                 "Vegetation/biome field (dominant cluster / 2 km cell)")
        _render(dom, total, k, title, f"{MAPS}/{name}.png")
        occ = int((total > 0).sum())
        json.dump({"field": name, "k": k, "occupied_cells": occ,
                   "cell_m": CELL_M}, open(f"{MAPS}/{name}.json", "w"), indent=2)
        print(f"[map] wrote {MAPS}/{name}.png ({occ:,} cells, {time.time()-t0:.0f}s)", flush=True)
    print(f"[map] done in {time.time()-t0:.0f}s -> {MAPS}/", flush=True)


if __name__ == "__main__":
    main()
