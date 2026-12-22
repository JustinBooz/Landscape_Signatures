"""Query-centred geographic predictability of accepted v2 exterior place profiles.

This is an exploratory instrument. See v2/localizability_v2_pilot_20260929.md.
No dense geographic or visual all-pairs matrix is constructed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import faiss
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/direction_atlas_r1024/cell_means.npz"
MANIFEST = ROOT / "graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/manifest.parquet"
ORIGINAL_ROW = ROOT / "graph_pipeline/outputs_v2_vitl_exterior_v1_geometry/original_row.npy"
FRAME_CELL = ROOT / "v2/partition/frame_cell.npy"
CELLS = ROOT / "v2/partition/cells.parquet"
OUT = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/localizability_v2_pilot_20260929"
K_LADDER = (32, 64, 128, 256, 512, 1024)
R0 = 1000.0
PRIOR_N = 4096


def source_codes(cell_ids: np.ndarray) -> tuple[np.ndarray, list[str], np.ndarray]:
    path = OUT / "source_codes.npz"
    if path.exists():
        a = np.load(path)
        return a["dominant"], a["names"].tolist(), a["purity"]
    compact_source = pd.read_parquet(MANIFEST, columns=["source"])["source"]
    codes, names = pd.factorize(compact_source, sort=True)
    del compact_source
    orig = np.load(ORIGINAL_ROW, mmap_mode="r")
    frame_cell = np.load(FRAME_CELL, mmap_mode="r")
    if len(orig) != len(codes):
        raise RuntimeError("Manifest/original-row length mismatch")
    block = np.asarray(frame_cell[orig], dtype=np.int64)
    idx = np.searchsorted(cell_ids, block)
    valid = (idx < len(cell_ids)) & (cell_ids[idx.clip(max=len(cell_ids) - 1)] == block)
    nsrc = len(names)
    counts = np.bincount(idx[valid] * nsrc + codes[valid], minlength=len(cell_ids) * nsrc).reshape(-1, nsrc)
    dom = counts.argmax(axis=1).astype(np.int16)
    purity = (counts.max(axis=1) / np.maximum(1, counts.sum(axis=1))).astype(np.float32)
    np.savez_compressed(path, dominant=dom, purity=purity, names=np.asarray(names, dtype="U40"), counts=counts)
    return dom, names.tolist(), purity


def geographic_blocks(coords: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = np.floor(coords / size).astype(np.int32)
    _, inverse, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    return inverse, counts, grid


def prior_representatives(coords: np.ndarray, size: float, seed: int) -> np.ndarray:
    blocks, _, _ = geographic_blocks(coords, size)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(blocks)), blocks))
    first = np.unique(blocks[order], return_index=True)[1]
    reps = order[first]
    if len(reps) > PRIOR_N:
        reps = rng.choice(reps, PRIOR_N, replace=False)
    return reps


def neighbors(x: np.ndarray) -> np.ndarray:
    path = OUT / "neighbors.npy"
    if path.exists():
        a = np.load(path, mmap_mode="r")
        if a.shape[0] == len(x) and a.shape[1] == 1537:
            return a
    faiss.omp_set_num_threads(min(os.cpu_count() or 1, 24))
    index = faiss.IndexFlatL2(x.shape[1])
    index.add(x)
    n = len(x)
    mm = np.lib.format.open_memmap(path, mode="w+", dtype="int32", shape=(n, 1537))
    for start in range(0, n, 256):
        _, ids = index.search(x[start : start + 256], 1537)
        mm[start : start + len(ids)] = ids
        if start % 4096 == 0:
            print(f"Exact full-profile visual neighbours: {start + len(ids):,}/{n:,}", flush=True)
    mm.flush()
    return np.load(path, mmap_mode="r")


def one_score(
    query_xy: np.ndarray,
    donor_xy: np.ndarray,
    prior_xy: np.ndarray,
    weights: np.ndarray,
    r0: float,
    ladder: tuple[int, ...] = K_LADDER,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Score ordered visual donors. Faraway tight clusters cannot score well."""
    dp = np.sqrt(np.sum((prior_xy - query_xy) ** 2, axis=1))
    dp = np.sort(dp[dp >= r0])
    dv = np.sqrt(np.sum((donor_xy - query_xy) ** 2, axis=1))
    eligible = dv >= r0
    dv = dv[eligible][: ladder[-1]]
    w = weights[eligible][: ladder[-1]]
    f = np.searchsorted(dp, dv, side="right") / max(len(dp), 1)
    cw = np.cumsum(w)
    cfw = np.cumsum(w * f)
    cw2 = np.cumsum(w * w)
    values = np.full(len(ladder), np.nan, dtype=np.float32)
    neff = np.zeros(len(ladder), dtype=np.float32)
    qdist = np.full(len(ladder), np.nan, dtype=np.float32)
    for t, k in enumerate(ladder):
        if len(dv) >= k and cw[k - 1] > 0:
            values[t] = 0.5 - cfw[k - 1] / cw[k - 1]
            neff[t] = cw[k - 1] ** 2 / cw2[k - 1]
            qdist[t] = np.median(dv[:k])
    return values, neff, qdist, dv, len(dp)


def known_answers() -> None:
    q = np.array([0.0, 0.0])
    prior = np.column_stack((np.linspace(2, 100, 1000), np.zeros(1000)))
    near = np.tile([10.0, 0.0], (32, 1))
    far = np.tile([90.0, 0.0], (32, 1))
    w = np.ones(32)
    a = one_score(q, near, prior, w, 1, (32,))[0][0]
    b = one_score(q, far, prior, w, 1, (32,))[0][0]
    assert a > 0.3 and b < -0.3, (a, b)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    known_answers()
    z = np.load(PROFILE)
    x = np.ascontiguousarray(z["cell_means"].T)
    ids = z["cell_id"]
    d = pd.read_parquet(CELLS, columns=["cell_id", "cx", "cy", "size_m", "n_frames"])
    d = d.set_index("cell_id").loc[ids].reset_index()
    coords = d[["cx", "cy"]].to_numpy(dtype=np.float32)
    dom, names, purity = source_codes(ids)
    print("Dominant capture sources", dict(zip(names, np.bincount(dom, minlength=len(names)).tolist())), flush=True)
    nn = neighbors(x)
    block, block_counts, _ = geographic_blocks(coords, 1000)
    weight = 1.0 / block_counts[block]
    priors = {s: prior_representatives(coords, 1000, s) for s in (19, 71)}
    n = len(ids)
    vals = np.full((n, len(K_LADDER), 2), np.nan, np.float32)
    neff = np.zeros((n, len(K_LADDER)), np.float32)
    meddist = np.full((n, len(K_LADDER)), np.nan, np.float32)
    cross = np.full((n, 2), np.nan, np.float32)
    eligible_count = np.zeros(n, np.int32)
    for i in range(n):
        candidates = nn[i]
        candidates = candidates[candidates != i]
        for a, rep in enumerate(priors.values()):
            v, eff, med, _, _ = one_score(coords[i], coords[candidates], coords[rep], weight[candidates], R0)
            vals[i, :, a] = v
            if a == 0:
                neff[i] = eff
                meddist[i] = med
        geographic_dist = np.sqrt(np.sum((coords[candidates] - coords[i]) ** 2, axis=1))
        eligible_count[i] = int(np.count_nonzero(geographic_dist >= R0))
        other = candidates[dom[candidates] != dom[i]]
        if len(other):
            cs, _, _, _, _ = one_score(coords[i], coords[other], coords[priors[19]], weight[other], R0, (32, 128))
            cross[i] = cs
        if i % 4096 == 0:
            print(f"Geographic advantage: {i + 1:,}/{n:,}", flush=True)
    np.savez_compressed(OUT / "scores.npz", cell_id=ids, coords=coords, k=np.array(K_LADDER), advantage=vals,
                        effective_support=neff, median_analog_distance=meddist, cross_source_advantage=cross,
                        eligible_count=eligible_count, source=dom, source_purity=purity, source_names=np.array(names),
                        cell_n=z["cell_n"])
    report = {
        "n_cells": int(n), "profile_dim": int(x.shape[1]), "near_exclusion_m": R0,
        "prior_sample_blocks": {str(s): int(len(rep)) for s, rep in priors.items()},
        "ladder": list(K_LADDER),
        "median_advantage": np.nanmedian(vals[:, :, 0], axis=0).tolist(),
        "mean_advantage": np.nanmean(vals[:, :, 0], axis=0).tolist(),
        "fraction_positive": np.nanmean(vals[:, :, 0] > 0, axis=0).tolist(),
        "median_effective_support": np.nanmedian(neff, axis=0).tolist(),
        "prior_seed_mean_absolute_difference": np.nanmean(np.abs(vals[:, :, 0] - vals[:, :, 1]), axis=0).tolist(),
        "cross_source_median_32_128": np.nanmedian(cross, axis=0).tolist(),
        "cross_source_finite_count_32_128": np.isfinite(cross).sum(axis=0).tolist(),
        "eligible_count_min": int(np.min(eligible_count)),
        "source_names": names,
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
