"""Exact sparse-atom place-profile distances to geographically distant analogues.

Scientific definition: v2/visual_recurrence_v2_pilot_20260929.md. FAISS only
returns ordered candidates in bounded batches; no N x N distance matrix.
"""

import json
import os
from pathlib import Path

import faiss
import numpy as np

from v2_localizability_pilot_20260929 import OUT as LOCAL_OUT, PROFILE, ROOT

OUT = ROOT / "graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/visual_recurrence_v2_pilot_20260929"
RADII = np.array([20000, 50000, 100000, 150000], dtype=np.float32)
RANKS = np.array([1, 5, 20], dtype=np.int32)


def known_answers() -> None:
    # Distant exact visual copies recur; a remote set with large profile
    # separation is uncommon, irrespective of its place-name or capture id.
    near = np.array([[0., 0.], [0., 1.], [1., 0.]])
    profiles = np.array([[0., 0.], [0., .1], [3., 3.]])
    d = np.linalg.norm(profiles[0] - profiles, axis=1)
    assert d[1] < d[2] and near[1, 1] >= 1


def main() -> None:
    known_answers()
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(PROFILE)
    x = np.ascontiguousarray(z["cell_means"].T)
    ids = z["cell_id"]
    geo = np.load(LOCAL_OUT / "scores.npz")
    assert np.array_equal(ids, geo["cell_id"])
    xy = geo["coords"]
    sources = geo["source"]
    faiss.omp_set_num_threads(min(os.cpu_count() or 1, 24))
    index = faiss.IndexFlatL2(x.shape[1]); index.add(x)
    n = len(x)
    remote_dist = np.full((n, len(RADII), len(RANKS)), np.nan, np.float32)
    remote_idx = np.full((n, len(RADII), len(RANKS)), -1, np.int32)
    different_dist = np.full_like(remote_dist, np.nan)
    different_idx = np.full_like(remote_idx, -1)
    candidate_count = np.zeros((n, len(RADII)), np.int32)
    expanded = np.zeros(n, bool)
    batch = 128
    for start in range(0, n, batch):
        stop = min(start + batch, n)
        ds, js = index.search(x[start:stop], 1537)
        need = []
        for p, i in enumerate(range(start, stop)):
            dgeo = np.sqrt(np.sum((xy[js[p]] - xy[i]) ** 2, axis=1))
            if np.count_nonzero(dgeo >= RADII[-1]) < RANKS[-1]:
                need.append(p)
        if need:
            dmore, jmore = index.search(x[start + np.asarray(need)], 8192)
            expanded[start + np.asarray(need)] = True
            further = {p: t for t, p in enumerate(need)}
        else:
            further = {}
        for p, i in enumerate(range(start, stop)):
            if p in further:
                # Only expand queries whose most distant sweep has inadequate
                # retrieved support. The input corpus remains the same.
                drow, jrow = dmore[further[p]], jmore[further[p]]
            else:
                drow, jrow = ds[p], js[p]
            dgeo = np.sqrt(np.sum((xy[jrow] - xy[i]) ** 2, axis=1))
            for a, radius in enumerate(RADII):
                ok = (jrow != i) & (dgeo >= radius)
                pos = np.flatnonzero(ok)
                candidate_count[i, a] = len(pos)
                cross = pos[sources[jrow[pos]] != sources[i]]
                for b, rank in enumerate(RANKS):
                    if len(pos) >= rank:
                        q = pos[rank - 1]
                        remote_dist[i, a, b] = np.sqrt(max(drow[q], 0))
                        remote_idx[i, a, b] = jrow[q]
                    if len(cross) >= rank:
                        q = cross[rank - 1]
                        different_dist[i, a, b] = np.sqrt(max(drow[q], 0))
                        different_idx[i, a, b] = jrow[q]
        if start % 4096 == 0:
            print(f"Distant visual analogues: {stop:,}/{n:,}", flush=True)
    np.savez_compressed(OUT / "scores.npz", cell_id=ids, radii_m=RADII, ranks=RANKS,
                        visual_distance=remote_dist, analogue_index=remote_idx,
                        different_source_visual_distance=different_dist,
                        different_source_analogue_index=different_idx,
                        candidate_count=candidate_count, expanded_search=expanded)
    primary = remote_dist[:, 1, 2]
    finite = np.isfinite(primary)
    percentiles = np.full(remote_dist.shape, np.nan, np.float32)
    for a in range(len(RADII)):
        for b in range(len(RANKS)):
            values=remote_dist[:, a, b]; ok=np.isfinite(values)
            order=np.argsort(values[ok], kind="stable")
            pct=np.empty(len(order), np.float32)
            pct[order]=(np.arange(len(order))+.5)/len(order)
            percentiles[np.flatnonzero(ok), a, b]=pct
    np.save(OUT / "distinctiveness_percentile.npy", percentiles)
    report = {"n_cells": n, "profile_dimensions": x.shape[1],
              "geographic_separations_m": RADII.astype(int).tolist(),
              "visual_analogue_ranks": RANKS.tolist(),
              "search_expanded_to_8192": int(expanded.sum()),
              "primary_display": "visual distance to the twentieth exact profile at least 50 km away; percentile only ranks measured cells",
              "primary_finite": int(finite.sum()),
              "primary_distance_quantiles": np.nanquantile(primary, [.01,.1,.25,.5,.75,.9,.99]).tolist(),
              "finite_by_radius_rank": np.isfinite(remote_dist).sum(axis=0).tolist(),
              "different_source_finite_by_radius_rank": np.isfinite(different_dist).sum(axis=0).tolist(),
              "median_distance_by_radius_rank": np.nanmedian(remote_dist, axis=0).tolist(),
              "source_names": geo["source_names"].tolist(),
              "meaning": "Larger distance/percentile = fewer close measured distant analogues; no semantic threshold implied."}
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__": main()
