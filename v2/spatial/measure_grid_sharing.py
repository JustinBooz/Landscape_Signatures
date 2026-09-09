#!/usr/bin/env python
"""measure_grid_sharing.py — the loss of assigning each scene the embedding of its grid-cell node (2026-09-03, adopted lever).

For spacings 12.5 / 25 / 50 / 100 m: every scene takes the embedding of the scene nearest its grid-cell centre (the node)
and is compared with its own embedding — cosine, kNN@10 overlap of the shared vs the true neighbourhood structure, and the
own→node distance relative to the global scene-to-scene scale. Run on the existing Montreux embeddings (CPU only).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent
sc = pd.read_parquet(ROOT / 'pilot' / 'out' / 'scenes.parquet').set_index('scene_id')

def stdz(X): X = X - X.mean(0); return X / (X.std(0) + 1e-6)
def knn(X, k=10): return NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]

RUNS = [('embed/utonia_c2024_r50_s0.05.npz', 'L0-like R=50'), ('embed/utonia_c2024_r100_s0.05.npz', 'L1-like R=100'),
        ('embed/utonia_c2024_r100_s0.02.npz', 'R=100 @0.5 m voxel')]
lines = ['# Grid-sharing loss on the Montreux tile (own embedding vs the grid node\'s embedding)\n',
         '| run | spacing m | nodes / scenes | cos(own, node) median | p10 | kNN@10 own-vs-shared | rel. dist own→node / global |', '|---|---|---|---|---|---|---|']
for f, lab in RUNS:
    z = np.load(ROOT / f); X = z['upcast'].astype(np.float32); sid = z['scene_id']; xy = sc.loc[sid, ['x', 'y']].to_numpy()
    own_knn = knn(stdz(X))
    rng = np.random.default_rng(0); a = rng.integers(0, len(X), 100000); b = rng.integers(0, len(X), 100000)
    gscale = np.median(np.linalg.norm(X[a] - X[b], axis=1))
    for sp in (12.5, 25, 50, 100):
        cell = np.floor(xy / sp).astype(int); key = cell[:, 0] * 100000 + cell[:, 1]
        centres = (cell + 0.5) * sp; d2c = ((xy - centres) ** 2).sum(1)
        node = {}
        for i, k in enumerate(key):
            if k not in node or d2c[i] < d2c[node[k]]: node[k] = i
        nidx = np.array([node[k] for k in key]); Xn = X[nidx]
        cos = (X * Xn).sum(1) / np.linalg.norm(X, axis=1) / np.linalg.norm(Xn, axis=1)
        shared_knn = knn(stdz(Xn)); ov = np.mean([len(set(own_knn[i]) & set(shared_knn[i])) / 10 for i in range(len(X))])
        rel = np.median(np.linalg.norm(X - Xn, axis=1)) / gscale
        lines.append(f'| {lab} | {sp:g} | {len(node)} / {len(X)} | {np.median(cos):.4f} | {np.percentile(cos, 10):.4f} | {ov:.3f} | {rel:.3f} |')
lines.append('\nReading: rel. dist is the own→node distance in units of the median scene-to-scene distance; kNN@10 says how much of the '
             'neighbourhood structure survives sharing. Choose the coarsest spacing whose loss is below the cross-card / bf16 drift already accepted as provenance.')
out = ROOT / 'GRID_SHARING_NOTES.md'; out.write_text('\n'.join(lines) + '\n'); print('\n'.join(lines))
