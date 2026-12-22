#!/usr/bin/env python
"""render_national_ladder — every rung of the national dense ladder on the isolated signal (40,594 adaptive cells), no selection:
one sheet with all rungs plus the per-K curves (split-half AMI, AMI with STL / bioregions / cantons, median edge percentile when present).
Writes v2/review_2026-09-24/national_dense_ladder_iso.png (+ _curves.png)."""
import json, math
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
REPO = Path('/home/jubooz/landscape_signatures')
D = REPO / 'graph_pipeline/outputs_v2_vitl_iso/content_regions_native_P_20260924/dense_ladder'
C = REPO / 'graph_pipeline/outputs_v2_vitl_iso/content_regions_native_P_20260924/VITL_ISO1024/cell_layers.parquet'
OUT = REPO / 'v2/review_2026-09-24'; OUT.mkdir(parents=True, exist_ok=True)
z = np.load(D / 'cells_labels.npz'); lad = pd.read_parquet(D / 'ladder.parquet'); meta = json.load(open(D / 'meta.json'))
lay = pd.read_parquet(C).set_index('cell').reindex(z['cell']); gx, gy = lay.gx.to_numpy(), lay.gy.to_numpy()
Ks = sorted(int(k[1:]) for k in z.files if k.startswith('k'))
cols = 10; rows = math.ceil(len(Ks) / cols)
fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 2.3)); axes = axes.ravel()
for ax, K in zip(axes, Ks):
    lab = z[f'k{K}']; rng = np.random.default_rng(K); perm = rng.permutation(K)
    col = plt.get_cmap('tab20')((perm[lab] % 20) / 19.0) if K <= 20 else plt.get_cmap('gist_ncar')(perm[lab] / (K - 1))
    ax.scatter(gx, gy, c=col, s=0.5, marker='s', linewidths=0); ax.set_aspect('equal'); ax.set_axis_off()
    r = lad[lad.K == K].iloc[0]; ax.set_title(f"K={K}  split {r.split_half_AMI:.2f} · STL {r.AMI_STL:.2f} · bio {r.AMI_biogeoregion:.2f}", fontsize=6)
for a in axes[len(Ks):]: a.set_axis_off()
fig.suptitle(f"National dense ladder on the isolated landscape signal — all {len(Ks)} rungs (K 2…{Ks[-1]}), {len(gx):,} adaptive cells, no screening", fontsize=13)
plt.tight_layout(); p = OUT / 'national_dense_ladder_iso.png'; plt.savefig(p, dpi=75); plt.close(fig); print(p)
fig, ax = plt.subplots(figsize=(9, 5))
for c, lab_ in (('split_half_AMI', 'split-half AMI (independent drive halves)'), ('AMI_STL', 'AMI with STL (majority type per cell)'), ('AMI_biogeoregion', 'AMI with biogeoregions'), ('AMI_canton', 'AMI with cantons')):
    ax.plot(lad.K, lad[c], label=lab_)
if 'median_boundary_null_percentile' in lad: ax.plot(lad.K, lad.median_boundary_null_percentile, label='median edge percentile vs smooth-field null')
ax.set_xscale('log'); ax.set_xlabel('K (regions)'); ax.set_ylim(0, 1); ax.legend(fontsize=8); ax.set_title('National dense ladder, isolated signal: per-K curves (no thresholds)')
plt.tight_layout(); p2 = OUT / 'national_dense_ladder_iso_curves.png'; plt.savefig(p2, dpi=120); print(p2)
