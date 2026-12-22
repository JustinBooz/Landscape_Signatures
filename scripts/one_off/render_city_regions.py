#!/usr/bin/env python
"""render_city_regions — maps of every rung of each city regionalization (isolated signal): one PNG per city with all rungs as
panels (cells drawn as their true quadtree squares), plus the per-K curve of split-half AMI and edge sharpness. No selection.
Writes v2/review_2026-09-24/city_regions/<city>.png"""
import json, math
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

REPO = Path('/home/jubooz/landscape_signatures')
IN = REPO / 'graph_pipeline/outputs_v2_vitl_iso/city_regions_20260924'
OUT = REPO / 'v2/review_2026-09-24/city_regions'; OUT.mkdir(parents=True, exist_ok=True)


def colours(lab, K):
    rng = np.random.default_rng(K); perm = rng.permutation(max(K, 1))
    cmap = plt.get_cmap('tab20' if K <= 20 else 'gist_ncar')
    return cmap((perm[lab] % 20) / 19.0 if K <= 20 else perm[lab] / max(K - 1, 1))


for d in sorted(p for p in IN.iterdir() if (p / 'complete.json').exists()):
    meta = json.load(open(d / 'meta.json')); cells = pd.read_parquet(d / 'cells.parquet'); lad = pd.read_parquet(d / 'ladder.parquet')
    Ks = [int(c[len('region_k'):]) for c in cells.columns if c.startswith('region_k')]
    n = len(Ks) + 1; cols = 8; rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2))
    axes = axes.ravel()
    x0, x1, y0, y1 = cells.cx.min(), cells.cx.max(), cells.cy.min(), cells.cy.max()
    for ax, K in zip(axes, Ks):
        lab = cells[f'region_k{K}'].to_numpy(); col = colours(lab, K)
        rects = [Rectangle((cx - s / 2, cy - s / 2), s, s) for cx, cy, s in zip(cells.cx, cells.cy, cells.size_m)]
        ax.add_collection(PatchCollection(rects, facecolors=col, edgecolors='none'))
        ax.set_xlim(x0 - 300, x1 + 300); ax.set_ylim(y0 - 300, y1 + 300); ax.set_aspect('equal'); ax.set_axis_off()
        r = lad[lad.K == K].iloc[0]
        ax.set_title(f"K = {K}  (split-half AMI {r.split_half_AMI:.2f})", fontsize=7)
    ax = axes[len(Ks)]
    ax.plot(lad.K, lad.split_half_AMI, label='split-half AMI'); None
    if 'median_boundary_null_percentile' in lad: ax.plot(lad.K, lad.median_boundary_null_percentile, label='median edge percentile vs smooth null')
    ax.set_xscale('log'); ax.set_xlabel('K'); ax.legend(fontsize=6); ax.set_ylim(0, 1)
    for a in axes[len(Ks) + 1:]: a.set_axis_off()
    fig.suptitle(f"{meta['city']}: isolated landscape signal, {meta['cells_in_component']:,} quadtree cells "
                 f"(median {meta['cell_size_m']['median']:.0f} m, min {meta['cell_size_m']['min']:.0f} m), {meta['frames']:,} frames — all {len(Ks)} rungs",
                 fontsize=12)
    plt.tight_layout(); out = OUT / f"{d.name}.png"; plt.savefig(out, dpi=90); plt.close(fig); print(out)
