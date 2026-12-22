#!/usr/bin/env python
"""render_city_points — maps of every rung of each point-based city regionalization (isolated signal): one PNG per city with all rungs
as panels (capture points drawn as dots), plus the per-K curves (split-half AMI, median edge percentile against the smooth null).
No selection. Writes v2/review_2026-09-24/city_regions_points/<city>.png and a compact 12-rung sheet <city>_12.png."""
import json, math
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

REPO = Path('/home/jubooz/landscape_signatures')
IN = REPO / 'graph_pipeline/outputs_v2_vitl_iso/city_regions_points_20260924'
OUT = REPO / 'v2/review_2026-09-24/city_regions_points'; OUT.mkdir(parents=True, exist_ok=True)


def colours(lab, K):
    rng = np.random.default_rng(K); perm = rng.permutation(max(K, 1))
    if K <= 20: return plt.get_cmap('tab20')((perm[lab] % 20) / 19.0)
    return plt.get_cmap('gist_ncar')(perm[lab] / max(K - 1, 1))


def sheet(d, Ks, pts, lad, meta, out, cols=8, dpi=90):
    n = len(Ks) + 1; rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2)); axes = np.atleast_1d(axes).ravel()
    ms = max(0.3, min(3.0, 250000 / max(len(pts), 1) ** 1.0))
    for ax, K in zip(axes, Ks):
        lab = pts[f'region_k{K}'].to_numpy()
        ax.scatter(pts.x, pts.y, c=colours(lab, K), s=ms, marker='s', linewidths=0); ax.set_aspect('equal'); ax.set_axis_off()
        r = lad[lad.K == K].iloc[0]
        ax.set_title(f"K = {K}  split-half AMI {r.split_half_AMI:.2f} · extent median {r.region_extent_m_median:.0f} m", fontsize=6.5)
    ax = axes[len(Ks)]
    ax.plot(lad.K, lad.split_half_AMI, label='split-half AMI')
    if 'median_boundary_null_percentile' in lad: ax.plot(lad.K, lad.median_boundary_null_percentile, label='median edge percentile vs smooth null')
    ax.set_xscale('log'); ax.set_xlabel('K'); ax.legend(fontsize=6); ax.set_ylim(0, 1)
    for a in axes[len(Ks) + 1:]: a.set_axis_off()
    cp = meta['captures_per_point']
    fig.suptitle(f"{meta['city']}: isolated landscape signal on {meta['points_in_component']:,} capture points (10 m), {meta['captures']:,} independent captures, "
                 f"{meta['frames']:,} frames; captures per point median {cp['median']:.0f}, single-capture share {cp['share_single_capture']:.2f} — {len(Ks)} rungs shown", fontsize=11)
    plt.tight_layout(); plt.savefig(out, dpi=dpi); plt.close(fig); print(out)


for d in sorted(p for p in IN.iterdir() if (p / 'complete.json').exists()):
    meta = json.load(open(d / 'meta.json')); pts = pd.read_parquet(d / 'points.parquet'); lad = pd.read_parquet(d / 'ladder.parquet')
    Ks = [int(c[len('region_k'):]) for c in pts.columns if c.startswith('region_k')]
    sheet(d, Ks, pts, lad, meta, OUT / f"{d.name}.png", cols=8, dpi=80)
    pick = [K for K in Ks if K in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)] + [Ks[-1]]
    sheet(d, sorted(set(pick)), pts, lad, meta, OUT / f"{d.name}_12.png", cols=4, dpi=110)
