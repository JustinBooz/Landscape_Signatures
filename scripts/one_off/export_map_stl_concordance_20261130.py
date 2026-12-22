#!/usr/bin/env python3
"""Minimal dark figure for the two-map, established-instrument STL comparison."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path('/media/jubooz/Data_2/map_exports_20261130/stl_concordance')


def main():
    result_path = OUT / 'results.json'
    data = json.loads(result_path.read_text())
    assert data['complete']
    results = {r['map']: r for r in data['results']}
    character, regions = results['visual_character'], results['regionalization']
    values = [character['ratio_to_null_q95'], regions['ratio_to_null_q95']]
    background, white, muted = '#111417', '#f2f3f3', '#aab2b9'
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                         'axes.facecolor': background, 'figure.facecolor': background})
    fig = plt.figure(figsize=(12, 5.7), dpi=300)
    fig.text(.065, .89, 'Spatial concordance with STL', color=white, fontsize=23, weight='medium')
    fig.text(.065, .827, 'Relative to the 95th percentile of shuffled 10 km blocks',
             color=muted, fontsize=11)
    ax = fig.add_axes([.345, .235, .59, .475])
    upper = max(4., float(np.ceil((max(values) + .7) / 2) * 2))
    ax.set_xlim(0, upper)
    ax.set_ylim(-.60, 1.6)
    ax.barh([1, 0], values, height=.33, color=['#95d6c6', '#b9a6df'], zorder=3)
    ax.axvline(1, color='#d6dadd', linewidth=1, linestyle=(0, (3, 4)), zorder=4)
    for y, value in zip([1, 0], values):
        ax.text(value + .13, y, f'{value:.1f}×', color=white, fontsize=17,
                va='center', weight='medium')
    for y, label, detail in [(1, 'Visual character', 'Continuous field · η²'),
                              (0, 'Regionalization', '30 captures / 200 regions · AMI')]:
        yy = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
        fig.text(.065, yy+.012, label, color=white, fontsize=14, va='center')
        fig.text(.065, yy-.038, detail, color=muted, fontsize=9.5, va='center')
    ticks = sorted(set([0, 1] + list(np.arange(2, upper+.01, 2))))
    ax.set_xticks(ticks, [f'{int(x)}×' for x in ticks])
    ax.tick_params(axis='x', colors=muted, labelsize=10, length=0, pad=11)
    ax.set_yticks([])
    for spine in ['top', 'right', 'left']:
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color('#475058')
    ax.text(1, -.50, 'spatial null', color='#d6dadd', ha='center', va='top', fontsize=8)
    stem = OUT / 'stl_spatial_concordance_dark'
    fig.savefig(stem.with_suffix('.png'), dpi=300, facecolor=background)
    fig.savefig(stem.with_suffix('.svg'), facecolor=background)
    plt.close(fig)
    counts = data['counts']
    caption = f'''SPATIAL CONCORDANCE WITH STL

The national Atlas visual-character map and the adaptive 30-capture / 200-region map both correspond to STL spatial organization beyond the registered 10 km mosaic reference. Bars show {values[0]:.2f}× and {values[1]:.2f}× the respective spatial-null 95th percentiles. The 1× line is that upper reference, not the mean of chance outcomes. These are two different established statistics, so their multiples are not a ranking of the maps' quality.

WHAT WAS COMPARED
The fixed October 2026 model ({data['model']}) supplies both maps. The character statistic uses the actual three uncomposited Oklab coordinates displayed in the national Atlas, including the inherited 50 m rendering and lossy encoding. It does not test all 2,112 model coordinates. The region statistic uses saved region IDs from the 500 m adaptive30/K200 lattice; it never uses region colours. Neither a classifier nor a new visual model is fitted.

The population is the existing 1 km evaluation grid with at least 20 historical image rows and STL coverage. Both maps use exactly {counts['common_cells']:,} equally weighted centres inside Switzerland, with opaque-or-partly-opaque character support and valid region membership. Of the original {counts['original_cells']:,} centres, {counts['excluded']:,} fail the common support rule. No centre is moved to find a nearby coloured pixel. The matched sample contains {counts['supported_regions']} of the saved 200 region IDs; smaller regions without an eligible common centre are not represented. The study-area reference contains 38 STL types plus lake fill (39 labels).

ESTABLISHED STATISTICS
Visual character: pooled between-STL / total colour variance, η², using the existing s20 C2 implementation, with all three Oklab coordinates and no per-channel standardization.
Regionalization: adjusted mutual information (AMI), as in s20 C1, between saved region membership and STL labels.

Against the original per-centre STL labels, the direct descriptive values are η² = {character['exact_stl_observed']:.6f} and AMI = {regions['exact_stl_observed']:.6f}. These retain all {counts['exact_categories']} reference categories. They are not percentages of correctly predicted categories.

SPATIAL REFERENCE SHOWN IN THE FIGURE
The existing s20 cell-mosaic permutation assigns the most frequent STL label to each populated 10 km block, then randomly exchanges those block labels while holding maps and sample locations fixed. There are {counts['blocks_10km']} populated blocks, 200 fixed permutations, seed 42, shared by both maps. Observed and shuffled statistics both use this same coarse reference. The modal reference retains {counts['mosaic_categories']} categories and agrees with the exact labels at {counts['mosaic_exact_agreement']:.2%} of centres; the figure tests coarse spatial organization, not detailed STL boundary recovery.

Visual character: observed mosaic η² {character['mosaic_observed']:.9f}; null mean {character['null_mean']:.9f}; null 95th percentile {character['null_q95']:.9f}; observed/null95 {values[0]:.9f}.
Regionalization: observed mosaic AMI {regions['mosaic_observed']:.9f}; null mean {regions['null_mean']:.9f}; null 95th percentile {regions['null_q95']:.9f}; observed/null95 {values[1]:.9f}.
None of the 200 shuffled values exceeds its observed counterpart for either map. No tail extrapolation or additional significance metric is plotted.

PROVENANCE AND LIMITS
The older atlas's approximately 3–4× statement concerned v1 image clusters. It compared exact-label observed AMI with a block-majority null. That historical result has not been transplanted to these maps: the new plotted comparison uses matching observed and shuffled label resolutions. AMI uses 200 draws here, matching the existing continuous-statistic count, instead of the older 50. All choices were frozen before these outcomes and no choice was changed to approach 4×.

Mosaic permutations preserve block granularity, not the full STL polygon geometry, adjacency, within-block diversity or exactly the area-weighted prevalence when blocks have unequal sample support. This is a conditional comparison of fixed maps on photographed support. It is not unseen-geography prediction, proof of natural discrete types, perceptual validation, or a replacement for the regionalization's stability diagnostics. The Swiss mask removes foreign data from the character image; original Swiss colour and opacity values are preserved.

Files: protocol.json (fixed settings and source identities), results.json, arrays.npz and independent_verification.json. The superseded local pair-ranking analysis and classifier comparisons are excluded from this figure and its downloadable package.
'''
    (OUT / 'CAPTION.txt').write_text(caption)
    (OUT / 'FIGURE.json').write_text(json.dumps(dict(
        results_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
        ratio_values=values, background=background, png_pixels=[3600, 1710], dpi=300,
        files=[str(stem.with_suffix('.png')), str(stem.with_suffix('.svg'))],
        plotted_null_quantile=.95, source_code=str(Path(__file__))), indent=2)+'\n')
    print(stem.with_suffix('.png'))


if __name__ == '__main__':
    main()
