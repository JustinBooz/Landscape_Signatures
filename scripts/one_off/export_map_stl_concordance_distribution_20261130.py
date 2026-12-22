#!/usr/bin/env python3
"""Replot the verified STL comparison as exact empirical distribution lines.

Reads completed, independently verified statistics. No analysis or null draw is
recomputed, no smoothing/binning is applied, and the original bar is preserved.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path('/media/jubooz/Data_2/map_exports_20261130/stl_concordance')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    results_path = OUT / 'results.json'
    arrays_path = OUT / 'arrays.npz'
    receipt_path = OUT / 'independent_verification.json'
    result = json.loads(results_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    assert result['complete'] and receipt['complete']
    assert receipt['results_sha256'] == sha(results_path)
    assert receipt['arrays_sha256'] == sha(arrays_path)
    assert receipt['protocol_sha256'] == sha(OUT / 'protocol.json')
    with np.load(arrays_path) as arrays:
        null = np.array(arrays['null_statistics'], dtype=np.float64)
    assert null.shape == (200, 2) and np.isfinite(null).all()
    rows = {r['map']: r for r in result['results']}
    mapping = [
        ('visual_character', 'Visual character', 'Colour–STL association (η²)',
         '#95d6c6', .30, [0, .1, .2, .3]),
        ('regionalization', 'Regionalization', 'Region–STL association (AMI)',
         '#b9a6df', .60, [0, .2, .4, .6]),
    ]
    background, white, muted = '#111417', '#f2f3f3', '#aab2b9'
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
        'axes.facecolor': background, 'figure.facecolor': background,
        'text.color': white, 'axes.labelcolor': muted, 'xtick.color': muted,
        'ytick.color': muted, 'font.size': 11,
    })
    fig = plt.figure(figsize=(12, 5.7), dpi=300)
    fig.text(.075, .90, 'Spatial concordance with STL', fontsize=23, weight='medium')
    fig.text(.075, .839, 'Observed maps and 200 shuffled 10 km STL mosaics',
             color=muted, fontsize=11)
    checks = []
    for j, (key, title, xlabel, color, upper, ticks) in enumerate(mapping):
        row = rows[key]
        scores = np.sort(null[:, j])
        observed = row['mosaic_observed']
        assert row['draws'] == len(scores)
        assert abs(scores.mean() - row['null_mean']) < 1e-12
        assert abs(np.quantile(scores, .95) - row['null_q95']) < 1e-12
        assert abs(observed / np.quantile(scores, .95) - row['ratio_to_null_q95']) < 1e-12
        assert int(np.sum(scores >= observed)) == row['exceedances']
        # Exact right-continuous ECDF: no histogram, density estimate or smoothing.
        x = np.r_[0., scores, upper]
        y = np.r_[0., np.arange(1, len(scores) + 1) / len(scores), 1.]
        ax = fig.add_axes([.115 + j * .465, .25, .355, .43])
        ax.set_xlim(0, upper)
        ax.set_ylim(0, 1.04)
        ax.set_title(title, loc='left', pad=42, color=white, fontsize=15)
        if j == 1:
            ax.text(0., 1.145, '30 captures / 200 regions', transform=ax.transAxes,
                    color=muted, fontsize=9.5)
        ax.step(x, y, where='post', color='#c6ced5', linewidth=1.8, zorder=3)
        # Showing every realization along the lower edge makes finite support visible.
        ax.plot(scores, np.full(len(scores), .012), '|', color='#c6ced5',
                markersize=4.5, alpha=.35, markeredgewidth=.7, zorder=4)
        ax.axvline(observed, color=color, linewidth=2.1, zorder=5)
        ax.scatter([observed], [1.], s=42, c=color, edgecolors=background,
                   linewidth=.8, zorder=6)
        ax.text(observed + upper * .024, .61, 'Observed', color=color, fontsize=11,
                ha='left', va='bottom')
        ax.text(observed + upper * .024, .50, f'{observed:.3f}',
                color=white, fontsize=15, ha='left', va='bottom')
        ax.text(np.quantile(scores, .9) + upper * .023, .81,
                'Spatially shuffled\nSTL', color='#c6ced5', fontsize=9.5,
                ha='left', va='center', linespacing=1.35)
        ax.set_xticks(ticks, [f'{t:.1f}' for t in ticks])
        ax.set_yticks([0, .5, 1], ['0%', '50%', '100%'] if j == 0 else [])
        ax.tick_params(length=0, pad=10, labelsize=10)
        ax.set_xlabel(xlabel, labelpad=17, fontsize=10.5)
        if j == 0:
            ax.set_ylabel('Cumulative share of shuffles', labelpad=14, fontsize=10.5)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        for side in ['left', 'bottom']:
            ax.spines[side].set_color('#475058')
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color='#2a3137', linewidth=.6)
        checks.append({
            'map': key, 'statistic': row['statistic'],
            'null_column': j, 'observed_mosaic': observed,
            'null_min': float(scores[0]), 'null_max': float(scores[-1]),
            'null_mean': float(scores.mean()), 'null_q95': float(np.quantile(scores, .95)),
            'draws': len(scores), 'exceedances': int(np.sum(scores >= observed)),
            'ecdf_x': x.tolist(), 'ecdf_y': y.tolist(),
            'ecdf_sorted_exact': bool(np.array_equal(x[1:-1], scores)),
            'ecdf_all_200_draws': True, 'x_axis_limits': [0., upper],
        })
    stem = OUT / 'stl_spatial_concordance_distribution_dark'
    fig.savefig(stem.with_suffix('.png'), dpi=300, facecolor=background)
    fig.savefig(stem.with_suffix('.svg'), facecolor=background)
    plt.close(fig)
    caption_path = OUT / 'DISTRIBUTION_CAPTION.txt'
    caption_path.write_text(f'''SPATIAL CONCORDANCE WITH STL

Each grey stepped line is the empirical cumulative distribution of the existing
200 spatially shuffled STL-mosaic scores: its height gives the share of shuffles
at or below that score. Small marks show the individual shuffled scores. The
coloured vertical line marks the actual map's score. No smoothing, fitted curve,
binning, new metric or new permutation is introduced.

Visual character uses the existing pooled colour association statistic, η².
Regionalization uses adjusted mutual information (AMI) for the fixed adaptive
30-capture / 200-region map. These are different statistics on separate scales;
the panels do not rank the quality of the maps. Scores are not classification
accuracy. The figure compares observed and shuffled values against the SAME
10 km majority-label STL mosaic, rather than mixing detailed polygons with a
coarser shuffled reference.

Observed η² = {checks[0]['observed_mosaic']:.17g} (maximum shuffled = {checks[0]['null_max']:.17g}).
Observed AMI = {checks[1]['observed_mosaic']:.17g} (maximum shuffled = {checks[1]['null_max']:.17g}).
Both observed values exceed all 200 saved shuffles. This is the same verified
comparison as the preceding bar chart, with its reference distribution visible.

The common spatial support comprises 16,459 equally weighted 1 km evaluation
centres in 461 populated 10 km blocks. The shuffled reference permutes each
block's most frequent STL label, holding map values and sample locations fixed.
It preserves block granularity, not the exact STL polygon geometry or adjacency.
The coarse mosaic retains 35 of the 39 exact categories and agrees with exact
per-centre labels at 63.45% of centres. The figure therefore demonstrates coarse
spatial concordance on shared photographed support, not exact boundary recovery,
out-of-sample prediction or human validation. The character statistic concerns
the three displayed Oklab coordinates, not all model axes. Only 159 of the 200
saved regions have an eligible common evaluation centre.

Full fixed protocol, data and qualifications: protocol.json, results.json,
arrays.npz, independent_verification.json and CAPTION.txt. The original bar chart
and all analytical inputs are unchanged.
''')
    out_receipt = {
        'complete': True, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'kind': 'Exact empirical distribution replot of verified statistics',
        'results_sha256': sha(results_path), 'arrays_sha256': sha(arrays_path),
        'verification_sha256': sha(receipt_path),
        'renderer': str(Path(__file__)), 'renderer_sha256': sha(Path(__file__)),
        'png_pixels': [3600, 1710], 'dpi': 300, 'background': background,
        'new_analysis': False, 'inputs_modified': False,
        'checks': checks, 'files': {},
    }
    for path in [stem.with_suffix('.png'), stem.with_suffix('.svg'), caption_path]:
        out_receipt['files'][path.name] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    (OUT / 'DISTRIBUTION_FIGURE.json').write_text(json.dumps(out_receipt, indent=2) + '\n')
    print(json.dumps({k: v for k, v in out_receipt.items() if k not in ['checks', 'files']}, indent=2))
    print(stem.with_suffix('.png'))


if __name__ == '__main__':
    main()
