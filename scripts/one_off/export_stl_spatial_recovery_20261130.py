"""Export the requested simple two-map spatial STL figure."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

OUT = Path('/media/jubooz/Data_2/map_exports_20261130/spatial_analysis')


def render(data, dark=False):
    bg, fg, muted, grid = ('#101319', '#f4f5f8', '#b6bfcc', '#343d4a') if dark else ('#ffffff', '#17212f', '#566373', '#dce3eb')
    colours = ['#75bfff', '#73d1b2'] if dark else ['#377eaf', '#32967b']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 14, 'svg.fonttype': 'none',
                         'axes.facecolor': bg, 'figure.facecolor': bg, 'text.color': fg,
                         'axes.labelcolor': fg, 'xtick.color': muted, 'ytick.color': fg,
                         'axes.edgecolor': grid, 'savefig.facecolor': bg})
    rows = {r['method']: r for r in data['results']}
    assert set(rows) == {'visual_character', 'regionalization'}
    fig = plt.figure(figsize=(14, 7.5), dpi=400)
    fig.text(.065, .91, 'Spatial agreement with STL categories', fontsize=25, weight='bold')
    fig.text(.065, .85, 'The two national maps, compared at the same locations and geographic distances', fontsize=14, color=muted)
    ax = fig.add_axes([.28, .3, .61, .43])
    for i, key in enumerate(['visual_character', 'regionalization']):
        row = rows[key]; y = 1 - i; a = row['auc']; lo, hi = row['ci95']
        ax.barh(y, a, height=.4, color=colours[i], zorder=3)
        ax.plot([lo, hi], [y, y], color=fg, lw=1.8, zorder=4)
        ax.plot([lo, lo], [y-.07, y+.07], color=fg, lw=1.8, zorder=4)
        ax.plot([hi, hi], [y-.07, y+.07], color=fg, lw=1.8, zorder=4)
        ax.text(max(a, hi)+.018, y, f'{a:.1%}', va='center', weight='bold', fontsize=18)
    ax.plot([.5, .5], [-.55, 1.35], color=fg, ls=(0, (4, 4)), lw=1.5, zorder=5)
    ax.text(.5, 1.52, '50% chance', ha='center', fontsize=13, color=muted)
    ax.set_xlim(0, 1); ax.set_ylim(-.55, 1.65)
    ax.set_yticks([1, 0], ['Visual character\nMain atlas map', 'Regionalization\n30 captures / 200 regions'])
    ax.tick_params(axis='y', length=0, pad=18)
    ax.set_xticks(np.arange(0, 1.01, .25)); ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel('Spatial agreement score', labelpad=14)
    ax.grid(axis='x', color=grid, lw=.7, zorder=0)
    for s in ['left', 'top', 'right']: ax.spines[s].set_visible(False)
    fig.text(.065, .17, 'Higher scores mean the map better distinguishes within-category from between-category location pairs.', fontsize=12.5, color=muted)
    fig.text(.065, .12, f'{data["cohort"]["cells"]:,} locations · {data["pair_count"]:,} pairs · separation 1–5 km, matched exactly', fontsize=12.5, color=muted)
    fig.text(.065, .07, 'Whiskers: 95% intervals from spatial block resampling. Pairwise agreement (AUC), not classification accuracy.', fontsize=12, color=muted)
    stem = OUT / ('stl_spatial_recovery_' + ('dark' if dark else 'light'))
    fig.savefig(stem.with_suffix('.png'), dpi=400)
    fig.savefig(stem.with_suffix('.svg'))
    plt.close(fig)


def main():
    source = OUT / 'spatial_recovery_results.json'
    data = json.loads(source.read_text())
    for dark in [False, True]: render(data, dark)
    rows = {r['method']: r for r in data['results']}
    text = ['SPATIAL AGREEMENT WITH SWISS LANDSCAPE TYPOLOGY\n',
            'Only two maps are compared: the national Atlas visual-character display and the adaptive 30-capture regionalization cut into 200 regions. No classifier is fitted.\n']
    for key, label in [('visual_character', 'Visual character'), ('regionalization', 'Regionalization, 30 captures / 200 regions')]:
        row = rows[key]; lo, hi = row['ci95']
        text.append(f'{label}: {row["auc"]:.4%} spatial agreement; conditional 95% interval {lo:.4%}–{hi:.4%}.')
    text += ['\nWHAT THE SCORE MEANS',
             'Compare one pair of locations within the same STL category with another pair across different categories, holding their geographic separation exactly equal. The score is the probability that the within-category pair receives greater map similarity; ties count one half. A random ordering scores 50%. This is a pairwise area-based correspondence measure, not the percentage of locations assigned the correct STL label or a claim that all categories have been individually recovered.\n',
             'WHAT IS COMPARED',
             'Visual-character similarity is minus Euclidean distance in Oklab colour coordinates decoded from the actual national Atlas WebP. Alpha is only a support mask: transparent pixels are excluded and colours are not composited against black. WebP quantization and the existing 50 m display splat are part of this displayed-map measurement. The map is not replaced by its full underlying visual feature vector. Region similarity is one for locations in the same saved adaptive30/K200 region and zero otherwise; display colours do not determine region identity.\n',
             'LOCATIONS AND PAIRS',
             f'The two maps share {data["cohort"]["cells"]:,} colour-supported centres from the historical 23,991 observed 1 km STL-covered cells (at least 20 historical image rows per cell). All unique supported pairs at 1–5 km separation are enumerated: {data["pair_count"]:,} pairs. Pairs are compared within 13 exact squared-distance strata (1, 2, 4, 5, 8, 9, 10, 13, 16, 17, 18, 20 and 25 km²). The primary score averages stratum AUCs using total geometric pair counts as fixed weights. Common categories contribute more observed pairs; this is not an equal-weight average across STL types. Centre-to-raster conventions, category counts and every exclusion are recorded in the protocol and results.\n',
             'UNCERTAINTY AND LIMITS',
             'The paired percentile intervals resample 10 km blocks containing pair midpoints 200 times while holding maps and distance weights fixed. Shared endpoints and neighbouring blocks remain dependent, so these are descriptive conditional intervals, not a fully independent spatial-null significance test. Matching distance controls separation; it does not remove all spatial autocorrelation. The reference has 38 STL types plus lake fill. STL is a convergent reference, not perceptual ground truth. Neither the visual model nor the maps are refitted. National K200 has no original stability diagnostic at that exact cut; this correspondence check does not replace one. The national display is tested; separately adapted city colour frames are not tested here.\n',
             'SOURCE RECORD',
             'spatial_recovery_results.json, spatial_recovery_protocol.json, the saved arrays and verification receipts provide the numerical record. Model: 9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475.',
             'Result SHA256: ' + hashlib.sha256(source.read_bytes()).hexdigest()]
    (OUT / 'CAPTION.txt').write_text('\n'.join(text) + '\n')
    print('Two-map STL graph and caption exported.')


if __name__ == '__main__': main()
