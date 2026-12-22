"""Plot all six prespecified current-region STL label-prediction checks."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

OUT = Path('/media/jubooz/Data_2/map_exports_20261130/quantitative_analysis')


def render(d, dark=False):
    bg, fg, muted, grid = ('#101319', '#f4f5f8', '#b6bfcc', '#343d4a') if dark else ('#ffffff', '#17212f', '#566373', '#dce3eb')
    colours = ['#75bfff', '#73d1b2'] if dark else ['#226dad', '#218a70']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13,
                         'svg.fonttype': 'none', 'axes.facecolor': bg,
                         'figure.facecolor': bg, 'text.color': fg,
                         'axes.labelcolor': fg, 'xtick.color': muted,
                         'ytick.color': fg, 'axes.edgecolor': grid,
                         'savefig.facecolor': bg})
    rows = d['results']
    assert [(r['map'], r['K']) for r in rows] == [(m, k) for m in ['national/gaussian_00001', 'national/adaptive_00030'] for k in [20, 39, 200]]
    assert d['complete'] and len(d['evaluation_cohort']['category_cells']) == 39
    fig = plt.figure(figsize=(16, 10), dpi=400)
    fig.text(.06, .938, 'Can the current regions predict Swiss landscape types?', fontsize=23, weight='bold')
    fig.text(.06, .892, 'October 2026 model · all 2,112 visual axes · six fixed regionalizations · 39 STL categories', fontsize=14, color=muted)
    ax = fig.add_axes([.28, .29, .64, .52])
    ypos = np.array([7, 6, 5, 3.8, 2.8, 1.8])
    labels = []
    for i, (r, y) in enumerate(zip(rows, ypos)):
        col = colours[i // 3]
        a = r['balanced_accuracy']; lo, hi = r['balanced_accuracy_ci95']
        ax.plot([lo, hi], [y, y], color=col, lw=3, solid_capstyle='round', zorder=3)
        ax.scatter(a, y, color=col, s=80, edgecolor=bg, linewidth=1, zorder=4)
        ax.text(hi + .012, y, f'{a:.1%}', va='center', fontsize=14, weight='bold', color=col)
        labels.append(('Gaussian, 1 km' if i < 3 else 'Adaptive, 30 captures') + f' · K={r["K"]}')
    base = d['baseline']; a = base['geographic_vote_balanced_accuracy']; lo, hi = base['geographic_vote_ci95']
    ax.plot([lo, hi], [.1, .1], color=muted, lw=3)
    ax.scatter(a, .1, color=muted, s=85, marker='D', zorder=4)
    ax.text(hi + .012, .1, f'{a:.1%}', va='center', fontsize=14, weight='bold', color=muted)
    ax.axhline(.9, color=grid, lw=1)
    chance = base['chance_balanced_accuracy']
    ax.axvline(chance, color=muted, ls=(0, (4, 4)), lw=1.7)
    ax.text(chance + .007, 7.6, f'Chance {chance:.2%}', color=muted, fontsize=12)
    ax.set_yticks(list(ypos) + [.1], labels + ['Geographic neighbour vote'])
    ax.tick_params(axis='y', length=0, pad=18)
    ax.set_ylim(-.55, 8)
    maximum = max(hi, max(r['balanced_accuracy_ci95'][1] for r in rows))
    ax.set_xlim(0, min(1, np.ceil((maximum + .085) / .1) * .1))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel('Balanced accuracy (average recall across STL categories)', labelpad=14)
    ax.grid(axis='x', color=grid, lw=.7, zorder=0)
    for sp in ['left', 'top', 'right']: ax.spines[sp].set_visible(False)
    c = d['evaluation_cohort']
    fig.text(.06, .19, f'{c["cells"]:,} supported 1 km cells · {c["blocks_10km"]} geographic 10 km blocks · five held-out label folds', fontsize=13, weight='bold')
    fig.text(.06, .151, 'Each region predicts its most frequent training STL category. K is the number of regions; all six planned cuts are shown.', fontsize=12, color=muted)
    fig.text(.06, .115, 'Intervals: 200 paired 5 km block resamples of fixed predictions. Geographic vote uses the 16 nearest training cells.', fontsize=12, color=muted)
    fig.text(.06, .079, 'The region maps were fitted using the full visual corpus. Only STL labels are held out; this is conditional label prediction.', fontsize=12, color=muted)
    fig.text(.06, .043, 'This tests the exported national region generation. It does not test current image clusters or end-to-end unseen-place fitting.', fontsize=12, color=muted)
    stem = OUT / ('current_regions_stl_' + ('dark' if dark else 'light'))
    fig.savefig(stem.with_suffix('.png'), dpi=400)
    fig.savefig(stem.with_suffix('.svg'))
    plt.close(fig)


def main():
    p = OUT / 'current_region_stl_results.json'
    d = json.loads(p.read_text())
    for dark in [False, True]: render(d, dark)
    vals = [r['balanced_accuracy'] for r in d['results']]
    (OUT / 'CURRENT_REGION_CAPTION.txt').write_text(
        'CURRENT NATIONAL REGIONS AND SWISS LANDSCAPE TYPOLOGY\n\n'
        f'The six prespecified region configurations achieve {min(vals):.2%}–{max(vals):.2%} balanced accuracy '
        f'against 1/39 = {1/39:.2%} chance and {d["baseline"]["geographic_vote_balanced_accuracy"]:.2%} '
        'for a training-only 16-neighbour geographic vote. This figure plots every configuration, without choosing the best. '
        'Balanced accuracy gives each of the 38 official Swiss Landscape Typology categories plus lake fill equal weight. '
        'For each of five folds of 10 km blocks, a region ID predicts the most frequent training-cell category; unseen IDs '
        'use the global training majority. Ties use the first category in the frozen ordering.\n\n'
        f'The exact historical evaluation cohort was reconstructed and its spatial baseline reproduced. The common supported '
        f'cohort contains {d["evaluation_cohort"]["cells"]:,} one-kilometre cells, excluding '
        f'{d["evaluation_cohort"]["excluded_cells"]:,} historical cells without support in one or both current maps. '
        'Each historical cell has at least 20 image rows. Its centre is looked up on the released 500 m region lattice using '
        'a fixed half-open convention; because the centre falls on a 500 m boundary, this selects the northeast subcell, '
        'not a majority across the 1 km footprint. The same supported cells and original folds are used for all six comparisons.\n\n'
        'The configurations are Gaussian bandwidth 1 km and adaptive support 30 captures, each cut into K=20, K=39 and K=200 '
        'regions. Maps use all 2,112 frozen visual axes, model '
        + d['model'] + '. The regionalization was already fitted over the full visual corpus, including the evaluation locations. '
        'This is conditional/transductive prediction of withheld STL labels, not an end-to-end test in unseen geography. '
        'K=200 has no original stability diagnostics at that exact cut; this new STL label check does not replace them.\n\n'
        'Whiskers are percentile intervals from 200 paired resamples of 5 km blocks, holding maps and out-of-fold predictions '
        'fixed. They are descriptive conditional intervals, not simultaneous intervals, a spatial-null significance test, or '
        'uncertainty in the fitted maps. STL is a convergent reference, not perceptual ground truth. No claim about the current '
        'image clusters is made. Cluster agreement is separately shown in the explicitly dated September evidence figure.\n\n'
        'Exact outcomes, predictions, fixed protocol, synthetic checks and source identities accompany this figure. '
        f'Result SHA256: {hashlib.sha256(p.read_bytes()).hexdigest()}.\n')
    print('Current region STL figures and caption written.')


if __name__ == '__main__': main()
