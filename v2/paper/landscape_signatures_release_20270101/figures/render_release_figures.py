#!/usr/bin/env python3
"""Render only the frozen accepted values in figure_inputs.json."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bound(path: Path) -> dict:
    d = json.loads(path.read_text())
    if d.get('schema') != 'landscape_signatures_release_figures/1':
        raise ValueError('Figure input schema differs')
    for rel, bound in d['sources'].items():
        source = REPO / rel
        if source.stat().st_size != bound['bytes'] or sha(source) != bound['sha256']:
            raise ValueError(f'Accepted source changed: {source}')
    assert d['figure1']['population']['captures'] == 2_829_796
    assert d['figure1']['scales_m'] == [500, 1000, 2000, 5000]
    assert len(d['figure2']['model_attention']['primary']) == 2
    return d


def save(fig: plt.Figure, stem: str) -> list[Path]:
    paths = [OUT / f'{stem}.png', OUT / f'{stem}.svg']
    fig.savefig(paths[0], dpi=190, facecolor='white', bbox_inches='tight')
    fig.savefig(paths[1], facecolor='white', bbox_inches='tight')
    paths[1].write_text('\n'.join(line.rstrip() for line in paths[1].read_text().splitlines()) + '\n')
    plt.close(fig)
    return paths


def common_axes(ax, *, ymax=68):
    ax.set_xticks(range(4), ['500 m', '1 km', '2 km', '5 km'])
    ax.set_ylim(0, ymax)
    ax.set_yticks(range(0, ymax + 1, 10))
    ax.set_ylabel('Between-cell share (%)')
    ax.grid(axis='y', color='#d9e1e6', linewidth=.7)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def fig1(d: dict) -> list[Path]:
    obj = d['figure1']
    colors = {'H': '#1764a2', 'Q': '#c15c31',
              'DINOv3-7B': '#1764a2', 'AIM': '#a14a95', 'V-JEPA2': '#287d62'}
    fig, axs = plt.subplots(2, 2, figsize=(15.8, 9.5), constrained_layout=False)
    fig.subplots_adjust(left=.08, right=.97, top=.83, bottom=.15, hspace=.48, wspace=.23)
    fig.suptitle('Geographic variation across four scales', x=.08, y=.965,
                 ha='left', fontsize=19, fontweight='bold')
    fig.text(.08, .925, 'Same 2,829,796 admitted development captures · 5,047,131 views · EPSG:2056',
             fontsize=11, color='#384b58')
    x = list(range(4))

    ax = axs[0, 0]
    for name in ('H', 'Q'):
        ax.plot(x, obj['hq'][name]['primary'], marker='o', linewidth=2.4,
                color=colors[name], label=f'{name} ({"content" if name == "H" else "configuration"})')
    common_axes(ax, ymax=68)
    ax.set_title('A  ·  H/Q coefficient traces, equal capture mass', loc='left', fontsize=12, fontweight='bold')
    ax.legend(frameon=False, ncol=2, loc='upper right', fontsize=9)

    ax = axs[0, 1]
    for name in ('DINOv3-7B', 'AIM', 'V-JEPA2'):
        ax.plot(x, obj['native'][name]['primary'], marker='o', linewidth=2.3,
                color=colors[name], label=name)
    common_axes(ax, ymax=68)
    ax.set_title('B  ·  Three dense encoders, equal capture mass', loc='left', fontsize=12, fontweight='bold')
    ax.legend(frameon=False, ncol=3, loc='upper right', fontsize=9)

    ax = axs[1, 0]
    modes = [('common_google_apple', 'Common Apple/Google', '#7362a4'),
             ('equal_base_cell_mass', 'Equal 500 m cell mass', '#d28229')]
    for mode, label, color in modes:
        for name, style in [('H', '-'), ('Q', '--')]:
            ax.plot(x, obj['hq'][name][mode], linestyle=style, marker='o',
                    markersize=4.2, linewidth=1.9, color=color, label=f'{label} · {name}')
    common_axes(ax, ymax=68)
    ax.set_title('C  ·  H/Q weighting and support sensitivity', loc='left', fontsize=12, fontweight='bold')
    ax.legend(frameon=False, ncol=2, loc='upper right', fontsize=8)

    ax = axs[1, 1]
    for name, offset in [('DINOv3-7B', -.07), ('AIM', 0), ('V-JEPA2', .07)]:
        for field, mark, mode_offset in [('common_google_apple_endpoints', 'o', -.018),
                                         ('equal_base_cell_mass_endpoints', 's', .018)]:
            ax.scatter([0 + offset + mode_offset, 3 + offset + mode_offset],
                       obj['native'][name][field], color=colors[name],
                       marker=mark, s=62, zorder=3)
    common_axes(ax, ymax=68)
    ax.set_title('D  ·  Native sensitivity: reported endpoints only', loc='left', fontsize=12, fontweight='bold')
    ax.legend(handles=[Line2D([0], [0], color='#394b57', lw=0, marker='o', label='Common Apple/Google'),
                       Line2D([0], [0], color='#394b57', lw=0, marker='s', label='Equal 500 m cell mass')],
              frameon=False, fontsize=8, loc='upper right')
    fig.text(.08, .085, 'Shares use each representation’s own total trace. Lines join reported scale estimates; they are not fitted trends.',
             fontsize=10, color='#384b58')
    fig.text(.08, .06, 'Common-provider support: 336,414 captures in 23,327 base cells. Equal-cell weighting retains all primary captures.',
             fontsize=10, color='#384b58')
    fig.text(.08, .035, 'Panel D shows only 500 m and 5 km sensitivity points (horizontally offset for visibility); intermediate values were not tabulated.',
             fontsize=10, color='#384b58')
    return save(fig, '01_geographic_scale')


def point(ax, y: float, item: dict, color: str, *, primary: bool, precision: int = 4):
    score = item['score']
    if item['interval'] is not None:
        lo, hi = item['interval']
        ax.errorbar(score, y, xerr=[[score - lo], [hi - score]], fmt='o',
                    color=color, ecolor=color, markersize=7, capsize=4,
                    elinewidth=2.1, zorder=4)
    else:
        ax.scatter(score, y, s=55, facecolors='white', edgecolors=color,
                   linewidths=2, marker='D', zorder=4)
    ax.text(.745, y, f'{score:+.{precision}f}'.replace('+', ''), ha='right', va='center',
            fontsize=10, color='#263844', fontweight='bold' if primary else 'normal')


def score_axes(ax, labels: list[str]):
    ax.set_xlim(-.11, .77)
    ax.set_xticks([0, .2, .4, .6])
    ax.set_xlabel('Equal-area recurrence C/D (dimensionless)')
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color='#657885', lw=1)
    ax.grid(axis='x', color='#dde4e8', linewidth=.7)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='y', length=0)


def fig2(d: dict) -> list[Path]:
    obj = d['figure2']
    fig, axs = plt.subplots(1, 2, figsize=(15.8, 7.7))
    fig.subplots_adjust(left=.16, right=.96, top=.78, bottom=.23, wspace=.40)
    fig.suptitle('Nearby-place differentiation recurs across providers', x=.06, y=.96,
                 ha='left', fontsize=19, fontweight='bold')
    fig.text(.06, .915, 'Separate measured operators · selected areas, not a national probability sample',
             fontsize=11, color='#384b58')

    native = obj['native_arrangement']
    ax = axs[0]
    labels = ['Apple–Google · primary', 'Apple dates · temporal', 'Google dates · temporal']
    score_axes(ax, labels)
    point(ax, 0, native['primary'], '#1764a2', primary=True, precision=6)
    for i, row in enumerate(native['temporal'], 1):
        point(ax, i, row, '#1764a2', primary=False, precision=6)
    ax.set_ylim(2.6, -.6)
    ax.set_title('A  ·  Native 7B centered arrangement', loc='left', fontsize=12, fontweight='bold')

    attn = obj['model_attention']
    ax = axs[1]
    labels = ['Apple–Google · layer 12', 'Apple–Google · layer 18',
              'Apple dates · layer 12', 'Apple dates · layer 18',
              'Google dates · layer 12', 'Google dates · layer 18']
    score_axes(ax, labels)
    for i, row in enumerate(attn['primary']):
        point(ax, i, row, '#a14a95' if row['layer'] == 12 else '#287d62', primary=True)
    for i, row in enumerate(attn['temporal'], 2):
        point(ax, i, row, '#a14a95' if row['layer'] == 12 else '#287d62', primary=False)
    ax.set_ylim(5.6, -.6)
    ax.set_title('B  ·  ViT-L patch-conditional CLS attention', loc='left', fontsize=12, fontweight='bold')

    fig.text(.06, .145, 'Filled circles with bars: Apple–Google primary (161 overlapping quartets; 43 areas; 29 geographic blocks).',
             fontsize=10, color='#384b58')
    fig.text(.06, .118, 'Panel A bars: approximate geographic 95% interval. Panel B bars: approximate simultaneous 95% bands over 15 fixed endpoints.',
             fontsize=10, color='#384b58')
    fig.text(.06, .091, 'Open diamonds: temporal point estimates only. Apple: 21 quartets / 10 areas / 8 blocks. Google: 9 / 7 / 6; intervals suppressed.',
             fontsize=10, color='#384b58')
    fig.text(.06, .064, 'Operators and interval constructions differ. Score magnitudes do not rank families or represent variance explained.',
             fontsize=10, color='#384b58')
    return save(fig, '02_recurrence')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', type=Path, required=True)
    args = ap.parse_args()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.labelsize': 10,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9,
                         'svg.fonttype': 'none'})
    d = load_bound(args.inputs)
    outputs = fig1(d) + fig2(d)
    print(json.dumps({'files': [str(p) for p in outputs],
                      'input_sha256': sha(args.inputs)}, indent=2))


if __name__ == '__main__':
    main()
