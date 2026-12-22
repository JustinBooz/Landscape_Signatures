#!/usr/bin/env python3
"""Compact static figure from the completed, fixed-endpoint audit."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('/media/jubooz/EXTERNAL_2/human_study_joint_audit_20261202')


def main():
    data = json.loads((OUT/'design/DESIGN_AUDIT.json').read_text())
    recipes = data['recipes']
    primary = data['primary_recipe']
    panels = ['six_singles', 'without_T04', 'without_T03', 'latest_eight', 'full_ten']
    labels = ['Six singles', '+ Martigny\n(two dates)', '+ Sant’Antonino\n(two dates)', '+ both sites\n(later dates only)', 'All ten images\n(both dates)']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'axes.labelcolor': '#424242'})
    fig = plt.figure(figsize=(13.5, 10), facecolor='#fafaf7')
    grid = fig.add_gridspec(2, 2, left=.085, right=.965, bottom=.12, top=.86, hspace=.47, wspace=.27)
    fig.suptitle('What do the two temporal sites add?', x=.085, y=.97, ha='left', fontsize=22, weight='bold')
    fig.text(.085, .915, 'Fixed six singles + Martigny and Sant’Antonino  |  Model-based audit, 2 December 2026', fontsize=11, color='#555555')
    colors = {'primary': '#176b58', 'rect': '#a65d27', 'range': '#b4bbb6'}
    for col, (metric, title) in enumerate([('total_score', 'Total design information'), ('normalized_score', 'Information per comparison')]):
        ax = fig.add_subplot(grid[0, col], facecolor='#fafaf7')
        for k, p in enumerate(panels):
            def ratio(r):
                ps = recipes[r]['panels']
                return ps[p][metric] / ps['six_singles'][metric]
            yaws = [ratio(r) for r in recipes if r.startswith('yaw')]
            ax.vlines(k, min(yaws), max(yaws), color=colors['range'], lw=6, zorder=1)
            ax.scatter(k-.07, ratio(primary), s=50, color=colors['primary'], zorder=3)
            ax.scatter(k+.07, ratio('rectilinear4'), s=45, marker='s', color=colors['rect'], zorder=3)
            ax.annotate(f'{ratio(primary):.2f}×', (k-.07, ratio(primary)), xytext=(0, 10), textcoords='offset points', ha='center', fontsize=10, color=colors['primary'])
        ax.axhline(1, color='#777777', lw=.8, ls='--')
        ax.set_xticks(range(len(panels)), labels, fontsize=9)
        ax.set_xlim(-.5, 4.5)
        ax.set_ylim(bottom=0)
        ax.set_ylabel('Relative to six singles with the same image recipe')
        ax.set_title(title, loc='left', pad=16)
        ax.grid(axis='y', color='#ddddda', lw=.6, zorder=0)
    for col, (metric, title) in enumerate([('content', 'Before/after difference in visual content'), ('configuration', 'Before/after difference in visual arrangement')]):
        ax = fig.add_subplot(grid[1, col], facecolor='#fafaf7')
        for k, name in enumerate(['Martigny', 'Sant’Antonino']):
            def value(r):
                return recipes[r]['temporal_distances']['within_temporal_pairs'][k]['descriptive_single_pair_comparison'][metric]['ratio_to_single_pair_median']
            yaws = [value(r) for r in recipes if r.startswith('yaw')]
            ax.vlines(k, min(yaws), max(yaws), color=colors['range'], lw=6)
            ax.scatter(k-.05, value(primary), s=65, color=colors['primary'], zorder=3)
            ax.scatter(k+.05, value('rectilinear4'), s=55, marker='s', color=colors['rect'], zorder=3)
            ax.annotate(f'{value(primary):.2f}×', (k-.05, value(primary)), xytext=(0, 11), textcoords='offset points', ha='center', color=colors['primary'])
        ax.axhline(1, color='#777777', lw=.8, ls='--')
        ax.set_xticks([0, 1], ['Martigny', 'Sant’Antonino'])
        ax.set_xlim(-.5, 1.5)
        ax.set_ylim(0, max(1.15, ax.get_ylim()[1]*1.12))
        ax.set_ylabel('Relative to median of 15 single-site differences')
        ax.set_title(title, loc='left', pad=16)
        ax.grid(axis='y', color='#ddddda', lw=.6, zorder=0)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=colors['primary'], marker='o', ls='', label='Whole panorama, four-seam mean'),
               Line2D([], [], color=colors['rect'], marker='s', ls='', label='Four rectilinear views (coverage sensitivity)'),
               Line2D([], [], color=colors['range'], lw=6, label='Individual panorama seam range')]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.078, .045), frameon=False, ncol=3, fontsize=10)
    fig.text(.085, .023, 'Gray ranges are preprocessing sensitivities, not confidence intervals. Information is a design proxy, not measured human power.\nBoth temporal pairs switch from Google to Apple; visual change includes capture effects. Mapped context is shared between dates.', fontsize=9, color='#555555')
    fig.savefig(OUT/'joint_audit.png', dpi=160, facecolor=fig.get_facecolor())
    fig.savefig(OUT/'joint_audit.svg', facecolor=fig.get_facecolor())
    print(OUT/'joint_audit.png')


if __name__ == '__main__':
    main()
