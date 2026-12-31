#!/usr/bin/env python3
"""Render fixed tables and a forest plot from the completed transfer analysis."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/ar_transfer_20261231')
REPO = Path(__file__).resolve().parents[3]
LABELS = {
    'attention_conditional_L12': 'CLS-to-patch attention, layer 12',
    'attention_conditional_L18': 'CLS-to-patch attention, layer 18',
    'relation_angular_separation_rad': 'Angular separation of parts',
    'relation_source_elevation_rad': 'Part elevation',
    'relation_cos_delta_azimuth': 'Cosine of part azimuth difference',
    'relation_attention': 'Part-to-part attention',
    'relation_attention_x_angular_separation': 'Attention × angular separation',
    'relation_attention_x_source_elevation': 'Attention × source elevation',
    'relation_attention_x_target_elevation': 'Attention × target elevation',
    'relation_attention_x_cos_delta_azimuth': 'Attention × cosine of azimuth difference',
    'relation_attention_x_sin_delta_azimuth': 'Attention × sine of azimuth difference',
    'relation_touch_fraction': 'Fraction of touching part pairs',
    'relation_attention_x_touch': 'Attention × touching',
    'relation_depth_order_x_sin_delta_azimuth': 'Depth order × sine of azimuth difference',
    'relation_occlusion_order_x_sin_delta_azimuth': 'Occlusion order × sine of azimuth difference',
}


def f(value, digits=4):
    return '—' if value is None else f'{value:.{digits}g}'


def main():
    path = ROOT / 'analysis/results.json'
    raw = path.read_bytes()
    result = json.loads(raw)
    assert result['status'] == 'complete_fixed_analysis'
    assert result['population']['captures'] == 354
    figdir = REPO / 'v2/figures/ar_transfer_20261231'
    figdir.mkdir(parents=True, exist_ok=True)
    primary = result['analyses']['all']['primary_simultaneous']
    endpoints = result['endpoints']['primary']
    fig, ax = plt.subplots(figsize=(12, 9))
    for i, name in enumerate(endpoints):
        row = primary['endpoints'][name]
        score = row.get('score')
        interval = row.get('simultaneous_interval_95')
        if score is None:
            continue
        color = '#06756f' if interval and interval[0] > 0 else '#64748b'
        if interval:
            ax.plot(interval, [i, i], color=color, lw=2)
        ax.plot(score, i, 'o', color=color, markersize=5)
    ax.axvline(0, color='#9ca3af', ls='--', lw=1)
    ax.set_yticks(range(len(endpoints)), [LABELS.get(k, k) for k in endpoints])
    ax.invert_yaxis()
    ax.set_xlabel('Equal-area repeat contrast C/D (not variance explained)')
    ax.set_title('Attention and relationships across Apple–Google observations', loc='left', pad=25)
    ax.text(0, 1.015, 'Fixed 15-endpoint family · simultaneous 95% block-bootstrap bands · selected areas',
            transform=ax.transAxes, fontsize=10, color='#475569')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=.15)
    fig.tight_layout()
    fig.savefig(figdir / 'primary_recurrence.png', dpi=180)
    plt.close(fig)

    lines = ['# Attention/relationship transfer: fixed result tables', '',
             'Generated from the bound completed analysis. Primary bands are simultaneous across eligible members of the fixed 15-endpoint family. Other intervals are pointwise, exploratory selected-block uncertainty. C/D is not variance explained.', '',
             '## Primary cross-provider layout expectation', '',
             '| Measurement | C/D | Simultaneous 95% band | Areas | Blocks | Status |',
             '|---|---:|---|---:|---:|---|']
    for name in endpoints:
        row = primary['endpoints'][name]
        ci = row.get('simultaneous_interval_95')
        lines.append(f"| {LABELS[name]} | {f(row.get('score'))} | {'—' if not ci else f(ci[0])+' to '+f(ci[1])} | {row['areas']} | {row['blocks']} | {row.get('sign', row.get('status'))} |")
    for subset, analysis in result['analyses'].items():
        lines += ['', f'## {subset}: all registered aggregate cells', '',
                  'Intervals below use the primary 20 km scheme. The bound JSON retains all four geographic schemes, per-quartet C/D/energy, area scores and missing support.', '',
                  '| Arm | Stratum | Layout | Endpoint | Areas | Quartets | C/D | Pointwise 95% |',
                  '|---|---|---|---|---:|---:|---:|---|']
        for row in analysis['summaries']:
            s = next(x for x in row['geographic_uncertainty'] if x['scheme'] == 'lv95_20km')
            ci = s['pointwise_interval_95']
            lines.append(f"| {row['arm']} | {row['stratum']} | {row['layout_pair']} | {row['endpoint']} | {s['areas']} | {s['quartets']} | {f(s['area_equal_score'])} | {'suppressed' if not ci else f(ci[0])+' to '+f(ci[1])} |")
    table = REPO / 'v2/ar_transfer_tables_20261231.md'
    table.write_text('\n'.join(lines) + '\n')
    (ROOT / 'report_render_receipt.json').write_text(json.dumps({
        'analysis_sha256': hashlib.sha256(raw).hexdigest(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'figure': str(figdir / 'primary_recurrence.png'), 'tables': str(table),
        'primary_endpoint_count': len(endpoints),
        'note': 'Rendering only; scientific acceptance depends on independent numerical check.'
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
