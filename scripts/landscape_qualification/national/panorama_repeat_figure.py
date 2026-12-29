#!/usr/bin/env python3
"""Render a descriptive repeat-alignment figure from reviewed result summaries."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = {
    'google_same_month': 'Google · same calendar month',
    'google_other_month': 'Google · different calendar months',
    'apple_same_road': 'Apple · same road level',
    'mapillary_other_month': 'Mapillary · different calendar months',
    'crossprovider': 'Apple / Google',
}
COLORS = {'dino': '#186c74', 'aim': '#a44c19', 'vjepa2': '#6c559a'}
NAMES = {'dino': 'DINOv3-7B', 'aim': 'AIM-7B', 'vjepa2': 'V-JEPA2.1'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    data = json.loads(a.results.read_text())
    # Sum the published per-stratum C and D directly; never average ratios.
    groups = {}
    for row in data['results']:
        if row['phase'] != 'phase0' or row['scale'] != '100_500m':
            continue
        if row['arm'] not in LABELS or not row['measured_edges']:
            continue
        k = (row['model'], row['arm'], row['variant'])
        g = groups.setdefault(k, {'C': 0., 'D': 0., 'n': 0})
        g['C'] += row['sum_C']; g['D'] += row['sum_D']; g['n'] += row['measured_edges']
    models = [m for m in COLORS if any(k[0] == m for k in groups)]
    arms = [(arm,var) for arm in LABELS for var in ('standard64','narrow38') if any(k[1:] == (arm,var) for k in groups)]
    if not models or not arms:
        raise SystemExit('No supported primary contrasts to plot')
    fig, ax = plt.subplots(figsize=(10.6, 5.2))
    for j, model in enumerate(models):
        for i, (arm,var) in enumerate(arms):
            g = groups.get((model, arm,var))
            if g is None or g['D'] <= 0: continue
            y = i + (j-(len(models)-1)/2)*.18
            x = g['C']/g['D']
            ax.scatter(x, y, s=48, color=COLORS[model], label=NAMES[model] if i == 0 else None, zorder=3)
            ax.annotate(f'{x:.3f}', (x,y), xytext=(6,0), textcoords='offset points', va='center', fontsize=9, color=COLORS[model])
    ax.axvline(0, color='#8d8d8d', linewidth=1)
    ax.set_xlim(-1.04,1.18)
    ax.set_xticks([-1,-.5,0,.5,1])
    ticks=[]
    for arm,var in arms:
        counts={groups[(m,arm,var)]['n'] for m in models if (m,arm,var) in groups}
        n='/'.join(map(str,sorted(counts)))
        fov='64°' if var=='standard64' else '38°'
        ticks.append(f'{LABELS[arm]} · {fov}\n{n} selected contrast(s)')
    ax.set_yticks(range(len(arms)),ticks)
    ax.invert_yaxis()
    ax.set_xlabel('Repeat alignment: sum(C) / sum(D)')
    ax.set_title('New panorama repeats within the same landscape category', loc='left', weight='bold', pad=18)
    ax.grid(axis='x', alpha=.15)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=len(models),frameon=False)
    fig.text(.02,.015,'Matched FOV within comparisons · 100–500 m between places · ≤10 m between visits. Descriptive ratios, not variance explained.\nContrasts may share captures across strata and acquisition campaigns; no population confidence intervals.',fontsize=9,color='#444444')
    fig.subplots_adjust(left=.32,right=.97,top=.86,bottom=.27)
    a.out.mkdir(parents=True,exist_ok=True)
    for suffix in ('png','svg'):
        fig.savefig(a.out/f'repeat_alignment.{suffix}',dpi=180,bbox_inches='tight')
    (a.out/'plotted_values.json').write_text(json.dumps([dict(model=m,arm=arm,variant=var,**g) for (m,arm,var),g in groups.items()],indent=2)+'\n')


if __name__ == '__main__':
    main()
