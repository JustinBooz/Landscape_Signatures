#!/usr/bin/env python
"""Markdown tables of a repair-generation (r2) folder, read from its artefacts (never typed): per-protocol laws (bands, image, relation
profiles), key paired differences, matched cells (nearest-fit distance x provider match), matched-radius other-campaign vs support-matched
controls, area-level persistence with spatial-block intervals, and the cross-family comparison. Usage:
    python scripts/biel_field_ms_r3/report_tables_ms_r3.py --out <folder> [--protocol capture_fold:0 ...]"""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--protocol', action='append'); a = ap.parse_args(); O = Path(a.out)
j = lambda p: json.load(open(p))
def ci(x, d=3):
    if not x or x.get('mean') is None: return '-'
    return f"{x['mean']:.{d}f} [{x['lo']:.{d}f}, {x['hi']:.{d}f}]" if 'lo' in x else f"{x['mean']:.{d}f}"
KEY = ('field_neighbour', 'field_neighbour_nbr', 'field_neighbour_reassigned', 'field_neighbour_other_campaign', 'field_multires', 'field_blind', 'ref_k16', 'ref_k32', 'ref_k16_other_campaign', 'ref_k16_reassigned', 'marginal_empirical')
for rd in sorted((O / 'runs').glob('*')):
    if a.protocol and rd.name not in [p.replace(':', '_') for p in a.protocol]: continue
    sp = rd / 'evaluation/scores.json'
    if not sp.exists(): continue
    S = j(sp); print(f"\n### {S['protocol']}: {S['scored_rows']:,} scored rows{' (BOUNDED cohort of ' + format(S['scored_of'], ',') + ')' if S['bounded'] else ''}\n")
    print('| law | es_bands | es_image | es_rel (relation profile) | presence Brier | undefined rows | median radius |'); print('|---|---|---|---|---|---|---|')
    for law in [k for k in KEY if k in S['laws']] + sorted(k for k in S['laws'] if k.startswith('ref_r') and ('other_campaign' in k or 'support_matched' in k)):
        v = S['laws'][law]; rad = '' if v.get('radius_m_median') is None else '%.0f m' % v['radius_m_median']
        print(f"| {law} | {ci(v.get('es_bands'))} | {ci(v.get('es_img') or v.get('es_image'))} | {ci(v.get('es_rel'), 4)} | {ci(v.get('presence_brier'), 4)} | {v.get('undefined_rows', '')} | {rad} |")
    print('\nPaired differences on identical rows (500 m row-block bootstrap; negative = first law better):\n'); print('| difference | bands | image | relation profile |'); print('|---|---|---|---|')
    for a_, b_ in (('field_neighbour', 'field_blind'), ('field_neighbour', 'ref_k16'), ('field_neighbour', 'ref_k32'), ('field_neighbour', 'field_neighbour_reassigned'), ('field_neighbour_nbr', 'field_neighbour'), ('field_multires', 'field_blind'), ('field_neighbour', 'marginal_empirical')):
        P = S['paired']; k = f'{a_}_minus_{b_}'
        if f'{k}__es_bands' in P: print(f"| {a_} - {b_} | {ci(P.get(k + '__es_bands'), 4)} | {ci(P.get(k + '__es_image'), 4)} | {ci(P.get(k + '__es_rel'), 4)} |")
    M = S.get('matched') or {}
    if M.get('cells'):
        print(f"\nMatched cells (bands; d = nearest fit capture distance bin over edges {M['edges_m']} m, p = provider match; rows, mean difference [interval where >= 200 rows and 20 blocks]):\n")
        cells = sorted({c for v in M['cells'].values() for c in v}, key=lambda c: (int(c.split('_')[0][1:]), c))
        print('| comparison | ' + ' | '.join(cells) + ' |'); print('|---|' + '---|' * len(cells))
        for name, v in M['cells'].items():
            if not name.endswith('__bands'): continue
            print(f"| {name[:-7]} | " + ' | '.join(('-' if c not in v else f"{v[c]['rows']}: {ci(v[c].get('interval') or dict(mean=v[c]['mean']), 4)}") for c in cells) + ' |')
    MR = S.get('matched_radius') or {}
    if MR:
        print('\nMatched-radius control (other-campaign law minus a support-matched law of the same number of random captures in the same radius):\n'); print('| radius | space | rows | difference | member distance median (other campaign / matched) | captures median |'); print('|---|---|---|---|---|---|')
        for r, vv in MR.items():
            for tg, v in vv.items():
                for sp_, x in v.items():
                    if 'other_campaign_minus_support_matched' in x: print(f"| {float(r):g} m | {tg} / {sp_} | {x['rows']:,} | {ci(x['other_campaign_minus_support_matched'], 4)} | {x['member_dist_m_median']['other_campaign']:.0f} / {x['member_dist_m_median']['support_matched']:.0f} m | {x['captures_median']:.0f} |")
                    else: print(f"| {float(r):g} m | {tg} / {sp_} | {x['rows']} | {x['status']} | | |")
    if S['area']:
        print('\nArea level (bands; capture-level energy distance of the held-out captures to each law; spatial block bootstrap, intervals withheld when dependence spans the footprint):\n')
        print('| radius | nodes | law | mean ED | interval | blocks / side | dependence range |'); print('|---|---|---|---|---|---|---|')
        for r, v in S['area'].items():
            for law, x in (v.get('persistence') or {}).items():
                iv = '-' if not x.get('interval') else f"[{x['interval'][0]:.4f}, {x['interval'][1]:.4f}]"
                print(f"| {float(r):g} m | {v.get('nodes')} | {law} | {x['mean']:.4f} | {iv if x.get('interval') else x.get('interval_status')} | {x.get('blocks', '-')} / {x.get('block_side_m', 0):.0f} m | {('%.0f m' % x['dependence_range_m']) if x.get('dependence_range_m') else '-'} |")
cp = O / 'runs/compare_capture_fold__campaign_fold.json'
if cp.exists():
    C = j(cp); print(f"\n### Capture folds vs campaign folds (pooled; {C['rows']['A']:,} / {C['rows']['B']:,} rows; descriptive)\n"); print('| comparison | capture family | campaign family | capture family standardised to campaign cells | campaign family on shared cells |'); print('|---|---|---|---|---|')
    for k, v in C['standardised'].items(): print(f"| {k} | {v['A_raw']:.4f} | {v['B_raw']:.4f} | {v['A_standardised_to_B']:.4f} | {v['B_on_shared_cells']:.4f} |")
