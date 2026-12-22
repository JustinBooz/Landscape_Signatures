#!/usr/bin/env python
"""Markdown tables of a multiscale-field folder, read from its artefacts (never typed): the model-free ladder, per-protocol per-row laws,
paired differences against the comparators, calibration, area-level persistence / contrasts and strata. Usage:
    python scripts/biel_field_ms/report_tables_ms_20261018.py --out <folder> [--protocol capture_fold:0]"""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--protocol', action='append'); a = ap.parse_args(); O = Path(a.out)
j = lambda p: json.load(open(p))
def ci(x, d=3): return '—' if not x or x.get('mean') is None else f"{x['mean']:.{d}f} [{x['lo']:.{d}f}, {x['hi']:.{d}f}]"
lp = O / 'ladder/ladder.json'
if lp.exists():
    L = j(lp); print(f"### Model-free ladder ({L['population']}; {L['rows']:,} rows, {L['captures']:,} captures; bands space, capture-level energy statistics)\n")
    print('| radius | neighbourhoods (>= 2 captures) | captures / node (median) | dispersion between captures | between headings of one capture | disk vs annulus to 2r | adjacent contrast (disjoint) | contrast / dispersion |')
    print('|---|---|---|---|---|---|---|---|')
    for r, v in L['rungs'].items():
        q = lambda k: '—' if not v.get(k) else f"{v[k]['mean']:.4f}"
        print(f"| {float(r):g} m | {v['lattice']['nodes']:,} | {v['lattice']['captures_per_node']['median'] if v['lattice']['captures_per_node'] else '—'} | {q('within_dispersion_between_captures')} | {q('between_headings_of_one_capture')} | {q('disk_vs_annulus_to_2r')} | {q('adjacent_contrast_disjoint')} | {v['adjacent_contrast_over_within']:.3f} |" if v.get('adjacent_contrast_over_within') is not None else f"| {float(r):g} m | {v['lattice']['nodes']:,} | — | — | — | — | — | — |")
    s = L['support']; print('\nSupport at fit positions (other captures):\n'); print('| radius | captures median (p10) | campaigns median | share with another campaign |'); print('|---|---|---|---|')
    for r, v in s['metric'].items(): print(f"| {float(r):g} m | {v['captures']['median']:.0f} ({v['captures']['p10']:.0f}) | {v['campaigns']['median']:.0f} | {v['share_with_other_campaign']:.3f} |")
    print('\n| k nearest captures | radius reached median (p10, p90) |'); print('|---|---|')
    for k, v in s['support'].items(): print(f"| {k} | {v['radius_m']['median']:.0f} m ({v['radius_m']['p10']:.0f}, {v['radius_m']['p90']:.0f}) |")
for rd in sorted((O / 'runs').glob('*')):
    if a.protocol and rd.name not in [p.replace(':', '_') for p in a.protocol]: continue
    sp = rd / 'evaluation/scores.json'
    if not sp.exists(): continue
    S = j(sp); print(f"\n### {S['protocol']}: {S['scored_rows']:,} scored rows{' (BOUNDED cohort of ' + format(S['scored_of'], ',') + ')' if S['bounded'] else ''}\n\n{S['disclosure']}\n")
    print('| law | es_bands | es_image | presence Brier | co-occurrence Brier | undefined rows | median radius |'); print('|---|---|---|---|---|---|---|')
    def rad(v): return '' if v.get('radius_m_median') is None else '%.0f m' % v['radius_m_median']
    for law, v in S['laws'].items(): print(f"| {law} | {ci(v.get('es_bands'))} | {ci(v.get('es_img') or v.get('es_image'))} | {ci(v.get('presence_brier'), 4)} | {ci(v.get('cooccurrence_brier'), 4)} | {v.get('undefined_rows', '')} | {rad(v)} |")
    print('\nPaired differences (field minus comparator, same rows; negative = field better):\n'); print('| difference | value |'); print('|---|---|')
    for k, v in S['paired'].items():
        if k.startswith('field_multires_minus') or k.startswith('field_blind_minus') or 'zgeom' in k.split('_minus_')[0]: print(f'| {k} | {ci(v)} |')
    print('\nCalibration (exchangeable ensemble rank, 32 members):\n'); print('| law / space | rank-0 share (null 0.030) | rank-S share | mean rank fraction |'); print('|---|---|---|---|')
    for k, v in S['calibration'].items(): print(f"| {k} | {v['share_rank0']:.3f} | {v['share_rankS']:.3f} | {v['mean_rank_fraction']:.3f} |")
    if S['area']:
        print('\nArea level (lattice neighbourhoods with >= 2 held-out and >= 2 fit captures; capture-level energy distances, bands):\n'); print('| radius | nodes | ED(held, fit) | ED(held, fit quantised) | ' + ' | '.join(f'ED(held, {n})' for n in next(iter(S['area'].values())).get('persistence', {}) if n.startswith('ed_') and n not in ('ed_fit', 'ed_fit_quantised')) + ' | contrast rank corr held vs fit | held vs multires |')
        for r, v in S['area'].items():
            P = v.get('persistence', {}); C = v.get('contrasts', {}); keys = [n for n in P if n not in ('ed_fit', 'ed_fit_quantised')]
            print(f"| {float(r):g} m | {v['nodes']} | {P.get('ed_fit', {}).get('mean', float('nan')):.4f} | {P.get('ed_fit_quantised', {}).get('mean', float('nan')):.4f} | " + ' | '.join(f"{P[n]['mean']:.4f}" for n in keys) + f" | {C.get('spearman_held_vs_fit', float('nan')):.3f} | {C.get('spearman_held_vs_multires', float('nan')):.3f} |")
