#!/usr/bin/env python
"""Run-report tables of the r3 production run, read from its artefacts (never typed; read-only): per-lane stage timeline and faults from the
outcome logs, a headline panel per protocol (energy score on 2 x 2 bands and on relation profiles, with paired differences against the blind
law and the 16-nearest reference), the area-level energy distances of the held-out captures to each law, and the pooled capture-fold vs
campaign-fold comparison. Usage: python production_report_tables_r3.py [--out <production root>]"""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/media/jubooz/EXTERNAL_2/biel_field_multiscale_production_20261019_r3'); a = ap.parse_args(); O = Path(a.out)
j = lambda p: json.load(open(p))
def ci(x, d=3):
    if not x or x.get('mean') is None: return '-'
    return f"{x['mean']:.{d}f} [{x['lo']:.{d}f}, {x['hi']:.{d}f}]" if 'lo' in x else f"{x['mean']:.{d}f}"
PROTS = ['capture_fold:0', 'capture_fold:1', 'capture_fold:2', 'capture_fold:3', 'capture_fold:4', 'campaign_fold:0', 'campaign_fold:1', 'campaign_fold:2', 'campaign_fold:3', 'campaign_fold:4', 'region_fold:3', 'descriptive']

print('### Run timeline (from the outcome logs)\n'); print('| lane | first stage start | last stage end | plan stages ok | non-ok attempts |'); print('|---|---|---|---|---|')
faults = []
for lane in ('A', 'B'):
    p = O / 'logs' / f'outcomes_{lane}.jsonl'
    if not p.exists(): continue
    oc = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]; ok = [o for o in oc if o['result'] == 'ok']; bad = [o for o in oc if o['result'] != 'ok']; faults += bad
    print(f"| {lane} | {oc[0]['time'][5:16]} | {oc[-1]['time'][5:16]} | {len(ok)} | {len(bad)} |")
if faults:
    print('\nNon-ok attempts (each followed by a successful retry unless stated):\n')
    for o in faults: print(f"- {o['time'][5:16]} lane {o['lane']} {o['kind']} {o['stage']} {o['args']}: {o['result']} rc {o['rc']} (attempt {o['attempt']})")

print('\n### Headline panel per protocol (energy score, lower is better; 500 m row-block intervals; all scored rows)\n')
print('| protocol | scored rows | neighbour field, bands | blind, bands | 16-nearest, bands | atom field, bands | neighbour - blind, bands | neighbour - 16-nearest, bands | neighbour - blind, relation profile |')
print('|---|---|---|---|---|---|---|---|---|')
for p in PROTS:
    sp = O / 'runs' / p.replace(':', '_') / 'evaluation/scores.json'
    if not sp.exists(): print(f'| {p} | (not evaluated yet) |||||||'); continue
    S = j(sp); L = S['laws']; P = S['paired']
    def law(n, k='es_bands'): return ci(L.get(n, {}).get(k))
    print(f"| {p} | {S['scored_rows']:,} | {law('field_neighbour')} | {law('field_blind')} | {law('ref_k16')} | {law('field_multires')} | {ci(P.get('field_neighbour_minus_field_blind__es_bands'), 4)} | "
          f"{ci(P.get('field_neighbour_minus_ref_k16__es_bands'), 4)} | {ci(P.get('field_neighbour_minus_field_blind__es_rel'), 4)} |")

print('\n### Area level: energy distance of the held-out captures to each law (bands; descriptive means, intervals only where certified)\n')
print('| protocol | radius | nodes | to fit captures | to neighbour field | to atom field | to blind |'); print('|---|---|---|---|---|---|---|')
for p in PROTS:
    sp = O / 'runs' / p.replace(':', '_') / 'evaluation/scores.json'
    if not sp.exists(): continue
    S = j(sp)
    for r, v in (S.get('area') or {}).items():
        if float(r) not in (50.0, 200.0, 800.0): continue
        P = v.get('persistence', {}); g = lambda k: ci(P.get(k), 4) if P.get(k, {}).get('interval') is None else f"{P[k]['mean']:.4f} [{P[k]['interval'][0]:.4f}, {P[k]['interval'][1]:.4f}]"
        print(f"| {p} | {float(r):g} m | {v.get('nodes')} | {g('ed_fit')} | {g('ed_neighbour')} | {g('ed_multires')} | {g('ed_blind')} |")

cp = O / 'runs/compare_capture_fold__campaign_fold.json'
if cp.exists():
    C = j(cp); print(f"\n### Capture folds vs campaign folds (pooled over five folds each; {C['rows']['A']:,} / {C['rows']['B']:,} rows; descriptive)\n")
    print('| comparison | capture family | campaign family | capture family standardised to campaign cells | campaign family on shared cells |'); print('|---|---|---|---|---|')
    for k, v in C['standardised'].items(): print(f"| {k} | {v['A_raw']:.4f} | {v['B_raw']:.4f} | {v['A_standardised_to_B']:.4f} | {v['B_on_shared_cells']:.4f} |")
    pr = C.get('paired_rows', {}); print(f"\nPer-row paired (same photographs, {pr.get('rows', 0):,} rows):\n"); print('| comparison | capture family | campaign family |'); print('|---|---|---|')
    for k, v in pr.items():
        if isinstance(v, dict) and 'capture_family' in v: print(f"| {k} | {v['capture_family']:.4f} | {v['campaign_family']:.4f} |")
else: print('\n(cross-family comparison not written yet)')

# ---- added 2026-10-19 23:40: sections answering the registered questions beyond the headline panel ----
def S_of(p):
    sp = O / 'runs' / p.replace(':', '_') / 'evaluation/scores.json'; return j(sp) if sp.exists() else None
def es(S, law, k='es_bands', d=3): return ci(S['laws'].get(law, {}).get(k), d) if S else '-'
EDGES = ['< 12.5 m', '12.5-25 m', '25-50 m', '50-100 m', '100-200 m', '200-400 m', '>= 400 m']
if cp.exists():
    print('\n### Same photographs by distance to the nearest fit capture (campaign-family distance; per-row paired means, weighted)\n')
    print('| comparison | ' + ' | '.join(EDGES) + ' |'); print('|---|' + '---|' * len(EDGES))
    for k in ('field_neighbour_minus_field_blind__bands', 'field_neighbour_minus_field_blind__rel', 'ref_k16_minus_field_blind__bands', 'field_multires_minus_field_blind__bands', 'field_neighbour_minus_ref_k16__bands'):
        b = C['paired_rows'].get(k, {}).get('by_campaign_family_nearest_fit_bin', {})
        print(f'| {k}, capture family | ' + ' | '.join(f"{b[str(i)]['capture_family']:+.4f}" if str(i) in b else '-' for i in range(7)) + ' |')
        print(f'| {k}, campaign family | ' + ' | '.join(f"{b[str(i)]['campaign_family']:+.4f}" if str(i) in b else '-' for i in range(7)) + ' |')
    b = C['paired_rows']['field_neighbour_minus_field_blind__bands']['by_campaign_family_nearest_fit_bin']; print('| rows | ' + ' | '.join(f"{b[str(i)]['rows']:,}" if str(i) in b else '-' for i in range(7)) + ' |')

FULL = ('capture_fold:0', 'campaign_fold:0', 'region_fold:3')
print('\n### Multiscale ablation and location control, pointwise (energy score; protocols carrying the full set)\n')
print('| protocol | neighbour, bands | neighbour + node loss, bands | neighbour, reassigned coordinates, bands | blind, bands | neighbour, relation | neighbour + node loss, relation | reassigned, relation | blind, relation |'); print('|---|---|---|---|---|---|---|---|---|')
for p in FULL:
    S = S_of(p); print(f"| {p} | {es(S, 'field_neighbour')} | {es(S, 'field_neighbour_nbr')} | {es(S, 'field_neighbour_reassigned')} | {es(S, 'field_blind')} | {es(S, 'field_neighbour', 'es_rel')} | {es(S, 'field_neighbour_nbr', 'es_rel')} | {es(S, 'field_neighbour_reassigned', 'es_rel')} | {es(S, 'field_blind', 'es_rel')} |")
print('\n### Multiscale ablation and location control, area level (energy distance of held-out captures to each law; certified intervals only)\n')
print('| protocol | radius | nodes | neighbour | neighbour + node loss | reassigned | fit captures | blind |'); print('|---|---|---|---|---|---|---|---|')
def g(P, k):
    x = P.get(k)
    if not x: return '-'
    return f"{x['mean']:.4f} [{x['interval'][0]:.4f}, {x['interval'][1]:.4f}]" if x.get('interval') else f"{x['mean']:.4f}"
for p in FULL:
    S = S_of(p)
    for r, v in S['area'].items(): P = v['persistence']; print(f"| {p} | {float(r):g} m | {v['nodes']} | {g(P, 'ed_neighbour')} | {g(P, 'ed_neighbour_nbr')} | {g(P, 'ed_neighbour_reassigned')} | {g(P, 'ed_fit')} | {g(P, 'ed_blind')} |")

print('\n### Same place, other campaign vs own campaign (capture folds; reference law of other-campaign captures minus a matched law; bands; 500 m block intervals)\n')
print('| protocol | radius | matching | rows | other campaign minus matched | captures (median) | member distance other / matched (median m) | distance mismatch (median m) |'); print('|---|---|---|---|---|---|---|---|')
for p in PROTS[:5] + ['descriptive']:
    S = S_of(p)
    for r, v in S['matched_radius'].items():
        for mt in ('any_provider', 'any_provider_distance_matched', 'same_provider', 'same_provider_distance_matched'):
            x = v.get(mt, {}).get('bands')
            if not x or not x.get('rows'): continue
            md = x.get('member_dist_m_median', {}); mm = x.get('distance_mismatch_m_median')
            print(f"| {p} | {float(r):g} m | {mt.replace('_', ' ')} | {x['rows']:,} | {ci(x['other_campaign_minus_support_matched'], 4)} | {x.get('captures_median')} | {md.get('other_campaign', float('nan')):.1f} / {list(md.values())[-1]:.1f} | {'-' if mm is None else f'{mm:.1f}'} |")
print('\nIn the capture folds the neighbour field restricted to other-campaign context (bands, minus blind):\n')
print('| protocol | neighbour, other-campaign context, minus blind | neighbour minus blind |'); print('|---|---|---|')
for p in PROTS[:5] + ['descriptive']:
    S = S_of(p); print(f"| {p} | {ci(S['paired'].get('field_neighbour_other_campaign_minus_field_blind__es_bands'), 4)} | {ci(S['paired'].get('field_neighbour_minus_field_blind__es_bands'), 4)} |")

print('\n### Observation-based reference by scale (energy score, bands; mean over the folds of each family)\n')
REFS = ['ref_r12.5', 'ref_r25', 'ref_r50', 'ref_r100', 'ref_r200', 'ref_r400', 'ref_r800', 'ref_r1600', 'ref_r3200', 'ref_r6400', 'ref_k1', 'ref_k4', 'ref_k16', 'ref_k64', 'ref_k256', 'ref_k1024', 'marginal_empirical', 'field_neighbour', 'field_multires', 'field_blind']
fam = {'capture folds': PROTS[:5], 'campaign folds': PROTS[5:10], 'region fold 3': ['region_fold:3'], 'descriptive': ['descriptive']}
print('| law | ' + ' | '.join(fam) + ' |'); print('|---|' + '---|' * len(fam))
for law in REFS:
    cells = []
    for f, ps in fam.items():
        v = [S_of(p)['laws'].get(law, {}).get('es_bands', {}).get('mean') for p in ps]; v = [x for x in v if x is not None]
        cells.append(f'{sum(v) / len(v):.3f}' if v else '-')
    print(f'| {law} | ' + ' | '.join(cells) + ' |')

print('\n### Atom-field diagnostics (energy score, bands / relation)\n')
D = ['field_multires', 'field_multires_obs', 'field_fourier', 'field_multires_reassigned', 'field_multires_zgeom_detached', 'field_multires_zgeom_control', 'field_blind']
print('| protocol | ' + ' | '.join(D) + ' |'); print('|---|' + '---|' * len(D))
for p in ('capture_fold:0', 'region_fold:3'):
    S = S_of(p); print(f'| {p} | ' + ' | '.join(f"{es(S, d)} / {es(S, d, 'es_rel')}" for d in D) + ' |')

print('\n### Calibration of the neighbour field (band configurations; 32-member ensemble rank histogram; uniform share 0.0303)\n')
print('| protocol | mean rank fraction | share rank 0 (observation outside, far side) | share rank S (observation inside every member) | lower-half share |'); print('|---|---|---|---|---|')
for p in PROTS:
    c = S_of(p)['calibration'].get('field_neighbour__bands')
    if c: print(f"| {p} | {c['mean_rank_fraction']:.3f} | {c['share_rank0']:.4f} | {c['share_rankS']:.4f} | {c['lower_half_share']:.3f} |")
