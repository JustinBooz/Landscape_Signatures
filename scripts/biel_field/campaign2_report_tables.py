#!/usr/bin/env python
"""Campaign 2 report tables, read from the artifacts (never typed): per-run head scores, paired differences, calibration, caps; fold-adapter
fit and cache diagnostics. Prints markdown. Usage: python scripts/biel_field/campaign2_report_tables.py [--out <campaign root>]"""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/home/jubooz/landscape_signatures/v2_data/biel_field_campaign2_20261016'); a = ap.parse_args(); O = Path(a.out)
j = lambda p: json.load(open(p))
def ci(x, d=3): return f"{x['mean']:.{d}f} [{x['lo']:.{d}f}, {x['hi']:.{d}f}]"
def pdiff(S, k): v = S['paired_differences'].get(k); return f"{v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" if v else 'n/a'
def rep(run): r = j(O / 'readout' / run / 'evaluation/reproduce.json'); return 'pass' if all(all(v.values()) for v in r['agreement'].values()) else 'FAIL'
def caps(run):
    out = []
    for h in sorted((O / 'readout' / run / 'heads').glob('*/status.json')):
        s = j(h); out.append(f"{h.parent.name} {s['best_epoch']}/{s['epochs_run']} {'cap' if s.get('stopped_by') == 'cap' else s.get('stopped_by', '?')}")
    return '; '.join(out)
PROT = [('readout_only', 'held-in rows (same captures as the fit)'), ('capture_fold_0', 'held-out captures inside seen territory'), ('territory_fold_0', 'held-out scattered 2 km patches'), ('region_fold_3', 'held-out NE quadrant')]
print('### Core grid: both production caches x four protocols (image energy score, lower is better; 95 % intervals over captures)\n')
print('| protocol (held out) | cache | rows fit / stop / scored | conditional decoded K = 8 | single Gaussian decoded | unconditional decoded | incumbent ambient K = 8 | nearest 16 captures (teacher) | cond − uncond | cond − nearest | cond rank-0 / mean rank fraction | reproduce |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|')
for p, lab in PROT:
    for c, cl in (('prod_geo_detached', 'detached'), ('prod_frozen_v3_heads', 'control')):
        run = f'{c}__{p}'; S = j(O / 'readout' / run / 'evaluation/scores.json'); H = S['heads']; z = S['protocol']['sizes']; d = H['decoded_k8']
        print(f"| {lab} | {cl} ({S['code_support']}) | {z['fit']:,} / {z['stop']:,} / {S['scored_rows']:,} | {ci(d['es_image'])} | {ci(H['single_decoded']['es_image'])} | {ci(H['unconditional_k8_decoded']['es_image'])} | {ci(H['incumbent_k8_ambient']['es_image'])} | {ci(S['references']['nearest_captures_teacher']['es_image'])} | {pdiff(S, 'decoded_k8_minus_unconditional_k8_decoded__es_image')} | {pdiff(S, 'decoded_k8_minus_nearest_teacher__es_image')} | {d['calibration']['share_rank0']:.3f} / {d['calibration']['mean_rank_fraction']:.2f} | {rep(run)} |")
print('\nCaps (best epoch / epochs run / stop reason per head):\n')
for p, lab in PROT:
    for c in ('prod_geo_detached', 'prod_frozen_v3_heads'): run = f'{c}__{p}'; print(f'- `{run}`: {caps(run)}')
print('\n### Unseen adapters: region fold 3 read-outs of adapters fitted and stopped without the quadrant, against the production adapters\n')
print('| adapter | code support | conditional decoded K = 8 | unconditional decoded | cond − uncond | cond − nearest teacher | cond rank-0 / mean rank fraction | reproduce |')
print('|---|---|---|---|---|---|---|---|')
for run, lab in (('dev_geo_detached_r3__region_fold_3', 'unseen geo_detached (cap 40, best 33)'), ('dev_frozen_v3_heads_r3__region_fold_3', 'unseen control frozen v3 + heads (cap 20, best 18)'), ('dev_aligned_r3__region_fold_3', 'unseen aligned (cap 40, best 33)'), ('dev_joint_regularized_r3__region_fold_3', 'unseen joint_regularized (cap 40, best 39)'), ('prod_geo_detached__region_fold_3', 'production geo_detached (saw the quadrant)'), ('prod_frozen_v3_heads__region_fold_3', 'production control (saw the quadrant)')):
    S = j(O / 'readout' / run / 'evaluation/scores.json'); H = S['heads']; d = H['decoded_k8']
    print(f"| {lab} | {S['code_support']} | {ci(d['es_image'])} | {ci(H['unconditional_k8_decoded']['es_image'])} | {pdiff(S, 'decoded_k8_minus_unconditional_k8_decoded__es_image')} | {pdiff(S, 'decoded_k8_minus_nearest_teacher__es_image')} | {d['calibration']['share_rank0']:.3f} / {d['calibration']['mean_rank_fraction']:.2f} | {rep(run)} |")
print('\nCaps:\n'); [print(f'- `{r}`: {caps(r)}') for r in ('dev_geo_detached_r3__region_fold_3', 'dev_frozen_v3_heads_r3__region_fold_3', 'dev_aligned_r3__region_fold_3', 'dev_joint_regularized_r3__region_fold_3')]
print('\n### Sensitivities (held-in rows, both caches; cap 60 epochs per head)\n')
print('| variant | detached: image score | control: image score | detached: bands score | control: bands score | detached best/run | control best/run |')
print('|---|---|---|---|---|---|---|')
D = j(O / 'readout/prod_geo_detached__readout_only__sensitivities/evaluation/scores.json'); C = j(O / 'readout/prod_frozen_v3_heads__readout_only__sensitivities/evaluation/scores.json')
Dc = j(O / 'readout/prod_geo_detached__readout_only/evaluation/scores.json'); Cc = j(O / 'readout/prod_frozen_v3_heads__readout_only/evaluation/scores.json')
for n in ('decoded_k8', 'unconditional_k8_decoded'): print(f"| core {n} | {ci(Dc['heads'][n]['es_image'])} | {ci(Cc['heads'][n]['es_image'])} | {Dc['heads'][n]['es_bands']['mean']:.3f} | {Cc['heads'][n]['es_bands']['mean']:.3f} | core run | core run |")
for n in D['heads']:
    sd = j(O / f'readout/prod_geo_detached__readout_only__sensitivities/heads/{n}/status.json'); sc = j(O / f'readout/prod_frozen_v3_heads__readout_only__sensitivities/heads/{n}/status.json')
    print(f"| {n} | {ci(D['heads'][n]['es_image'])} | {ci(C['heads'][n]['es_image'])} | {D['heads'][n]['es_bands']['mean']:.3f} | {C['heads'][n]['es_bands']['mean']:.3f} | {sd['best_epoch']}/{sd['epochs_run']} {sd['stopped_by']} | {sc['best_epoch']}/{sc['epochs_run']} {sc['stopped_by']} |")
print(f"\nReproduce: detached {rep('prod_geo_detached__readout_only__sensitivities')}, control {rep('prod_frozen_v3_heads__readout_only__sensitivities')}.")
print('\n### Fold adapters (region fold 3 excluded from fitting and stopping; independent capture-grouped stop slice 10 %): fit and cache diagnostics\n')
print('| adapter | cap | best epoch | hours | stop | code support | z std (cache) | effective rank PR / entropy | decoder amplification | content retrieval agreement | pooled captures (diversity) |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for r in ('dev_geo_detached_r3', 'dev_frozen_v3_heads_r3', 'dev_aligned_r3', 'dev_joint_regularized_r3'):
    s = j(O / f'fits/{r}/status.json'); cv = j(O / f'fits/{r}/curves.json'); td = cv[-1]['train_diag']; d = j(O / f'cache/{r}/diagnostics.json')
    print(f"| {r} | {s['epochs_run']} | {s['best_epoch']} | {s['seconds']/3600:.1f} | {s['stopped_by']} | {d['code_support']} | {d['per_dim_std']['mean']:.3f} | {d['effective_rank']['participation_ratio']:.1f} / {d['effective_rank']['entropy']:.1f} | {d['decoder_sensitivity']['random']['amplification_mean']:.3f} | {d['retention_retrieval']['content_agreement']:.3f} | {td.get('diversity_pool_captures', 0):.0f} |")
