#!/usr/bin/env python
"""Campaign 2 final tables (2026-10-19), read from the artefacts (never typed). Complements campaign2_report_tables.py (kept as bound by
the interim receipt) with what the campaign added after 10-18 03:38: the two production-scale guarded fits (aligned, joint_regularized), their
evaluation on the frozen validation rows beside campaign 1's production fits, their code caches, and the held-in read-outs of all four
production caches. Prints markdown. Usage: python scripts/biel_field/campaign2_final_tables.py [--out <campaign root>] [--campaign1 <root>]"""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument('--out', default='/home/jubooz/landscape_signatures/v2_data/biel_field_campaign2_20261016')
ap.add_argument('--campaign1', default='/home/jubooz/landscape_signatures/v2_data/biel_field_campaign_20261015'); a = ap.parse_args(); O, C1 = Path(a.out), Path(a.campaign1)
j = lambda p: json.load(open(p))
def ci(x, d=3): return '-' if not x else f"{x['mean']:.{d}f} [{x['lo']:.{d}f}, {x['hi']:.{d}f}]"
def m(x, d=4): return '-' if x is None else f"{(x['mean'] if isinstance(x, dict) else x):.{d}f}"
def pdiff(S, k): v = S['paired_differences'].get(k); return f"{v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]" if v else 'n/a'
def rep(run): r = j(O / 'readout' / run / 'evaluation/reproduce.json'); return 'pass' if all(all(v.values()) for v in r['agreement'].values()) else 'FAIL'
def caps(run):
    out = []
    for h in sorted((O / 'readout' / run / 'heads').glob('*/status.json')):
        s = j(h); out.append(f"{h.parent.name} {s['best_epoch']}/{s['epochs_run']} {s['stopped_by']}")
    return '; '.join(out)

print('### Production-scale guarded fits (campaign 2)\n')
print('| run | variant | epochs run / cap | best epoch | stopped by | hours | best validation (own objective; not comparable across variants) |'); print('|---|---|---|---|---|---|---|')
for r, v in (('prod_aligned', 'aligned'), ('prod_joint_regularized', 'joint_regularized')):
    s = j(O / 'fits' / r / 'status.json'); print(f"| `{r}` | {v} | {s['epochs_run']} / 44 | {s['best_epoch']} | {s['stopped_by']} | {s['seconds'] / 3600:.1f} | {s['best_val']:.4f} |")

print('\n### Production fits evaluated on the frozen validation rows (41,421 rows in 500 m blocks held out of fitting; 95 % block intervals)\n')
print('| fit | campaign | image ES, conditional | image ES, unconditional | gain over unconditional (image) | image ES, nearest 16 captures (teacher) | gain over nearest teacher (image) | gain over unconditional (cell) | retention r2 | scene aligned cosine | presence AP | depth-order accuracy | occlusion accuracy | touch accuracy | language (scene) |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for root, camp, runs in ((C1, '1', ('prod_geo_detached', 'prod_frozen_v3_heads')), (O, '2', ('prod_aligned', 'prod_joint_regularized'))):
    for r in runs:
        S = j(root / 'evaluation' / r / 'scores.json'); g = S.get('geography_energy_score', {})
        def get(*ks):   # an entry the evaluation did not produce for this fit is shown as '-'
            x = S
            for k in ks:
                if not isinstance(x, dict) or k not in x: return None
                x = x[k]
            return x
        print(f"| `{r}` | {camp} | {ci(g.get('image_conditional'))} | {ci(g.get('image_unconditional'))} | {m(g.get('image_gain_conditional_vs_unconditional'))} | {ci(g.get('image_nearest_captures_teacher'))} | {m(g.get('image_gain_conditional_vs_nearest_captures_teacher'))} | "
              f"{m(g.get('cell_gain_conditional_vs_unconditional'))} | {m(get('retention', 'scene3_linear_r2'))} | {m(get('scene_content', 'aligned_cosine'))} | {m(get('scene_content', 'presence_ap'))} | "
              f"{m(get('relations', 'scene_depth_order', 'accuracy'))} | {m(get('relations', 'scene_occlusion', 'accuracy'))} | {m(get('relations', 'scene_touch', 'accuracy'))} | {m(get('language', 'scene'))} |")
print('\nGain = comparator minus conditional energy score, as the evaluation records it: positive = the conditional (location-conditioned) law is better.')

print('\n### Code caches\n')
print('| cache | rows (train / val) | size GB | code norm mean | variation relative to offset | effective rank (participation ratio) | amplification |'); print('|---|---|---|---|---|---|---|')
for c in ('prod_geo_detached', 'prod_frozen_v3_heads', 'prod_aligned', 'prod_joint_regularized'):
    mf = j(O / 'cache' / c / 'manifest.json'); d = j(O / 'cache' / c / 'diagnostics.json'); size = sum(p.stat().st_size for p in (O / 'cache' / c / 'chunks').glob('*.npz')) / 2 ** 30
    er = d.get('effective_rank', {}).get('participation_ratio') if isinstance(d.get('effective_rank'), dict) else None
    print(f"| `{c}` | {mf['rows']['train']:,} / {mf['rows']['val']:,} | {size:.2f} | {m(d.get('code_norm_mean'), 3)} | {m(d.get('variation_relative_to_offset'), 4)} | {m(er, 1)} | {m(d.get('amplification'), 3)} |")

print('\n### Held-in read-outs of all four production caches (image energy score, lower is better; 95 % intervals over captures)\n')
print('| cache | code support | rows fit / stop / scored | conditional decoded K = 8 | single Gaussian decoded | unconditional decoded | incumbent ambient K = 8 | nearest 16 captures (teacher) | cond - uncond | cond - nearest | reproduce |')
print('|---|---|---|---|---|---|---|---|---|---|---|')
for c in ('prod_geo_detached', 'prod_frozen_v3_heads', 'prod_aligned', 'prod_joint_regularized'):
    run = f'{c}__readout_only'; S = j(O / 'readout' / run / 'evaluation/scores.json'); H = S['heads']; z = S['protocol']['sizes']
    print(f"| `{c}` | {S.get('code_support', '-')} | {z['fit']:,} / {z['stop']:,} / {S['scored_rows']:,} | {ci(H['decoded_k8']['es_image'])} | {ci(H['single_decoded']['es_image'])} | {ci(H['unconditional_k8_decoded']['es_image'])} | "
          f"{ci(H['incumbent_k8_ambient']['es_image'])} | {ci(S['references']['nearest_captures_teacher']['es_image'])} | {pdiff(S, 'decoded_k8_minus_unconditional_k8_decoded__es_image')} | {pdiff(S, 'decoded_k8_minus_nearest_teacher__es_image')} | {rep(run)} |")
print('\nCaps (best epoch / epochs run / stop reason per head):\n')
for c in ('prod_aligned', 'prod_joint_regularized'): print(f'- `{c}__readout_only`: {caps(c + "__readout_only")}')
