#!/usr/bin/env python3
"""Reader for experiment 2 (registration §3): compiles the receipts of one run directory (main + hold-outs) into the registered
tables and applies the reading rules from the receipts; nothing is typed. Usage: report_experiment2.py --run <exp2 dir> --out <md>"""
import argparse, json
from pathlib import Path
import numpy as np


def f(x, nd=3):
    return '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{nd}f}'


def ci(d, nd=3):
    return f"{f(d['estimate'], nd)} [{f(d['ci95'][0], nd)}, {f(d['ci95'][1], nd)}]" if isinstance(d, dict) and 'estimate' in d else f(d, nd)


def load_run(rdir):
    rdir = Path(rdir); out = dict(baselines=json.loads((rdir / 'baselines.json').read_text()) if (rdir / 'baselines.json').exists() else None, conditions={}, refit={}, paired=None, paired_refit=None, dicts=None, audit=None)
    for p in sorted(rdir.glob('*.json')):
        if p.name in ('baselines.json', 'paired_differences.json', 'paired_differences_refit.json', 'dictionaries.json', 'partition_audit.json', 'summary.json', 'code_note.json'): continue
        r = json.loads(p.read_text())
        if p.name.endswith('_refit.json'): out['refit'][r['condition']] = r
        elif 'condition' in r: out['conditions'][r['condition']] = r
    for k, name in (('paired', 'paired_differences.json'), ('paired_refit', 'paired_differences_refit.json'), ('dicts', 'dictionaries.json'), ('audit', 'partition_audit.json')):
        if (rdir / name).exists(): out[k] = json.loads((rdir / name).read_text())
    return out


def condition_table(run):
    L = ['| condition | withheld position acc | depth deviation R² heads | depth deviation R² image code | scale-free R² code | ordering heads | MAE metric heads | relation probes (depth / occlusion / touch bal. acc) | arrangement / content / geometry replacement (over inter-scene median) | within-sequence ratio | epochs | best inner-val |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, r in run['conditions'].items():
        d = r['depth']; rel = r['relations']; pe = r['perturbation']; ps = r['persistence']
        rels = ' / '.join(f(rel[k]['balanced_accuracy']) if rel[k].get('supported') else 'unsup.' for k in ('depth', 'occlusion', 'touch')); pers = f(ps.get('ratio')) if ps.get('supported') else 'unsupported'
        L.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s / %s / %s | %s | %s | %s |' % (name, f(r['withheld_heads']['pos_acc']), ci(d['heads']['deviation_r2']), ci(d['image_code']['deviation_r2']), ci(d['image_code']['scalefree_r2']), ci(d['heads']['ordering']), ci(d['heads']['mae_metric']), rels, f(pe['arrangement_reassignment'], 2), f(pe['content_replacement'], 2), f(pe['geometry_replacement'], 2), pers, r['train'].get('epochs_run'), f(r['train'].get('best_val'))))
    return L


def baseline_lines(b):
    L = []
    if not b: return L
    cert = b['dictionary_certification']; cert_s = ', '.join('%s %s' % (k, f(v['heldout_r2'])) for k, v in cert.items() if k != 'pass')
    L.append('invariance (32 test scenes): renumbering identical %s, row reorder identical %s; dictionary certification pass %s (%s)' % (b['invariance']['renumbering_identical'], b['invariance']['row_reorder_identical'], cert['pass'], cert_s))
    db = b['depth_baselines']; L.append('depth baselines: ' + '; '.join('%s: deviation R² %s, scale-free %s, ordering %s, MAE metric %s' % (k, ci(v['deviation_r2']), ci(v['scalefree_r2']), f(v['ordering']), f(v['mae_metric'])) for k, v in db.items()))
    rf = b['relations_features']; parts = []
    for fn, d in rf.items():
        items = []
        for r, v in d.items():
            items.append('%s %s (majority %s, n %d)' % (r, f(v['balanced_accuracy']), f(v['majority_accuracy']), v['n_test']) if v.get('supported') else '%s unsupported' % r)
        parts.append('%s: %s' % (fn, ', '.join(items)))
    L.append('relation probes from features: ' + '; '.join(parts))
    pa = b.get('positional_audit')
    if pa: L.append('positional audit (cell index from the visual features, chance 0.016): ' + ', '.join('%s %s' % (k, f(v['accuracy'])) for k, v in pa.items() if isinstance(v, dict) and 'accuracy' in v))
    return L


def verdicts(run):
    V = {}; c = run['conditions']; p = run['paired'] or {}; b = run['baselines'] or {}
    full = c.get('full'); prior = c.get('content_nuisance')
    if full and prior and 'content_nuisance' in p:
        d = p['content_nuisance']
        V['Q1 observed arrangement beyond the trained prior (depth, heads; exposure-confounded, see refit)'] = ('favourable' if d['mae_metric_heads_full_minus']['ci95'][1] < 0 else ('unfavourable' if d['mae_metric_heads_full_minus']['ci95'][0] > 0 else 'inconclusive'), dict(mae_full_minus_prior=d['mae_metric_heads_full_minus'], depth_r2_heads_full_minus_prior=d['depth_deviation_r2_heads_full_minus']))
        V['Q1 image-code depth deviation, full minus prior (exposure-neutral)'] = ('favourable' if d['depth_deviation_r2_code_full_minus']['ci95'][0] > 0 else ('unfavourable' if d['depth_deviation_r2_code_full_minus']['ci95'][1] < 0 else 'inconclusive'), d['depth_deviation_r2_code_full_minus'])
        V['Q4 arrangement reassignment, full minus prior'] = ('above' if d['arrangement_reassignment_full_minus']['ci95'][0] > 0 else 'not above', d['arrangement_reassignment_full_minus'])
        V['Q4 content replacement, full minus prior'] = ('above' if d['content_replacement_full_minus']['ci95'][0] > 0 else 'not above', d['content_replacement_full_minus'])
        V['Q4 geometry replacement, full minus prior'] = ('above' if d['geometry_replacement_full_minus']['ci95'][0] > 0 else 'not above', d['geometry_replacement_full_minus'])
        for rel in ('depth', 'occlusion', 'touch'):
            k = f'relation_{rel}_correct_full_minus'
            if k in d: V[f'Q3 withheld {rel} relation, full latents minus prior latents (per-image correctness)'] = ('above' if d[k]['ci95'][0] > 0 else 'not above', d[k])
    for key in ('full_minus_features_content_relation_depth', 'full_minus_features_geometry_relation_depth', 'full_minus_features_content_relation_occlusion', 'full_minus_features_geometry_relation_occlusion', 'full_minus_features_content_relation_touch', 'full_minus_features_geometry_relation_touch'):
        if key in p: V[f'Q3 {key.replace("_", " ")}'] = ('above' if p[key]['ci95'][0] > 0 else 'not above', p[key])
    if 'untrained' in p: V['untrained encoder, arrangement reassignment full minus untrained'] = ('above' if p['untrained']['arrangement_reassignment_full_minus']['ci95'][0] > 0 else 'not above', p['untrained']['arrangement_reassignment_full_minus'])
    for cname, label in (('geometry_only', 'Q1 arrangement margin: full minus geometry-only (matched-exposure heads; the bound of the arrangement claim)'), ('scrambled_train', 'Q1 arrangement margin: full minus content-scrambled training (matched-exposure heads)')):
        if run['paired_refit'] and cname in run['paired_refit']:
            d = run['paired_refit'][cname]['depth_deviation_r2_heads_full_minus']; V[label] = ('favourable' if d['ci95'][0] > 0 else 'not favourable', d)
    if run['paired_refit'] and 'content_nuisance' in run['paired_refit']:
        d = run['paired_refit']['content_nuisance']; V['Q1 matched-exposure heads: depth deviation R², full minus prior'] = ('favourable' if d['depth_deviation_r2_heads_full_minus']['ci95'][0] > 0 else ('unfavourable' if d['depth_deviation_r2_heads_full_minus']['ci95'][1] < 0 else 'inconclusive'), d['depth_deviation_r2_heads_full_minus'])
    if full: V['Q7 independent-capture persistence'] = ('unsupported (within-sequence smoothness reported instead)', full['persistence'].get('independent_capture_correspondence', 'unsupported'))
    return V


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True); a = ap.parse_args(); root = Path(a.run)
    L = [f'# Experiment 2 reader output ({root.name})', '']
    for rdir in [root / 'main'] + sorted(root.glob('holdout_*')):
        if not (rdir / 'baselines.json').exists(): continue
        run = load_run(rdir); L += [f'## {rdir.name}', '']
        if run['audit']:
            a_ = run['audit']; tv = a_['test_vs_fit']
            L += ['partition: test %d rows scored (%d buffered), blocks %s; test vs fit: shared identities %d, shared pixel hashes %s, sequences on both sides %d, frames within 15 m %s' % (a_['test_rows_scored'], a_['test_buffered_rows'], a_['blocks'], tv['shared_global_index'], tv.get('shared_pixel_sha256'), tv['sequences_on_both_sides'], tv.get('frames_within_15m_of_other_side', 0)), '']
        L += baseline_lines(run['baselines']) + [''] + condition_table(run) + ['']
        if run['refit']:
            L += ['matched-exposure head refit (frozen encoders, heads on every inner-train cell):', '', '| condition | withheld position acc | depth deviation R² heads | ordering | MAE metric |', '|---|---|---|---|---|']
            for name, r in run['refit'].items(): L.append('| %s | %s | %s | %s | %s |' % (name, f(r['pos_acc']), ci(r['depth']['deviation_r2']), ci(r['depth']['ordering']), ci(r['depth']['mae_metric'])))
            L.append('')
        if run['dicts']:
            d = run['dicts']; parts = []
            for k in ('pca', 'sparse'):
                if k in d: parts.append('%s: ' % k + ', '.join('K=%s R² %s (mixture-only depth R² %s, residual-only %s)' % (K, f(v['heldout_r2']), f(v.get('depth_deviation_r2_mixture_only')), f(v.get('depth_deviation_r2_residual_only'))) for K, v in d[k].items()))
            L += ['dictionaries on the full code (penalty chosen on inner validation): ' + '; '.join(parts), '']
            if 'pair_latent_stability' in d: L += ['pair-latent pattern stability across training halves (matched cosine vs null): ' + ', '.join('%s %s vs null %s (max %s)' % (k, f(v['matched_cosine']), f(v['null_mean']), f(v['null_max'])) for k, v in d['pair_latent_stability'].items()), '']
            if 'descriptor_compression' in d: L += ['descriptor compression (experiment-1 relational summary, a property of the descriptor): ' + ', '.join('K=%s R² %s' % (K, f(v['heldout_r2'])) for K, v in d['descriptor_compression']['pca'].items()), '']
        V = verdicts(run); L += ['| reading rule | verdict | evidence |', '|---|---|---|']
        for k, (v, e) in V.items(): L.append('| %s | **%s** | `%s` |' % (k, v, json.dumps(e, default=float)[:400]))
        L.append('')
    Path(a.out).write_text('\n'.join(L)); print('\n'.join(L))


if __name__ == '__main__': main()
