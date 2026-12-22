#!/usr/bin/env python3
"""Reader for experiment 1 (registration v2/place_representation_experiment1_registration_20260930.md, table 'Registered tests'):
turns the per-run receipts of one or more experiment directories into the registered tables and applies the registered reading
rules. Numbers are read from the receipts; nothing is typed. Usage:
  report_experiment1.py --city biel=<dir> --city zurich=<dir> [--transfer zurich_from_biel=<dir> ...] [--downstream biel=<receipt.json>] --out <report.md>
"""
import argparse, json
from pathlib import Path
import numpy as np

RULES = {
    'arrangement sensitivity': 'share of scenes whose code moves beyond the inter-scene median under the content–geometry swap > 0.5 for the full model, at both cities; composition-only control reported beside it',
    'content sensitivity': 'same share under the content swap > 0.5',
    'invariance': 'max change under token-slot permutation < 1e-6',
    'observed vs typical': 'masked minus prior: position accuracy gap > 0 and log-depth error gap < 0 across all runs',
    'local retention': 'curves; the pattern-mixture-only code must lose a stated share; the full code must not fall below the eight-part features where the instrument receipt is given',
    'recurrence': 'relational-dictionary held-out R² minus the composition-only code\'s reconstruction of the same relational summary > 0 across all runs',
    'cross-city transfer': 'frozen full model on the target city: position gap and retention above the target-trained composition-only baseline across the shared folds',
    'cross-capture persistence': 'ratio with interval where >= 20 sequences support it; no invariance requirement',
    'negative controls': 'scrambled-training and reassignment variants: arrangement share, position gap and relation losses collapse toward the null band',
    'compression': 'retention at ranks 8 / 16 / 32 reported as curves',
}


def load(d):
    rows = [json.loads(p.read_text()) for p in sorted(Path(d, 'results').glob('*.json'))]
    return [r for r in rows if r.get('complete')]


def agg(vals):
    v = np.asarray([x for x in vals if x is not None], float)
    return dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()), n=int(len(v))) if len(v) else dict(mean=None, min=None, max=None, n=0)


def f(x, nd=3):
    return '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{nd}f}'


def rng(a, nd=3):
    return f'{f(a["mean"], nd)} [{f(a["min"], nd)}, {f(a["max"], nd)}] n={a["n"]}' if a['n'] else '—'


def variant_table(rows):
    out = {}
    for r in rows:
        if r.get('fold') is None: continue
        t = r['tests']; v = out.setdefault(r['variant'], {k: [] for k in ('arr_share', 'arr_ratio', 'con_share', 'con_ratio', 'inv', 'gap_pos', 'gap_dist', 'gap_logd', 'masked_pos', 'prior_pos', 'masked_logd', 'prior_logd', 'ret_band', 'ret_logd', 'ret_unknown', 'ret_rel', 'ret_det', 'rec_rel', 'rec_comp_rel', 'rec_comp512_rel', 'rec_lat', 'mix_band', 'mix_logd', 'res_band', 'res_logd', 'cc_ratio', 'cc_lo', 'cc_hi', 'cc_caps', 'c8_var', 'c8_logd', 'c16_var', 'c16_logd', 'c32_var', 'c32_logd', 'best_val', 'epochs', 'seconds', 'peak_gb', 'n_val', 'n_buf', 'rel_frozen', 'lat_frozen')})
        v['arr_share'].append(t['arrangement_sensitivity']['share_above_inter_median']); v['arr_ratio'].append(t['arrangement_sensitivity']['median_ratio']); v['con_share'].append(t['content_sensitivity']['share_above_inter_median']); v['con_ratio'].append(t['content_sensitivity']['median_ratio']); v['inv'].append(t['invariance']['max_abs_change'])
        o = t['observed_vs_typical']; v['gap_pos'].append(o['gap']['pos_acc']); v['gap_dist'].append(o['gap']['pos_dist']); v['gap_logd'].append(o['gap']['logd_mae']); v['masked_pos'].append(o['masked']['pos_acc']); v['prior_pos'].append(o['prior']['pos_acc']); v['masked_logd'].append(o['masked']['logd_mae']); v['prior_logd'].append(o['prior']['logd_mae'])
        lr = t['local_retention']; v['ret_band'].append(lr['band_shares']); v['ret_logd'].append(lr['logd_grid']); v['ret_unknown'].append(lr['unknown_grid']); v['ret_rel'].append(lr.get('relational_summary')); v['ret_det'].append(lr.get('determined_depth_order_share'))
        rc = t['recurrence']; v['rec_rel'].append(rc['relational']['held_out_r2']); v['rec_comp_rel'].append(rc['composition_only'].get('relational_r2')); v['rec_comp512_rel'].append(rc.get('composition_512', {}).get('relational_r2')); v['rec_lat'].append(rc.get('latent', {}).get('held_out_r2'))
        mo = rc.get('latent', {}).get('retention_mixture_only', {}); ro = rc.get('latent', {}).get('retention_residual_only', {}); v['mix_band'].append(mo.get('band_shares')); v['mix_logd'].append(mo.get('logd_grid')); v['res_band'].append(ro.get('band_shares')); v['res_logd'].append(ro.get('logd_grid'))
        v['rel_frozen'].append(rc.get('relational_frozen', {}).get('held_out_r2')); v['lat_frozen'].append(rc.get('latent_frozen', {}).get('held_out_r2'))
        cc = t.get('cross_capture_persistence', {}); v['cc_ratio'].append(cc.get('ratio')); v['cc_lo'].append((cc.get('ratio_ci95') or [None, None])[0]); v['cc_hi'].append((cc.get('ratio_ci95') or [None, None])[1]); v['cc_caps'].append(cc.get('captures', cc.get('captures_with_pairs')))
        for k in (8, 16, 32):
            c = t['compression'].get(str(k), {}); v[f'c{k}_var'].append(c.get('retained_variance')); v[f'c{k}_logd'].append(c.get('retention', {}).get('logd_grid'))
        v['best_val'].append(r['train']['best_val']); v['epochs'].append(r['train']['epochs_run']); v['seconds'].append(r['train']['seconds']); v['peak_gb'].append(r['train'].get('peak_memory_gb')); v['n_val'].append(r['n_val']); v['n_buf'].append(r.get('n_val_buffered'))
    return {var: {k: agg(vv) for k, vv in d.items()} for var, d in out.items()}


def holdout_table(rows):
    out = {}
    for r in rows:
        if r.get('fold') is not None or 'provider' not in r: continue
        t = r['tests']; out[r['provider']] = dict(n_train=r['n_train'], n_test=r['n_test'], arr_share=t['arrangement_sensitivity']['share_above_inter_median'], gap_pos=t['observed_vs_typical']['gap']['pos_acc'], gap_logd=t['observed_vs_typical']['gap']['logd_mae'], ret_band=t['local_retention']['band_shares'], ret_logd=t['local_retention']['logd_grid'], ret_rel=t['local_retention'].get('relational_summary'), seconds=r['seconds'])
    return out


def verdicts(city_tables, transfers=None):
    """Registered reading rules applied to the full model (and its controls) per city; returns {test: (verdict, evidence)}."""
    V = {}
    tr = {}
    for name, T in (transfers or {}).items():                            # '<target>_from_<source>': frozen full vs the target-trained composition-only baseline
        tgt = name.split('_from_')[0]; base = city_tables.get(tgt, {}).get('composition_only'); fz = T.get('full')
        if base is None or fz is None or not fz['gap_pos']['n']: tr[name] = dict(status='missing source or baseline'); continue
        tr[name] = dict(pos_gap_frozen=fz['gap_pos'], pos_gap_target_composition_only=base['gap_pos'], retention_band_frozen=fz['ret_band'], retention_band_target_composition_only=base['ret_band'], retention_relational_frozen=fz['ret_rel'], retention_relational_target_composition_only=base['ret_rel'],
                        above=bool(fz['gap_pos']['min'] > base['gap_pos']['max'] and fz['ret_band']['min'] > base['ret_band']['max']))
    if tr: V['cross-city transfer'] = ('met' if all(x.get('above') for x in tr.values()) else 'not met', tr)
    def allc(fn):
        return all(fn(t) for t in city_tables.values()) if city_tables else False
    full = {c: t.get('full') for c, t in city_tables.items()}
    if any(v is None for v in full.values()): return {'status': 'full model missing in some city'}
    V['arrangement sensitivity'] = ('met' if all(v['arr_share']['min'] > 0.5 for v in full.values()) else 'not met', {c: v['arr_share'] for c, v in full.items()})
    V['content sensitivity'] = ('met' if all(v['con_share']['min'] > 0.5 for v in full.values()) else 'not met', {c: v['con_share'] for c, v in full.items()})
    V['invariance'] = ('met' if all(v['inv']['max'] < 1e-6 for v in full.values()) else 'not met', {c: v['inv']['max'] for c, v in full.items()})
    V['observed vs typical'] = ('met' if all(v['gap_pos']['min'] > 0 and v['gap_logd']['max'] < 0 for v in full.values()) else 'not met', {c: dict(pos=v['gap_pos'], logd=v['gap_logd']) for c, v in full.items()})
    rec = {c: (v['rec_rel']['min'] - (v['rec_comp_rel']['max'] if v['rec_comp_rel']['n'] else np.nan)) for c, v in full.items()}
    V['recurrence'] = ('met' if all(np.isfinite(x) and x > 0 for x in rec.values()) else ('not met' if all(np.isfinite(x) for x in rec.values()) else 'not computable'), {c: dict(relational=v['rec_rel'], composition_only_relational=v['rec_comp_rel'], composition_512_relational=v['rec_comp512_rel']) for c, v in full.items()})
    cc = {c: v['cc_ratio'] for c, v in full.items()}
    V['cross-capture persistence'] = ('reported' if all(x['n'] for x in cc.values()) else 'unsupported (fewer than 20 sequences with pairs)', {c: dict(ratio=v['cc_ratio'], ci_lo=v['cc_lo'], ci_hi=v['cc_hi'], captures=v['cc_caps']) for c, v in full.items()})
    ctr = {}
    for c, t in city_tables.items():
        for var in ('composition_only', 'scrambled_train', 'relations_reassigned', 'attention_reassigned'):
            if var in t: ctr[f'{c}/{var}'] = dict(arr_share=t[var]['arr_share']['mean'], gap_pos=t[var]['gap_pos']['mean'], gap_logd=t[var]['gap_logd']['mean'], best_val=t[var]['best_val']['mean'])
    V['negative controls'] = ('reported', ctr)
    V['compression'] = ('reported', {c: {k: dict(var=v[f'c{k}_var']['mean'], logd=v[f'c{k}_logd']['mean']) for k in (8, 16, 32)} for c, v in full.items()})
    V['local retention'] = ('reported', {c: dict(full=dict(band=v['ret_band'], logd=v['ret_logd'], relational=v['ret_rel']), mixture_only=dict(band=v['mix_band'], logd=v['mix_logd']), residual_only=dict(band=v['res_band'], logd=v['res_logd'])) for c, v in full.items()})
    return V


def md(city_tables, holdouts, transfers, verdicts_, downstream):
    L = ['# Experiment 1 reader output', '']
    for city, T in city_tables.items():
        L += [f'## {city}: variants (mean [min, max] over runs)', '', '| variant | runs | arrangement share | arrangement ratio | content share | content ratio | invariance | position acc masked / prior (gap) | log-depth MAE masked / prior (gap) | retention band / logd / relational | recurrence relational / comp-only→rel / comp-512→rel | latent dict R² | mixture-only band / logd | cross-capture ratio | epochs | s/run | peak GB |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for var, v in T.items():
            L.append(f"| {var} | {v['arr_share']['n']} | {rng(v['arr_share'], 2)} | {f(v['arr_ratio']['mean'], 2)} | {rng(v['con_share'], 2)} | {f(v['con_ratio']['mean'], 2)} | {f(v['inv']['max'], 7) if v['inv']['n'] else '—'} | {f(v['masked_pos']['mean'])} / {f(v['prior_pos']['mean'])} ({rng(v['gap_pos'])}) | {f(v['masked_logd']['mean'])} / {f(v['prior_logd']['mean'])} ({rng(v['gap_logd'])}) | {f(v['ret_band']['mean'])} / {f(v['ret_logd']['mean'])} / {f(v['ret_rel']['mean'])} | {rng(v['rec_rel'])} / {f(v['rec_comp_rel']['mean'])} / {f(v['rec_comp512_rel']['mean'])} | {f(v['rec_lat']['mean'])} | {f(v['mix_band']['mean'])} / {f(v['mix_logd']['mean'])} | {f(v['cc_ratio']['mean'])} [{f(v['cc_lo']['mean'])}, {f(v['cc_hi']['mean'])}] caps {f(v['cc_caps']['mean'], 0)} | {f(v['epochs']['mean'], 1)} | {f(v['seconds']['mean'], 0)} | {f(v['peak_gb']['mean'], 1)} |")
        L.append('')
        if 'full' in T:
            v = T['full']; L += [f'compression (full): ' + '; '.join(f"rank {k}: variance {f(v[f'c{k}_var']['mean'])}, log-depth retention {f(v[f'c{k}_logd']['mean'])}" for k in (8, 16, 32)), '']
            L += [f"validation rows per fold (full): {f(v['n_val']['mean'], 0)} after excluding {f(v['n_buf']['mean'], 0)} with a same-sequence training neighbour within 15 m (Amendment 1)", '']
        if city in holdouts and holdouts[city]:
            L += [f'### {city}: provider hold-out (full model trained without the provider, tested on it)', '', '| provider | n train | n test | arrangement share | pos gap | log-depth gap | retention band / logd / relational |', '|---|---|---|---|---|---|---|']
            for p, h in holdouts[city].items(): L.append(f"| {p} | {h['n_train']} | {h['n_test']} | {f(h['arr_share'], 2)} | {f(h['gap_pos'])} | {f(h['gap_logd'])} | {f(h['ret_band'])} / {f(h['ret_logd'])} / {f(h['ret_rel'])} |")
            L.append('')
        if city in downstream: L += [f'eight-part instrument (downstream receipt) for {city}: {downstream[city]}', '']
    for name, T in transfers.items():
        L += [f'## transfer {name}: source-trained models applied unchanged (target folds)', '', '| variant | runs | arrangement share | pos gap | log-depth gap | retention band / logd / relational | frozen relational dict R² | frozen latent dict R² |', '|---|---|---|---|---|---|---|---|']
        for var, v in T.items(): L.append(f"| {var} | {v['arr_share']['n']} | {rng(v['arr_share'], 2)} | {rng(v['gap_pos'])} | {rng(v['gap_logd'])} | {f(v['ret_band']['mean'])} / {f(v['ret_logd']['mean'])} / {f(v['ret_rel']['mean'])} | {f(v['rel_frozen']['mean'])} | {f(v['lat_frozen']['mean'])} |")
        L.append('')
    L += ['## Registered reading rules applied', '', '| test | rule | verdict | evidence |', '|---|---|---|---|']
    for k, rule in RULES.items():
        if k in verdicts_: L.append(f'| {k} | {rule} | **{verdicts_[k][0]}** | `{json.dumps(verdicts_[k][1], default=lambda x: round(float(x), 4) if isinstance(x, (float, np.floating)) else str(x))[:600]}` |')
        else: L.append(f'| {k} | {rule} | not evaluated by this reader | |')
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--city', action='append', default=[]); ap.add_argument('--transfer', action='append', default=[]); ap.add_argument('--downstream', action='append', default=[]); ap.add_argument('--out', required=True); a = ap.parse_args()
    city_tables, holdouts, transfers, downstream = {}, {}, {}, {}
    for spec in a.city:
        name, d = spec.split('='); rows = load(d); city_tables[name] = variant_table(rows); holdouts[name] = holdout_table(rows)
    for spec in a.transfer:
        name, d = spec.split('='); transfers[name] = variant_table(load(d))
    for spec in a.downstream:
        name, p = spec.split('='); downstream[name] = json.dumps(json.loads(Path(p).read_text()))[:400]
    V = verdicts(city_tables, transfers); text = md(city_tables, holdouts, transfers, V, downstream)
    Path(a.out).write_text(text); Path(a.out).with_suffix('.json').write_text(json.dumps(dict(cities=city_tables, holdouts=holdouts, transfers=transfers, verdicts=V), indent=1, default=float)); print(text)


if __name__ == '__main__': main()
