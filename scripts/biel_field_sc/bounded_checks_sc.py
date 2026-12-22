#!/usr/bin/env python
"""Collect the bounded real-row engineering evidence of the generation into certify/bounded_checks.json and the cumulative GPU usage of
EVERY engineering generation into certify/gpu_usage.json. Engineering GPU time has NO numeric limit since the user's amendment of
2026-10-20 15:07 (gpu_usage_authorization_20261020.json): usage is recorded, never gated. Read-only over the generation folder (it opens artefacts, verifies them and summarises). Everything here is
ENGINEERING EVIDENCE from fits capped at two epochs (timing and code-path certification), never a scientific result.
Usage: bounded_checks_sc.py --gen <engineering generation>"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
import numpy as np
from biel_field_sc import release as RL, common as CM


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', required=True); a = ap.parse_args(); G = Path(a.gen)
    cfg = json.load(open(CM.REPO / 'config/biel_field_sc_recipe_20261020.json')); ident = json.load(open(G / 'inputs' / 'identity.json')); r3id = json.load(open(CM.R3_OUT / 'inputs' / 'identity.json'))
    out = dict(label='ENGINEERING EVIDENCE: bounded fits capped at 2 epochs (timing and code paths); no number here is a scientific result', checks={}, written=None)
    out['checks']['table_identity_equals_r3'] = ident['table'] == r3id['table']; out['checks']['sidecar'] = ident.get('sidecar_check')
    out['checks']['campaign_fold_rows_equal_r3'] = all(all(ident['protocols'][p][f'{k}_rows_sha256'] == r3id['protocols'][p][f'{k}_rows_sha256'] for k in ('fit', 'stop', 'scored')) for p in ident['protocols'] if p.startswith('campaign_fold:'))
    out['checks']['r3_baseline_digests'] = ident['r3_baseline']['files'] == cfg['inputs']['baseline']['sha256']
    out['orientation_availability'] = ident['view_sidecar']['availability']
    ov = {}
    for p in cfg['protocol']['all']:
        try: j = json.load(open(G / 'runs' / p.replace(':', '_') / 'overlap' / 'overlap.json'))
        except FileNotFoundError: continue
        r = j['radii']['50.0']; ov[p] = dict(captures=j['captures'], campaigns=j['campaigns'], single_campaign_share=r['share_captures_single_campaign'], components=r['components_any'], largest_component_capture_share=r['largest_component_any']['captures_share'],
                                           isolated_campaigns=r['isolated_campaigns'], isolated_by_provider=r['isolated_campaigns_by_provider'], seconds=j['seconds'])
    out['overlap_50m'] = ov; fits = {}
    for f in sorted(G.glob('runs/*/fits/*/status.json')):
        st = json.load(open(f)); fr = json.load(open(f.parent / 'fit_record.json')) if (f.parent / 'fit_record.json').exists() else {}
        rec = dict(status=st['status'], epochs_run=st['epochs_run'], epochs_cap=st.get('epochs_cap'), bounded=st.get('bounded'), best_epoch=st['best_epoch'], stopped_by=st['stopped_by'], best_stop=st['best_stop'], seconds=st['seconds'], model_sha_ok=CM.sha_file(f.parent / 'field_model.pt') == st['field_model_sha256'],
                   residual_diagnostics_seconds=st.get('residual_diagnostics_seconds'),
                   device=fr.get('device'), gpu_peak_gb=fr.get('gpu_peak_allocated_gb'), parameters=fr.get('parameters'), prior=(fr.get('prior') or {}).get('lambda_campaign'), kappa_h=(((fr.get('prior') or {}).get('at_best') or {}).get('measurement') or {}).get('h'),
                   kappa_h_path=[p['measurement']['h'] for p in (fr.get('prior') or {}).get('path', [])],
                   capture_equivalents=fr.get('fit_capture_equivalents'), balancing_by_provider=(fr.get('balancing') or {}).get('by_provider'))
        if (f.parent / 'residuals.npz').exists():
            R = dict(np.load(f.parent / 'residuals.npz', allow_pickle=False)); prov = R['provider']
            rec['residuals'] = {str(p): dict(campaigns=int((prov == p).sum()), shrinkage_proxy_best_median=float(np.nanmedian(R['shrinkage'][prov == p])), shrinkage_proxy_average_median=float(np.nanmedian(R['shrinkage_mean'][prov == p])),
                                             proxy_status_counts=np.bincount(R['status'][prov == p], minlength=3).tolist(), sd_rms='withheld' if np.all(np.isnan(R['sd_rms'])) else 'REPORTED') for p in np.unique(prov)}
            rec['residuals_sha_ok'] = CM.sha_file(f.parent / 'residuals.npz') == st['residuals_npz_sha256']
        fits[f'{f.parent.parent.parent.name}/{f.parent.name}'] = rec
    out['fits'] = fits; evs = {}
    for p in cfg['protocol']['all']:
        if not (G / 'runs' / p.replace(':', '_') / 'evaluation' / 'complete.json').exists(): continue
        okb, infob, c = RL.authenticate_evaluation(G, p, production=False); okp, infop, _ = RL.authenticate_evaluation(G, p, production=True); S = json.load(open(G / 'runs' / p.replace(':', '_') / 'evaluation' / 'scores.json'))
        evs[p] = dict(authenticated_bounded=bool(okb), bounded_info=infob if isinstance(infob, str) else None, authenticated_production=bool(okp), production_refusal=infop if isinstance(infop, str) else None,
                      bounded=S.get('bounded'), bounded_reasons=S.get('bounded_reasons'), rows=S['rows'], rows_of=S['rows_of'], laws=sorted(S['laws']), finite=all(np.isfinite(v['es_bands']['mean']) for v in S['laws'].values() if 'es_bands' in v),
                      es_bands_means={k: round(v['es_bands']['mean'], 4) for k, v in S['laws'].items() if 'es_bands' in v}, paired_bands={k: round(v['mean'], 4) for k, v in S['paired'].items() if k.endswith('__bands')},
                      area_radii=sorted(S['area'], key=float), description_laws=sorted(k for k in S['description'] if '__' not in k and k != 'blind_reference'), residuals=S.get('residuals'))
    out['evaluations'] = evs
    ex = {}
    for e in sorted((G / 'export').glob('*/manifest.json')) if (G / 'export').exists() else []:
        from biel_field_sc import query as QY
        q = QY.SCQuery(e.parent); exj = json.load(open(e.parent / 'examples.json')) if (e.parent / 'examples.json').exists() else {}
        ex[e.parent.name] = dict(opened=True, files=len(q.man['files']), nodes={str(r): dict(nodes=int(len(n['centres'])), withheld=int(n['withheld'].sum()), prior_sensitive=int(n['prior_sensitive'].sum())) for r, n in q.nodes.items()},
                                 campaigns=int(len(q.camp)), examples=dict(places=len(exj.get('places', [])), campaigns=len(exj.get('campaigns', [])), words=len(exj.get('words', [])), photos=len(exj.get('photos', [])), manifest_matches=exj.get('manifest_sha256') == CM.sha_file(e)))
    out['exports'] = ex
    out['verify_bounded_mode'] = {l: dict(ok=v['ok'], present=[f"{i['stage']} {' '.join(i['args'])}" for i in v['required'] if i['ok']], missing=v['missing_required']) for l, v in ((l, RL.verify(cfg, G, l, production=False)) for l in cfg['plan']['lanes'])}
    auth = CM.REPO / 'v2_data/biel_shared_campaign_engineering_20261020/gpu_usage_authorization_20261020.json'
    ledgers = [CM.REPO / 'v2_data/biel_field_shared_campaign_20261020/certify/gpu_usage.jsonl', G / 'certify' / 'gpu_usage.jsonl']   # iteration 1 (read only) and this generation
    by_gen = {}; every = []
    for lp in ledgers:
        if not lp.exists(): continue
        rows = [json.loads(l) for l in lp.read_text().splitlines() if l.strip()]; every += rows
        by_gen[str(lp)] = dict(jobs=len(rows), gpu_minutes=round(sum(x['seconds'] for x in rows) / 60, 2), sha256=CM.sha_file(lp))
    tot = sum(x['seconds'] for x in every) / 60
    gpu = dict(limit_minutes=None, policy=dict(path=str(auth), sha256=CM.sha_file(auth) if auth.exists() else None, rule='no numeric engineering GPU-time limit (user 2026-10-20 15:07); usage recorded across generations, never gated'),
               cumulative_jobs=len(every), cumulative_gpu_minutes=round(tot, 2), by_generation=by_gen, by_card={c: round(sum(x['seconds'] for x in every if x['card'] == c) / 60, 2) for c in sorted({x['card'] for x in every})},
               note='wall time of every engineering job that owned a card (table loading included), recorded by scripts/biel_field_sc/_bounded_gpu.sh; superseded code states included')
    CM.save_json(G / 'certify' / 'gpu_usage.json', gpu); out['gpu'] = gpu
    # engineering cohorts must authenticate as bounded artefacts AND be refused in production (their fits run under an engineering epoch cap)
    out['ok'] = bool(out['checks']['table_identity_equals_r3'] and out['checks']['campaign_fold_rows_equal_r3'] and out['checks']['r3_baseline_digests'] and all(v['model_sha_ok'] for v in fits.values()) and all(v['bounded'] for v in fits.values())
                     and all(v['authenticated_bounded'] and not v['authenticated_production'] and v['bounded'] and v['finite'] and v['rows'] == v['rows_of'] for v in evs.values()))
    out['written'] = CM.now(); CM.save_json(G / 'certify' / 'bounded_checks.json', out)
    print(json.dumps(dict(ok=out['ok'], gpu=gpu, evaluations={k: dict(rows=v['rows'], bounded_mode=v['authenticated_bounded'], production=v['production_refusal']) for k, v in evs.items()}), indent=1)); sys.exit(0 if out['ok'] else 1)


if __name__ == '__main__':
    main()
