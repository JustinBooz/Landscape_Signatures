#!/usr/bin/env python
"""Summary of the bounded real-row certification of the joint field, read from the artefacts (never typed by hand), and the workflow's
cumulative GPU ledger. Per bounded folder and protocol: the pair pools (counts per bin, unsupported bins), the weight base rate, the adapter
pretraining (bounded label, stop reconstruction fractions), every fit (status, bounded label, epochs, best stop score, stop-pair score,
device, peak card memory), the weight selection (rho*, admissible set, arm A's authentication difference), the evaluation (rows, arms,
bounded label, authenticated in bounded mode and REFUSED in production, the readings' inputs: representation summaries), the export
(bounded label) and examples. Writes certify/bounded_checks.json and certify/gpu_usage.json.
Usage: bounded_checks_jf.py --folders <bounded folder> [...] --gen <generations/rN> """
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_jf import common as CM, evaluate as EV, stages as ST

LEDGER = CM.WF / 'gpu_usage.jsonl'


def opt(p):
    try: return json.load(open(p))
    except (FileNotFoundError, ValueError): return None


def protocol_summary(out, p):
    rd = ST.run_dir(out, p); r = dict(protocol=p)
    pj = opt(rd / 'pairs' / 'pairs.json'); r['pairs'] = None if pj is None else {k: dict(counts=v['counts'], unsupported_bins=v.get('unsupported_bins'), population=v.get('population')) for k, v in pj['sets'].items()}
    lj = opt(rd / 'lambda.json'); r['lambda'] = None if lj is None else dict(lam_c_base=lj['lam_c_base'], G_obs=lj['G_obs'], G_pair=lj['G_pair'], device=lj.get('device'))
    aj = opt(rd / 'adapter' / 'status.json'); rj = opt(rd / 'adapter' / 'reconstruction.json')
    r['adapter'] = None if aj is None else dict(status=aj.get('status'), bounded=aj.get('bounded'), epochs_run=aj.get('epochs_run'), best_stop=aj.get('best_stop'), stop_fraction_of_baseline=(rj or {}).get('fraction_of_baseline'))
    fits = {}
    for f in sorted((rd / 'fits').glob('*')) if (rd / 'fits').exists() else []:
        st = opt(f / 'status.json'); fr = opt(f / 'fit_record.json'); cv = opt(f / 'curves.json') or []
        if not st: continue
        best = [c for c in cv if c.get('epoch') == st.get('best_epoch')]
        fits[f.name] = dict(status=st.get('status'), bounded=st.get('bounded'), epochs_run=st.get('epochs_run'), best_stop=st.get('best_stop'), stop_pair=(best[0].get('stop_parts') or {}).get('pair') if best else None,
                            seconds=st.get('seconds'), residual_diagnostics_seconds=st.get('residual_diagnostics_seconds'), device=(fr or {}).get('device'), gpu_peak_allocated_gb=(fr or {}).get('gpu_peak_allocated_gb'), lam_c=(fr or {}).get('lam_c'))
    r['fits'] = fits
    sj = opt(rd / 'selection.json'); r['selection'] = None if sj is None else dict(rho=sj['rho'], admissible=sj['admissible'], flagged=sj['flagged'], arm_a=sj['arm_a'], grid={k: dict(stop_es=v['stop_es'], stop_pair=v['stop_pair']) for k, v in sj['grid'].items()})
    c = opt(rd / 'evaluation' / 'complete.json')
    if c:
        okb, infob, _ = EV.authenticate_evaluation(out, p, False); okp, infop, _ = EV.authenticate_evaluation(out, p, True); S = opt(rd / 'evaluation' / 'scores.json') or {}
        r['evaluation'] = dict(rows=S.get('rows'), rows_of=S.get('rows_of'), arms=S.get('arms'), missing_arms=S.get('missing_arms'), bounded=c.get('bounded'), authenticated_bounded=bool(okb), authenticated_production=bool(okp), production_refusal=None if okp else infop,
                               selection=S.get('selection'), representation={a: {k: v for k, v in s.items() if not isinstance(v, (dict, list))} for a, s in (S.get('representation') or {}).items()})
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--folders', nargs='+', required=True); ap.add_argument('--gen', required=True); ap.add_argument('--resume', help='folder of the real-row resume check')
    a = ap.parse_args(); G = Path(a.gen); (G / 'certify').mkdir(parents=True, exist_ok=True)
    rec = dict(written=CM.now(), folders={})
    for f in a.folders:
        out = Path(f); ident = opt(out / 'inputs' / 'identity.json')
        rec['folders'][str(out)] = dict(inputs_identity_sha256=CM.sha_file(out / 'inputs' / 'identity.json') if (out / 'inputs' / 'identity.json').exists() else None,
                                        protocols=[protocol_summary(out, p) for p in (ident or {}).get('protocols', {}) if ST.run_dir(out, p).exists()],
                                        export={e.name: dict(bounded=(opt(e / 'jf_manifest.json') or {}).get('bounded'), examples=(e / 'examples.json').exists()) for e in sorted((out / 'export').glob('*')) if e.is_dir()} if (out / 'export').exists() else {})
    evs = [pr['evaluation'] for v in rec['folders'].values() for pr in v['protocols'] if pr.get('evaluation')]
    rec['summary'] = dict(evaluations=len(evs), all_authenticated_in_bounded_mode=all(e['authenticated_bounded'] for e in evs), all_refused_in_production=all(not e['authenticated_production'] for e in evs),
                          fits=sum(len(pr['fits']) for v in rec['folders'].values() for pr in v['protocols']), all_fits_bounded=all(f['bounded'] for v in rec['folders'].values() for pr in v['protocols'] for f in pr['fits'].values()))
    rec['ok'] = bool(evs) and rec['summary']['all_authenticated_in_bounded_mode'] and rec['summary']['all_refused_in_production'] and rec['summary']['all_fits_bounded']
    steps = {}
    for f in a.folders + ([a.resume] if a.resume else []):
        sj = Path(f) / 'logs' / 'steps.jsonl'
        if sj.exists(): steps[str(f)] = [json.loads(l) for l in sj.read_text().splitlines() if l.strip()]
    flat = [r for v in steps.values() for r in v if 'wall' in r]
    CM.save_json(G / 'certify' / 'card_steps.json', dict(folders=steps, summary=dict(steps=len(flat), refused=[dict(step=r['step'], reason=r.get('refused')) for r in flat if r.get('rc') == 2],
                                                                                    card_minutes={c: sum(r['wall'] for r in flat if r.get('card') == c) / 60.0 for c in ('5090', '4090')}, max_peak_rss_gb=max([r['peak_rss_gb'] for r in flat if r.get('peak_rss_gb') is not None] or [None]),
                                                                                    max_peak_card_gb=max([r['peak_card_gb'] for r in flat if r.get('peak_card_gb') is not None] or [None])), written=CM.now()))
    if a.resume:
        rz = opt(Path(a.resume) / 'resume_check.json'); CM.save_json(G / 'certify' / 'resume_check.json', dict(rz or {}, source_folder=a.resume, copied=CM.now())); rec['resume'] = rz
        rec['ok'] = rec['ok'] and bool(rz and rz.get('same_binding') and rz.get('max_abs_parameter_difference') is not None)
    CM.save_json(G / 'certify' / 'bounded_checks.json', rec)
    entries = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []
    CM.save_json(G / 'certify' / 'gpu_usage.json', dict(ledger=str(LEDGER), ledger_sha256=CM.sha_file(LEDGER) if LEDGER.exists() else None, entries=len(entries), cumulative_gpu_minutes=sum(e['seconds'] for e in entries) / 60.0,
                                                       by_card={c: sum(e['seconds'] for e in entries if e['card'] == c) / 60.0 for c in sorted({e['card'] for e in entries})}, failed_admissions=sum(1 for e in entries if e['rc'] == 2),
                                                       policy='no numeric cap (user ruling); every card job admitted through the shared card lock, an occupancy check and a host-memory floor; accounting only', written=CM.now()))
    print(json.dumps(dict(ok=rec['ok'], summary=rec['summary'], gpu_minutes=sum(e['seconds'] for e in entries) / 60.0), indent=1)); sys.exit(0 if rec['ok'] else 1)


if __name__ == '__main__':
    main()
