#!/usr/bin/env python
"""Receipt of the shared geography / campaign variation generation (engineering or production run): binds the code that ran (this package,
the read-only r3 and biel_field packages, the scripts, the recipe), the bound inputs identity, every stage artefact found under --out, and
EVERY certification reference of the generation. Fixes the r3 writer's defect (it looked for the r2 battery file name and bound an empty
field): the battery is THIS generation's certify/cpu_tests_sc.xml, and every reference is either populated (path, sha256, summary) or
explicitly declared not applicable with its reason; a required reference that is neither refuses the receipt (exit 1), as does a battery
with failures, errors or skips. With --production the receipt first re-verifies every lane of the recipe plan and the pooled verdict from
the artefacts (never from markers) and refuses unless all pass. Usage:
    python scripts/biel_field_sc/write_receipt_sc.py --out <folder> [--recipe <json>] [--certify <engineering generation>] [--production]
        [--not-applicable name=reason ...]"""
import argparse, json, sys, xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_sc.common import REPO, OUT, code_hashes, sha_file, save_json, load_json, now, resolve
SCRIPTS = sorted(str(p.relative_to(REPO)) for p in (REPO / 'scripts/biel_field_sc').glob('*') if p.suffix in ('.py', '.sh'))
CERTS = dict(battery='certify/cpu_tests_sc.xml', release_mutation_check='certify/release_mutation_check.json', finalisation_timing='certify/finalisation_timing.json',
             gpu_usage='certify/gpu_usage.json', forecast='forecast_sc.json', timing_measurements='certify/timing_measurements.json', bounded_real_row_checks='certify/bounded_checks.json',
             review_r1_acceptance='certify/r1_acceptance_checks.json')


def junit(p):
    r = ET.parse(p).getroot(); s = r if r.tag == 'testsuite' else r.find('testsuite')
    return dict(tests=int(s.get('tests')), failures=int(s.get('failures')), errors=int(s.get('errors')), skipped=int(s.get('skipped', 0)), seconds=float(s.get('time')))


def opt(p):
    try: return load_json(p)
    except Exception: return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--recipe', default=str(REPO / 'config/biel_field_sc_recipe_20261020.json')); ap.add_argument('--certify', default=str(OUT))
    ap.add_argument('--production', action='store_true'); ap.add_argument('--not-applicable', action='append', default=[], help='name=reason (an explicit declaration, recorded verbatim)')
    a = ap.parse_args(); out = Path(a.out); cert_root = Path(a.certify); cfg = load_json(a.recipe); na = dict(x.split('=', 1) for x in a.not_applicable); refusals = []
    certification = {}
    for name, rel in CERTS.items():
        p = cert_root / rel
        if name in na: certification[name] = dict(status='not_applicable', reason=na[name], expected_path=str(p)); continue
        if not p.exists(): refusals.append(f'certification reference {name} missing at {p} (populate it or declare it not applicable)'); continue
        rec = dict(status='populated', path=str(p), sha256=sha_file(p))
        if name == 'battery':
            j = junit(p); rec['summary'] = j
            if j['failures'] or j['errors'] or j['skipped'] or not j['tests']: refusals.append(f'battery not clean: {j}')
        elif p.suffix == '.json':
            j = opt(p); rec['summary'] = {k: j[k] for k in ('complete', 'ok', 'two_lane_end_to_end_hours', 'cumulative_gpu_minutes', 'limit_minutes', 'within_budget', 'passed', 'checks') if isinstance(j, dict) and k in j}
            if name == 'forecast' and not (isinstance(j, dict) and j.get('complete')): refusals.append('forecast is not complete (it fails closed on missing timings)')
        certification[name] = rec
    ic = cfg['evaluation'].get('interval_certification'); icp = resolve(ic) if ic else None
    if icp is not None and icp.exists() and sha_file(icp) == cfg['evaluation'].get('interval_certification_sha256'): certification['interval_certification'] = dict(status='populated', path=str(icp), sha256=sha_file(icp))
    elif 'interval_certification' in na: certification['interval_certification'] = dict(status='not_applicable', reason=na['interval_certification'])
    else: refusals.append('interval certification table missing or differs from the recipe digest')
    release = None
    if a.production:
        from biel_field_sc import release as RL
        ver = {l: RL.verify(cfg, out, l, production=True) for l in cfg['plan']['lanes']}
        if not all(v['ok'] for v in ver.values()): refusals.append('lanes do not verify: ' + json.dumps({l: v['missing_required'] for l, v in ver.items() if not v['ok']}))
        pok, pinfo = RL.verify_pooled(cfg, out, production=True, rsha=sha_file(a.recipe))
        if not pok: refusals.append(f'pooled verdict does not verify: {pinfo}')
        release = dict(verification=ver, pooled_verification=pinfo, outcomes={p.name: sha_file(p) for p in sorted((out / 'logs').glob('outcomes_*.jsonl'))}, budget=opt(out / 'budget.json'),
                       pooled=dict(path=str(out / 'pooled' / 'pooled.json'), sha256=sha_file(out / 'pooled' / 'pooled.json') if (out / 'pooled' / 'pooled.json').exists() else None))
    if refusals:
        print('receipt refused:\n  ' + '\n  '.join(refusals)); sys.exit(1)
    doc = resolve(cfg['registered_in'])
    rec = dict(generation='biel_field_sc_20261020', folder=str(out), written=now(), mode='production' if a.production else 'engineering', owner=dict(session_id='5822eb67-07bf-401f-a77e-540341b85fa4', session_title='Biel Study', agent='Claude Code'),
               recipe=dict(path=a.recipe, sha256=sha_file(a.recipe), registered_doc=str(doc), registered_doc_sha256=sha_file(doc) if doc.exists() else None),
               code=dict(package_and_dependencies=code_hashes(), scripts={s: sha_file(REPO / s) for s in SCRIPTS if (REPO / s).exists()}), certification=certification, inputs=opt(out / 'inputs' / 'identity.json'), release=release)
    runs = {}
    for rd in sorted((out / 'runs').glob('*')) if (out / 'runs').exists() else []:
        R = dict(overlap=None, fits={}, evaluation=None)
        oj = opt(rd / 'overlap' / 'overlap.json'); R['overlap'] = None if oj is None else dict(binding=oj.get('binding'), npz_sha256=oj.get('overlap_npz_sha256'), campaigns=oj.get('campaigns'))
        for f in sorted((rd / 'fits').glob('*')) if (rd / 'fits').exists() else []:
            st = opt(f / 'status.json'); fr = opt(f / 'fit_record.json'); R['fits'][f.name] = dict(status=st, record=fr, curves_sha256=sha_file(f / 'curves.json') if (f / 'curves.json').exists() else None)
        c = opt(rd / 'evaluation' / 'complete.json'); S = opt(rd / 'evaluation' / 'scores.json')
        if c: R['evaluation'] = dict(complete=c, bounded=c.get('bounded'), rows=c.get('evaluated_rows'), paired_bands={k: v for k, v in (S or {}).get('paired', {}).items() if k.endswith('__bands')})
        runs[rd.name] = R
    rec['runs'] = runs; rec['pooled'] = opt(out / 'pooled' / 'pooled.json')
    rec['exports'] = {e.name: dict(manifest_sha256=sha_file(e / 'manifest.json'), examples_sha256=sha_file(e / 'examples.json') if (e / 'examples.json').exists() else None) for e in sorted((out / 'export').glob('*')) if (out / 'export').exists() and e.is_dir() and not e.name.endswith('.tmp') and (e / 'manifest.json').exists()}
    rec['outer_test_rows_read'] = 0; rec['outer_test_note'] = 'the cache holds only frozen train / validation rows; every table load refuses a row outside splits 0 / 1'
    rec['claims'] = 'engineering receipt: what ran, on which inputs, with which code and certification; no landscape result is claimed by this file'
    save_json(out / 'engineering_receipt.json', rec); print('receipt written', out / 'engineering_receipt.json')


if __name__ == '__main__':
    main()
