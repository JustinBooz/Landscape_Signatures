#!/usr/bin/env python
"""Write the handoff root's ready_for_review.json (LAST step of an engineering iteration): status, iteration, the report / tables / manifest /
receipt / forecast paths with sha256, a summary of every check read from its own file, the r3 baseline re-hashed now, the unresolved
qualifications, the UNEXECUTED launch commands and production_launched = false. Refuses (exit 1) when a referenced file is missing, the
receipt lacks a certification reference, the forecast is incomplete or over the 24 h production budget, the battery is not clean, the
source manifest no longer matches the files, the r3 baseline changed, an acknowledged review's closure evidence is missing or failed, or the
production output folder exists. Engineering GPU time is recorded (cumulative over generations), never gated (user 2026-10-20 15:07).
Usage: ready_for_review_sc.py --gen <engineering generation> --handoff <handoff root> --iteration N --qualifications <json list>
       [--acknowledges <review.json> ...] [--closure <review closure json>] [--policy <amendment json> ...] [--snapshot <preserved snapshot>]"""
import argparse, hashlib, json, sys, xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

REPO = Path('/home/jubooz/landscape_signatures'); PROD = Path('/media/jubooz/EXTERNAL_2/biel_field_shared_campaign_production_20261020')
LAUNCH = ['systemd-run --user --unit=biel-field-sc-production-A --collect -p ManagedOOMPreference=avoid bash /home/jubooz/landscape_signatures/scripts/biel_field_sc/launch_lane_sc.sh A',
          'systemd-run --user --unit=biel-field-sc-production-B --collect -p ManagedOOMPreference=avoid bash /home/jubooz/landscape_signatures/scripts/biel_field_sc/launch_lane_sc.sh B']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', required=True); ap.add_argument('--handoff', required=True); ap.add_argument('--iteration', type=int, required=True)
    ap.add_argument('--qualifications', required=True); ap.add_argument('--acknowledges', nargs='*', default=[]); ap.add_argument('--snapshot'); ap.add_argument('--closure'); ap.add_argument('--policy', nargs='*', default=[]); a = ap.parse_args()
    G, H = Path(a.gen).resolve(), Path(a.handoff).resolve(); refusals = []
    files = dict(report=G / 'engineering_report.md', report_tables=G / 'engineering_report_tables.md', source_manifest=G / 'source_manifest.json', engineering_receipt=G / 'engineering_receipt.json',
                 forecast=G / 'forecast_sc.json', timing_measurements=G / 'certify' / 'timing_measurements.json', battery=G / 'certify' / 'cpu_tests_sc.xml', release_mutation_check=G / 'certify' / 'release_mutation_check.json',
                 finalisation_timing=G / 'certify' / 'finalisation_timing.json', bounded_checks=G / 'certify' / 'bounded_checks.json', gpu_usage=G / 'certify' / 'gpu_usage.json',
                 recipe_json=REPO / 'config/biel_field_sc_recipe_20261020.json', recipe_doc=REPO / 'v2/biel_field_shared_campaign_recipe_20261020.md', launch_wrapper=REPO / 'scripts/biel_field_sc/launch_lane_sc.sh',
                 driver=REPO / 'scripts/biel_field_sc/_run_sc.sh', handoff_ack=H / 'handoff_ack.json')
    for k, p in files.items():
        if not p.exists(): refusals.append(f'{k} missing: {p}')
    if refusals: print('refused:\n  ' + '\n  '.join(refusals)); sys.exit(1)
    J = lambda k: json.load(open(files[k]))
    rec = J('engineering_receipt'); fc = J('forecast'); rm = J('release_mutation_check'); fz = J('finalisation_timing'); bc = J('bounded_checks'); gu = J('gpu_usage'); man = J('source_manifest')
    r = ET.parse(files['battery']).getroot(); s = r if r.tag == 'testsuite' else r.find('testsuite')
    battery = dict(tests=int(s.get('tests')), failures=int(s.get('failures')), errors=int(s.get('errors')), skipped=int(s.get('skipped', 0)))
    if battery['failures'] or battery['errors'] or battery['skipped'] or not battery['tests']: refusals.append(f'battery not clean: {battery}')
    missing_refs = [k for k, v in rec['certification'].items() if v.get('status') not in ('populated', 'not_applicable')]
    if missing_refs: refusals.append(f'receipt references neither populated nor declared: {missing_refs}')
    if not fc.get('complete') or not fc.get('within_budget'): refusals.append('forecast incomplete or over the 24 h production budget')
    closure = None
    if a.closure:
        closure = json.load(open(a.closure))
        for fid, c in closure.get('findings', {}).items():
            for ev in c.get('evidence_files', []):
                if not Path(ev['path']).exists() or sha(ev['path']) != ev['sha256']: refusals.append(f'{fid}: evidence {ev["path"]} missing or changed')
            if c.get('status') != 'closed_pending_review': refusals.append(f'{fid}: not closed')
    changed = [p for p, h in man['files'].items() if not Path(p).exists() or sha(p) != h]
    if changed: refusals.append(f'source manifest no longer matches: {changed}')
    cfg = J('recipe_json'); B = cfg['inputs']['baseline']; base = {}
    for k, p in B['files'].items():
        pp = Path(p) if p.startswith('/') else REPO / p; base[k] = dict(path=str(pp), sha256=sha(pp), unchanged=sha(pp) == B['sha256'][k])
    if not all(v['unchanged'] for v in base.values()): refusals.append('r3 baseline changed')
    if PROD.exists(): refusals.append(f'production output exists: {PROD}')
    quals = json.load(open(a.qualifications)); acks = []
    for x in a.acknowledges:
        j = json.load(open(x)); acks.append(dict(path=str(Path(x).resolve()), sha256=sha(x), review_id=j.get('review_id') or j.get('review') or j.get('id'), status_received=j.get('status'), findings=[f_.get('id') for f_ in j.get('findings', [])]))
    if a.snapshot and not Path(a.snapshot).exists(): refusals.append(f'snapshot missing: {a.snapshot}')
    if refusals: print('refused:\n  ' + '\n  '.join(refusals)); sys.exit(1)
    out = dict(status='ready_for_review', iteration=a.iteration, written=datetime.now().astimezone().isoformat(timespec='seconds'),
               agent=dict(name='Claude Code', session_title='Biel Study', session_id='5822eb67-07bf-401f-a77e-540341b85fa4'),
               handoff=dict(prompt_sha256='675fb9b047658e0b927d17c4963adced55f32b27f25d61595fb619061cdaf393', acknowledgement=str(files['handoff_ack']), acknowledgement_sha256=sha(files['handoff_ack'])),
               files={k: dict(path=str(p), sha256=sha(p)) for k, p in files.items() if k != 'handoff_ack'},
               source_identity=dict(manifest=str(files['source_manifest']), manifest_sha256=sha(files['source_manifest']), files=len(man['files']), code_identity_sha256=hashlib.sha256(json.dumps(man['code_identity'], sort_keys=True).encode()).hexdigest()),
               checks=dict(battery=battery, release_mutation_check=dict(passed=rm.get('passed'), protected_unchanged=rm.get('protected_unchanged'), cases=len(rm.get('checks', {}))),
                           bounded_real_row_checks=dict(ok=bc.get('ok'), evaluations={k: dict(rows=v['rows'], authenticated_in_bounded_mode=v.get('authenticated_bounded'), refused_in_production=not v.get('authenticated_production'), production_refusal=v.get('production_refusal')) for k, v in bc.get('evaluations', {}).items()}),
                           finalisation_timing=dict(verify_pooled_ok=fz.get('verify_pooled_ok'), receipt_rc=fz.get('receipt_rc'), protected_unchanged=fz.get('protected_unchanged')),
                           gpu_engineering=dict(cumulative_gpu_minutes=gu.get('cumulative_gpu_minutes'), limit_minutes=gu.get('limit_minutes'), by_generation=gu.get('by_generation'), policy=gu.get('policy')),
                           forecast=dict(complete=fc.get('complete'), two_lane_end_to_end_hours=fc.get('two_lane_end_to_end_hours'), one_card_sequential_hours=fc.get('one_card_sequential_hours'), budget_hours=fc.get('budget_hours'), within_budget=fc.get('within_budget')),
                           receipt_certification={k: v.get('status') for k, v in rec['certification'].items()}, r3_baseline=base, production_output_exists=PROD.exists()),
               runtime_forecast=str(files['forecast']), launch_commands_unexecuted=LAUNCH, unresolved_qualifications=quals, acknowledged_reviews=acks,
               review_closure=(dict(path=str(Path(a.closure).resolve()), sha256=sha(a.closure), findings={k: dict(status=v.get('status'), summary=v.get('summary')) for k, v in closure.get('findings', {}).items()}) if closure else None),
               policy_amendments=[dict(path=str(Path(p).resolve()), sha256=sha(p), content=json.load(open(p))) for p in a.policy],
               snapshot=(dict(path=str(Path(a.snapshot).resolve()), sha256=sha(a.snapshot), content='source tree, recipe, registered document and the generation\'s reports, receipts and certification files of this iteration (large run artefacts stay in the generation folder, bound by the receipt)') if a.snapshot else None),
               production_launched=False, armed_services=[], note='engineering readiness only: the hypothesis is untested; bounded real-row numbers are engineering evidence')
    p = H / 'ready_for_review.json'; tmp = p.with_suffix('.json.tmp'); tmp.write_text(json.dumps(out, indent=1)); tmp.replace(p); print(f'written {p} (sha256 {sha(p)})')


if __name__ == '__main__':
    main()
