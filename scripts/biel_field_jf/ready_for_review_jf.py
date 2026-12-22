#!/usr/bin/env python
"""Write the workflow root's ready_for_review.json (LAST step of an engineering iteration of the joint field; adapted from the accepted
generation's scripts/biel_field_sc/ready_for_review_sc.py, which is bound and unchanged): status, iteration, the report / manifest /
receipt / forecast paths with sha256, every check read from its own file, arm A's final bundle digests re-hashed now, the design receipt,
the review closures, the unresolved qualifications, the UNEXECUTED launch commands and production_launched = false. Refuses (exit 1)
when a referenced file is missing, the receipt lacks a certification reference, the forecast is incomplete or over the 24 h budget (unless
the over-budget state is declared with its bottleneck by --over-budget-declared), the battery is not clean, the source manifest no longer
matches the files, arm A's final bundle changed, a closure's evidence is missing or changed, or the production output folder exists.
Engineering GPU time is recorded (cumulative ledger of the workflow), never gated.
Usage: ready_for_review_jf.py --gen <generations/rN> --iteration N --qualifications <json list> [--closure <json>] [--over-budget-declared <json>]"""
import argparse, hashlib, json, sys, xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import certification_jf as CJ

REPO = Path('/home/jubooz/landscape_signatures'); W = REPO / 'v2_data/biel_joint_field_engineering_20261021'; PROD = Path('/media/jubooz/EXTERNAL_2/biel_joint_field_production_PLANNED')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def launch(gen):
    return [f'PREFLIGHT_ONLY=1 GEN={gen} bash /home/jubooz/landscape_signatures/scripts/biel_field_jf/launch_lane_jf.sh A   # safe at any time: checks only',
            f'systemd-run --user --unit=biel-field-jf-production-A --collect -p ManagedOOMPreference=avoid --setenv=GEN={gen} bash /home/jubooz/landscape_signatures/scripts/biel_field_jf/launch_lane_jf.sh A',
            f'systemd-run --user --unit=biel-field-jf-production-B --collect -p ManagedOOMPreference=avoid --setenv=GEN={gen} bash /home/jubooz/landscape_signatures/scripts/biel_field_jf/launch_lane_jf.sh B',
            'both refuse (exit 2) until v2_data/biel_joint_field_engineering_20261021/production_launch_authorization.json records production_launch_authorized: true from a user authorisation']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gen', required=True); ap.add_argument('--iteration', type=int, required=True); ap.add_argument('--qualifications', required=True)
    ap.add_argument('--closure', nargs='*', default=[]); ap.add_argument('--over-budget-declared'); a = ap.parse_args(); G = Path(a.gen).resolve(); refusals = []
    files = dict(report=G / 'engineering_report.md', source_manifest=G / 'source_manifest.json', engineering_receipt=G / 'engineering_receipt.json', forecast=G / 'forecast_jf.json',
                 timing_measurements=G / 'certify' / 'timing_measurements.json', battery=G / 'certify' / 'cpu_tests_jf.xml', bounded_checks=G / 'certify' / 'bounded_checks.json', gpu_usage=G / 'certify' / 'gpu_usage.json',
                 recipe_json=G / 'recipe' / 'biel_field_jf_recipe_20261021.json', design_receipt=W / 'design_receipt.json', design_report=W / 'design' / 'design_report.md', launch_wrapper=REPO / 'scripts/biel_field_jf/launch_lane_jf.sh',
                 driver=REPO / 'scripts/biel_field_jf/_run_jf.sh', handoff_ack=W / 'handoff_ack.json', limitations=G / 'limitations.md', commands=G / 'commands.md', resume_check=G / 'certify' / 'resume_check.json',
                 card_steps=G / 'certify' / 'card_steps.json', release_mutation_check=G / 'certify' / 'release_mutation_check.json', finalisation_timing=G / 'certify' / 'finalisation_timing.json',
                 design_report_rev2=W / 'design' / 'design_report_rev2.md', review_r1_ack=W / 'review_r1_ack.json', review_r2_ack=W / 'review_r2_ack.json', review_r3_ack=W / 'review_r3_ack.json')
    for k, p in files.items():
        if not p.exists(): refusals.append(f'{k} missing: {p}')
    if refusals: print('refused:\n  ' + '\n  '.join(refusals)); sys.exit(1)
    J = lambda k: json.load(open(files[k]))
    rec, fc, bc, gu, man, cfg = J('engineering_receipt'), J('forecast'), J('bounded_checks'), J('gpu_usage'), J('source_manifest'), J('recipe_json')
    if sha(files['recipe_json']) != sha(REPO / 'config/biel_field_jf_recipe_20261021.json'): refusals.append('the generation\'s recipe copy differs from config/biel_field_jf_recipe_20261021.json')
    r = ET.parse(files['battery']).getroot(); s = r if r.tag == 'testsuite' else r.find('testsuite')
    battery = dict(tests=int(s.get('tests')), failures=int(s.get('failures')), errors=int(s.get('errors')), skipped=int(s.get('skipped', 0)))
    if battery['failures'] or battery['errors'] or battery['skipped'] or not battery['tests']: refusals.append(f'battery not clean: {battery}')
    validation = CJ.validate(G, files['recipe_json'])
    refusals += validation['refusals']
    refusals += CJ.receipt_matches(G, rec, validation['references'])
    over = json.load(open(a.over_budget_declared)) if a.over_budget_declared else None
    if not fc.get('complete'): refusals.append('forecast incomplete')
    elif not fc.get('resources_fit'): refusals.append('the forecast does not fit the measured memory or disk (see memory / disk)')
    rz = J('resume_check')
    if not rz.get('same_binding') or rz.get('max_abs_parameter_difference') is None: refusals.append('the real-row resume check is incomplete')
    elif not fc.get('within_budget') and not (over and over.get('bottleneck') and over.get('matched_alternative')): refusals.append('forecast over the 24 h target without a declared bottleneck and scientifically matched alternative')
    closures = []
    for c in a.closure:
        cj = json.load(open(c))
        for fid, f in cj.get('findings', {}).items():
            for ev in f.get('evidence_files', []):
                if not Path(ev['path']).exists() or sha(ev['path']) != ev['sha256']: refusals.append(f'{fid}: evidence {ev["path"]} missing or changed')
            if f.get('status') != 'closed_pending_review': refusals.append(f'{fid}: not closed')
        closures.append(dict(path=str(Path(c).resolve()), sha256=sha(c), findings={k: dict(status=v.get('status'), summary=v.get('summary')) for k, v in cj.get('findings', {}).items()}))
    changed = [p for p, h in man['files'].items() if not Path(p).exists() or sha(p) != h]
    if changed: refusals.append(f'source manifest no longer matches: {changed}')
    I = cfg['inputs']; S = Path(I['sc_out']); armA = {}
    for k, f in (('sc_pooled_sha256', 'pooled/pooled.json'), ('sc_receipt_sha256', 'engineering_receipt.json'), ('sc_final_done_sha256', 'logs/final.done')):
        armA[f] = dict(sha256=sha(S / f), unchanged=sha(S / f) == I[k])
    if not all(v['unchanged'] for v in armA.values()): refusals.append('arm A final bundle changed')
    if PROD.exists(): refusals.append(f'production output exists: {PROD}')
    if refusals: print('refused:\n  ' + '\n  '.join(refusals)); sys.exit(1)
    quals = json.load(open(a.qualifications))
    out = dict(status='ready_for_review', iteration=a.iteration, written=datetime.now().astimezone().isoformat(timespec='seconds'),
               agent=dict(name='Claude Code', session_title='Biel Study', session_id='5822eb67-07bf-401f-a77e-540341b85fa4'),
               handoff=dict(plan_sha256=sha(REPO / 'v2/biel_joint_field_engineering_plan_20261021.md'), task_prompt_sha256=sha(W / 'task_prompt.txt'), acknowledgement=str(files['handoff_ack']), acknowledgement_sha256=sha(files['handoff_ack'])),
               generation=str(G), files={k: dict(path=str(p), sha256=sha(p)) for k, p in files.items() if k != 'handoff_ack'},
               source_identity=dict(manifest=str(files['source_manifest']), manifest_sha256=sha(files['source_manifest']), files=len(man['files']), code_identity_sha256=hashlib.sha256(json.dumps(man['code_identity'], sort_keys=True).encode()).hexdigest()),
               checks=dict(battery=battery, bounded_real_row_checks=bc.get('summary', bc), resume=J('resume_check'), release_mutation_check=dict(passed=J('release_mutation_check').get('passed'), protected_unchanged=J('release_mutation_check').get('protected_unchanged')),
                           gpu_engineering=dict(cumulative_gpu_minutes=gu.get('cumulative_gpu_minutes'), entries=gu.get('entries'), policy=gu.get('policy')),
                           forecast=dict(complete=fc.get('complete'), two_lane_end_to_end_hours=fc.get('two_lane_end_to_end_hours'), one_card_sequential_hours=fc.get('one_card_sequential_hours'), budget_hours=fc.get('budget_hours'), within_budget=fc.get('within_budget'), over_budget_declared=over,
                                         memory=fc.get('memory'), disk=fc.get('disk'), resources_fit=fc.get('resources_fit')),
                           receipt_certification={k: v.get('status') for k, v in rec['certification'].items()}, arm_a_final_bundle=armA, production_output_exists=PROD.exists()),
               runtime_forecast=str(files['forecast']), launch_commands_unexecuted=launch(str(G)), unresolved_qualifications=quals, review_closures=closures,
               production_launched=False, armed_services=[], note='engineering readiness only: the hypothesis is untested; bounded real-row numbers are engineering evidence, not results')
    p = W / 'ready_for_review.json'; tmp = p.with_suffix('.json.tmp'); tmp.write_text(json.dumps(out, indent=1)); tmp.replace(p); print(f'written {p} (sha256 {sha(p)})')


if __name__ == '__main__':
    main()
