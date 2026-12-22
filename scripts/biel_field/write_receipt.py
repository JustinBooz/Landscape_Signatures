#!/usr/bin/env python
"""Assemble engineering_receipt.json for the Biel field generation from the stage receipts: code hashes, resolved recipe, tests, measured
resources, input joins / read ledgers, stage status (built / certified / run), commands to resume / reproduce, blockers, launch command."""
import json, sys, time, xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field.common import OUT, REPO, sha_file, load_json, save_json, code_hashes, now
from biel_field import frozen as FZ

PY = '/home/jubooz/anaconda3/envs/baukultur_vpr/bin/python'


def opt(p, loader=load_json):
    try: return loader(p)
    except Exception: return None


def main():
    import argparse; ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(OUT)); ap.add_argument('--generation', default='biel_field_engineering_20261014'); a = ap.parse_args(); out = Path(a.out); rec = dict(generation=a.generation, written=now(), owner=dict(session_id='5822eb67-07bf-401f-a77e-540341b85fa4', session_title='Biel Study', agent='Claude Code (Fable 5.1)'),
               handoff=dict(brief='v2/biel_field_claude_handoff_20261014.md', design='v2/biel_field_training_design_20261014.md', ack=str(out / 'handoff_ack.json')))
    rec['code'] = dict(package={f'graph_pipeline/attention_lane/biel_field/{k}': v for k, v in code_hashes().items()},
                       scripts={str(p.relative_to(REPO)): sha_file(p) for p in sorted((REPO / 'scripts/biel_field').glob('*')) if p.is_file()},
                       recipe={'config/biel_field_recipe_20261014.json': sha_file(REPO / 'config/biel_field_recipe_20261014.json')})
    rec['recipe'] = load_json(REPO / 'config/biel_field_recipe_20261014.json'); rec['frozen_foundation'] = FZ.seal()
    inv = opt(out / 'inventory.json')
    if inv: rec['inventory'] = dict(rows=inv['rows'], coordinates=inv['coordinates'], weights={k: {kk: vv for kk, vv in v.items() if kk != 'note'} for k, v in inv['weights'].items()}, blocks=inv['blocks'], providers=inv['providers'],
                                     language_status=dict(measured_vocabulary=inv['language']['status'], generated_captions=inv['language'].get('generated_captions', {}).get('status'), flickr_text=inv['language'].get('flickr_text', {}).get('status'),
                                                          commons_titles=inv['language'].get('commons_titles', {}).get('status'), paired_text_for_training=inv['language']['paired_text_for_training']['status']),
                                     correspondence_status=inv['correspondence']['status'], availability_train=inv['availability']['train'], read_ledger=inv['read_ledger'])
    x = out / 'certify/cpu_tests.xml'
    if x.exists():
        t = ET.parse(x).getroot(); s = t if t.tag == 'testsuite' else t.find('testsuite'); rec['cpu_battery'] = dict(tests=int(s.get('tests')), failures=int(s.get('failures')), errors=int(s.get('errors')), seconds=float(s.get('time')), names=[c.get('name') for c in s.iter('testcase')])
    cert = opt(out / 'certify/certify.json')
    if cert: rec['certification'] = dict(status=cert.get('status'), real_rows={k: v for k, v in cert['real_rows'].items() if k not in ('losses', 'rows')} | dict(rows=cert['real_rows']['rows']['count'], rows_sha256=cert['real_rows']['rows']['sha256']), resume={k: v for k, v in cert['resume'].items() if k != 'read_ledger'} | dict(read_ledger=cert['resume'].get('read_ledger')))
    rec['benchmark'] = opt(out / 'benchmark.json'); rec['fits'] = {}; rec['evaluations'] = {}; rec['exports'] = {}
    for f in sorted((out / 'fits').glob('*')) if (out / 'fits').exists() else []:
        st, bd, la, rl = opt(f / 'status.json'), opt(f / 'binding.json'), opt(f / 'launch.json'), opt(f / 'read_ledger.json'); cv = opt(f / 'curves.json')
        rec['fits'][f.name] = dict(status=st, binding=bd and bd['binding'], params=bd and bd['params'], image_route_params=bd and bd['image_route_params'], cohort=la and la.get('cohort'), production=la and la.get('production'), device=la and la.get('gpu'), epochs=cv and len(cv), read_ledger=rl,
                                   last_epoch=cv and {k: cv[-1]['val'].get(k) for k in ('objective', 'scene_content_aligned', 'scene_content_presence', 'geo_nll', 'geo_single_nll', 'geo_uncond_nll', 'language_scene', 'retain_scene3')}, last_diag=cv and cv[-1].get('val_diag'))
    for e in sorted((out / 'evaluation').glob('*')) if (out / 'evaluation').exists() else []:
        S = opt(e / 'scores.json'); R = opt(e / 'reproduce.json')
        if S:
            geo = S.get('geography_energy_score') or S.get('geography_common_space'); rec['evaluations'][e.name] = dict(cohort=S['cohort'], scene_content=S['scene_content'], geography_energy_score={k: v for k, v in geo.items() if k != 'note'}, geography_calibration=S.get('geography_calibration'), geography_coverage_diagnostic=S.get('geography_coverage_diagnostic'), geography_descriptive_cosines=S.get('geography_descriptive_cosines'), nearest_location_reference=S.get('nearest_location_reference'),
                                                 density_diagnostics={k: v for k, v in S['geography_density_diagnostics'].items() if k != 'note'}, relations=S['relations'], language=S['language'], retention=S.get('retention'), read_ledger=S['read_ledger'], seconds=S['seconds'], reproduce_agreement=R and R.get('agreement'))
    for e in sorted((out / 'export').glob('*')) if (out / 'export').exists() else []: rec['exports'][e.name] = opt(e / 'api.json')
    rec['two_card_benchmark'] = dict(shared_rows_page_cache_inflated=opt(out / 'twocard/summary.json'), disjoint_rows=opt(out / 'twocard_disjoint/summary.json')); rec['inference_smoke'] = opt(out / 'export/inference_smoke.json'); rec['development_folds'] = inv and inv.get('development_folds'); rec['weak_text_commons'] = inv and {k: v for k, v in (inv['language'].get('commons_titles_weak_text') or {}).items() if k not in ('top_vocabulary_fragments', 'top_out_of_vocabulary')}
    rec['stages'] = {'inventory': 'run (complete receipt)' if (out / 'receipts/inventory.json').exists() else 'built', 'cache': 'built; justification written, no population cache (not justified)' if (out / 'cache/justification.json').exists() else 'built',
                     'certify': ('run: ' + cert['status']) if cert else 'built', 'benchmark': 'run' if rec['benchmark'] else 'built', 'fit': 'built + certified; run only on bounded engineering cohorts (' + ', '.join(rec['fits']) + '); production fit NOT launched',
                     'evaluate': 'built + exercised on bounded cohorts (' + ', '.join(rec['evaluations']) + ')', 'export': 'built + exercised (' + ', '.join(rec['exports']) + ')', 'reproduce': 'built + exercised'}
    rec['commands'] = dict(tests=f'{PY} -m pytest -q scripts/biel_field/test_biel_field.py', inventory=f'{PY} scripts/biel_field/biel_field.py inventory', certify='scripts/biel_field/_run_certify_4090_20261014.sh (gated, 4090)',
                           bounded_chain='scripts/biel_field/_run_chain_4090_20261014.sh <out_dir> <variant> <run> bounded (gated, 4090 by UUID; the same driver as production)', resume_a_fit='rerun the same fit command (same --run, variant and bounds); latest.pt is resumed exactly; a changed configuration is refused',
                           production_launch_not_executed='scripts/biel_field/_run_chain_4090_20261014.sh <new_out_dir> joint joint production   # fit (all rows, stop rule v2, 3 refit epochs) -> evaluate (full validation split, 8,000-row bank) -> export -> reproduce on the RTX 4090 by UUID through the memory gate; controls: geo_detached, no_language_distillation, frozen_v3_heads with the same driver, serially',
                           reproduce_scores=f'{PY} scripts/biel_field/biel_field.py reproduce --run <run>')
    rec['resource_projection_production'] = rec['benchmark'] and dict(rows_per_s=rec['benchmark']['rows_per_s'], minutes_per_training_epoch=rec['benchmark']['minutes_per_epoch']['train'], peak_card_gb=rec['benchmark']['peak_card_gb'], ram_gb=rec['benchmark']['rss'],
                                                                 note='epoch count unknown (patience rule); the v3 fit stopped after 61 epochs; a comparable run would be about 61 x (11 + 1.5) min plus 3 refit epochs; four variants multiply that')
    rec['blockers_and_open_choices'] = ['paired text: no verified image-text pairs for the pilot (Flickr ledger has no text; Commons file titles are a candidate the user has not admitted; 32 rows reach the generated-caption campaign); the language interface is inherited DINO.txt alignment only',
                                        'correspondence: 8 established pairs on the development cohort (below the registered minimum); L_correspondence omitted; the invariance claim stays unsupported',
                                        'loss weights, mixture size (8), sigma bounds (0.05-2.0), geo_grad_scale (0.1), density refit epochs (3) and adapter width are engineering defaults in the recipe; the design calls for a development comparison before they are frozen',
                                        'the production fit (all eligible training rows, stop rule v2) and the variant controls are NOT launched by this handoff; outer test sealed; empirical and human validation not run',
                                        'inspector / UI integration of the three inference routes is not built (the export exposes them as a Python API with structured unavailable answers)',
                                        'development selection plan (v2/biel_field_development_selection_plan_20261014.md) is registered, not executed: no recipe is selected on the bounded engineering results']
    rec['claims'] = 'none: software behaviour on synthetic known answers and bounded real rows; no trained result, pattern, field or human validity'
    rec['codex_review'] = opt(Path('/home/jubooz/landscape_signatures/v2_data/biel_field_engineering_20261014/codex_preproduction_review.json')) and dict(reviewed_at_utc=opt(Path('/home/jubooz/landscape_signatures/v2_data/biel_field_engineering_20261014/codex_preproduction_review.json'))['reviewed_at_utc'], corrections=[c['issue'] for c in opt(Path('/home/jubooz/landscape_signatures/v2_data/biel_field_engineering_20261014/codex_preproduction_review.json'))['corrections']])
    save_json(out / 'engineering_receipt.json', rec); print('receipt written', out / 'engineering_receipt.json')


if __name__ == '__main__': main()
