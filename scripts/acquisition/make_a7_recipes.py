#!/usr/bin/env python3
"""Write the pilot-teacher recipes (acquisition.pilot_teacher; a7, repaired in a8: --tag a8 writes the a8 recipes and the a8 output root). One base, one recipe per stage (only `stage` and the record pins differ):
  bind               no record pin
  camera_diagnostic  --bind-record
  preflight          --bind-record
  parity             --bind-record --preflight-record; gpu_released false (released only by review: an execution recipe differing only in gpu_released)
  extract            --bind-record --preflight-record [--parity-record]; gpu_released false; without a parity record it refuses (the record exists only
                     after a released parity run)
Every input is pinned:
  * the a6 generation and the pilot outputs it froze (fetch record, crop manifest, scope, QC and execution records, screen candidates);
  * the exposure history state, and the pilot's permanent diagnostic entry;
  * the accepted d3 teacher section verbatim (data_recipe_d3.json as frozen in generations/d3), the d3 generation (frozen driver), the accepted
    extraction binding (runtime / engine / admission / reader code), and the measured bytes per image.
Prints each recipe's sha256."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO
from encounter_data import effective as EF

ap = argparse.ArgumentParser(); ap.add_argument('--out-dir', required=True); ap.add_argument('--tag', default='a7'); ap.add_argument('--stages', default='bind')
ap.add_argument('--bind-record', default=None); ap.add_argument('--preflight-record', default=None); ap.add_argument('--parity-record', default=None); a = ap.parse_args()
W, B = CO.WORK, CO.BULK; DATA = CO.WORK.parents[1]; f = lambda p: dict(path=str(p), sha256=CO.sha(p)); out = Path(a.out_dir)
A6 = W / 'generations/a6'; gm = CO.load_json(A6 / 'source_manifest.json')['files']; P = B / 'a5_image_pilot'
D = DATA / 'v2_data/predictive_landscape_data_20261026'; D3 = D / 'generations/d3'; DB = Path('/media/jubooz/EXTERNAL_2/predictive_landscape_data_20261026')
src = dict(a6_generation=dict(path=str(A6), source_manifest_sha256=CO.sha(A6 / 'source_manifest.json')), pilot_fetch_record=f(P / 'pilot_fetch/pilot_fetch.json'), crops_manifest=f(P / 'pilot_fetch/crops_manifest.parquet'),
           scope_record=f(P / 'pilot_scope/pilot_scope.json'), scope_json=f(P / 'pilot_scope/scope.json'), scope_crops=f(P / 'pilot_scope/crops.parquet'), qc_record=f(W / 'a6_pilot_crop_qc.json'), execution_record=f(W / 'a6_pilot_execution_record.json'),
           screen_candidates=f(B / 'a3/provider_screen/candidates.parquet'))
frozen = {'pilot_fetch_record': 'outputs/pilot_fetch/pilot_fetch.json', 'crops_manifest': 'outputs/pilot_fetch/crops_manifest.parquet', 'scope_record': 'outputs/pilot_scope/pilot_scope.json', 'scope_json': 'outputs/pilot_scope/scope.json',
          'scope_crops': 'outputs/pilot_scope/crops.parquet', 'qc_record': 'config/a6_pilot_crop_qc.json', 'execution_record': 'config/a6_pilot_execution_record.json', 'screen_candidates': 'outputs/provider_screen/candidates.parquet'}
bad = [k for k, rel in frozen.items() if gm.get(rel) != src[k]['sha256']]
if bad: sys.exit(f'refused: pinned inputs differ from the reviewed a6 frozen copies: {bad}')
d3r = D3 / 'config/data_recipe_d3.json'; teacher = CO.load_json(d3r)['teacher']; measure = CO.load_json(DB / 'd1a/teacher/measure/measure.json')
base = dict(schema='a7-pilot-teacher-recipe-v1', revision=f'{a.tag}-pilot-teacher-r1', written=CO.now(),
            exposure_history=dict(root=str(W / 'exposure_history'), anchors=[str(B / 'exposure_history_anchor.json')], expected=CO.load_json(B / 'exposure_history_anchor.json')),
            pilot_teacher=dict(stage=None, namespace='a6_pilot_v1', role='development_render_diagnostic', source=src, crop_root=str(P / 'crops'), expected_crops=20, exposure_entry='pilot_a2_1b0c24cd30222a20',
                               teacher=teacher, d3_recipe=f(d3r), d3_generation=dict(path=str(D3), source_manifest_sha256=CO.sha(D3 / 'source_manifest.json')), accepted_binding=f(DB / 'd1a/teacher/binding.json'),
                               forecast=dict(bytes_per_image=float(measure['bytes_per_image']), source=str(DB / 'd1a/teacher/measure/measure.json')),
                               camera_diagnostic=dict(seed=20261026, effective=dict(EF.DEFAULTS), pairs='same-face view pairs of the two captures at each Apple setting', baseline_m=[2.0, 15.0], reading='TA: c = -R^T t, azimuth = bearing(A->B) - atan2(c_x, c_z)'),
                               gpu_released=False, bind_record=f(a.bind_record) if a.bind_record else None, preflight_record=f(a.preflight_record) if a.preflight_record else None, parity_record=f(a.parity_record) if a.parity_record else None,
                               authorization=dict(reviews={r: CO.sha(W / f'reviews/{r}/review.md') for r in ('a6', 'a7') if (W / f'reviews/{r}/review.md').exists()}, released='CPU: bind, camera_diagnostic, preflight; GPU parity / extract NOT released (execution only through a reviewed execution recipe)'),
                               out_root=str(B / f'{a.tag}_pilot_teacher')))
for st in a.stages.split(','):
    r = json.loads(json.dumps(base)); r['pilot_teacher']['stage'] = st
    if st != 'bind' and not a.bind_record: sys.exit(f'refused: stage {st} needs --bind-record')
    if st in ('parity', 'extract') and not a.preflight_record: sys.exit(f'refused: stage {st} needs --preflight-record')
    p = out / f'acquisition_recipe_{a.tag}_pilot_{st}.json'
    if p.exists(): sys.exit(f'refused: {p} exists (recipes are written once)')
    CO.save_json(p, r); print(p.name, CO.sha(p))
