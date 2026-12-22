#!/usr/bin/env python3
"""Write the preflight-only pano_tranche_v2 recipe (a37; Codex a36 review; derived from make_pano_tranche_recipe.py, which stays unchanged), and with
--release its execution recipe (the release fields only: stage / pixels_released / reviewed_base / preflight_record). Pins (absolute):
  * the m6 consumer manifest, the accepted a34 routing (route v2), the a14 closure groups and the a19 G2-V order;
  * the reviewer's a35 snapshot: plan_pins.json and the pinned pilot scope / scope summary / inventory, the m6 forbidden capture sets, the m4 Apple
    camera template (side_camera_convention.json) and reference ray model (rays.py);
  * the images ledger, the verified teacher bundle (manifest, index), the d3 recipe (qualification rules, effective support);
  * the renderer (scripts/archive_ingestion/reproject_fix.py) and the installed equilib version / files, the renderer-derived layouts, the frozen
    feature binding, the pano-align-v2 parameters (v1 rules + the frozen r4 depth numbers), the exposure history and role allocation register states;
  * expected digests of scope / roles / views / items / units / protected units / parameters, computed by the same context code (check=False).

The same scope / roles / views / items / holds as a36 (only the code and parameter identity changes).

  make_pano_tranche_v2_recipe.py --out acquisition_recipe_a37_pano.json
  make_pano_tranche_v2_recipe.py --out acquisition_recipe_a37_pano_execution.json --release acquisition_recipe_a37_pano.json --preflight-record <BULK>/a37_pano/pano_preflight2/pano_preflight2.json
The execution recipe is written for review; writing it executes nothing."""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, dev_allocation_v2 as DA, pano_align_v2 as PA, pano_layouts as PL, pano_tranche_v2 as PT
from encounter_data import camera as CM
from encounter_field.common import BUNDLE, BUNDLE_INDEX

W = CO.WORK; MREC = W.parents[0] / 'predictive_landscape_metadata_recovery_20261027'


def pin_file(p): p = Path(p).resolve(); return dict(path=str(p), sha256=CO.sha(p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--release'); ap.add_argument('--preflight-record'); a = ap.parse_args(); out = W / a.out
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    if a.release:
        bp = W / a.release; base = CO.load_json(bp); pr = Path(a.preflight_record).resolve(); rec = CO.load_json(pr)
        if base['pano'].get('stage') != 'preflight' or base['pano'].get('pixels_released') is not False: raise SystemExit('refused: the base is not a preflight-only recipe')
        if rec['receipt']['stage'] != PT.S_PRE.name or rec['recipe_sha256'] != CO.sha(bp) or not CO.load_json(pr.parent / rec['receipt']['outputs']['preflight']['path'])['passed']: raise SystemExit('refused: the preflight record is not a passed preflight of this base')
        ex = copy.deepcopy(base); ex['pano'].update(stage='run', pixels_released=True, reviewed_base=pin_file(bp), preflight_record=pin_file(pr))
        if PT.recipe_core(ex) != PT.recipe_core(base): raise SystemExit('refused: the execution recipe would differ beyond the release fields')
        CO.save_json(out, ex); print(out, CO.sha(out)); return
    r35 = CO.load_json(W / 'acquisition_recipe_a35_prep.json') if (W / 'acquisition_recipe_a35_prep.json').exists() else None
    r34 = CO.load_json(W / 'acquisition_recipe_a34_prep.json'); p34 = r34['prep34']; e33 = CO.load_json(W / 'acquisition_recipe_a33_g2dx2_execution.json')
    h = copy.deepcopy(r34['exposure_history']); H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); h['expected'] = H.state()
    finally: H.__exit__()
    al = copy.deepcopy(p34['allocation_register']); st, s, ents = DA.peek(al); al['expected'] = s
    g34 = W / 'generations/a34'; rec = dict(prep_a34=dict(generation=str(g34), manifest_sha256=CO.sha(g34 / 'source_manifest.json'), frozen_record='outputs/prep_a34/prep_a34.json', record=str(CO.BULK / 'a34_prep2/prep_a34/prep_a34.json'), stage='prep_a34'),
                                            prep_a14=p34['records']['prep_a14'], prep_a19=p34['records']['prep_a19'])
    R35 = W / 'reviews/a35'; m4 = MREC / 'generations/m4'
    files = dict(plan_pins=pin_file(R35 / 'plan_pins.json'), scope_parquet=pin_file(R35 / 'a35_panorama_pilot_scope.parquet'), scope_json=pin_file(R35 / 'a35_panorama_pilot_scope.json'), inventory=pin_file(R35 / 'a35_panorama_inventory.json'),
                 forbidden_sets=p34['files']['forbidden_sets'], m4_side_camera=pin_file(m4 / 'outputs/crop_provenance/side_camera_convention.json'), m4_rays=pin_file(m4 / 'source/graph_pipeline/attention_lane/crop_provenance/rays.py'))
    sc = CO.load_json(R35 / 'a35_panorama_pilot_scope.json'); rid = PL.renderer_identity(); lay = PL.derive()
    params = dict(align=dict(PA.PARAMS), seed=20261029, link_radius_m=float(e33['g2dx2']['exposure_link_radius_m']), g2v_held_cap=586, g2v_buffer=100, r4_offset=300000, crop_px=518, workers=4, chunk_pairs=25, lock_timeout_s=60.0,
                  selection=dict(seed='a35-panorama-pilot-20261029', quotas=sc['rule']['quotas']))
    resources = dict(caps=dict(cpu_seconds=3600.0, wall_seconds=3600.0, storage_bytes=4 * 2 ** 30, max_attempts=3), ram_gate_gib=6,
                     cost_basis=dict(production_cpu_s_per_crop=round(65.5 / 800, 5), feature_bytes_per_crop=131862, output_bytes_per_pair=200000, alignment_safety_factor=3.0, source='a33 measured production (65.5 CPU-s and 105.5 MB for 800 stored crops); alignment measured on a synthetic full-ring pair at preflight'))
    g = dict(stage='preflight', pixels_released=False, records=rec, files=files, images_ledger=p34['qualification']['images_ledger'], bundle=dict(manifest=pin_file(BUNDLE / 'manifest.json'), index=pin_file(BUNDLE_INDEX)),
             renderer={k: rid[k] for k in ('renderer_sha256', 'equilib_version', 'equilib_files')}, layouts_expected=dict(google={k: round(v['azimuth_deg'], 6) for k, v in lay['google'].items()}, apple_template_deg=dict(PA.APPLE_TEMPLATE_DEG)),
             d3=dict(generation=e33['d3']['generation'], source_manifest_sha256=e33['d3']['source_manifest_sha256'], recipe='config/data_recipe_d3.json'), allocation_register=al, feature_binding_sha256=CM.feature_binding()['sha256'], params=params, resources=resources)
    r = dict(schema='acquisition-recipe-v1', revision='a37', written=CO.now(), review=pin_file(W / 'reviews/a36/review.md'), request=pin_file(W / 'reviews/a36/request_a37.txt'), m6=copy.deepcopy(r34['m6']), exposure_history=h, pano=g,
             statement='pano tranche v2 (a37): panorama-first alignment (pano-align-v2: valid-cheirality inliers, pooled-pose depth check) of the reviewed 185-pair / 175-setting pilot; this recipe is preflight-only (no pixel); a run needs the reviewed execution recipe (release fields only)')
    ctx = PT.context(r, check=False); g['expected'] = ctx['summary']
    CO.save_json(out, r); print(out, CO.sha(out)); print(ctx['summary'])


if __name__ == '__main__': main()
