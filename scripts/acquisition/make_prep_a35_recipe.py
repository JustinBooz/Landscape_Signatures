#!/usr/bin/env python3
"""Write the prep_a35 recipe (a35; Codex a34 review). Metadata and existing teacher rows only.

Pins:
  * the m6 consumer manifest files (through the m6 manifest digest);
  * the accepted records: a34 routing / census (route v2, the camera-ready pool), a14 closure groups, a19 G2-V order;
  * the camera-lane qualification as a19 used it: native pins, accepted extension, images ledger, level limit;
  * the m6 campaign review's forbidden capture sets and the Mapillary grouping / raw returned metadata;
  * the verified teacher bundle (manifest, index), the d3 recipe (qualification rules), the existing SIFT feature stores;
  * the exposure history and the role allocation register at their current states.
Absolute pins only.

  make_prep_a35_recipe.py --out acquisition_recipe_a35_prep.json"""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, dev_allocation_v2 as DA
from encounter_field.common import BUNDLE, BUNDLE_INDEX

W, B = CO.WORK, CO.BULK; MREC = CO.WORK.parents[0] / 'predictive_landscape_metadata_recovery_20261027'


def pin_record(gen, rel, record, stage):
    g = W / 'generations' / gen; return dict(generation=str(g), manifest_sha256=CO.sha(g / 'source_manifest.json'), frozen_record=rel, record=str(record), stage=stage)


def pin_file(p): p = Path(p).resolve(); return dict(path=str(p), sha256=CO.sha(p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    r34 = CO.load_json(W / 'acquisition_recipe_a34_prep.json'); p34 = r34['prep34']; e33 = CO.load_json(W / 'acquisition_recipe_a33_g2dx2_execution.json')
    h = copy.deepcopy(r34['exposure_history']); H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); h['expected'] = H.state()
    finally: H.__exit__()
    al = copy.deepcopy(p34['allocation_register']); st, s, ents = DA.peek(al); al['expected'] = s
    rec = dict(prep_a34=pin_record('a34', 'outputs/prep_a34/prep_a34.json', B / 'a34_prep2/prep_a34/prep_a34.json', 'prep_a34'), prep_a14=p34['records']['prep_a14'], prep_a19=p34['records']['prep_a19'])
    files = {k: p34['files'][k] for k in ('forbidden_sets', 'mapillary_grouping', 'mapillary_returned')}
    d3 = dict(generation=e33['d3']['generation'], source_manifest_sha256=e33['d3']['source_manifest_sha256'], recipe='config/data_recipe_d3.json')
    stores = dict(t1=str(B / 'a11_native_te/native_te/features'), t1b=str(B / 'a15_t1b_front/t1b_front/features'), a8=str(B / 'a8_pilot_teacher/pilot_camera_diagnostic/features'), g2dx2=str(B / 'a33_g2dx2/g2dx2/features'))
    params = dict(crop_px=518, r4_offset=300000, link_radius_m=float(e33['g2dx2']['exposure_link_radius_m']), g2v_held_cap=586, g2v_buffer=100, seed=20261029, collate_chunk=32, events=dict(max_gap_s=60.0, max_step_m=100.0))
    r = dict(schema='acquisition-recipe-v1', revision='a35', written=CO.now(), review=pin_file(W / 'reviews/a34/review.md'), m6=copy.deepcopy(r34['m6']), exposure_history=h,
             prep35=dict(records=rec, files=files, qualification=copy.deepcopy(p34['qualification']), bundle=dict(manifest=pin_file(BUNDLE / 'manifest.json'), index=pin_file(BUNDLE_INDEX)), d3=d3, feature_stores=stores,
                         exposure_history=h, allocation_register=al, params=params),
             statement='prep_a35: qualified-camera consumer adapter v1 with query / admission / collation parity on the routed camera-ready pool, the local correspondence tranche scope, corrected scenarios, event evidence v2 and the non-overlap specification; existing records and teacher rows only; no pixel, request, GPU, fitting, evaluation or registration')
    CO.save_json(out, r); print(out, CO.sha(out))


if __name__ == '__main__': main()
