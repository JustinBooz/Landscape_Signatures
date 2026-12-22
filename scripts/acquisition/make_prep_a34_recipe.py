#!/usr/bin/env python3
"""Write the prep_a34 recipe (a34; Codex a33 review). Metadata only.

Pins:
  * the m6 consumer manifest files (through the m6 manifest digest);
  * the accepted records: a14 closure groups, a18 P3 pairs / inventory, a19 G2-V order, a33 G2-DX2 matches, a11 event evidence;
  * the camera-lane qualification as a19 used it: native pins, accepted extension, images ledger, level limit;
  * the review evidence (routing_repro.json), the m6 campaign review's forbidden capture sets, and the Mapillary grouping / returned metadata;
  * the exposure history and the role allocation register at their current states.
Absolute pins only.

  make_prep_a34_recipe.py --out acquisition_recipe_a34_prep.json"""
import argparse, copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, dev_allocation_v2 as DA

W, B = CO.WORK, CO.BULK; MREC = CO.WORK.parents[0] / 'predictive_landscape_metadata_recovery_20261027'


def pin_record(gen, rel, record, stage):
    g = W / 'generations' / gen; return dict(generation=str(g), manifest_sha256=CO.sha(g / 'source_manifest.json'), frozen_record=rel, record=str(record), stage=stage)


def pin_file(p): p = Path(p).resolve(); return dict(path=str(p), sha256=CO.sha(p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    r19 = CO.load_json(W / 'acquisition_recipe_a19_prep.json'); p19 = r19['prep19']; e33 = CO.load_json(W / 'acquisition_recipe_a33_g2dx2_execution.json'); e30 = CO.load_json(W / 'acquisition_recipe_a30_g2d2_execution.json')
    h = copy.deepcopy(e33['exposure_history']); H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); h['expected'] = H.state()
    finally: H.__exit__()
    al = dict(root=e30['g2']['allocation']['root'], anchors=e30['g2']['allocation']['anchors'], expected=dict(events=0, head=EX.GENESIS)); st, s, ents = DA.peek(al); al['expected'] = s
    m6 = {k: f'outputs/consumer_bridge/manifest/{k}.parquet' for k in ('captures', 'views', 'pairs', 'ordered_pairs')}; m6.update(protocols='outputs/consumer_bridge/manifest/protocols.json', record_evidence='outputs/source_integration/record_evidence.parquet', preflight='outputs/consumer_bridge/preflight.json', principal_items='outputs/consumer_bridge/principal_items.parquet')
    rec = dict(prep_a14=pin_record('a14', 'outputs/prep_a14/prep_a14.json', B / 'a14/prep_a14/prep_a14.json', 'prep_a14'), prep_a18=pin_record('a18', 'outputs/prep_a18/prep_a18.json', B / 'a18/prep_a18/prep_a18.json', 'prep_a18'),
               prep_a19=pin_record('a19', 'outputs/prep_a19/prep_a19.json', B / 'a19/prep_a19/prep_a19.json', 'prep_a19'), g2dx2=pin_record('a33', 'outputs/g2dx2/g2dx2.json', B / 'a33_g2dx2/g2dx2/g2dx2.json', 'g2dx2'),
               gap_plan=pin_record('a11', 'outputs/gap_plan/gap_plan.json', B / 'a11/gap_plan/gap_plan.json', 'gap_plan'))
    files = dict(forbidden_sets=pin_file(MREC / 'reviews/m6/campaigns/expected_forbidden_capture_sets.json'), routing_repro=pin_file(W / 'reviews/a33/routing_repro.json'), completion_route=pin_file(W / 'reviews/a33/completion_route.md'),
                 mapillary_grouping=pin_file(MREC / 'reviews/sidecar_recheck_20261027/campaigns/candidate_capture_grouping.parquet'), mapillary_returned=pin_file(MREC / 'generations/m3/outputs/provider_mapillary/mapillary_returned_metadata.parquet'))
    params = dict(setting_radius_m=5.0, r4_offset=300000, g2v_held_cap=586, g2v_buffer=100, similar_dates_days=31.0, strictness_inliers=[15, 20, 30, 40],
                  events=dict(max_gap_s=60.0, max_step_m=100.0, grid_gap_s=[10.0, 30.0, 60.0, 300.0, 3600.0], grid_step_m=[25.0, 100.0, 500.0]),
                  sizing=dict(deltas=[0.2, 0.3, 0.5, 0.8], rhos=[0.0, 0.1, 0.3, 0.5], settings_per_campaign=[1, 2, 4, 10], alpha=0.05, power=0.8, evaluation_sizes=[[10, 2], [20, 4], [40, 4], [80, 4], [160, 4]], target_settings=[20, 41, 100], new_pairs_per_setting=[1, 2, 4]))
    r = dict(schema='acquisition-recipe-v1', revision='a34', written=CO.now(), review=pin_file(W / 'reviews/a33/review.md'), m6=dict(consume=m6), exposure_history=h,
             prep34=dict(records=rec, files=files, qualification=dict(native=p19['qualification']['native'], images_ledger=p19['files']['images_ledger'], level_limit_deg=p19['level_limit_deg'], accepted_extension=p19['accepted_extension']), allocation_register=al, params=params),
             statement='prep_a34: supply census, purpose-specific principal routing (v2) with the actual consumer admission, Mapillary event-evidence audit, sizing arithmetic and matching strictness; existing records only; no pixel, request, GPU, fitting, evaluation or registration')
    CO.save_json(out, r); print(out, CO.sha(out))


if __name__ == '__main__': main()
