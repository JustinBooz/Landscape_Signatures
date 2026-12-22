#!/usr/bin/env python3
"""Write the a10 gap_plan recipe (CPU planning only). Every input is pinned to its accepted generation (a1 / a3 / a9 manifests), the m6 / d3 manifests, the
images ledger, the CURRENT exposure-history state and the CURRENT states of both authorization ledgers (read-only). Selection, ordering and forecast
rules are registered here, before the plan's outputs exist.

  make_gap_plan_recipe.py --out acquisition_recipe_a10_gap_plan.json [--revision a11]   # a11: the A10-P1 corrected planning outputs (same pins)"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, screen_budget as SB

W, B = CO.WORK, CO.BULK; REPO = CO.SOURCE_ROOT
GEN = dict(a1=(W / 'generations/a1', '3909eb8469dd730febc82817651bc2c40a9413f8720c1964222c20bff6d02f8d'), a3=(W / 'generations/a3', '027050dda8fdf142d7dba1fe5fdf6dd67c32395664e82d20e588a14d86c85ce3'), a9=(W / 'generations/a9', '22cbc893a7cfe72b0607b1695ff29f41dba2d36e551fc44cdc8b026f4ef763cf'))
INPUTS = dict(settings_plan=('a1', 'settings_plan', B / 'a1/settings_plan/settings_plan.json'), provider_screen=('a3', 'provider_screen', B / 'a3/provider_screen/provider_screen.json'), native_panel=('a1', 'native_panel', B / 'a1/native_panel/native_panel.json'),
              native_camera=('a1', 'native_camera', B / 'a1_camera_r3/native_camera/native_camera.json'), pilot_bind=('a9', 'pilot_bind', B / 'a8_pilot_teacher/pilot_bind/pilot_bind.json'), pilot_extract=('a9', 'pilot_extract', B / 'a8_pilot_teacher/pilot_extract/pilot_extract.json'))
D3 = (REPO / 'v2_data/predictive_landscape_data_20261026/generations/d3', '5b52112ff3e8cd6b6f138dccd30405ee58d2d5847aa098789f9a09ebd0696953')
ROUTE_ORDER = {'apple_2021_rig_campaign_window_rendering_path_unverified': 0, 'apple_later_camera_unqualified': 1, 'mapillary_recorded_compass_unvalidated_perspective': 2, 'mapillary_recorded_compass_unvalidated': 2, 'panoramax_recorded_azimuth_unvalidated': 2,
               'google_provider_orientation_unvalidated': 3, 'apple_ledger_heading_only': 4, 'mapillary_ledger_without_camera_fields': 5, 'bing_existing_metadata_only_no_redownload': 6, 'none': 7}
ROUTE_PREREQ = {'apple_2021_rig_campaign_window_rendering_path_unverified': 'native 2021 face qualification (T1) + a validated remote rendering path (recorded values equal the corpus; rendering unverified)',
                'apple_later_camera_unqualified': 'a later-camera validation on a fresh later population (d2 later tilt validation failed; selector exhausted)',
                'mapillary_recorded_compass_unvalidated_perspective': 'a registered Mapillary perspective camera validation (recorded compass; pitch / roll only SfM-computed)', 'mapillary_recorded_compass_unvalidated': 'a registered Mapillary camera validation',
                'panoramax_recorded_azimuth_unvalidated': 'a registered Panoramax camera validation (recorded azimuth only)', 'google_provider_orientation_unvalidated': 'exact-id Google orientation + a Google validation against a qualified reference face (after T1)',
                'apple_ledger_heading_only': 'own pitch / roll (exact-id Apple metadata) + native face qualification', 'mapillary_ledger_without_camera_fields': 'camera fields (exact-id Mapillary metadata) + a registered validation'}


def pin(gen, stage, rec):
    g, h = GEN[gen]; rel = f'outputs/{"native_camera" if stage == "native_camera" else stage}/{stage}.json'
    man = CO.load_json(g / 'source_manifest.json')['files']
    if man.get(rel) != CO.sha(rec): sys.exit(f'refused: {rec} is not the record frozen in {gen} ({rel})')
    return dict(generation=str(g), manifest_sha256=h, frozen_record=rel, record=str(rec), stage=stage)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--revision', default='a10'); a = ap.parse_args()
    out = W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    for g, (p, h) in GEN.items():
        if CO.sha(p / 'source_manifest.json') != h: sys.exit(f'refused: {g} manifest changed')
    a8 = CO.load_json(W / 'acquisition_recipe_a8_pilot_extract_execution.json'); eh = dict(root=a8['exposure_history']['root'], anchors=a8['exposure_history']['anchors'])
    H = EX.History(eh['root'], eh['anchors']); H.__enter__()
    try: H.load(); eh['expected'] = H.state()
    finally: H.__exit__()
    lr = {}
    for k, rp, sec in (('authorization', W / 'acquisition_recipe_a5_refresh_execution.json', 'provider_screen'), ('image', W / 'acquisition_recipe_a6_pilot_fetch_execution.json', 'image_pilot')):
        r = CO.load_json(rp); cfg = r[sec]; x = r if sec == 'provider_screen' else {'provider_screen': dict(authorization=cfg['authorization'], caps=cfg['caps'], ledger=cfg['ledger'])}
        with SB.ledger_for(x) as L: lr[k] = dict(recipe=dict(path=str(rp), sha256=CO.sha(rp)), expected_state=L.state())
    panel = CO.load_json(W / 'acquisition_recipe_a1_panel.json'); f1 = B / 'a1/native_camera'
    fm = CO.load_json(f1 / 'superseded_first_scoring/features_manifest.json'); fr = CO.load_json(f1 / 'superseded_first_scoring/native_camera.json')
    fbytes = sum(p.stat().st_size for p in (f1 / 'features').glob('features_*')); nviews = int(fm['produced'])
    r = dict(schema='a10-gap-plan-recipe-v1', revision=a.revision, written=CO.now(),
             handoff=dict(governing=dict(path='v2/predictive_landscape_targeted_acquisition_20261028.md', sha256=CO.sha(REPO / 'v2/predictive_landscape_targeted_acquisition_20261028.md')), guidance=dict(path=str(W / 'reviews/cohort_planning/handoff_guidance.md'), sha256=CO.sha(W / 'reviews/cohort_planning/handoff_guidance.md')),
                          review=dict(path=str(W / 'reviews/a9/review.md'), sha256=CO.sha(W / 'reviews/a9/review.md'))),
             m6=dict(consume=dict(captures='outputs/consumer_bridge/manifest/captures.parquet', views='outputs/consumer_bridge/manifest/views.parquet', records='outputs/source_integration/record_evidence.parquet', closure='outputs/source_integration/closure_captures.parquet',
                                  ordered_pairs='outputs/consumer_bridge/manifest/ordered_pairs.parquet', protocols='outputs/consumer_bridge/manifest/protocols.json', preflight='outputs/consumer_bridge/preflight.json', principal_items='outputs/consumer_bridge/principal_items.parquet')),
             d3=dict(generation=str(D3[0]), source_manifest_sha256=D3[1], recipe='config/data_recipe_d3.json'), exposure_history=eh,
             gap_plan=dict(inputs={k: pin(*v) for k, v in INPUTS.items()}, files=dict(images_ledger=panel['files']['images_ledger']), ledgers=lr,
                           exposure_link_radius_m=float(panel['panel']['pair_max_m']), pair_min_m=float(panel['panel']['pair_min_m']), pair_max_m=float(panel['panel']['pair_max_m']),
                           selection=dict(max_per_setting=6, seed=20261028, resolvable_reasons=['own_pitch_roll_not_in_existing_metadata', 'missing_provider_orientation', 'camera_fields_not_in_existing_metadata', 'missing_recorded_heading', 'possibly_defaulted_heading_zero', 'contributor_identity_unresolved'],
                                          blocked_reasons=['protocol_conflict', 'component_role_conflict', 'linked_accepted_component_quarantined'], no_route_reasons=['bing_outside_first_pilot'],
                                          heading_reasons=['missing_recorded_heading', 'missing_provider_orientation', 'possibly_defaulted_heading_zero'], heading_in_provider_contract=dict(apple=True, google=True, mapillary=True, panoramax=True, bing=True, flickr=False, gbif=False, commons=False), route_order=ROUTE_ORDER, route_prerequisite=ROUTE_PREREQ,
                                          time_precision_order={'ms': 0, 'second': 1, 'day': 2, 'month': 3, 'year': 4, 'circa': 5, 'unknown granularity': 5},
                                          rule='per setting: admitted, then metadata-resolvable new captures (exposed pilot captures, existing corpus captures, protection-blocked, duplicate, no-route candidates and candidates whose provider record has no heading field (flickr, gbif, commons) are never selected); ranked by camera route (the order of existing validation evidence: 2021 rig > later Apple > recorded-compass sources > Google relative face > ledger heading only > no route), recorded own camera fields, capture-time precision, distance to the setting, then sha256(seed | capture key); at most six'),
                           t1=dict(faces=[0, 2], pass_probability=0.95, max_captures=700, group_link_m=float(panel['panel']['pair_max_m']), seed=int(panel['panel']['seed']), bootstrap=dict(reps=2000, seed=20261028),
                                   forecast=dict(feature_bytes_per_view=int(round(fbytes / nviews)), seconds_per_view=round(float(fr['seconds']) / nviews, 4), basis=f'a1 fresh native production: {nviews} views, {fbytes} feature bytes, {fr["seconds"]} s (features + matching)'),
                                   statement='seed = the registered a1 panel seed: T1 continues the frozen a1 group order over the groups that are still fresh'),
                           continuity=dict(max_gap_s=2.0, max_step_m=40.0, statement='diagnostic continuity chains only (inferred, provisional)'),
                           storage_policy=dict(bulk_additional_gib_max=100, bulk_min_free_gib=150, home_metadata_max_gib=2),
                           statement='CPU metadata planning (Codex a9 review): no pixel, no network, no GPU, no exposure; the tranche it proposes is executed only after review'))
    CO.save_json(out, r); print(out, CO.sha(out))


if __name__ == '__main__': main()
