#!/usr/bin/env python3
"""Write the a11 native_te BASE recipe (stage 'preflight', pixels_released false): the frozen a10 T1 membership (generation a10), the reviewed membership
and dependence-unit digests, the a1 r3 native_camera record (generation a1), the m6 captures, the d3 thresholds, the images ledger, the CURRENT
exposure-history state and the resources. The execution recipe is made later, after review, by make_native_te_execution_recipe.py.

  make_native_te_recipe.py --out acquisition_recipe_a11_native_te.json"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX

W, B = CO.WORK, CO.BULK; REPO = CO.SOURCE_ROOT
A10 = (W / 'generations/a10', '157c871b56fa7d3b9b4e405703f392fb947aabeefd2ef73647de4df2a82bd416'); A1 = (W / 'generations/a1', '3909eb8469dd730febc82817651bc2c40a9413f8720c1964222c20bff6d02f8d')
D3 = (REPO / 'v2_data/predictive_landscape_data_20261026/generations/d3', '5b52112ff3e8cd6b6f138dccd30405ee58d2d5847aa098789f9a09ebd0696953')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    for g, h in (A10, A1):
        if CO.sha(g / 'source_manifest.json') != h: sys.exit(f'refused: {g} manifest changed')
    plan = dict(generation=str(A10[0]), manifest_sha256=A10[1], frozen_record='outputs/gap_plan/gap_plan.json', record=str(B / 'a10/gap_plan/gap_plan.json'), stage='gap_plan')
    if CO.load_json(A10[0] / 'source_manifest.json')['files'][plan['frozen_record']] != CO.sha(plan['record']): sys.exit('refused: the a10 plan record differs from its frozen copy')
    tr = CO.load_json(A10[0] / 'outputs/gap_plan/tranche_proposal.json')['smallest_useful_next_tranche']; gpr = CO.load_json(A10[0] / 'config/acquisition_recipe_a10_gap_plan.json')
    d3 = CO.load_json(D3[0] / 'config/data_recipe_d3.json')['camera']
    h = gpr['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); st = H.state()
    finally: H.__exit__()
    r = dict(schema='a11-native-te-recipe-v1', revision='a11', written=CO.now(), review=dict(path=str(W / 'reviews/a10/review.md'), sha256=CO.sha(W / 'reviews/a10/review.md')),
             m6=dict(consume=dict(captures='outputs/consumer_bridge/manifest/captures.parquet')), d3=dict(generation=str(D3[0]), source_manifest_sha256=D3[1], recipe='config/data_recipe_d3.json'),
             exposure_history=dict(root=h['root'], anchors=h['anchors'], expected=st),
             native_te=dict(stage='preflight', pixels_released=False, plan=plan, expected=dict(membership_digest=tr['membership_digest'], dependence_units_digest=tr['dependence_units_digest'], views=tr['views'], captures=tr['captures']),
                            native_camera=gpr['gap_plan']['inputs']['native_camera'], files=dict(images_ledger=gpr['gap_plan']['files']['images_ledger']), faces=[0, 2], thresholds=d3['tilt'], exposure_link_radius_m=float(gpr['gap_plan']['exposure_link_radius_m']),
                            domain='2021 native Apple rig, own native archive sidecar (resolve == metadata), crop_version 2 / fov_capped; qualification restricted to the T1 capture days',
                            workers=4, resources=dict(bulk_root=str(B), min_free_gib=150, forecast_bytes=int(tr['feature_store_bytes_forecast']), history_lock_timeout_s=60),
                            statement='base recipe: preflight only (no exposure, no pixel); the run needs Codex release and an execution recipe from make_native_te_execution_recipe.py differing only in stage / pixels_released / reviewed_base / preflight_record'))
    CO.save_json(out, r); print(out, CO.sha(out))


if __name__ == '__main__': main()
