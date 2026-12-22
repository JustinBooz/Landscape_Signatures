#!/usr/bin/env python3
"""Write the a21 prep recipe (Codex a20 review; metadata-only preparation of the G2-DX / G2-P review package from the executed G2-D outcome).

Binds:
  * the executed G2-D run record and its execution recipe;
  * the frozen a14 prep record (T1b groups) and the frozen a19 prep record (parity candidates);
  * m6, d3, the images ledger (from the frozen a19 recipe);
  * the exposure history at its current state;
  * the measured cost evidence;
  * the a19 parity caps (from the frozen a19 G2 plan).
Nothing is retyped except the CPU worker counts.

  make_prep_a21_recipe.py --out acquisition_recipe_a21_prep.json"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX

W, B = CO.WORK, CO.BULK; G19 = W / 'generations/a19'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = Path(a.out) if Path(a.out).is_absolute() else W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    r19 = CO.load_json(G19 / 'config/acquisition_recipe_a19_prep.json'); man = CO.load_json(G19 / 'source_manifest.json')['files']; plan19 = CO.load_json(G19 / 'outputs/prep_a19/g2_plan.json'); cost = CO.load_json(W / 'a15_t1b_cost_evidence.json')
    h = r19['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); st = H.state()
    finally: H.__exit__()
    rr = B / 'a21_g2d/g2_refresh/g2_refresh.json'; ex = W / 'acquisition_recipe_a21_g2_d_execution.json'; pc = plan19['phases']['G2_P']['caps']
    r = dict(schema='a21-prep-recipe-v1', revision='a21', written=CO.now(), review=dict(path=str(W / 'reviews/a20/review.md'), sha256=CO.sha(W / 'reviews/a20/review.md')), m6=r19['m6'], d3=r19['d3'], exposure_history=dict(root=h['root'], anchors=h['anchors'], expected=st),
             prep21=dict(g2d=dict(run_record=dict(path=str(rr), sha256=CO.sha(rr)), execution_recipe=dict(path=str(ex), sha256=CO.sha(ex))), prep_a14=r19['prep19']['inputs']['prep_a14'],
                         prep_a19=dict(generation=str(G19), manifest_sha256=CO.sha(G19 / 'source_manifest.json'), frozen_record='outputs/prep_a19/prep_a19.json', record=str(B / 'a19/prep_a19/prep_a19.json'), stage='prep_a19'),
                         images_ledger=r19['prep19']['files']['images_ledger'], pair_min_m=r19['prep19']['g2']['pair_min_m'], pair_max_m=r19['prep19']['g2']['pair_max_m'], exposure_link_radius_m=r19['prep19']['exposure_link_radius_m'], workers=4, match_workers=4,
                         resources=dict(bulk_root=str(B), min_free_gib=150, forecast_bytes=200 * 2 ** 20, ram_gate=dict(need_gib=8),
                                        cost=dict(producer_seconds_per_view=cost['producer']['seconds_per_view'], match_seconds_per_pair_max=cost['match_seconds_per_pair_max'], producer_peak_rss_gib=cost['producer']['child_peak_rss_gib'], match_peak_rss_gib_per_worker=cost['match_peak_rss_gib_single_process'], driver_rss_gib=cost['driver_rss_gib_before_matching'],
                                                  basis='a15 cost evidence (synthetic; real T1 producer 0.0227 s / view); forecasts, never thresholds')),
                         parity=dict(max_tiles_per_panorama=pc['max_tiles_per_panorama'], max_tile_bytes=pc['max_tile_bytes'], max_total_bytes=pc['max_total_bytes'], max_requests=pc['max_requests'])),
             statement='metadata-only preparation (Codex a20 review): no pixel, no tile, no request, no exposure or authorization registration; the executors themselves are not run')
    CO.save_json(out, r); print(out, CO.sha(out))


if __name__ == '__main__': main()
