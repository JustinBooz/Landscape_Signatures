#!/usr/bin/env python3
"""Write the a15 T1b front adapter BASE recipe (stage 'preflight', pixels_released false).

The recipe binds:
  * the a14 prep record frozen in generations/a14 (membership, proposal, reservation);
  * the a1 native_camera record (the fixed reading), m6, d3 and the images ledger;
  * the synthetic cost evidence;
  * the current exposure-history state.
Every exact identity is recomputed here from metadata by the stage's own functions and must equal the a14 proposal:
  * membership digest, views / captures / groups;
  * reserved-capture digest and count;
  * dependence units of the whole reservation;
  * the exact pair list.
Thresholds are copied from d3 and the reading from the a1 record, never retyped.

  make_t1b_front_recipe.py --out acquisition_recipe_a15_t1b_front.json --cost-evidence a15_t1b_cost_evidence.json"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, native_te as NT, t1b_front as TB

W, B = CO.WORK, CO.BULK
A14 = (W / 'generations/a14', '303d2bdc9596c264552c54a3ff6211e785f4c0ed3f67b5696bb81c6fb86b07cf')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cost-evidence', required=True); a = ap.parse_args(); out = W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    r14 = CO.load_json(A14[0] / 'config/acquisition_recipe_a14_prep.json'); r11 = CO.load_json(W / 'acquisition_recipe_a11_native_te.json'); ce = W / a.cost_evidence; cost = CO.load_json(ce)
    if not cost.get('synthetic_only') or cost.get('corpus_pixels_read') != 0: sys.exit('refused: the cost evidence must be synthetic-only')
    prep = dict(generation=str(A14[0]), manifest_sha256=A14[1], frozen_record='outputs/prep_a14/prep_a14.json', record=str(B / 'a14/prep_a14/prep_a14.json'), stage='prep_a14')
    paths, _ = NT.accepted_record(prep, 'prep_a14'); prop = CO.load_json(paths['t1b_proposal'])['registered_rule']; m = prop['membership']
    h = r14['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); st = H.state()
    finally: H.__exit__()
    led = r14['prep']['files']['images_ledger']; expected = dict(membership_digest=m['digest'], reserved_captures_digest=m['reserved_captures_digest'], views=m['views'], read_captures=m['read_captures'], groups=m['reserved_groups'], reserved_captures=m['reserved_captures'], pairs=prop['allocation']['reached']['ta_pair_instances']['front'])
    T = TB.membership(paths['t1b_membership'], expected, led['path']); R = TB.reservation(paths['closure_groups'], T, expected)
    m6cap = CO.M6 / r14['m6']['consume']['captures']; closure, _ = NT.closure_of(m6cap, r14['prep']['exposure_link_radius_m'])
    rule = dict(min_m=2.0, max_m=15.0, same_group=True, same_face=True, positions='m6 capture e / n (equal to the view camera positions)')
    P = TB.pairs_of(T, m6cap, rule)
    if len(P) != expected['pairs']: sys.exit(f'refused: {len(P)} pairs recomputed, the a14 proposal names {expected["pairs"]}')
    expected.update(dependence_units_digest=CO.digest(TB.units_of(R, m6cap, closure)), pairs_digest=TB.pairs_digest(P))
    d3 = CO.load_json(Path(r14['d3']['generation']) / r14['d3']['recipe'])['camera']; a1rec = r11['native_te']['native_camera']; a1 = NT.accepted_record(a1rec, 'native_camera')[0]; reading = CO.load_json(a1['results'])['hypothesis']['reading']
    dom = {k: sorted({None if (isinstance(v, float) and v != v) else (int(v) if k in ('crop_version', 'stored_width') else v) for v in T[c]}) for k, c in (('route', 'apple_sidecar_source'), ('generation', 'generation'), ('crop_version', 'crop_version'), ('fov_variant', 'fov_variant'), ('stored_width', 'stored_width'))}
    if any(len(v) != 1 for v in dom.values()): sys.exit(f'refused: the membership is not one contract: {dom}')
    pr = cost['producer']; fbpv = int(r14['prep']['t1b']['feature_bytes_per_view']); forecast = int(len(T) * fbpv + len(P) * 2048 + 8 * 2 ** 20)
    t = dict(stage='preflight', pixels_released=False, prep=prep, native_camera=a1rec, expected=expected, faces=[2], thresholds={k: d3[k] for k in ('absolute_azimuth', 'tilt')}, reading=reading, pair_rule=rule,
             domain=dict({k: v[0] for k, v in dom.items()}, capture_days='the estimator-ok days of the run only'), exposure_link_radius_m=float(r14['prep']['exposure_link_radius_m']), workers=4, match_workers=4,
             resources=dict(bulk_root=str(B), min_free_gib=150, forecast_bytes=forecast, history_lock_timeout_s=60, match_chunk=256, ram_gate=dict(script='scripts/one_off/_gated_run.sh', need_gib=8, settle_s=20),
                            cost=dict(producer_seconds_per_view=max(float(pr['seconds_per_view']), round(27.0 / 1190, 4)), producer_basis=f'max(synthetic {pr["seconds_per_view"]} s / view, a12 T1 real crops 0.0227 s / view) with 4 workers', producer_peak_rss_gib=float(pr['child_peak_rss_gib']),
                                      match_seconds_per_pair_max=float(cost['match_seconds_per_pair_max']), match_basis='maximum per-pair time over related and unrelated synthetic pairs (single process)', match_peak_rss_gib_per_worker=float(cost['match_peak_rss_gib_single_process']),
                                      driver_rss_gib=2.0, scoring_seconds=10.0, statement='forecasts from synthetic measurements, never thresholds')),
             files=dict(images_ledger=led, cost_evidence=dict(path=str(ce), sha256=CO.sha(ce))),
             statement='base recipe: preflight only (no exposure, no pixel); a run needs Codex release and an execution recipe differing only in stage / pixels_released / reviewed_base / preflight_record')
    r = dict(schema='a15-t1b-front-recipe-v1', revision='a15', written=CO.now(), review=dict(path=str(W / 'reviews/a14/review.md'), sha256=CO.sha(W / 'reviews/a14/review.md')), m6=dict(consume=dict(captures=r14['m6']['consume']['captures'])), d3=r14['d3'],
             exposure_history=dict(root=h['root'], anchors=h['anchors'], expected=st), t1b_front=t)
    CO.save_json(out, r); print(out, CO.sha(out), expected)


if __name__ == '__main__': main()
