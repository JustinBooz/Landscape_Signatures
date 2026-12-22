#!/usr/bin/env python3
"""Write the a18 prep recipe (Codex a17 review; CPU integration and planning only).

The recipe binds:
  * accepted records: a1 settings plan; the a14 prep (reservations); the a17 frozen P4 plan and executed P4 run;
  * the qualification pins: the native T1 result / tilt (a12) with the T1 membership (a10); the executed archive-front T1b result / tilt (a17)
    with its membership (a14);
  * m6, d3, the images ledger, the pinned producer source, the P4 execution recipe;
  * the CURRENT exposure-history (9 events) and authorization-ledger (post-a17) states.
Planning parameters are copied from the frozen a14 recipe and the a15 cost evidence, never retyped. The new numbers, the heuristic Google pair
admission and estimator-ok rates, are computed here from the executed T1b record (Apple; labelled heuristic); the Google cap is read from the ledger.
The pair distances (2..15 m) are the a14 P4 cohort rule's.

  make_prep_a18_recipe.py --out acquisition_recipe_a18_prep.json"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, screen_budget as SB

W, B = CO.WORK, CO.BULK; REPO = CO.SOURCE_ROOT
GEN = {g: W / f'generations/{g}' for g in ('a10', 'a12', 'a14', 'a17')}


def mpin(g): return CO.sha(GEN[g] / 'source_manifest.json')


def pin(g, stage, rec, rel):
    man = CO.load_json(GEN[g] / 'source_manifest.json')['files']
    if man.get(rel) != CO.sha(rec): sys.exit(f'refused: {rec} is not the record frozen in {g} ({rel})')
    return dict(generation=str(GEN[g]), manifest_sha256=mpin(g), frozen_record=rel, record=str(rec), stage=stage)


def gpin(g, rel):
    if rel not in CO.load_json(GEN[g] / 'source_manifest.json')['files']: sys.exit(f'refused: {rel} is not frozen in {g}')
    return dict(generation=str(GEN[g]), manifest_sha256=mpin(g), rel=rel)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = Path(a.out) if Path(a.out).is_absolute() else W / a.out
    if out.exists(): sys.exit(f'refused: {out} exists')
    r14 = CO.load_json(GEN['a14'] / 'config/acquisition_recipe_a14_prep.json'); p14 = r14['prep']; r13 = CO.load_json(W / 'acquisition_recipe_a13_prep.json'); cost = CO.load_json(W / 'a15_t1b_cost_evidence.json')
    h = r14['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); st = H.state()
    finally: H.__exit__()
    p4r = W / 'acquisition_recipe_a17_p4_refresh_execution.json'
    with SB.ledger_for(CO.load_json(p4r)) as L: lst = L.state()
    t1b = CO.load_json(B / 'a15_t1b_front/t1b_front/results.json'); y = round(t1b['matches']['admitted'] / t1b['matches']['pairs'], 4); teo = t1b['per_face']['front']['te_fresh_t1b']['faces']; eo = round(teo / t1b['views'], 4)
    with SB.ledger_for(CO.load_json(W / 'acquisition_recipe_a17_p4_refresh_execution.json')) as L: gcap = L.caps['providers']['google']['attempts']
    src = r13['prep']['producer_source']
    if CO.sha(REPO / src['path']) != src['working_sha256']: sys.exit('refused: the producer source changed since its a13 pin')
    m6 = dict(r14['m6']['consume'], preflight='outputs/consumer_bridge/preflight.json')
    r = dict(schema='a18-prep-recipe-v1', revision='a18', written=CO.now(), review=dict(path=str(W / 'reviews/a17/review.md'), sha256=CO.sha(W / 'reviews/a17/review.md')), m6=dict(consume=m6), d3=r14['d3'],
             exposure_history=dict(root=h['root'], anchors=h['anchors'], expected=st),
             prep18=dict(inputs=dict(settings_plan=p14['inputs']['settings_plan'], provider_screen=p14['inputs']['provider_screen'], prep_a14=pin('a14', 'prep_a14', B / 'a14/prep_a14/prep_a14.json', 'outputs/prep_a14/prep_a14.json'),
                                     p4_plan=pin('a17', 'p4_plan', B / 'a16_p4/p4_plan/p4_plan.json', 'outputs/p4_plan/p4_plan.json'), p4_refresh=pin('a17', 'p4_refresh', B / 'a16_p4/p4_refresh/p4_refresh.json', 'outputs/p4_refresh/p4_refresh.json')),
                         qualification=dict(native=dict(results=gpin('a12', 'outputs/native_te/results.json'), tilt=gpin('a12', 'outputs/native_te/tilt.parquet'), membership=gpin('a10', 'outputs/gap_plan/t1_membership.parquet')),
                                            t1b_front=dict(results=gpin('a17', 'outputs/t1b_front/results.json'), tilt=gpin('a17', 'outputs/t1b_front/tilt.parquet'), membership=gpin('a14', 'outputs/prep_a14/t1b_membership.parquet'))),
                         candidate_faces=['front'], files=dict(images_ledger=p14['files']['images_ledger']), files_producer=dict(path=str(REPO / src['path']), working_sha256=src['working_sha256'], commit=src['commit']),
                         p4_recipe=dict(path=str(p4r), sha256=CO.sha(p4r)), authorization_expected=lst, level_limit_deg=p14['level_limit_deg'], exposure_link_radius_m=p14['exposure_link_radius_m'],
                         google=dict(producer_generation='acquisition_20260930', google_cap_per_authorization=gcap, heuristic_estimator_ok_rate=eo, heuristic_estimator_ok_basis=f'executed a17 T1b: {teo} estimator-ok of {t1b["views"]} front views (Apple, archive route): another provider; a heuristic, never a bound',
                                     pair_min_m=p14['p4']['pair_min_m'], pair_max_m=p14['p4']['pair_max_m'], heuristic_admitted_per_pair=y, heuristic_basis=f'executed a17 T1b: {t1b["matches"]["admitted"]} admitted of {t1b["matches"]["pairs"]} matched pairs (Apple, archive route): another provider; a heuristic, never a bound',
                                     seconds_per_view=cost['producer']['seconds_per_view'], seconds_per_pair=cost['match_seconds_per_pair_max']),
                         p3=p14['p3'], statement='CPU integration / planning only (Codex a17 review): no pixel, no request, no GPU / teacher, no exposure, no promotion, no self-approval'))
    CO.save_json(out, r); print(out, CO.sha(out))


if __name__ == '__main__': main()
