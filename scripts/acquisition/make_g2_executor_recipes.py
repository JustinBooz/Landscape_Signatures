#!/usr/bin/env python3
"""Write the plan-only base recipes of the two development executors (a21; for review; nothing is registered, read or requested):
  * G2-DX (`g2dx`, stage preflight, pixels_released false). Pins:
      - the executed G2-D outcome, the a14 / a19 frozen records, the images ledger, m6, d3 and the exposure history;
      - the a19 frozen G2-V order with the a20 frozen cap;
      - the measured cost evidence;
      - the expected membership digests from prep_a21.
  * G2-P (`g2p`, stage plan, provider_screen.network false). Pins:
      - a NEW authorization (tranche G2, phase G2-P) with its own ledger path and the a19 parity caps (no retry slack: requests = the planned
        tiles <= 256);
      - the closed phases P1 and G2-D at their final states;
      - the exact tile list (prep_a21 digest), the stored views with their JPEG byte digests, the pinned producer;
      - the development entry (exposure_dev_v2), whose recipe identity is the digest of this recipe without the entry and the release fields.

  make_g2_executor_recipes.py --prep <BULK>/a21/prep_a21/prep_a21.json --g2dx acquisition_recipe_a21_g2dx.json --g2p acquisition_recipe_a21_g2p.json"""
import argparse, copy, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
import pandas as pd
from acquisition import common as CO, exposure as EX, exposure_dev_v2 as XD2, screen_budget as SB

W, B = CO.WORK, CO.BULK


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--prep', required=True); ap.add_argument('--g2dx', required=True); ap.add_argument('--g2p', required=True); a = ap.parse_args()
    o1, o2 = W / a.g2dx, W / a.g2p
    if o1.exists() or o2.exists(): sys.exit('refused: an output exists')
    rp = Path(a.prep); rec = CO.load_json(rp)['receipt']; out = {k: rp.parent / e['path'] for k, e in rec['outputs'].items()}
    for k, e in rec['outputs'].items():
        if CO.sha(out[k]) != e['sha256']: sys.exit(f'refused: prep_a21 output {k} differs from its receipt')
    pr = CO.load_json(W / 'acquisition_recipe_a21_prep.json'); p21 = pr['prep21']; gx = CO.load_json(out['g2dx']); gp = CO.load_json(out['g2p']); a20 = CO.load_json(W / 'generations/a20/outputs/prep_a20/sizing_v2.json')
    order = B / 'a19/prep_a19/g2v_order.parquet'
    if CO.sha(order) != CO.load_json(W / 'generations/a19/source_manifest.json')['files']['outputs/prep_a19/g2v_order.parquet']: sys.exit('refused: the G2-V order is not its a19 frozen copy')
    g2dx = dict(schema='a21-g2dx-recipe-v1', revision='a21', written=CO.now(), m6=pr['m6'], d3=pr['d3'], exposure_history=pr['exposure_history'],
                g2dx=dict(stage='preflight', pixels_released=False, g2d=p21['g2d'], prep_a14=p21['prep_a14'], images_ledger=p21['images_ledger'], pair_min_m=p21['pair_min_m'], pair_max_m=p21['pair_max_m'], exposure_link_radius_m=p21['exposure_link_radius_m'],
                          workers=p21['workers'], match_workers=p21['match_workers'], match_chunk=100, lock_timeout_s=60.0, te_selection=dict(rule='reading-selection-v2', margin_deg=1.0, max_median_deg=1.0), ta_selection=dict(rule='reading-selection-v2', margin_deg=10.0),
                          g2v=dict(order_path=str(order), order_sha256=CO.sha(order), cap_groups=a20['frozen_cap_v2']['groups']), resources=p21['resources'],
                          expected=dict(views=gx['views'], views_digest=gx['views_digest'], items_digest=gx['items_digest'], pairs=gx['pairs'], pairs_digest=gx['pairs_digest']), prep_a21=dict(record=str(rp), sha256=CO.sha(rp))),
                statement='plan-only (preflight) base for review: G2-DX reads no pixel and registers nothing until a reviewed execution recipe (release fields only) is run')
    CO.save_json(o1, g2dx)
    g2d_exec = CO.load_json(p21['g2d']['execution_recipe']['path']); ps = copy.deepcopy(g2d_exec['provider_screen']); T = pd.read_parquet(out['g2p_tiles']); PV = pd.read_parquet(out['g2p_views'])
    with SB.ledger_for(CO.load_json(g2d_exec['g2']['prior_phases'][0]['recipe']['path'])) as L: p1 = L.state()
    with SB.ledger_for(g2d_exec) as L: g2d_state = L.state()
    n = int(len(T)); pc = p21['parity']
    ps.update(authorization=dict(id='predictive-acquisition-a21-g2-p-development-parity', tranche='G2', phase='G2-P', handoff_sha256=ps['authorization']['handoff_sha256'], basis=dict(review=str(W / 'reviews/a20/review.md'), review_sha256=CO.sha(W / 'reviews/a20/review.md')),
                                 scope=f'G2 G2-P: {n} exact streetviewpixels tiles of 8 development panoramas (prep_a21 tile list); image requests; development only'),
              ledger=dict(path=str(W / 'provider_ledger/g2_p_development_parity.jsonl'), registered_state=dict(events=0, head='0' * 64)), network=False,
              caps=dict(total=dict(attempts=n, decoded_bytes=int(pc['max_total_bytes']), wire_bytes=int(pc['max_total_bytes']), active_s=int(math.ceil(n * (90.0 + 1.0)))), per_attempt=dict(decoded_bytes=int(pc['max_tile_bytes']), wire_bytes=int(pc['max_tile_bytes']), deadline_s=90.0),
                        per_key_attempts=2, capability_attempts=0, max_wait_s=900.0, providers=dict(google=dict(attempts=n, interval_s=1.0))))
    views = {c: g.drop(columns=['capture']).to_dict('records') for c, g in PV.groupby('capture')}
    src = CO.load_json(W / 'generations/a19/config/acquisition_recipe_a19_prep.json')['prep19']['files_producer']
    g2p = dict(schema='a21-g2p-recipe-v1', revision='a21', written=CO.now(), m6=pr['m6'], exposure_history=pr['exposure_history'], provider_screen=ps,
               g2p=dict(stage='plan', captures=sorted(views), max_tiles_per_panorama=int(pc['max_tiles_per_panorama']), expected=dict(tiles=n, tiles_digest=gp['tiles_digest']), g2d=p21['g2d'],
                        prior_phases=[dict(name='P1 a1 authorization (closed)', recipe=g2d_exec['g2']['prior_phases'][0]['recipe'], final_state=p1), dict(name='G2-D development metadata (closed)', recipe=p21['g2d']['execution_recipe'], final_state=g2d_state)],
                        views=views, images_ledger_root=str(Path(p21['images_ledger']['path']).parent), producer=dict(path=src['path'], working_sha256=src['working_sha256']), lock_timeout_s=60.0, prep_a21=dict(record=str(rp), sha256=CO.sha(rp))),
               statement='plan-only base for review: no binding is registered and no tile is requested; fetch and compare need review, an explicit registration and execution recipes differing only in the release fields')
    h = pr['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try:
        H.load(); t1b = next(e['name'] for e in H.entries() if e['name'].startswith('t1b_front_')); cap = pd.read_parquet(CO.authenticate_m6(pr['m6']['consume'])[0]['captures'], columns=['capture', 'e', 'n', 'm6_component']); pos = cap.set_index('capture')
        closure = EX.Closure(cap.capture, cap.m6_component, cap.e, cap.n, float(p21['exposure_link_radius_m']), CO.M6_MANIFEST[:12]); caps_ = sorted(views); units = sorted(set().union(*[closure.units(c, float(pos.at[c, 'e']), float(pos.at[c, 'n'])) for c in caps_]))
        core = copy.deepcopy(g2p); [core[s_].pop(k, None) for s_, k in (('g2p', 'stage'), ('g2p', 'reviewed_base'), ('g2p', 'preflight_record'), ('provider_screen', 'network'))]; rsha = CO.digest(core)
        from acquisition import g2_parity as GP
        entry = dict(schema=EX.SCHEMA, name=f'g2p_dev2_{rsha[:16]}', test_identity=CO.digest(dict(kind='g2p', captures=caps_, views=sorted(PV.observation_id), tiles=gp['tiles_digest'], recipe_core=rsha)), mode=XD2.MODE, role=XD2.ROLE, rule=XD2.RULE, reuses=[t1b], captures=caps_, units=units,
                     new_pixel_reads=int(len(PV)), reanalysis_of=None, recipe_sha256=rsha, source_identity=CO.digest(CO.code_hashes(GP.CODE)), closure=dict(m6=CO.M6_MANIFEST, link_radius_m=float(p21['exposure_link_radius_m'])))
        XD2.check(H, entry)
    finally: H.__exit__()
    g2p['g2p']['development_entry'] = entry; CO.save_json(o2, g2p)
    print(o1, CO.sha(o1)); print(o2, CO.sha(o2), n, 'tiles', entry['name'])


if __name__ == '__main__': main()
