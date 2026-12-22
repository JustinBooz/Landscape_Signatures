#!/usr/bin/env python3
"""Write the preflight-only G2-D2 stage-1 recipe (a28; Codex a27 review). It registers nothing and requests nothing.
Pins, every one stored as a resolved absolute path:
  - the reviewed prep_a27 tranche through its frozen generation (a27), with the review's exact dev_keys / dev_plan digests;
  - the accepted a14 closure and the link radius (from the a19 preparation recipe);
  - the frozen G2-V order with its cap and buffer;
  - the current exposure history;
  - every closed ledger at its final state;
  - the new allocation register (absent; initialized once at release).
Caps follow the review exactly:
  - 375 keys; 413 attempts in total and for Google; <= 2 per key;
  - 262,144 decoded / wire bytes per attempt; 108,265,472 decoded AND wire bytes in total;
  - a 90 s deadline; 1 s pacing; 900 s maximum wait;
  - an active-time cap of 413 x (90 + 1) s.
Everything else in provider_screen (timeouts, retry, raw store, pins, resources) is the executed G2-D recipe's, unchanged.

  make_g2d2_recipe.py --out acquisition_recipe_a28_g2d2.json"""
import argparse, copy, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX

W, B = CO.WORK, CO.BULK
A27 = (W / 'generations/a27', 'fc070b5d1b7c7ca3a5497f11fa132dff09576d0d528d684b13d9d680558f9ddb')
REVIEW_PINS = dict(dev_keys='447faf0985580a0e12a9162d75a4d91a9b1b0969c5e8c8985b67292b05782159', dev_plan='92d9b20b224ffeb8cbc69d4e53b6cad893820df9e86dbe1405fdc557bc57363d')
ORDER = (B / 'a19/prep_a19/g2v_order.parquet', '8cf1c8212cd56e15db92bc765126cacd97916151ac82cd13e8631f2b0441b647', 586)


def pin(p): p = Path(p).resolve(); return dict(path=str(p), sha256=CO.sha(p))


def history_state(cfg):
    H = EX.History(cfg['root'], cfg.get('anchors', ())); H.__enter__()
    try: H.load(); return H.state()
    finally: H.__exit__()


def ledger_state(recipe, section='provider_screen'):
    from acquisition import screen_budget as SB
    r = dict(recipe, provider_screen=recipe[section])
    with SB.ledger_for(r) as L: return L.state()


def make(out):
    out = Path(out)
    if out.exists(): raise SystemExit(f'refused: {out} exists')
    if CO.sha(A27[0] / 'source_manifest.json') != A27[1]: raise SystemExit('refused: the a27 generation manifest differs from its pin')
    sd = B / 'a27_prep2/prep_a27'; rc = CO.load_json(sd / 'prep_a27.json')['receipt']; o = {k: sd / e['path'] for k, e in rc['outputs'].items()}
    for k, h in REVIEW_PINS.items():
        if CO.sha(o[k]) != h: raise SystemExit(f'refused: {k} differs from the reviewed digest')
    if CO.sha(ORDER[0]) != ORDER[1]: raise SystemExit('refused: the frozen order differs from its pin')
    plan = CO.load_json(o['dev_plan']); t, c = plan['tranche'], plan['caps']; prm = CO.load_json(W / 'acquisition_recipe_a27_prep.json')['prep27']['params']
    K = pd.read_parquet(o['dev_keys']).sort_values('order'); prefix = 'g2d2_pano_'
    g2d = CO.load_json(W / 'acquisition_recipe_a21_g2_d_execution.json'); base19 = CO.load_json(W / 'acquisition_recipe_a19_prep.json')
    if (c['requests'], c['max_attempts'], c['per_attempt_bytes'], c['max_bytes'], c['deadline_s'], c['interval_s'], c['max_wait_s']) != (375, 413, 262144, 108265472, 90.0, 1.0, 900.0): raise SystemExit('refused: the reviewed caps differ')
    n = int(c['max_attempts']); caps = dict(total=dict(attempts=n, decoded_bytes=int(c['max_bytes']), wire_bytes=int(c['max_bytes']), active_s=int(n * (float(c['deadline_s']) + float(c['interval_s'])))),
                                            per_attempt=dict(decoded_bytes=int(c['per_attempt_bytes']), wire_bytes=int(c['per_attempt_bytes']), deadline_s=float(c['deadline_s'])), per_key_attempts=2, capability_attempts=0,
                                            max_wait_s=float(c['max_wait_s']), providers=dict(google=dict(attempts=n, interval_s=float(c['interval_s']))))
    ps = copy.deepcopy(g2d['provider_screen']); review, request = pin(W / 'reviews/a27/review.md'), pin(W / 'reviews/a27/request_a28.txt')
    ps.update(authorization=dict(id='predictive-acquisition-a27-g2-d2-development-metadata', tranche='G2', phase='G2-D2', basis=dict(review=review['path'], review_sha256=review['sha256'], request=request['path'], request_sha256=request['sha256']),
                                 scope='G2 G2-D2 stage 1: exact-id Google photometa of 375 exact panorama ids of 100 whole order-tail groups (prep_a27 dev_keys); development metadata only; zero image requests; one first attempt per key, retries only from the slack, <= 2 per key'),
              ledger=dict(path=str((W / 'provider_ledger/g2_d2_development_metadata.jsonl').resolve()), registered_state=dict(events=0, head='0' * 64)), network=False, caps=caps)
    hist = dict(base19['exposure_history']); hist['expected'] = history_state(hist)
    prior = []
    for name, rp, sec in (('P1 a1 authorization (closed)', 'acquisition_recipe_a17_p4_refresh_execution.json', 'provider_screen'), ('G2-D development metadata (closed)', 'acquisition_recipe_a21_g2_d_execution.json', 'provider_screen'),
                          ('G2-P development parity tiles (closed)', 'acquisition_recipe_a24_g2p_fetch_execution.json', 'provider_screen'), ('a2 image pilot (closed)', 'acquisition_recipe_a6_pilot_fetch_execution.json', 'image_pilot')):
        r = CO.load_json(W / rp); prior.append(dict(name=name, recipe=pin(W / rp), section=sec, final_state=ledger_state(r, sec)))
    g = dict(phase='G2-D2', stage='preflight', key_prefix=prefix, position_tolerance_m=float(g2d['g2']['position_tolerance_m']),
             tranche=dict(pin=dict(generation=str(A27[0]), manifest_sha256=A27[1], frozen_record='outputs/prep_a27/prep_a27.json', record=str((sd / 'prep_a27.json').resolve()), stage='prep_a27'),
                          expected=dict(dev_keys_sha256=REVIEW_PINS['dev_keys'], dev_plan_sha256=REVIEW_PINS['dev_plan'], groups_sha256=CO.sha(o['groups']), keys=int(len(K)), keys_digest=CO.digest((prefix + K.provider_id.astype(str)).tolist()),
                                        groups=int(t['groups']), captures=int(t['captures_reserved']), units=int(t['units_reserved']), ranks=[int(t['ranks']['min']), int(t['ranks']['max'])])),
             closure=dict(prep_a14=base19['prep19']['inputs']['prep_a14'], link_radius_m=float(base19['prep19']['exposure_link_radius_m'])),
             order=dict(path=str(ORDER[0].resolve()), sha256=ORDER[1], cap_groups=ORDER[2], buffer_groups=int(prm['extension_buffer_groups'])),
             allocation=dict(root=str((W / 'development_allocations').resolve()), anchors=[str((B / 'development_allocations_anchor.json').resolve())], expected=dict(events=0, head='0' * 64),
                             initialize=dict(authorization=dict(review=review, request=request), statement='append-only role allocation register: whole closure groups, one role each, registered before any request that uses them')),
             prior_phases=prior, forecast_basis='G2-D development metadata (closed)')
    r = dict(schema='acquisition-recipe-v1', revision='a28', written=CO.now(), review=review, m6=base19['m6'], exposure_history=hist, provider_screen=ps, g2=g,
             statement='G2-D2 stage 1 preflight only: no request, no reservation, no authorization or allocation registration; release needs review')
    CO.save_json(out, r); return out, CO.sha(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); print(*make(a.out))
