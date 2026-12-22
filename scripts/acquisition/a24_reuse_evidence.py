#!/usr/bin/env python3
"""Completed-reuse evidence for the executed a24 G2-P stages (fetch, compare), from the production records. The transport, the crop reader and the
renderer are replaced by refusing counters, so reuse can make no request, read no crop and render nothing. Records the ledger and history states
before and after, and whether each reuse returned the identical stage record.

  a24_reuse_evidence.py --out a24_reuse_evidence.json"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, screen_budget as SB, exposure as EX, g2_parity_v3 as GP3

W, B = CO.WORK, CO.BULK; OUT = B / 'a24_g2p'
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
if out.exists(): sys.exit(f'refused: {out} exists')
calls = dict(requests=0, crop_reads=0, renders=0)
def counter(k):
    def f(*x, **y): calls[k] += 1; raise AssertionError(f'{k} attempted on completed reuse')
    return f
def state():
    r = CO.load_json(W / 'acquisition_recipe_a23_g2p.json'); h = r['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); hs = H.state()
    finally: H.__exit__()
    with SB.ledger_for(r) as L: ls = L.state()
    return dict(g2p_ledger=ls, history=hs)
res = {}
for stage, rp, rec in (('fetch', W / 'acquisition_recipe_a24_g2p_fetch_execution.json', OUT / 'g2p_fetch/g2p_fetch.json'), ('compare', W / 'acquisition_recipe_a24_g2p_compare_execution.json', OUT / 'g2p_compare/g2p_compare.json')):
    s0 = state(); done = CO.load_json(rec)
    got = GP3.run(CO.load_json(rp), CO.sha(rp), OUT, log=lambda *x: None, http=counter('requests'), render=counter('renders'), read_crop=counter('crop_reads'))
    res[stage] = dict(recipe=dict(path=str(rp), sha256=CO.sha(rp)), record=dict(path=str(rec), sha256=CO.sha(rec)), identical_record=got == done, before=s0, after=state())
res['calls'] = calls; res['statement'] = 'completed reuse of both executed stages: zero requests, zero crop reads, zero renders; ledger and history unchanged'
assert all(v == 0 for v in calls.values()) and all(res[s]['identical_record'] and res[s]['before'] == res[s]['after'] for s in ('fetch', 'compare'))
CO.save_json(out, dict(schema='a24-reuse-evidence-v1', at=CO.now(), **res)); print(json.dumps(dict(calls=calls, fetch=res['fetch']['identical_record'], compare=res['compare']['identical_record'], state=res['compare']['after'])))
