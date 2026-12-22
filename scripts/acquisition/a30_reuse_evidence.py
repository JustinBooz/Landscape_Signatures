#!/usr/bin/env python3
"""Completed-reuse evidence for the executed a30 G2-D2 run, from the production record. Every provider request path is replaced by a refusing
counter: the injected http, transport.get, and real socket connects. So reuse can make no request. Records the ledger, allocation register and
registry before / after, and whether reuse returned the identical stage record.

  a30_reuse_evidence.py --out a30_reuse_evidence.json"""
import argparse, json, socket, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, screen_budget as SB, transport as TR, g2d2_refresh_v2 as M2, dev_allocation_v2 as DA

W, B = CO.WORK, CO.BULK
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
if out.exists(): sys.exit(f'refused: {out} exists')
calls = dict(http=0, transport_get=0, socket=0)
def counter(k):
    def f(*x, **y): calls[k] += 1; raise AssertionError(f'{k} attempted on completed reuse')
    return f
TR.get = counter('transport_get'); socket.getaddrinfo = counter('socket'); socket.socket.connect = counter('socket')
rp = W / 'acquisition_recipe_a30_g2d2_execution.json'; e = CO.load_json(rp); rec = B / 'a30_g2d2/g2d2_refresh/g2d2_refresh.json'; done = CO.load_json(rec)
def state():
    with SB.ledger_for(e) as L: ls = L.state()
    return dict(ledger=ls, register=DA.peek(e['g2']['allocation'])[1], registry=sorted(p.name for p in SB.REGISTRY.iterdir()))
s0 = state(); got = M2.run(e, CO.sha(rp), B / 'a30_g2d2', log=lambda *x: None, http=counter('http')); s1 = state()
res = dict(recipe=dict(path=str(rp), sha256=CO.sha(rp)), record=dict(path=str(rec), sha256=CO.sha(rec)), identical_record=got == done, before=s0, after=s1, calls=calls,
           statement='completed reuse of the executed G2-D2 run: zero requests (every request path refused and counted), the exact allocation required in the existing register, ledger / register / registry unchanged')
assert res['identical_record'] and s0 == s1 and not any(calls.values())
CO.save_json(out, dict(schema='a30-reuse-evidence-v1', at=CO.now(), **res)); print(json.dumps(dict(identical=res['identical_record'], calls=calls, ledger=s0['ledger'], register=s0['register'])))
