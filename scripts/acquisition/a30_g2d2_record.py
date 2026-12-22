#!/usr/bin/env python3
"""The a30 G2-D2 execution record, built from:
  - the production outputs, the ledger, the allocation register and the registry binding;
  - the gate / time / CPU-admission logs, the before / after states and the completed-reuse evidence.
Also the resulting METADATA readiness, from the authenticated report rows and the keys only (no pixel):
  - admitted records per key / group / face;
  - recorded panorama tilt;
  - capture pairs among admitted captures.

  a30_g2d2_record.py --out a30_g2d2_execution_record.json"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, screen_budget as SB, g2d2_refresh_v2 as M2, dev_allocation_v2 as DA, raw_records as RR, exposure as EX

W, B = CO.WORK, CO.BULK; L_ = W / 'logs'
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
if out.exists(): sys.exit(f'refused: {out} exists')
rec = lambda p: dict(path=str(p), sha256=CO.sha(p))
ex = W / 'acquisition_recipe_a30_g2d2_execution.json'; base = W / 'acquisition_recipe_a28_g2d2.json'; e = CO.load_json(ex); sd = B / 'a30_g2d2/g2d2_refresh'; R = CO.load_json(sd / 'g2d2_refresh.json'); rc = R['receipt']
if rc['stage'] != M2.S_RUN_NAME or rc['code'] != CO.code_hashes(M2.CODE) or rc['recipe_sha256'] != CO.sha(ex): sys.exit('refused: the run record was not made by the current v2 code under the execution recipe')
for k, x in rc['outputs'].items():
    if CO.sha(sd / x['path']) != x['sha256']: sys.exit(f'refused: output {k} differs from its receipt')
rep = CO.load_json(sd / 'report.json'); alloc = CO.load_json(sd / 'allocation.json'); pre = B / 'a29_g2d2/g2d2_preflight'; ent = CO.load_json(pre / 'allocation_entry.json'); K = pd.read_parquet(pre / 'keys.parquet')
# ---------------------------------------------------------------- ledger: attempts, bytes, time, waits
with SB.ledger_for(e) as L:
    res, done = L.attempts(); t = L.totals(); act = L.active_seconds(); st = L.state(); caps = L.caps
    att = [r for r in res.values() if r['kind'] != 'wait']; waits = [r for r in res.values() if r['kind'] == 'wait']
    per_key = pd.Series([r['key'] for r in att]).value_counts(); outcomes = pd.Series([(done[aid]['record'] or {}).get('outcome', '') for aid, r in res.items() if r['kind'] != 'wait' and aid in done]).value_counts().to_dict()
    statuses = pd.Series([str((done[aid]['record'] or {}).get('status')) for aid, r in res.items() if r['kind'] != 'wait' and aid in done]).value_counts().to_dict(); unreconciled = [aid for aid, r in res.items() if r['kind'] != 'wait' and aid not in done]
ledger = dict(state=st, attempts=int(t[0]), decoded_bytes=int(t[1]), wire_bytes=int(t[2]), active_s=round(act, 3), charged_waits=len(waits), waited_s=round(sum(float(w['wait_s']) for w in waits), 3), max_attempts_per_key=int(per_key.max()) if len(per_key) else 0,
              keys_with_two_attempts=int((per_key == 2).sum()), unreconciled=len(unreconciled), outcomes=outcomes, http_status=statuses,
              within_caps=dict(attempts=t[0] <= caps['total']['attempts'], decoded=t[1] <= caps['total']['decoded_bytes'], wire=t[2] <= caps['total']['wire_bytes'], active=act <= caps['total']['active_s'], per_key=bool(per_key.max() <= caps['per_key_attempts']) if len(per_key) else True), caps=caps)
# ---------------------------------------------------------------- outcomes per key; failures kept
items = pd.DataFrame(rep['items']); items['admitted'] = items.admitted_record.astype(bool); states = items.state.value_counts().to_dict()
fails = items[~items.admitted][['key', 'capture', 'state', 'attempts', 'note']].to_dict(orient='records')
# ---------------------------------------------------------------- allocation, closure, protection
a_ = e['g2']['allocation']; st_, rstate, ents = DA.peek(a_); e0 = next(x for x in ents if x['identity'] == ent['identity'])
O = pd.read_parquet(e['g2']['order']['path']); O['group'] = O.group.astype(str); held = set(O.group.iloc[:int(e['g2']['order']['cap_groups']) + int(e['g2']['order']['buffer_groups'])])
h = e['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
try: H.load(); hst = H.state(); exposed = set().union(*[set(x['units']) for x in H.entries()])
finally: H.__exit__()
try: DA.guard(ents, 'validation', groups=e0['groups']); guard = 'NOT refused (defect)'
except DA.AllocationRefused as x: guard = 'refused: ' + str(x)[:120]
protection = dict(register=dict(state=rstate, events=rstate['events'], entries=len(ents), root=a_['root'], anchors=a_['anchors']), entry=dict(name=e0['name'], identity=e0['identity'], full_digest=DA.full_digest(e0), equals_preflighted=DA.full_digest(e0) == DA.full_digest(ent)),
                  groups=len(e0['groups']), captures=len(e0['captures']), units=len(e0['units']), ranks=e0['ranks'], held_cap_and_buffer_disjoint=not (set(e0['groups']) & held), units_disjoint_from_exposure=not (set(e0['units']) & exposed), exposure_history=hst,
                  frozen_order_unchanged=CO.sha(e['g2']['order']['path']) == e['g2']['order']['sha256'], validation_guard=guard, allocation_output=alloc, allocated_before_first_request=alloc['how'] == 'registered' and rstate['events'] == 2)
# ---------------------------------------------------------------- metadata readiness (no pixel)
A = items[items.admitted].merge(K[['key', 'group', 'e', 'n', 'faces', 'order_rank']], on='key', how='left')
A['tilt_deg'] = [math.degrees(math.hypot(math.remainder(p, 2 * math.pi), math.remainder(r_, 2 * math.pi))) if p is not None and r_ is not None and np.isfinite(p) and np.isfinite(r_) else np.nan for p, r_ in zip(A.pitch_rad, A.roll_rad)]
faces = {f: int(A.faces.astype(str).str.split('|').map(lambda s, f=f: str(f) in s).sum()) for f in (0, 90, 180, 270)}
xy = A[['e', 'n']].to_numpy(float); g = A.group.astype(str).values; cp = dict(total=0, by_band={'2-6m': 0, '6-10m': 0, '10-15m': 0})
for i, j in (cKDTree(xy).query_pairs(15.0) if len(A) > 1 else []):
    d = math.hypot(*(xy[i] - xy[j]))
    if g[i] == g[j] and d >= 2.0: cp['total'] += 1; cp['by_band']['2-6m' if d < 6 else ('6-10m' if d < 10 else '10-15m')] += 1
tq = A.tilt_deg.dropna()
readiness = dict(keys=int(len(items)), admitted_records=int(A.shape[0]), admitted_share=round(A.shape[0] / len(items), 4) if len(items) else None, groups_with_admitted=int(A.group.nunique()), groups=int(K.group.nunique()),
                 producer_views_of_admitted_by_face={str(k): v for k, v in faces.items()}, capture_pairs_among_admitted=cp, recorded_tilt_deg=dict(n=int(len(tq)), quantiles={str(q): round(float(tq.quantile(q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(tq) else {}, at_least_1deg=int((tq >= 1.0).sum()), at_least_1p5deg=int((tq >= 1.5).sum())),
                 with_heading=int(A.heading_rad.notna().sum()), source_verified=int(items.source_verified.sum()) if 'source_verified' in items else None,
                 statement='metadata readiness only: no pixel read, no camera qualified, no teacher feature; these admitted records are inputs a separately reviewed G2-DX2 could use')
tl = dict(l.strip().split(': ', 1) for l in (L_ / 'a30_g2d2_time.txt').read_text().splitlines() if ': ' in l)
gate = [l.strip() for l in Path('/home/jubooz/landscape_signatures/v2_data/logs/gated_queue.log').read_text().splitlines() if '[a30-g2d2 ' in l]
doc = dict(schema='a30-g2d2-execution-record-v1', at=CO.now(),
           release=dict(review=rec(W / 'reviews/a29/review.md'), request=rec(W / 'reviews/a29/request_a30.txt'), ack=rec(W / 'handoff_ack_a30.json'), base=dict(rec(base), expected='e39456176c078347c296bc544dae249a6415af427797845a0e7ee8de81e9feba'), preflight_record=dict(rec(pre / 'g2d2_preflight.json'), expected='f354d7eacbcd383856017e957fac4bbe576aa0fd12dfabcc6c79db351c9eaa35'),
                        binding=rec(W / 'a30_binding_registration.json')),
           recipe_diff=dict(rec(W / 'a30_g2d2_recipe_diff.json'), execution=rec(ex), changed=CO.load_json(W / 'a30_g2d2_recipe_diff.json')['changed']),
           command='CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 SETTLE_S=20 /usr/bin/time -v scripts/one_off/_gated_run.sh 4 a30-g2d2 <baukultur_vpr python> scripts/acquisition/run_acquisition.py --recipe <W>/acquisition_recipe_a30_g2d2_execution.json --out <BULK>/a30_g2d2 g2d2_refresh_v2',
           admission=dict(cpu=dict(started=(L_ / 'a30_g2d2_started.txt').read_text().splitlines(), finished=(L_ / 'a30_g2d2_finished.txt').read_text().splitlines()), gate=gate, ram_reservation_gib=4),
           resources=dict(peak_rss_gib=round(int(tl['Maximum resident set size (kbytes)']) / 2 ** 20, 3), user_s=float(tl['User time (seconds)']), system_s=float(tl['System time (seconds)']), wall=tl['Elapsed (wall clock) time (h:mm:ss or m:ss)'], gpu=0, pixels=0),
           record=rec(sd / 'g2d2_refresh.json'), outputs={k: x['sha256'] for k, x in rc['outputs'].items()}, ledger=ledger, report=dict(states=states, slack_left=rep['slack_left'], sources=rep['sources'], cumulative=rep['cumulative']), failures=fails,
           protection=protection, readiness=readiness, completed_reuse=rec(W / 'a30_reuse_evidence.json'), states=dict(before=rec(W / 'a30_before_state.json'), after=rec(W / 'a30_after_state.json')),
           statement='executed exactly as released: the a29 v2 preflight and base, four release fields, the registered reviewed binding, 375 exact ids / 100 whole groups / 443 captures / 873 units, allocation before the first request, central gate, reviewed persistent caps; development metadata only')
assert all(ledger['within_caps'].values()) and protection['entry']['equals_preflighted'] and protection['held_cap_and_buffer_disjoint'] and protection['units_disjoint_from_exposure'] and guard.startswith('refused')
CO.save_json(out, doc); print(json.dumps(dict(ledger={k: ledger[k] for k in ('attempts', 'decoded_bytes', 'wire_bytes', 'active_s', 'charged_waits', 'max_attempts_per_key', 'outcomes')}, states=states, readiness={k: readiness[k] for k in ('admitted_records', 'groups_with_admitted', 'producer_views_of_admitted_by_face', 'capture_pairs_among_admitted', 'recorded_tilt_deg')})))
