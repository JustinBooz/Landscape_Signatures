#!/usr/bin/env python3
"""Completed-reuse evidence for the executed a25 G2-DX run, from the production record. Replaced by refusing counters:
  - the feature producer and the pair matcher;
  - tar / PIL image opens.
So reuse can read no pixel and compute nothing. Records the history before and after, and whether reuse returned the identical stage record.

  a25_reuse_evidence.py --out a25_reuse_evidence.json"""
import argparse, json, sys, tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from encounter_data import camera as CM
from acquisition import common as CO, exposure as EX, t1b_front as TB, g2_dev_v2 as GD2

W, B = CO.WORK, CO.BULK
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
if out.exists(): sys.exit(f'refused: {out} exists')
calls = dict(producer=0, matcher=0, tar_open=0, image_decode=0)
def counter(k):
    def f(*x, **y): calls[k] += 1; raise AssertionError(f'{k} attempted on completed reuse')
    return f
CM.produce_features = counter('producer'); TB.match_pairs = counter('matcher'); tarfile.open = counter('tar_open')
import PIL.Image as PI; PI.open = counter('image_decode')
def hist():
    h = CO.load_json(W / 'acquisition_recipe_a21_g2dx.json')['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); return H.state()
    finally: H.__exit__()
rp = W / 'acquisition_recipe_a25_g2dx_execution.json'; rec = B / 'a25_g2dx/g2dx/g2dx.json'; done = CO.load_json(rec); h0 = hist()
got = GD2.run(CO.load_json(rp), CO.sha(rp), B / 'a25_g2dx', log=lambda *x: None)
res = dict(recipe=dict(path=str(rp), sha256=CO.sha(rp)), record=dict(path=str(rec), sha256=CO.sha(rec)), identical_record=got == done, history_before=h0, history_after=hist(), calls=calls,
           statement='completed reuse of the executed G2-DX run: no production, no matching, no pixel read; exact registration present (read-only); history unchanged')
assert res['identical_record'] and h0 == res['history_after'] and not any(calls.values())
CO.save_json(out, dict(schema='a25-reuse-evidence-v1', at=CO.now(), **res)); print(json.dumps(dict(identical=res['identical_record'], calls=calls, history=h0)))
