#!/usr/bin/env python3
"""Completed-reuse evidence for the executed a27 G2-PJ run, from the production record. Replaced by refusing counters:
  - the render, the stored-crop reader and the panorama stitch;
  - tar opens.
So reuse can read no crop, stitch no panorama and render nothing. The cached-tile header check of the full verify_bodies (run before the reuse
return, as released) is counted, not refused: it opens in-memory tile bodies only. Records the history before and after, and whether reuse
returned the identical stage record.

  a27_reuse_evidence.py --out a27_reuse_evidence.json"""
import argparse, json, sys, tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, exposure as EX, g2_parity as GP1, g2_parity_jpeg as GPJ

W, B = CO.WORK, CO.BULK
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
if out.exists(): sys.exit(f'refused: {out} exists')
calls = dict(render=0, read_crop=0, stitch=0, tar_open=0, tile_header_opens=0)
def counter(k):
    def f(*x, **y): calls[k] += 1; raise AssertionError(f'{k} attempted on completed reuse')
    return f
GP1.stitch = counter('stitch'); tarfile.open = counter('tar_open')
import PIL.Image as PI
_open = PI.open
def counted(*x, **y): calls['tile_header_opens'] += 1; return _open(*x, **y)
PI.open = counted
def hist():
    h = CO.load_json(W / 'acquisition_recipe_a26_g2pj.json')['exposure_history']; H = EX.History(h['root'], h['anchors']); H.__enter__()
    try: H.load(); return H.state()
    finally: H.__exit__()
rp = W / 'acquisition_recipe_a27_g2pj_execution.json'; rec = B / 'a27_g2pj/g2pj/g2pj.json'; done = CO.load_json(rec); h0 = hist()
got = GPJ.run(CO.load_json(rp), CO.sha(rp), B / 'a27_g2pj', log=lambda *x: None, render=counter('render'), read_crop=counter('read_crop'))
res = dict(recipe=dict(path=str(rp), sha256=CO.sha(rp)), record=dict(path=str(rec), sha256=CO.sha(rec)), identical_record=got == done, history_before=h0, history_after=hist(), calls=calls,
           statement='completed reuse of the executed G2-PJ run: no crop read, no stitch, no render; the exact registration is present (read-only); history unchanged; the cached-tile header check ran as released')
assert res['identical_record'] and h0 == res['history_after'] and not any(v for k, v in calls.items() if k != 'tile_header_opens')
CO.save_json(out, dict(schema='a27-reuse-evidence-v1', at=CO.now(), **res)); print(json.dumps(dict(identical=res['identical_record'], calls=calls, history=h0)))
