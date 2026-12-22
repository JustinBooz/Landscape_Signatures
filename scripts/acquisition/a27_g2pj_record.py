#!/usr/bin/env python3
"""The a27 G2-PJ execution record, built from the production outputs, the gate / time logs and the before / after states. Reads no pixel.
The byte-identity comparison uses only recorded digests: the run's encoded_sha256 per view against the preflight's stored jpeg_sha256.

  a27_g2pj_record.py --out a27_g2pj_execution_record.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'graph_pipeline/attention_lane'))
from acquisition import common as CO, g2_parity_jpeg as GPJ

W, B = CO.WORK, CO.BULK; L = W / 'logs'
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); out = W / a.out
if out.exists(): sys.exit(f'refused: {out} exists')
rec = lambda p: dict(path=str(p), sha256=CO.sha(p))
sd = B / 'a27_g2pj/g2pj'; R = CO.load_json(sd / 'g2pj.json'); rc = R['receipt']; ex = W / 'acquisition_recipe_a27_g2pj_execution.json'; base = W / 'acquisition_recipe_a26_g2pj.json'; pre = B / 'a26_g2pj/g2pj_preflight'
if rc['stage'] != GPJ.S_RUN.name or rc['code'] != CO.code_hashes(GPJ.CODE) or rc['recipe_sha256'] != CO.sha(ex): sys.exit('refused: the run record was not made by the current G2-PJ code under the execution recipe')
for k, e in rc['outputs'].items():
    if CO.sha(sd / e['path']) != e['sha256']: sys.exit(f'refused: output {k} differs from its receipt')
M = pd.read_parquet(sd / 'metrics.parquet'); V = pd.read_parquet(pre / 'views.parquet'); X = M.merge(V[['observation_id', 'jpeg_sha256', 'payload_size']], on='observation_id', how='left'); res = CO.load_json(sd / 'results.json')
ident = dict(views=int(len(X)), byte_identical=int((X.encoded_sha256 == X.jpeg_sha256).sum()), size_equal=int((X.encoded_bytes == X.payload_size).sum()), encoded_zero_difference=int((X.encoded_mean_abs == 0).sum()),
             floor_equals_unencoded=int((X.floor_mean_abs == X.unencoded_mean_abs).sum()), unencoded_equals_a24=int(np.isclose(X.unencoded_mean_abs, X.a24_mean_abs, atol=1e-9).sum()), a24_failed_views=int((~X.a24_passed).sum()))
per_view = X[['observation_id', 'capture', 'provider_view', 'a24_passed', 'a24_mean_abs', 'a24_p99_abs', 'unencoded_mean_abs', 'unencoded_p99_abs', 'encoded_mean_abs', 'encoded_p99_abs', 'floor_mean_abs', 'unencoded_signed_grey', 'encoded_signed_grey', 'encoded_bytes', 'payload_size']].assign(byte_identical=(X.encoded_sha256 == X.jpeg_sha256).values)
dif = CO.load_json(W / 'a27_g2pj_recipe_diff.json')
tl = dict(l.strip().split(': ', 1) for l in (L / 'a27_g2pj_time.txt').read_text().splitlines() if ': ' in l)
gate = [l.strip() for l in Path('/home/jubooz/landscape_signatures/v2_data/logs/gated_queue.log').read_text().splitlines() if '[a27-g2pj ' in l]
st = lambda f: (L / f).read_text().splitlines()
b, af = CO.load_json(W / 'a27_before_state.json'), CO.load_json(W / 'a27_after_state.json'); xo = CO.load_json(sd / 'exposure.json')
doc = dict(schema='a27-g2pj-execution-record-v1', at=CO.now(),
           release=dict(review=rec(W / 'reviews/a26/review.md'), request=rec(W / 'reviews/a26/request_a27.txt'), ack=rec(W / 'handoff_ack_a27.json'), base=dict(rec(base), expected='cda1713fda01c64c1bcd6d1ba0d9a9aeb0572018ed2cd24168505373e275ac11'),
                        preflight_record=dict(rec(pre / 'g2pj_preflight.json'), expected='6838eece973ba3915d2dc7732b13bfb877e315a82632156b8e29ad8edc403de1')),
           recipe_diff=dict(execution=rec(ex), changed=dif['changed'], diff=dif['diff'], only_release_fields=sorted({k.split('.')[1] for k in dif['changed']}) == sorted(GPJ.EXECUTION_FIELDS)),
           command='CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SETTLE_S=20 /usr/bin/time -v scripts/one_off/_gated_run.sh 8 a27-g2pj <baukultur_vpr python> scripts/acquisition/run_acquisition.py --recipe <W>/acquisition_recipe_a27_g2pj_execution.json --out <BULK>/a27_g2pj g2_parity_jpeg',
           admission=dict(cpu=dict(started=st('a27_g2pj_started.txt'), finished=st('a27_g2pj_finished.txt'), statement='load average and available memory recorded at launch and at the end (24 logical CPUs; load 0.28 at launch); the run is single-process CPU'), gate=gate, ram_reservation_gib=8),
           rc=0, resources=dict(peak_rss_gib=round(int(tl['Maximum resident set size (kbytes)']) / 2 ** 20, 3), user_s=float(tl['User time (seconds)']), system_s=float(tl['System time (seconds)']), wall=tl['Elapsed (wall clock) time (h:mm:ss or m:ss)'], stage_seconds=res['seconds'], gpu=0, network=0,
                                bulk_mib=af['g2pj_bulk_mib'], storage_forecast_mib=round(int(CO.load_json(base)['g2pj']['resources']['forecast_bytes']) / 2 ** 20, 1), runtime=res['runtime']),
           log=dict(rec(L / 'a27_g2pj_run.log'), note='empty: g2_parity_jpeg prints nothing on a fresh run; the gate lines, the receipt and the outputs are the run evidence'),
           record=rec(sd / 'g2pj.json'), outputs={k: e['sha256'] for k, e in rc['outputs'].items()},
           registration=dict(entry=xo['name'], test_identity=xo['test_identity'], how=xo['registration'], units=len(xo['units']), new_units=0, history=dict(before=b['history'], after=af['history'])),
           results=dict(original=res['original'], unencoded=res['unencoded'], encoded=res['encoded'], control=CO.load_json(sd / 'control.json')),
           identity=dict(ident, statement='every re-encoded render is byte-identical to the stored producer JPEG (recorded digests and sizes); the encoded round trip therefore differs by exactly 0 from the stored crop, and each view\'s a24 difference equals its JPEG compression floor'),
           per_view=per_view.round(6).to_dict(orient='records'),
           interpretation=['the a24 G2-P verdict stands: NOT recovered under its criterion (23 / 32); G2-PJ is a development diagnostic and never a retroactive pass or a camera qualification',
                           'on these 32 crops, the pinned route plus ONE producer-equivalent encoding reproduces the stored bytes exactly; the nine a24 intensity failures are the comparison of an unencoded render against a JPEG',
                           'scope: 32 dependent crops from 8 panoramas, one route, the installed runtime (Pillow 11.1.0 / libjpeg 9.0); byte identity on this panel does not establish it on other panoramas or for the unrecorded historical runtime in general'],
           completed_reuse=rec(W / 'a27_reuse_evidence.json'), states=dict(before=rec(W / 'a27_before_state.json'), after=rec(W / 'a27_after_state.json'), delta=af['delta']),
           statement='executed exactly as released: the a26 base / preflight, the four release fields only, 8 panoramas / 32 crops / 240 cached tiles, zero network / GPU / new units, central 8 GiB gate, pinned runtime')
assert ident['byte_identical'] == ident['views'] == 32 and doc['recipe_diff']['only_release_fields'] and af['delta']['ledgers_unchanged'] and af['delta']['history_plus_exact_entry']
CO.save_json(out, doc); print(json.dumps(dict(identity=ident, peak=doc['resources']['peak_rss_gib'], gate=gate)))
