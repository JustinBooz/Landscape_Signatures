#!/usr/bin/env python
"""Measured finalisation costs for the forecast (review R4-1): (1) the cross-family comparison on ten full-size fold payloads (copies of the
measured full-row capture-fold rows.npz, with completion records) including their authentication; (2) sha256 throughput on a real atoms
archive (verification hashes every atoms / model / payload file); (3) the receipt writer on the bounded folder. Writes certify/finalisation_timing.json."""
import sys, time, json, shutil, tempfile, subprocess, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_ms_r3 import release as RL, common as C
R = Path('/home/jubooz/landscape_signatures'); R2 = R / 'v2_data/biel_field_multiscale_20261018_r2'; G = R / 'v2_data/biel_field_multiscale_20261019_r3'
src = R2 / 'timing_cpu_fullrow/runs/capture_fold_0/evaluation'; Z = dict(np.load(src / 'rows.npz')); n = len(Z['rows']); out = {}
cfg = json.load(open(R / 'config/biel_field_ms_recipe_20261019_r3.json'))
with tempfile.TemporaryDirectory(dir=str(G)) as td:
    td = Path(td); (td / 'inputs').mkdir(); ident = dict(protocols={})
    for fam in ('capture_fold', 'campaign_fold'):
        for k in range(5):
            p = f'{fam}:{k}'; rd = td / 'runs' / p.replace(':', '_'); ev = rd / 'evaluation'; (rd / 'atoms').mkdir(parents=True); ev.mkdir()
            np.savez(rd / 'atoms/atoms.npz', a=np.arange(4)); am = dict(status='complete', binding='b', atoms_npz_sha256=C.sha_file(rd / 'atoms/atoms.npz')); C.save_json(rd / 'atoms/atoms.json', am)
            rows = Z['rows'] + 10 ** 7 * (k + 1); np.savez(ev / 'rows.npz', **dict(Z, rows=rows)); shutil.copy(src / 'scores.json', ev / 'scores.json')
            pr = dict(fit_rows_sha256='f', stop_rows_sha256='s', scored_rows_sha256=C.sha_array(rows)); ident['protocols'][p] = dict(sizes=dict(fit=1, stop=1, scored=n), **pr)
            C.save_json(ev / 'complete.json', RL.completion_record(ev, p, pr, rows, False, am, {}, dict(sha256=None), {}))
    C.save_json(td / 'inputs/identity.json', ident)
    t0 = time.time(); RL.compare_stage(cfg, td, lambda *_: None, production=True); out['compare_seconds'] = round(time.time() - t0, 1)
    t0 = time.time(); ok, info = RL.verify_compare(td); out['verify_compare_seconds'] = round(time.time() - t0, 1); out['verify_compare_ok'] = ok
out['fold_rows'] = int(n)
a = R2 / 'bounded_final/runs/capture_fold_0/atoms/atoms.npz'; t0 = time.time(); C.sha_file(a); dt = time.time() - t0; gb = a.stat().st_size / 2 ** 30
out['sha256_gb_per_s'] = round(gb / dt, 3); out['atoms_npz_gb'] = round(gb, 2)
# the receipt writer runs on a SCRATCH folder that only links to the bounded inputs: it writes its receipt there and never into the r2 generation
with tempfile.TemporaryDirectory(dir=str(G)) as td:
    for sub in ('runs', 'inputs', 'ladder', 'export'): (Path(td) / sub).symlink_to(R2 / 'bounded_final' / sub)
    t0 = time.time(); p = subprocess.run([sys.executable, str(R / 'scripts/biel_field_ms_r3/write_receipt_ms_r3.py'), '--out', td, '--recipe', str(R / 'config/biel_field_ms_recipe_20261019_r3.json')], capture_output=True, text=True)
    out['receipt_seconds'] = round(time.time() - t0, 1); out['receipt_rc'] = p.returncode; out['receipt_bytes'] = (Path(td) / 'engineering_receipt.json').stat().st_size if (Path(td) / 'engineering_receipt.json').exists() else None
out['written'] = C.now(); out['code'] = C.code_hashes(); C.save_json(G / 'certify/finalisation_timing.json', out); print(json.dumps(out, indent=1)[:600])
