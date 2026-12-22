#!/usr/bin/env python
"""Real-row check: the sparse pair selection (stages.top_pairs_sparse) reproduces campaign 2's stored supported pairs for identical fit rows."""
import sys, time, json, numpy as np
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_ms_r2 import data as DA, stages as ST, common as C
from pathlib import Path
B = Path('/home/jubooz/landscape_signatures/v2_data/biel_field_multiscale_20261018_r2/bounded'); T = DA.Table('prod_geo_detached', out=B, log=lambda *a: None); folds, _ = DA.load_folds(); res = {}
for prot in ('capture_fold:0', 'region_fold:3'):
    pr = DA.resolve_protocol(T, prot, folds, 0.1, 20261016); cd = C.CAMPAIGN2 / 'readout' / f"prod_geo_detached__{prot.replace(':', '_')}"; ref = np.load(cd / 'supported_pairs.npy'); c = json.load(open(cd / 'protocol.json'))
    t0 = time.time(); arr, kn = ST.top_pairs_sparse(T.presence, pr['fit'], T.V, 256, 20); res[prot] = dict(fit_rows_identical=c['fit_rows_sha256'] == pr['fit_rows_sha256'], atoms_considered=int(kn), seconds=round(time.time() - t0, 1), identical_to_campaign2=bool(np.array_equal(arr, ref)), pairs=int(len(arr)))
    print(prot, res[prot], flush=True)
C.save_json('/home/jubooz/landscape_signatures/v2_data/biel_field_multiscale_20261018_r2/certify/pairs_check.json', dict(res, code=C.code_hashes(), written=C.now()))
