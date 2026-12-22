#!/usr/bin/env python
"""Real-artefact mutation check of the r3 release verifier (review R4-2): scratch copies of the bounded folder (atoms / fits / inputs /
ladder linked read-only, evaluation copied) are altered one way each and must be refused; the untouched copy must verify. Writes
certify/release_mutation_check.json. The real bounded folder is never modified."""
import sys, json, shutil, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/jubooz/landscape_signatures/graph_pipeline/attention_lane')
from biel_field_ms_r3 import release as RL, common as C
G = Path('/home/jubooz/landscape_signatures/v2_data/biel_field_multiscale_20261019_r3'); B = G / 'bounded'; cfg = json.load(open(B / 'recipe_bounded.json')); res = {}
def scratch(td):
    o = Path(td); (o / 'runs/capture_fold_0').mkdir(parents=True)
    for s in ('inputs', 'ladder'): (o / s).symlink_to(B / s)
    for s in ('fits',): (o / 'runs/capture_fold_0' / s).symlink_to(B / 'runs/capture_fold_0' / s)
    shutil.copytree(B / 'runs/capture_fold_0/evaluation', o / 'runs/capture_fold_0/evaluation'); (o / 'runs/capture_fold_0/atoms').mkdir()
    for f in (B / 'runs/capture_fold_0/atoms').iterdir(): (o / 'runs/capture_fold_0/atoms' / f.name).symlink_to(f)
    return o
def rows_scores(o):
    ev = o / 'runs/capture_fold_0/evaluation'; Z = dict(np.load(ev / 'rows.npz')); k = 'field_neighbour__es_bands'; Z[k] = np.where(np.arange(len(Z[k])) % 2, -99.0, 99.0).astype(Z[k].dtype); np.savez(ev / 'rows.npz', **Z)
def atoms_npz(o):
    a = o / 'runs/capture_fold_0/atoms/atoms.npz'; a.unlink(); np.savez(a, atoms=np.arange(3))
def complete_removed(o): (o / 'runs/capture_fold_0/evaluation/complete.json').unlink()
cases = dict(untouched=None, rows_npz_scores_to_plus_minus_99=rows_scores, atoms_npz_replaced=atoms_npz, completion_record_removed=complete_removed)
for name, fn in cases.items():
    with tempfile.TemporaryDirectory(dir=str(G)) as td:
        o = scratch(td)
        if fn: fn(o)
        v = RL.verify(cfg, o, 'A', production=False); res[name] = dict(verified=bool(v['ok']), missing=v['missing_required'])
        print(name, 'verified' if v['ok'] else 'REFUSED', v['missing_required'][:2], flush=True)
ok = res['untouched']['verified'] and not any(res[k]['verified'] for k in res if k != 'untouched'); res['expected_outcome'] = ok
c = C.load_json(B / 'runs/capture_fold_0/evaluation/complete.json'); res['completion_record_keys'] = sorted(c); res['written'] = C.now(); res['code'] = C.code_hashes()
C.save_json(G / 'certify/release_mutation_check.json', res); print('expected outcome:', ok)
