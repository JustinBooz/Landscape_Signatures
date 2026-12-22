#!/usr/bin/env python3
"""Export candidate-coordinate predictions from the existing frozen CPU model.

No fitting, corpus decoding, GPU work, coordinate substitution or nearest-site
imputation. Both temporal endpoints deliberately share the before-place context.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'graph_pipeline'), str(ROOT / 'scripts/one_off')]
BASE = ROOT / 'outputs/human_study_20261001/reselection_20261013/sets_10images'
OUT = ROOT / 'outputs/human_study_20261001/set_design_10_20261013/geography'
REL = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
NAT = Path('/media/jubooz/DISK_4/study_panel_20261010/national')

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()

def main():
    start = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    assets = json.loads((BASE / 'ASSETS.json').read_text())
    xy = np.load(BASE / 'site_xy.npy')
    old = np.load(BASE / 'geographic8.npy')
    with np.load(NAT / 'geo_basis.npz') as z:
        basis = {k: np.array(z[k]) for k in ('c', 'U')}
    final = json.loads((REL / 'production/final.json').read_text())
    assert final['primary'] == assets['model']
    item = final['models'][final['primary']]
    state_path = Path(item['axes']['state'])
    expected = item['two_component']['state_two_component']['sha256']
    print('Verifying frozen state SHA-256', flush=True)
    assert sha(state_path) == expected, 'Frozen state changed'
    from study_panel_selector_20261010 import instrument, geo_at
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    print('Loading existing frozen instrument on CPU', flush=True)
    inst = instrument()
    unique, inverse = np.unique(xy, axis=0, return_inverse=True)
    result = []
    with torch.no_grad(), threadpool_limits(2):
        for a in range(0, len(unique), 16):
            result.append(geo_at(unique[a:a+16], inst, basis))
            print(f'Predicted {min(a+16,len(unique))}/{len(unique)} places', flush=True)
    values = np.concatenate(result)[inverse]
    assert np.isfinite(values).all() and values.shape == old.shape
    known = np.isfinite(old).all(axis=1)
    error = np.abs(values[known] - old[known])
    # Cached reference predictions use float16 scene-score storage. The check
    # verifies agreement at that declared precision, not float64 equality.
    assert error.max() < 0.002, f'Cached prediction mismatch: {error.max()}'
    for p in assets['temporal_pairs']:
        assert np.array_equal(values[p['before_row']], values[p['after_row']])
    dest = OUT / 'geographic8.npy'
    np.save(dest, values)
    rec = dict(complete=True, model=assets['model'], rows=len(values), unique_places=len(unique),
        exact_coordinate_evaluation=True, reused_frozen_model=True, model_fit=False, gpu=False,
        assets_sha256=sha(BASE/'ASSETS.json'), coordinate_sha256=sha(BASE/'site_xy.npy'),
        state_path=str(state_path), state_sha256=expected,
        basis_path=str(NAT/'geo_basis.npz'), basis_sha256=sha(NAT/'geo_basis.npz'),
        output=str(dest), output_sha256=sha(dest), code_sha256=sha(__file__),
        known_single_rows=int(known.sum()), cached_single_max_abs_error=float(error.max()),
        cached_single_rms_error=float(np.sqrt(np.mean(error**2))),
        validation_tolerance=0.002,
        meaning='Intact-reference geographic prediction in existing rank-eight affine coordinates; both temporal dates share current before-site context, not historical change.',
        boundary='Not observed visual scores or measured human responses; final field stimuli still need their own visual scores.',
        seconds=time.time()-start, created_at=datetime.now(timezone.utc).isoformat())
    (OUT/'DONE.json').write_text(json.dumps(rec, indent=2)+'\n')
    print(json.dumps(rec, indent=2), flush=True)

if __name__ == '__main__': main()
