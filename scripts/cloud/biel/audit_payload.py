"""Bounded real-data oracle: exported tensors versus original normalization.

Reads 16 fixed, evenly spaced observations (including first/last); no outcomes,
fitting or GPU access. Full-file checksums separately cover all payload bytes.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from common import sha, save_json, verified_manifest

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('bundle', type=Path)
    ap.add_argument('--receipt', required=True, type=Path)
    a = ap.parse_args()
    verified_manifest(a.bundle)
    sys.path.insert(0, str(a.bundle / 'source/place_model'))
    import train as TR
    import model as M
    M.set_grid(33)
    specs = json.loads((a.bundle / 'tensors.json').read_text())
    T = {k: np.load(a.bundle / p, mmap_mode='r') for k, p in specs.items()}
    rows = np.unique(np.linspace(0, len(T['global_index']) - 1, 16).astype(int))
    keys = ['global_index', 'e_cell', 'atoms_id', 'atoms_act', 'al_q', 'al_s',
            'logd', 'disp', 'valid_share', 'tier', 'normal_class', 'horizon', 'parts', 'camera']
    c = {k: np.load(a.bundle / 'tokens' / f'{k}.npy', mmap_mode='r')[rows] for k in keys}
    rel = pd.read_parquet(a.bundle / 'metadata/relations_layer12.parquet',
                          filters=[('global_index', 'in', c['global_index'].tolist())])
    oracle = TR.build_tensors(c, rel)
    for key, value in oracle.items():
        if not np.array_equal(value, T[key][rows], equal_nan=True):
            raise ValueError(f'exported tensor differs from original normalization: {key}')
    save_json(a.receipt, dict(status='passed', observations=len(rows),
              global_indices=c['global_index'].tolist(), tensor_keys=sorted(oracle),
              manifest_sha256=sha(a.bundle / 'manifest.json'),
              empirical_validation='not_run', human_validation='not_run'))
    print(f'{len(oracle)} tensor fields match on {len(rows)} fixed real observations')
