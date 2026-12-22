#!/usr/bin/env python3
"""Run a fresh all-shard hash holdout for the predeclared atom gate."""
import json
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import select_national_part_control_holdout as N

PREVIOUS = N.OUT / 'selected.parquet'
VOIDED = N.PANEL / 'apparatus_atom_gate_transfer/selected.parquet'
OUT = N.PANEL / 'apparatus_atom_gate_transfer_independent'
SPEC = ROOT / 'v2/apparatus_atom_gate_transfer_20260925.md'
ORIGINAL_EXCLUSIONS = N.exclusions
SALT = np.uint64(int.from_bytes(hashlib.sha256(
    b'apparatus-atom-gate-transfer-20260925-independent-v2').digest()[:8], 'little'))


def independent_hash64(a):
    with np.errstate(over='ignore'):
        z = np.asarray(a, np.uint64) ^ SALT
        z = z + np.uint64(0x9e3779b97f4a7c15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        return z ^ (z >> np.uint64(31))


def exclusions():
    held, files = ORIGINAL_EXCLUSIONS()
    assert PREVIOUS.exists() and VOIDED.exists()
    held.update(pd.read_parquet(PREVIOUS, columns=['global_index']).global_index.astype(int))
    held.update(pd.read_parquet(VOIDED, columns=['global_index']).global_index.astype(int))
    return held, [*files, PREVIOUS, VOIDED]


def configure():
    N.hash64 = independent_hash64
    N.OUT = OUT
    N.SPEC = SPEC
    N.exclusions = exclusions


def bind_driver(name):
    path = OUT / name
    d = json.loads(path.read_text())
    d['driver_sha256'] = N.sha(Path(__file__))
    N.write_json(path, d)


def run(stage):
    configure()
    if stage == 'battery':
        N.battery()
        assert len(np.unique(independent_hash64(np.arange(1000)))) == 1000
        bind_driver('battery.json')
    elif stage == 'select':
        N.select()
        selected = pd.read_parquet(OUT / 'selected.parquet')
        previous = pd.read_parquet(PREVIOUS, columns=['global_index'])
        voided = pd.read_parquet(VOIDED, columns=['global_index'])
        assert not selected.global_index.isin(previous.global_index).any()
        assert not selected.global_index.isin(voided.global_index).any()
        near = np.abs(selected.global_index.to_numpy()[:,None] -
            pd.concat((previous.global_index, voided.global_index)).to_numpy()[None,:]) <= 10
        nearby = int(near.any(axis=1).sum())
        assert nearby <= 3, f'too many near-adjacent prior rows: {nearby}'
        bind_driver('selection_complete.json')
        receipt = json.loads((OUT / 'selection_complete.json').read_text())
        receipt['near_prior_within_10_rows'] = nearby
        receipt['salt_hex'] = f'{int(SALT):016x}'
        N.write_json(OUT / 'selection_complete.json', receipt)
    elif stage == 'render':
        N.render()
        bind_driver('render_complete.json')
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'select', 'render')
    run(sys.argv[1])
