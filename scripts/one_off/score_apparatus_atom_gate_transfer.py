#!/usr/bin/env python3
"""Prospective national transfer of component × atom1109 apparatus cue."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import score_national_part_control_holdout as S

BASE = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes/apparatus_atom_gate_transfer_independent'
SPEC = ROOT / 'v2/apparatus_atom_gate_transfer_20260925.md'
CODES = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
ATOM = 1109


def gate_decision(mask, atom):
    assert mask.shape == atom.shape == (64,)
    return bool(mask.any() and float(atom[mask].sum()) > 0.)


def configure():
    S.BASE = BASE
    S.SEG = BASE / 'segmenter'
    S.OUT = BASE / 'candidate'
    S.SPEC = SPEC


def bind_driver(path):
    d = json.loads(path.read_text())
    d['driver_sha256'] = S.sha(Path(__file__))
    S.write_json(path, d)


def atom_cells(stem, global_index):
    gi = np.load(CODES / f'{stem}.global_index.npy', mmap_mode='r')
    local = np.flatnonzero(gi == global_index)
    assert len(local) == 1
    j = int(local[0])
    out = np.zeros(64, np.float32)
    with np.load(CODES / f'{stem}.codes.npz', allow_pickle=False) as z:
        ip, ix, value = z['indptr'], z['indices'], z['data']
        for cell in range(64):
            sl = slice(ip[j * 64 + cell], ip[j * 64 + cell + 1])
            out[cell] = np.asarray(value[sl], np.float32)[ix[sl] == ATOM].sum()
    assert np.all(np.isfinite(out)) and np.all(out >= 0)
    return out


def gate():
    complete = json.loads((S.OUT / 'complete.json').read_text())
    assert complete['complete'] and complete['photos'] == 96
    selected = pd.read_parquet(BASE / 'selected.parquet')
    candidate = pd.read_parquet(S.OUT / 'per_image.parquet')
    joined = selected.merge(candidate[['global_index', 'apparatus_coverage',
        'apparatus_cells']], on='global_index', validate='one_to_one')
    records = []
    for row in joined.itertuples():
        cover = np.asarray(row.apparatus_coverage, np.float32)
        mask = cover >= .5
        assert int(mask.sum()) == row.apparatus_cells
        atom = atom_cells(row.embedding_stem, int(row.global_index)) if mask.any() else np.zeros(64, np.float32)
        mass = float(atom[mask].sum())
        joint = gate_decision(mask, atom)
        records.append(dict(global_index=int(row.global_index),
            image_uid=row.image_uid, source=row.source,
            component_cells=int(mask.sum()), atom1109_candidate_mass=mass,
            joint_cells=int(mask.sum()) if joint else 0,
            atom1109_total_mass=float(atom.sum())))
    d = pd.DataFrame(records).sort_values(['source', 'global_index'])
    assert len(d) == 96 and d.global_index.is_unique
    assert (d.joint_cells <= d.component_cells).all()
    out = BASE / 'atom_gate'
    out.mkdir(exist_ok=True)
    d.to_parquet(out / 'per_image.parquet', index=False)
    summary = d.groupby('source').agg(n=('global_index', 'size'),
        component_photos=('component_cells', lambda x: int((x > 0).sum())),
        component_cells=('component_cells', 'sum'),
        joint_photos=('joint_cells', lambda x: int((x > 0).sum())),
        joint_cells=('joint_cells', 'sum')).reset_index()
    assert summary.n.eq(12).all()
    summary.to_csv(out / 'source_summary.csv', index=False)
    S.write_json(out / 'complete.json', dict(complete=True, photos=96,
        component_photos=int(d.component_cells.gt(0).sum()),
        joint_photos=int(d.joint_cells.gt(0).sum()),
        component_cells=int(d.component_cells.sum()),
        joint_cells=int(d.joint_cells.sum()),
        inputs={str(p): S.sha(p) for p in (SPEC, Path(__file__),
            BASE / 'selected.parquet', S.OUT / 'complete.json')},
        products={p: S.sha(out / p) for p in ('per_image.parquet', 'source_summary.csv')},
        scope='Prospective joint rule on unreviewed all-shard originals; no adopted mask'))
    print(summary.to_string(index=False))


def run(stage):
    configure()
    if stage == 'battery':
        mask = np.zeros(64, bool); mask[-1] = True
        atom = np.zeros(64, np.float32)
        assert not gate_decision(mask, atom)
        atom[0] = 2.
        assert not gate_decision(mask, atom)
        atom[-1] = .001
        assert gate_decision(mask, atom)
        S.battery()
        bind_driver(S.OUT / 'battery.json')
    elif stage == 'segment':
        S.segment()
        bind_driver(S.SEG / 'complete.json')
    elif stage == 'evaluate':
        S.evaluate()
        bind_driver(S.OUT / 'complete.json')
        gate()
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'segment', 'evaluate')
    run(sys.argv[1])
