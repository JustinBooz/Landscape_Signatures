#!/usr/bin/env python3
"""Checkpointed full-corpus regional atom-role evidence, not a mask."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
import evaluate_within_image_atom_validation as E

GP = ROOT / 'graph_pipeline'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923'
CODES = E.CODES
ROLES = E.ROLES
SPEC = ROOT / 'v2/exterior_part_evidence_ledger_20260925.md'
OUT = GP / 'outputs_v2_vitl_exterior_part_evidence_20260925'
N = 16_576_564
SHARDS = 2028


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(tmp, path)


def shares(R, role, valid):
    """Nuisance and exterior role-mass fractions, in that order."""
    assert R.shape[1] == 32768 and len(role) == 32768 and len(valid) == R.shape[0]
    assert np.isfinite(R.data).all() and np.all(R.data >= 0)
    total = np.asarray(R.sum(axis=1), np.float64).ravel()
    weights = np.column_stack(((role == 1) | (role == 3), role == 0)).astype(np.float32)
    numerator = np.asarray(R @ weights, np.float64)
    result = np.full((R.shape[0], 2), np.nan, np.float32)
    good = valid & (total > 0)
    result[good] = (numerator[good] / total[good, None]).astype(np.float32)
    assert np.all(result[good] >= -1e-6) and np.all(result[good] <= 1+1e-6)
    assert np.isnan(result[~good]).all()
    return result


def battery():
    R = sparse.csr_matrix([[1., 2., 3., 4., 5.], [0., 0., 0., 0., 0.]], dtype=np.float32)
    R = sparse.hstack([R, sparse.csr_matrix((2, 32763))], format='csr')
    role = np.zeros(32768, np.uint8)
    role[:5] = [0, 1, 2, 3, 4]
    q = shares(R, role, np.array([True, True]))
    assert np.allclose(q[0], [6/15, 1/15]) and np.isnan(q[1]).all()
    assert np.isnan(shares(R, role, np.array([False, False]))).all()
    OUT.mkdir(exist_ok=True)
    write_json(OUT / 'battery.json', dict(complete=True, checks=4,
        inputs={str(p): sha(p) for p in [SPEC, Path(__file__)]}))
    print('part-evidence battery PASS 4')


def contract():
    inventory = json.loads((INDEX / 'inventory.json').read_text())
    assert len(inventory) == SHARDS and sum(int(x['frames']) for x in inventory) == N
    return dict(rows=N, shards=SHARDS, shape_per_row=[64, 2], dtype='float16',
        channels=['capture_plus_tunnel_mass_share', 'landscape_mass_share'],
        purpose='evidence only; no cell exclusion',
        inputs={str(p):sha(p) for p in [SPEC, Path(__file__), ROLES,
                                       INDEX/'inventory.json']})


def load_shard(stem, role):
    index = CODES / f'{stem}.global_index.npy'
    norm = CODES / f'{stem}.norms.npy'
    code = CODES / f'{stem}.codes.npz'
    gi = np.load(index, mmap_mode='r')
    values = np.load(norm, mmap_mode='r')
    with np.load(code, allow_pickle=False) as z:
        R = sparse.csr_matrix((z['data'].astype(np.float32), z['indices'], z['indptr']),
                              shape=tuple(z['shape']))
    assert R.shape == (len(gi)*64, 32768) and len(values) == len(gi)*64
    assert np.array_equal(gi, np.arange(gi[0], gi[0]+len(gi)))
    score = shares(R, role, np.isfinite(values)&(values>0)).reshape(len(gi), 64, 2)
    return gi, score, dict(code_sha256=sha(code), index_sha256=sha(index),
                           norms_sha256=sha(norm))


def pilot():
    b = json.loads((OUT/'battery.json').read_text())
    assert b['complete'] and b['inputs'] == {str(p):sha(p) for p in [SPEC,Path(__file__)]}
    role, _ = E.atom_fields()
    reference = pd.read_parquet(
        GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout/joint_nuisance_evaluation/cells.parquet')
    choices = [1226164, 4976544, 9767227]
    selected = pd.read_parquet(
        GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout/selected.parquet')
    q = selected[selected.global_index.isin(choices)]
    assert len(q) == 3 and set(q.global_index) == set(choices)
    checks=[]
    for row in q.itertuples():
        gi, score, inputs = load_shard(row.embedding_stem, role)
        pos = np.searchsorted(gi, int(row.global_index))
        assert gi[pos] == row.global_index
        expected=reference[reference.global_index.eq(row.global_index)].sort_values('cell')
        assert len(expected)==64
        target=np.column_stack([expected.joint_nuisance, expected.landscape_consistent])
        err=float(np.max(np.abs(score[pos]-target)))
        assert err < 2e-5, (row.global_index,err)
        compressed=score[pos].astype(np.float16).astype(np.float32)
        err16=float(np.max(np.abs(compressed-target)))
        assert err16 < .0005, (row.global_index,err16)
        checks.append(dict(global_index=int(row.global_index), stem=row.embedding_stem,
                           max_reference_error=err, max_float16_error=err16,
                           inputs=inputs))
    write_json(OUT/'pilot.json', dict(complete=True, contract=contract(), checks=checks))
    print('part-evidence pilot PASS 3 exact reviewed photographs')


def run():
    p = json.loads((OUT/'pilot.json').read_text())
    ct = contract()
    assert p['complete'] and p['contract'] == ct
    OUT.mkdir(exist_ok=True); (OUT/'parts').mkdir(exist_ok=True)
    cp=OUT/'contract.json'
    if cp.exists(): assert json.loads(cp.read_text()) == ct
    else: write_json(cp,ct)
    role, _ = E.atom_fields()
    inventory=json.loads((INDEX/'inventory.json').read_text())
    next_row=0; done=[]
    for count,item in enumerate(inventory,1):
        stem=item['stem']; size=int(item['frames'])
        idx=CODES/f'{stem}.global_index.npy'
        gi=np.load(idx,mmap_mode='r')
        assert len(gi)==size and int(gi[0])==next_row
        next_row += size
        dest=OUT/'parts'/f'{stem}.scores.npy'
        receipt=OUT/'parts'/f'{stem}.json'
        key=dict(contract_sha256=sha(cp), code_sha256=sha(CODES/f'{stem}.codes.npz'),
                 index_sha256=sha(idx), norms_sha256=sha(CODES/f'{stem}.norms.npy'))
        if receipt.exists():
            r=json.loads(receipt.read_text())
            assert r['key']==key and r['rows']==size and r['sha256']==sha(dest)
        else:
            _, score, inputs=load_shard(stem,role)
            assert inputs == {k:v for k,v in key.items() if k!='contract_sha256'}
            tmp=dest.with_suffix('.tmp')
            with open(tmp,'wb') as f: np.save(f,score.astype(np.float16))
            os.replace(tmp,dest)
            r=dict(stem=stem, row0=int(gi[0]), rows=size, key=key,sha256=sha(dest),
                   valid_cells=int(np.isfinite(score[:,:,0]).sum()))
            write_json(receipt,r)
        done.append(r)
        if count%25==0 or count==SHARDS:
            write_json(OUT/'progress.json',dict(shards=count,total=SHARDS,rows=next_row))
            print('part-evidence',count,'/',SHARDS,'rows',next_row,flush=True)
    assert next_row==N and len(done)==SHARDS
    write_json(OUT/'complete.json',dict(complete=True,contract=ct,rows=N,
        shards=SHARDS,valid_cells=sum(x['valid_cells'] for x in done),
        receipt_hashes={x['stem']:sha(OUT/'parts'/f"{x['stem']}.json") for x in done}))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','pilot','run')
    {'battery':battery,'pilot':pilot,'run':run}[sys.argv[1]]()
