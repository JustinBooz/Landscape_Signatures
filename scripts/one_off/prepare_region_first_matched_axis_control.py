#!/usr/bin/env python3
"""Exact-row baseline bundle for region-first PCA comparison."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(GP))
from explanatory_axes import cli as C

SRC = GP / 'outputs_v2_vitl_regionfirst_geometry'
NEW = SRC / 'explanatory_axes_20260924'
OUT = SRC / 'explanatory_axes_matched_baseline_20260925'
BASE = GP / 'outputs_v2_vitl_tunnel_filtered_20260924'
SPEC = ROOT / 'v2/region_first_matched_axis_control_20260925.md'
N, D = 16_576_564, 1024


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def battery():
    original = np.array([1,3,4], np.int32)
    selected = np.array([0,2], np.int64)
    mapped = original[selected]
    assert mapped.tolist() == [1,4] and np.all(np.diff(mapped)>0)
    OUT.mkdir(exist_ok=True)
    C.atomic_json(OUT / 'adapter_battery.json', dict(complete=True, checks=2,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}))
    print('matched baseline adapter battery PASS 2')


def main():
    b=json.loads((OUT/'adapter_battery.json').read_text())
    assert b['complete'] and b['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__))}
    assert json.loads((SRC/'audit.json').read_text())['ok']
    assert (NEW/'prepare.done.json').exists()
    meta,a,_=C.load_bundle(NEW/'input')
    original=np.load(SRC/'original_row.npy',mmap_mode='r')
    mapped=np.asarray(original[a['rows']],np.int64)
    assert len(mapped)==len(a['rows']) and np.all(np.diff(mapped)>0)
    source=dict(path=str(BASE/'iso_embeddings_normed.mmap'),
                shape=[N,D],dtype='float16',format='raw',
                variant='vitl_tunnel_v2_matched_regionfirst')
    C.open_embeddings(source)
    provenance=dict(variant='vitl_tunnel_v2_matched_regionfirst',
        new_bundle=C.identity(NEW/'input/bundle.json'),
        new_prepare_receipt=C.identity(NEW/'prepare.done.json'),
        original_row=C.identity(SRC/'original_row.npy'),
        source_reconstruction=C.identity(BASE/'complete.json'))
    key=C.digest({'instrument':C.instrument_identity(),
        'source':C.identity(source['path'],False),
        'provenance':provenance,'weighting':'scene',
        'adapter':sha(Path(__file__)),'spec':sha(SPEC)})
    if C.receipt(OUT,'prepare',key):
        print('matched baseline bundle checkpoint verified')
        return
    C.write_bundle(OUT/'input',source,mapped,a['uids'],a['xy'],a['place'],
                   'scene',provenance)
    _,control,_=C.load_bundle(OUT/'input')
    for name in ('uids','xy','place','weights','folds'):
        assert np.array_equal(a[name],control[name]),name
    assert np.array_equal(control['rows'],mapped)
    C.receipt(OUT,'prepare',key,[OUT/'input/bundle.json'])
    print('matched baseline axis bundle prepared',len(mapped),flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':main}[sys.argv[1]]()
