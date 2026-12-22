#!/usr/bin/env python3
"""Observed-footprint Gaussian overlap, independent of atom-field sketching."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import reconstruct_exterior_mask_v1 as R
import direct_atom_token_sketch as T

OUT=T.OUT
BLOCK=50000

def feature(bits,L):
    keep=R.unpack(bits).astype(np.float32)
    z=T.smooth(keep.reshape(-1,8,8,1),L).reshape(-1,64)
    z/=np.maximum(np.linalg.norm(z,axis=1)[:,None],1e-8)
    return z.astype(np.float16)

def battery():
    _,L=T.basis()
    a=np.array([1,2,3,0],np.uint64)
    z=feature(a,L).astype(np.float32)
    assert np.isclose(z[0]@z[0],1,atol=.001)
    assert 0<z[0]@z[1]<1
    expected=z[0]+z[1]
    expected/=np.linalg.norm(expected)
    assert np.allclose(z[2],expected,atol=.001)
    assert np.array_equal(z[3],np.zeros(64))
    M.save(OUT/'mask_only_battery.json',dict(complete=True,checks=3,
        inputs={str(p):M.sha(p) for p in [Path(__file__),T.SPEC]}))
    print('mask-only footprint battery PASS 3',flush=True)

def run():
    cert=json.loads((OUT/'mask_only_battery.json').read_text())
    assert cert['inputs']=={str(p):M.sha(p) for p in [Path(__file__),T.SPEC]}
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    assert len(bits)==B.N
    _,L=T.basis()
    cp=OUT/'mask_only_contract.json'
    ct=dict(script_sha256=M.sha(__file__),spec_sha256=M.sha(T.SPEC),
        bits_sha256=M.sha(M.OUT/'primary_bits.npy'),rows=B.N,block=BLOCK,
        scope='Gaussian-smoothed exact 8x8 observed-support footprint')
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    if (OUT/'mask_only_complete.json').exists():
        done=json.loads((OUT/'mask_only_complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        print('mask-only footprint checkpoint verified');return
    path=OUT/'mask_feature.npy'
    out=np.load(path,mmap_mode='r+') if path.exists() else np.lib.format.open_memmap(
        path,mode='w+',dtype=np.float16,shape=(B.N,64))
    assert out.shape==(B.N,64)
    parts=OUT/'mask_only_parts';parts.mkdir(exist_ok=True)
    for a in range(0,B.N,BLOCK):
        e=min(a+BLOCK,B.N);rp=parts/f'{a:08d}.json'
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['end']==e and rec['sha256']==B.sha_bytes(out[a:e])
            continue
        out[a:e]=feature(bits[a:e],L)
        out.flush()
        M.save(rp,dict(start=a,end=e,sha256=B.sha_bytes(out[a:e])))
        if (a//BLOCK)%20==0:
            M.save(OUT/'mask_only_progress.json',dict(rows=e,total=B.N))
            print('mask-only footprint',e,'/',B.N,flush=True)
    M.save(OUT/'mask_only_complete.json',dict(complete=True,rows=B.N,
        contract_sha256=M.sha(cp),feature_sha256=M.sha(path)))
    print('mask-only footprint complete',B.N,flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
