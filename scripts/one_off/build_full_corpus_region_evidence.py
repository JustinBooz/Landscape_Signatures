#!/usr/bin/env python3
"""Resumable exact-row, full-corpus 8x8 continuous region-role shares."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
CODES=GP/'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
ROLES=GP/'outputs_v2_vitl_tunnel_filtered_20260924/atom_roles.parquet'
OUT=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence'
SPEC=ROOT/'v2/full_corpus_region_evidence_20260924.md'
NAMES=('landscape-consistent','capture-consistent','mixed','tunnel-associated','weak or uncertain')


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    os.replace(tmp,path)


@njit(cache=True)
def shares(ip,ix,val,norms,role):
    out=np.full((len(norms),5),np.nan,np.float32)
    valid=np.zeros(len(norms),np.bool_)
    for r in range(len(norms)):
        if not np.isfinite(norms[r]) or norms[r]<=0:continue
        sums=np.zeros(5,np.float64)
        for j in range(ip[r],ip[r+1]):
            v=float(val[j])
            if v>0:sums[role[ix[j]]]+=v
        total=0.
        for k in range(5):total+=sums[k]
        if total<=0:continue
        for k in range(5):out[r,k]=sums[k]/total
        valid[r]=True
    return out,valid


def check_identity(gi,shard,original_shard,original_local):
    assert len(np.unique(gi))==len(gi)
    assert np.all((gi>=0)&(gi<len(original_shard)))
    assert np.all(original_shard[gi]==shard)
    assert np.array_equal(original_local[gi],np.arange(len(gi)))


def battery():
    ip=np.array([0,2,3,4],np.int64)
    ix=np.array([0,1,2,4],np.int32)
    val=np.array([1.,1.,5.,1e-6],np.float32)
    norm=np.array([1.,0.,1.],np.float32)
    role=np.array([0,1,2,3,4],np.uint8)
    out,good=shares(ip,ix,val,norm,role)
    assert good.tolist()==[True,False,True]
    assert np.allclose(out[0],[.5,.5,0,0,0])
    assert np.isnan(out[1]).all()
    assert np.allclose(out[2],[0,0,0,0,1])
    assert np.allclose(out[good].sum(axis=1),1)
    original_shard=np.array([1,0,1],np.int32)
    original_local=np.array([0,0,1],np.int32)
    check_identity(np.array([0,2]),1,original_shard,original_local)
    try:check_identity(np.array([0,1]),1,original_shard,original_local)
    except AssertionError:pass
    else:raise AssertionError('shard mismatch accepted')
    OUT.mkdir(exist_ok=True)
    atomic_json(OUT/'battery.json',dict(pass_=True,checks=7,
                inputs={str(p):sha(p) for p in [SPEC,Path(__file__)]}))
    print('battery PASS 7')


def run(limit=None):
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['pass_'] and cert['inputs'][str(SPEC)]==sha(SPEC)
    assert json.loads((INDEX/'complete.json').read_text())['counts']['frames']==16576564
    roles=pd.read_parquet(ROLES).sort_values('atom')
    assert np.array_equal(roles.atom.to_numpy(),np.arange(32768))
    role=np.array([NAMES.index(v) for v in roles.corrected_role],np.uint8)
    inventory=json.loads((INDEX/'inventory.json').read_text())
    assert len(inventory)==2028
    original_shard=np.load(INDEX/'native_shard.npy',mmap_mode='r')
    original_local=np.load(INDEX/'native_local.npy',mmap_mode='r')
    decoded=np.load(INDEX/'patch_decode_valid.npy',mmap_mode='r')
    assert len(original_shard)==len(original_local)==len(decoded)==16576564
    OUT.mkdir(exist_ok=True)
    (OUT/'parts').mkdir(exist_ok=True)
    key=hashlib.sha256(json.dumps([sha(SPEC),sha(Path(__file__)),sha(ROLES),
                                   sha(INDEX/'complete.json')]).encode()).hexdigest()
    work=inventory[:limit] if limit is not None else inventory
    done=0;valid_total=0;frame_total=0
    for item in work:
        stem,shard=item['stem'],int(item['shard'])
        target=OUT/'parts'/f'{stem}.npz';receipt=OUT/'parts'/f'{stem}.done.json'
        code=CODES/f'{stem}.codes.npz';gp=CODES/f'{stem}.global_index.npy';npth=CODES/f'{stem}.norms.npy'
        sig=dict(key=key,stem=stem,shard=shard,inputs=[
            [str(p.resolve()),p.stat().st_size,p.stat().st_mtime_ns] for p in [code,gp,npth]])
        if receipt.exists():
            prev=json.loads(receipt.read_text())
            assert prev['signature']==sig, f'stale input {stem}'
            assert target.exists() and sha(target)==prev['output_sha256'],f'corrupt part {stem}'
            done+=1;valid_total+=prev['valid_regions'];frame_total+=prev['frames']
            continue
        gi=np.load(gp)
        norm=np.load(npth)
        with np.load(code,allow_pickle=False) as z:
            ip,ix,val=z['indptr'],z['indices'],z['data']
            shape=tuple(z['shape'])
        assert shape==(len(gi)*64,32768) and len(norm)==shape[0]
        assert len(ip)==shape[0]+1 and len(ix)==len(val)
        check_identity(gi,shard,original_shard,original_local)
        raw,valid=shares(ip,ix,val.astype(np.float32),norm.astype(np.float32),role)
        valid=valid.reshape(len(gi),64)
        assert np.allclose(raw[valid.ravel()].sum(axis=1),1,atol=1e-5)
        assert not np.any(valid.any(axis=1)&~decoded[gi])
        data=raw.reshape(len(gi),64,5).astype(np.float16)
        tmp=target.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,global_index=gi,shares=data,valid=valid)
        os.replace(tmp,target)
        rec=dict(signature=sig,frames=len(gi),valid_regions=int(valid.sum()),
                 missing_frames=int((~decoded[gi]).sum()),output_sha256=sha(target))
        atomic_json(receipt,rec)
        done+=1;valid_total+=rec['valid_regions'];frame_total+=rec['frames']
        if done%25==0 or done==len(work):
            atomic_json(OUT/'progress.json',dict(shards=done,total=len(inventory),
                        frames=frame_total,valid_regions=valid_total))
            print(f'{done}/{len(inventory)} shards {frame_total} frames',flush=True)
    if limit is None:
        assert done==2028 and frame_total==16576564
        atomic_json(OUT/'complete.json',dict(complete=True,shards=done,frames=frame_total,
                    valid_regions=valid_total,key=key,
                    scope='Continuous 8x8 role shares; no semantic region mask.'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['battery','run'])
    ap.add_argument('--limit',type=int)
    a=ap.parse_args()
    if a.stage=='battery':battery()
    else:run(a.limit)
