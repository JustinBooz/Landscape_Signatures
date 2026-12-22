#!/usr/bin/env python3
"""Exact full-corpus first/second atom moments for retained 8x8 SAE tokens.

Each nonzero token is L2-normalized, matching direct token cosine geometry.
No decoder, regional-score projection, binning or sampled discovery cohort.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_axes_20260925'

@njit(cache=True)
def moments(ptr,indices,values,norms,bits,dim):
    su=np.zeros(dim,np.float64)
    sq=np.zeros(dim,np.float64)
    retained=0
    nonzero=0
    for t in range(len(norms)):
        if ((bits[t//64] >> np.uint64(t%64)) & np.uint64(1)) == 0:
            continue
        retained+=1
        norm=norms[t]
        if norm<=0:continue
        nonzero+=1
        for j in range(ptr[t],ptr[t+1]):
            x=float(values[j])/norm
            a=int(indices[j])
            su[a]+=x
            sq[a]+=x*x
    return su,sq,retained,nonzero

def battery():
    p=np.array([0,2,3,3],np.int64)
    ix=np.array([0,2,0],np.uint16)
    va=np.array([3,4,5],np.float32)
    no=np.array([5,5,0],np.float32)
    bits=np.array([7],np.uint64)
    su,sq,r,n=moments(p,ix,va,no,bits,3)
    assert (r,n)==(3,2)
    assert np.allclose(su,[1.6,0,.8])
    assert np.allclose(sq,[1.36,0,.64])
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'moments_battery.json',dict(complete=True,checks=3,
        script_sha256=M.sha(__file__)))
    print('full sparse atom moments battery PASS 3',flush=True)

def run():
    assert json.loads((OUT/'moments_battery.json').read_text())['script_sha256']==M.sha(__file__)
    assert (F.OUT/'complete.json').exists()
    layout=json.loads((F.OUT/'layout.json').read_text())
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    norms=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    mask=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    contract=dict(flat_sha256=M.sha(F.OUT/'complete.json'),
        mask_sha256=M.sha(M.OUT/'primary_bits.npy'),
        script_sha256=M.sha(__file__),atoms=B.M,
        representation='L2-normalized retained sparse region atom tokens',
        rows=B.N,shards=len(layout['parts']))
    cp=OUT/'moments_contract.json'
    if cp.exists():assert json.loads(cp.read_text())==contract
    else:M.save(cp,contract)
    parts=OUT/'moments_parts';parts.mkdir(exist_ok=True)
    total=np.zeros(B.M,np.float64);squares=np.zeros(B.M,np.float64)
    count=0;nonzero=0
    for number,part in enumerate(layout['parts'],1):
        stem=part['stem'];rp=parts/f'{stem}.npz'
        if rp.exists():
            with np.load(rp,allow_pickle=False) as z:
                su=z['sum'];sq=z['squares'];r=int(z['retained']);n=int(z['nonzero'])
                assert int(z['row_start'])==part['row_start']
        else:
            tl,th=part['token_start'],part['token_end']
            lo,hi=part['nnz_start'],part['nnz_end']
            p=np.asarray(ptr[tl:th+1],np.int64)-lo
            v=val[lo:hi].view(np.float16).astype(np.float32)
            b=np.asarray(mask[part['row_start']:part['row_end']],np.uint64)
            su,sq,r,n=moments(p,ix[lo:hi],v,norms[tl:th],b,B.M)
            np.savez(rp,sum=su,squares=sq,retained=r,nonzero=n,
                     row_start=part['row_start'])
        total+=su;squares+=sq;count+=r;nonzero+=n
        if number%25==0:
            M.save(OUT/'moments_progress.json',dict(shards=number,
                retained=count,nonzero=nonzero,updated_unix=time.time()))
            print('full sparse atom moments',number,'/',len(layout['parts']),flush=True)
    expected=json.loads((M.OUT/'complete.json').read_text())['E_cells']
    assert count==expected
    mu=total/count
    diag=(squares-count*mu*mu)/(count-1)
    trace=float(np.sum(diag))
    assert trace>0 and np.min(diag)>-1e-8
    np.savez(OUT/'full_moments.npz',atom_mean=mu,
        centered_covariance_diagonal=diag,total_variance=trace,
        retained_tokens=count,nonzero_tokens=nonzero,
        atom_second_moment=squares/count)
    M.save(OUT/'moments_complete.json',dict(complete=True,
        retained_tokens=count,nonzero_tokens=nonzero,
        atoms=B.M,total_variance=trace,contract_sha256=M.sha(cp),
        result_sha256=M.sha(OUT/'full_moments.npz'),
        note='Exact full-corpus atom-space trace, not an axis count'))
    print('full sparse atom moments COMPLETE',count,trace,flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['battery']:battery()
    elif sys.argv[1:]==['run']:run()
    else:raise SystemExit('usage: battery | run')
