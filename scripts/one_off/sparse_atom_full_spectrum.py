#!/usr/bin/env python3
"""Checkpointed exact full-data covariance passes in sparse atom space.

`rank` is an expandable computational search rung, never an accepted number
of axes. Every pass includes every retained nonzero region token and keeps
the original 8x8 token identity in the source archive.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F
import reconstruct_exterior_mask_v1 as R

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_axes_20260925'

def shard_product(part,ptr,indices,values,norms,bits,Q):
    """X.T @ X @ Q for one exact source shard, X row L2-normalized and E-only."""
    tl,th=part['token_start'],part['token_end']
    lo,hi=part['nnz_start'],part['nnz_end']
    p=np.asarray(ptr[tl:th+1],np.int64)-lo
    a=np.asarray(indices[lo:hi],np.int32)
    v=values[lo:hi].view(np.float16).astype(np.float32)
    X=sparse.csr_matrix((v,a,p),shape=(th-tl,B.M))
    keep=R.unpack(bits[part['row_start']:part['row_end']]).reshape(-1)
    X=X[keep]
    nrm=np.asarray(norms[tl:th][keep],np.float32)
    nonzero=nrm>0
    X=X[nonzero]
    nrm=nrm[nonzero]
    # This scaling is exactly the cosine-space token representation; masked
    # cells are absent rows and are never inserted as zeros.
    X.data/=np.repeat(nrm,np.diff(X.indptr))
    Z=np.asarray(X@Q,np.float32)
    result=np.asarray(X.T@Z,np.float64)
    return result,int(X.shape[0]),int(keep.sum())

def battery():
    from scipy import sparse as sp
    raw=sp.csr_matrix([[3.,4.,0.],[0.,0.,5.],[8.,0.,6.]],dtype=np.float32)
    q=np.array([[1.,2.],[3.,0.],[-1.,1.]],np.float32)
    x=raw.multiply((1/np.sqrt(np.asarray(raw.multiply(raw).sum(axis=1)).ravel()))[:,None])
    got=np.asarray(x.T@(x@q))
    assert np.allclose(got,np.asarray(x.toarray()).T@np.asarray(x.toarray())@q)
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'spectrum_battery.json',dict(complete=True,checks=1,
        script_sha256=M.sha(__file__)))
    print('sparse full-spectrum battery PASS 1',flush=True)

def initial_Q(rank):
    assert 0<rank<B.M
    p=OUT/f'full_q_k{rank}_iter0.npy'
    if p.exists():return np.load(p)
    rng=np.random.default_rng(20260925+rank)
    q=np.linalg.qr(rng.standard_normal((B.M,rank),dtype=np.float32),mode='reduced')[0]
    np.save(p,q.astype(np.float32))
    return q.astype(np.float32)

def atomic_array(path,arr):
    tmp=path.with_name(path.name+'.tmp')
    with open(tmp,'wb') as f:
        np.save(f,arr)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def pass_once(rank,iteration):
    assert json.loads((OUT/'spectrum_battery.json').read_text())['script_sha256']==M.sha(__file__)
    mom=json.loads((OUT/'moments_complete.json').read_text())
    layout=json.loads((F.OUT/'layout.json').read_text())
    Q=initial_Q(rank) if iteration==0 else np.load(OUT/f'full_q_k{rank}_iter{iteration}.npy')
    assert Q.shape==(B.M,rank)
    mu=np.load(OUT/'full_moments.npz')['atom_mean']
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    norms=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    task=OUT/f'full_k{rank}_iter{iteration}'
    task.mkdir(exist_ok=True)
    ct=dict(rank=rank,iteration=iteration,code_sha256=M.sha(F.OUT/'complete.json'),
        moment_sha256=M.sha(OUT/'moments_complete.json'),
        q_sha256=M.sha(OUT/f'full_q_k{rank}_iter{iteration}.npy'),
        script_sha256=M.sha(__file__))
    cp=task/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    yp=task/'accum.npy';pp=task/'progress.json'
    if pp.exists():
        progress=json.loads(pp.read_text())
        Y=np.load(yp)
        start=int(progress['next_shard']);count=int(progress['nonzero']);retained=int(progress['retained'])
    else:Y=np.zeros((B.M,rank),np.float64);start=0;count=retained=0
    for no in range(start,len(layout['parts'])):
        y,n,r=shard_product(layout['parts'][no],ptr,ix,val,norms,bits,Q)
        Y+=y;count+=n;retained+=r
        if (no+1)%10==0 or no+1==len(layout['parts']):
            atomic_array(yp,Y)
            M.save(pp,dict(next_shard=no+1,nonzero=count,retained=retained))
            if (no+1)%25==0:print('full sparse covariance',rank,iteration,no+1,'/',len(layout['parts']),flush=True)
    assert count==mom['nonzero_tokens'] and retained==mom['retained_tokens']
    centered=(Y-retained*np.outer(mu,mu@Q))/(retained-1)
    # Rayleigh-Ritz is measured in the original atom coordinates, using the
    # exact full-corpus covariance product and exact total variance trace.
    T=(Q.T@centered).astype(np.float64)
    T=(T+T.T)/2
    w,U=np.linalg.eigh(T)
    order=np.argsort(w)[::-1];w=w[order];U=U[:,order]
    loadings=(Q@U).astype(np.float32)
    residual=np.linalg.norm(centered-Q@(Q.T@centered))/max(np.linalg.norm(centered),1e-30)
    trace=float(np.load(OUT/'full_moments.npz')['total_variance'])
    np.savez(task/'rayleigh.npz',eigenvalues=w,
        atom_loadings=loadings,residual_relative=residual,
        explained_fraction=np.cumsum(np.maximum(w,0))/trace)
    M.save(task/'complete.json',dict(complete=True,rank_search_rung=rank,
        iteration=iteration,nonzero_tokens=count,retained_tokens=retained,
        full_atom_trace=trace,rayleigh_fraction=float(np.maximum(w,0).sum()/trace),
        residual_relative=float(residual),
        result_sha256=M.sha(task/'rayleigh.npz'),
        warning='Numerical search rung only; no axis count or names accepted'))
    if residual>0.001:
        nextQ=np.linalg.qr(centered.astype(np.float32),mode='reduced')[0]
        np.save(OUT/f'full_q_k{rank}_iter{iteration+1}.npy',nextQ)
    print('full sparse covariance pass complete',rank,iteration,
          'fraction',float(np.maximum(w,0).sum()/trace),'residual',residual,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['battery','pass'])
    p.add_argument('--rank',type=int,default=64)
    p.add_argument('--iteration',type=int,default=0)
    a=p.parse_args()
    battery() if a.mode=='battery' else pass_once(a.rank,a.iteration)
