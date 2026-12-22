#!/usr/bin/env python3
"""Exact smooth-position kernel on masked sparse 8x8 atom activations."""
import json
import sys
from pathlib import Path

import numpy as np
from numba import njit

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_token_sketch as T
import direct_atom_flat_codes as F

OUT=F.OUT
SPEC=T.SPEC

def spatial_kernel():
    xy=np.array([(r,c) for r in range(8) for c in range(8)],np.float32)
    return np.exp(-np.sum((xy[:,None]-xy[None,:])**2,axis=2)/(2*T.SIGMA**2)).astype(np.float32)

def half_lut():
    a=np.empty(32,np.float32);a[0]=2.**-24
    for e in range(1,31):a[e]=2.**(e-25)
    a[31]=np.nan
    return a

@njit(cache=True,inline='always')
def half_value(bits,lut):
    e=(bits>>10)&31;m=bits&1023
    if e==0:return m*lut[0]
    return (1024+m)*lut[e]

@njit(cache=True)
def prepare_query(row,ptr,indices,values,norms,bits,K,lut,field,stamp):
    mark=row+1
    mask=bits[row]
    for c in range(64):
        if ((mask>>c)&1)==0:continue
        token=row*64+c;nr=norms[token]
        if nr<=0:continue
        for p in range(ptr[token],ptr[token+1]):
            atom=indices[p]
            if stamp[atom]!=mark:
                stamp[atom]=mark
                for d in range(64):field[atom,d]=0.
            w=half_value(values[p],lut)/nr
            for d in range(64):field[atom,d]+=w*K[c,d]
    return mark

@njit(cache=True)
def score_target(row,ptr,indices,values,norms,bits,lut,field,stamp,mark):
    out=0.
    mask=bits[row]
    for d in range(64):
        if ((mask>>d)&1)==0:continue
        token=row*64+d;nr=norms[token]
        if nr<=0:continue
        for p in range(ptr[token],ptr[token+1]):
            atom=indices[p]
            if stamp[atom]==mark:
                out+=half_value(values[p],lut)/nr*field[atom,d]
    return out

@njit(cache=True)
def self_range(start,stop,ptr,indices,values,norms,bits,K,lut,out):
    field=np.zeros((32768,64),np.float32)
    stamp=np.zeros(32768,np.int32)
    for row in range(start,stop):
        mark=prepare_query(row,ptr,indices,values,norms,bits,K,lut,field,stamp)
        out[row]=score_target(row,ptr,indices,values,norms,bits,lut,field,stamp,mark)

@njit(cache=True)
def pair_batch(query_rows,candidate_rows,ptr,indices,values,norms,bits,K,lut):
    field=np.zeros((32768,64),np.float32)
    stamp=np.zeros(32768,np.int32)
    out=np.zeros(candidate_rows.shape,np.float32)
    for i in range(len(query_rows)):
        mark=prepare_query(query_rows[i],ptr,indices,values,norms,bits,K,lut,field,stamp)
        for j in range(candidate_rows.shape[1]):
            out[i,j]=score_target(candidate_rows[i,j],ptr,indices,values,norms,bits,lut,field,stamp,mark)
    return out

def battery():
    assert np.isclose(half_value(np.uint16(np.float16(1).view(np.uint16)),half_lut()),1)
    ptr=np.zeros(129,np.int64);idx=np.array([1,2,2,1],np.uint16)
    vals=np.array([3,4,5,6],np.float16).view(np.uint16)
    ptr[1:]=2;ptr[2:65]=2;ptr[65:]=4;ptr[66:]=4
    # Explicit two-token rows: image 0 cell 0 uses atom 1; cell 1 atom 2.
    ptr=np.zeros(129,np.int64)
    ptr[1]=1;ptr[2:65]=2;ptr[65]=3;ptr[66:]=4
    norms=np.zeros(128,np.float32);norms[[0,1,64,65]]=[3,4,5,6]
    bits=np.array([3,3],np.uint64)
    K=spatial_kernel();lut=half_lut();e=np.zeros(2,np.float32)
    self_range(0,2,ptr,idx,vals,norms,bits,K,lut,e)
    assert np.allclose(e,[2,2],atol=1e-5)
    cross=pair_batch(np.array([0],np.int64),np.array([[1]],np.int64),
        ptr,idx,vals,norms,bits,K,lut)[0,0]
    assert np.isclose(cross/np.sqrt(e[0]*e[1]),K[0,1],atol=1e-5)
    M.save(OUT/'exact_kernel_battery.json',dict(complete=True,checks=4,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC]}))
    print('exact sparse atom-token kernel battery PASS 4',flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1]=='battery'
    battery()
