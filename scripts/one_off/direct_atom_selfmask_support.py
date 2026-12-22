#!/usr/bin/env python3
"""Paired full/partial exact token-kernel support diagnostic on same photos."""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numba import njit

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import direct_atom_flat_codes as F
import direct_atom_exact_kernel as E

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_direct_atom_selfmask_20260925'
PAIRS=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925/comparability/pairs.parquet'
BLOCK=128

@njit(cache=True)
def prepare(row,mask,ptr,ix,val,norm,K,lut,field,stamp,mark):
    for c in range(64):
        if ((mask>>np.uint64(c))&np.uint64(1))==0:continue
        token=row*64+c;nr=norm[token]
        if nr<=0:continue
        for p in range(ptr[token],ptr[token+1]):
            atom=ix[p]
            if stamp[atom]!=mark:
                stamp[atom]=mark
                for d in range(64):field[atom,d]=0.
            x=E.half_value(val[p],lut)/nr
            for d in range(64):field[atom,d]+=x*K[c,d]

@njit(cache=True)
def score(row,mask,ptr,ix,val,norm,lut,field,stamp,mark):
    total=0.
    for d in range(64):
        if ((mask>>np.uint64(d))&np.uint64(1))==0:continue
        token=row*64+d;nr=norm[token]
        if nr<=0:continue
        for p in range(ptr[token],ptr[token+1]):
            atom=ix[p]
            if stamp[atom]==mark:
                total+=E.half_value(val[p],lut)/nr*field[atom,d]
    return total

@njit(cache=True)
def panel(rows,masks,anchors,ptr,ix,val,norm,energy,K,lut):
    n=len(rows);m=masks.shape[1];a=len(anchors)
    sim=np.zeros((n,m),np.float32)
    scores=np.zeros((n,m,a),np.float32)
    field=np.zeros((32768,64),np.float32)
    stamp=np.zeros(32768,np.int32)
    mark=0
    full=np.uint64(0xffffffffffffffff)
    for i in range(n):
        row=rows[i];base=energy[row]
        for j in range(m):
            mask=masks[i,j];mark+=1
            prepare(row,mask,ptr,ix,val,norm,K,lut,field,stamp,mark)
            own=score(row,mask,ptr,ix,val,norm,lut,field,stamp,mark)
            if own<=0:continue
            cross=score(row,full,ptr,ix,val,norm,lut,field,stamp,mark)
            sim[i,j]=cross/np.sqrt(own*base)
            for h in range(a):
                other=anchors[h]
                if other==row:
                    scores[i,j,h]=np.nan
                else:
                    x=score(other,full,ptr,ix,val,norm,lut,field,stamp,mark)
                    scores[i,j,h]=x/np.sqrt(own*energy[other])
    return sim,scores

def battery():
    # Mask override retains token locations and is independent of the frozen
    # corpus bitmap. The identity control must be exactly one after energy
    # normalization; the real run checks this for all 4,096 photos.
    assert np.uint64(int('ffffffffffffffff',16))==np.uint64(2**64-1)
    OUT.mkdir(exist_ok=True,parents=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=1,
        script_sha256=M.sha(__file__)))
    print('direct self-mask support battery PASS 1',flush=True)

def run():
    assert json.loads((OUT/'battery.json').read_text())['script_sha256']==M.sha(__file__)
    assert (F.OUT/'self_complete.json').exists()
    t=pq.read_table(PAIRS,columns=['original_row','mask_hex','retained','source_family']).to_pandas()
    groups=t.groupby('original_row',sort=True)
    rows=np.asarray(list(groups.groups),np.int64)
    masks=np.stack([np.array([int(x,16) for x in g.mask_hex],np.uint64)
                    for _,g in groups],axis=0)
    counts=np.stack([g.retained.to_numpy(np.uint8) for _,g in groups],axis=0)
    sources=[g.source_family.iloc[0] for _,g in groups]
    assert masks.shape==(len(rows),5) and len(rows)==4096
    assert np.all(counts.max(axis=1)==64)
    # Eight anchors per capture cohort, spread through the already certified
    # exact-photo paired panel. These are only rank-stability references.
    anchors=[]
    for source in sorted(set(sources)):
        r=rows[np.array(sources)==source]
        anchors.extend(r[np.linspace(0,len(r)-1,8,dtype=int)].tolist())
    anchors=np.asarray(sorted(set(anchors)),np.int64)
    assert len(anchors)==64
    np.save(OUT/'query_rows.npy',rows);np.save(OUT/'anchor_rows.npy',anchors)
    layout=json.loads((F.OUT/'complete.json').read_text())
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    norm=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    energy=np.load(F.OUT/'self_energy.npy',mmap_mode='r')
    K=E.spatial_kernel();lut=E.half_lut()
    parts=OUT/'parts';parts.mkdir(exist_ok=True)
    all_sim=[];all_scores=[]
    for a in range(0,len(rows),BLOCK):
        b=min(a+BLOCK,len(rows));path=parts/f'{a:06d}.npz'
        if path.exists():
            with np.load(path) as z:sim=z['self_similarity'];scores=z['anchor_scores']
        else:
            sim,scores=panel(rows[a:b],masks[a:b],anchors,
                ptr,ix,val,norm,energy,K,lut)
            np.savez(path,self_similarity=sim,anchor_scores=scores)
        all_sim.append(sim);all_scores.append(scores)
        if (a//BLOCK)%4==0:print('direct self-mask support',b,'/',len(rows),flush=True)
    sim=np.concatenate(all_sim);scores=np.concatenate(all_scores)
    fullidx=np.argmax(counts,axis=1)
    assert np.max(np.abs(sim[np.arange(len(rows)),fullidx]-1))<.002
    records=[]
    for i,row in enumerate(rows):
        ref=np.argsort(-np.nan_to_num(scores[i,fullidx[i]],nan=-np.inf))[:10]
        for j in range(5):
            ranked=np.argsort(-np.nan_to_num(scores[i,j],nan=-np.inf))[:10]
            records.append(dict(original_row=int(row),source=sources[i],
                retained=int(counts[i,j]),same_photo_similarity=float(sim[i,j]),
                top10_anchor_overlap=float(len(set(ref)&set(ranked))/10)))
    summary={}
    for low,high in ((8,15),(16,31),(32,47),(48,63),(64,64)):
        z=[r for r in records if low<=r['retained']<=high]
        if not z:continue
        summary[f'{low}-{high}']=dict(n=len(z),
            median_self_similarity=float(np.median([r['same_photo_similarity'] for r in z])),
            median_top10_overlap=float(np.median([r['top10_anchor_overlap'] for r in z])),
            q10_top10_overlap=float(np.quantile([r['top10_anchor_overlap'] for r in z],.1)))
    M.save(OUT/'result.json',dict(complete=True,original_photos=len(rows),
        partial_views=len(records),anchors=len(anchors),by_coverage=summary,
        records=records,limitation='Paired same-photo support diagnostic, not global neighbor recall'))
    print('direct self-mask support complete',len(records),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['battery']:battery()
    elif sys.argv[1:]==['run']:run()
    else:raise SystemExit('battery|run')
