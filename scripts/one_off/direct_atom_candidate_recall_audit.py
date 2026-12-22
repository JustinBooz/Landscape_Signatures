#!/usr/bin/env python3
"""Source/coverage audit of pooled-100 recall for exact token-field neighbors.

The comparison pool is exact 127D pooled top-500 over all eligible images.
It is a broader *candidate* reference, not a claim to global exact token-field
nearest-neighbor recall.
"""
import json
import re
import sys
from pathlib import Path

import faiss
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F
import direct_atom_exact_kernel as E

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_direct_atom_candidate_audit_20260925'
GEO=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry'
NEAR=GEO/'neighbors_k100_native127.npy'
K_WIDE=2000
PER_STRATUM=24

def src(stem):return re.sub(r'-\d{6}$','',stem.split('__')[-1])

def select_queries():
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    ends=np.cumsum([int(x['frames']) for x in inv])
    names=np.array([src(x['stem']) for x in inv])
    compact=np.load(GEO/'original_row.npy',mmap_mode='r')
    counts=np.load(M.OUT/'retained_regions.npy',mmap_mode='r')
    rng=np.random.default_rng(20260925)
    selected=[];strata=[]
    for name in sorted(set(names)):
        shard_ids=np.flatnonzero(names==name)
        assert len(shard_ids)==int(shard_ids[-1]-shard_ids[0]+1),name
        lo=0 if shard_ids[0]==0 else int(ends[shard_ids[0]-1])
        hi=int(ends[shard_ids[-1]])
        a=int(np.searchsorted(compact,lo));b=int(np.searchsorted(compact,hi))
        cr=np.asarray(counts[compact[a:b]],np.uint8)
        for low,high in ((8,15),(16,31),(32,63),(64,64)):
            valid=np.flatnonzero((cr>=low)&(cr<=high))
            if len(valid)==0:continue
            take=np.sort(rng.choice(valid,size=min(PER_STRATUM,len(valid)),replace=False))+a
            selected.extend(take.tolist())
            strata.extend([f'{name}|{low}-{high}']*len(take))
    q=np.asarray(selected,np.int64)
    assert len(np.unique(q))==len(q) and len(q)>100
    np.save(OUT/'queries.npy',q)
    M.save(OUT/'query_strata.json',dict(strata=strata,
        source_inventory_sha256=M.sha(B.INDEX/'inventory.json'),
        original_row_sha256=M.sha(GEO/'original_row.npy'),
        mask_sha256=M.sha(M.OUT/'retained_regions.npy')))
    return q,strata

def wider_pooled(q):
    path=OUT/f'wider_k{K_WIDE}.npy'
    if path.exists():return np.load(path)
    shape=json.loads((GEO/'embeddings_normed_shape.json').read_text())['shape']
    vectors=np.memmap(GEO/'embeddings_normed.mmap',dtype=np.float16,mode='r',shape=tuple(shape))
    d=shape[1]
    res=faiss.StandardGpuResources()
    cpu=faiss.IndexFlatIP(d)
    opt=faiss.GpuClonerOptions();opt.useFloat16=False
    gpu=faiss.index_cpu_to_gpu(res,0,cpu,opt)
    for a in range(0,shape[0],200000):
        x=np.asarray(vectors[a:a+200000],np.float32)
        x/=np.maximum(np.linalg.norm(x,axis=1)[:,None],1e-12)
        gpu.add(np.ascontiguousarray(x))
        if (a//200000)%10==0:print('wide pooled index',a,'/',shape[0],flush=True)
    assert gpu.ntotal==shape[0]
    x=np.asarray(vectors[q],np.float32)
    x/=np.maximum(np.linalg.norm(x,axis=1)[:,None],1e-12)
    _,near=gpu.search(np.ascontiguousarray(x),K_WIDE)
    assert near.min()>=0
    np.save(path,near.astype(np.int32))
    return near

def exact_scores(query_original,original_all,candidate,ptr,ix,val,norms,bits,energy,K,lut):
    target=original_all[candidate]
    raw=E.pair_batch(query_original,target,ptr,ix,val,norms,bits,K,lut)
    den=np.sqrt(energy[query_original][:,None]*energy[target])
    return np.clip(raw/den,-1,1)

def run():
    assert NEAR.exists() and (F.OUT/'self_complete.json').exists()
    OUT.mkdir(exist_ok=True,parents=True)
    q,strata=select_queries() if not (OUT/'queries.npy').exists() else (
        np.load(OUT/'queries.npy'),json.loads((OUT/'query_strata.json').read_text())['strata'])
    wider=wider_pooled(q)
    short=np.asarray(np.load(NEAR,mmap_mode='r')[q],np.int32)
    original_all=np.load(GEO/'original_row.npy',mmap_mode='r')
    original=np.asarray(original_all[q],np.int64)
    flat=json.loads((F.OUT/'complete.json').read_text())
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    norm=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    energy=np.load(F.OUT/'self_energy.npy',mmap_mode='r')
    K=E.spatial_kernel();lut=E.half_lut()
    records=[]
    prefixes=(100,200,300,500,800,1200,1600,2000)
    for a in range(0,len(q),24):
        b=min(a+24,len(q))
        s100=exact_scores(original[a:b],original_all,short[a:b],ptr,ix,val,norm,bits,energy,K,lut)
        s500=exact_scores(original[a:b],original_all,wider[a:b],ptr,ix,val,norm,bits,energy,K,lut)
        for j in range(b-a):
            row=int(q[a+j]);ref=set(wider[a+j,np.argsort(-s500[j])[:50]].tolist())-{row}
            got=set(short[a+j,np.argsort(-s100[j])[:50]].tolist())-{row}
            recall=len(ref&got)/max(len(ref),1)
            prefix_recall={}
            for width in prefixes:
                selected=np.argsort(-s500[j,:width])[:50]
                near=set(wider[a+j,selected].tolist())-{row}
                prefix_recall[str(width)]=float(len(ref&near)/max(len(ref),1))
            records.append(dict(compact_row=row,original_row=int(original[j+a]),
                stratum=strata[j+a],top50_recall_vs_wide=float(recall),
                added_exact_neighbors=int(len(ref-got)),
                prefix_recall=prefix_recall))
        print('candidate recall',b,'/',len(q),flush=True)
    values=np.array([r['top50_recall_vs_wide'] for r in records])
    groups={}
    for stratum in sorted(set(strata)):
        z=[r['top50_recall_vs_wide'] for r in records if r['stratum']==stratum]
        groups[stratum]=dict(n=len(z),mean=float(np.mean(z)),q10=float(np.quantile(z,.1)))
    prefix_summary={str(width):dict(mean=float(np.mean([r['prefix_recall'][str(width)] for r in records])),
                    q10=float(np.quantile([r['prefix_recall'][str(width)] for r in records],.1)))
                    for width in prefixes}
    M.save(OUT/f'result_k{K_WIDE}.json',dict(complete=True,queries=len(q),
        reference=f'exact 127D pooled top{K_WIDE}, reranked by direct atom-token kernel',
        mean_top50_recall=float(values.mean()),q10_top50_recall=float(np.quantile(values,.1)),
        per_stratum=groups,prefix_recall=prefix_summary,records=records,
        limitation='Does not bound recall against all image pairs or a different candidate family'))
    print('candidate recall audit complete',len(q),values.mean(),flush=True)

if __name__=='__main__':
    assert sys.argv[1:]==['run']
    run()
