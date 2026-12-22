#!/usr/bin/env python3
"""Fixed-query recall audit for atom-field spatial sketch plus pooled candidates."""
import json
import sys
from pathlib import Path

import faiss
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import direct_atom_flat_codes as F
import direct_atom_exact_kernel as E
import direct_atom_candidate_recall_audit as A
import direct_atom_spatial_countsketch as S

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_direct_atom_candidate_audit_20260925'
K_SKETCH=1000
K_POOL=2000

def search_sketch(q):
    path=OUT/f'spatial_sketch_k{K_SKETCH}.npy'
    if path.exists():return np.load(path)
    assert (S.OUT/'complete.json').exists()
    vectors=np.load(S.OUT/'sketch_f16.npy',mmap_mode='r')
    assert vectors.shape==(15902406,S.WIDTH)
    # A resident flat GPU index doubles its allocation while growing and OOMs
    # even on the 5090. Search every shard exactly in sketch space instead.
    # Only the sketch proposes candidates; exact atom-field scores decide them.
    checkpoint=OUT/'spatial_sketch_search_checkpoint.npz'
    if checkpoint.exists():
        state=np.load(checkpoint)
        start=int(state['next_row'])
        best_score=state['score'].copy()
        best_id=state['ids'].copy()
    else:
        start=0
        best_score=np.full((len(q),K_SKETCH),-np.inf,np.float32)
        best_id=np.full((len(q),K_SKETCH),-1,np.int32)
    res=faiss.StandardGpuResources();cpu=faiss.IndexFlatIP(S.WIDTH)
    opt=faiss.GpuClonerOptions();opt.useFloat16=True
    gpu=faiss.index_cpu_to_gpu(res,0,cpu,opt)
    query=np.ascontiguousarray(vectors[q],np.float32)
    for a in range(start,len(vectors),200000):
        gpu.reset()
        gpu.add(np.ascontiguousarray(vectors[a:a+200000],np.float32))
        score,near=gpu.search(query,K_SKETCH)
        near=near.astype(np.int32);near[near>=0]+=a
        both_score=np.concatenate((best_score,score),axis=1)
        both_id=np.concatenate((best_id,near),axis=1)
        take=np.argpartition(-both_score,K_SKETCH-1,axis=1)[:,:K_SKETCH]
        best_score=np.take_along_axis(both_score,take,axis=1)
        best_id=np.take_along_axis(both_id,take,axis=1)
        order=np.argsort(-best_score,axis=1)
        best_score=np.take_along_axis(best_score,order,axis=1)
        best_id=np.take_along_axis(best_id,order,axis=1)
        if (a//200000)%5==0 or a+200000>=len(vectors):
            temp=checkpoint.with_suffix('.tmp.npz')
            np.savez(temp,next_row=min(a+200000,len(vectors)),score=best_score,ids=best_id)
            temp.replace(checkpoint)
            print('spatial sketch searched',min(a+200000,len(vectors)),'/',len(vectors),flush=True)
    assert best_id.min()>=0
    np.save(path,best_id)
    print('spatial sketch queries complete',len(q),flush=True)
    return best_id

def exact_scores(q,pool,sketch):
    path=OUT/'spatial_union_exact_scores.npy'
    progress=OUT/'spatial_union_progress.json'
    shape=(len(q),K_POOL+K_SKETCH)
    if path.exists():out=np.load(path,mmap_mode='r+')
    else:out=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=shape)
    start=json.loads(progress.read_text())['next_query'] if progress.exists() else 0
    flat=json.loads((F.OUT/'complete.json').read_text())
    original=np.load(A.GEO/'original_row.npy',mmap_mode='r')
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    norm=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    energy=np.load(F.OUT/'self_energy.npy',mmap_mode='r')
    K=E.spatial_kernel();lut=E.half_lut()
    for a in range(start,len(q),16):
        b=min(a+16,len(q))
        c=np.concatenate([pool[a:b],sketch[a:b]],axis=1)
        z=A.exact_scores(np.asarray(original[q[a:b]],np.int64),original,c,
                         ptr,ix,val,norm,bits,energy,K,lut)
        out[a:b]=z;out.flush()
        M.save(progress,dict(next_query=b))
        if b%64==0:print('spatial union exact',b,'/',len(q),flush=True)
    return out

def top_ids(ids,scores,width,limit=50):
    order=np.argsort(-scores[:width])
    seen=set();result=[]
    for i in order:
        key=int(ids[i])
        if key in seen:continue
        seen.add(key);result.append(key)
        if len(result)==limit:break
    return set(result)

def run():
    q=np.load(OUT/'queries.npy')
    strata=json.loads((OUT/'query_strata.json').read_text())['strata']
    pool=np.load(OUT/f'wider_k{K_POOL}.npy')
    assert pool.shape==(len(q),K_POOL)
    sketch=search_sketch(q)
    scores=exact_scores(q,pool,sketch)
    alternatives={
        'pooled_100':(100,0),'pooled_500':(500,0),'pooled_1200':(1200,0),
        'sketch_100':(0,100),'sketch_200':(0,200),'sketch_500':(0,500),
        'sketch_1000':(0,1000),'union_100_100':(100,100),
        'union_100_200':(100,200),'union_100_500':(100,500),
        'union_200_200':(200,200),'union_200_500':(200,500),
        'union_500_500':(500,500),'union_500_1000':(500,1000)}
    result={name:[] for name in alternatives}
    rows=[]
    for j in range(len(q)):
        all_ids=np.concatenate([pool[j],sketch[j]])
        ref=top_ids(all_ids,scores[j],len(all_ids))-{int(q[j])}
        line=dict(compact_row=int(q[j]),stratum=strata[j])
        for name,(p,s) in alternatives.items():
            selected_ids=np.concatenate([pool[j,:p],sketch[j,:s]])
            selected_scores=np.concatenate([scores[j,:p],scores[j,K_POOL:K_POOL+s]])
            got=top_ids(selected_ids,selected_scores,len(selected_ids))-{int(q[j])}
            v=len(ref&got)/max(len(ref),1)
            result[name].append(v);line[name]=v
        rows.append(line)
    summary={name:dict(mean=float(np.mean(v)),q10=float(np.quantile(v,.1)))
             for name,v in result.items()}
    M.save(OUT/'spatial_sketch_audit.json',dict(complete=True,queries=len(q),
        reference='exact-token top50 within pooled top2000 union spatial-sketch top1000',
        summary=summary,records=rows,
        limitation='Union reference remains candidate-limited; full global token recall unmeasured',
        sketch_sha256=M.sha(S.OUT/'complete.json')))
    print('spatial sketch recall audit complete',summary,flush=True)

if __name__=='__main__':
    assert sys.argv[1:]==['run']
    run()
