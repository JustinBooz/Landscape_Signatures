#!/usr/bin/env python3
"""Exact atom-field recall of IVF shortlist against fixed union reference."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import direct_atom_flat_codes as F
import direct_atom_exact_kernel as E
import direct_atom_candidate_recall_audit as A
import direct_atom_spatial_sketch_audit as S
import direct_atom_sketch_ivf as V

OUT=V.OUT

def top50(ids,scores):
    order=np.argsort(-scores)
    result=[];seen=set()
    for j in order:
        n=int(ids[j])
        if n not in seen:
            seen.add(n);result.append(n)
        if len(result)==50:break
    return set(result)

def run():
    q=np.load(A.OUT/'queries.npy')
    strata=json.loads((A.OUT/'query_strata.json').read_text())['strata']
    ids=np.load(OUT/'candidates_k1000.npy')
    pooled=np.load(A.OUT/'wider_k2000.npy')
    sketch=np.load(A.OUT/'spatial_sketch_k1000.npy')
    union_scores=np.load(A.OUT/'spatial_union_exact_scores.npy',mmap_mode='r')
    original=np.load(A.GEO/'original_row.npy',mmap_mode='r')
    flat=json.loads((F.OUT/'complete.json').read_text())
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    norm=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    energy=np.load(F.OUT/'self_energy.npy',mmap_mode='r')
    K=E.spatial_kernel();lut=E.half_lut()
    outpath=OUT/'ivf_exact_scores.npy'
    progress=OUT/'token_audit_progress.json'
    if outpath.exists():scores=np.load(outpath,mmap_mode='r+')
    else:scores=np.lib.format.open_memmap(outpath,mode='w+',dtype=np.float32,shape=ids.shape)
    start=json.loads(progress.read_text())['next_query'] if progress.exists() else 0
    for a in range(start,len(q),16):
        b=min(a+16,len(q))
        scores[a:b]=A.exact_scores(np.asarray(original[q[a:b]],np.int64),
            original,ids[a:b],ptr,ix,val,norm,bits,energy,K,lut)
        scores.flush()
        M.save(progress,dict(next_query=b))
        if b%64==0:print('IVF exact-token audit',b,'/',len(q),flush=True)
    rows=[]
    for j in range(len(q)):
        ref=top50(np.concatenate([pooled[j],sketch[j]]),union_scores[j])-{int(q[j])}
        row=dict(compact_row=int(q[j]),stratum=strata[j])
        for k in (100,200,500,1000):
            got=top50(ids[j,:k],scores[j,:k])-{int(q[j])}
            row[str(k)]=len(ref&got)/max(len(ref),1)
        rows.append(row)
    summary={str(k):dict(mean=float(np.mean([r[str(k)] for r in rows])),
        q10=float(np.quantile([r[str(k)] for r in rows],.1)))
        for k in (100,200,500,1000)}
    M.save(OUT/'token_recall.json',dict(complete=True,queries=len(q),summary=summary,
        records=rows,reference='exact token top50 in pooled2000 + exact sketch1000 union',
        limitation='candidate-limited reference; global exact-token neighbor recall not proven',
        ivf_candidates_sha256=M.sha(OUT/'candidates_k1000.npy')))
    print('IVF exact-token recall',summary,flush=True)

if __name__=='__main__':
    assert sys.argv[1:]==['run']
    run()
