#!/usr/bin/env python3
"""Final sparse-atom Gaussian-position rerank of pooled candidate neighbors."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F
import direct_atom_exact_kernel as E
import direct_atom_token_sketch as T

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry'
TAG='native127_atomtoken_exact'
CANDIDATE_K=100
OUTPUT_K=50
BLOCK=256
AMENDMENT=ROOT/'v2/direct_atom_token_execution_amendment_20260925.md'

def run():
    flat=json.loads((F.OUT/'complete.json').read_text())
    selfdone=json.loads((F.OUT/'self_complete.json').read_text())
    footprint_done=json.loads((T.OUT/'mask_only_complete.json').read_text())
    assert flat['complete'] and selfdone['complete'] and footprint_done['complete']
    cpath=OUT/f'neighbors_k{CANDIDATE_K}_native127.npy'
    ct=dict(flat_sha256=M.sha(F.OUT/'complete.json'),
        self_sha256=M.sha(F.OUT/'self_complete.json'),
        candidate_neighbors_sha256=M.sha(cpath),
        mask_footprint_sha256=M.sha(T.OUT/'mask_only_complete.json'),
        bits_sha256=M.sha(M.OUT/'primary_bits.npy'),
        script_sha256=M.sha(__file__),kernel_sha256=M.sha(E.__file__),
        spec_sha256=M.sha(T.SPEC),amendment_sha256=M.sha(AMENDMENT),candidate_k=CANDIDATE_K,
        output_k=OUTPUT_K,candidate_source='observed-region pooled mean only',tag=TAG)
    cp=F.OUT/'exact_rerank_contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    if (F.OUT/'exact_rerank_complete.json').exists():
        done=json.loads((F.OUT/'exact_rerank_complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        print('exact sparse atom-token rerank checkpoint verified');return
    rows=np.load(OUT/'original_row.npy',mmap_mode='r')
    shortlist=np.load(cpath,mmap_mode='r')
    n=len(rows);assert shortlist.shape==(n,CANDIDATE_K)
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    norms=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    energy=np.load(F.OUT/'self_energy.npy',mmap_mode='r')
    mf=np.load(T.OUT/'mask_feature.npy',mmap_mode='r')
    nnpath=OUT/f'neighbors_k{OUTPUT_K}_{TAG}.npy'
    ddpath=OUT/f'distances_k{OUTPUT_K}_{TAG}.npy'
    ovpath=OUT/f'overlap_k{OUTPUT_K}_{TAG}.npy'
    nn=np.load(nnpath,mmap_mode='r+') if nnpath.exists() else np.lib.format.open_memmap(nnpath,mode='w+',dtype=np.int32,shape=(n,OUTPUT_K))
    dd=np.load(ddpath,mmap_mode='r+') if ddpath.exists() else np.lib.format.open_memmap(ddpath,mode='w+',dtype=np.float32,shape=(n,OUTPUT_K))
    ov=np.load(ovpath,mmap_mode='r+') if ovpath.exists() else np.lib.format.open_memmap(ovpath,mode='w+',dtype=np.uint8,shape=(n,OUTPUT_K))
    parts=F.OUT/'exact_rerank_parts';parts.mkdir(exist_ok=True)
    K=E.spatial_kernel();lut=E.half_lut()
    for a in range(0,n,BLOCK):
        e=min(a+BLOCK,n);rp=parts/f'{a:08d}.json'
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['start']==a and rec['end']==e
            assert rec['sha256']==B.sha_bytes(nn[a:e],dd[a:e],ov[a:e])
            continue
        candidate=np.asarray(shortlist[a:e,:CANDIDATE_K],np.int32)
        assert candidate.min()>=0 and candidate.max()<n
        qr=np.asarray(rows[a:e],np.int64)
        jr=np.asarray(rows[candidate],np.int64)
        num=E.pair_batch(qr,jr,ptr,ix,val,norms,bits,K,lut)
        denom=np.sqrt(np.asarray(energy[qr],np.float32)[:,None]*np.asarray(energy[jr],np.float32))
        assert (denom>0).all()
        sim=np.clip(num/denom,-1,1)
        overlap=np.einsum('bd,bkd->bk',np.asarray(mf[qr],np.float32),
            np.asarray(mf[jr],np.float32),optimize=True).clip(0,1)
        order=np.argsort(-sim,axis=1,kind='stable')
        nn[a:e]=np.take_along_axis(candidate,order[:,:OUTPUT_K],axis=1)
        dd[a:e]=np.take_along_axis(sim,order[:,:OUTPUT_K],axis=1)
        ov[a:e]=np.rint(255*np.take_along_axis(overlap,order[:,:OUTPUT_K],axis=1)).astype(np.uint8)
        nn.flush();dd.flush();ov.flush()
        M.save(rp,dict(start=a,end=e,sha256=B.sha_bytes(nn[a:e],dd[a:e],ov[a:e]),
            low_overlap=int((overlap<.2).sum()),
            score_median=float(np.median(sim))))
        if (a//BLOCK)%100==0:
            M.save(F.OUT/'exact_rerank_progress.json',dict(rows=e,total=n))
            print('exact sparse atom-token rerank',e,'/',n,flush=True)
    M.save(F.OUT/'exact_rerank_complete.json',dict(complete=True,rows=n,k=OUTPUT_K,
        tag=TAG,contract_sha256=M.sha(cp),
        products={str(p):M.sha(p) for p in [nnpath,ddpath,ovpath]},
        scope='Exact sparse atom-cosine by smooth all-64-cell position kernel, self-energy normalized; support and overlap carried separately'))
    print('exact sparse atom-token rerank complete',n,flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1]=='run'
    run()
