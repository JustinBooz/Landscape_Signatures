#!/usr/bin/env python3
"""Parallel exact sparse region-token rerank of pooled candidate neighbors."""
import json
import math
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
SPEC=ROOT/'v2/direct_atom_token_execution_amendment_20260925.md'
TAG='native127_atomtoken_exact'
K_CANDIDATE=100
K_OUTPUT=50
BLOCK=1024
WORKERS=8

def paths():
    return [OUT/f'{name}_k{K_OUTPUT}_{TAG}.npy'
            for name in ['neighbors','distances','overlap']]

def split_blocks(total_blocks,worker,workers):
    return range(worker*total_blocks//workers,(worker+1)*total_blocks//workers)

def battery():
    ids=[list(split_blocks(37,w,8)) for w in range(8)]
    assert sorted(x for part in ids for x in part)==list(range(37))
    assert not set(ids[0]).intersection(ids[1])
    M.save(F.OUT/'exact_parallel_battery.json',dict(complete=True,checks=2,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC]}))
    print('exact token rerank parallel battery PASS 2',flush=True)

def prepare():
    cert=json.loads((F.OUT/'exact_parallel_battery.json').read_text())
    assert cert['inputs']=={str(p):M.sha(p) for p in [Path(__file__),SPEC]}
    flat=json.loads((F.OUT/'complete.json').read_text())
    selfdone=json.loads((F.OUT/'self_complete.json').read_text())
    footprint=json.loads((T.OUT/'mask_only_complete.json').read_text())
    assert flat['complete'] and selfdone['complete'] and footprint['complete']
    candidate=OUT/f'neighbors_k{K_CANDIDATE}_native127.npy'
    rows=np.load(OUT/'original_row.npy',mmap_mode='r')
    assert np.load(candidate,mmap_mode='r').shape==(len(rows),K_CANDIDATE)
    ct=dict(script_sha256=M.sha(__file__),spec_sha256=M.sha(SPEC),
        kernel_sha256=M.sha(E.__file__),flat_sha256=M.sha(F.OUT/'complete.json'),
        self_sha256=M.sha(F.OUT/'self_complete.json'),
        footprint_sha256=M.sha(T.OUT/'mask_only_complete.json'),
        candidate_sha256=M.sha(candidate),
        original_row_sha256=M.sha(OUT/'original_row.npy'),
        mask_bits_sha256=M.sha(M.OUT/'primary_bits.npy'),
        rows=len(rows),candidate_k=K_CANDIDATE,output_k=K_OUTPUT,
        block=BLOCK,workers=WORKERS,
        metric='exact sparse region-atom cosine with Gaussian 8x8 position and exact self normalization')
    cp=F.OUT/'exact_parallel_contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    for p,dtype in zip(paths(),[np.int32,np.float32,np.uint8]):
        if p.exists():
            assert np.load(p,mmap_mode='r').shape==(len(rows),K_OUTPUT)
        else:np.lib.format.open_memmap(p,mode='w+',dtype=dtype,shape=(len(rows),K_OUTPUT))
    (F.OUT/'exact_parallel_parts').mkdir(exist_ok=True)
    print('exact sparse rerank prepared',len(rows),'rows',WORKERS,'workers',flush=True)

def worker(worker_id):
    ct=json.loads((F.OUT/'exact_parallel_contract.json').read_text())
    assert ct['script_sha256']==M.sha(__file__) and ct['workers']==WORKERS
    n=ct['rows'];total_blocks=math.ceil(n/BLOCK)
    flat=json.loads((F.OUT/'complete.json').read_text())
    original=np.load(OUT/'original_row.npy',mmap_mode='r')
    shortlist=np.load(OUT/f'neighbors_k{K_CANDIDATE}_native127.npy',mmap_mode='r')
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(flat['nnz'],))
    norms=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    energy=np.load(F.OUT/'self_energy.npy',mmap_mode='r')
    footprint=np.load(T.OUT/'mask_feature.npy',mmap_mode='r')
    npth,dpth,opath=paths()
    neighbors=np.load(npth,mmap_mode='r+');distance=np.load(dpth,mmap_mode='r+')
    overlap_out=np.load(opath,mmap_mode='r+')
    parts=F.OUT/'exact_parallel_parts';K=E.spatial_kernel();lut=E.half_lut()
    for block_num in split_blocks(total_blocks,worker_id,WORKERS):
        a=block_num*BLOCK;e=min(a+BLOCK,n);receipt=parts/f'{block_num:08d}.json'
        if receipt.exists():
            rec=json.loads(receipt.read_text())
            assert rec['start']==a and rec['end']==e
            assert rec['output_sha256']==B.sha_bytes(neighbors[a:e],distance[a:e],overlap_out[a:e])
            continue
        cand=np.asarray(shortlist[a:e],np.int32)
        assert cand.min()>=0 and cand.max()<n
        qr=np.asarray(original[a:e],np.int64)
        jr=np.asarray(original[cand],np.int64)
        raw=E.pair_batch(qr,jr,ptr,ix,val,norms,bits,K,lut)
        den=np.sqrt(np.asarray(energy[qr],np.float32)[:,None]*
                    np.asarray(energy[jr],np.float32))
        assert np.isfinite(raw).all() and (den>0).all()
        sim=np.clip(raw/den,-1,1)
        support=np.einsum('bd,bkd->bk',np.asarray(footprint[qr],np.float32),
                          np.asarray(footprint[jr],np.float32),optimize=True).clip(0,1)
        order=np.argsort(-sim,axis=1,kind='stable')[:,:K_OUTPUT]
        neighbors[a:e]=np.take_along_axis(cand,order,axis=1)
        distance[a:e]=np.take_along_axis(sim,order,axis=1)
        overlap_out[a:e]=np.rint(255*np.take_along_axis(support,order,axis=1)).astype(np.uint8)
        # The small per-block ranges are the durability boundary.
        for x in [neighbors,distance,overlap_out]:
            byte0=x.offset+a*K_OUTPUT*x.dtype.itemsize
            byte1=x.offset+e*K_OUTPUT*x.dtype.itemsize
            lo=byte0//4096*4096;hi=min(len(x._mmap),(byte1+4095)//4096*4096)
            x._mmap.flush(lo,hi-lo)
        M.save(receipt,dict(start=a,end=e,worker=worker_id,
            output_sha256=B.sha_bytes(neighbors[a:e],distance[a:e],overlap_out[a:e]),
            low_overlap=int((support<.2).sum()),median_similarity=float(np.median(sim))))
        if block_num%100==0:
            M.save(F.OUT/f'exact_parallel_worker_{worker_id}.json',dict(last_block=block_num,rows=e))
            print('exact sparse token rerank worker',worker_id,'row',e,'/',n,flush=True)
    print('exact sparse token rerank worker',worker_id,'complete',flush=True)

def finalize():
    ct=json.loads((F.OUT/'exact_parallel_contract.json').read_text())
    n=ct['rows'];blocks=math.ceil(n/BLOCK);parts=F.OUT/'exact_parallel_parts'
    for i in range(blocks):
        assert (parts/f'{i:08d}.json').exists(),f'missing exact block {i}'
    products={str(p):M.sha(p) for p in paths()}
    M.save(F.OUT/'exact_rerank_complete.json',dict(complete=True,rows=n,k=K_OUTPUT,
        tag=TAG,contract_sha256=M.sha(F.OUT/'exact_parallel_contract.json'),
        receipts=blocks,products=products,
        scope='Final exact sparse atom-token similarity; pooled mean used only for candidate retrieval'))
    print('exact sparse token rerank complete',n,flush=True)

if __name__=='__main__':
    assert len(sys.argv)>=2
    if sys.argv[1]=='battery':battery()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':worker(int(sys.argv[2]))
    elif sys.argv[1]=='finalize':finalize()
    else:raise SystemExit('battery|prepare|worker ID|finalize')
