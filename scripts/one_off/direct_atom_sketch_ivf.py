#!/usr/bin/env python3
"""Bounded-GPU IVF retrieval pilot for the full atom-derived spatial sketch.

Only candidate generation happens here. Exact sparse token-field scoring is
the authority for image geometry. Sharding avoids a resident 16M-row index.
"""
import json
import shutil
import sys
from pathlib import Path

import faiss
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import direct_atom_spatial_countsketch as S

OUT=S.OUT/'ivf_pilot'
AUDIT=ROOT/'graph_pipeline/outputs_v2_vitl_direct_atom_candidate_audit_20260925'
NLIST=8192
NPROBE=256
SHARD=2_000_000
SEARCH_K=1000
TRAIN_N=262_144
FULL_QUERY_CHUNK=500_000
FULL_QUERY_BATCH=2048

def paths():
    OUT.mkdir(exist_ok=True,parents=True)
    vectors=np.load(S.OUT/'sketch_f16.npy',mmap_mode='r')
    assert vectors.shape==(15_902_406,S.WIDTH)
    q=np.load(AUDIT/'queries.npy')
    assert len(q)==768
    return vectors,q

def train(vectors):
    path=OUT/'trained.index'
    if path.exists():return faiss.read_index(str(path))
    rng=np.random.default_rng(20260925)
    rows=np.sort(rng.choice(len(vectors),TRAIN_N,replace=False))
    sample=np.ascontiguousarray(vectors[rows],np.float32)
    res=faiss.StandardGpuResources()
    res.setTempMemory(512*1024*1024)
    cpu=faiss.IndexIVFFlat(faiss.IndexFlatIP(S.WIDTH),S.WIDTH,NLIST,
                           faiss.METRIC_INNER_PRODUCT)
    opt=faiss.GpuClonerOptions();opt.useFloat16=True
    gpu=faiss.index_cpu_to_gpu(res,0,cpu,opt)
    gpu.train(sample)
    assert gpu.is_trained
    faiss.write_index(faiss.index_gpu_to_cpu(gpu),str(path))
    M.save(OUT/'train.json',dict(complete=True,nlist=NLIST,training_rows=TRAIN_N,
        sketch_sha256=M.sha(S.OUT/'complete.json'),index_sha256=M.sha(path)))
    print('atom sketch IVF trained',TRAIN_N,'rows',NLIST,'lists',flush=True)
    return faiss.read_index(str(path))

def merge(score,ids,more_score,more_ids):
    all_score=np.concatenate([score,more_score],axis=1)
    all_ids=np.concatenate([ids,more_ids],axis=1)
    pick=np.argpartition(-all_score,SEARCH_K-1,axis=1)[:,:SEARCH_K]
    score=np.take_along_axis(all_score,pick,axis=1)
    ids=np.take_along_axis(all_ids,pick,axis=1)
    order=np.argsort(-score,axis=1)
    return np.take_along_axis(score,order,axis=1),np.take_along_axis(ids,order,axis=1)

def pilot():
    vectors,q=paths()
    trained=train(vectors)
    res=faiss.StandardGpuResources()
    res.setTempMemory(512*1024*1024)
    opt=faiss.GpuClonerOptions();opt.useFloat16=True
    gpu=faiss.index_cpu_to_gpu(res,0,trained,opt)
    gpu.nprobe=NPROBE
    query=np.ascontiguousarray(vectors[q],np.float32)
    score=np.full((len(q),SEARCH_K),-np.inf,np.float32)
    ids=np.full((len(q),SEARCH_K),-1,np.int32)
    checkpoint=OUT/'checkpoint.npz'
    start=0
    if checkpoint.exists():
        saved=np.load(checkpoint)
        start=int(saved['next_row'])
        score=saved['score'].copy();ids=saved['ids'].copy()
    for a in range(start,len(vectors),SHARD):
        b=min(a+SHARD,len(vectors))
        gpu.reset()
        gpu.add(np.ascontiguousarray(vectors[a:b],np.float32))
        d,i=gpu.search(query,SEARCH_K)
        i=i.astype(np.int32);i[i>=0]+=a
        score,ids=merge(score,ids,d,i)
        temp=checkpoint.with_suffix('.tmp.npz')
        np.savez(temp,next_row=b,score=score,ids=ids)
        temp.replace(checkpoint)
        print('atom sketch IVF pilot',b,'/',len(vectors),flush=True)
    assert ids.min()>=0
    np.save(OUT/'candidates_k1000.npy',ids)
    exact=np.load(AUDIT/'spatial_sketch_k1000.npy')
    recall={}
    for k in (100,200,500,1000):
        scores=[len(set(ids[j,:k])&set(exact[j,:k]))/k for j in range(len(q))]
        recall[str(k)]=dict(mean=float(np.mean(scores)),q10=float(np.quantile(scores,.1)))
    M.save(OUT/'pilot.json',dict(complete=True,queries=len(q),nlist=NLIST,
        nprobe=NPROBE,shard=SHARD,search_k=SEARCH_K,
        reference='exact global 512D spatial-sketch search, same prefix width',
        sketch_prefix_recall=recall,
        limitation='IVF candidates only; final atom-token kernel still requires exact reranking',
        candidates_sha256=M.sha(OUT/'candidates_k1000.npy')))
    print('atom sketch IVF pilot complete',recall,flush=True)

def full():
    vectors,_=paths()
    pilot_path=OUT/'token_recall.json'
    assert json.loads(pilot_path.read_text())['complete']
    trained=faiss.read_index(str(OUT/'trained.index'))
    outdir=S.OUT/'ivf_full'
    outdir.mkdir(exist_ok=True)
    output=outdir/f'candidates_k{SEARCH_K}.npy'
    contract=dict(rows=len(vectors),width=S.WIDTH,search_k=SEARCH_K,
        query_chunk=FULL_QUERY_CHUNK,query_batch=FULL_QUERY_BATCH,
        shard=SHARD,nlist=NLIST,nprobe=NPROBE,
        sketch_sha256=M.sha(S.OUT/'complete.json'),
        trained_index_sha256=M.sha(OUT/'trained.index'),
        pilot_sha256=M.sha(OUT/'pilot.json'),
        token_audit_sha256=M.sha(pilot_path),
        scope='candidate retrieval only; exact sparse token-field rerank required')
    cp=outdir/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==contract
    else:M.save(cp,contract)
    if output.exists():
        dest=np.load(output,mmap_mode='r+')
        assert dest.shape==(len(vectors),SEARCH_K)
    else:
        required=len(vectors)*SEARCH_K*4
        assert shutil.disk_usage(outdir).free>required+60_000_000_000
        dest=np.lib.format.open_memmap(output,mode='w+',dtype=np.int32,
                                       shape=(len(vectors),SEARCH_K))
    res=faiss.StandardGpuResources();res.setTempMemory(512*1024*1024)
    opt=faiss.GpuClonerOptions();opt.useFloat16=True
    gpu=faiss.index_cpu_to_gpu(res,0,trained,opt)
    gpu.nprobe=NPROBE
    receipts=outdir/'parts';receipts.mkdir(exist_ok=True)
    for a in range(0,len(vectors),FULL_QUERY_CHUNK):
        b=min(a+FULL_QUERY_CHUNK,len(vectors))
        receipt=receipts/f'{a:08d}.json'
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            assert saved['start']==a and saved['end']==b
            continue
        count=b-a
        score=np.full((count,SEARCH_K),-np.inf,np.float32)
        ids=np.full((count,SEARCH_K),-1,np.int32)
        for base in range(0,len(vectors),SHARD):
            end=min(base+SHARD,len(vectors))
            gpu.reset()
            for chunk in range(base,end,200_000):
                gpu.add(np.ascontiguousarray(vectors[chunk:min(chunk+200_000,end)],np.float32))
            for q0 in range(a,b,FULL_QUERY_BATCH):
                q1=min(q0+FULL_QUERY_BATCH,b)
                d,i=gpu.search(np.ascontiguousarray(vectors[q0:q1],np.float32),SEARCH_K)
                i=i.astype(np.int32);i[i>=0]+=base
                score[q0-a:q1-a],ids[q0-a:q1-a]=merge(
                    score[q0-a:q1-a],ids[q0-a:q1-a],d,i)
            print('atom sketch full queries',a,b,'base',end,'/',len(vectors),flush=True)
        assert ids.min()>=0 and ids.max()<len(vectors)
        dest[a:b]=ids
        dest.flush()
        M.save(receipt,dict(start=a,end=b,complete=True,
                            index_sha256=contract['trained_index_sha256'],
                            candidate_min=int(ids.min()),candidate_max=int(ids.max())))
        print('atom sketch full checkpoint',b,'/',len(vectors),flush=True)
    assert len(list(receipts.glob('*.json')))==(len(vectors)+FULL_QUERY_CHUNK-1)//FULL_QUERY_CHUNK
    M.save(outdir/'complete.json',dict(complete=True,rows=len(vectors),k=SEARCH_K,
        contract_sha256=M.sha(cp),output_sha256=M.sha(output),
        note='Atom-derived IVF candidates only; exact sparse token-field metric pending'))
    print('atom sketch full candidates complete',len(vectors),flush=True)

if __name__=='__main__':
    assert sys.argv[1:] in (['pilot'],['full'])
    pilot() if sys.argv[1]=='pilot' else full()
