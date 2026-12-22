#!/usr/bin/env python3
"""Exhaustive inner-product kNN in CountSketch space on the GPUs (candidate proposal only).

Database = all 15,902,406 unit fp16 sketch rows; every query is searched
against every row (no index, no approximation beyond the sketch itself).
fp16 inputs, fp32 accumulation and fp32 scores; reduced-precision reductions
are disabled. Work unit = (database chunk, query block); each unit's top-K is
merged on the GPU into an on-disk running top-K state per query block, with a
receipt per unit so any card can resume any unit. The self match is removed.

Modes: battery | prepare | worker --gpu N --units a:b | finalize
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B

N=15902406
K=200                     # stored candidates per query (the rule picked 150; 200 keeps a margin, 52 GB on DISK_1)
DB_ROWS=2_000_000         # database chunk resident on the GPU (2M x 512 fp16 = 2 GB; x 2048 = 8 GB)
Q_BLOCK=65536             # queries per block (state = Q_BLOCK x K x 8 B = 262 MB)
Q_SUB=4096                # queries per GEMM tile (4096 x 2M fp32 scores = 32 GB -> tile the db too)
DB_SUB=262144             # database rows per GEMM tile (4096 x 262144 fp32 = 4.3 GB)

def config(sketch_dir):
    sketch_dir=Path(sketch_dir)
    done=json.loads((sketch_dir/'complete.json').read_text());assert done['complete']
    width=int(done['width'])
    # Bookkeeping (state, receipts, candidates) may live off the NTFS sketch disk: the ntfs3
    # receipts directory wedged on 2026-09-25 (a vfs_unlink stuck in D state).
    out=Path(os.environ['SKETCH_KNN_OUT']) if os.environ.get('SKETCH_KNN_OUT') else sketch_dir/f'knn_k{K}'
    return sketch_dir,width,out

def n_units():
    return -(-N//DB_ROWS),-(-N//Q_BLOCK)

def battery():
    import torch
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    rng=np.random.default_rng(0);n,d,k=3000,64,7
    X=rng.standard_normal((n,d)).astype(np.float32);X/=np.linalg.norm(X,axis=1,keepdims=True)
    ref=X@X.T;np.fill_diagonal(ref,-np.inf)
    ref_ids=np.argsort(-ref,axis=1)[:,:k]
    dev='cpu'
    state_s=np.full((n,k),-np.inf,np.float32);state_i=np.full((n,k),-1,np.int32)
    for a in range(0,n,1000):
        b=min(a+1000,n)
        merge_unit(torch,dev,X,a,b,X[1000:],1000,n,state_s[a:b],state_i[a:b],q_sub=256,db_sub=700)
        merge_unit(torch,dev,X,a,b,X[:1000],0,1000,state_s[a:b],state_i[a:b],q_sub=256,db_sub=700)
    assert np.array_equal(np.sort(state_i,axis=1),np.sort(ref_ids,axis=1))
    got=np.take_along_axis(ref,state_i,axis=1)
    assert np.allclose(np.sort(got,axis=1)[:,::-1],state_s,atol=2e-3)
    assert n_units()[0]*DB_ROWS>=N and n_units()[1]*Q_BLOCK>=N
    M.save(ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'/'sketch_knn_battery.json',
        dict(complete=True,checks=4,script_sha256=M.sha(__file__)))
    print('sketch kNN battery PASS 4',flush=True)

def merge_unit(torch,dev,Q,qa,qb,Dm,da,db,state_s,state_i,q_sub=Q_SUB,db_sub=DB_SUB):
    """Search queries [qa,qb) against database rows [da,db); merge into the running top-K."""
    dt=torch.float16 if str(dev)!='cpu' else torch.float32
    # Dm is already the database chunk for rows [da,db); da/db only label the ids.
    assert Dm.shape[0]==db-da
    dbt=torch.from_numpy(np.ascontiguousarray(Dm)).to(dev,dt)
    k=state_s.shape[1]
    for a in range(qa,qb,q_sub):
        b=min(a+q_sub,qb)
        qt=torch.from_numpy(np.ascontiguousarray(Q[a:b])).to(dev,dt)
        best_s=torch.from_numpy(state_s[a-qa:b-qa]).to(dev)
        best_i=torch.from_numpy(state_i[a-qa:b-qa]).to(dev)
        for c in range(0,db-da,db_sub):
            e=min(c+db_sub,db-da)
            s=(qt@dbt[c:e].T).float()
            ids=torch.arange(da+c,da+e,device=dev,dtype=torch.int32)
            # remove the self match
            qi=torch.arange(a,b,device=dev,dtype=torch.int32)[:,None]
            s=torch.where(ids[None,:]==qi,torch.full_like(s,-float('inf')),s)
            kk=min(k,e-c)
            ts,ti=torch.topk(s,kk,dim=1)
            cand_s=torch.cat([best_s,ts],1);cand_i=torch.cat([best_i,ids[ti]],1)
            ms,mi=torch.topk(cand_s,k,dim=1)
            best_s=ms;best_i=torch.gather(cand_i,1,mi)
        state_s[a-qa:b-qa]=best_s.cpu().numpy();state_i[a-qa:b-qa]=best_i.cpu().numpy()

def prepare(sketch_dir):
    sketch_dir,width,out=config(sketch_dir)
    cert=json.loads((ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'/'sketch_knn_battery.json').read_text())
    assert cert['script_sha256']==M.sha(__file__)
    vec=np.load(sketch_dir/'sketch_f16.npy',mmap_mode='r');assert vec.shape==(N,width)
    out.mkdir(exist_ok=True);(out/'units').mkdir(exist_ok=True);(out/'state').mkdir(exist_ok=True)
    ct=dict(script_sha256=M.sha(__file__),sketch_sha256=json.loads((sketch_dir/'complete.json').read_text())['sketch_sha256'],
        rows=N,width=width,k=K,db_rows=DB_ROWS,q_block=Q_BLOCK,units=list(n_units()),
        precision='fp16 inputs, fp32 accumulation, fp32 scores, reduced-precision reduction off',
        scope='candidate proposal only; exact sparse token kernel decides')
    cp=out/'contract.json'
    if cp.exists():
        old=json.loads(cp.read_text())   # annotation keys (patched_from, patch_note) are allowed
        assert {k:old.get(k) for k in ct}==ct,{k:(old.get(k),ct[k]) for k in ct if old.get(k)!=ct[k]}
    else:M.save(cp,ct)
    nd,nq=n_units()
    for qb in range(nq):
        p=out/'state'/f'q{qb:04d}.npz'
        if not p.exists():
            a=qb*Q_BLOCK;b=min(a+Q_BLOCK,N)
            np.savez(p,score=np.full((b-a,K),-np.inf,np.float32),ids=np.full((b-a,K),-1,np.int32),done=np.zeros(nd,bool))
    print('sketch kNN prepared',width,'units',nd,'x',nq,flush=True)

def worker(sketch_dir,gpu,units,qblocks=None):
    """units = database-chunk range; qblocks = query-block range. Concurrent workers MUST own
    disjoint query-block ranges (each query block has one shared state file; two workers merging
    different database chunks into the same block race and lose updates, 2026-09-25 17:45)."""
    import torch
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    assert os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID' and os.environ.get('CUDA_VISIBLE_DEVICES')==str(gpu)
    dev=torch.device('cuda:0');name=torch.cuda.get_device_name(0)
    sketch_dir,width,out=config(sketch_dir)
    ct=json.loads((out/'contract.json').read_text());assert ct['script_sha256']==M.sha(__file__)
    vec=np.load(sketch_dir/'sketch_f16.npy',mmap_mode='r')
    nd,nq=n_units();lo,hi=units
    t0=time.time();done_units=0
    for d in range(lo,hi):
        da=d*DB_ROWS;db=min(da+DB_ROWS,N)
        qlo,qhi=(0,nq) if qblocks is None else qblocks
        pending=[qb for qb in range(qlo,qhi) if not (out/'units'/f'd{d:03d}_q{qb:04d}.json').exists()]
        if not pending:continue
        Dm=np.asarray(vec[da:db])
        for qb in pending:
            qa=qb*Q_BLOCK;qb_=min(qa+Q_BLOCK,N)
            sp=out/'state'/f'q{qb:04d}.npz'
            with np.load(sp) as z:state_s=z['score'].copy();state_i=z['ids'].copy();done=z['done'].copy()
            if done[d]:
                M.save(out/'units'/f'd{d:03d}_q{qb:04d}.json',dict(complete=True,gpu=gpu,recovered=True));continue
            merge_unit(torch,dev,vec,qa,qb_,Dm,da,db,state_s,state_i)
            done[d]=True
            tmp=sp.with_name(sp.name+'.tmp.npz');np.savez(tmp,score=state_s,ids=state_i,done=done);os.replace(tmp,sp)
            M.save(out/'units'/f'd{d:03d}_q{qb:04d}.json',dict(complete=True,gpu=gpu,device=name,
                seconds=time.time()-t0,state_sha256=M.sha(sp)))
            done_units+=1
            if done_units%8==0:print('sketch kNN',name,'db',d,'q',qb,'units',done_units,f'{time.time()-t0:.0f}s',flush=True)
        del Dm;torch.cuda.empty_cache()
    print('sketch kNN worker complete',gpu,units,done_units,f'{time.time()-t0:.0f}s',flush=True)

def repair(sketch_dir):
    """Two workers sharing a query block's state file can lose an update (read-modify-write race across
    database chunks, 2026-09-25 17:45): a lost unit leaves its done flag False while its receipt exists.
    Drop those receipts so a single sequential worker recomputes them; the top-K merge is order-free."""
    sketch_dir,width,out=config(sketch_dir)
    nd,nq=n_units();lost=[]
    for qb in range(nq):
        with np.load(out/'state'/f'q{qb:04d}.npz') as z:done=z['done']
        for d in np.flatnonzero(~done):
            r=out/'units'/f'd{d:03d}_q{qb:04d}.json'
            if r.exists():r.unlink();lost.append((int(d),qb))
    M.save(out/'repair.json',dict(lost_units=lost,count=len(lost),note='receipts dropped; recompute sequentially on one card'))
    print('sketch kNN repair: units to recompute',len(lost),flush=True)

def finalize(sketch_dir):
    sketch_dir,width,out=config(sketch_dir)
    nd,nq=n_units()
    ids=np.lib.format.open_memmap(out/'candidates_k.npy.tmp',mode='w+',dtype=np.int32,shape=(N,K))
    sc=np.lib.format.open_memmap(out/'scores_k.npy.tmp',mode='w+',dtype=np.float32,shape=(N,K))
    for qb in range(nq):
        with np.load(out/'state'/f'q{qb:04d}.npz') as z:
            assert z['done'].all(),qb
            a=qb*Q_BLOCK;b=min(a+Q_BLOCK,N)
            s=z['score'];i=z['ids'];o=np.argsort(-s,axis=1,kind='stable')
            ids[a:b]=np.take_along_axis(i,o,axis=1);sc[a:b]=np.take_along_axis(s,o,axis=1)
    assert ids.min()>=0 and np.isfinite(sc).all()
    ids.flush();sc.flush();del ids,sc
    os.replace(out/'candidates_k.npy.tmp',out/'candidates_k.npy');os.replace(out/'scores_k.npy.tmp',out/'scores_k.npy')
    M.save(out/'complete.json',dict(complete=True,rows=N,k=K,width=width,contract_sha256=M.sha(out/'contract.json'),
        candidates_sha256=M.sha(out/'candidates_k.npy'),scores_sha256=M.sha(out/'scores_k.npy'),
        note='Exhaustive sketch-space candidates; not a graph; exact kernel decides'))
    print('sketch kNN complete',width,K,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','prepare','worker','finalize','repair'])
    ap.add_argument('--sketch',default='/media/jubooz/DISK_1/v2_direct_atom_spatial_sketch_20260925')
    ap.add_argument('--gpu',type=int,default=1);ap.add_argument('--units',default='0:8');ap.add_argument('--qblocks',default=None)
    a=ap.parse_args()
    if a.mode=='battery':battery()
    elif a.mode=='prepare':prepare(a.sketch)
    elif a.mode=='worker':
        lo,hi=[int(x) for x in a.units.split(':')]
        qb=tuple(int(x) for x in a.qblocks.split(':')) if a.qblocks else None
        worker(a.sketch,a.gpu,(lo,hi),qb)
    elif a.mode=='repair':repair(a.sketch)
    else:finalize(a.sketch)
