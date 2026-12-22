#!/usr/bin/env python3
"""Rerank pooled candidates by the smooth sparse-atom token-field kernel."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_token_sketch as T

GP=ROOT/'graph_pipeline'
OUT=GP/'outputs_v2_vitl_maskaware_regionmean_geometry'
SOURCE=GP/'outputs_v2_vitl_maskaware_regionmean_v1_20260925'
TAG='native127_atomsketch64'
K=100

def scores(qi,qj,si,sj,mi,mj,ni,nj):
    # qi: B×D, qj: B×K×D, masks: B×64 / B×K×64.
    dot=np.einsum('bd,bkd->bk',qi,qj,dtype=np.int32,optimize=True).astype(np.float32)
    atom=np.clip(dot*si[:,None]*sj,-1,1)
    overlap=np.einsum('bd,bkd->bk',mi,mj,optimize=True).astype(np.float32)
    overlap=np.clip(overlap,0,1)
    uncertainty=np.sqrt(1/ni[:,None]+1/nj)/np.maximum(overlap,.1)
    sim=atom-.02*(1-overlap)-.01*np.minimum(uncertainty,4)
    return sim,overlap,uncertainty

def battery():
    a=np.zeros((2,4),np.int8);a[:,0]=10
    b=np.zeros((2,2,4),np.int8);b[:,:,0]=10;b[0,1,0]=-10
    mi=np.ones((2,2),np.float32)/np.sqrt(2)
    mj=np.tile(mi[:,None,:],(1,2,1))
    z,o,u=scores(a,b,np.ones(2,np.float32)*.1,
        np.ones((2,2),np.float32)*.1,mi,mj,
        np.array([64,8]),np.full((2,2),64))
    assert z[0,0]>z[0,1] and np.allclose(o,1)
    assert u[1,0]>u[0,0]
    M.save(T.OUT/'rerank_battery.json',dict(complete=True,checks=3,
        inputs={str(p):M.sha(p) for p in [Path(__file__),T.SPEC]}))
    print('direct token rerank battery PASS 3',flush=True)

def run():
    b=json.loads((T.OUT/'rerank_battery.json').read_text())
    assert b['complete'] and b['inputs']=={
        str(p):M.sha(p) for p in [Path(__file__),T.SPEC]}
    sketch=json.loads((T.OUT/'complete.json').read_text())
    compact=json.loads((OUT/'complete.json').read_text())
    assert sketch['complete'] and compact['complete']
    srcn=OUT/f'neighbors_k{K}_native127.npy';srcd=OUT/f'distances_k{K}_native127.npy'
    assert srcn.exists() and srcd.exists()
    ct=dict(sketch_sha256=M.sha(T.OUT/'complete.json'),
        compact_sha256=M.sha(OUT/'complete.json'),
        candidate_neighbors_sha256=M.sha(srcn),candidate_scores_sha256=M.sha(srcd),
        script_sha256=M.sha(__file__),spec_sha256=M.sha(T.SPEC),k=K,tag=TAG)
    cp=T.OUT/'rerank_contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    if (T.OUT/'rerank_complete.json').exists():
        done=json.loads((T.OUT/'rerank_complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        print('direct token rerank checkpoint verified');return
    rows=np.load(OUT/'original_row.npy',mmap_mode='r')
    neighbors=np.load(srcn,mmap_mode='r')
    assert neighbors.shape==(len(rows),K)
    field=np.load(T.OUT/'field_int8.npy',mmap_mode='r')
    scale=np.load(T.OUT/'field_scale.npy',mmap_mode='r')
    footprint=np.load(T.OUT/'mask_feature.npy',mmap_mode='r')
    count=np.load(SOURCE/'retained_cells.npy',mmap_mode='r')
    n=len(rows)
    nn_path=OUT/f'neighbors_k{K}_{TAG}.npy'
    dd_path=OUT/f'distances_k{K}_{TAG}.npy'
    ov_path=OUT/f'overlap_k{K}_{TAG}.npy'
    nn=np.load(nn_path,mmap_mode='r+') if nn_path.exists() else np.lib.format.open_memmap(nn_path,mode='w+',dtype=np.int32,shape=(n,K))
    dd=np.load(dd_path,mmap_mode='r+') if dd_path.exists() else np.lib.format.open_memmap(dd_path,mode='w+',dtype=np.float32,shape=(n,K))
    ov=np.load(ov_path,mmap_mode='r+') if ov_path.exists() else np.lib.format.open_memmap(ov_path,mode='w+',dtype=np.uint8,shape=(n,K))
    parts=T.OUT/'rerank_parts';parts.mkdir(exist_ok=True)
    block=256
    for a in range(0,n,block):
        e=min(a+block,n);rp=parts/f'{a:08d}.json'
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['start']==a and rec['end']==e
            assert rec['sha256']==B.sha_bytes(nn[a:e],dd[a:e],ov[a:e])
            continue
        candidate=np.asarray(neighbors[a:e],np.int32)
        assert candidate.min()>=0 and candidate.max()<n
        qr=np.asarray(rows[a:e]);jr=np.asarray(rows[candidate])
        qi=np.asarray(field[qr],np.int8).reshape(e-a,-1)
        qj=np.asarray(field[jr],np.int8).reshape(e-a,K,-1)
        sim,overlap,uncertainty=scores(qi,qj,
            np.asarray(scale[qr],np.float32),np.asarray(scale[jr],np.float32),
            np.asarray(footprint[qr],np.float32),np.asarray(footprint[jr],np.float32),
            np.asarray(count[qr],np.float32),np.asarray(count[jr],np.float32))
        order=np.argsort(-sim,axis=1,kind='stable')
        nn[a:e]=np.take_along_axis(candidate,order,axis=1)
        dd[a:e]=np.take_along_axis(sim,order,axis=1)
        ov[a:e]=np.rint(255*np.take_along_axis(overlap,order,axis=1)).clip(0,255).astype(np.uint8)
        nn.flush();dd.flush();ov.flush()
        M.save(rp,dict(start=a,end=e,sha256=B.sha_bytes(nn[a:e],dd[a:e],ov[a:e]),
            low_overlap=int((overlap<.2).sum()),
            uncertainty_median=float(np.median(uncertainty))))
        if a%(block*100)==0:
            M.save(T.OUT/'rerank_progress.json',dict(rows=e,total=n))
            print('direct token rerank',e,'/',n,flush=True)
    products={str(p):M.sha(p) for p in [nn_path,dd_path,ov_path]}
    M.save(T.OUT/'rerank_complete.json',dict(complete=True,rows=n,k=K,tag=TAG,
        contract_sha256=M.sha(cp),products=products,
        scope='Provisional candidate rerank by 64-dimensional random-projected smooth atom-token kernel; exact sparse pair ranking remains a separate certification gate'))
    print('direct token rerank complete',n,flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
