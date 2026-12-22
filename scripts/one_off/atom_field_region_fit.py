#!/usr/bin/env python3
"""Exact retained-region moments in the frozen ViT-L region-axis coordinates."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import reconstruct_exterior_mask_v1 as R
import build_region_first_exterior_sensitivity as B

GP=ROOT/'graph_pipeline'
OUT=GP/'outputs_v2_vitl_exterior_atom_field_v1_20260925'
SCORES=GP/'outputs_v2_vitl/region_axes/scores'
META=GP/'outputs_v2_vitl/region_axes/score_meta_8.json'
PROJECTOR=GP/'outputs_v2_vitl/region_axes/lattice8/centered/projector_vitl8.npz'
SPEC=ROOT/'v2/masked_view_comparability_20260925.md'
K=127

def source_identity(path):
    s=path.stat();return dict(path=str(path.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns)

def contract():
    mask=json.loads((M.OUT/'complete.json').read_text())
    score=json.loads(META.read_text())
    assert mask['complete'] and mask['E_cells']>0
    assert score['rows_scored']==B.N and score['dtype']=='int8' and score['K8_centered']==K
    q=SCORES/'scores8_centered.npy';sc=SCORES/'scores8_centered.scale.npy'
    return dict(mask_receipt_sha256=M.sha(M.OUT/'complete.json'),
        score_meta_sha256=M.sha(META),projector_sha256=M.sha(PROJECTOR),
        script_sha256=M.sha(__file__),spec_sha256=M.sha(SPEC),
        score=source_identity(q),scale=source_identity(sc),
        retained_regions=mask['E_cells'],rows=B.N,k=K)

def battery():
    q=np.array([[[10,20],[30,-40]],[[10,10],[20,20]]],np.int8)
    s=np.array([[.1,.2],[.5,.5]],np.float16)
    z=q.astype(np.float32)*s.astype(np.float32)[...,None]
    mask=np.array([[1,0],[1,1]],bool)
    x=z[mask]
    mean=x.mean(0);cross=x.T@x
    assert np.allclose(mean,[16/3,17/3],atol=.003)
    assert np.allclose(cross,[[126,127],[127,129]],atol=.03)
    assert R.unpack(np.array([1],np.uint64))[0,0]
    OUT.mkdir(exist_ok=True,parents=True)
    M.save(OUT/'region_fit_battery.json',dict(complete=True,checks=4,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC]}))
    print('atom-field retained-region moment battery PASS 4',flush=True)

def run():
    b=json.loads((OUT/'region_fit_battery.json').read_text())
    assert b['complete'] and b['inputs']=={str(p):M.sha(p) for p in [Path(__file__),SPEC]}
    ct=contract();cp=OUT/'region_fit_contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    if (OUT/'region_fit_complete.json').exists():
        done=json.loads((OUT/'region_fit_complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        assert done['fit_sha256']==M.sha(OUT/'region_fit.npz')
        print('retained-region fit checkpoint verified');return
    q=np.load(SCORES/'scores8_centered.npy',mmap_mode='r')
    sc=np.load(SCORES/'scores8_centered.scale.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    assert q.shape==(B.N,64,K) and sc.shape==(B.N,64) and len(bits)==B.N
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    assert len(inv)==2028
    parts=OUT/'region_fit_parts';parts.mkdir(exist_ok=True)
    start=0;total=0;sums=np.zeros(K,np.float64);cross=np.zeros((K,K),np.float64)
    for no,item in enumerate(inv,1):
        end=start+int(item['frames']);stem=item['stem']
        rp=parts/f'{stem}.npz'
        if rp.exists():
            with np.load(rp) as x:
                assert int(x['start'])==start and int(x['end'])==end
                n=int(x['n']);su=x['sum'];cr=x['cross']
        else:
            n=0;su=np.zeros(K,np.float64);cr=np.zeros((K,K),np.float64)
            for a in range(start,end,512):
                e=min(a+512,end)
                keep=R.unpack(bits[a:e])
                z=q[a:e].astype(np.float32)*sc[a:e].astype(np.float32)[...,None]
                x=z[keep]
                if len(x):
                    n+=len(x);su+=x.sum(0,dtype=np.float64)
                    cr+=(x.T@x).astype(np.float64)
            np.savez(rp,start=start,end=end,n=n,sum=su,cross=cr)
        total+=n;sums+=su;cross+=cr;start=end
        if no%25==0:
            M.save(OUT/'region_fit_progress.json',dict(shards=no,rows=start,retained_regions=total))
            print('retained-region moments',no,'/',len(inv),'E',total,flush=True)
    assert start==B.N and total==ct['retained_regions']
    mean=sums/total
    cov=(cross-total*np.outer(mean,mean))/(total-1)
    cov=(cov+cov.T)/2
    w,V=np.linalg.eigh(cov);order=np.argsort(w)[::-1];w=w[order];V=V[:,order]
    assert np.isfinite(w).all() and w[-1]>-1e-5
    w=np.maximum(w,0)
    k90=int(np.searchsorted(np.cumsum(w)/w.sum(),.9)+1)
    np.savez(OUT/'region_fit.npz',mean=mean,eigenvalues=w,rotation=V,
             region_count=np.int64(total),k90=np.int64(k90))
    assert contract()==ct
    M.save(OUT/'region_fit_complete.json',dict(complete=True,retained_regions=total,
        original_rows=B.N,axes=K,k90=k90,eigenvalue_min=float(w[-1]),
        contract_sha256=M.sha(cp),fit_sha256=M.sha(OUT/'region_fit.npz'),
        scope='Exact all-E moments in certified quantized ViT-L region-axis coordinates; PCA of these regional scores'))
    print('all-retained-region fit complete',total,'K90',k90,flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
