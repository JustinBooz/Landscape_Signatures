#!/usr/bin/env python3
"""Full-coordinate source transfer of already fitted sparse atom-token axes.

This checks each global axis against every capture cohort's exact covariance;
it does not fit or name axes and does not claim source labels describe content.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F
import sparse_atom_full_spectrum as S

OUT=S.OUT

def source(stem):return re.sub(r'-\d{6}$','',stem.split('__')[-1])

def run(fit_path):
    fit_path=Path(fit_path).resolve()
    assert json.loads((fit_path.parent/'complete.json').read_text())['complete']
    with np.load(fit_path) as z:V=z['atom_loadings'].astype(np.float32)
    assert V.shape[0]==B.M
    rank=V.shape[1]
    dest=OUT/f'source_transfer_{fit_path.parent.name}'
    dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():
        assert json.loads((dest/'complete.json').read_text())['fit_sha256']==M.sha(fit_path)
        print('source transfer checkpoint verified');return
    layout=json.loads((F.OUT/'layout.json').read_text())
    groups={}
    for j,p in enumerate(layout['parts']):groups.setdefault(source(p['stem']),[]).append(j)
    for name,ids in groups.items():
        assert ids==list(range(ids[0],ids[-1]+1)),name
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    norms=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    global_mu=np.load(OUT/'full_moments.npz')['atom_mean']
    report={}
    for name,ids in sorted(groups.items()):
        final=dest/f'{name}.npz'
        if final.exists():
            with np.load(final) as z:
                report[name]=dict(tokens=int(z['tokens']),
                    eigenvariance=z['variance'].tolist(),
                    source_mean_shift=z['mean_shift'].tolist(),
                    eigen_residual=z['residual'].tolist())
            continue
        progress=dest/f'{name}_progress.json';accum=dest/f'{name}_accum.npy'
        if progress.exists():
            cp=json.loads(progress.read_text())
            assert cp['fit_sha256']==M.sha(fit_path)
            start=cp['next_shard'];Y=np.load(accum);n=cp['tokens']
        else:start=ids[0];Y=np.zeros((B.M,rank),np.float64);n=0
        for j in ids:
            if j<start:continue
            y,count,_=S.shard_product(layout['parts'][j],ptr,ix,val,norms,bits,V)
            Y+=y;n+=count
            if (j-ids[0]+1)%25==0 or j==ids[-1]:
                S.atomic_array(accum,Y)
                M.save(progress,dict(fit_sha256=M.sha(fit_path),next_shard=j+1,tokens=n))
                print('source transfer',name,j-ids[0]+1,'/',len(ids),flush=True)
        su=np.zeros(B.M,np.float64)
        for j in ids:
            p=layout['parts'][j]
            with np.load(OUT/'moments_parts'/f"{p['stem']}.npz") as z:
                su+=z['sum']
        mu=su/n
        C=(Y-n*np.outer(mu,mu@V))/(n-1)
        variance=np.sum(V*C,axis=0)
        residual=np.linalg.norm(C-V*variance,axis=0)/np.maximum(np.linalg.norm(C,axis=0),1e-30)
        mean_shift=(mu-global_mu)@V
        np.savez(final,tokens=n,variance=variance,residual=residual,mean_shift=mean_shift)
        report[name]=dict(tokens=n,eigenvariance=variance.tolist(),
            source_mean_shift=mean_shift.tolist(),eigen_residual=residual.tolist())
    M.save(dest/'complete.json',dict(complete=True,fit=str(fit_path),
        fit_sha256=M.sha(fit_path),rank_search_rung=rank,sources=report,
        note='Exact source covariance transfer of global axes in full atom coordinates; not independent source refits'))
    print('sparse atom axis source transfer complete',len(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fit',required=True)
    run(p.parse_args().fit)
