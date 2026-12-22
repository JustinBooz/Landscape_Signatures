#!/usr/bin/env python3
"""Source-balanced photo candidates for every fitted sparse atom-token axis.

Operates on original retained 8x8 tokens. This selects review examples, not
axis names or a preferred dimensionality.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F
import reconstruct_exterior_mask_v1 as R

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_axes_20260925'
POOL=64

def source(stem):
    return re.sub(r'-\d{6}$','',stem.split('__')[-1])

def update(best,score,tokens,side):
    k=min(POOL*4,len(score))
    if k==0:return best
    z=score if side=='positive' else -score
    ix=np.argpartition(-z,k-1)[:k]
    incoming=[(float(z[i]),int(tokens[i])) for i in ix]
    merged=sorted(best+incoming,key=lambda x:(-x[0],x[1]))
    out=[];seen_images=set()
    for value,token in merged:
        image=token//64
        if image in seen_images:continue
        seen_images.add(image);out.append((value,token))
        if len(out)==POOL:break
    return out

def run(fit_path):
    fit_path=Path(fit_path).resolve()
    done=fit_path.parent/'complete.json'
    assert json.loads(done.read_text())['complete']
    with np.load(fit_path) as z:
        V=z['atom_loadings'].astype(np.float32)
    with np.load(OUT/'full_moments.npz') as z:
        mu=z['atom_mean'].astype(np.float32)
    assert V.ndim==2 and V.shape[0]==B.M
    k=V.shape[1];offset=mu@V
    layout=json.loads((F.OUT/'layout.json').read_text())
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    norms=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    target=OUT/f'pole_candidates_{fit_path.parent.name}.json'
    if target.exists():
        saved=json.loads(target.read_text())
        assert saved['fit_sha256']==M.sha(fit_path)
        print('sparse axis pole candidates checkpoint verified');return
    progress=OUT/f'pole_progress_{fit_path.parent.name}.json'
    if progress.exists():
        state=json.loads(progress.read_text())
        assert state['fit_sha256']==M.sha(fit_path)
        start=state['next_shard']
        best={(x[0],int(x[1]),x[2]):[(float(z[0]),int(z[1])) for z in x[3]]
              for x in state['groups']}
    else:start=0;best={}
    for no in range(start,len(layout['parts'])):
        part=layout['parts'][no]
        tl,th=part['token_start'],part['token_end']
        lo,hi=part['nnz_start'],part['nnz_end']
        p=np.asarray(ptr[tl:th+1],np.int64)-lo
        a=np.asarray(ix[lo:hi],np.int32)
        v=val[lo:hi].view(np.float16).astype(np.float32)
        X=sparse.csr_matrix((v,a,p),shape=(th-tl,B.M))
        keep=R.unpack(bits[part['row_start']:part['row_end']]).reshape(-1)
        local=np.flatnonzero(keep)
        X=X[keep]
        nr=np.asarray(norms[tl:th][keep],np.float32)
        good=nr>0
        local=local[good];X=X[good];nr=nr[good]
        X.data/=np.repeat(nr,np.diff(X.indptr))
        Z=np.asarray(X@V,np.float32)-offset
        tokens=tl+local;src=source(part['stem'])
        for axis in range(k):
            for side in ('positive','negative'):
                key=(src,axis,side)
                best[key]=update(best.get(key,[]),Z[:,axis],tokens,side)
        if (no+1)%25==0 or no+1==len(layout['parts']):
            M.save(progress,dict(fit_sha256=M.sha(fit_path),next_shard=no+1,
                groups=[[s,a,p,v] for (s,a,p),v in best.items()]))
            print('sparse axis poles',no+1,'/',len(layout['parts']),flush=True)
    records=[]
    for (src,axis,side),candidates in sorted(best.items()):
        seen=set();chosen=[]
        for score,token in candidates:
            row=token//64;cell=token%64
            if row in seen:continue
            seen.add(row)
            chosen.append(dict(source=src,axis=axis,side=side,
                original_global_index=row,cell=cell,row=cell//8,column=cell%8,
                token_axis_score=score if side=='positive' else -score))
            if len(chosen)==8:break
        records.extend(chosen)
    M.save(target,dict(complete=True,fit=str(fit_path),fit_sha256=M.sha(fit_path),
        axes_search_rung=k,records=records,
        note='Exact sparse token pole photo candidates; no axis count or names accepted'))
    print('sparse axis pole candidates',len(records),'from',len(best),'groups',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fit',required=True)
    run(p.parse_args().fit)
