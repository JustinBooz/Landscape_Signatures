#!/usr/bin/env python3
"""Token scores on the exact atom-space axes: image descriptors and pole candidates.

One streaming pass (8 worker processes over archive shards). Every retained
nonzero token is scored on the top R exact directions (centered by the
certified atom mean). Per eligible image (>= 8 retained cells; the compact
15,902,406-row corpus) it writes, per axis: mean, variance, the within-image
covariance of the score with the cell row and column (a signed spatial trend),
and the arg-max / arg-min cell. These describe fitted token axes; they are not
a metric. Pole candidates follow sparse_atom_axis_poles.py exactly (per source
x axis x side, 64 best tokens, one per image) and are merged at finalize into
the same pole_candidates JSON record format. R is a reporting width only.

Modes: battery | prepare --fit F | worker ID | finalize
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/one_off')]
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F
import reconstruct_exterior_mask_v1 as R
import sparse_atom_full_gram as G

# Reporting width and stores are environment-selectable so the same instrument can score more of the
# stored exact directions (the count of characterized directions is an evidence question, not a constant).
R_AXES=int(os.environ.get('TOKEN_SCORES_R','256'))
OUT=G.OUT/os.environ.get('TOKEN_SCORES_OUT','token_scores')
STORE=Path(os.environ.get('TOKEN_SCORES_STORE','/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925'))
GEO=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry'
WORKERS=int(os.environ.get('TOKEN_SCORES_WORKERS','8'))   # 8 at R=256; 3 at R=1024 (each worker peaks ~15 GB there)
POOL=64
N_COMPACT=15902406

def source(stem):return re.sub(r'-\d{6}$','',stem.split('__')[-1])

def split(total,worker):return range(worker*total//WORKERS,(worker+1)*total//WORKERS)

def update(best,score,tokens,side):
    """Verbatim rule of sparse_atom_axis_poles.update: 64 best, one token per image."""
    k=min(POOL*4,len(score))
    if k==0:return best
    z=score if side=='positive' else -score
    ix=np.argpartition(-z,k-1)[:k]
    incoming=[(float(z[i]),int(tokens[i])) for i in ix]
    merged=sorted(best+incoming,key=lambda x:(-x[0],x[1]))
    out=[];seen=set()
    for value,token in merged:
        image=token//64
        if image in seen:continue
        seen.add(image);out.append((value,token))
        if len(out)==POOL:break
    return out

def image_descriptors(Z,rows,cells,n_images):
    """Per-image mean, variance, row/column score covariance, argmax/argmin cell.

    Z: (tokens, R) centered scores; rows: local image index per token (sorted);
    cells: 0..63 per token. Images without tokens get NaN / 255.
    """
    Rk=Z.shape[1]
    cnt=np.bincount(rows,minlength=n_images).astype(np.float64)
    good=cnt>0
    s1=np.zeros((n_images,Rk));s2=np.zeros((n_images,Rk));sr=np.zeros((n_images,Rk));sc=np.zeros((n_images,Rk))
    np.add.at(s1,rows,Z);np.add.at(s2,rows,Z*Z)
    r=(cells//8).astype(np.float64);c=(cells%8).astype(np.float64)
    rbar=np.bincount(rows,weights=r,minlength=n_images)/np.maximum(cnt,1)
    cbar=np.bincount(rows,weights=c,minlength=n_images)/np.maximum(cnt,1)
    np.add.at(sr,rows,Z*(r-rbar[rows])[:,None]);np.add.at(sc,rows,Z*(c-cbar[rows])[:,None])
    mean=np.full((n_images,Rk),np.nan);var=mean.copy();covr=mean.copy();covc=mean.copy()
    mean[good]=s1[good]/cnt[good,None]
    var[good]=np.maximum(s2[good]/cnt[good,None]-mean[good]**2,0)
    covr[good]=sr[good]/cnt[good,None];covc[good]=sc[good]/cnt[good,None]
    amax=np.full((n_images,Rk),255,np.uint8);amin=amax.copy()
    order=np.argsort(rows,kind='stable');starts=np.searchsorted(rows[order],np.arange(n_images))
    ends=np.searchsorted(rows[order],np.arange(n_images),side='right')
    for i in np.flatnonzero(good):
        sl=order[starts[i]:ends[i]]
        amax[i]=cells[sl][np.argmax(Z[sl],0)];amin[i]=cells[sl][np.argmin(Z[sl],0)]
    return mean,var,covr,covc,amax,amin

def battery():
    Z=np.array([[1.,-2.],[3.,0.],[5.,4.]]);rows=np.array([0,0,2]);cells=np.array([0,9,63])
    mean,var,covr,covc,amax,amin=image_descriptors(Z,rows,cells,3)
    assert np.allclose(mean[0],[2,-1]) and np.allclose(var[0],[1,1]) and np.isnan(mean[1]).all()
    assert np.allclose(mean[2],[5,4]) and np.allclose(var[2],0)
    # image 0: cells 0 (r0,c0) and 9 (r1,c1); score rises with row and column -> positive covariance.
    assert np.allclose(covr[0],[.5,.5]) and np.allclose(covc[0],[.5,.5]) and np.allclose(covr[2],0)
    assert amax[0].tolist()==[9,9] and amin[0].tolist()==[0,0] and amax[1].tolist()==[255,255]
    best=update([],np.array([.1,.9,.5]),np.array([64*3,64*3+1,64*5]),'positive')
    assert best==[(0.9,193),(0.5,320)]
    best=update(best,np.array([.7]),np.array([64*7]),'negative')
    assert best==[(0.9,193),(0.5,320),(-0.7,448)]
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=6,script_sha256=M.sha(__file__)))
    print('token score battery PASS 6',flush=True)

def prepare(fit):
    assert json.loads((OUT/'battery.json').read_text())['script_sha256']==M.sha(__file__)
    fit=Path(fit).resolve()
    assert json.loads((fit.parent/'complete.json').read_text())['complete']
    with np.load(fit) as z:V=z['atom_loadings'][:,:R_AXES].astype(np.float32)
    assert V.shape==(B.M,R_AXES)
    with np.load(G.AXES/'full_moments.npz') as z:mu=z['atom_mean'].astype(np.float32)
    np.save(OUT/'axes_f32.npy',V);np.save(OUT/'offset_f32.npy',mu@V)
    original=np.load(GEO/'original_row.npy',mmap_mode='r');assert len(original)==N_COMPACT
    ct=dict(script_sha256=M.sha(__file__),fit=str(fit),fit_sha256=M.sha(fit),axes=R_AXES,
        axes_sha256=M.sha(OUT/'axes_f32.npy'),offset_sha256=M.sha(OUT/'offset_f32.npy'),
        flat_sha256=M.sha(F.OUT/'complete.json'),mask_sha256=M.sha(M.OUT/'primary_bits.npy'),
        original_row_sha256=M.sha(GEO/'original_row.npy'),workers=WORKERS,pool=POOL,
        scope='descriptors of fitted exact token axes and pole candidates; no metric, no axis count')
    cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    STORE.mkdir(parents=True,exist_ok=True)
    for name,dt in (('mean',np.float16),('var',np.float16),('cov_row',np.float16),('cov_col',np.float16),('argmax_cell',np.uint8),('argmin_cell',np.uint8)):
        p=STORE/f'{name}.npy'
        if p.exists():assert np.load(p,mmap_mode='r').shape==(N_COMPACT,R_AXES)
        else:np.lib.format.open_memmap(p,mode='w+',dtype=dt,shape=(N_COMPACT,R_AXES))
    (OUT/'parts').mkdir(exist_ok=True);(OUT/'poles').mkdir(exist_ok=True)
    print('token scores prepared',R_AXES,flush=True)

def worker(worker_id):
    ct=json.loads((OUT/'contract.json').read_text());assert ct['script_sha256']==M.sha(__file__)
    V=np.load(OUT/'axes_f32.npy');offset=np.load(OUT/'offset_f32.npy')
    layout,ptr,ix,val,norms,bits,_=G.open_archive()
    original=np.load(GEO/'original_row.npy',mmap_mode='r')
    retained=np.load(M.OUT/'retained_regions.npy',mmap_mode='r')
    arrays={name:np.load(STORE/f'{name}.npy',mmap_mode='r+') for name in ('mean','var','cov_row','cov_col','argmax_cell','argmin_cell')}
    best={}
    parts=layout['parts']
    for j in split(len(parts),worker_id):
        part=parts[j];rp=OUT/'parts'/f"{part['stem']}.json"
        a=int(np.searchsorted(original,part['row_start']));b=int(np.searchsorted(original,part['row_end']))
        pole_path=OUT/'poles'/f"{part['stem']}.json"
        if rp.exists() and pole_path.exists():
            rec=json.loads(rp.read_text());assert rec['start']==a and rec['end']==b
            assert rec['output_sha256']==B.sha_bytes(*[arrays[n][a:b] for n in sorted(arrays)])
            for x in json.loads(pole_path.read_text())['groups']:
                key=(x[0],int(x[1]),x[2]);best[key]=update(best.get(key,[]),np.array([v for v,_ in x[3]]),np.array([t for _,t in x[3]]),'positive')
            continue
        tl,th=part['token_start'],part['token_end'];lo,hi=part['nnz_start'],part['nnz_end']
        p=np.asarray(ptr[tl:th+1],np.int64)-lo
        ai=np.asarray(ix[lo:hi],np.int32);v=np.asarray(val[lo:hi]).view(np.float16).astype(np.float32)
        X=sparse.csr_matrix((v,ai,p),shape=(th-tl,B.M))
        keep=R.unpack(bits[part['row_start']:part['row_end']]).reshape(-1)
        local=np.flatnonzero(keep);X=X[keep]
        nr=np.asarray(norms[tl:th][keep],np.float32);good=nr>0
        local=local[good];X=X[good];nr=nr[good]
        X.data/=np.repeat(nr,np.diff(X.indptr))
        Z=np.asarray(X@V,np.float32)-offset
        tokens=tl+local;rows_orig=tokens//64;cells=(tokens%64).astype(np.int64)
        eligible=np.asarray(retained[rows_orig],np.int64)>=8
        # descriptors on eligible (compact) images only
        rows_c=np.searchsorted(original,rows_orig[eligible]);assert np.all(np.asarray(original[rows_c])==rows_orig[eligible])
        n_img=b-a
        mean,var,covr,covc,amax,amin=image_descriptors(Z[eligible].astype(np.float64),rows_c-a,cells[eligible],n_img)
        arrays['mean'][a:b]=mean.astype(np.float16);arrays['var'][a:b]=var.astype(np.float16)
        arrays['cov_row'][a:b]=covr.astype(np.float16);arrays['cov_col'][a:b]=covc.astype(np.float16)
        arrays['argmax_cell'][a:b]=amax;arrays['argmin_cell'][a:b]=amin
        for arr in arrays.values():F.flush_slice(arr,a*R_AXES,b*R_AXES)
        # pole candidates on eligible tokens only (the renderer resolves compact manifest rows)
        src=source(part['stem']);Ze=Z[eligible];te=tokens[eligible];groups=[]
        for axis in range(R_AXES):
            for side in ('positive','negative'):
                key=(src,axis,side);best[key]=update(best.get(key,[]),Ze[:,axis],te,side)
                cand=update([],Ze[:,axis],te,side);groups.append([src,axis,side,cand])
        M.save(pole_path,dict(stem=part['stem'],groups=groups))
        M.save(rp,dict(start=a,end=b,worker=worker_id,tokens=int(len(tokens)),eligible_tokens=int(eligible.sum()),
            output_sha256=B.sha_bytes(*[arrays[n][a:b] for n in sorted(arrays)])))
        if j%50==0:print('token scores worker',worker_id,'shard',j,'/',len(parts),flush=True)
    M.save(OUT/f'worker_{worker_id}_poles.json',dict(complete=True,groups=[[s,a_,p_,v] for (s,a_,p_),v in best.items()]))
    print('token scores worker',worker_id,'complete',flush=True)

def finalize():
    ct=json.loads((OUT/'contract.json').read_text())
    layout=json.loads((F.OUT/'layout.json').read_text())
    assert all((OUT/'parts'/f"{p['stem']}.json").exists() for p in layout['parts'])
    best={}
    for w in range(WORKERS):
        for x in json.loads((OUT/f'worker_{w}_poles.json').read_text())['groups']:
            key=(x[0],int(x[1]),x[2]);best[key]=update(best.get(key,[]),np.array([v for v,_ in x[3]]),np.array([t for _,t in x[3]]),'positive')
    records=[]
    for (src,axis,side),candidates in sorted(best.items()):
        seen=set();chosen=[]
        for score,token in candidates:
            row=token//64;cell=token%64
            if row in seen:continue
            seen.add(row)
            chosen.append(dict(source=src,axis=axis,side=side,original_global_index=row,cell=cell,
                row=cell//8,column=cell%8,token_axis_score=score if side=='positive' else -score))
            if len(chosen)==8:break
        records.extend(chosen)
    fit=Path(ct['fit'])
    target=G.AXES/(f'pole_candidates_{fit.parent.name}.json' if R_AXES==256 else f'pole_candidates_{fit.parent.name}_r{R_AXES}.json')
    M.save(target,dict(complete=True,fit=str(fit),fit_sha256=ct['fit_sha256'],axes_search_rung=R_AXES,records=records,
        note='Exact sparse token pole photo candidates on the exact spectrum; eligible images only; no axis count or names accepted'))
    tokens=sum(json.loads((OUT/'parts'/f"{p['stem']}.json").read_text())['tokens'] for p in layout['parts'])
    M.save(OUT/'complete.json',dict(complete=True,tokens=tokens,axes=R_AXES,rows=N_COMPACT,
        contract_sha256=M.sha(OUT/'contract.json'),pole_candidates=str(target),pole_sha256=M.sha(target),
        products={p.name:M.sha(p) for p in sorted(STORE.glob('*.npy'))},
        note='Descriptors of fitted exact token axes; not a metric'))
    print('token scores complete',tokens,len(records),'pole records',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','prepare','worker','finalize'])
    ap.add_argument('--fit');ap.add_argument('--worker',type=int,default=0)
    a=ap.parse_args()
    if a.mode=='battery':battery()
    elif a.mode=='prepare':prepare(a.fit)
    elif a.mode=='worker':worker(a.worker)
    else:finalize()
