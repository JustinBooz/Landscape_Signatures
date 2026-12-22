#!/usr/bin/env python3
"""Exact full atom-space Gram matrices from one streaming pass (sufficient statistics).

For every retained nonzero region token (frozen exterior mask v1), x is its
L2-normalized sparse 32,768-atom code. This pass accumulates G = sum x x^T in
float64, separately for every (capture-source cohort, 5-km spatial fold), and
the per-group atom sums and token counts. Fold totals, cohort sums and the
grand total follow by addition. Every downstream axis quantity (exact spectrum,
held-out variance curve, split-half stability, per-source transfer) is then
in-memory algebra on these matrices. No axis count, name or dimensionality is
chosen here; the token representation and cell addresses are untouched.

Modes: battery | prepare | pilot --gpu N | worker --gpu N | finalize
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import direct_atom_flat_codes as F
from explanatory_axes.core import block_split

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
STORE=Path('/media/jubooz/DISK_3/v2_sparse_atom_gram_20260925')
AXES=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_axes_20260925'
META=ROOT/'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata'
SPEC=ROOT/'v2/sparse_atom_axes_20260925.md'
D=B.M
FOLDS=4
GPU_FOLDS={0:(0,2),1:(1,3)}      # nvidia-smi (PCI) index -> folds owned
GPU_NAME={0:'5090',1:'4090'}
PAIR_BUDGET=40_000_000            # atom pairs per GPU batch (square enumeration)
PILOT_PARTS=10

def source(stem):return re.sub(r'-\d{6}$','',stem.split('__')[-1])

def cohorts(layout):
    """Contiguous part ranges per capture-source cohort, in archive order."""
    out=[];prev=None
    for j,p in enumerate(layout['parts']):
        s=source(p['stem'])
        if s!=prev:out.append([s,j,j+1]);prev=s
        else:out[-1][2]=j+1
    names=[c[0] for c in out]
    assert len(names)==len(set(names)),'cohorts must be contiguous'
    return out

@njit(cache=True)
def select_fold(ptr,idx,val,norms,bits,fold,want):
    """CSR of the tokens in one spatial fold that are mask-retained and nonzero.

    ptr is the shard-local pointer; values are already float32 code weights.
    Every kept token is divided by its exact L2 norm (cosine-space token).
    """
    T=len(norms);ntok=0;nnz=0
    for t in range(T):
        row=t//64
        if fold[row]!=want:continue
        if ((bits[row]>>np.uint64(t%64))&np.uint64(1))==0:continue
        if norms[t]<=0:continue
        ntok+=1;nnz+=ptr[t+1]-ptr[t]
    optr=np.empty(ntok+1,np.int64);oidx=np.empty(nnz,np.int32);oval=np.empty(nnz,np.float64)
    optr[0]=0;k=0;p=0
    for t in range(T):
        row=t//64
        if fold[row]!=want:continue
        if ((bits[row]>>np.uint64(t%64))&np.uint64(1))==0:continue
        nr=norms[t]
        if nr<=0:continue
        for j in range(ptr[t],ptr[t+1]):
            oidx[p]=idx[j];oval[p]=float(val[j])/float(nr);p+=1
        k+=1;optr[k]=p
    return optr,oidx,oval

@njit(cache=True)
def duplicate_atoms(ptr,idx):
    """Count tokens whose code lists an atom twice (would break the pair rule)."""
    bad=0
    for t in range(len(ptr)-1):
        a=ptr[t];b=ptr[t+1];dup=False
        for i in range(a,b):
            for j in range(i+1,b):
                if idx[i]==idx[j]:dup=True
        if dup:bad+=1
    return bad

def batches(optr,budget):
    """Token ranges whose square pair count stays under the budget."""
    n=np.diff(optr).astype(np.int64);sq=np.cumsum(n*n)
    a=0;out=[]
    while a<len(n):
        b=int(np.searchsorted(sq,(sq[a-1] if a else 0)+budget,side='right'))
        b=max(b,a+1);out.append((a,min(b,len(n))));a=min(b,len(n))
    return out

def accumulate(acc,sums,count,optr,oidx,oval,dim,method='index_add',budget=PAIR_BUDGET):
    """Scatter every within-token atom pair (i<=j in entry order) into acc.

    acc is a flat (dim*dim,) float64 tensor; the result is the upper form R:
    G = R + R^T - diag(R). sums/count collect the atom first moments.
    """
    import torch
    dev=acc.device
    for a,b in batches(optr,budget):
        lo=int(optr[a]);hi=int(optr[b])
        p=torch.from_numpy((optr[a:b+1]-lo).astype(np.int32)).to(dev)
        ai=torch.from_numpy(oidx[lo:hi]).to(dev)
        av=torch.from_numpy(oval[lo:hi]).to(dev,torch.float64)
        sums.index_add_(0,ai.to(torch.int64),av);count+=b-a
        n=p[1:]-p[:-1];start=p[:-1]
        cnt=n*n
        off=torch.cumsum(cnt,0,dtype=torch.int64)-cnt
        total=int(off[-1]+cnt[-1])
        tok=torch.repeat_interleave(torch.arange(b-a,device=dev,dtype=torch.int32),cnt.to(torch.int64))
        r=(torch.arange(total,device=dev,dtype=torch.int64)-off[tok]).to(torch.int32)
        nt=n[tok];i=torch.div(r,nt,rounding_mode='floor');j=r-i*nt
        keep=i<=j
        ii=(start[tok]+i)[keep].to(torch.int64);jj=(start[tok]+j)[keep].to(torch.int64)
        del tok,r,nt,i,j,keep
        w=av[ii]*av[jj]
        flat=ai[ii].to(torch.int64)*dim+ai[jj].to(torch.int64)
        if method=='index_add':acc.index_add_(0,flat,w)
        else:acc.index_put_((flat,),w,accumulate=True)

def symmetrize(R):
    """Upper-form accumulator to the full symmetric Gram, in place."""
    d=np.diag(R).copy()
    R+=R.T
    R[np.diag_indices_from(R)]-=d
    return R

def read_part(part,ptr,ix,val,norms,bits,fold):
    tl,th=part['token_start'],part['token_end'];lo,hi=part['nnz_start'],part['nnz_end']
    p=np.asarray(ptr[tl:th+1],np.int64)-lo
    a=np.asarray(ix[lo:hi],np.uint16)
    v=np.asarray(val[lo:hi]).view(np.float16).astype(np.float32)
    n=np.asarray(norms[tl:th],np.float32)
    b=np.asarray(bits[part['row_start']:part['row_end']],np.uint64)
    f=np.asarray(fold[part['row_start']:part['row_end']],np.int8)
    return p,a,v,n,b,f

def open_archive():
    layout=json.loads((F.OUT/'layout.json').read_text())
    ptr=np.load(F.OUT/'indptr.npy',mmap_mode='r')
    ix=np.memmap(F.OUT/'indices_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    val=np.memmap(F.OUT/'values_uint16.mmap',dtype=np.uint16,mode='r',shape=(layout['nnz'],))
    norms=np.load(F.OUT/'token_l2.npy',mmap_mode='r')
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    fold=np.load(OUT/'row_fold.npy',mmap_mode='r')
    return layout,ptr,ix,val,norms,bits,fold

def gpu_device(card):
    import torch
    assert os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID','set CUDA_DEVICE_ORDER=PCI_BUS_ID'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(card),'CUDA_VISIBLE_DEVICES must select the one card'
    assert torch.cuda.device_count()==1
    name=torch.cuda.get_device_name(0)
    assert GPU_NAME[card] in name,(card,name)
    return torch.device('cuda:0'),name

def battery():
    import torch
    rng=np.random.default_rng(0)
    dim=7;T=40
    dense=np.zeros((T,dim));ptr=[0];idx=[];val=[]
    for t in range(T):
        k=int(rng.integers(1,5));atoms=np.sort(rng.choice(dim,k,replace=False))
        w=rng.random(k).astype(np.float32)+.1
        dense[t,atoms]=w;idx+=atoms.tolist();val+=w.tolist();ptr.append(len(idx))
    ptr=np.array(ptr,np.int64);idx=np.array(idx,np.uint16);val=np.array(val,np.float32)
    norms=np.sqrt((dense**2).sum(1)).astype(np.float32);norms[3]=0;dense[3]=0
    bits=np.zeros(1,np.uint64)
    keep=np.ones(T,bool);keep[5]=False;keep[9]=False
    for t in range(T):
        if keep[t]:bits[0]|=np.uint64(1)<<np.uint64(t)
    fold=np.array([2],np.int8)
    optr,oidx,oval=select_fold(ptr,idx,val,norms,bits,fold,2)
    kept=keep&(norms>0)
    assert len(optr)-1==int(kept.sum()) and len(oidx)==int(np.diff(ptr)[kept].sum())
    assert select_fold(ptr,idx,val,norms,bits,fold,1)[0].tolist()==[0]
    X=dense[kept]/norms[kept][:,None]
    for method in ('index_add','index_put'):
        acc=torch.zeros(dim*dim,dtype=torch.float64);sums=torch.zeros(dim,dtype=torch.float64)
        accumulate(acc,sums,0,optr,oidx,oval,dim,method,budget=13)
        G=symmetrize(acc.numpy().reshape(dim,dim).copy())
        assert np.allclose(G,X.T@X,atol=1e-12),method
        assert np.allclose(sums.numpy(),X.sum(0),atol=1e-12)
    assert duplicate_atoms(ptr,idx)==0
    assert duplicate_atoms(np.array([0,2],np.int64),np.array([4,4],np.uint16))==1
    assert batches(np.array([0,3,7,8],np.int64),13)==[(0,1),(1,2),(2,3)]
    assert batches(np.array([0,3,7,8],np.int64),100)==[(0,3)]
    assert cohorts(dict(parts=[dict(stem='a__x-000001'),dict(stem='b__x-000002'),
        dict(stem='a__y-000003')]))==[['x',0,2],['y',2,3]]
    xy=np.array([[2600000.,1200000.],[2600001.,1200001.],[2700000.,1100000.]])
    f=block_split(xy);assert f[0]==f[1] and f.dtype==np.int8
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=9,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC]}))
    print('sparse atom full-gram battery PASS 9',flush=True)

def prepare():
    import pyarrow.parquet as pq
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['inputs']=={str(p):M.sha(p) for p in [Path(__file__),SPEC]}
    files=sorted(META.glob('*.parquet'))
    xy=[];gi=[]
    for f in files:
        t=pq.read_table(f,columns=['global_index','lv95_easting','lv95_northing'])
        gi.append(t['global_index'].to_numpy());xy.append(np.stack([t['lv95_easting'].to_numpy(),t['lv95_northing'].to_numpy()],1))
    gi=np.concatenate(gi);xy=np.concatenate(xy)
    assert np.array_equal(gi,np.arange(B.N)) and np.isfinite(xy).all()
    fold=block_split(xy)
    assert fold.shape==(B.N,) and fold.min()>=0 and fold.max()<FOLDS
    np.save(OUT/'row_fold.npy',fold)
    layout=json.loads((F.OUT/'layout.json').read_text())
    retained=np.load(M.OUT/'retained_regions.npy',mmap_mode='r')
    table={}
    for name,a,b in cohorts(layout):
        lo=layout['parts'][a]['row_start'];hi=layout['parts'][b-1]['row_end']
        fr=np.asarray(fold[lo:hi]);rc=np.asarray(retained[lo:hi],np.int64)
        table[name]=dict(parts=[a,b],rows=int(hi-lo),
            rows_per_fold=[int((fr==f).sum()) for f in range(FOLDS)],
            retained_cells_per_fold=[int(rc[fr==f].sum()) for f in range(FOLDS)])
    M.save(OUT/'prepare.json',dict(complete=True,rows=B.N,folds=FOLDS,
        block_m=5000.,split_seed=20260923,fold_sha256=M.sha(OUT/'row_fold.npy'),
        rows_per_fold=[int((fold==f).sum()) for f in range(FOLDS)],
        metadata_files=len(files),cohorts=table,
        note='5-km block hash folds of graph_pipeline/explanatory_axes/core.block_split; original-row order'))
    print('sparse atom full-gram prepare complete',[int((fold==f).sum()) for f in range(FOLDS)],flush=True)

def run_parts(dev,folds,part_ids,layout,arrays,method,progress=None,budget=PAIR_BUDGET,check_dup=False):
    """Accumulate the given parts for the given folds on dev; returns tensors + stats.

    check_dup scans every token for a repeated atom (O(nnz^2) per token): pilot only.
    """
    import torch
    ptr,ix,val,norms,bits,fold=arrays
    acc={f:torch.zeros(D*D,dtype=torch.float64,device=dev) for f in folds}
    sums={f:torch.zeros(D,dtype=torch.float64,device=dev) for f in folds}
    count={f:0 for f in folds};dup=0
    t0=time.time()
    for no,j in enumerate(part_ids,1):
        p,a,v,n,b,fr=read_part(layout['parts'][j],ptr,ix,val,norms,bits,fold)
        for f in folds:
            optr,oidx,oval=select_fold(p,a,v,n,b,fr,f)
            if len(optr)==1:continue
            if check_dup:dup+=duplicate_atoms(optr,oidx)
            accumulate(acc[f],sums[f],0,optr,oidx,oval,D,method,budget)
            count[f]+=len(optr)-1
        if progress and (no%25==0 or no==len(part_ids)):
            torch.cuda.synchronize()
            progress(no,j,count,time.time()-t0)
    torch.cuda.synchronize()
    assert dup==0,'duplicate atom within a token'
    return acc,sums,count,time.time()-t0

def pilot(gpu):
    import torch
    from scipy import sparse as sp
    import sparse_atom_full_spectrum as S
    dev,name=gpu_device(gpu)
    assert json.loads((OUT/'prepare.json').read_text())['complete']
    layout,ptr,ix,val,norms,bits,fold=open_archive()
    arrays=(ptr,ix,val,norms,bits,fold)
    parts=list(range(PILOT_PARTS))
    pdir=OUT/'pilot';pdir.mkdir(exist_ok=True)
    report=dict(gpu=name,parts=parts)
    # 1. dense known answer on the first 1,000 kept tokens (all folds), before the big allocations.
    chunks=[];have=0
    for j in parts:
        p,a,v,n,b,fr=read_part(layout['parts'][j],ptr,ix,val,norms,bits,fold)
        o,i_,w_=select_fold(p,a,v,n,b,np.zeros_like(fr),0)
        chunks.append((o,i_,w_));have+=len(o)-1
        if have>=1000:break
    optr=np.concatenate([np.array([0],np.int64)]+[c[0][1:]+sum(len(x[1]) for x in chunks[:k]) for k,c in enumerate(chunks)])
    oidx=np.concatenate([c[1] for c in chunks]);oval=np.concatenate([c[2] for c in chunks])
    optr=optr[:1001];oidx=oidx[:optr[-1]];oval=oval[:optr[-1]]
    assert len(optr)==1001
    atoms=np.unique(oidx)
    Xa=sp.csr_matrix((oval.astype(np.float64),oidx,optr),shape=(1000,D))[:,atoms].toarray()
    assert duplicate_atoms(optr,oidx)==0
    acc=torch.zeros(D*D,dtype=torch.float64,device=dev);sums=torch.zeros(D,dtype=torch.float64,device=dev)
    accumulate(acc,sums,0,optr,oidx,oval,D,'index_add')
    R=acc.cpu().numpy().reshape(D,D)
    G=symmetrize(R[np.ix_(atoms,atoms)].copy())
    ref=Xa.T@Xa
    err=float(np.abs(G-ref).max()/np.abs(ref).max())
    assert err<1e-12,err
    report['dense_1000_token_max_rel_error']=err
    del acc,sums,R;torch.cuda.empty_cache()
    # 2. timing of the two scatter methods on the same 3 parts, folds of this card.
    folds=GPU_FOLDS[gpu];timing={}
    for method in ('index_add','index_put'):
        acc,sums,count,dt=run_parts(dev,folds,parts[:3],layout,arrays,method,check_dup=True)
        pairs=0
        for j in parts[:3]:
            p_,a_,v_,n_,b_,f_=read_part(layout['parts'][j],ptr,ix,val,norms,bits,fold)
            for f in folds:
                o=select_fold(p_,a_,v_,n_,b_,f_,f)[0];nn=np.diff(o).astype(np.int64)
                pairs+=int((nn*(nn+1)//2).sum())
        timing[method]=dict(seconds=dt,tokens=sum(count.values()),pairs=pairs,pairs_per_second=pairs/dt)
        del acc,sums;torch.cuda.empty_cache()
    report['timing']=timing
    method=max(timing,key=lambda k:timing[k]['pairs_per_second'])
    report['chosen_method']=method
    print('pilot timing',json.dumps(timing),'chosen',method,flush=True)
    # 3. full four-fold pilot Gram on the pilot parts against certified per-shard moments and the ladder.
    total=np.zeros((D,D),np.float64);sumv=np.zeros(D);ntok=0;wall=0.
    for folds_ in ((0,2),(1,3)):
        acc,sums,count,dt=run_parts(dev,folds_,parts,layout,arrays,method)
        wall+=dt
        for f in folds_:
            total+=acc[f].cpu().numpy().reshape(D,D);sumv+=sums[f].cpu().numpy();ntok+=count[f]
        del acc,sums;torch.cuda.empty_cache()
    symmetrize(total)
    squares=np.zeros(D);su=np.zeros(D);nonzero=0
    for j in parts:
        with np.load(AXES/'moments_parts'/f"{layout['parts'][j]['stem']}.npz") as z:
            squares+=z['squares'];su+=z['sum'];nonzero+=int(z['nonzero'])
    assert nonzero==ntok,(nonzero,ntok)
    diag_err=float(np.max(np.abs(np.diag(total)-squares)/np.maximum(squares,1e-300)))
    sum_err=float(np.max(np.abs(sumv-su)/np.maximum(np.abs(su),1e-300)))
    Q0=np.load(AXES/'full_q_k64_iter0.npy').astype(np.float32)
    ref=np.zeros((D,Q0.shape[1]))
    for j in parts:
        y,_,_=S.shard_product(layout['parts'][j],ptr,ix,val,norms,bits,Q0);ref+=y
    got=total@Q0.astype(np.float64)
    q_err=float(np.linalg.norm(got-ref)/np.linalg.norm(ref))
    print('pilot checks diag',diag_err,'mean',sum_err,'GQ0',q_err,'trace/n',float(np.trace(total)/ntok),'seconds',wall,flush=True)
    # The certified per-atom second moments were summed from float32 products (x*x in float32,
    # sparse_atom_full_moments.moments); this Gram multiplies in float64, so agreement is bounded
    # by float32 product rounding (~6e-8), not 1e-9. Atom sums agree exactly.
    assert diag_err<1e-7 and sum_err<1e-9 and q_err<1e-5,(diag_err,sum_err,q_err)
    report.update(tokens=ntok,pilot_gram_seconds=wall,
        diag_vs_certified_squares_max_rel=diag_err,atom_sum_max_rel=sum_err,
        gq0_vs_ladder_shard_product_rel=q_err,trace_over_n=float(np.trace(total)/ntok),
        projected_full_pass_seconds=wall*848227049/ntok)
    np.save(pdir/'pilot_gram_f64.npy',total)
    M.save(pdir/'pilot.json',dict(complete=True,**report,script_sha256=M.sha(__file__)))
    print('sparse atom full-gram pilot complete',json.dumps({k:v for k,v in report.items() if k!='parts'}),flush=True)

def worker(gpu,method=None,card=None):
    """gpu selects the fold pair (GPU_FOLDS); card is the physical card (defaults to gpu)."""
    import torch
    card=gpu if card is None else card
    dev,name=gpu_device(card)
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['inputs']=={str(p):M.sha(p) for p in [Path(__file__),SPEC]}
    pil=json.loads((OUT/'pilot/pilot.json').read_text());assert pil['complete']
    method=method or pil['chosen_method']
    prep=json.loads((OUT/'prepare.json').read_text())
    layout,ptr,ix,val,norms,bits,fold=open_archive()
    folds=GPU_FOLDS[gpu]
    ct=dict(script_sha256=M.sha(__file__),flat_sha256=M.sha(F.OUT/'complete.json'),
        mask_sha256=M.sha(M.OUT/'primary_bits.npy'),fold_sha256=prep['fold_sha256'],
        gpu=gpu,card=card,device=name,folds=list(folds),method=method,pair_budget=PAIR_BUDGET,
        scope='exact float64 atom Gram per cohort x fold; upper form R, G=R+R^T-diag(R)')
    STORE.mkdir(parents=True,exist_ok=True)
    cp=OUT/f'contract_gpu{gpu}.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    arrays=(ptr,ix,val,norms,bits,fold)
    host={f:np.empty(D*D,np.float64) for f in folds};writer=None
    def flush(name_,acc,sums,count,parts_,seconds):
        nonlocal writer
        if writer:writer.join()
        for f in folds:
            torch.from_numpy(host[f]).copy_(acc[f]);
        meta={f:dict(atom_sum=sums[f].cpu().numpy().tolist(),tokens=int(count[f])) for f in folds}
        def write():
            for f in folds:
                path=STORE/f'raw_{name_}_fold{f}.npy'
                tmp=path.with_name(path.name+'.tmp.npy')
                np.save(tmp,host[f].reshape(D,D));os.replace(tmp,path)
                np.savez(STORE/f'raw_{name_}_fold{f}_moments.npz',atom_sum=np.array(meta[f]['atom_sum']),tokens=meta[f]['tokens'])
                M.save(OUT/f'raw_{name_}_fold{f}.json',dict(complete=True,cohort=name_,fold=f,
                    parts=parts_,tokens=meta[f]['tokens'],gpu=gpu,seconds=seconds,
                    array_sha256=M.sha(path),moments_sha256=M.sha(STORE/f'raw_{name_}_fold{f}_moments.npz')))
        writer=threading.Thread(target=write);writer.start()
    for name_,a,b in cohorts(layout):
        done=all((OUT/f'raw_{name_}_fold{f}.json').exists() and (STORE/f'raw_{name_}_fold{f}.npy').exists() for f in folds)
        if done:
            print('gram cohort checkpoint verified',name_,folds,flush=True);continue
        def progress(no,j,count,dt):
            M.save(OUT/f'progress_gpu{gpu}.json',dict(cohort=name_,parts_done=no,parts=b-a,tokens={str(f):count[f] for f in folds},seconds=dt))
            print('gram',name_,folds,no,'/',b-a,'tokens',sum(count.values()),f'{dt:.0f}s',flush=True)
        acc,sums,count,dt=run_parts(dev,folds,range(a,b),layout,arrays,method,progress)
        flush(name_,acc,sums,count,[a,b],dt)
        del acc,sums;torch.cuda.empty_cache()
    if writer:writer.join()
    M.save(OUT/f'worker_gpu{gpu}_complete.json',dict(complete=True,folds=list(folds),contract_sha256=M.sha(cp)))
    print('gram worker complete',gpu,folds,flush=True)

def finalize():
    layout=json.loads((F.OUT/'layout.json').read_text())
    names=[c[0] for c in cohorts(layout)]
    for name_ in names:
        for f in range(FOLDS):
            r=json.loads((OUT/f'raw_{name_}_fold{f}.json').read_text());assert r['complete']
    fold_total={f:np.zeros((D,D),np.float64) for f in range(FOLDS)}
    fold_sum={f:np.zeros(D) for f in range(FOLDS)};fold_n={f:0 for f in range(FOLDS)}
    cohort_n={};cohort_sum={}
    for name_ in names:
        csum=np.zeros((D,D),np.float64);cs=np.zeros(D);cn=0
        for f in range(FOLDS):
            R=np.load(STORE/f'raw_{name_}_fold{f}.npy')
            with np.load(STORE/f'raw_{name_}_fold{f}_moments.npz') as z:s=z['atom_sum'];n=int(z['tokens'])
            fold_total[f]+=R;fold_sum[f]+=s;fold_n[f]+=n
            csum+=R;cs+=s;cn+=n
            symmetrize(R)
            tmp=STORE/f'gram_{name_}_fold{f}_f32.tmp.npy';np.save(tmp,R.astype(np.float32));os.replace(tmp,STORE/f'gram_{name_}_fold{f}_f32.npy')
            del R
        symmetrize(csum)
        tmp=STORE/f'gram_{name_}_f32.tmp.npy';np.save(tmp,csum.astype(np.float32));os.replace(tmp,STORE/f'gram_{name_}_f32.npy')
        cohort_n[name_]=cn;cohort_sum[name_]=cs
        for f in range(FOLDS):(STORE/f'raw_{name_}_fold{f}.npy').unlink()
        print('gram finalize cohort',name_,cn,flush=True)
    total=np.zeros((D,D),np.float64);tsum=np.zeros(D);tn=0
    for f in range(FOLDS):
        total+=fold_total[f];tsum+=fold_sum[f];tn+=fold_n[f]
        symmetrize(fold_total[f])
        tmp=STORE/f'gram_fold{f}_f64.tmp.npy';np.save(tmp,fold_total[f]);os.replace(tmp,STORE/f'gram_fold{f}_f64.npy')
        fold_total[f]=None
    symmetrize(total)
    mom=json.loads((AXES/'moments_complete.json').read_text())
    assert tn==mom['nonzero_tokens']==848227049,tn
    with np.load(AXES/'full_moments.npz') as z:mu=z['atom_mean'];sq=z['atom_second_moment']
    diag_err=float(np.max(np.abs(np.diag(total)/tn-sq)/np.maximum(sq,1e-300)))
    mean_err=float(np.max(np.abs(tsum/tn-mu)/np.maximum(np.abs(mu),1e-300)))
    Q0=np.load(AXES/'full_q_k64_iter0.npy').astype(np.float64)
    ref=np.load(AXES/'full_k64_iter0/accum.npy')
    q_err=float(np.linalg.norm(total@Q0-ref)/np.linalg.norm(ref))
    trace=float(np.trace(total)/tn)
    assert diag_err<1e-7 and mean_err<1e-9 and q_err<1e-5 and abs(trace-1)<1e-7,(diag_err,mean_err,q_err,trace)  # certified squares are float32-product sums
    tmp=STORE/'gram_total_f64.tmp.npy';np.save(tmp,total);os.replace(tmp,STORE/'gram_total_f64.npy')
    np.savez(STORE/'moments.npz',atom_sum_total=tsum,tokens_total=tn,
        atom_sum_fold=np.stack([fold_sum[f] for f in range(FOLDS)]),tokens_fold=np.array([fold_n[f] for f in range(FOLDS)]),
        cohort_names=np.array(names),atom_sum_cohort=np.stack([cohort_sum[c] for c in names]),tokens_cohort=np.array([cohort_n[c] for c in names]))
    products={p.name:M.sha(p) for p in sorted(STORE.glob('gram_*.npy'))}
    M.save(OUT/'complete.json',dict(complete=True,tokens=tn,folds=FOLDS,cohorts=names,
        tokens_per_fold=[fold_n[f] for f in range(FOLDS)],tokens_per_cohort=cohort_n,
        diag_vs_certified_second_moment_max_rel=diag_err,mean_vs_certified_max_rel=mean_err,
        precision_note='certified second moments are float32-product sums; this Gram is float64 throughout',
        gq0_vs_ladder_accum_rel=q_err,trace_over_n=trace,
        moments_sha256=M.sha(STORE/'moments.npz'),products=products,
        contracts={f'gpu{g}':M.sha(OUT/f'contract_gpu{g}.json') for g in GPU_FOLDS},
        script_sha256=M.sha(__file__),
        note='Exact float64 atom-space Gram matrices; no axis count, names or dimensionality chosen'))
    print('sparse atom full-gram complete',tn,'diag',diag_err,'GQ0',q_err,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','prepare','pilot','worker','finalize'])
    ap.add_argument('--gpu',type=int,default=1);ap.add_argument('--method',default=None);ap.add_argument('--card',type=int,default=None)
    a=ap.parse_args()
    if a.mode=='battery':battery()
    elif a.mode=='prepare':prepare()
    elif a.mode=='pilot':pilot(a.gpu)
    elif a.mode=='worker':worker(a.gpu,a.method,a.card)
    else:finalize()
