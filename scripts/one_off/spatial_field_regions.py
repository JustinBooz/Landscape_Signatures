#!/usr/bin/env python3
"""Regionalization from the spatial fields (v2/spatial_field_regionalization_prereg_20260926.md).

fields : bin every eligible image's exact direction scores (support-normalized image means on the
         R stored directions) to a 1-km LV95 lattice and store the binned counts and sums (corpus,
         per capture source, 20 spatial block-bootstrap replicates, two split halves by 5-km block
         parity) as float32 memmaps off root; smoothing happens per bandwidth in `regions`.
regions: per bandwidth, Gaussian fields with effective support n_h from the stored sums; one Ward
         hierarchy under 8-neighbour lattice contiguity over supported cells, cut at every K = 2..200;
         stability (bootstrap), capture sensitivity (hold-outs, equal weights, unweighted directions),
         boundary sharpness and direction profiles (z-scores, split-half agreement) per region;
         tables per (h, K), labels per bandwidth.
render : maps per bandwidth and level, photographs per region (interior and boundary band), index.
Nothing is selected: every bandwidth and every level is reported.

Modes: battery | fields | regions | render
"""
import argparse
import io
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from numba import njit
from scipy import ndimage, sparse

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
import sparse_atom_full_gram as G
import sparse_atom_token_scores as T

OUT=G.OUT/os.environ.get('SPATIAL_REGIONS_OUT','spatial_regions')
STORE=Path(os.environ['SPATIAL_REGIONS_STORE']) if os.environ.get('SPATIAL_REGIONS_STORE') else OUT/'fields'   # binned sums live off root
SCORES=T.STORE
GEO=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry'
R=T.R_AXES
CELL=1000.
BANDWIDTHS=[1,2,3,5,7,10,15,20,30,50]      # km, the scale ladder (registered)
K_ALL=list(range(2,201))
K_MAPS=[5,10,20,50,100]                    # levels with maps + per-region tables + stability/sensitivity
K_PHOTOS=[5,20]                            # levels with photographs (reporting width, not a selection)
BOOT=20
BLOCK_KM=5
SEED=20260926
PHOTOS_PER=6
E0,E1,N0,N1=2483,2834,1072,1300              # LV95 km bounds of the corpus lattice

def cell_index(xy):
    ix=np.floor(xy[:,0]/CELL).astype(np.int64)-E0;iy=np.floor(xy[:,1]/CELL).astype(np.int64)-N0
    W=E1-E0;H=N1-N0
    ok=(ix>=0)&(ix<W)&(iy>=0)&(iy<H)
    return ix,iy,ok,H,W

def bin_sums(scores,ix,iy,H,W,weights=None,valid=None,step=1_000_000):
    """Per-cell (weighted) image count and per-direction score sums (H*W x R). One sparse-matrix pass per
    1 M-row chunk (float32 products, float64 accumulation across chunks) instead of one bincount per
    direction: at 1,024 directions the per-direction loop cost ~12 min per pass (strided column reads
    of a 32 GB store). `valid` marks rows that enter (others get weight 0 and cell 0)."""
    n=H*W;N=len(ix);flat=iy*W+ix
    w=np.ones(N) if weights is None else np.asarray(weights,np.float64).copy()
    if valid is not None:flat=np.where(valid,flat,0);w[~valid]=0.
    count=np.bincount(flat,weights=w,minlength=n)
    R_=scores.shape[1];sums=np.zeros((n,R_))
    for a in range(0,N,step):
        b=min(a+step,N);wa=w[a:b]
        if not wa.any():continue
        P=sparse.csr_matrix((wa.astype(np.float32),(flat[a:b],np.arange(b-a))),shape=(n,b-a))
        sums+=P@np.asarray(scores[a:b],np.float32)
    return count,sums

def support_of(count,H,W,h):
    """Effective support n_h(x) = sum_i K_h(x - x_i) with a kernel of unit peak (images within the kernel)."""
    c=ndimage.gaussian_filter(np.asarray(count,np.float64).reshape(H,W),h,mode='constant',truncate=4.)
    return c,(c*2*np.pi*h*h).ravel()

def smooth(count,sums,H,W,h):
    """Gaussian field F (H*W x R float64, NaN where unsupported) and effective support n_h."""
    c,support=support_of(count,H,W,h)
    sums=np.asarray(sums);F=np.empty(sums.shape,np.float64)
    for d in range(sums.shape[1]):
        s=ndimage.gaussian_filter(np.asarray(sums[:,d],np.float64).reshape(H,W),h,mode='constant',truncate=4.)
        F[:,d]=(s/np.maximum(c,1e-300)).ravel()
    F[support<1]=np.nan
    return F,support

def grid_adjacency(mask,H,W):
    """8-neighbour adjacency among supported cells (csr), indexed in the order of np.flatnonzero(mask)."""
    idx=np.full(H*W,-1,np.int64);sup=np.flatnonzero(mask);idx[sup]=np.arange(len(sup))
    rows=[];cols=[]
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if dx==0 and dy==0:continue
            a=idx.reshape(H,W);b=np.roll(np.roll(a,dy,0),dx,1).copy()
            if dy==1:b[0,:]=-1
            if dy==-1:b[-1,:]=-1
            if dx==1:b[:,0]=-1
            if dx==-1:b[:,-1]=-1
            ok=(a>=0)&(b>=0);rows.append(a[ok]);cols.append(b[ok])
    rows=np.concatenate(rows);cols=np.concatenate(cols)
    return sparse.coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(sup),len(sup))).tocsr(),sup

def ward_tree(X,A):
    from sklearn.cluster import AgglomerativeClustering
    model=AgglomerativeClustering(n_clusters=None,distance_threshold=0.,linkage='ward',connectivity=A,compute_full_tree=True)
    model.fit(X);return model.children_.astype(np.int64)

@njit(cache=True)
def _cuts(children,n,row_of_active,n_rows):
    parent=np.arange(2*n-1);out=np.empty((n_rows,n),np.int64);active=n
    for i in range(n-1):
        new=n+i;parent[children[i,0]]=new;parent[children[i,1]]=new;active-=1
        r=row_of_active[active]
        if r>=0:
            for j in range(n):
                x=j
                while parent[x]!=x:x=parent[x]
                y=j
                while parent[y]!=x:
                    z=parent[y];parent[y]=x;y=z
                out[r,j]=x
    return out

def cut_children(children,n,ks):
    """Labels (dense 0..K-1) at every K in ks, read off the merge order (not the distances: Ward under
    contiguity need not be monotone)."""
    ks=[k for k in ks if 2<=k<=n];row_of_active=np.full(n+1,-1,np.int64)
    for r,k in enumerate(ks):row_of_active[k]=r
    raw=_cuts(children,n,row_of_active,len(ks));out={}
    for r,k in enumerate(ks):
        u,inv=np.unique(raw[r],return_inverse=True);out[k]=inv.astype(np.int32)
    return out

def best_match_map(a,b):
    """For each label of a, the label of b with the largest cell overlap."""
    na=a.max()+1;nb=b.max()+1
    C=sparse.coo_matrix((np.ones(len(a)),(a,b)),shape=(na,nb)).tocsr()
    return np.asarray(C.argmax(axis=1)).ravel()

def battery():
    rng=np.random.default_rng(0)
    xy=np.array([[2500000.5,1100000.5],[2500999.,1100999.],[2501000.,1100000.]]);ix,iy,ok,H,W=cell_index(xy)
    assert ix.tolist()==[17,17,18] and iy.tolist()==[28,28,28] and ok.all()
    s=np.array([[1.,2.],[3.,4.],[5.,6.]]);count,sums=bin_sums(s,ix,iy,H,W)
    f=28*W+17;assert count[f]==2 and np.allclose(sums[f],[4,6]) and count[28*W+18]==1
    c2,s2=bin_sums(s,ix,iy,H,W,weights=np.array([1.,2.,0.]),valid=np.array([True,True,False]),step=2)
    assert c2[f]==3 and np.allclose(s2[f],[7,10]) and c2[28*W+18]==0 and s2.sum()==17
    F,sup=smooth(count,sums,H,W,1.);assert np.isfinite(F[f]).all() and sup[f]>1 and np.isnan(F[0]).all()
    F32,_=smooth(count,sums.astype(np.float32),H,W,1.);assert np.allclose(F[f],F32[f],rtol=1e-6) and support_of(count,H,W,1.)[1][f]==sup[f]
    # a two-region synthetic field: left half 0, right half 1; Ward under contiguity finds it at K=2
    Hh,Ww=20,40;mask=np.ones(Hh*Ww,bool);X=np.zeros((Hh*Ww,3));X[:,0]=(np.arange(Hh*Ww)%Ww>=Ww//2)+rng.normal(0,.05,Hh*Ww)
    A,sup_idx=grid_adjacency(mask,Hh,Ww);ch=ward_tree(X,A);labs=cut_children(ch,Hh*Ww,[2,3,7])
    l2=labs[2];left=(np.arange(Hh*Ww)%Ww<Ww//2)
    assert len(set(l2))==2 and len(set(l2[left]))==1 and len(set(l2[~left]))==1 and l2[0]!=l2[Ww-1]
    assert len(set(labs[3]))==3 and len(set(labs[7]))==7
    # every cut is contiguous: each label's cells form one connected component of the lattice graph
    for k,l in labs.items():
        for lab in range(k):
            sub=A[l==lab][:,l==lab];assert sparse.csgraph.connected_components(sub,directed=False)[0]==1
    # the cut equals sklearn's own cut at the same K
    from sklearn.cluster._agglomerative import _hc_cut
    ref=_hc_cut(7,ch,Hh*Ww);assert len(set(zip(ref.tolist(),labs[7].tolist())))==7
    assert A[Ww+1].nnz==8 and A[0].nnz==3
    bm=best_match_map(np.array([0,0,1,1,1]),np.array([5,5,5,5,2]));assert bm.tolist()==[5,5]
    # best-match with a main label absent from the supported cells: padded map, no crash
    l=np.array([0,0,1,1,2]);lb=np.array([3,3,4,4,-1]);okv=lb>=0;bm=best_match_map(l[okv],lb[okv]);bm=np.concatenate([bm,np.zeros(3-len(bm),np.int64)])
    assert ((lb==bm[l])&okv).tolist()==[True,True,True,True,False]
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=13,script_sha256=M.sha(__file__)))
    print('spatial field regions battery PASS 13',flush=True)

def load_scores_and_place():
    import pyarrow.parquet as pq
    man=pq.read_table(GEO/'manifest.parquet',columns=['lv95_easting','lv95_northing','source']).to_pandas()
    xy=np.stack([man.lv95_easting.to_numpy(np.float64),man.lv95_northing.to_numpy(np.float64)],1)
    src=man.source.astype(str).to_numpy();sources,src_code=np.unique(src,return_inverse=True)
    mean=np.load(SCORES/'mean.npy',mmap_mode='r');assert mean.shape==(len(man),R),(mean.shape,len(man),R)
    return xy,sources,src_code,mean

def fields():
    assert json.loads((OUT/'battery.json').read_text())['script_sha256']==M.sha(__file__)
    t0=time.time();xy,sources,src_code,mean=load_scores_and_place()
    ix,iy,okc,H,W=cell_index(xy);okrow=np.isfinite(np.asarray(mean[:,0],np.float32))
    ok=okrow&okc;n=H*W;N=len(ok);okf=ok.astype(np.float64);print('images',int(ok.sum()),'of',N,'lattice',H,'x',W,'directions',R,flush=True)
    with np.load(G.OUT/'full_exact/rayleigh.npz') as z:lam=z['eigenvalues'][:R]
    rng=np.random.default_rng(SEED)
    ixc=np.where(okc,ix,0);iyc=np.where(okc,iy,0)      # rows off the lattice: cell 0 with weight 0
    # corpus moments of the eligible rows, chunked (a per-direction column loop reads the whole store per direction)
    s1=np.zeros(R);s2=np.zeros(R)
    for a in range(0,N,1_000_000):
        blk=np.asarray(mean[a:a+1_000_000],np.float32)*okf[a:a+1_000_000,None];s1+=blk.sum(0,dtype=np.float64);s2+=np.square(blk,dtype=np.float64).sum(0)
    mu=s1/ok.sum();sd=np.sqrt(np.maximum(s2/ok.sum()-mu*mu,0));print('moments',f'{time.time()-t0:.0f}s',flush=True)
    STORE.mkdir(parents=True,exist_ok=True)
    if STORE!=OUT/'fields' and not (OUT/'fields').exists():(OUT/'fields').symlink_to(STORE)
    def mm(name,shape):return np.lib.format.open_memmap(STORE/name,mode='w+',dtype=np.float32,shape=shape)
    count,sums=bin_sums(mean,ixc,iyc,H,W,valid=ok);np.save(STORE/'count.npy',count);mm('sums.npy',(n,R))[:]=sums;print('binned',f'{time.time()-t0:.0f}s',flush=True)
    S=len(sources);src_count=np.zeros((S,n));src_sums=mm('source_sums.npy',(S,n,R))
    for s_ in range(S):
        c,su=bin_sums(mean,ixc,iyc,H,W,valid=ok&(src_code==s_));src_count[s_]=c;src_sums[s_]=su
    np.save(STORE/'source_count.npy',src_count);src_sums.flush();del src_sums;print('sources binned',f'{time.time()-t0:.0f}s',flush=True)
    bx=(ixc+E0)//BLOCK_KM;by=(iyc+N0)//BLOCK_KM;bkey=np.where(ok,bx*10000+by,-1);ub,binv=np.unique(bkey,return_inverse=True)
    half_count=np.zeros((2,n));half_sums=mm('half_sums.npy',(2,n,R))
    for p_ in (0,1):
        c,su=bin_sums(mean,ixc,iyc,H,W,valid=ok&(binv%2==p_));half_count[p_]=c;half_sums[p_]=su
    np.save(STORE/'half_count.npy',half_count);half_sums.flush();del half_sums
    boot_count=np.zeros((BOOT,n));boot_sums=mm('boot_sums.npy',(BOOT,n,R))
    for r in range(BOOT):
        mult=np.bincount(rng.integers(0,len(ub),len(ub)),minlength=len(ub)).astype(np.float64)
        c,su=bin_sums(mean,ixc,iyc,H,W,weights=mult[binv],valid=ok);boot_count[r]=c;boot_sums[r]=su
        if r%5==4:print('replicate',r+1,'/',BOOT,f'{time.time()-t0:.0f}s',flush=True)
    np.save(STORE/'boot_count.npy',boot_count);boot_sums.flush();del boot_sums
    print('replicates binned',f'{time.time()-t0:.0f}s',flush=True)
    supported={h:int((support_of(count,H,W,h)[1]>=1).sum()) for h in BANDWIDTHS}
    np.savez(OUT/'fields'/'lattice.npz',H=H,W=W,E0=E0,N0=N0,count=count,source_count=src_count,
        sources=sources,corpus_mu=mu,corpus_sd=sd,eigenvalues=lam,images=int(ok.sum()))
    M.save(OUT/'fields_complete.json',dict(complete=True,images=int(ok.sum()),bandwidths=BANDWIDTHS,boot=BOOT,block_km=BLOCK_KM,
        directions=R,sources=sources.tolist(),lattice=[H,W],supported_cells=supported,store=str(STORE),seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('fields complete',supported,f'{time.time()-t0:.0f}s',flush=True)

def _regions_one(h):
    import pandas as pd
    if (OUT/'regions'/f'h{h:02d}_levels.parquet').exists():return h
    L=np.load(OUT/'fields'/'lattice.npz',allow_pickle=True);H=int(L['H']);W=int(L['W']);lam=L['eigenvalues'];mu=L['corpus_mu'];sd=L['corpus_sd']
    count=L['count'];src_count=L['source_count'];sources=list(L['sources']);t0=time.time()
    wgt=np.sqrt(np.maximum(lam,0));ld=lambda name:np.load(OUT/'fields'/name,mmap_mode='r')
    sums=ld('sums.npy');src_sums=ld('source_sums.npy');boot_count=np.load(OUT/'fields'/'boot_count.npy');boot_sums=ld('boot_sums.npy')
    half_count=np.load(OUT/'fields'/'half_count.npy');half_sums=ld('half_sums.npy')
    F,sup=smooth(count,sums,H,W,h)
    mask=sup>=1;A,cells=grid_adjacency(mask,H,W);n=len(cells);Fc=F[cells];X=(Fc*wgt).astype(np.float64);del F
    n_components=int(sparse.csgraph.connected_components(A,directed=False)[0])
    ch=ward_tree(X,A);labs=cut_children(ch,n,K_ALL)
    def sub_tree(Fv,weights):
        # a replicate or hold-out field is clustered over the cells it supports; a cell it does not
        # support gets label -1 there and counts as unstable / sensitive (it has no field without that data)
        okv=np.isfinite(Fv).all(1);idx=np.flatnonzero(okv)
        Asub=A if okv.all() else A[okv][:,okv]
        sub=cut_children(ward_tree((Fv[okv]*weights).astype(np.float64),Asub),len(idx),K_MAPS);full={}
        for K,l in sub.items():fl=np.full(n,-1,np.int32);fl[idx]=l;full[K]=fl
        return full
    rep=[sub_tree(smooth(boot_count[b],boot_sums[b],H,W,h)[0][cells],wgt) for b in range(BOOT)]
    var=[];vnames=[]
    S=len(sources);tot=count.sum();sums64=np.asarray(sums,np.float64)
    for s_ in range(S):
        var.append(sub_tree(smooth(count-src_count[s_],sums64-np.asarray(src_sums[s_],np.float64),H,W,h)[0][cells],wgt));vnames.append(f'holdout_{sources[s_]}')
    cw=np.zeros_like(count);sw=np.zeros_like(sums64)
    for s_ in range(S):
        k=tot/S/max(src_count[s_].sum(),1);cw+=src_count[s_]*k;sw+=np.asarray(src_sums[s_],np.float64)*k
    var.append(sub_tree(smooth(cw,sw,H,W,h)[0][cells],wgt));vnames.append('equal_sources');del sw,sums64
    var.append(sub_tree(Fc,1.));vnames.append('unweighted_directions')
    Hv=[smooth(half_count[p_],half_sums[p_],H,W,h)[0][cells] for p_ in (0,1)]
    Ac=A.tocoo();pa=Ac.row;pb=Ac.col;keep=pa<pb;pa=pa[keep];pb=pb[keep];dX=np.linalg.norm(X[pa]-X[pb],axis=1)
    corpus_share=src_count.sum(1)/max(count.sum(),1)
    rows=[];extra={}
    for K in K_ALL:
        l=labs[K];nk=np.bincount(l,minlength=K);imgs=np.bincount(l,weights=count[cells],minlength=K)
        diff=l[pa]!=l[pb];bnd=dX[diff];within=dX[~diff];wm=max(within.mean(),1e-12) if (~diff).any() else 1e-12
        rec=dict(bandwidth_km=h,K=K,lattice_components=n_components,cells_min=int(nk.min()),cells_median=float(np.median(nk)),images_min=float(imgs.min()),images_median=float(np.median(imgs)),
                 boundary_pairs=int(diff.sum()),sharpness=float(bnd.mean()/wm) if diff.any() else np.nan)
        if K in K_MAPS:
            stab=np.zeros(n)
            for r_ in rep:
                lb=r_[K];okv=lb>=0;bm=best_match_map(l[okv],lb[okv]) if okv.any() else np.zeros(K,np.int64)
                bm=np.concatenate([bm,np.zeros(K-len(bm),np.int64)]);stab+=(lb==bm[l])&okv
            stab/=len(rep)
            # sensitivities by family (2026-09-27, user: separate source removal from direction weighting):
            # source removal = mean reassignment over the capture-source hold-outs; source re-weighting =
            # equal-source weights; direction weighting = unweighted directions instead of sqrt(eigenvalue)
            fam={'holdout':[],'equal_sources':[],'unweighted_directions':[]}
            for v_,vn in zip(var,vnames):
                lv=v_[K];okv=lv>=0;bm=best_match_map(l[okv],lv[okv]) if okv.any() else np.zeros(K,np.int64)
                bm=np.concatenate([bm,np.zeros(K-len(bm),np.int64)]);fam['holdout' if vn.startswith('holdout_') else vn].append(((lv!=bm[l])|~okv).astype(np.float64))
            sens=np.mean(fam['holdout'],0);sens_rw=np.mean(fam['equal_sources'],0);sens_dw=np.mean(fam['unweighted_directions'],0)
            observed=count[cells]>0
            la=l[pa][diff];lb_=l[pb][diff];cell_sharp=np.full(n,np.nan)
            edge_sum=np.bincount(np.concatenate([pa[diff],pb[diff]]),weights=np.concatenate([bnd,bnd]),minlength=n);edge_n=np.bincount(np.concatenate([pa[diff],pb[diff]]),minlength=n)
            cell_sharp[edge_n>0]=edge_sum[edge_n>0]/edge_n[edge_n>0]/wm
            reg_sharp=np.array([float(np.nanmean(cell_sharp[l==k])) if np.isfinite(cell_sharp[l==k]).any() else np.nan for k in range(K)])
            prof=np.stack([np.nanmean(Fc[l==k],0) for k in range(K)]);zs=(prof-mu)/np.maximum(sd,1e-12)
            pA=np.stack([np.nanmean(Hv[0][l==k],0) for k in range(K)]);pB=np.stack([np.nanmean(Hv[1][l==k],0) for k in range(K)])
            zA=(pA-mu)/np.maximum(sd,1e-12);zB=(pB-mu)/np.maximum(sd,1e-12)
            agree=np.array([float(np.corrcoef(zA[k],zB[k])[0,1]) if np.isfinite(zA[k]).all() and np.isfinite(zB[k]).all() and zA[k].std()>0 and zB[k].std()>0 else np.nan for k in range(K)])
            src_reg=np.stack([src_count[:,cells][:,l==k].sum(1) for k in range(K)]);src_share=src_reg/np.maximum(src_reg.sum(1,keepdims=True),1)
            dom=src_share.argmax(1)
            per=pd.DataFrame(dict(bandwidth_km=h,K=K,region=np.arange(K),cells=nk,images=imgs,support_mean=np.bincount(l,weights=sup[cells],minlength=K)/np.maximum(nk,1),
                stability=np.bincount(l,weights=stab,minlength=K)/np.maximum(nk,1),capture_sensitivity=np.bincount(l,weights=sens,minlength=K)/np.maximum(nk,1),
                source_reweight_sensitivity=np.bincount(l,weights=sens_rw,minlength=K)/np.maximum(nk,1),direction_weighting_sensitivity=np.bincount(l,weights=sens_dw,minlength=K)/np.maximum(nk,1),
                observed_cells_share=np.bincount(l,weights=observed.astype(np.float64),minlength=K)/np.maximum(nk,1),
                boundary_sharpness=reg_sharp,profile_split_half_r=agree,dominant_source=[sources[i] for i in dom],dominant_source_share=src_share[np.arange(K),dom],
                dominant_source_corpus_share=corpus_share[dom],
                top_directions_by_abs_z=[' '.join(f'd{d+1}:{zs[k,d]:+.2f}' for d in np.argsort(-np.abs(zs[k]))[:10]) for k in range(K)]))
            per.to_parquet(OUT/'regions'/f'h{h:02d}_K{K:03d}.parquet',index=False)
            np.save(OUT/'regions'/f'h{h:02d}_K{K:03d}_z.npy',zs.astype(np.float32))
            extra[f'stability_K{K}']=stab;extra[f'sensitivity_K{K}']=sens;extra[f'sensitivity_reweight_K{K}']=sens_rw;extra[f'sensitivity_dirweight_K{K}']=sens_dw;extra[f'cell_sharpness_K{K}']=cell_sharp
            rec.update(stability_mean=float(np.average(per.stability,weights=nk)),capture_sensitivity_mean=float(np.average(per.capture_sensitivity,weights=nk)),
                       source_reweight_sensitivity_mean=float(np.average(per.source_reweight_sensitivity,weights=nk)),direction_weighting_sensitivity_mean=float(np.average(per.direction_weighting_sensitivity,weights=nk)),
                       observed_cells_share=float(observed.mean()),
                       profile_split_half_r_median=float(np.nanmedian(agree)),dominant_source_share_median=float(np.median(per.dominant_source_share)))
        rows.append(rec)
    np.savez(OUT/'regions'/f'h{h:02d}_labels.npz',cells=cells,K=np.array(K_ALL),labels=np.stack([labs[K] for K in K_ALL]),variant_names=np.array(vnames),observed=count[cells]>0,**extra)
    pd.DataFrame(rows).to_parquet(OUT/'regions'/f'h{h:02d}_levels.parquet',index=False)
    print('regions h',h,'cells',n,'lattice components',n_components,'trees',1+len(rep)+len(var),f'{time.time()-t0:.0f}s',flush=True)
    return h

def regions():
    import pandas as pd
    assert json.loads((OUT/'fields_complete.json').read_text())['complete']
    (OUT/'regions').mkdir(exist_ok=True);t0=time.time()
    workers=int(os.environ.get('REGIONS_WORKERS','5'))
    if workers>1:
        from multiprocessing import get_context
        with get_context('spawn').Pool(workers) as pool:list(pool.imap_unordered(_regions_one,BANDWIDTHS))
    else:
        for h in BANDWIDTHS:_regions_one(h)
    levels=pd.concat([pd.read_parquet(OUT/'regions'/f'h{h:02d}_levels.parquet') for h in BANDWIDTHS]);levels.to_parquet(OUT/'regions'/'levels.parquet',index=False)
    summary={str(h):{str(K):{k_:(None if isinstance(v,float) and not np.isfinite(v) else v) for k_,v in r.items() if k_ not in('bandwidth_km','K')} for K,r in levels[(levels.bandwidth_km==h)&(levels.K.isin(K_MAPS))].set_index('K').to_dict('index').items()} for h in BANDWIDTHS}
    M.save(OUT/'regions_complete.json',dict(complete=True,bandwidths=BANDWIDTHS,K_all=[K_ALL[0],K_ALL[-1]],K_maps=K_MAPS,summary=summary,
        seconds=time.time()-t0,script_sha256=M.sha(__file__),note='every bandwidth and level reported; nothing selected'))
    print('regions complete',f'{time.time()-t0:.0f}s',flush=True)

def _map(ax,H,W,values,cells,cmap,title,vmin=None,vmax=None,categorical=False):
    img=np.full(H*W,np.nan);img[cells]=values;img=img.reshape(H,W)
    extent=[E0,E1,N0,N1]
    if categorical:
        rng=np.random.default_rng(1);K=int(np.nanmax(values))+1;colors=rng.random((K,3))*0.8+0.15
        rgb=np.ones((H,W,3));okm=np.isfinite(img);rgb[okm]=colors[img[okm].astype(int)];rgb[~okm]=0.92
        ax.imshow(rgb,origin='lower',extent=extent,interpolation='nearest')
    else:
        ax.imshow(np.where(np.isfinite(img),img,np.nan),origin='lower',extent=extent,cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest')
    ax.set_title(title,fontsize=9);ax.set_xticks([]);ax.set_yticks([])

def render():
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt;import pandas as pd;import pyarrow.parquet as pq
    from PIL import Image
    import corpus_tars
    from s37c_region_crop_select import square518
    assert json.loads((OUT/'regions_complete.json').read_text())['complete']
    L=np.load(OUT/'fields'/'lattice.npz',allow_pickle=True);H=int(L['H']);W=int(L['W']);(OUT/'maps').mkdir(exist_ok=True);(OUT/'pages').mkdir(exist_ok=True)
    (OUT/'images').mkdir(exist_ok=True);rng=np.random.default_rng(SEED)
    for h in BANDWIDTHS:
        z=np.load(OUT/'regions'/f'h{h:02d}_labels.npz',allow_pickle=True);cells=z['cells'];sup=support_of(L['count'],H,W,h)[1][cells]
        for K in K_MAPS:
            l=z['labels'][K_ALL.index(K)];fig,axs=plt.subplots(2,4,figsize=(22,8.4));axs=axs.ravel()
            _map(axs[0],H,W,l,cells,None,f'h={h} km, K={K}: regions',categorical=True)
            _map(axs[1],H,W,z[f'stability_K{K}'],cells,'viridis','stability (block-bootstrap share, 20 replicates)',0,1)
            _map(axs[2],H,W,z[f'sensitivity_K{K}'],cells,'magma','source-removal sensitivity (mean over 8 hold-outs)',0,1)
            _map(axs[3],H,W,z[f'sensitivity_reweight_K{K}'],cells,'magma','source re-weighting sensitivity (equal sources)',0,1)
            _map(axs[4],H,W,z[f'sensitivity_dirweight_K{K}'],cells,'magma','direction-weighting sensitivity (unweighted vs sqrt-eigenvalue)',0,1)
            _map(axs[5],H,W,z[f'cell_sharpness_K{K}'],cells,'cividis','boundary sharpness (edge gradient / within-region mean)',0,np.nanpercentile(z[f'cell_sharpness_K{K}'],98))
            _map(axs[6],H,W,np.log10(np.maximum(sup,1)),cells,'Greys','effective support log10 n_h',0,None)
            _map(axs[7],H,W,z['observed'].astype(float),cells,'Greys','observed (cells with photographs) vs smoothed-only',0,1)
            fig.tight_layout();fig.savefig(OUT/'maps'/f'h{h:02d}_K{K:03d}.png',dpi=110);plt.close(fig)
        print('maps h',h,flush=True)
    # photographs: per (h, K in K_PHOTOS, region): PHOTOS_PER from interior cells and PHOTOS_PER from the boundary band
    xy,sources,src_code,_=load_scores_and_place();ix,iy,okc,_,_=cell_index(xy);flat=np.where(okc,iy*W+ix,-1)
    order=np.argsort(flat,kind='stable');fs=flat[order];starts=np.searchsorted(fs,np.arange(H*W));ends=np.searchsorted(fs,np.arange(H*W),side='right')
    sel={};wants=defaultdict(list)
    for h in BANDWIDTHS:
        z=np.load(OUT/'regions'/f'h{h:02d}_labels.npz',allow_pickle=True);cells=z['cells'];A,_=grid_adjacency(np.isin(np.arange(H*W),cells),H,W)
        Ac=A.tocoo()
        for K in K_PHOTOS:
            l=z['labels'][K_ALL.index(K)];border=np.zeros(len(cells),bool);border[Ac.row[l[Ac.row]!=l[Ac.col]]]=True
            for k in range(K):
                for band,cm in (('interior',(l==k)&~border),('boundary',(l==k)&border)):
                    cc=cells[cm];pool=np.concatenate([order[starts[c]:ends[c]] for c in cc]) if len(cc) else np.array([],np.int64)
                    pick=rng.choice(pool,min(PHOTOS_PER,len(pool)),replace=False) if len(pool) else np.array([],np.int64)
                    sel[(h,K,k,band)]=[int(p) for p in pick]
                    for p in pick:wants[int(p)].append((h,K,k,band))
    M.save(OUT/'photo_selection.json',dict(complete=True,levels=K_PHOTOS,per_band=PHOTOS_PER,
        selection=[dict(bandwidth_km=h,K=K,region=k,band=band,global_index=ids) for (h,K,k,band),ids in sel.items()]))   # release 2026-09-27: the photo→region links are persisted
    fields_=['embedding_file','sample_key','image_type','source','original_global_index']
    table=pq.read_table(GEO/'manifest.parquet',columns=fields_+['global_index']).to_pandas()
    table=table[table.global_index.isin(list(wants))];assert table.global_index.is_unique and len(table)==len(wants)
    archives=defaultdict(list)
    for row in table.itertuples():archives[row.embedding_file].append(row)
    progress=OUT/'render_progress.json';done=set(json.loads(progress.read_text())['archives']) if progress.exists() else set()
    for no,(file,rows) in enumerate(sorted(archives.items()),1):
        if file in done:continue
        wanted={corpus_tars.member_name(row):row for row in rows}
        archive,path,status=corpus_tars.open_tar(embedding_file=file)
        with archive:
            for member in archive:
                row=wanted.pop(member.name,None)
                if row is None:continue
                raw=archive.extractfile(member).read()
                with Image.open(io.BytesIO(raw)) as im:
                    v=square518(im.convert('RGB'));v.thumbnail((240,240));v.save(OUT/'images'/f'{int(row.global_index)}.jpg',quality=86)
                if not wanted:break
        done.add(file);M.save(progress,dict(archives=sorted(done)))
        if no%50==0:print('photo archives',no,'/',len(archives),flush=True)
    src_of=dict(zip(table.global_index.astype(int),table.source.astype(str)))
    index=['<html><head><meta charset="utf-8"><title>spatial field regions</title><style>body{font-family:sans-serif;background:#111;color:#ddd} img{display:block} .row{display:flex;flex-wrap:wrap} .card{margin:3px;width:246px;font-size:11px} h3{margin:12px 0 4px}</style></head><body>',
           '<h1>Regions read from the spatial fields of the exact directions</h1><p>Every bandwidth and every level is reported; nothing is selected. Levels 2–200 are in regions/levels.parquet; maps and tables at K = 5, 10, 20, 50, 100; photographs at K = 5 and 20. Sensitivities are reported by family: source removal (mean reassignment over the eight capture-source hold-outs), source re-weighting (equal source weights) and direction weighting (unweighted directions instead of the sqrt-eigenvalue weighting stated in the registration). Observed cells hold photographs; the rest of a region is the smoothed field over unsampled ground.</p>']
    levels=pd.read_parquet(OUT/'regions'/'levels.parquet')
    for h in BANDWIDTHS:
        index.append(f'<h2>bandwidth {h} km</h2>')
        lv=levels[(levels.bandwidth_km==h)&(levels.K.isin(K_MAPS))]
        index.append('<table border=1 cellpadding=3 style="font-size:12px;border-collapse:collapse"><tr><th>K</th><th>cells min/median</th><th>images min/median</th><th>sharpness</th><th>stability</th><th>source-removal sens.</th><th>source re-weight sens.</th><th>direction-weight sens.</th><th>observed cells</th><th>profile split-half r (median)</th><th>dominant source share (median)</th></tr>')
        for r in lv.itertuples():index.append(f'<tr><td><a href="pages/h{h:02d}_K{r.K:03d}.html">{r.K}</a></td><td>{r.cells_min}/{r.cells_median:.0f}</td><td>{r.images_min:.0f}/{r.images_median:.0f}</td><td>{r.sharpness:.2f}</td><td>{r.stability_mean:.2f}</td><td>{r.capture_sensitivity_mean:.2f}</td><td>{r.source_reweight_sensitivity_mean:.2f}</td><td>{r.direction_weighting_sensitivity_mean:.2f}</td><td>{r.observed_cells_share:.2f}</td><td>{r.profile_split_half_r_median:.2f}</td><td>{r.dominant_source_share_median:.2f}</td></tr>')
        index.append('</table>')
        for K in K_MAPS:
            index.append(f'<a href="pages/h{h:02d}_K{K:03d}.html"><img src="maps/h{h:02d}_K{K:03d}.png" width="1400"></a>')
            per=pd.read_parquet(OUT/'regions'/f'h{h:02d}_K{K:03d}.parquet')
            page=[index[0],f'<h2>bandwidth {h} km · K = {K}</h2><img src="../maps/h{h:02d}_K{K:03d}.png" width="1500">',
                  '<table border=1 cellpadding=3 style="font-size:12px;border-collapse:collapse"><tr><th>region</th><th>cells</th><th>images</th><th>support n_h</th><th>stability</th><th>source-removal sens.</th><th>source re-weight sens.</th><th>direction-weight sens.</th><th>observed cells</th><th>boundary sharpness</th><th>profile split-half r</th><th>dominant source (share / corpus)</th><th>directions by |z|</th></tr>']
            for r in per.itertuples():page.append(f'<tr><td>{r.region}</td><td>{r.cells}</td><td>{r.images:.0f}</td><td>{r.support_mean:.0f}</td><td>{r.stability:.2f}</td><td>{r.capture_sensitivity:.2f}</td><td>{r.source_reweight_sensitivity:.2f}</td><td>{r.direction_weighting_sensitivity:.2f}</td><td>{r.observed_cells_share:.2f}</td><td>{r.boundary_sharpness:.2f}</td><td>{r.profile_split_half_r:.2f}</td><td>{r.dominant_source} ({r.dominant_source_share:.2f} / {r.dominant_source_corpus_share:.2f})</td><td>{r.top_directions_by_abs_z}</td></tr>')
            page.append('</table>')
            if K in K_PHOTOS:
                for k in range(K):
                    for band in ('interior','boundary'):
                        ids=sel[(h,K,k,band)];page.append(f'<h3>region {k} · {band} · {len(ids)} photographs</h3><div class="row">')
                        for p in ids:page.append(f'<div class="card"><img src="../images/{p}.jpg" width="240">{src_of.get(p,"")} · {p}</div>')
                        page.append('</div>')
            page.append('</body></html>');(OUT/'pages'/f'h{h:02d}_K{K:03d}.html').write_text('\n'.join(page))
    index.append('</body></html>');(OUT/'index.html').write_text('\n'.join(index))
    M.save(OUT/'render_complete.json',dict(complete=True,photos=len(wants),levels_with_photos=K_PHOTOS,per_band=PHOTOS_PER,script_sha256=M.sha(__file__)))
    print('render complete photos',len(wants),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','fields','regions','render']);a=ap.parse_args()
    {'battery':battery,'fields':fields,'regions':regions,'render':render}[a.mode]()
