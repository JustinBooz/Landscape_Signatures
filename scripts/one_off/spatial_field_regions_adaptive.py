#!/usr/bin/env python3
"""Release 2026-09-27 §2: support-adaptive regionalization from national to city scales.

The scale ladder is in IMAGES, not kilometres: at support level n every lattice cell takes the mean direction
score over the smallest centred square window (side 2r+1 cells, r in RADII) holding >= n images; r is stored
as the local resolution map, cells that need r > R_MAX are unsupported at that level, cells without
photographs of their own are smoothed-only. Fields are computed from summed-area tables of the binned counts
and score sums (exact box means). National lattice 500 m; inspection windows 15 x 15 km on a 100-m lattice at
the densest support peaks (contexts for inspection, not classes). Regions: Ward under 8-neighbour contiguity
over supported cells at every level, every K; block-bootstrap stability (same resolution map as the main
field), sensitivities by family (source removal / source re-weighting / direction weighting), sharpness,
observed-vs-smoothed share, z-profiles. Directions weighted by sqrt(eigenvalue) as registered.
Modes: battery | bin | national | windows | render
"""
import argparse,json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
import sparse_atom_full_gram as G
import sparse_atom_token_scores as T
import spatial_field_regions as S

OUT=G.OUT/os.environ.get('ADAPTIVE_REGIONS_OUT','spatial_regions_adaptive')
STORE=Path(os.environ['ADAPTIVE_REGIONS_STORE']) if os.environ.get('ADAPTIVE_REGIONS_STORE') else OUT/'store'
R=T.R_AXES
E0,E1,N0,N1=S.E0,S.E1,S.N0,S.N1                     # km bounds
LEVELS=[30,100,300,1000,3000,10000]                 # images per estimate
WINDOW_LEVELS=LEVELS[:4]
RADII=[0,1,2,4,8,16,32,64]                          # half-widths in cells
NAT_CELL=500.;WIN_CELL=100.;WIN_KM=15;WIN_PAD_KM=7;N_WINDOWS=12
R_MAX_NAT=8;R_MAX_WIN=32                            # 8.5 km at 500 m; 6.5 km at 100 m
K_ALL=list(range(2,201));K_ALL_WIN=list(range(2,101));K_MAPS=[5,10,20,50,100];K_MAPS_WIN=[3,5,10,20,50]
BOOT=20;SEED=20260927
BOOT_WEIGHTING='multinomial'

def sat(a):
    """Summed-area table with a zero border: out[i+1,j+1] = sum a[:i+1,:j+1]."""
    a=np.asarray(a,np.float64);o=np.zeros((a.shape[0]+1,a.shape[1]+1)+a.shape[2:],np.float64);o[1:,1:]=a.cumsum(0).cumsum(1);return o

def box_sum(s,r):
    """Sum over the centred window of half-width r for every cell (windows clipped at the border)."""
    H,W=s.shape[0]-1,s.shape[1]-1;i=np.arange(H);j=np.arange(W)
    i0=np.clip(i-r,0,H);i1=np.clip(i+r+1,0,H);j0=np.clip(j-r,0,W);j1=np.clip(j+r+1,0,W)
    return s[i1[:,None],j1[None,:]]-s[i0[:,None],j1[None,:]]-s[i1[:,None],j0[None,:]]+s[i0[:,None],j0[None,:]]

def adaptive_field(count,sums,n,r_max,radii=RADII):
    """Per cell: the smallest r with >= n images; returns field (H*W x R, NaN unsupported), r map (-1 unsupported), support count."""
    H,W=count.shape;sc=sat(count);rmap=np.full((H,W),-1,np.int16);cnt=np.zeros((H,W));F=np.full((H*W,sums.shape[-1]),np.nan,np.float32)
    ss=sat(sums)
    for r in [x for x in radii if x<=r_max]:
        c=box_sum(sc,r);pick=(rmap<0)&(c>=n)
        if pick.any():
            rmap[pick]=r;cnt[pick]=c[pick];F[pick.ravel()]=(box_sum(ss,r)[pick]/c[pick][:,None]).astype(np.float32)
    return F,rmap.ravel(),cnt.ravel()

def field_at(count,sums,rmap):
    """Field using a GIVEN resolution map (replicates and variants are evaluated at the main field's resolution)."""
    H,W=count.shape;sc=sat(count);ss=sat(sums);F=np.full((H*W,sums.shape[-1]),np.nan,np.float32);rm=rmap.reshape(H,W)
    for r in np.unique(rm[rm>=0]):
        pick=rm==r;c=box_sum(sc,r)[pick];F[pick.ravel()]=np.where(c[:,None]>0,box_sum(ss,r)[pick]/np.maximum(c,1)[:,None],np.nan).astype(np.float32)
    return F

def lattice(cell):
    W=int(round((E1-E0)*1000/cell));H=int(round((N1-N0)*1000/cell));return H,W

def bin_to(xy,scores,cell,H,W,x0=E0*1000,y0=N0*1000,weights=None,valid=None):
    ix=np.floor((xy[:,0]-x0)/cell).astype(np.int64);iy=np.floor((xy[:,1]-y0)/cell).astype(np.int64)
    ok=(ix>=0)&(ix<W)&(iy>=0)&(iy<H)
    if valid is not None:ok&=valid
    return S.bin_sums(scores,np.where(ok,ix,0),np.where(ok,iy,0),H,W,weights=weights,valid=ok)

def battery():
    a=np.arange(12,dtype=float).reshape(3,4);s=sat(a);assert s[3,4]==a.sum() and s[1,1]==0 and s[2,2]==a[:2,:2].sum()
    b=box_sum(s,0);assert np.allclose(b,a);b1=box_sum(s,1);assert b1[0,0]==a[:2,:2].sum() and b1[1,1]==a[:3,:3].sum() and b1[2,3]==a[1:,2:].sum()
    count=np.zeros((5,5));count[2,2]=3;count[0,0]=1;sums=np.zeros((5,5,2));sums[2,2]=[3,6];sums[0,0]=[1,0]
    F,rmap,cnt=adaptive_field(count,sums,3,4);assert rmap[12]==0 and np.allclose(F[12],[1,2]) and rmap[0]==2 and np.allclose(F[0],[1,1.5]) and cnt[0]==4
    F2,rm2,_=adaptive_field(count,sums,5,1);assert (rm2<0).all() and np.isnan(F2).all()
    Fg=field_at(count,sums,rmap);assert np.allclose(np.nan_to_num(Fg),np.nan_to_num(F))
    H,W=lattice(500.);assert (H,W)==(456,702);Hw,Ww=lattice(100.);assert (Hw,Ww)==(2280,3510)
    OUT.mkdir(parents=True,exist_ok=True);M.save(OUT/'battery.json',dict(complete=True,checks=7,script_sha256=M.sha(__file__)));print('adaptive regions battery PASS 7',flush=True)

def load():
    xy,sources,src_code,mean=S.load_scores_and_place();okrow=np.isfinite(np.asarray(mean[:,0],np.float32))
    with np.load(G.OUT/'full_exact/rayleigh.npz') as z:lam=z['eigenvalues'][:R]
    return xy,sources,src_code,mean,okrow,lam

def bin_national():
    """Binned counts and sums at 500 m: corpus, per source, replicates (5-km blocks), halves; store off root."""
    assert json.loads((OUT/'battery.json').read_text())['script_sha256']==M.sha(__file__)
    t0=time.time();xy,sources,src_code,mean,okrow,lam=load();H,W=lattice(NAT_CELL);N=len(okrow);STORE.mkdir(parents=True,exist_ok=True)
    if STORE!=OUT/'store' and not (OUT/'store').exists():(OUT/'store').symlink_to(STORE)
    mm=lambda name,shape:np.lib.format.open_memmap(STORE/name,mode='w+',dtype=np.float32,shape=shape)
    c,su=bin_to(xy,mean,NAT_CELL,H,W,valid=okrow);np.save(STORE/'count.npy',c);mm('sums.npy',(H*W,R))[:]=su;print('binned',f'{time.time()-t0:.0f}s',flush=True)
    Sn=len(sources);sc=np.zeros((Sn,H*W));ss=mm('source_sums.npy',(Sn,H*W,R))
    for s_ in range(Sn):c_,su_=bin_to(xy,mean,NAT_CELL,H,W,valid=okrow&(src_code==s_));sc[s_]=c_;ss[s_]=su_
    np.save(STORE/'source_count.npy',sc);ss.flush();del ss
    bx=np.floor(xy[:,0]/5000).astype(np.int64);by=np.floor(xy[:,1]/5000).astype(np.int64);bkey=np.where(okrow,bx*100000+by,-1);ub,binv=np.unique(bkey,return_inverse=True)
    hc=np.zeros((2,H*W));hs=mm('half_sums.npy',(2,H*W,R))
    for p_ in (0,1):c_,su_=bin_to(xy,mean,NAT_CELL,H,W,valid=okrow&(binv%2==p_));hc[p_]=c_;hs[p_]=su_
    np.save(STORE/'half_count.npy',hc);hs.flush();del hs
    rng=np.random.default_rng(SEED);bc=np.zeros((BOOT,H*W));bs=mm('boot_sums.npy',(BOOT,H*W,R))
    for r in range(BOOT):
        mult=np.bincount(rng.integers(0,len(ub),len(ub)),minlength=len(ub)).astype(np.float64);c_,su_=bin_to(xy,mean,NAT_CELL,H,W,weights=mult[binv],valid=okrow);bc[r]=c_;bs[r]=su_
    np.save(STORE/'boot_count.npy',bc);bs.flush();del bs
    s1=np.zeros(R);s2=np.zeros(R);okf=okrow.astype(np.float64)
    for a in range(0,N,1_000_000):
        blk=np.asarray(mean[a:a+1_000_000],np.float32)*okf[a:a+1_000_000,None];s1+=blk.sum(0,dtype=np.float64);s2+=np.square(blk,dtype=np.float64).sum(0)
    mu=s1/okrow.sum();sd=np.sqrt(np.maximum(s2/okrow.sum()-mu*mu,0))
    np.savez(OUT/'lattice_national.npz',H=H,W=W,cell=NAT_CELL,sources=sources,corpus_mu=mu,corpus_sd=sd,eigenvalues=lam,images=int(okrow.sum()))
    M.save(OUT/'bin_complete.json',dict(complete=True,lattice=[H,W],cell_m=NAT_CELL,images=int(okrow.sum()),boot=BOOT,seconds=time.time()-t0,script_sha256=M.sha(__file__)))
    print('national binning complete',f'{time.time()-t0:.0f}s',flush=True)

def regions_for(tag,H,W,count,sums,src_count,src_sums,half_count,half_sums,boot_count,boot_sums,sources,mu,sd,lam,r_max,levels,k_all,k_maps,block_cells,analysis_mask=None,save_tree=False):
    """One hierarchy per support level with all columns; writes tables + labels into OUT/tag/."""
    import pandas as pd
    out=OUT/tag;out.mkdir(parents=True,exist_ok=True);wgt=np.sqrt(np.maximum(lam,0)).astype(np.float32);corpus_share=src_count.sum(1)/max(count.sum(),1);rows=[]
    cnt2=count.reshape(H,W);sums3=np.asarray(sums).reshape(H,W,R)
    for n in levels:
        if (out/f'n{n:05d}_levels.parquet').exists():continue
        t0=time.time();F,rmap,cnt=adaptive_field(cnt2,sums3,n,r_max);mask=rmap>=0
        if analysis_mask is not None:
            am=np.asarray(analysis_mask,bool).reshape(-1)
            if len(am)!=H*W:raise ValueError(f'analysis_mask has {len(am)} cells, expected {H*W}')
            mask &= am
        if mask.sum()<max(k_all)+1:print(tag,'level',n,'too few supported cells',int(mask.sum()));continue
        A,cells=S.grid_adjacency(mask,H,W);nc=len(cells);Fc=F[cells];X=(Fc*wgt).astype(np.float64);n_components=int(sparse.csgraph.connected_components(A,directed=False)[0])
        if analysis_mask is not None and n_components!=1:
            raise RuntimeError(f'{tag} support {n}: analytical core has {n_components} disconnected supported components; refusing implicit graph completion')
        ch=S.ward_tree(X,A);labs=S.cut_children(ch,nc,k_all)
        if save_tree:
            np.savez(out/f'n{n:05d}_hierarchy.npz',children=ch,cells=cells,H=H,W=W,
                     analysis_mask=np.flatnonzero(mask),cell_m=WIN_CELL,
                     note='Complete Ward merge tree is authoritative; stored K cuts are reporting diagnostics, not a scientific maximum.')
        def sub(Fv,weights):
            okv=np.isfinite(Fv).all(1);idx=np.flatnonzero(okv)
            if len(idx)<max(k_maps)+1:return {K:np.full(nc,-1,np.int32) for K in k_maps}
            # A source holdout can remove all local observations from isolated cells.
            # Fit on the unchanged connected domain using the main field only as a
            # topological bridge, then mark those cells unavailable (-1) before
            # comparison. This never creates long graph edges between components.
            fit=np.asarray(Fv,np.float32).copy()
            fit[~okv]=Fc[~okv]
            sb=S.cut_children(S.ward_tree((fit*weights).astype(np.float64),A),nc,k_maps);full={}
            for K,l in sb.items():
                fl=l.copy();fl[~okv]=-1;full[K]=fl
            return full
        def bootstrap_partition(b):
            return sub(field_at(boot_count[b].reshape(H,W),np.asarray(boot_sums[b]).reshape(H,W,R),rmap)[cells],wgt)
        variant_workers=max(1,int(os.environ.get('CITY_VARIANT_WORKERS','1')))
        if variant_workers==1:
            rep=[bootstrap_partition(b) for b in range(boot_count.shape[0])]
        else:
            with ThreadPoolExecutor(max_workers=variant_workers) as pool:
                rep=list(pool.map(bootstrap_partition,range(boot_count.shape[0])))
        var=[];vnames=[];tot=count.sum()
        for s_ in range(len(sources)):
            var.append(sub(field_at((count-src_count[s_]).reshape(H,W),(sums3-np.asarray(src_sums[s_]).reshape(H,W,R)),rmap)[cells],wgt));vnames.append(f'holdout_{sources[s_]}')
        cw=np.zeros_like(count);sw=np.zeros((H*W,R))
        for s_ in range(len(sources)):k=tot/len(sources)/max(src_count[s_].sum(),1);cw+=src_count[s_]*k;sw+=np.asarray(src_sums[s_])*k
        var.append(sub(field_at(cw.reshape(H,W),sw.reshape(H,W,R),rmap)[cells],wgt));vnames.append('equal_sources')
        var.append(sub(Fc,1.));vnames.append('unweighted_directions')
        Hv=[field_at(half_count[p].reshape(H,W),np.asarray(half_sums[p]).reshape(H,W,R),rmap)[cells] for p in (0,1)]
        Ac=A.tocoo();pa=Ac.row;pb=Ac.col;keep=pa<pb;pa=pa[keep];pb=pb[keep];dX=np.linalg.norm(X[pa]-X[pb],axis=1);observed=count[cells]>0;extra={}
        for K in k_all:
            l=labs[K];nk=np.bincount(l,minlength=K);imgs=np.bincount(l,weights=count[cells],minlength=K);diff=l[pa]!=l[pb];bnd=dX[diff];within=dX[~diff];wm=max(within.mean(),1e-12) if (~diff).any() else 1e-12
            rec=dict(support_level=n,K=K,lattice_components=n_components,cells=int(nc),cells_min=int(nk.min()),images_min=float(imgs.min()),images_median=float(np.median(imgs)),
                     sharpness=float(bnd.mean()/wm) if diff.any() else np.nan,resolution_cells_median=float(np.median(rmap[cells])))
            if K in k_maps:
                def match(lv):
                    okv=lv>=0;bm=S.best_match_map(l[okv],lv[okv]) if okv.any() else np.zeros(K,np.int64);bm=np.concatenate([bm,np.zeros(K-len(bm),np.int64)]);return ((lv!=bm[l])|~okv).astype(np.float64)
                stab=1-np.mean([match(r_[K]) for r_ in rep],0);fam={'holdout':[],'equal_sources':[],'unweighted_directions':[]}
                for v_,vn in zip(var,vnames):fam['holdout' if vn.startswith('holdout_') else vn].append(match(v_[K]))
                sens=np.mean(fam['holdout'],0);sens_rw=np.mean(fam['equal_sources'],0);sens_dw=np.mean(fam['unweighted_directions'],0)
                edge_sum=np.bincount(np.concatenate([pa[diff],pb[diff]]),weights=np.concatenate([bnd,bnd]),minlength=nc);edge_n=np.bincount(np.concatenate([pa[diff],pb[diff]]),minlength=nc)
                cell_sharp=np.full(nc,np.nan);cell_sharp[edge_n>0]=edge_sum[edge_n>0]/edge_n[edge_n>0]/wm
                prof=np.stack([np.nanmean(Fc[l==k],0) for k in range(K)]);zs=(prof-mu)/np.maximum(sd,1e-12)
                pA=np.stack([np.nanmean(Hv[0][l==k],0) for k in range(K)]);pB=np.stack([np.nanmean(Hv[1][l==k],0) for k in range(K)]);zA=(pA-mu)/np.maximum(sd,1e-12);zB=(pB-mu)/np.maximum(sd,1e-12)
                agree=np.array([float(np.corrcoef(zA[k],zB[k])[0,1]) if np.isfinite(zA[k]).all() and np.isfinite(zB[k]).all() and zA[k].std()>0 and zB[k].std()>0 else np.nan for k in range(K)])
                src_reg=np.stack([src_count[:,cells][:,l==k].sum(1) for k in range(K)]);src_share=src_reg/np.maximum(src_reg.sum(1,keepdims=True),1);dom=src_share.argmax(1)
                per=pd.DataFrame(dict(support_level=n,K=K,region=np.arange(K),cells=nk,images=imgs,resolution_cells_median=[float(np.median(rmap[cells][l==k])) for k in range(K)],
                    stability=np.bincount(l,weights=stab,minlength=K)/np.maximum(nk,1),capture_sensitivity=np.bincount(l,weights=sens,minlength=K)/np.maximum(nk,1),
                    source_reweight_sensitivity=np.bincount(l,weights=sens_rw,minlength=K)/np.maximum(nk,1),direction_weighting_sensitivity=np.bincount(l,weights=sens_dw,minlength=K)/np.maximum(nk,1),
                    observed_cells_share=np.bincount(l,weights=observed.astype(np.float64),minlength=K)/np.maximum(nk,1),
                    boundary_sharpness=[float(np.nanmean(cell_sharp[l==k])) if np.isfinite(cell_sharp[l==k]).any() else np.nan for k in range(K)],profile_split_half_r=agree,
                    dominant_source=[sources[i] for i in dom],dominant_source_share=src_share[np.arange(K),dom],dominant_source_corpus_share=corpus_share[dom],
                    top_directions_by_abs_z=[' '.join(f'd{d+1}:{zs[k,d]:+.2f}' for d in np.argsort(-np.abs(zs[k]))[:10]) for k in range(K)]))
                per.to_parquet(out/f'n{n:05d}_K{K:03d}.parquet',index=False);np.save(out/f'n{n:05d}_K{K:03d}_z.npy',zs.astype(np.float32))
                extra[f'stability_K{K}']=stab;extra[f'sensitivity_K{K}']=sens;extra[f'sensitivity_reweight_K{K}']=sens_rw;extra[f'sensitivity_dirweight_K{K}']=sens_dw;extra[f'cell_sharpness_K{K}']=cell_sharp
                rec.update(stability_mean=float(np.average(per.stability,weights=nk)),capture_sensitivity_mean=float(np.average(per.capture_sensitivity,weights=nk)),
                           source_reweight_sensitivity_mean=float(np.average(per.source_reweight_sensitivity,weights=nk)),direction_weighting_sensitivity_mean=float(np.average(per.direction_weighting_sensitivity,weights=nk)),
                           observed_cells_share=float(observed.mean()),profile_split_half_r_median=float(np.nanmedian(agree)),dominant_source_share_median=float(np.median(per.dominant_source_share)))
            rows.append(rec)
        np.savez(out/f'n{n:05d}_labels.npz',cells=cells,K=np.array(k_all),labels=np.stack([labs[K] for K in k_all]),resolution=rmap[cells],support=cnt[cells],observed=observed,variant_names=np.array(vnames),**extra)
        pd.DataFrame([r_ for r_ in rows if r_['support_level']==n]).to_parquet(out/f'n{n:05d}_levels.parquet',index=False)
        print(tag,'level',n,'cells',nc,'components',n_components,f'{time.time()-t0:.0f}s',flush=True)
    lv=pd.concat([pd.read_parquet(out/f'n{n:05d}_levels.parquet') for n in levels if (out/f'n{n:05d}_levels.parquet').exists()]);lv.to_parquet(out/'levels.parquet',index=False)

def national():
    L=np.load(OUT/'lattice_national.npz',allow_pickle=True);H=int(L['H']);W=int(L['W']);ld=lambda n_:np.load(OUT/'store'/n_,mmap_mode='r')
    regions_for('national',H,W,np.load(OUT/'store'/'count.npy'),ld('sums.npy'),np.load(OUT/'store'/'source_count.npy'),ld('source_sums.npy'),np.load(OUT/'store'/'half_count.npy'),ld('half_sums.npy'),
                np.load(OUT/'store'/'boot_count.npy'),ld('boot_sums.npy'),list(L['sources']),L['corpus_mu'],L['corpus_sd'],L['eigenvalues'],R_MAX_NAT,LEVELS,K_ALL,K_MAPS,10)
    M.save(OUT/'national_complete.json',dict(complete=True,levels=LEVELS,r_max_cells=R_MAX_NAT,cell_m=NAT_CELL,script_sha256=M.sha(__file__)));print('national complete',flush=True)

def select_windows(count,H,W):
    """The densest N_WINDOWS non-overlapping WIN_KM windows by image count (500-m lattice)."""
    s=sat(count.reshape(H,W));r=int(WIN_KM*1000/NAT_CELL)//2;c=box_sum(s,r);picks=[]
    flat=np.argsort(-c.ravel())
    for f in flat:
        i,j=divmod(int(f),W)
        if all(abs(i-pi)>2*r or abs(j-pj)>2*r for pi,pj,_ in picks):picks.append((i,j,float(c[i,j])))
        if len(picks)==N_WINDOWS:break
    return [dict(window=k,center_e_km=E0+(j+0.5)*NAT_CELL/1000,center_n_km=N0+(i+0.5)*NAT_CELL/1000,images=n) for k,(i,j,n) in enumerate(picks)]

def windows():
    import pandas as pd
    L=np.load(OUT/'lattice_national.npz',allow_pickle=True);H=int(L['H']);W=int(L['W']);count=np.load(OUT/'store'/'count.npy');sources=list(L['sources'])
    wins=select_windows(count,H,W);M.save(OUT/'windows.json',dict(windows=wins,size_km=WIN_KM,pad_km=WIN_PAD_KM,cell_m=WIN_CELL,note='densest support peaks; inspection contexts, not classes'))
    xy,srcs,src_code,mean,okrow,lam=load();mu=L['corpus_mu'];sd=L['corpus_sd'];rng=np.random.default_rng(SEED)
    for w in wins:
        tag=f"window_{w['window']:02d}"
        if (OUT/tag/'levels.parquet').exists():continue
        half_km=WIN_KM/2+WIN_PAD_KM;x0=(w['center_e_km']-half_km)*1000;y0=(w['center_n_km']-half_km)*1000;side=int(round(2*half_km*1000/WIN_CELL));Hw=Ww=side
        inside=okrow&(xy[:,0]>=x0)&(xy[:,0]<x0+side*WIN_CELL)&(xy[:,1]>=y0)&(xy[:,1]<y0+side*WIN_CELL);idx=np.flatnonzero(inside)
        sc=np.asarray(mean[idx],np.float32);xyw=xy[idx];srcw=src_code[idx];okw=np.ones(len(idx),bool)
        c,su=bin_to(xyw,sc,WIN_CELL,Hw,Ww,x0,y0,valid=okw)
        Sn=len(sources);scnt=np.zeros((Sn,Hw*Ww));ssum=np.zeros((Sn,Hw*Ww,R),np.float32)
        for s_ in range(Sn):c_,su_=bin_to(xyw,sc,WIN_CELL,Hw,Ww,x0,y0,valid=okw&(srcw==s_));scnt[s_]=c_;ssum[s_]=su_
        bx=np.floor(xyw[:,0]/500).astype(np.int64);by=np.floor(xyw[:,1]/500).astype(np.int64);ub,binv=np.unique(bx*100000+by,return_inverse=True)
        hc=np.zeros((2,Hw*Ww));hs=np.zeros((2,Hw*Ww,R),np.float32)
        for p_ in (0,1):c_,su_=bin_to(xyw,sc,WIN_CELL,Hw,Ww,x0,y0,valid=okw&(binv%2==p_));hc[p_]=c_;hs[p_]=su_
        bc=np.zeros((BOOT,Hw*Ww));bs=np.zeros((BOOT,Hw*Ww,R),np.float32)
        for r in range(BOOT):
            if BOOT_WEIGHTING=='bayesian_positive':
                mult=rng.exponential(size=len(ub));mult/=mult.mean()
            else:
                mult=np.bincount(rng.integers(0,len(ub),len(ub)),minlength=len(ub)).astype(np.float64)
            c_,su_=bin_to(xyw,sc,WIN_CELL,Hw,Ww,x0,y0,weights=mult[binv],valid=okw);bc[r]=c_;bs[r]=su_
        (OUT/tag).mkdir(parents=True,exist_ok=True);np.savez(OUT/tag/'lattice.npz',H=Hw,W=Ww,cell=WIN_CELL,x0=x0,y0=y0,count=c,images_in_padded_window=int(len(idx)),window=w['window'],center_e_km=w['center_e_km'],center_n_km=w['center_n_km'],images=w['images'])
        regions_for(tag,Hw,Ww,c,su,scnt,ssum,hc,hs,bc,bs,sources,mu,sd,lam,R_MAX_WIN,WINDOW_LEVELS,K_ALL_WIN,K_MAPS_WIN,5)
        print('window',w['window'],'images',len(idx),'done',flush=True)
    M.save(OUT/'windows_complete.json',dict(complete=True,windows=len(wins),levels=WINDOW_LEVELS,script_sha256=M.sha(__file__)));print('windows complete',flush=True)

def _sheet(tag,H,W,extent,levels,k_maps,cell_m):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    out=OUT/tag;(out/'maps').mkdir(exist_ok=True)
    for n in levels:
        f=out/f'n{n:05d}_labels.npz'
        if not f.exists():continue
        z=np.load(f);cells=z['cells'];Ks=list(z['K'])
        for K in k_maps:
            if f'stability_K{K}' not in z.files:continue
            l=z['labels'][Ks.index(K)];fig,axs=plt.subplots(2,4,figsize=(22,9));axs=axs.ravel()
            def mp(ax,vals,cmap,title,vmin=None,vmax=None,cat=False):
                img=np.full(H*W,np.nan);img[cells]=vals;img=img.reshape(H,W)
                if cat:
                    rr=np.random.default_rng(1);cols=rr.random((int(np.nanmax(vals))+1,3))*0.8+0.15;rgb=np.ones((H,W,3));okm=np.isfinite(img);rgb[okm]=cols[img[okm].astype(int)];rgb[~okm]=0.92;ax.imshow(rgb,origin='lower',extent=extent,interpolation='nearest')
                else:ax.imshow(img,origin='lower',extent=extent,cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest')
                ax.set_title(title,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
            mp(axs[0],l,None,f'{tag}: support {n} images, K={K}',cat=True);mp(axs[1],z[f'stability_K{K}'],'viridis','stability (block bootstrap, 20)',0,1)
            mp(axs[2],z[f'sensitivity_K{K}'],'magma','source-removal sensitivity',0,1);mp(axs[3],z[f'sensitivity_reweight_K{K}'],'magma','source re-weighting sensitivity',0,1)
            mp(axs[4],z[f'sensitivity_dirweight_K{K}'],'magma','direction-weighting sensitivity',0,1);mp(axs[5],z[f'cell_sharpness_K{K}'],'cividis','boundary sharpness',0,np.nanpercentile(z[f'cell_sharpness_K{K}'],98))
            mp(axs[6],np.log2(2*z['resolution'].astype(float)+1)+np.log2(cell_m/100),'Greys',f'local resolution log2(window side / 100 m)',0,None);mp(axs[7],z['observed'].astype(float),'Greys','observed (cells with photographs) vs smoothed-only',0,1)
            fig.tight_layout();fig.savefig(out/'maps'/f'n{n:05d}_K{K:03d}.png',dpi=100);plt.close(fig)

def render():
    import pandas as pd
    L=np.load(OUT/'lattice_national.npz',allow_pickle=True);H=int(L['H']);W=int(L['W'])
    _sheet('national',H,W,[E0,E1,N0,N1],LEVELS,K_MAPS,NAT_CELL)
    wins=json.loads((OUT/'windows.json').read_text())['windows'] if (OUT/'windows.json').exists() else []
    for w in wins:
        tag=f"window_{w['window']:02d}";lz=np.load(OUT/tag/'lattice.npz',allow_pickle=True);Hw=int(lz['H']);Ww=int(lz['W']);x0=float(lz['x0'])/1000;y0=float(lz['y0'])/1000
        _sheet(tag,Hw,Ww,[x0,x0+Ww*WIN_CELL/1000,y0,y0+Hw*WIN_CELL/1000],WINDOW_LEVELS,K_MAPS_WIN,WIN_CELL)
    html=['<html><head><meta charset="utf-8"><title>support-adaptive regions</title><style>body{font-family:sans-serif;background:#111;color:#ddd} td,th{padding:2px 6px;font-size:12px} img{display:block}</style></head><body>',
          '<h1>Regions at support-adaptive resolution: national (500-m lattice) and inspection windows (100-m lattice)</h1><p>The scale ladder is in images per estimate (30, 100, 300, 1,000, 3,000, 10,000); each cell uses the smallest centred window holding that many photographs, so resolution follows support. Every level and K is reported; nothing is selected. Windows are the densest support peaks, contexts for inspection only.</p>']
    for tag in ['national']+[f"window_{w['window']:02d}" for w in wins]:
        lvp=OUT/tag/'levels.parquet'
        if not lvp.exists():continue
        lv=pd.read_parquet(lvp);km=K_MAPS if tag=='national' else K_MAPS_WIN;html.append(f'<h2>{tag}</h2>')
        if tag!='national':w=[x for x in wins if f"window_{x['window']:02d}"==tag][0];html.append(f"<p>centre E {w['center_e_km']:.1f} km, N {w['center_n_km']:.1f} km (LV95), {int(w['images']):,} photographs in the 15-km window</p>")
        html.append('<table border=1 style="border-collapse:collapse"><tr><th>support level</th><th>K</th><th>cells</th><th>median resolution (cells)</th><th>sharpness</th><th>stability</th><th>source-removal</th><th>source re-weight</th><th>direction-weight</th><th>observed cells</th><th>profile r</th></tr>')
        for r_ in lv[lv.K.isin(km)].itertuples():html.append(f'<tr><td>{r_.support_level}</td><td>{r_.K}</td><td>{r_.cells}</td><td>{r_.resolution_cells_median:.0f}</td><td>{r_.sharpness:.2f}</td><td>{r_.stability_mean:.2f}</td><td>{r_.capture_sensitivity_mean:.2f}</td><td>{r_.source_reweight_sensitivity_mean:.2f}</td><td>{r_.direction_weighting_sensitivity_mean:.2f}</td><td>{r_.observed_cells_share:.2f}</td><td>{r_.profile_split_half_r_median:.2f}</td></tr>')
        html.append('</table>')
        for f in sorted((OUT/tag/'maps').glob('*.png')):html.append(f'<img src="{tag}/maps/{f.name}" width="1400">')
    html.append('</body></html>');(OUT/'index.html').write_text('\n'.join(html));M.save(OUT/'render_complete.json',dict(complete=True,script_sha256=M.sha(__file__)));print('render complete',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','bin','national','windows','render']);a=ap.parse_args()
    dict(battery=battery,bin=bin_national,national=national,windows=windows,render=render)[a.mode]()
