#!/usr/bin/env python3
"""External-evidence tests of the visual instrument against spatial reference layers (user directive 2026-09-27 17:11;
registration v2/external_evidence_registration_20260927.md). One layer at a time, kept separate.

assign : rasterize a layer's categories on a 100-m EPSG:2056 grid (bitmask per cell, overlaps preserved), look up every
         eligible image (15.9 M) and every 1-km cell centre; save per-image and per-cell memberships.
tests  : Q1 correspondence (our regions / communities / axes vs categories), Q2 held-out explained variation both ways
         against a spatial baseline, Q3 boundary effects vs matched nearby pairs, Q4 within-category reproducible structure.
         10-km spatial blocks: 5-fold block cross-validation; 5-km block bootstrap for intervals; area-weighted (1-km cells)
         and capture-weighted (images) reported side by side.
render : maps, photographs (release parents on disk), per-layer page.
Modes: battery | assign --layer NAME | tests --layer NAME | render --layer NAME | index
"""
import argparse,json,os,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
import sparse_atom_full_gram as G
import spatial_field_regions as S
OUT=G.OUT/'external_evidence';GEO=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry'
SCORES=Path('/media/jubooz/DISK_2/v2_sparse_atom_token_scores_20260925')
R=256;CELL=100.;E0,E1,N0,N1=S.E0,S.E1,S.N0,S.N1;BLOCK_KM=10;BOOT_KM=5;NBOOT=200;SEED=20260927;FOLDS=5
MAXCAT=63                      # bitmask categories per layer (bit 63 reserved)

def spec(layer):
    return json.loads((OUT/'layers.json').read_text())['layers'][layer]

# ------------------------------------------------------------------------------------------------ assign
def rasterize(layer):
    """Bitmask grid (H x W uint64) at 100 m: bit k set where category k covers the cell; a coverage bit (63) marks the
    layer's mapped extent (union of polygons); categories beyond 63 are refused."""
    import geopandas as gpd,rasterio
    from rasterio import features
    sp=spec(layer);g=gpd.read_parquet(sp['path']) if sp['path'].endswith('.parquet') else (gpd.read_file(sp['path'],layer=sp.get('gpkg_layer')) if sp.get('gpkg_layer') else gpd.read_file(sp['path']))
    if g.crs is None or g.crs.to_epsg()!=2056:g=g.to_crs(2056)
    field=sp['category_field'];g=g[g[field].notna()].copy();cats=sorted(g[field].astype(str).unique());assert len(cats)<=MAXCAT,len(cats)
    H,W=int((N1-N0)*1000/CELL),int((E1-E0)*1000/CELL);tr=rasterio.transform.from_origin(E0*1000,N1*1000,CELL,CELL)
    mask=np.zeros((H,W),np.uint64)
    for k,c in enumerate(cats):
        shapes=[(geom,1) for geom in g.loc[g[field].astype(str)==c,'geometry'] if geom is not None and not geom.is_empty]
        r=features.rasterize(shapes,out_shape=(H,W),transform=tr,fill=0,dtype='uint8',all_touched=False)
        mask|=(r.astype(np.uint64)<<np.uint64(k))
    cov=features.rasterize([(geom,1) for geom in g.geometry if geom is not None and not geom.is_empty],out_shape=(H,W),transform=tr,fill=0,dtype='uint8')
    mask|=(cov.astype(np.uint64)<<np.uint64(63))
    mask=mask[::-1]                       # row 0 = south, like the 1-km lattice
    return mask,cats,g

def assign(layer):
    (OUT/layer).mkdir(parents=True,exist_ok=True);t0=time.time();mask,cats,g=rasterize(layer);H,W=mask.shape
    import pyarrow.parquet as pq
    man=pq.read_table(GEO/'manifest.parquet',columns=['lv95_easting','lv95_northing']).to_pandas()
    x=man.lv95_easting.to_numpy(np.float64);y=man.lv95_northing.to_numpy(np.float64)
    ix=np.floor((x-E0*1000)/CELL).astype(np.int64);iy=np.floor((y-N0*1000)/CELL).astype(np.int64);ok=(ix>=0)&(ix<W)&(iy>=0)&(iy<H)
    img=np.zeros(len(man),np.uint64);img[ok]=mask[iy[ok],ix[ok]]
    # 1-km cells (the regionalization lattice): membership of the cell centre; also the share of each category among the 100 sub-cells
    Hk,Wk=(N1-N0,E1-E0)
    cc=np.zeros(Hk*Wk,np.uint64);share=np.zeros((Hk*Wk,len(cats)),np.float32)
    m=mask.reshape(Hk,10,Wk,10)
    for k in range(len(cats)):share[:,k]=((m>>np.uint64(k))&np.uint64(1)).astype(np.float32).mean(axis=(1,3)).ravel()
    cc=mask[5::10,5::10].ravel()
    covered_img=int(((img>>np.uint64(63))&np.uint64(1)).sum());n_img_by_cat=[int(((img>>np.uint64(k))&np.uint64(1)).sum()) for k in range(len(cats))]
    multi=int(sum(((img>>np.uint64(k))&np.uint64(1)) for k in range(len(cats)))[ok].max())
    np.savez(OUT/layer/'membership.npz',image_bits=img,cell_bits=cc,cell_share=share,categories=np.array(cats,dtype=object),H=Hk,W=Wk)
    M.save(OUT/layer/'assign.json',dict(complete=True,layer=layer,categories=cats,n_categories=len(cats),images_in_lattice=int(ok.sum()),images_covered=covered_img,images_by_category=dict(zip(cats,n_img_by_cat)),
        max_memberships_per_image=multi,overlapping=bool(multi>1),crs='EPSG:2056',cell_m=CELL,polygons=int(len(g)),seconds=time.time()-t0,spec=spec(layer)))
    print('assigned',layer,len(cats),'categories, covered images',covered_img,'max memberships',multi,f'{time.time()-t0:.0f}s',flush=True)

# ------------------------------------------------------------------------------------------------ helpers
def blocks_of(x,y,km):return (np.floor(x/(km*1000)).astype(np.int64)*100000+np.floor(y/(km*1000)).astype(np.int64))

def fold_of(block_ids,rng):
    ub=np.unique(block_ids);perm=rng.permutation(len(ub));f=np.empty(len(ub),np.int8);f[perm]=np.arange(len(ub))%FOLDS
    return f[np.searchsorted(ub,block_ids)]

def weighted_r2(Y,P,w):
    """Fraction of (weighted) variance of Y explained by predictions P (both n x d), 1 - SSres/SStot."""
    w=w/w.sum();mu=(w[:,None]*Y).sum(0);sst=(w[:,None]*(Y-mu)**2).sum();ssr=(w[:,None]*(Y-P)**2).sum();return float(1-ssr/max(sst,1e-12))

def block_boot_ci(stat_fn,blocks,rng,n=NBOOT):
    ub,inv=np.unique(blocks,return_inverse=True);vals=[]
    for _ in range(n):
        wb=np.bincount(rng.integers(0,len(ub),len(ub)),minlength=len(ub)).astype(float);vals.append(stat_fn(wb[inv]))
    return float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))

def ami(a,b,w=None):
    from sklearn.metrics import adjusted_mutual_info_score
    if w is None:return float(adjusted_mutual_info_score(a,b))
    # weighted AMI via resampling proportional to weights (cells weighted by images) – approximate; used for capture weighting
    rng=np.random.default_rng(0);idx=rng.choice(len(a),size=min(len(a),200000),p=w/w.sum());return float(adjusted_mutual_info_score(a[idx],b[idx]))

def cramers_v(a,b,w=None):
    ua,ia=np.unique(a,return_inverse=True);ub,ib=np.unique(b,return_inverse=True);C=np.zeros((len(ua),len(ub)));np.add.at(C,(ia,ib),1 if w is None else w)
    n=C.sum();E=np.outer(C.sum(1),C.sum(0))/max(n,1e-12);chi=((C-E)**2/np.maximum(E,1e-12)).sum();return float(np.sqrt(chi/max(n,1e-12)/max(min(len(ua),len(ub))-1,1)))

# ------------------------------------------------------------------------------------------------ tests
def load_visual():
    """Per-cell (1-km, observed cells) mean direction scores from the release binning store (same lattice as the
    regionalization: row-major iy*W+ix, W = 351, origin E 2483 / N 1072 km); cells with >= 20 images; sqrt-eigenvalue weights."""
    F=G.OUT/'spatial_regions/fields';count=np.load(F/'count.npy');sums=np.load(F/'sums.npy',mmap_mode='r')
    cid=np.flatnonzero(count>=20);cn=count[cid];cm=(np.asarray(sums[cid],np.float64)/cn[:,None]).astype(np.float32)
    L=np.load(F/'lattice.npz',allow_pickle=True);lam=L['eigenvalues'][:R];wgt=np.sqrt(np.maximum(lam,0)).astype(np.float32)
    return cm,cid,cn,wgt

def cell_xy(cid,W=E1-E0):
    iy,ix=np.divmod(cid,W);return (E0+ix+0.5)*1000,(N0+iy+0.5)*1000

def tests(layer):
    rng=np.random.default_rng(SEED);t0=time.time();sp=spec(layer);mb=np.load(OUT/layer/'membership.npz',allow_pickle=True);cats=list(mb['categories']);K=len(cats)
    cm,cid,cn,wgt=load_visual();bits=mb['cell_bits'][cid];covered=((bits>>np.uint64(63))&np.uint64(1)).astype(bool);share=mb['cell_share'][cid]
    keep=covered&(cn>=20)&np.isfinite(cm).all(1);cm=cm[keep];cid=cid[keep];cn=cn[keep];bits=bits[keep];share=share[keep];X=cm*wgt
    x,y=cell_xy(cid);b10=blocks_of(x,y,BLOCK_KM);b5=blocks_of(x,y,BOOT_KM);fold=fold_of(b10,rng)
    memb=np.stack([((bits>>np.uint64(k))&np.uint64(1)).astype(np.float32) for k in range(K)],1)      # cell-centre memberships (multi-hot)
    primary=np.where(memb.sum(1)>0,memb.argmax(1),-1);multi=memb.sum(1)>1
    res=dict(layer=layer,categories=cats,cells=int(len(cid)),images_in_cells=int(cn.sum()),cells_multi_membership_share=float(multi.mean()),category_cells=memb.sum(0).astype(int).tolist(),category_images=(memb*cn[:,None]).sum(0).astype(int).tolist(),blocks_10km=int(len(np.unique(b10))))
    # ---------------- Q1: correspondence with our regions (1-km ladder, 256 directions) and continuous axes
    q1=[]
    for h in (2,5,10,20):
        z=np.load(G.OUT/'spatial_regions/regions'/f'h{h:02d}_labels.npz');cells_r=z['cells'];Ks=list(z['K']);pos=np.searchsorted(cells_r,cid);ok=(pos<len(cells_r))&(cells_r[np.minimum(pos,len(cells_r)-1)]==cid)
        for Kc in (5,10,20,50):
            lab=z['labels'][Ks.index(Kc)][pos[ok]];pr=primary[ok];m=pr>=0
            a=ami(lab[m],pr[m]);ac=ami(lab[m],pr[m],w=cn[ok][m]);v=cramers_v(lab[m],pr[m]);lo,hi=block_boot_ci(lambda wb:cramers_v(lab[m],pr[m],w=wb[ok][m]),b5,rng,n=100)
            # best-match purity: for each reference category, the share of its cells inside its best-matching region
            C=np.zeros((Kc,K));np.add.at(C,(lab[m],pr[m]),1);purity=(C.max(0)/np.maximum(C.sum(0),1))
            q1.append(dict(h_km=h,K=Kc,ami_area=a,ami_capture=ac,cramers_v_area=v,cramers_v_ci=[lo,hi],category_best_match_purity=dict(zip(cats,np.round(purity,3).tolist()))))
    # axes: per-category z-profiles of the 256 directions, area- and capture-weighted, with block-bootstrap intervals on the top |z| entries
    mu=cm.mean(0);sd=cm.std(0)+1e-9;prof=[]
    for k in range(K):
        mk=memb[:,k]>0
        if mk.sum()<20:prof.append(dict(category=cats[k],cells=int(mk.sum())));continue
        za=(cm[mk].mean(0)-mu)/sd;zc=((cm[mk]*cn[mk,None]).sum(0)/cn[mk].sum()-mu)/sd;top=np.argsort(-np.abs(za))[:8]
        cis={}
        for d in top[:4]:
            lo,hi=block_boot_ci(lambda wb:float(((cm[mk,d]*wb[mk]).sum()/max(wb[mk].sum(),1e-9)-mu[d])/sd[d]),b5,rng,n=100);cis[f'd{d+1}']=[round(lo,2),round(hi,2)]
        prof.append(dict(category=cats[k],cells=int(mk.sum()),images=int(cn[mk].sum()),top_directions_area=' '.join(f'd{d+1}:{za[d]:+.2f}' for d in top),top_directions_capture=' '.join(f'd{d+1}:{zc[d]:+.2f}' for d in top),ci_top4=cis))
    res['q1_regions']=q1;res['q1_axis_profiles']=prof
    # ---------------- Q2: held-out explained variation (5-fold 10-km block CV), reference vs spatial baseline vs both; and category prediction from the visual profile
    def spatial_pred(Xtr,xtr,ytr,xte,yte,h=5000.):
        from scipy.spatial import cKDTree
        tr=cKDTree(np.c_[xtr,ytr]);P=np.zeros((len(xte),Xtr.shape[1]),np.float32)
        for a in range(0,len(xte),20000):
            e=min(a+20000,len(xte));d,i=tr.query(np.c_[xte[a:e],yte[a:e]],k=32,distance_upper_bound=4*h);wv=np.exp(-0.5*(d/h)**2);wv[~np.isfinite(d)]=0;i=np.minimum(i,len(Xtr)-1)
            P[a:e]=(wv[:,:,None]*Xtr[i]).sum(1)/np.maximum(wv.sum(1),1e-9)[:,None]
        return P
    Pref=np.zeros_like(X);Psp=np.zeros_like(X);Pboth=np.zeros_like(X);pred_cat=np.full(len(X),-1);pred_cat_sp=np.full(len(X),-1)
    for f in range(FOLDS):
        te=fold==f;tr=~te
        # reference: category means on training cells (multi-hot least squares so overlapping memberships are honoured)
        A=np.c_[memb[tr],np.ones(tr.sum())];coef,*_=np.linalg.lstsq(A,X[tr],rcond=None);Pref[te]=np.c_[memb[te],np.ones(te.sum())]@coef
        Psp[te]=spatial_pred(X[tr],x[tr],y[tr],x[te],y[te])
        A2=np.c_[memb[tr],np.ones(tr.sum()),Psp[tr] if False else spatial_pred(X[tr],x[tr],y[tr],x[tr],y[tr])];coef2,*_=np.linalg.lstsq(A2,X[tr],rcond=None);Pboth[te]=np.c_[memb[te],np.ones(te.sum()),Psp[te]]@coef2
        # inverse: nearest class centroid in the weighted direction space, vs spatial neighbour vote
        m=tr&(primary>=0);cent=np.stack([X[m&(primary==k)].mean(0) if (m&(primary==k)).sum()>0 else np.full(R,np.inf) for k in range(K)])
        d=((X[te][:,None,:]-cent[None])**2).sum(2);pred_cat[te]=d.argmin(1)
        from scipy.spatial import cKDTree
        t_=cKDTree(np.c_[x[m],y[m]]);_,i=t_.query(np.c_[x[te],y[te]],k=16);votes=primary[m][i];pred_cat_sp[te]=np.array([np.bincount(v,minlength=K).argmax() for v in votes])
    w_area=np.ones(len(X));w_cap=cn.astype(float)
    q2=dict(r2_reference_area=weighted_r2(X,Pref,w_area),r2_reference_capture=weighted_r2(X,Pref,w_cap),r2_spatial_area=weighted_r2(X,Psp,w_area),r2_spatial_capture=weighted_r2(X,Psp,w_cap),r2_both_area=weighted_r2(X,Pboth,w_area),r2_both_capture=weighted_r2(X,Pboth,w_cap))
    q2['r2_reference_ci_area']=list(block_boot_ci(lambda wb:weighted_r2(X,Pref,wb),b5,rng,n=100));q2['r2_both_minus_spatial_area']=q2['r2_both_area']-q2['r2_spatial_area']
    mm=primary>=0;from sklearn.metrics import balanced_accuracy_score,f1_score
    q2.update(category_prediction_balanced_accuracy=float(balanced_accuracy_score(primary[mm],pred_cat[mm])),category_prediction_macro_f1=float(f1_score(primary[mm],pred_cat[mm],average='macro')),
              spatial_vote_balanced_accuracy=float(balanced_accuracy_score(primary[mm],pred_cat_sp[mm])),chance_balanced_accuracy=1/K,
              per_category_recall=dict(zip(cats,[round(float(((pred_cat==k)&(primary==k)).sum()/max((primary==k).sum(),1)),3) for k in range(K)])))
    res['q2']=q2
    # ---------------- Q3: boundary effects — visual distance between 1-km cell pairs 1–2 km apart, across vs within category, matched on separation
    from scipy.spatial import cKDTree
    tree=cKDTree(np.c_[x,y]);pairs=tree.query_pairs(r=2100.,output_type='ndarray');pairs=pairs[np.hypot(x[pairs[:,0]]-x[pairs[:,1]],y[pairs[:,0]]-y[pairs[:,1]])>=900]
    dv=np.linalg.norm(X[pairs[:,0]]-X[pairs[:,1]],axis=1);sep=np.round(np.hypot(x[pairs[:,0]]-x[pairs[:,1]],y[pairs[:,0]]-y[pairs[:,1]])/500)*500
    pa=primary[pairs[:,0]];pb=primary[pairs[:,1]];valid=(pa>=0)&(pb>=0);across=valid&(pa!=pb);within=valid&(pa==pb)
    def ratio(wb):
        num=den=0.;
        for s_ in np.unique(sep):
            ma=across&(sep==s_);mw=within&(sep==s_)
            if ma.sum()>=20 and mw.sum()>=20:
                wa=wb[pairs[ma,0]]*wb[pairs[ma,1]];ww=wb[pairs[mw,0]]*wb[pairs[mw,1]];num+=(dv[ma]*wa).sum()/max(wa.sum(),1e-9)*ma.sum();den+=(dv[mw]*ww).sum()/max(ww.sum(),1e-9)*ma.sum()
        return num/max(den,1e-9)
    r=ratio(np.ones(len(X)));lo,hi=block_boot_ci(ratio,b5,rng,n=100)
    percat={}
    for k in range(K):
        mk=across&((pa==k)|(pb==k));mw=within&(pa==k)
        if mk.sum()>=50 and mw.sum()>=50:percat[cats[k]]=round(float(dv[mk].mean()/dv[mw].mean()),3)
    res['q3']=dict(pairs_across=int(across.sum()),pairs_within=int(within.sum()),boundary_to_within_ratio=r,ci=[lo,hi],per_category_ratio=percat,note='visual distance (sqrt-eigenvalue weighted 256-d cell means) of 1-km cell pairs 0.9–2.1 km apart, across a category boundary vs within one category, matched on separation')
    # ---------------- Q4: within-category structure — residual after the category means, and reproducible within-category directions (split-half by 10-km block parity)
    q4=[]
    resid=X-Pref
    for k in range(K):
        mk=memb[:,k]>0
        if mk.sum()<200:q4.append(dict(category=cats[k],cells=int(mk.sum()),note='fewer than 200 cells'));continue
        Xk=X[mk]-X[mk].mean(0);hA=(b10[mk]%2==0);hB=~hA
        if hA.sum()<50 or hB.sum()<50:q4.append(dict(category=cats[k],cells=int(mk.sum()),note='one half too small'));continue
        ua,sa,va=np.linalg.svd(Xk[hA],full_matrices=False);ub_,sb,vb=np.linalg.svd(Xk[hB],full_matrices=False)
        from scipy.linalg import subspace_angles
        ang={f'k{kk}':float(np.degrees(np.median(subspace_angles(va[:kk].T,vb[:kk].T)))) for kk in (2,4,8)}
        ev=(sa**2/(sa**2).sum())[:8].round(3).tolist()
        # our regions inside the category: at h=5 km K=50, how many regions have >= 80 % of their cells in this category, and their sharpness
        z=np.load(G.OUT/'spatial_regions/regions/h05_labels.npz');cr=z['cells'];pos=np.searchsorted(cr,cid[mk]);ok=(pos<len(cr))&(cr[np.minimum(pos,len(cr)-1)]==cid[mk]);lab=z['labels'][list(z['K']).index(50)]
        inside=np.bincount(lab[pos[ok]],minlength=50);tot=np.bincount(lab,minlength=50);contained=int(((inside/np.maximum(tot,1))>=0.8).sum())
        q4.append(dict(category=cats[k],cells=int(mk.sum()),images=int(cn[mk].sum()),within_variance_share_of_total=float((Xk**2).sum()/max(((X-X.mean(0))**2).sum(),1e-12)),
            within_pca_explained_top8=ev,split_half_subspace_angle_deg_median=ang,our_regions_h5_K50_contained_80pct=contained))
    res['q4']=q4;res['seconds']=time.time()-t0;res['script_sha256']=M.sha(__file__)
    M.save(OUT/layer/'tests.json',res);print('tests',layer,'cells',len(cid),'Q2 r2 ref/spatial/both (area)',round(q2['r2_reference_area'],3),round(q2['r2_spatial_area'],3),round(q2['r2_both_area'],3),'Q3 ratio',round(r,3),f'{time.time()-t0:.0f}s',flush=True)

# ------------------------------------------------------------------------------------------------ render
def render(layer):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    res=json.loads((OUT/layer/'tests.json').read_text());mb=np.load(OUT/layer/'membership.npz',allow_pickle=True);cats=list(mb['categories']);K=len(cats);Hk,Wk=int(mb['H']),int(mb['W'])
    bits=mb['cell_bits'];memb=np.stack([((bits>>np.uint64(k))&np.uint64(1)) for k in range(K)],1).astype(float);primary=np.where(memb.sum(1)>0,memb.argmax(1),-1).astype(float);primary[primary<0]=np.nan
    (OUT/layer/'maps').mkdir(exist_ok=True);fig,axs=plt.subplots(1,3,figsize=(24,5.5))
    rr=np.random.default_rng(3);cols=rr.random((K,3))*0.8+0.15;rgb=np.ones((Hk*Wk,3));okm=np.isfinite(primary);rgb[okm]=cols[primary[okm].astype(int)];rgb[~okm]=0.92
    axs[0].imshow(rgb.reshape(Hk,Wk,3),origin='lower',extent=[E0,E1,N0,N1],interpolation='nearest');axs[0].set_title(f'{layer}: primary category ({K} categories; overlaps: {res["cells_multi_membership_share"]*100:.1f} % of cells)',fontsize=9)
    z=np.load(G.OUT/'spatial_regions/regions/h05_labels.npz');lab=z['labels'][list(z['K']).index(20)];img=np.full(Hk*Wk,np.nan);img[z['cells']]=lab
    rr2=np.random.default_rng(1);c2=rr2.random((20,3))*0.8+0.15;rgb2=np.ones((Hk*Wk,3));ok2=np.isfinite(img);rgb2[ok2]=c2[img[ok2].astype(int)];rgb2[~ok2]=0.92
    axs[1].imshow(rgb2.reshape(Hk,Wk,3),origin='lower',extent=[E0,E1,N0,N1],interpolation='nearest');axs[1].set_title('our regions, 5 km, K = 20 (256 directions)',fontsize=9)
    # disagreement: cells whose best-matched region (by category) differs from the region they are in
    pos=np.searchsorted(z['cells'],np.arange(Hk*Wk));okc=(pos<len(z['cells']))&(z['cells'][np.minimum(pos,len(z['cells'])-1)]==np.arange(Hk*Wk))
    l2=np.full(Hk*Wk,-1);l2[okc]=lab[pos[okc]];pr=np.where(np.isfinite(primary),primary,-1).astype(int);m=(l2>=0)&(pr>=0)
    C=np.zeros((20,K));np.add.at(C,(l2[m],pr[m]),1);best=C.argmax(0);dis=np.full(Hk*Wk,np.nan);dis[m]=(l2[m]!=best[pr[m]]).astype(float)
    axs[2].imshow(dis.reshape(Hk,Wk),origin='lower',extent=[E0,E1,N0,N1],cmap='Reds',vmin=0,vmax=1,interpolation='nearest');axs[2].set_title('cells outside their category\'s best-matching region',fontsize=9)
    for a in axs:a.set_xticks([]);a.set_yticks([])
    fig.tight_layout();fig.savefig(OUT/layer/'maps'/'overview.png',dpi=100);plt.close(fig)
    # photographs per category: from the release parents on disk (their positions), 6 interior + 6 near-boundary
    import pyarrow.parquet as pq
    par=pd.read_parquet(ROOT/'v2_data/caption_campaign/targeted/release_20260927/parents.parquet');man=pq.read_table(GEO/'manifest.parquet',columns=['global_index','lv95_easting','lv95_northing']).to_pandas().set_index('global_index')
    par=par.join(man,on='global_index');x=par.lv95_easting.to_numpy();y=par.lv95_northing.to_numpy();imgbits=mb['image_bits'][par.global_index.to_numpy()]
    pm=np.stack([((imgbits>>np.uint64(k))&np.uint64(1)) for k in range(K)],1).astype(bool);rng=np.random.default_rng(SEED);(OUT/layer/'photos').mkdir(exist_ok=True)
    from PIL import Image
    html=[f'<html><head><meta charset="utf-8"><title>{layer}</title><style>body{{font-family:sans-serif;background:#111;color:#ddd;max-width:1600px;margin:auto}} td,th{{padding:3px 8px;font-size:12px;border:1px solid #333}} table{{border-collapse:collapse}} .row{{display:flex;flex-wrap:wrap}} .card{{margin:3px;width:246px;font-size:11px}} img{{display:block}}</style></head><body>',
          f'<h1>{layer}</h1><p>{res["cells"]:,} observed 1-km cells ({res["images_in_cells"]:,} images) inside the layer\'s coverage; {res["blocks_10km"]} 10-km blocks; {len(cats)} categories; {res["cells_multi_membership_share"]*100:.1f} % of cells with more than one membership (kept as multi-hot). {spec(layer).get("note","")}</p>',
          '<img src="maps/overview.png" width="1500">',
          '<h2>Q2 held-out explained variation (5-fold 10-km block cross-validation)</h2><table><tr><th></th><th>area-weighted R²</th><th>capture-weighted R²</th></tr>'+
          f'<tr><td>reference categories</td><td>{res["q2"]["r2_reference_area"]:.3f} [{res["q2"]["r2_reference_ci_area"][0]:.3f}, {res["q2"]["r2_reference_ci_area"][1]:.3f}]</td><td>{res["q2"]["r2_reference_capture"]:.3f}</td></tr>'+
          f'<tr><td>spatial baseline (5-km Gaussian from training cells)</td><td>{res["q2"]["r2_spatial_area"]:.3f}</td><td>{res["q2"]["r2_spatial_capture"]:.3f}</td></tr>'+
          f'<tr><td>both</td><td>{res["q2"]["r2_both_area"]:.3f}</td><td>{res["q2"]["r2_both_capture"]:.3f}</td></tr></table>'+
          f'<p>Reference beyond the spatial baseline: {res["q2"]["r2_both_minus_spatial_area"]:+.3f}. Predicting the category from the visual profile in held-out blocks: balanced accuracy {res["q2"]["category_prediction_balanced_accuracy"]:.3f} (macro F1 {res["q2"]["category_prediction_macro_f1"]:.3f}) against a spatial neighbour vote {res["q2"]["spatial_vote_balanced_accuracy"]:.3f} and chance {res["q2"]["chance_balanced_accuracy"]:.3f}.</p>',
          f'<h2>Q3 boundary effect</h2><p>Visual distance across category boundaries / within categories at matched 1–2 km separation: {res["q3"]["boundary_to_within_ratio"]:.3f} [{res["q3"]["ci"][0]:.3f}, {res["q3"]["ci"][1]:.3f}] ({res["q3"]["pairs_across"]:,} across, {res["q3"]["pairs_within"]:,} within pairs). Per category: '+', '.join(f'{k} {v}' for k,v in res['q3']['per_category_ratio'].items())+'</p>',
          '<h2>Q1 correspondence with our regions</h2><table><tr><th>h km</th><th>K</th><th>AMI area</th><th>AMI capture</th><th>Cramér V [95 %]</th></tr>'+''.join(f'<tr><td>{q["h_km"]}</td><td>{q["K"]}</td><td>{q["ami_area"]:.3f}</td><td>{q["ami_capture"]:.3f}</td><td>{q["cramers_v_area"]:.3f} [{q["cramers_v_ci"][0]:.3f}, {q["cramers_v_ci"][1]:.3f}]</td></tr>' for q in res['q1_regions'])+'</table>',
          '<h2>Q1 / Q4 per category</h2><table><tr><th>category</th><th>cells</th><th>images</th><th>directions by |z| (area)</th><th>within-category variance share</th><th>within PCA top-8</th><th>split-half subspace angle k=2/4/8</th><th>our regions (5 km, K=50) ≥ 80 % inside</th><th>boundary ratio</th><th>photographs</th></tr>']
    q4={q['category']:q for q in res['q4']};prof={p['category']:p for p in res['q1_axis_profiles']}
    for k,c in enumerate(cats):
        p_=prof.get(c,{});q_=q4.get(c,{});idx=np.flatnonzero(pm[:,k])
        pick=rng.choice(idx,min(6,len(idx)),replace=False) if len(idx) else []
        cards=[]
        for i in pick:
            gi=int(par.iloc[i].global_index);src=ROOT/'v2_data/caption_campaign/targeted/release_20260927/images'/f'{par.iloc[i].image_uid}.jpg';dst=OUT/layer/'photos'/f'{gi}.jpg'
            if not dst.exists():
                try:
                    with Image.open(src) as im:im=im.convert('RGB');im.thumbnail((240,240));im.save(dst,quality=85)
                except Exception:continue
            cards.append(f'<div class="card"><img src="photos/{gi}.jpg" width="240">{gi}</div>')
        ang=q_.get('split_half_subspace_angle_deg_median',{})
        html.append(f'<tr><td>{c}</td><td>{p_.get("cells","")}</td><td>{p_.get("images","")}</td><td>{p_.get("top_directions_area","")}</td><td>{q_.get("within_variance_share_of_total","")}</td><td>{q_.get("within_pca_explained_top8","")}</td><td>{" / ".join(f"{v:.0f}°" for v in ang.values()) if ang else ""}</td><td>{q_.get("our_regions_h5_K50_contained_80pct","")}</td><td>{res["q3"]["per_category_ratio"].get(c,"")}</td><td><div class="row">{"".join(cards)}</div></td></tr>')
    if (OUT/layer/'sweep.html').exists():html.append(f'<p><a href="sweep.html">Sweep: every region level and the matched comparison at K = {K}</a></p>')
    html.append('</table></body></html>');(OUT/layer/'index.html').write_text('\n'.join(html));M.save(OUT/layer/'render_complete.json',dict(complete=True));print('rendered',layer,flush=True)


# ------------------------------------------------------------------------------------------------ sweep (user 2026-09-27 17:40)
LADDER_H=[1,2,3,5,7,10,15,20,30,50];ADAPT_N=[30,100,300,1000,3000,10000];GRAPH_CTX=['leiden_res0.1','leiden_res1','hdbscan_leaf_mcs1000']
CTX_DIR=Path('/media/jubooz/EXTERNAL_4/v2_local_axes_20260927/contexts')

def primary_of(bits,C):
    """Lowest set category bit per element, -1 where none (the same rule as tests(): first category in sorted order)."""
    pr=np.full(len(bits),-1,np.int32)
    for k in reversed(range(C)):pr[((bits>>np.uint64(k))&np.uint64(1)).astype(bool)]=k
    return pr

def _eval_levels(store,level_name,levels,path_fn,cid,pr,w,C,rows,matched,shape):
    """AMI (area, capture), Cramér's V for every K of every level of a region store; matched-K detail at K = C."""
    for lv in levels:
        f=path_fn(lv)
        if not f.exists():rows.append(dict(store=store,level=level_name,level_value=lv,K=-1,cells=0,ami_area=np.nan,ami_capture=np.nan,cramers_v_area=np.nan,note='missing'));continue
        z=np.load(f);cells_r=z['cells'];Ks=[int(k) for k in z['K']];pos=np.searchsorted(cells_r,cid);ok=(pos<len(cells_r))&(cells_r[np.minimum(pos,len(cells_r)-1)]==cid)
        prk=pr[ok];wk=w[ok];L=z['labels']
        for i,Kc in enumerate(Ks):
            lab=L[i][pos[ok]];m=(prk>=0)&(lab>=0)
            if m.sum()<100:continue
            a=ami(lab[m],prk[m]);ac=ami(lab[m],prk[m],w=wk[m]);v=cramers_v(lab[m],prk[m])
            rows.append(dict(store=store,level=level_name,level_value=lv,K=Kc,cells=int(m.sum()),ami_area=a,ami_capture=ac,cramers_v_area=v,note=''))
            if Kc==C:
                Cm=np.zeros((Kc,C));np.add.at(Cm,(lab[m],prk[m]),1);purity=Cm.max(0)/np.maximum(Cm.sum(0),1);region_purity=Cm.max(1)/np.maximum(Cm.sum(1),1)
                full=np.full(shape[0]*shape[1],-1,np.int32);full[cid[ok][m]]=lab[m]
                matched[f'{store}|{level_name}={lv}']=dict(store=store,level=level_name,level_value=lv,K=Kc,cells=int(m.sum()),ami_area=a,ami_capture=ac,cramers_v_area=v,
                    category_best_match_purity=np.round(purity,3).tolist(),region_best_match_purity=np.round(region_purity,3).tolist(),confusion=Cm.astype(int).tolist(),map=full.reshape(shape))

def sweep(layer):
    """Every region level against the layer (DECISIONS 2026-09-27 17:40): the 1-km ladder at all 10 bandwidths and every K 2–200
    on 256 and 1,024 directions, the support-adaptive national lattice (500 m) at every support level and K, the per-image graph
    partitions (Leiden 0.1 / 1.0, HDBSCAN leaf, floored at 100 images as local-axes contexts); at K = number of categories the
    matched comparison at every level with per-category purity, confusion table and maps."""
    t0=time.time();mb=np.load(OUT/layer/'membership.npz',allow_pickle=True);cats=list(mb['categories']);C=len(cats);sp=spec(layer)
    cm,cid,cn,wgt=load_visual();bits=mb['cell_bits'][cid];covered=((bits>>np.uint64(63))&np.uint64(1)).astype(bool);keep=covered&(cn>=20);cid=cid[keep];cn=cn[keep].astype(float);bits=bits[keep]
    pr=primary_of(bits,C);rows=[];matched={};Hk,Wk=(N1-N0,E1-E0)
    _eval_levels('ladder_256','h_km',LADDER_H,lambda h:G.OUT/'spatial_regions/regions'/f'h{h:02d}_labels.npz',cid,pr,cn,C,rows,matched,(Hk,Wk))
    _eval_levels('ladder_1024','h_km',LADDER_H,lambda h:G.OUT/'spatial_regions_r1024/regions'/f'h{h:02d}_labels.npz',cid,pr,cn,C,rows,matched,(Hk,Wk))
    # support-adaptive national lattice (500 m): primary category of the cell centre from the 100-m raster; images per cell from the manifest
    mask,_,_=rasterize(layer);H5,W5=mask.shape[0]//5,mask.shape[1]//5;pr5=primary_of(mask[2::5,2::5].ravel(),C);cov5=((mask[2::5,2::5].ravel()>>np.uint64(63))&np.uint64(1)).astype(bool)
    import pyarrow.parquet as pq
    man=pq.read_table(GEO/'manifest.parquet',columns=['lv95_easting','lv95_northing']).to_pandas();x=man.lv95_easting.to_numpy(np.float64);y=man.lv95_northing.to_numpy(np.float64)
    ix=np.floor((x-E0*1000)/500).astype(np.int64);iy=np.floor((y-N0*1000)/500).astype(np.int64);ok5=(ix>=0)&(ix<W5)&(iy>=0)&(iy<H5);cnt5=np.bincount((iy[ok5]*W5+ix[ok5]),minlength=H5*W5).astype(float)
    cid5=np.flatnonzero(cov5&(cnt5>0))
    _eval_levels('adaptive_500m','support_images',ADAPT_N,lambda n:G.OUT/'spatial_regions_adaptive/national'/f'n{n:05d}_labels.npz',cid5,pr5[cid5],cnt5[cid5],C,rows,matched,(H5,W5))
    # per-image graph partitions (original rows; contexts floored at 100 images; -1 = dropped)
    img=mb['image_bits'];pri=primary_of(img,C);graph=[];orig=np.load(GEO/'original_row.npy');assert len(orig)==len(pri),(len(orig),len(pri))   # image_bits are on the compact manifest rows; contexts on original rows
    from sklearn.metrics import normalized_mutual_info_score,adjusted_mutual_info_score
    for name in GRAPH_CTX:
        f=CTX_DIR/f'{name}.npy'
        if not f.exists():graph.append(dict(partition=name,note='missing'));continue
        lab=np.load(f)[orig];m=(lab>=0)&(pri>=0);n=int(m.sum());nc=int(len(np.unique(lab[m])))
        ts=time.time();nmi=float(normalized_mutual_info_score(lab[m],pri[m]));rng=np.random.default_rng(SEED);idx=np.flatnonzero(m);idx=rng.choice(idx,size=min(len(idx),2_000_000),replace=False)
        a=float(adjusted_mutual_info_score(lab[idx],pri[idx]));v=cramers_v(lab[m],pri[m])
        graph.append(dict(partition=name,images=n,contexts=nc,nmi_all_images=nmi,ami_2M_sample=a,cramers_v=v,seconds=round(time.time()-ts,1)))
        print('  graph',name,n,nc,'nmi',round(nmi,3),'ami',round(a,3),'V',round(v,3),flush=True)
    df=pd.DataFrame(rows);df.to_parquet(OUT/layer/'sweep.parquet',index=False)
    mk={k:{kk:vv for kk,vv in v.items() if kk!='map'} for k,v in matched.items()}
    best=df[df.K==C].sort_values('ami_area',ascending=False);anyb=df[df.K>0].sort_values('ami_area',ascending=False)
    summ=dict(complete=True,layer=layer,n_categories=C,matched_K=C,rows=int(len(df)),
        matched_best=(dict(store=best.iloc[0].store,level=best.iloc[0].level,level_value=int(best.iloc[0].level_value),ami_area=float(best.iloc[0].ami_area),ami_capture=float(best.iloc[0].ami_capture),cramers_v_area=float(best.iloc[0].cramers_v_area)) if len(best) else None),
        matched_range_ami_area=([float(best.ami_area.min()),float(best.ami_area.max())] if len(best) else None),
        any_best=(dict(store=anyb.iloc[0].store,level=anyb.iloc[0].level,level_value=int(anyb.iloc[0].level_value),K=int(anyb.iloc[0].K),ami_area=float(anyb.iloc[0].ami_area)) if len(anyb) else None),
        graph_partitions=graph,matched=mk,categories=cats,seconds=round(time.time()-t0,1),script_sha256=M.sha(__file__))
    M.save(OUT/layer/'sweep.json',summ)
    # figures: AMI vs K per level (area and capture) with the matched K marked; matched-K maps per store
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    (OUT/layer/'maps').mkdir(exist_ok=True)
    fig,axs=plt.subplots(2,3,figsize=(21,9))
    for j,(store,lvl) in enumerate([('ladder_256','h_km'),('ladder_1024','h_km'),('adaptive_500m','support_images')]):
        for i,col in enumerate(['ami_area','ami_capture']):
            ax=axs[i,j];d=df[(df.store==store)&(df.K>0)]
            for lv,g in d.groupby('level_value'):ax.plot(g.K,g[col],lw=1,label=f'{lvl}={lv}')
            ax.axvline(C,color='k',ls='--',lw=0.8);ax.set_title(f'{store}: {col} vs K (dashed: K = {C} categories)',fontsize=9);ax.set_xlabel('K');ax.set_ylabel(col);ax.set_xscale('log');ax.legend(fontsize=6,ncol=2)
    fig.tight_layout();fig.savefig(OUT/layer/'maps'/'sweep_ami.png',dpi=80);plt.close(fig)
    lay1=np.full(Hk*Wk,-1,np.int32);lay1[cid]=pr;lay5=np.where(cov5,pr5,-1)
    for store,lvl,levels,layer_map in [('ladder_256','h_km',LADDER_H,lay1.reshape(Hk,Wk)),('ladder_1024','h_km',LADDER_H,lay1.reshape(Hk,Wk)),('adaptive_500m','support_images',ADAPT_N,lay5.reshape(H5,W5))]:
        keys=[f'{store}|{lvl}={lv}' for lv in levels if f'{store}|{lvl}={lv}' in matched]
        if not keys:continue
        n=len(keys)+1;cols=4;rws=int(np.ceil(n/cols));fig,axs=plt.subplots(rws,cols,figsize=(6*cols,4.2*rws));axs=np.array(axs).ravel()
        cmap=plt.get_cmap('tab20',max(C,2));axs[0].imshow(np.ma.masked_less(layer_map,0),origin='lower',cmap=cmap,interpolation='nearest');axs[0].set_title(f'{layer}: primary category ({C})',fontsize=9)
        for ax,k in zip(axs[1:],keys):
            v=matched[k];ax.imshow(np.ma.masked_less(v['map'],0),origin='lower',cmap=plt.get_cmap('tab20',C),interpolation='nearest');ax.set_title(f'{k}: K = {C}; AMI {v["ami_area"]:.3f} (capture {v["ami_capture"]:.3f}); V {v["cramers_v_area"]:.3f}',fontsize=8)
        for ax in axs:ax.set_axis_off()
        fig.tight_layout();fig.savefig(OUT/layer/'maps'/f'matched_K_{store}.png',dpi=70);plt.close(fig)
    # page
    html=['<html><head><meta charset="utf-8"><title>sweep</title><style>body{font-family:sans-serif;background:#111;color:#ddd;max-width:1700px;margin:auto} td,th{padding:2px 6px;font-size:11px;border:1px solid #333} table{border-collapse:collapse} img{max-width:100%}</style></head><body>',
          f'<h1>{layer}: every region level against the layer ({C} categories; matched K = {C})</h1><p>AMI between our regions and the layer\'s primary category on covered 1-km cells with ≥ 20 images (area) and the same cells resampled by image counts (capture); the support-adaptive lattice on its 500-m cells weighted by images. Every K 2–200 of every level; the dashed line marks K = number of categories. Graph partitions are compared per image.</p>',
          '<img src="maps/sweep_ami.png">','<h2>Matched K at every level</h2><table><tr><th>store</th><th>level</th><th>cells</th><th>AMI area</th><th>AMI capture</th><th>Cramér\'s V</th><th>category purity (best-matching region), per category</th></tr>']
    for k,v in mk.items():html.append(f'<tr><td>{v["store"]}</td><td>{v["level"]}={v["level_value"]}</td><td>{v["cells"]:,}</td><td>{v["ami_area"]:.3f}</td><td>{v["ami_capture"]:.3f}</td><td>{v["cramers_v_area"]:.3f}</td><td>{" ".join(f"{c}:{p:.2f}" for c,p in zip(cats,v["category_best_match_purity"]))}</td></tr>')
    html.append('</table>')
    for store in ['ladder_256','ladder_1024','adaptive_500m']:
        if (OUT/layer/'maps'/f'matched_K_{store}.png').exists():html.append(f'<h3>{store}: our regions at K = {C} at every level</h3><img src="maps/matched_K_{store}.png">')
    html.append('<h2>Per-image graph partitions</h2><table><tr><th>partition</th><th>images</th><th>contexts</th><th>NMI (all images)</th><th>AMI (2 M sample)</th><th>Cramér\'s V</th></tr>')
    for g in graph:html.append(f'<tr><td>{g["partition"]}</td><td>{g.get("images","")}</td><td>{g.get("contexts","")}</td><td>{g.get("nmi_all_images",float("nan")):.3f}</td><td>{g.get("ami_2M_sample",float("nan")):.3f}</td><td>{g.get("cramers_v",float("nan")):.3f}</td></tr>')
    html.append('</table><h2>Best of the sweep</h2>'+f'<p>Matched K = {C}: best level {summ["matched_best"]} ; range of AMI (area) over levels {summ["matched_range_ami_area"]}. Best of any K and level: {summ["any_best"]}.</p></body></html>')
    (OUT/layer/'sweep.html').write_text('\n'.join(html))
    idx=OUT/layer/'index.html'
    if idx.exists() and 'sweep.html' not in idx.read_text():idx.write_text(idx.read_text().replace('</table></body></html>',f'</table><p><a href="sweep.html">Sweep: every region level (10 bandwidths × K 2–200 on 256 and 1,024 directions; adaptive lattice; graph partitions) and the matched comparison at K = {C}</a></p></body></html>'))
    print('sweep',layer,'rows',len(df),'matched best',summ['matched_best'],'any best',summ['any_best'],f'{time.time()-t0:.0f}s',flush=True)

def index():
    layers=json.loads((OUT/'layers.json').read_text())['layers'];rows=[]
    for name,sp in layers.items():
        t=OUT/name/'tests.json'
        if not t.exists():rows.append(dict(layer=name,status='pending'));continue
        r=json.loads(t.read_text());q1=[q for q in r['q1_regions'] if q['h_km']==5 and q['K']==20][0]
        sup=r['blocks_10km']>=20;f=lambda v:(round(v,3) if sup else None)   # held-out statistics need enough 10-km blocks for 5 folds; below 20 blocks they are reported as unsupported
        rows.append(dict(layer=name,status='done',categories=len(r['categories']),cells=r['cells'],images=r['images_in_cells'],blocks_10km=r['blocks_10km'],held_out_support=('yes' if sup else f"no ({r['blocks_10km']} blocks)"),overlap_share=round(r['cells_multi_membership_share'],3),ami_h5_K20=round(q1['ami_area'],3),cramers_v_h5_K20=round(q1['cramers_v_area'],3),
            r2_reference=f(r['q2']['r2_reference_area']),r2_spatial=f(r['q2']['r2_spatial_area']),r2_both=f(r['q2']['r2_both_area']),reference_beyond_spatial=f(r['q2']['r2_both_minus_spatial_area']),
            category_balanced_accuracy=f(r['q2']['category_prediction_balanced_accuracy']),spatial_vote_accuracy=f(r['q2']['spatial_vote_balanced_accuracy']),chance=round(r['q2']['chance_balanced_accuracy'],3),
            boundary_ratio=round(r['q3']['boundary_to_within_ratio'],3),boundary_ci=[round(v,3) for v in r['q3']['ci']],lineage=sp.get('lineage',''),prior_role=sp.get('prior_role',''),public=sp.get('public',True)))
        sw=OUT/name/'sweep.json'
        if sw.exists():
            w=json.loads(sw.read_text());mb_=w.get('matched_best') or {};ab_=w.get('any_best') or {};gp={g['partition']:g for g in w.get('graph_partitions',[])}
            rows[-1].update(matched_K=w['matched_K'],ami_matched_best=round(mb_.get('ami_area',float('nan')),3),ami_matched_best_level=f"{mb_.get('store','')} {mb_.get('level','')}={mb_.get('level_value','')}",ami_matched_range=[round(v,3) for v in (w.get('matched_range_ami_area') or [float('nan')]*2)],
                            ami_any_best=round(ab_.get('ami_area',float('nan')),3),ami_any_best_level=f"{ab_.get('store','')} {ab_.get('level','')}={ab_.get('level_value','')} K={ab_.get('K','')}",nmi_leiden_res1=round(gp.get('leiden_res1',{}).get('nmi_all_images',float('nan')),3),nmi_hdbscan_leaf=round(gp.get('hdbscan_leaf_mcs1000',{}).get('nmi_all_images',float('nan')),3))
    df=pd.DataFrame(rows);df.to_parquet(OUT/'results_table.parquet',index=False);(OUT/'results_table.md').write_text('| '+' | '.join(df.columns)+' |\n|'+'---|'*len(df.columns)+'\n'+'\n'.join('| '+' | '.join(str(v) for v in r)+' |' for r in df.itertuples(index=False))+'\n')
    html=['<html><head><meta charset="utf-8"><title>external evidence</title><style>body{font-family:sans-serif;background:#111;color:#ddd;max-width:1600px;margin:auto} td,th{padding:3px 8px;font-size:12px;border:1px solid #333} table{border-collapse:collapse} a{color:#9cf}</style></head><body>',
          '<h1>External evidence: spatial references against the visual instrument</h1><p>Convergent evidence, not ground truth. Each layer is tested separately at its supported scale; related layers are not independent confirmations (lineage column). Area-weighted = 1-km observed cells; capture-weighted = images. 10-km block cross-validation; 5-km block bootstrap intervals. The Zug layer is preliminary and non-public.</p>',
          '<table><tr>'+''.join(f'<th>{c}</th>' for c in df.columns)+'</tr>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in r)+'</tr>' for r in df.itertuples(index=False))+'</table>']
    for name in layers:html.append(f'<p><a href="{name}/index.html">{name}</a>{"" if (OUT/name/"index.html").exists() else " (pending)"}</p>')
    html.append('</body></html>');(OUT/'index.html').write_text('\n'.join(html));print('index built',len(df),flush=True)

def battery():
    rng=np.random.default_rng(0)
    # weighted R2 and Cramér's V known answers
    Y=rng.normal(size=(500,3));assert abs(weighted_r2(Y,Y,np.ones(500))-1)<1e-12 and abs(weighted_r2(Y,np.tile(Y.mean(0),(500,1)),np.ones(500)))<1e-9
    a=np.repeat([0,1,2],100);assert abs(cramers_v(a,a)-1)<1e-9 and cramers_v(a,rng.integers(0,3,300))<0.2
    # bitmask assignment: two overlapping categories
    m=np.zeros((4,4),np.uint64);m[1:3,1:3]|=np.uint64(1);m[2:4,2:4]|=np.uint64(2);assert int(m[2,2])==3 and int(m[1,1])==1
    # fold assignment covers all folds and is block-constant
    b=np.repeat(np.arange(50),4);f=fold_of(b,rng);assert set(f)=={0,1,2,3,4} and all(len(set(f[b==i]))==1 for i in range(50))
    OUT.mkdir(parents=True,exist_ok=True);M.save(OUT/'battery.json',dict(complete=True,checks=4,script_sha256=M.sha(__file__)));print('external evidence battery PASS 4',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','assign','tests','render','index','sweep']);ap.add_argument('--layer');a=ap.parse_args()
    if a.mode=='battery':battery()
    elif a.mode=='index':index()
    elif a.mode=='sweep':sweep(a.layer)
    else:dict(assign=assign,tests=tests,render=render)[a.mode](a.layer)
