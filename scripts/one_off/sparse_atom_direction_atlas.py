#!/usr/bin/env python3
"""Whole-corpus characterization of every exact atom-space direction (the review instrument).

Unit: the whole image as its admitted parts. Position of image i on direction d is the
support-normalized aggregate of its retained cells' token scores (stored per image by
sparse_atom_token_scores.py). Over all 15,902,406 eligible images, per direction:
  1. distribution (quantiles; by source and retained-cell band, as columns, never balanced)
  2. geography: mean per 5-km block and per 1-km cell with counts; Moran's I of block means
  3. landscape covariates: Spearman correlation with the enriched place data and the 36 LABES
     indicators; per-class means with counts for categorical place variables
  4. patch structure in aggregate: corpus-wide within-image row/column score trend and the 8x8
     histograms of each image's highest- and lowest-scoring cell
  5. atom composition: leading atoms by loading with their measured dictionary columns
Photographs (mode `photos`) are sampled from every decile of the image score and rendered with all
retained cells shaded by token score and their leading atom contributions.
No direction is named here; every number is a characterization column.

Modes: battery | stats | photos-select | photos-render | photos-pages
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import sparse_atom_full_gram as G
import sparse_atom_token_scores as T

OUT=G.OUT/os.environ.get('DIRECTION_ATLAS_OUT','direction_atlas')
SCORES=T.STORE
GEO=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry'
META=ROOT/'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata'
LABES=ROOT/'graph_pipeline/outputs_v2_7b/labes'
ATOMS=ROOT/'graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet'
N=T.N_COMPACT
R=T.R_AXES
BLOCK_M=5000.
QUANTILES=(1,5,10,25,50,75,90,95,99)
BANDS=((8,15),(16,31),(32,47),(48,63),(64,64))
NUMERIC=['elevation_m','slope_deg','nearest_road_distance_m','road_density_250m','nearest_rail_distance_m',
         'nearest_station_distance_m','nearest_river_distance_m','nearest_lake_distance_m','nearest_water_distance_m',
         'nearest_forest_distance_m','building_density_250m','nearest_building_distance_m','nearest_building_year',
         'nearest_building_floors','nearest_settlement_distance_m']
CATEGORICAL=['landcover_class','nearest_road_class','canton','nearest_building_category']
TOP_ATOMS=40
MIN_BLOCK_N=20

def source(stem):return re.sub(r'-\d{6}$','',stem.split('__')[-1])

def rank_float(x):
    """Average ranks as float32 (ties averaged), NaN kept as NaN."""
    x=np.asarray(x,np.float64);ok=np.isfinite(x);r=np.full(len(x),np.nan,np.float32)
    v=x[ok];order=np.argsort(v,kind='stable');ranks=np.empty(len(v),np.float64);ranks[order]=np.arange(len(v))
    # tie averaging
    sv=v[order];same=np.r_[True,sv[1:]!=sv[:-1]];grp=np.cumsum(same)-1
    cnt=np.bincount(grp);start=np.cumsum(cnt)-cnt;avg=start+(cnt-1)/2
    ranks[order]=avg[grp]
    r[ok]=ranks;return r

def corr(a,b):
    ok=np.isfinite(a)&np.isfinite(b)
    if ok.sum()<1000:return np.nan,int(ok.sum())
    x=a[ok].astype(np.float64);y=b[ok].astype(np.float64);x-=x.mean();y-=y.mean()
    d=np.sqrt((x*x).sum()*(y*y).sum())
    return (float((x*y).sum()/d) if d>0 else np.nan),int(ok.sum())

def class_means(values,codes,ncls,min_n=1000):
    ok=np.isfinite(values)&(codes>=0)
    n=np.bincount(codes[ok],minlength=ncls);s=np.bincount(codes[ok],weights=values[ok],minlength=ncls)
    s2=np.bincount(codes[ok],weights=values[ok]**2,minlength=ncls)
    m=np.where(n>0,s/np.maximum(n,1),np.nan);sd=np.sqrt(np.maximum(s2/np.maximum(n,1)-m**2,0))
    m[n<min_n]=np.nan
    return m,sd,n

def morans_i(values,bx,by,min_n_mask):
    """Rook-adjacency Moran's I over the blocks with enough images."""
    ok=np.isfinite(values)&min_n_mask
    key={(int(x),int(y)):i for i,(x,y,o) in enumerate(zip(bx,by,ok)) if o}
    if len(key)<10:return np.nan,0
    z=values-np.nanmean(values[ok]);num=0.;w=0.
    for (x,y),i in key.items():
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            j=key.get((x+dx,y+dy))
            if j is not None:num+=z[i]*z[j];w+=1
    den=float((z[ok]**2).sum())
    return (float(len(key)/w*num/den) if w>0 and den>0 else np.nan),int(len(key))

def battery():
    rng=np.random.default_rng(0)
    # ranks with ties
    r=rank_float(np.array([3.,1.,2.,2.,np.nan]));assert np.allclose(r[:4],[3,0,1.5,1.5]) and np.isnan(r[4])
    # spearman via ranks vs scipy
    from scipy import stats
    a=rng.standard_normal(5000);b=a+rng.standard_normal(5000)*.5
    c,n=corr(rank_float(a),rank_float(b));assert abs(c-stats.spearmanr(a,b).correlation)<1e-9 and n==5000
    # with missing covariate values the ranks are marginal (each variable on its own support) and the
    # correlation is pairwise-complete: close to, not identical with, Spearman on the joint support.
    b[::7]=np.nan;c,n=corr(rank_float(a),rank_float(b));ok=np.isfinite(b)
    assert abs(c-stats.spearmanr(a[ok],b[ok]).correlation)<.01 and n==int(ok.sum())
    # class means
    m,sd,n=class_means(np.array([1.,2.,3.,4.]),np.array([0,0,1,-1]),2,min_n=1);assert np.allclose(m,[1.5,3]) and n.tolist()==[2,1]
    # Moran's I: gradient positive, checkerboard negative
    bx,by=np.meshgrid(np.arange(20),np.arange(20));bx=bx.ravel();by=by.ravel()
    grad=(bx+by).astype(float);chk=((bx+by)%2).astype(float)
    ig,_=morans_i(grad,bx,by,np.ones(400,bool));ic,_=morans_i(chk,bx,by,np.ones(400,bool))
    assert ig>.8 and ic<-.8,(ig,ic)
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=5,script_sha256=M.sha(__file__)))
    print('direction atlas battery PASS 5',flush=True)

def load_place():
    """Per compact-row place data: coordinates, source, retained count, covariates, LABES, categorical codes."""
    import pyarrow.parquet as pq
    original=np.load(GEO/'original_row.npy');assert len(original)==N
    man=pq.read_table(GEO/'manifest.parquet',columns=['lv95_easting','lv95_northing','source','original_global_index']).to_pandas()
    assert np.array_equal(man.original_global_index.to_numpy(),original)
    geo=pq.read_table(GEO/'geodata_enriched.parquet',columns=['original_global_index']+NUMERIC+CATEGORICAL).to_pandas()
    assert np.array_equal(geo.original_global_index.to_numpy(),original)
    retained=np.load(M.OUT/'retained_regions.npy')[original].astype(np.int16)
    # 16.6M-row tables indexed by original row
    lab=pq.read_table(LABES/'labes_enriched.parquet').to_pandas();assert np.array_equal(lab.global_index.to_numpy(),np.arange(B.N))
    import pandas as pd
    labes={};labes_cat={};skipped=[]
    for c in [c for c in lab.columns if c.startswith('labes_')]:
        col=lab[c]
        if pd.api.types.is_numeric_dtype(col.dtype) or str(col.dtype).startswith(('int','float','double','Int','Float')):
            labes[c]=col.to_numpy(np.float32,na_value=np.nan)[original]
        else:
            u=col.astype('string').fillna('nan').unique()
            if len(u)<=64:labes_cat[c]=col.astype('string').fillna('nan').to_numpy(dtype=object)[original]
            else:skipped.append(c)
    del lab
    print('LABES numeric',len(labes),'categorical',len(labes_cat),'skipped',skipped,flush=True)
    mk=pq.read_table(LABES/'muni_key.parquet',columns=['global_index','biogreg_c6']).to_pandas();assert np.array_equal(mk.global_index.to_numpy(),np.arange(B.N))
    biogreg=mk.biogreg_c6.to_numpy(np.float64)[original];del mk
    stl=[];cell=[]
    for f in sorted(META.glob('*.parquet')):
        t=pq.read_table(f,columns=['stl_type','cell_id']);stl.append(t['stl_type'].to_numpy(zero_copy_only=False));cell.append(t['cell_id'].to_numpy(zero_copy_only=False))
    stl=np.concatenate(stl)[original];cell=np.concatenate(cell)[original]
    cats={}
    def encode(arr,name):
        arr=np.asarray(arr);s=np.where(arr==None,'nan',arr.astype(str)) if arr.dtype==object else arr.astype(str)  # noqa: E711
        u,inv=np.unique(s,return_inverse=True);inv=inv.astype(np.int32);inv[np.isin(u[inv],['nan','None',''])]=-1
        cats[name]=(u.tolist(),inv)
    encode(man.source.to_numpy(),'source')
    for c in CATEGORICAL:encode(geo[c].to_numpy(),c)
    encode(np.where(np.isfinite(biogreg),biogreg,-1).astype(int),'biogreg_c6');encode(stl,'stl_type')
    for c,arr in labes_cat.items():encode(arr,c)
    band=np.digitize(retained,[16,32,48,64]).astype(np.int32);cats['retained_band']=([f'{a}-{b}' for a,b in BANDS],band)
    numeric={c:geo[c].to_numpy(np.float32) for c in NUMERIC};numeric.update(labes)
    xy=np.stack([man.lv95_easting.to_numpy(),man.lv95_northing.to_numpy()],1)
    return dict(original=original,xy=xy,retained=retained,numeric=numeric,cats=cats,cell=cell,skipped=skipped)

def stats():
    import pyarrow as pa,pyarrow.parquet as pq
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    assert json.loads((OUT/'battery.json').read_text())['script_sha256']==M.sha(__file__)
    done=json.loads((T.OUT/'complete.json').read_text());assert done['complete']
    t0=time.time();P=load_place();print('place data loaded',f'{time.time()-t0:.0f}s',flush=True)
    xy=P['xy'];bx=np.floor(xy[:,0]/BLOCK_M).astype(np.int64);by=np.floor(xy[:,1]/BLOCK_M).astype(np.int64)
    bkey=bx*100000+by;ub,binv=np.unique(bkey,return_inverse=True);ubx=ub//100000;uby=ub%100000;nb=len(ub)
    bn=np.bincount(binv,minlength=nb);bmask=bn>=MIN_BLOCK_N
    uc,cinv=np.unique(P['cell'],return_inverse=True);nc=len(uc);cn=np.bincount(cinv,minlength=nc)
    ranks={k:rank_float(v) for k,v in P['numeric'].items()};print('covariate ranks ready',len(ranks),flush=True)
    mean=np.load(SCORES/'mean.npy',mmap_mode='r');print('scores mapped',mean.shape,flush=True)
    # directions are read in column slabs (one pass over the row-major store per slab): a per-direction
    # column read touched the whole store per direction (32 GB at 1,024 directions; 77 s each from disk
    # once the page cache was shared with other lanes, 2026-09-26 13:33)
    SLAB=int(os.environ.get('ATLAS_SLAB','64'));slab=None;slab_no=-1
    def column(d):
        nonlocal slab,slab_no
        if d//SLAB!=slab_no:
            slab_no=d//SLAB;slab=np.ascontiguousarray(mean[:,slab_no*SLAB:(slab_no+1)*SLAB]).astype(np.float32)
        return slab[:,d-slab_no*SLAB]
    # streaming patch aggregates over rows (all directions at once)
    trend_r=np.zeros(R);trend_c=np.zeros(R);var_mean=np.zeros(R);hist_max=np.zeros((R,64));hist_min=np.zeros((R,64));nn=0
    cov_row=np.load(SCORES/'cov_row.npy',mmap_mode='r');cov_col=np.load(SCORES/'cov_col.npy',mmap_mode='r');var=np.load(SCORES/'var.npy',mmap_mode='r')
    amax=np.load(SCORES/'argmax_cell.npy',mmap_mode='r');amin=np.load(SCORES/'argmin_cell.npy',mmap_mode='r')
    for a in range(0,N,1_000_000):
        b=min(a+1_000_000,N);cr=np.asarray(cov_row[a:b],np.float32);cc=np.asarray(cov_col[a:b],np.float32);vv=np.asarray(var[a:b],np.float32)
        ok=np.isfinite(cr[:,0])
        trend_r+=np.nansum(cr[ok],0);trend_c+=np.nansum(cc[ok],0);var_mean+=np.nansum(vv[ok],0);nn+=int(ok.sum())
        mx=np.asarray(amax[a:b])[ok];mn=np.asarray(amin[a:b])[ok]
        for d in range(R):hist_max[d]+=np.bincount(mx[:,d],minlength=256)[:64];hist_min[d]+=np.bincount(mn[:,d],minlength=256)[:64]
        if (a//1_000_000)%4==0:print('patch aggregates',b,'/',N,flush=True)
    trend_r/=nn;trend_c/=nn;var_mean/=nn
    (OUT/'per_direction').mkdir(exist_ok=True);(OUT/'maps').mkdir(exist_ok=True);(OUT/'hist').mkdir(exist_ok=True)
    with np.load(G.OUT/'full_exact/rayleigh.npz') as z:w=z['eigenvalues'];V=z['atom_loadings'][:,:R]
    trace=float(json.loads((G.OUT/'full_exact/complete.json').read_text())['full_atom_trace']);frac=np.cumsum(np.maximum(w,0))/trace
    sh=json.loads((G.OUT/'full_exact/split_half.json').read_text());matched=np.array(sh['matched_abs_cosine_A_to_B'])
    import pandas as pd
    atoms=pd.read_parquet(ATOMS).set_index('atom')
    block_means=np.full((R,nb),np.nan,np.float32);cell_means=np.full((R,nc),np.nan,np.float32)
    rows=[]
    # per-direction resume (2026-09-26, after a segfault at direction 894 of 1,024 lost 4 h of accumulated
    # geography arrays): the block / cell means are persisted per direction; a direction with its JSON and
    # arrays present is reloaded; one with only the JSON (earlier run) recomputes just the geography arrays.
    arr_dir=OUT/'per_direction_arrays';arr_dir.mkdir(exist_ok=True)
    for d in range(R):
        t1=time.time();jp=OUT/'per_direction'/f'd{d+1:03d}.json';ap=arr_dir/f'd{d+1:03d}.npz'
        if jp.exists() and ap.exists():
            z=np.load(ap);block_means[d]=z['block'];cell_means[d]=z['cell'];rows.append(json.loads(jp.read_text())['scalars']);continue
        s=column(d);ok=np.isfinite(s)
        if jp.exists():
            bsum=np.bincount(binv[ok],weights=s[ok],minlength=nb);bm=np.where(bn>0,bsum/np.maximum(bn,1),np.nan);bm[~bmask]=np.nan;block_means[d]=bm
            csum=np.bincount(cinv[ok],weights=s[ok],minlength=nc);cell_means[d]=np.where(cn>0,csum/np.maximum(cn,1),np.nan)
            np.savez(ap,block=bm,cell=cell_means[d]);rows.append(json.loads(jp.read_text())['scalars'])
            if d%64==0:print('direction',d+1,'arrays recomputed (scalars kept)',flush=True)
            continue
        q=np.percentile(s[ok],QUANTILES);mu=float(s[ok].mean());sd=float(s[ok].std())
        rec=dict(direction=d+1,eigenvalue=float(w[d]),cumulative_fraction=float(frac[d]),split_half_matched_cos=float(matched[d]),
                 n_images=int(ok.sum()),mean=mu,std=sd,**{f'q{p}':float(v) for p,v in zip(QUANTILES,q)},
                 within_image_variance_mean=float(var_mean[d]),trend_row_mean=float(trend_r[d]),trend_col_mean=float(trend_c[d]))
        # geography
        bsum=np.bincount(binv[ok],weights=s[ok],minlength=nb);bm=np.where(bn>0,bsum/np.maximum(bn,1),np.nan);bm[~bmask]=np.nan;block_means[d]=bm
        csum=np.bincount(cinv[ok],weights=s[ok],minlength=nc);cell_means[d]=np.where(cn>0,csum/np.maximum(cn,1),np.nan)
        np.savez(ap,block=bm,cell=cell_means[d])
        mi,nblk=morans_i(bm,ubx,uby,bmask);rec.update(morans_i_5km=mi,blocks_used=nblk,block_mean_std=float(np.nanstd(bm)),block_mean_q05=float(np.nanpercentile(bm,5)),block_mean_q95=float(np.nanpercentile(bm,95)))
        # covariates (Spearman)
        rs=rank_float(s);cov={}
        for k,rk in ranks.items():
            c,n=corr(rs,rk);cov[k]=dict(spearman=c,n=n)   # marginal ranks, pairwise complete
        top=sorted(((abs(v['spearman']) if np.isfinite(v['spearman']) else -1,k) for k,v in cov.items()),reverse=True)[:8]
        rec.update({f'top_cov_{i+1}':f"{k}:{cov[k]['spearman']:+.3f}" for i,(a_,k) in enumerate(top)})
        # categorical
        cat={}
        for name,(labels,codes) in P['cats'].items():
            m,sdc,n=class_means(s,codes,len(labels));cat[name]=[dict(cls=labels[i],mean=(None if not np.isfinite(m[i]) else float(m[i])),std=float(sdc[i]),n=int(n[i])) for i in range(len(labels)) if n[i]>0]
        # atoms
        v=V[:,d];order=np.argsort(-np.abs(v))[:TOP_ATOMS]
        atom_rows=[]
        for a_ in order:
            r=atoms.loc[int(a_)] if int(a_) in atoms.index else None
            atom_rows.append(dict(atom=int(a_),loading=float(v[a_]),loading_sq_share=float(v[a_]**2),
                **({k:(None if pd.isna(r[k]) else (float(r[k]) if isinstance(r[k],(np.floating,float)) else (int(r[k]) if isinstance(r[k],(np.integer,int,np.bool_)) else str(r[k])))) for k in ('freq','n_fire','mean_act','dead','position_r2','top_source','top_source_share','ugc_share','nuisance_suspect','geo_gini_5km','seed_stable')} if r is not None else {})))
        rec.update(loading_top10_sq_share=float((np.sort(v**2)[::-1][:10]).sum()),loading_participation=float(1/np.sum(v**4)))
        M.save(OUT/'per_direction'/f'd{d+1:03d}.json',dict(direction=d+1,scalars=rec,quantiles=dict(zip([str(x) for x in QUANTILES],q.tolist())),
            covariates=cov,categorical=cat,atoms=atom_rows,argmax_cell_hist=hist_max[d].reshape(8,8).tolist(),argmin_cell_hist=hist_min[d].reshape(8,8).tolist(),
            note='characterization columns; no name, no cutoff'))
        # figures
        fig,ax=plt.subplots(figsize=(7,4.6),dpi=110);lim=np.nanpercentile(np.abs(bm-np.nanmedian(bm)),98)
        sc=ax.scatter(ubx[bmask]*BLOCK_M/1000,uby[bmask]*BLOCK_M/1000,c=bm[bmask],s=9,cmap='RdBu_r',vmin=np.nanmedian(bm)-lim,vmax=np.nanmedian(bm)+lim,marker='s',linewidths=0)
        ax.set_aspect('equal');ax.set_title(f'direction {d+1}: mean image score per 5-km block (n>={MIN_BLOCK_N}), Moran I {mi:.2f}',fontsize=9);ax.set_xlabel('LV95 E (km)');ax.set_ylabel('LV95 N (km)');plt.colorbar(sc,ax=ax,shrink=.8);fig.tight_layout();fig.savefig(OUT/'maps'/f'd{d+1:03d}.png');plt.close(fig)
        fig,ax=plt.subplots(1,3,figsize=(12,3.2),dpi=100)
        ax[0].hist(s[ok],bins=200,color='#446');ax[0].set_title(f'direction {d+1}: image score, all {ok.sum():,} images',fontsize=9)
        ax[1].imshow(hist_max[d].reshape(8,8)/max(hist_max[d].sum(),1),cmap='magma');ax[1].set_title('cell of each image\'s highest score',fontsize=9)
        ax[2].imshow(hist_min[d].reshape(8,8)/max(hist_min[d].sum(),1),cmap='magma');ax[2].set_title('cell of each image\'s lowest score',fontsize=9)
        fig.tight_layout();fig.savefig(OUT/'hist'/f'd{d+1:03d}.png');plt.close(fig)
        rows.append(rec)
        if d%16==0:print('direction',d+1,'/',R,f'{time.time()-t1:.1f}s each',flush=True)
    pq.write_table(pa.Table.from_pylist(rows),OUT/'directions.parquet')
    np.savez(OUT/'block_means.npz',block_means=block_means,block_x=ubx,block_y=uby,block_n=bn)
    np.savez(OUT/'cell_means.npz',cell_means=cell_means,cell_id=uc,cell_n=cn)
    M.save(OUT/'stats_complete.json',dict(complete=True,directions=R,images=N,blocks=int(nb),blocks_used=int(bmask.sum()),cells=int(nc),
        covariates=list(ranks),categorical=list(P['cats']),skipped_covariates=P['skipped'],script_sha256=M.sha(__file__),
        directions_sha256=M.sha(OUT/'directions.parquet'),note='whole-corpus characterization; no names, no cutoffs'))
    print('direction atlas stats complete',R,f'{time.time()-t0:.0f}s',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','stats','photos-select','photos-render','photos-pages'])
    a=ap.parse_args()
    if a.mode=='battery':battery()
    elif a.mode=='stats':stats()
    else:
        import sparse_atom_direction_photos as PH
        if a.mode=='photos-select':PH.select()
        elif a.mode=='photos-pages':PH.pages()
        else:   # PHOTOS_WORKER / PHOTOS_WORKERS split the archive pass across processes; pages are assembled by photos-pages
            w=os.environ.get('PHOTOS_WORKER');PH.render(worker=int(w) if w is not None else None,workers=int(os.environ.get('PHOTOS_WORKERS','1')))
