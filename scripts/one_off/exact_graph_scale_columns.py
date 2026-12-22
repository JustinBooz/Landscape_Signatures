#!/usr/bin/env python3
"""Per-scale columns for the exact-graph scale sweep (v2/exact_graph_scale_sweep_prereg_20260926.md).

For every finished Leiden partition (resolution x seed) and the HDBSCAN tiers: per community, its
image count, retained-cell support, source composition against the corpus (entropy, dominant share),
dominant capture-day share, spatial spread over 5-km blocks (blocks occupied, modal-block share,
mean pairwise block distance on a <=1,000-image sample for communities of >=100 images), and its
best-match Jaccard against the partitions of the other seeds at the same resolution; per resolution,
ARI and NMI between seeds; across resolutions (seed 0), the containment of each community in one
community at the next coarser resolution. All columns, no cutoffs.

Modes: battery | run
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
os.environ.setdefault('LANDSCAPE_VARIANT','vitl_maskaware_regionmean_v2')
os.environ.setdefault('REDUCTION_TAG','sketch2048_atomtoken_exact')
os.environ.setdefault('REFERENCE_ONLY','1')
import config
import build_exterior_mask_v1 as M

TAG=os.environ['REDUCTION_TAG'];K=50;GT='snn_jaccard'
GEO=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_v1_geometry'
OUT=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/scale_sweep'
RESOLUTIONS=[0.02,0.05,0.1,0.2,0.35,0.5,0.7,1.0,1.4,2.0,3.0,4.0,6.0]
SEEDS=[0,1,2]
BLOCK_M=5000.
BIG=100
SAMPLE=1000

def relabel(l):
    """Dense 0..C-1 labels; negatives (noise) map to -1."""
    l=np.asarray(l);u,inv=np.unique(l,return_inverse=True);inv=inv.astype(np.int64)
    if u[0]<0:inv-=1
    return inv,int((u>=0).sum())

def contingency(a,b,na,nb):
    ok=(a>=0)&(b>=0)
    return sparse.coo_matrix((np.ones(ok.sum(),np.float64),(a[ok],b[ok])),shape=(na,nb)).tocsr()

def best_match_jaccard(a,b,na,nb):
    """For each community of a, the max Jaccard with a community of b."""
    C=contingency(a,b,na,nb);sa=np.bincount(a[a>=0],minlength=na).astype(np.float64);sb=np.bincount(b[b>=0],minlength=nb).astype(np.float64)
    out=np.zeros(na)
    C=C.tocsr()
    for i in range(na):
        s,e=C.indptr[i],C.indptr[i+1]
        if e==s:continue
        n=C.data[s:e];j=C.indices[s:e]
        out[i]=np.max(n/(sa[i]+sb[j]-n))
    return out

def containment(fine,coarse,nf,nc):
    """For each fine community, the largest share of its images in one coarse community."""
    C=contingency(fine,coarse,nf,nc).tocsr();sf=np.bincount(fine[fine>=0],minlength=nf).astype(np.float64)
    mx=np.zeros(nf)
    for i in range(nf):
        s,e=C.indptr[i],C.indptr[i+1]
        if e>s:mx[i]=C.data[s:e].max()/sf[i]
    return mx

def ari_nmi(a,b):
    from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
    ok=(a>=0)&(b>=0)
    return float(adjusted_rand_score(a[ok],b[ok])),float(normalized_mutual_info_score(a[ok],b[ok]))

def entropy_share(counts):
    p=counts/np.maximum(counts.sum(axis=1,keepdims=True),1);
    with np.errstate(divide='ignore',invalid='ignore'):h=-np.nansum(np.where(p>0,p*np.log(p),0),axis=1)
    return h/np.log(counts.shape[1]),p.max(axis=1)

def community_columns(l,nc,P):
    """Per-community columns from the dense labels l (noise = -1)."""
    import pandas as pd
    ok=l>=0;idx=np.flatnonzero(ok);lab=l[ok]
    size=np.bincount(lab,minlength=nc)
    df=pd.DataFrame(dict(community=np.arange(nc),size=size))
    # support
    ret=P['retained'][idx];df['retained_median']=pd.Series(ret).groupby(lab).median().reindex(range(nc)).to_numpy()
    df['retained_q10']=pd.Series(ret).groupby(lab).quantile(.1).reindex(range(nc)).to_numpy()
    # source composition
    src=P['source_code'][idx];ns=P['n_sources']
    cnt=sparse.coo_matrix((np.ones(len(idx)),(lab,src)),shape=(nc,ns)).toarray()
    h,dom=entropy_share(cnt);df['source_entropy']=h;df['source_dominant_share']=dom;df['source_dominant']=np.array(P['sources'])[cnt.argmax(1)]
    corpus=P['source_corpus_share'];df['source_kl_vs_corpus']=np.nansum(np.where(cnt>0,cnt/np.maximum(cnt.sum(1,keepdims=True),1)*np.log((cnt/np.maximum(cnt.sum(1,keepdims=True),1))/corpus[None,:]),0),axis=1)
    # capture day
    day=P['day_code'][idx];key=lab.astype(np.int64)*np.int64(P['n_days'])+day
    u,c=np.unique(key,return_counts=True);comm=u//P['n_days'];best=np.zeros(nc)
    order=np.argsort(-c);seen=np.zeros(nc,bool)
    for o in order:
        if not seen[comm[o]]:best[comm[o]]=c[o];seen[comm[o]]=True
    df['capture_day_dominant_share']=best/np.maximum(size,1)
    # spatial spread
    blk=P['block_code'][idx];key=lab.astype(np.int64)*np.int64(P['n_blocks'])+blk
    u,c=np.unique(key,return_counts=True);comm=u//P['n_blocks']
    df['blocks_occupied']=np.bincount(comm,minlength=nc)
    best=np.zeros(nc);seen=np.zeros(nc,bool)
    for o in np.argsort(-c):
        if not seen[comm[o]]:best[comm[o]]=c[o];seen[comm[o]]=True
    df['modal_block_share']=best/np.maximum(size,1)
    dist=np.full(nc,np.nan);rng=np.random.default_rng(0);xy=P['xy']
    order=np.argsort(lab,kind='stable');starts=np.searchsorted(lab[order],np.arange(nc));ends=np.searchsorted(lab[order],np.arange(nc),side='right')
    for cid in np.flatnonzero(size>=BIG):
        sel=idx[order[starts[cid]:ends[cid]]]
        if len(sel)>SAMPLE:sel=rng.choice(sel,SAMPLE,replace=False)
        p=xy[sel];d=np.sqrt(((p[:,None,:]-p[None,:,:])**2).sum(-1));dist[cid]=d[np.triu_indices(len(p),1)].mean()/1000
    df['mean_pairwise_km_sample']=dist
    return df

def place():
    import pyarrow.parquet as pq
    original=np.load(GEO/'original_row.npy')
    man=pq.read_table(GEO/'manifest.parquet',columns=['lv95_easting','lv95_northing','source','capture_date']).to_pandas()
    xy=np.stack([man.lv95_easting.to_numpy(),man.lv95_northing.to_numpy()],1)
    src=man.source.astype(str).to_numpy();sources,src_code=np.unique(src,return_inverse=True)
    day=man.capture_date.astype(str).to_numpy();days,day_code=np.unique(day,return_inverse=True)
    b=np.floor(xy/BLOCK_M).astype(np.int64);bkey=b[:,0]*100000+b[:,1];blocks,block_code=np.unique(bkey,return_inverse=True)
    retained=np.load(M.OUT/'retained_regions.npy')[original].astype(np.int16)
    return dict(xy=xy,sources=sources.tolist(),source_code=src_code.astype(np.int64),n_sources=len(sources),
        source_corpus_share=np.bincount(src_code,minlength=len(sources))/len(src_code),
        day_code=day_code.astype(np.int64),n_days=len(days),block_code=block_code.astype(np.int64),n_blocks=len(blocks),retained=retained)

def battery():
    rng=np.random.default_rng(0);n=5000
    a=rng.integers(0,10,n);b=a.copy();b[:500]=rng.integers(0,10,500)
    la,na=relabel(a);lb,nb=relabel(b)
    j=best_match_jaccard(la,lb,na,nb);assert j.min()>.6 and j.max()<=1
    same=best_match_jaccard(la,la,na,na);assert np.allclose(same,1)
    coarse=la//5;lc,ncc=relabel(coarse);cont=containment(la,lc,na,ncc);assert np.allclose(cont,1)
    ari,nmi=ari_nmi(la,lb);assert .5<ari<1 and .5<nmi<1
    noise=la.copy();noise[:100]=-1;ln,nn=relabel(noise);assert nn==10 and ln.min()==-1
    h,d=entropy_share(np.array([[10,0,0],[5,5,0],[4,3,3]]));assert h[0]==0 and abs(h[1]-np.log(2)/np.log(3))<1e-9 and d[0]==1
    OUT.mkdir(parents=True,exist_ok=True)
    M.save(OUT/'columns_battery.json',dict(complete=True,checks=7,script_sha256=M.sha(__file__)))
    print('scale columns battery PASS 7',flush=True)

def run():
    import pandas as pd
    assert json.loads((OUT/'columns_battery.json').read_text())['script_sha256']==M.sha(__file__)
    (OUT/'columns').mkdir(exist_ok=True)
    P=place();print('place data ready',flush=True)
    labels={};counts={};summary={}
    for res in RESOLUTIONS:
        for seed in SEEDS+([100] if res==1.0 else []):
            p=config.leiden_labels_path_tag(TAG,K,GT,res,seed)
            if not os.path.exists(p):continue
            l,nc=relabel(np.load(p));labels[(res,seed)]=l;counts[(res,seed)]=nc
    # HDBSCAN tiers as extra partitions
    import glob
    for p in sorted(glob.glob(str(GEO.parent/'outputs_v2_vitl_maskaware_regionmean_geometry'/f'hdbscan_full_{TAG}_hdbscan_*_labels.npy'))):
        name=Path(p).name.replace(f'hdbscan_full_{TAG}_hdbscan_','').replace('_labels.npy','')
        l,nc=relabel(np.load(p));labels[('hdbscan',name)]=l;counts[('hdbscan',name)]=nc
    print('partitions loaded',len(labels),flush=True)
    for key,l in labels.items():
        t0=time.time();nc=counts[key];df=community_columns(l,nc,P)
        # seed stability at the same resolution
        if key[0]!='hdbscan':
            res,seed=key;others=[s for s in SEEDS if s!=seed and (res,s) in labels]
            for s in others:df[f'best_jaccard_vs_seed{s}']=best_match_jaccard(l,labels[(res,s)],nc,counts[(res,s)])
            if others:df['best_jaccard_mean']=df[[f'best_jaccard_vs_seed{s}' for s in others]].mean(1)
            # containment in the next coarser resolution (same seed)
            i=RESOLUTIONS.index(res)
            if i>0 and (RESOLUTIONS[i-1],seed) in labels:df['containment_next_coarser']=containment(l,labels[(RESOLUTIONS[i-1],seed)],nc,counts[(RESOLUTIONS[i-1],seed)])
        name=f'leiden_r{key[0]}_s{key[1]}' if key[0]!='hdbscan' else f'hdbscan_{key[1]}'
        df.to_parquet(OUT/'columns'/f'{name}.parquet',index=False)
        size=df['size'].to_numpy()
        summary[name]=dict(communities=int(nc),noise=int((l<0).sum()),singletons=int((size==1).sum()),
            communities_ge100=int((size>=100).sum()),share_in_ge100=float(size[size>=100].sum()/len(l)),largest_share=float(size.max()/len(l)),
            size_q50=float(np.median(size)),size_q90=float(np.quantile(size,.9)),
            weighted_best_jaccard=(float(np.average(df['best_jaccard_mean'],weights=size)) if 'best_jaccard_mean' in df else None),
            weighted_containment=(float(np.average(df['containment_next_coarser'],weights=size)) if 'containment_next_coarser' in df else None),
            weighted_source_dominant_share=float(np.average(df['source_dominant_share'],weights=size)),
            weighted_capture_day_share=float(np.average(df['capture_day_dominant_share'],weights=size)),
            weighted_modal_block_share=float(np.average(df['modal_block_share'],weights=size)),
            median_pairwise_km_ge100=float(np.nanmedian(df['mean_pairwise_km_sample'])) if np.isfinite(df['mean_pairwise_km_sample']).any() else None,
            seconds=time.time()-t0)
        print('columns',name,summary[name]['communities'],f'{time.time()-t0:.0f}s',flush=True)
    # ARI / NMI between seeds per resolution
    agreement={}
    for res in RESOLUTIONS:
        pairs=[(a,b) for a in SEEDS for b in SEEDS if a<b and (res,a) in labels and (res,b) in labels]
        if pairs:agreement[str(res)]={f'{a}-{b}':dict(zip(('ari','nmi'),ari_nmi(labels[(res,a)],labels[(res,b)]))) for a,b in pairs}
    if (1.0,0) in labels and (1.0,100) in labels:agreement['1.0_cpu_vs_cugraph']=dict(zip(('ari','nmi'),ari_nmi(labels[(1.0,0)],labels[(1.0,100)])))
    M.save(OUT/'summary.json',dict(complete=True,resolutions=RESOLUTIONS,seeds=SEEDS,partitions=summary,seed_agreement=agreement,
        script_sha256=M.sha(__file__),note='columns at every scale; nothing selected'))
    print('scale columns complete',len(summary),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','run']);a=ap.parse_args()
    battery() if a.mode=='battery' else run()
