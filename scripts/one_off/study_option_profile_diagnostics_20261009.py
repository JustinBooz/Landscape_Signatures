#!/usr/bin/env python3
"""Exact all-coordinate recurrence/local dispersion for the review candidates.

Distances scan the entire supported capture reference. No all-pairs matrix.
These are capture-distribution diagnostics, not human outcomes or independence.
"""
import json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
from build_study_model_options_20261009 import load,arrays,distances,dump,sha

def run():
    c,r,out,s=load();q=pd.read_parquet(out/'review_options.parquet' if (out/'review_options.parquet').exists() else out/'coverage_options.parquet').drop_duplicates('capture_id');ids=q.capture_id.to_numpy();n=len(ids)
    centres=np.empty((n,s['axes']),np.float64);found=np.zeros(n,bool)
    lookup={int(cid):i for i,cid in enumerate(ids)}
    for cap,z in arrays(s):
        target=np.flatnonzero(np.isin(cap,ids))
        for t in target:centres[lookup[int(cap[t])]]=z[t];found[lookup[int(cap[t])]]=True
    assert found.all();np.savez_compressed(out/'option_model_coordinates.npz',capture_id=ids,scores=centres.astype(np.float32))
    m=pq.read_table(r/'release/places/capture_locations.parquet',columns=['capture_id','capture_e','capture_n','source_code','season']).to_pandas();maxid=int(m.capture_id.max())+1
    xy=np.full((maxid,2),np.nan);xy[m.capture_id]=m[['capture_e','capture_n']];src=np.full(maxid,-1,np.int8);season=src.copy();src[m.capture_id]=m.source_code;season[m.capture_id]=m.season
    radii=[512,1024,2048];local={};tree=cKDTree(m[['capture_e','capture_n']].to_numpy());mid=m.capture_id.to_numpy()
    for i,cid in enumerate(ids):
        for rad in radii:
            rr=mid[tree.query_ball_point(xy[cid],rad)];rr=rr[rr!=cid]
            local[i,rad]=dict(ids=np.sort(rr),sum=np.zeros(s['axes']),sum_norm2=0.,count=0)
    del tree,m
    best=np.full(n,np.inf);bestid=np.full(n,-1,np.int64);matched=best.copy();matchedid=bestid.copy();start=time.time()
    for part,(cap,z) in enumerate(arrays(s)):
        for a in range(0,len(cap),4096):
            cc=cap[a:a+4096];x=np.asarray(z[a:a+4096],np.float64);d=distances(x,centres)
            geo2=((xy[cc,None,:]-xy[ids][None,:,:])**2).sum(2);far=geo2>=10000**2
            d[~far]=np.inf;j=d.argmin(0);value=d[j,np.arange(n)];better=value<best;best[better]=value[better];bestid[better]=cc[j[better]]
            same=(src[cc,None]==src[ids][None,:])&(season[cc,None]==season[ids][None,:])&(season[cc,None]>=0)&(season[cc,None]<4)&(src[cc,None]>=0);d[~same]=np.inf;j=d.argmin(0);value=d[j,np.arange(n)];better=value<matched;matched[better]=value[better];matchedid[better]=cc[j[better]]
        for (i,rad),v in local.items():
            # All shard capture IDs are sorted. Binary search avoids a geographic
            # pair matrix and does not move a candidate to a grid.
            wanted=v['ids'];ii=np.searchsorted(cap,wanted);use=ii<len(cap);ii=ii[use];ww=wanted[use];ii=ii[cap[ii]==ww]
            if len(ii):
                xx=np.asarray(z[ii],np.float64);v['sum']+=xx.sum(0);v['sum_norm2']+=np.einsum('ij,ij->',xx,xx);v['count']+=len(ii)
        if part%32==0:print(json.dumps(dict(stage='recurrence_local_dispersion',shard=part,candidates=n,seconds=time.time()-start)),flush=True)
    result={}
    for i,cid in enumerate(ids):
        l={}
        for rad in radii:
            v=local[i,rad];assert v['count']==len(v['ids']);cnt=v['count']
            variance=max(0.,v['sum_norm2']/cnt-np.dot(v['sum']/cnt,v['sum']/cnt)) if cnt else None
            l[str(rad)]=dict(other_captures=cnt,rms_distance_from_local_mean=float(np.sqrt(variance)) if variance is not None else None)
        result[str(cid)]=dict(nearest_at_least_10km=dict(capture_id=int(bestid[i]),model_distance=float(best[i]),geographic_distance_m=float(np.linalg.norm(xy[bestid[i]]-xy[cid]))),same_source_season_nearest_at_least_10km=dict(capture_id=int(matchedid[i]),model_distance=float(matched[i])) if matchedid[i]>=0 else None,local=l)
    dump(out/'option_profile_diagnostics.json',result);dump(out/'option_profile_receipt.json',dict(candidates=n,reference_captures=s['captures'],coordinates=s['axes'],distant_exclusion_m=10000,local_radii_m=radii,metric=c['metric'],all_reference_captures_scanned=True,no_coordinate_independence_claim=True,unknown_season_excluded_from_season_matching=True,code_sha256=sha(__file__),seconds=time.time()-start))

if __name__=='__main__':run()
