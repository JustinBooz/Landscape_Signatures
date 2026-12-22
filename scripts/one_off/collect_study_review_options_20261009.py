#!/usr/bin/env python3
"""Collect numerical alternatives around fitted coverage prototypes; no photo labels."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
from build_study_model_options_20261009 import load,arrays,distances,dump,sha

def collect():
    c,r,out,s=load();state=json.loads((out/'coverage/state.json').read_text())
    assert state['next_iteration']==c['coverage_iterations']
    centres=np.load(out/'coverage'/state['centres']);k=len(centres)
    frame=pq.read_table(r/'release/places/capture_locations.parquet',columns=['capture_id','capture_e','capture_n','source_code','year','season','n_supported_views']).to_pandas()
    size=int(frame.capture_id.max())+1;xy=np.full((size,2),np.nan);xy[frame.capture_id]=frame[['capture_e','capture_n']]
    cells=np.floor(xy/1000).astype(np.int32);unique,cell=np.unique(cells,axis=0,return_inverse=True);nc=len(unique)
    best=np.full((k,nc),np.inf);bestid=np.full((k,nc),-1,np.int64);nearest=np.full(size,np.nan,np.float32);assignment=np.full(size,-1,np.int8)
    count=np.zeros(k,np.int64);total=0.;seen=np.zeros(size,bool);began=time.time()
    for shard,(ids,values) in enumerate(arrays(s)):
        assert not seen[ids].any();seen[ids]=True
        for a in range(0,len(ids),4096):
            ii=ids[a:a+4096];x=np.asarray(values[a:a+4096],np.float64);dd=distances(x,centres);g=dd.argmin(1);dist=dd[np.arange(len(ii)),g]
            nearest[ii]=dist;assignment[ii]=g;total+=dist.sum();count+=np.bincount(g,minlength=k)
            for j in range(k):
                take=np.flatnonzero(g==j)
                if not len(take):continue
                order=np.lexsort((ii[take],dist[take],cell[ii[take]]));take=take[order];cc=cell[ii[take]]
                first=np.r_[True,cc[1:]!=cc[:-1]];take=take[first];cc=cc[first];ci=ii[take];dv=dist[take]
                better=(dv<best[j,cc])|((dv==best[j,cc])&(ci<bestid[j,cc]));cc=cc[better];ci=ci[better];dv=dv[better]
                best[j,cc]=dv;bestid[j,cc]=ci
        if shard%32==0:print(json.dumps(dict(stage='alternatives',shard=shard,captures=int(seen.sum()))),flush=True)
    assert int(seen.sum())==s['captures']
    pq.write_table(pa.table(dict(capture_id=np.flatnonzero(seen),coverage_group=assignment[seen],distance_to_prototype=nearest[seen])),out/'all_capture_coverage.parquet',compression='zstd')
    allrows=[];options=[]
    for j in range(k):
        use=np.flatnonzero(bestid[j]>=0);order=np.lexsort((bestid[j,use],best[j,use]));use=use[order];chosen=[]
        for rank,ci in enumerate(use,1):
            ident=int(bestid[j,ci]);row=dict(coverage_group=j+1,capture_id=ident,distance_to_prototype=float(best[j,ci]),display_cell_rank=rank)
            allrows.append(row)
            if len(chosen)<8 and (not chosen or np.linalg.norm(xy[ident]-xy[chosen],axis=1).min()>=1000):
                options.append(dict(**row,option_number=len(chosen)+1,reason='nearest model profile in a different review location'));chosen.append(ident)
    pd.DataFrame(allrows).to_parquet(out/'all_geographic_review_alternatives.parquet',index=False)
    pd.DataFrame(options).merge(frame,on='capture_id',validate='many_to_one').to_parquet(out/'coverage_options.parquet',index=False)
    dump(out/'coverage/OPTIONS.json',dict(captures_scanned=int(seen.sum()),axes=s['axes'],groups=k,group_counts=count.tolist(),mean_nearest_prototype_distance=float(total/seen.sum()),review_options=len(options),all_geographic_alternatives=len(allrows),display_rule='All captures scanned; nearest to its assigned prototype retained per 1km computational cell, then eight options per group separated by >=1km for review. Cells and spacing organize display only; every capture remains in all_capture_coverage.parquet. No final design restriction.',seconds=time.time()-began,prototype_sha256=sha(out/'coverage'/state['centres']),implementation_sha256=sha(__file__),not_certified=['final 18-image selection','D-efficiency','semantic quality','temporal model change']))

def metadata():
    c,r,out,s=load();options=pd.read_parquet(out/'review_options.parquet' if (out/'review_options.parquet').exists() else out/'coverage_options.parquet');ids=set(options.capture_id);base=Path(c['metadata_root']);parts=[]
    for p in sorted((base/'captures').glob('part*.parquet')):
        block=int(p.stem.split('-')[-1]);wanted=[i for i in ids if i//50000==block]
        if wanted:parts.append(pq.read_table(p,filters=[('capture_id','in',wanted)]).to_pandas())
    if parts:pd.concat(parts).to_parquet(out/'option_canonical_metadata.parquet',index=False)
    for radius in c['radii_for_comparison_m']:
        q=out/f'metadata_r{radius}';assert (q/'DONE.json').exists();parts=[]
        for p in sorted(q.glob('part-*.parquet')):
            block=int(p.stem.split('-')[-1]);wanted=[i for i in ids if i//50000==block]
            if wanted:parts.append(pq.read_table(p,filters=[('capture_id','in',wanted)]).to_pandas())
        table=pd.concat(parts);assert set(table.capture_id)==ids;table.to_parquet(out/f'option_metadata_r{radius}.parquet',index=False)
    dump(out/'option_metadata_receipt.json',dict(captures=len(ids),radii=c['radii_for_comparison_m'],canonical_identity_join=True,no_primary_radius=True))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['collect','metadata']);a=ap.parse_args()
    collect() if a.action=='collect' else metadata()
