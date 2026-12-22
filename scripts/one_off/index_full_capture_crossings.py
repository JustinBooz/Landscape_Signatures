#!/usr/bin/env python3
"""Bounded, checkpointed full-corpus metadata crossing candidates; no view certification."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import scipy
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923'
OUT=BASE/'full_capture_crossings_20260924'
SPEC=ROOT/'v2/full_capture_crossings_execution_20260924.md'
CONFIG={'radius':50.,'cap':64,'chunk':50000,'workers':1}


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def atomic_json(p,x):
    t=p.with_suffix('.tmp.json');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)


def arrays(d):
    tm=d.captured_at_ms.to_numpy()
    return {'xy':d[['lv95_easting','lv95_northing']].to_numpy(),'seq':d.sequence_id.to_numpy(),
      'pid':d.physical_id_u64.to_numpy(),'heading':d.heading_normalized_deg.to_numpy(),
      'creator':d.creator_id.to_numpy(),'tm':tm,'season':(pd.to_datetime(tm,unit='ms',utc=True).month.to_numpy()%12)//3,'zero':d.heading_zero.to_numpy()}


def pairs(d,tree,start,end,cap=64,aux=None):
    v=arrays(d) if aux is None else aux
    xy=v['xy']
    dist,idx=tree.query(xy[start:end],k=min(cap+2,len(d)),distance_upper_bound=50.,workers=1)
    if dist.ndim==1:dist=dist[:,None];idx=idx[:,None]
    ii=np.broadcast_to(np.arange(start,end)[:,None],idx.shape)
    valid=np.isfinite(dist)&(idx<len(d))&(ii!=idx)
    rank=np.cumsum(valid,axis=1);sat=int((valid.sum(1)>cap).sum());valid &= rank<=cap
    i=ii[valid];j=idx[valid];distance=dist[valid]
    seq=v['seq'];pid=v['pid']
    ok=(seq[i]!=seq[j])&(pid[i]!=pid[j]);i,j,distance=i[ok],j[ok],distance[ok]
    a=np.minimum(i,j);b=np.maximum(i,j);heading=v['heading'];delta=abs((heading[a]-heading[b]+180)%360-180)
    creator=v['creator'];tm=v['tm'];season=v['season'];z=v['zero']
    x=pd.DataFrame({'i':a,'j':b,'distance_m':distance,'heading_delta_deg':delta,'different_creator':creator[a]!=creator[b],
      'heading_zero':z[a]|z[b],'same_season':season[a]==season[b],'elapsed_days':abs(tm[a].astype(float)-tm[b])/86400000.})
    x=x.drop_duplicates(['i','j']).sort_values(['i','j']).reset_index(drop=True)
    x['primary_25m_20deg_different_creator']=(x.distance_m<=25)&(x.heading_delta_deg<=20)&x.different_creator
    x['within_10m']=x.distance_m<=10;x['heading_within_45deg']=x.heading_delta_deg<=45
    return x,sat


def main():
    toy=pd.DataFrame({'lv95_easting':[0.,1.,2.,100.],'lv95_northing':[0.]*4,'sequence_id':['a','b','a','c'],
      'physical_id_u64':[1,2,1,4],'heading_normalized_deg':[359.,1.,359.,180.],'creator_id':[1,2,1,3],
      'captured_at_ms':[1577836800000]*4,'heading_zero':[False]*4})
    tr=cKDTree(toy[['lv95_easting','lv95_northing']]);x,_=pairs(toy,tr,0,4)
    assert set(zip(x.i,x.j))=={(0,1),(1,2)};assert (x.heading_delta_deg==2).all();assert x.primary_25m_20deg_different_creator.all()
    y,_=pairs(toy,tr,1,2);assert set(zip(y.i,y.j))=={(0,1),(1,2)}
    _,sat=pairs(toy,tr,0,4,cap=1);assert sat==3
    changed=toy.copy();changed.loc[2,'sequence_id']='different';z,_=pairs(changed,tr,0,4);assert (0,2) not in set(zip(z.i,z.j))
    changed=toy.copy();changed.loc[2,'physical_id_u64']=99;z,_=pairs(changed,tr,0,4);assert (0,2) not in set(zip(z.i,z.j))
    if '--battery' in sys.argv:
        print('PASS: seven bounded neighbor/identity checks');return
    source=BASE/'capture_metadata/frames.parquet';inputs={'source':sha(source),'script':sha(Path(__file__)),'spec':sha(SPEC),'config':CONFIG,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__};key=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    OUT.mkdir(exist_ok=True);(OUT/'parts').mkdir(exist_ok=True)
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())['key']==key,'Changed generation: use another directory'
    cols=['global_index','image_uid','source','physical_id_u64','sequence_id','creator_id','captured_at_ms','heading_normalized_deg','heading_zero','lv95_easting','lv95_northing','physical_id_valid','sequence_valid','creator_valid','heading_valid','coordinates_valid','captured_at_valid','patch_decode_valid']
    d=pd.read_parquet(source,columns=cols);total=len(d)
    valid=d[['physical_id_valid','sequence_valid','creator_valid','heading_valid','coordinates_valid','captured_at_valid','patch_decode_valid']].all(axis=1)
    d=d.loc[valid].sort_values('global_index').drop_duplicates('physical_id_u64').reset_index(drop=True)
    obs=OUT/'observations.parquet'
    if not obs.exists():
        t=obs.with_suffix('.tmp.parquet');d.to_parquet(t,index=False);t.replace(obs)
    oh=sha(obs)
    if mp.exists():assert json.loads(mp.read_text())['observations_sha256']==oh
    atomic_json(mp,{'key':key,'inputs':inputs,'config':CONFIG,'input_rows':total,'eligible_unique_photos':len(d),'observations_sha256':oh,'scope':'metadata candidates; same-view and semantic validity unestablished'})
    aux=arrays(d);tree=cKDTree(aux['xy']);stats=[]
    for start in range(0,len(d),CONFIG['chunk']):
        end=min(start+CONFIG['chunk'],len(d));p=OUT/'parts'/f'{start:08d}.parquet';receipt=p.with_suffix('.json')
        if receipt.exists():
            r=json.loads(receipt.read_text());assert r['key']==key and r['output_sha256']==sha(p),'Stale/corrupt part';stats.append(r);continue
        x,sat=pairs(d,tree,start,end,aux=aux);t=p.with_suffix('.tmp.parquet');x.to_parquet(t,index=False);t.replace(p)
        r={'key':key,'start':start,'end':end,'pairs_in_part':len(x),'primary_pairs_in_part':int(x.primary_25m_20deg_different_creator.sum()),'cap_saturated_observations':sat,'output_sha256':sha(p)};atomic_json(receipt,r);stats.append(r)
        print(f'{end}/{len(d)}; candidate pairs in part {len(x)}',flush=True)
    atomic_json(OUT/'complete.json',{'complete':True,'key':key,'eligible_unique_photos':len(d),'parts':len(stats),'cap_saturated_observations':sum(x['cap_saturated_observations'] for x in stats),'part_pair_rows_not_globally_deduplicated':sum(x['pairs_in_part'] for x in stats),'checks':7})


if __name__=='__main__':main()
