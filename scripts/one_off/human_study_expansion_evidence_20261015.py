#!/usr/bin/env python3
"""Exact interval building evidence and local all-provider metadata inventory."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import json,argparse,hashlib
import numpy as np,pandas as pd,pyarrow.parquet as pq
from scipy.spatial import cKDTree
import human_study_expansion_20261015 as E
from human_study_reselection_photos_20261013 import write,clean,identity

def rank():
    d=pd.read_parquet(E.DATA/'regional_buildings.parquet')
    ids=set(d.EGID);parts=[]
    for p in sorted((E.ROOT/'outputs/human_study_20261001/environment_metadata_cpu_20261007/sources/gwr').glob('part-*.parquet')):
        t=pq.read_table(p,use_threads=False).to_pandas();parts.append(t[t.EGID.isin(ids)])
    flags=pd.concat(parts,ignore_index=True)
    d=d[['EGID','GDEKT','GGDENAME','GBEZ']].merge(flags,on='EGID',validate='one_to_one')
    use=d.is_existing&d.coordinate_valid&d.year_valid&~d.year_period_conflict&d.ground_area_valid
    residential=d.GKLAS.isin([1110,1121,1122,1130])|d.GANZWHG.gt(0)
    underground=d.GBEZ.fillna('').str.contains(r'^(?:Tiefgarage|unterird|Souterrain|Garage souterrain|Autorimessa sotterranea|Parcheggio sotterraneo)',case=False,regex=True)
    d=d[use&residential&~underground&~d.GKLAS.eq(1242)].reset_index(drop=True)
    d.to_parquet(E.DATA/'verified_residential_buildings.parquet',index=False)
    xy=d[['GKODE','GKODN']].to_numpy();tree=cKDTree(xy);years=d.GBAUJ.to_numpy();areas=d.GAREA.to_numpy();records=[]
    for seed in json.loads((E.DATA/'regional_seeds.json').read_text()):
        p=E.DATA/'sites'/seed['site']/'pairs_10m.parquet'
        if not p.exists():continue
        q=pd.read_parquet(p)
        for row in q.to_dict('records'):
            a=np.array([row['before_e'],row['before_n']]);b=np.array([row['after_e'],row['after_n']]);dist=float(np.linalg.norm(a-b));assert dist<=10+1e-8
            ix=np.array(tree.query_ball_point(a,500),int);da=np.linalg.norm(xy[ix]-a,axis=1);dz=np.linalg.norm(xy[ix]-b,axis=1)
            interval=(years[ix]>row['before_year'])&(years[ix]<row['after_year']);stats={}
            for radius in [100,250,500]:
                keep=ix[interval&(da<=radius)&(dz<=radius)]
                stats[str(radius)]=dict(buildings=len(keep),registered_ground_area_m2=float(areas[keep].sum()),registered_dwellings=float(d.GANZWHG.iloc[keep].sum()),years=sorted(set(years[keep].astype(int).tolist())),egids=d.EGID.iloc[keep].astype(int).tolist())
            key=hashlib.sha256('|'.join(str(row[k]) for k in ['before_provider','before_pano_id','before_build_id','after_provider','after_pano_id','after_build_id']).encode()).hexdigest()[:20]
            row.update(pair_id=key,site=seed['site'],query_municipality=seed['label'],canton=seed['grid']['GDEKT'],metrics=stats);records.append(row)
    # Keep every retrieved pair in the audit; review representatives are a budgeted output, never claimed exhaustive.
    records.sort(key=lambda r:(-r['metrics']['250']['registered_ground_area_m2'],-r['metrics']['250']['buildings'],r['separation_m']))
    selected=[]
    for seed in json.loads((E.DATA/'regional_seeds.json').read_text()):
        pool=[r for r in records if r['site']==seed['site'] and r['before_year']<=2014 and r['metrics']['250']['buildings']>=3]
        if not pool:continue
        best=pool[0];selected.append(best)
    write(E.OUT/'TEMPORAL_CONSTRUCTION_RANKING.json',dict(complete=True,records=records,review_pairs=selected,scope='All retrieved <=10 m pairs at sixteen ranked VS/TI residential construction neighborhoods; provider search is bounded, not exhaustive.',rule='Descending residential registered ground-area sum within 250 m of BOTH exact cameras, with valid nonconflicting construction year strictly inside capture years; tie building count then smaller camera displacement. 100/500 m retained. Initial review takes one strongest older-than-2015 pair per queried neighborhood with >=3 interval buildings.',limitations=['Current surviving registry buildings, not net change or visibility.','Several EGIDs are not proof of distinct projects.','Independent project/orthophoto evidence and exact panoramas must be checked.']))
    print('RANKED',len(records),'REVIEW',[(r['site'],r['query_municipality'],r['before_date'],r['after_date'],round(r['separation_m'],2),r['metrics']['250']['registered_ground_area_m2'],r['metrics']['250']['buildings']) for r in selected],flush=True)

def local():
    seeds=json.loads((E.DATA/'regional_seeds.json').read_text())+json.loads((E.DATA/'river_seeds.json').read_text())
    xy=np.array([[s['e'],s['n']] for s in seeds]);tree=cKDTree(xy)
    source=E.ROOT/'graph_pipeline/outputs_v2_7b/manifest.parquet';folder=E.DATA/'local';folder.mkdir(exist_ok=True)
    cols=['global_index','image_uid','source','pano_id','mapillary_image_id','capture_date','lv95_easting','lv95_northing','lat','lon','sample_key','image_type','camera_type']
    allrows=[];n=0
    for i,batch in enumerate(pq.ParquetFile(source).iter_batches(batch_size=131072,columns=cols,use_threads=False)):
        n+=batch.num_rows;p=folder/f'part-{i:04d}.parquet'
        if p.exists():allrows.append(pd.read_parquet(p));continue
        d=batch.to_pandas();d=d[np.isfinite(d.lv95_easting)&np.isfinite(d.lv95_northing)].copy()
        dist,near=tree.query(d[['lv95_easting','lv95_northing']].to_numpy(),workers=1);d['site']=[seeds[k]['site'] for k in near];d['query_distance_m']=dist;d=d[dist<=450];d.to_parquet(p,index=False);allrows.append(d)
    d=pd.concat(allrows,ignore_index=True);d.to_parquet(folder/'held_images.parquet',index=False)
    # Mixed providers use ISO strings and epoch milliseconds; parse each independently.
    def capture_year(value):
        if pd.isna(value):return float('nan')
        text=str(value).strip()
        try:
            numeric=float(text)
        except ValueError:
            stamp=pd.to_datetime(text,errors='coerce',utc=True)
        else:
            if abs(numeric)<100000000:return float('nan')
            stamp=pd.to_datetime(numeric,unit='ms' if abs(numeric)>1e11 else 's',errors='coerce',utc=True)
        return float('nan') if pd.isna(stamp) else stamp.year
    d['year']=d.capture_date.map(capture_year)
    stats=d.groupby(['site','source'],dropna=False).agg(images=('global_index','size'),panorama_ids=('pano_id','nunique'),first_year=('year','min'),last_year=('year','max')).reset_index()
    write(E.OUT/'LOCAL_PROVIDER_INVENTORY.json',dict(complete=True,national_manifest_rows=n,local_image_rows=len(d),manifest=identity(source),records=stats.to_dict('records'),scope='All manifest rows checked around current query centres; source labels do not prove spherical imagery, to verify exact metadata. Missing dates retained. Nearest-centre assignment for overlapping windows.'))
    print('LOCAL_INVENTORY',len(d),'images',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['rank','local']);a=p.parse_args();globals()[a.stage]()
