#!/usr/bin/env python3
"""Resumable extension of the verified temporal inventory; no representation fitting."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import argparse, json, hashlib, shutil, datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import study_temporal_candidates_20261008 as M
import study_temporal_support_20261008 as S
from human_study_reselection_photos_20261013 import clean
ROOT=M.ROOT
OUT=ROOT/'outputs/human_study_20261001/temporal30_20261015'
DATA=Path('/media/jubooz/EXTERNAL_2/human_study_temporal30_20261015')
OLD=Path('/media/jubooz/EXTERNAL_2/human_study_option_c_expansion_20261015')
OLDOUT=ROOT/'outputs/human_study_20261001/option_c_expansion_20261015'
OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
M.OUT=DATA
def write(name,obj):M.dump(OUT/name,clean(obj))
def seeds():
    cells=pd.read_parquet(OLD/'all_regional_grid_scores.parquet');rows=[]
    for canton in ['VS','TI']:
        centers=[]
        for r in cells[cells.GDEKT.eq(canton)&cells.buildings.ge(3)].to_dict('records'):
            xy=np.array([r['cell_e']+125,r['cell_n']+125])
            if any(np.linalg.norm(xy-z)<250 for z in centers):continue
            centers.append(xy);lon,lat=M.INV.transform(*xy)
            rows.append(dict(site=f'{canton.lower()}_{len(centers):02d}',label=r['municipality'],lat=lat,lon=lon,e=float(xy[0]),n=float(xy[1]),origin='ranked residential construction grid; provider query budget, not study eligibility',grid=r))
            if len(centers)==40:break
    M.dump(DATA/'seeds.json',rows)
    # Reuse immutable prior site receipts and cached responses; preserve their original generation.
    for s in rows:
        src=OLD/'sites'/s['site'];dest=DATA/'sites'/s['site']
        if src.exists() and not dest.exists():dest.parent.mkdir(exist_ok=True);dest.symlink_to(src,target_is_directory=True)
    for dirname in ['http','apple_tiles']:
        dst=DATA/dirname;dst.mkdir(exist_ok=True)
        for p in (OLD/dirname).glob('*.json'):
            q=dst/p.name
            if not q.exists():q.symlink_to(p)
    write('BRIEF.json',dict(request='Find 30 additional temporal panorama pairs beyond the four delivered 2026-10-15.',created=datetime.datetime.now(datetime.timezone.utc).isoformat(),target=30,max_camera_displacement_m=10,prior_pair_ids=['f3df34e6928722cf9bc9','db174e39f46e183d828a','c3bef565a58d755bff3a','05e867733cfacfd65acd'],scope='Expand ranked Valais/Ticino construction neighborhoods and investigate documented river restorations. Every recommendation needs independent dated geospatial evidence and exact-image review. No inference of visibility from registry values. No claim of an exhaustive provider history search.',query_budget=dict(regional_centers=80,previous_centers_reused=16,new_centers=64,max_google_history_probes_per_center=24,google_lattice_spacing_m=75,coverage_tiles_per_center=9,endpoint_radius_m=400),query_center_deduplication='250 m between query centres only, not eligibility or independence.',review_policy='Prioritize older endpoints and high dated residential ground area within both 100 m camera discs. Retain 250/500 m sensitivity. Deduplicate repeated camera pairs and substantially identical building groups when constructing the menu. Preserve failures and exact evidence; do not pad the requested 30 with unverified pairs.',inputs={p.name:M.sha(p) for p in [OLD/'all_regional_grid_scores.parquet',OLD/'verified_residential_buildings.parquet']}))
    print('SEEDS',len(rows),flush=True)
def query():
    M.query()
    for s in json.loads((DATA/'seeds.json').read_text()):
        d=DATA/'sites'/s['site'];p=d/'panoramas.parquet'
        if not p.exists() or (d/'pairs_10m.parquet').exists():continue
        q=S.fast_pairs(pd.read_parquet(p));M.save_frame(d/'pairs_10m.parquet',q)
    write('QUERY_COMPLETE.json',dict(complete=True,sites=len(json.loads((DATA/'seeds.json').read_text())),scope='Retrieved metadata, not visually verified recommendations.'))
def rank():
    d=pd.read_parquet(OLD/'verified_residential_buildings.parquet');xy=d[['GKODE','GKODN']].to_numpy();tree=cKDTree(xy);years=d.GBAUJ.to_numpy();area=d.GAREA.to_numpy();dw=d.GANZWHG.fillna(0).to_numpy();egids=d.EGID.to_numpy();records=[]
    for seed in json.loads((DATA/'seeds.json').read_text()):
        p=DATA/'sites'/seed['site']/'pairs_10m.parquet'
        if not p.exists():continue
        for r in pd.read_parquet(p).to_dict('records'):
            a=np.array([r['before_e'],r['before_n']]);b=np.array([r['after_e'],r['after_n']]);dist=float(np.linalg.norm(a-b));assert dist<=10+1e-8
            ix=np.array(tree.query_ball_point(a,500),int);da=np.linalg.norm(xy[ix]-a,axis=1);db=np.linalg.norm(xy[ix]-b,axis=1);interval=(years[ix]>r['before_year'])&(years[ix]<r['after_year']);stats={}
            for radius in [100,250,500]:
                keep=ix[interval&(da<=radius)&(db<=radius)]
                stats[str(radius)]=dict(buildings=len(keep),registered_ground_area_m2=float(area[keep].sum()),registered_dwellings=float(dw[keep].sum()),years=sorted(set(years[keep].astype(int).tolist())),egids=egids[keep].astype(int).tolist())
            key=hashlib.sha256('|'.join(str(r[k]) for k in ['before_provider','before_pano_id','before_build_id','after_provider','after_pano_id','after_build_id']).encode()).hexdigest()[:20]
            r.update(pair_id=key,site=seed['site'],query_municipality=seed['label'],canton=seed['grid']['GDEKT'],metrics=stats);records.append(r)
    unique={r['pair_id']:r for r in records};records=list(unique.values());records.sort(key=lambda r:(-r['metrics']['100']['registered_ground_area_m2'],-r['metrics']['100']['buildings'],r['separation_m']))
    old=json.loads((OLDOUT/'NEAR_FIELD_PAIRS.json').read_text())['records'];priorids=json.loads((OUT/'BRIEF.json').read_text())['prior_pair_ids'];prior=[r for r in old if r['pair_id'] in priorids]
    selected=[]
    for r in records:
        if r['pair_id'] in priorids or r['before_year']>2014 or r['after_provider']!='apple' or r['metrics']['100']['buildings']<3:continue
        eg=set(r['metrics']['100']['egids'])
        # Review-order deduplication, not population eligibility: later alternatives remain recorded.
        if any(len(eg&set(q['metrics']['100']['egids']))/max(1,len(eg|set(q['metrics']['100']['egids'])))>.5 for q in prior+selected):continue
        selected.append(r)
        if len(selected)>=70:break
    write('RANKING.json',dict(complete=(OUT/'QUERY_COMPLETE.json').exists(),retrieved_unique_pairs=len(records),records=records,review_queue=selected,review_order='100 m interval ground area, count, smaller camera displacement. Before <=2014, Apple after, >=3 dated buildings for this first review batch. Review-order deduplication Jaccard >0.5 of 100 m EGIDs against delivered and queued sites; all alternatives retained. This is an operational review policy, not a validated perceptual threshold.'))
    print('RANKED',len(records),'REVIEW',len(selected),flush=True)
    for i,r in enumerate(selected):print(i,r['site'],r['query_municipality'],r['before_date'],r['after_date'],round(r['separation_m'],2),r['metrics']['100']['buildings'],r['metrics']['100']['registered_ground_area_m2'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['seeds','query','rank']);a=p.parse_args();globals()[a.stage]()
