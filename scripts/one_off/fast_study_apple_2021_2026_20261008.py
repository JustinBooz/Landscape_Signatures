#!/usr/bin/env python3
"""Exact array-based assembly for the registered Apple/GWR matching rules."""
import argparse,json,math,time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import study_apple_2021_2026_20261008 as M

def links(before,after,buildings,tree):
 if not len(before) or not len(after):return []
 bxy=before[['e','n']].to_numpy(dtype=np.float64);axy=after[['e','n']].to_numpy(dtype=np.float64);gxy=buildings[['GKODE','GKODN']].to_numpy(dtype=np.float64)
 bp=before.pano_id.to_numpy();ap=after.pano_id.to_numpy();bt=cKDTree(bxy);result=[]
 near_g=tree.query_ball_point(axy,100,return_sorted=False);near_b=bt.query_ball_point(axy,10,return_sorted=False)
 for j,(ids,near) in enumerate(zip(near_g,near_b)):
  ids=np.asarray(ids,dtype=np.int64)
  if not len(ids):continue
  for i in near:
   if bp[i]==ap[j]:continue
   common=ids[np.linalg.norm(gxy[ids]-bxy[i],axis=1)<=100]
   if len(common):result.append((i,j,common))
 return result

def assemble(before,after,buildings,matched):
 bxy=buildings[['GKODE','GKODN']].to_numpy(dtype=np.float64);egid=buildings.EGID.to_numpy();areas=buildings.GAREA.to_numpy();valid=buildings.ground_area_valid.to_numpy();years=buildings.GBAUJ.to_numpy()
 br=before.to_dict('records');ar=after.to_dict('records');stats={};rows=[];supported=set()
 for i,j,ids in matched:
  a,b=br[i],ar[j];group=tuple(ids)
  if group not in stats:
   ok=valid[ids];yy=years[ids];ee=[int(e) for e in egid[ids]]
   stats[group]=dict(building_count=len(ids),egids=ee,ground_area_sum_m2=float(np.nansum(areas[ids][ok])),ground_area_known_buildings=int(ok.sum()),buildings_2026=int((yy==2026).sum()),buildings_pre2026=int((yy<2026).sum()),building_years=sorted(set(int(y) for y in yy)))
  row=dict(stats[group],separation_m=float(math.hypot(a['e']-b['e'],a['n']-b['n'])),same_camera_type=a['camera_type']==b['camera_type'],nearest_building_before_m=float(np.linalg.norm(bxy[ids]-[a['e'],a['n']],axis=1).min()),nearest_building_after_m=float(np.linalg.norm(bxy[ids]-[b['e'],b['n']],axis=1).min()))
  for prefix,r in [('before',a),('after',b)]:
   for c in M.SCHEMA.names:row[prefix+'_'+c]=r[c]
  rows.append(row);supported.update(row['egids'])
 d=pd.DataFrame(rows)
 if len(d):
  for prefix in ('before','after'):
   for c,t in [('year','int16'),('month','int8'),('tile_x','int32'),('tile_y','int32')]:d[prefix+'_'+c]=d[prefix+'_'+c].astype(t)
 return d,supported

def reference(before,after,buildings,matched):
 bxy=buildings[['GKODE','GKODN']].to_numpy(dtype=np.float64);egids=buildings.EGID.to_numpy();records_out=[]
 for i,j,ids in matched:
  a,b=before.iloc[i],after.iloc[j];g=buildings.iloc[ids];d0=np.linalg.norm(bxy[ids]-[a.e,a.n],axis=1);d1=np.linalg.norm(bxy[ids]-[b.e,b.n],axis=1)
  row=dict(separation_m=float(math.hypot(a.e-b.e,a.n-b.n)),same_camera_type=a.camera_type==b.camera_type,building_count=len(ids),egids=[int(e) for e in egids[ids]],nearest_building_before_m=float(d0.min()),nearest_building_after_m=float(d1.min()),ground_area_sum_m2=float(g.loc[g.ground_area_valid,'GAREA'].sum()),ground_area_known_buildings=int(g.ground_area_valid.sum()),buildings_2026=int(g.GBAUJ.eq(2026).sum()),buildings_pre2026=int(g.GBAUJ.lt(2026).sum()),building_years=sorted(set(int(y) for y in g.GBAUJ)))
  for prefix,s in [('before',a),('after',b)]:
   for c in M.SCHEMA.names:row[prefix+'_'+c]=s[c]
  records_out.append(row)
 return pd.DataFrame(records_out)

def battery():
 rng=np.random.default_rng(19);b=pd.DataFrame(dict(EGID=np.arange(40),GKODE=rng.uniform(-120,120,40),GKODN=rng.uniform(-120,120,40),GAREA=rng.uniform(10,1000,40),GBAUJ=rng.choice([2022.,2023.,2024.,2025.],40),ground_area_valid=True));b.loc[0,'GAREA']=np.nan;b.loc[0,'ground_area_valid']=False
 def panos(year):
  n=180;return pd.DataFrame(dict(pano_id=[str(year*1000+k) for k in range(n)],build_id='1',lat=46.,lon=7.,e=rng.uniform(-120,120,n),n=rng.uniform(-120,120,n),date=f'{year}-06-01T00:00:00+00:00',year=year,month=6,camera_type=rng.choice(['CAR','BACKPACK'],n),heading_rad=0.,pitch_rad=0.,roll_rad=0.,tile_x=1,tile_y=1))
 a=panos(2021);z=panos(2026);z.loc[0,'pano_id']=a.loc[0,'pano_id'];tree=cKDTree(b[['GKODE','GKODN']])
 canonical=lambda ls:sorted((i,j,tuple(sorted(ids))) for i,j,ids in ls)
 r=M.pair_links(a,z,b,tree);f=links(a,z,b,tree);assert canonical(r)==canonical(f)
 x=reference(a,z,b,f);y,_=assemble(a,z,b,f);pd.testing.assert_frame_equal(x.sort_index(axis=1),y.sort_index(axis=1),check_dtype=False,check_exact=True)
 assert links(a.iloc[:0],z,b,tree)==[]
 object_a=a.astype({'e':object,'n':object});object_z=z.astype({'e':object,'n':object})
 assert canonical(links(object_a,object_z,b,tree))==canonical(r)
 mixed=pd.concat([pd.DataFrame(columns=M.SCHEMA.names),object_a],ignore_index=True)
 assert canonical(links(mixed,object_z,b,tree))==canonical(r)
 # Retain the registered exact boundary checks from the original instrument.
 tiny=pd.DataFrame(dict(EGID=[1],GKODE=[0.],GKODN=[0.]));ta=pd.DataFrame(dict(e=[90.],n=[0.],pano_id=['a']));tz=pd.DataFrame(dict(e=[100.,100.001,90.],n=[0.,0.,10.001],pano_id=['b','c','d']))
 assert canonical(links(ta,tz,tiny,cKDTree([[0.,0.]])))==[(0,0,(0,))]
 M.dump(M.OUT/'fast_matching_checks.json',dict(passed=True,random_pairs=len(f),checks=['exact pair-set parity with registered scalar instrument','every assembled scalar/list/identity exactly equals scalar reference','empty input','object-typed coordinates after empty-neighbour concatenation','inclusive10m/100m geometry boundaries'],original_sha256=M.sha(M.__file__),accelerator_sha256=M.sha(__file__),spec_sha256=M.sha(M.SPEC)))
 print(f'PASS accelerated matching: {len(f)} random pairs and all assembled fields equal scalar reference',flush=True)

def match():
 test=json.loads((M.OUT/'fast_matching_checks.json').read_text());assert test['passed'] and test['accelerator_sha256']==M.sha(__file__) and test['original_sha256']==M.sha(M.__file__) and test['spec_sha256']==M.sha(M.SPEC)
 coverage=json.loads((M.OUT/'coverage/DONE.json').read_text());assert coverage['complete'] and not coverage['failures']
 inputs=[dict(path=str(p),sha256=M.sha(p)) for p in [M.OUT/'inventory/buildings.parquet',M.OUT/'coverage/receipts.jsonl',Path(__file__),M.OUT/'fast_matching_checks.json']]
 key=M.binding('matching',inputs);dest=M.OUT/'matching';(dest/'parts').mkdir(exist_ok=True)
 buildings=pd.read_parquet(M.OUT/'inventory/buildings.parquet');buildings=buildings[buildings.query_eligible].reset_index(drop=True);tree=cKDTree(buildings[['GKODE','GKODN']]);seen={2021:set(),2026:set()};receipts={}
 for line in (M.OUT/'coverage/receipts.jsonl').read_text().splitlines():
  r=json.loads(line)
  if r['status']=='ok':receipts[tuple(r['tile'])]=r
 cache=OrderedDict()
 def load(tile):
  if tile in cache:cache.move_to_end(tile);return cache[tile]
  r=receipts.get(tile)
  if not r:return pd.DataFrame(columns=M.SCHEMA.names)
  p=M.OUT/'coverage/parsed'/r['parsed_name'];assert M.sha(p)==r['parsed_sha256']
  d=pd.read_parquet(p).drop_duplicates(['pano_id','build_id']).sort_values(['pano_id','build_id']).drop_duplicates(['date','e','n','camera_type']);cache[tile]=d
  if len(cache)>64:cache.popitem(last=False)
  return d
 scan=dest/'coverage_scan_DONE.json'
 if scan.exists():
  checkpoint=json.loads(scan.read_text());assert checkpoint['key']==key
  seen={2021:set(checkpoint['seen_2021']),2026:set(checkpoint['seen_2026'])}
 else:
  for number,(tile,r) in enumerate(receipts.items()):
   if not r['retained']:continue
   d=load(tile)
   for year in (2021,2026):
    for ids in tree.query_ball_point(d.loc[d.year.eq(year),['e','n']].to_numpy(),100):seen[year].update(ids)
   if number%5000==0:print(f'building coverage {number+1}/{len(receipts)} tiles',flush=True);M.guard()
  M.dump(scan,dict(key=key,seen_2021=sorted(seen[2021]),seen_2026=sorted(seen[2026])))
 supported=set();total=0;targets=sorted(t for t,r in receipts.items() if r['year_counts'].get('2026',0)>0)
 for number,tile in enumerate(targets):
  p=dest/'parts'/f'{tile[0]}_{tile[1]}.parquet';done=p.with_suffix('.json')
  if done.exists():
   r=json.loads(done.read_text());assert r['key']==key and M.sha(p)==r['sha256'];supported.update(r['supported_egids']);total+=r['pairs'];continue
  after=load(tile);after=after[after.year.eq(2026)].reset_index(drop=True)
  before=pd.concat([load((tile[0]+dx,tile[1]+dy)) for dx in (-1,0,1) for dy in (-1,0,1)],ignore_index=True);before=before[before.year.eq(2021)].drop_duplicates(['pano_id','build_id']).drop_duplicates(['date','e','n','camera_type']).reset_index(drop=True)
  matched=links(before,after,buildings,tree);df,local=assemble(before,after,buildings,matched);M.save(p,df)
  M.dump(done,dict(key=key,tile=list(tile),pairs=len(df),supported_egids=sorted(local),sha256=M.sha(p)));supported.update(local);total+=len(df)
  if number%100==0:print(f'matching {number+1}/{len(targets)} tiles; {total} pairs; {len(supported)} buildings',flush=True);M.guard()
 buildings['apple_2021_within100m']=[i in seen[2021] for i in range(len(buildings))];buildings['apple_2026_within100m']=[i in seen[2026] for i in range(len(buildings))];buildings['matched_pair_within10m']=buildings.EGID.isin(supported);M.save(dest/'building_coverage.parquet',buildings)
 report=dict(key=key,query_buildings=len(buildings),buildings_with_2021=len(seen[2021]),buildings_with_2026=len(seen[2026]),buildings_with_both_years=len(seen[2021]&seen[2026]),buildings_with_matched_pair=len(supported),pair_rows=total,parts=len(targets),building_coverage_sha256=M.sha(dest/'building_coverage.parquet'),scope='metadata candidates; construction completion and visible intervention not inferred',finished_at=M.stamp(),accelerator_sha256=M.sha(__file__))
 M.dump(dest/'DONE.json',report);print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['battery','all','match']);p.add_argument('--workers',type=int,default=64);p.add_argument('--rps',type=float,default=64);a=p.parse_args()
 if a.stage=='battery':battery()
 else:
  if a.stage=='all':M.inventory();M.coverage(a.workers,a.rps)
  match()
