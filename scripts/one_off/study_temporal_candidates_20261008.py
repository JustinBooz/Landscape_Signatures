#!/usr/bin/env python3
"""Exploratory construction/history inventory; registered temporal instrument, CPU only."""
from pathlib import Path
import argparse, datetime, hashlib, json, math, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from pyproj import Transformer
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/human_study_20261001/temporal_construction_20261008'
FOOT = ROOT/'outputs/human_study_20261001/environment_metadata_cpu_20261007/sources/footprint_features'
SPEC = ROOT/'v2/human_study_temporal_construction_20261008.md'
TR = Transformer.from_crs(4326,2056,always_xy=True)
INV = Transformer.from_crs(2056,4326,always_xy=True)
HEADERS = {'Accept':'*/*','Referer':'https://www.google.com/',
 'User-Agent':'Mozilla/5.0 (Windows NT 11.0; Win64; x64; rv:151.0) Gecko/20100101 Firefox/151.0'}
SEEDS = [
 ('freilager_school','Flurstrasse 120 Zürich'),
 ('papieri','Papieri-Platz 1 Cham'),
 ('greencity','Maneggstrasse 17 Zürich'),
 ('suurstoffi','Suurstoffi 1 Rotkreuz'),
 ('franklin','Franklinstrasse 25 Zürich'),
 ('richti','Richtiplatz 1 Wallisellen'),
 ('europaallee','Europaallee 21 Zürich'),
 ('attisholz','Attisholzstrasse 10 Riedholz'),
]

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)

def save_frame(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_suffix('.tmp.parquet');d.to_parquet(t,index=False);t.replace(p)

def dated(d):
 return d.geometry_valid.fillna(False)&d.year_valid.fillna(False)&~d.year_period_conflict.fillna(True)&d.GBAUJ.notna()

def aggregate(d):
 d=d.loc[d.geometry_valid.fillna(False)&np.isfinite(d.centroid_e)&np.isfinite(d.centroid_n)&(d.footprint_area_m2>0)].copy()
 ok=dated(d)
 d['cell_e']=np.floor(d.centroid_e/250).astype('int64')*250
 d['cell_n']=np.floor(d.centroid_n/250).astype('int64')*250
 d['dated_area']=d.footprint_area_m2.where(ok,0.)
 d['recent_area']=d.footprint_area_m2.where(ok&d.GBAUJ.between(2010,2026),0.)
 return d.groupby(['cell_e','cell_n'],as_index=False).agg(total_area=('footprint_area_m2','sum'),dated_area=('dated_area','sum'),recent_area=('recent_area','sum'),footprints=('footprint_id','size'))

def screen():
 paths=sorted(FOOT.glob('part-*.parquet'))
 inputs=[dict(path=str(p.resolve()),sha256=sha(p)) for p in paths]
 key=hashlib.sha256(json.dumps(dict(inputs=inputs,script=sha(__file__),spec=sha(SPEC)),sort_keys=True).encode()).hexdigest()
 dest=OUT/'screen';dest.mkdir(parents=True,exist_ok=True)
 manifest=dest/'binding.json'
 if manifest.exists():assert json.loads(manifest.read_text())['key']==key,'Use a new generation after input changes'
 else:dump(manifest,dict(key=key,inputs=inputs))
 frames=[]
 cols=['footprint_id','geometry_valid','centroid_e','centroid_n','footprint_area_m2','GBAUJ','year_valid','year_period_conflict']
 for i,p in enumerate(paths):
  q=dest/p.name
  if not q.exists():save_frame(q,aggregate(pq.read_table(p,columns=cols).to_pandas()))
  frames.append(pd.read_parquet(q))
 d=pd.concat(frames).groupby(['cell_e','cell_n'],as_index=False).sum()
 d['recent_share_total']=d.recent_area/d.total_area
 d['exact_year_area_coverage']=d.dated_area/d.total_area
 d=d.sort_values(['recent_area','cell_e','cell_n'],ascending=[False,True,True]).reset_index(drop=True)
 d['area_rank']=np.arange(1,len(d)+1); d['lon'],d['lat']=INV.transform(d.cell_e+125,d.cell_n+125)
 save_frame(dest/'cells.parquet',d)
 dump(dest/'DONE.json',dict(key=key,cells=len(d),footprints=int(d.footprints.sum()),output_sha256=sha(dest/'cells.parquet'),scope='current surviving full-record footprint construction burden; not historical net change'))
 print(d.head(16).to_string(index=False),flush=True)

class Session(requests.Session):
 def request(self,*a,**kw):
  kw.setdefault('timeout',25)
  r=super().request(*a,**kw);r.raise_for_status();return r

def fetch(s,url,params=None):
 h=hashlib.sha256((url+json.dumps(params,sort_keys=True)).encode()).hexdigest()
 p=OUT/'http'/f'{h}.json'
 if p.exists():return json.loads(p.read_text())['body']
 r=s.get(url,params=params)
 dump(p,dict(url=r.url,queried_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),status=r.status_code,body=r.text,body_sha256=hashlib.sha256(r.content).hexdigest()))
 return r.text

def pano_record(p,provider):
 e,n=TR.transform(p.lon,p.lat)
 dt=p.date
 return dict(provider=provider,pano_id=str(p.id),build_id=str(getattr(p,'build_id','')),
  lat=p.lat,lon=p.lon,e=e,n=n,date=str(dt) if dt else None,year=dt.year if dt else None,month=dt.month if dt else None,
  date_precision='timestamp' if provider=='apple' else 'month',
  camera_type=getattr(getattr(p,'coverage_type',None),'name',None),
  heading_rad=p.heading,source=getattr(p,'source',None),
  panorama_url=p.permalink() if provider=='google' else None,
  archive_status='not_yet_joined',visual_status='not_reviewed')

def history(s,pid):
 from streetlevel.streetview import api,parse
 u=api.build_find_panorama_by_id_request_url(pid,False,'de-CH')
 raw=fetch(s,u); obj=json.loads(raw[4:])
 # Upstream accepts response codes 1 and 3; installed package accepts 1 only.
 if obj[1][0][0][0] not in (1,3):return None
 p=parse.parse_panorama_message(obj[1][0]);assert p.id==pid
 return p

def seeds():
 s=Session(); rows=[]
 for name,address in SEEDS:
  raw=fetch(s,'https://api3.geo.admin.ch/rest/services/api/SearchServer',dict(searchText=address,type='locations',origins='address',limit=1))
  found=json.loads(raw)['results']
  if not found: print('address absent',name,flush=True);continue
  a=found[0]['attrs'];rows.append(dict(site=name,label=a['label'],lat=a['lat'],lon=a['lon'],search_address=address,origin='purposive project feasibility seed'))
 dump(OUT/'seeds.json',rows);return rows

def query():
 from streetlevel import streetview,lookaround
 from streetlevel.streetview import api,parse
 from streetlevel.lookaround import api as la_api
 import importlib.metadata
 s=Session();s.headers.update(HEADERS)
 sites=json.loads((OUT/'seeds.json').read_text()) if (OUT/'seeds.json').exists() else seeds()
 summaries=[]
 for site in sites:
  dest=OUT/'sites'/site['site']; dest.mkdir(parents=True,exist_ok=True)
  if (dest/'DONE.json').exists(): summaries.append(json.loads((dest/'DONE.json').read_text()));continue
  x,y=streetview.wgs84_to_tile_coord(site['lat'],site['lon'],17)
  rows=[];errors=[];gg={};tile_info=[]
  for xx in range(x-1,x+2):
   for yy in range(y-1,y+2):
    try:
     u=api.build_coverage_tile_request_url(xx,yy)
     raw=fetch(s,u);obj=json.loads(raw[4:]);pp=parse.parse_coverage_tile_response(obj)
     for p in pp:gg[p.id]=p
    except Exception as ex:errors.append(dict(stage='google_tile',tile=[xx,yy],error=str(ex)))
    try:
     cache=OUT/'apple_tiles'/f'{xx}_{yy}.json'
     if cache.exists(): ar=json.loads(cache.read_text()); rows.extend(ar['records'])
     else:
      t=lookaround.get_coverage_tile(xx,yy,session=s)
      ar=dict(tile=[xx,yy,17],queried_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),last_modified=str(t.last_modified),records=[pano_record(p,'apple') for p in t.panos])
      dump(cache,ar); rows.extend(ar['records'])
     tile_info.append([xx,yy])
    except Exception as ex:errors.append(dict(stage='apple_tile',tile=[xx,yy],error=str(ex)))
  se,sn=TR.transform(site['lon'],site['lat'])
  # Spatially distribute at most 24 Google probes: nearest to 75 m seed lattice points.
  gp=list(gg.values());selected=[]
  if gp:
   xy=np.array([TR.transform(p.lon,p.lat) for p in gp]);tree=cKDTree(xy)
   for de,dn in [(0,0)]+[(a,b) for a in (-150,-75,0,75,150) for b in (-150,-75,0,75,150)]:
    dist,ix=tree.query([se+de,sn+dn])
    if dist<=100 and ix not in selected:selected.append(ix)
   for ix in selected[:24]:
    try:
     p=history(s,gp[ix].id)
     if p:
      rows.append(pano_record(p,'google'))
      for h in p.historical:
       if h.lat is not None and h.lon is not None:rows.append(pano_record(h,'google'))
     else:errors.append(dict(stage='google_id',pano_id=gp[ix].id,error='unresolved'))
    except Exception as ex:errors.append(dict(stage='google_id',pano_id=gp[ix].id,error=str(ex)))
  df=pd.DataFrame(rows)
  if len(df):
   df=df.drop_duplicates(['provider','pano_id','build_id']);df['distance_to_seed_m']=np.hypot(df.e-se,df.n-sn)
   df=df[df.distance_to_seed_m<=400].reset_index(drop=True);save_frame(dest/'panoramas.parquet',df)
  report=dict(site=site,records=len(df),google_probes=len(selected[:24]),google_tile_ids=len(gg),apple_tiles=tile_info,
   year_counts={str(k):int(v) for k,v in df.groupby(['provider','year']).size().items()} if len(df) else {},errors=errors,
   script_sha256=sha(__file__),spec_sha256=sha(SPEC),streetlevel_version=importlib.metadata.version('streetlevel'),
   output_sha256=sha(dest/'panoramas.parquet') if len(df) else None,scope='bounded retrieval, not exhaustive provider history')
  dump(dest/'DONE.json',report);summaries.append(report);print(site['site'],report['year_counts'],'errors',len(errors),flush=True)
 dump(OUT/'provider_summary.json',summaries)

def pairs(d):
 d=d.loc[d.year.notna()&np.isfinite(d.e)&np.isfinite(d.n)].drop_duplicates(['provider','pano_id','build_id']).reset_index(drop=True)
 xy=d[['e','n']].to_numpy();tree=cKDTree(xy);rows=[]
 for i in range(len(d)):
  for j in tree.query_ball_point(xy[i],10):
   if j<=i:continue
   a,b=(i,j) if d.iloc[i].year<d.iloc[j].year else (j,i)
   aa,bb=d.iloc[a],d.iloc[b]
   if bb.year-aa.year<2:continue
   if aa.provider==bb.provider and aa.pano_id==bb.pano_id:continue
   r=dict(separation_m=float(np.linalg.norm(xy[a]-xy[b])),year_gap=int(bb.year-aa.year),same_provider=aa.provider==bb.provider,
    same_camera_type=aa.camera_type==bb.camera_type if aa.camera_type is not None and bb.camera_type is not None else None)
   for prefix,row in [('before',aa),('after',bb)]:
    for c in ['provider','pano_id','build_id','date','year','month','lat','lon','e','n','camera_type','panorama_url']:r[prefix+'_'+c]=row[c]
   rows.append(r)
 return pd.DataFrame(rows)

def match():
 summary=[]
 for p in sorted((OUT/'sites').glob('*/panoramas.parquet')):
  d=pd.read_parquet(p);q=pairs(d)
  save_frame(p.parent/'pairs.parquet',q)
  summary.append(dict(site=p.parent.name,panoramas=len(d),pairs=len(q),same_provider_pairs=int(q.same_provider.sum()) if len(q) else 0))
 dump(OUT/'matching_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

def battery():
 toy=pd.DataFrame(dict(footprint_id=[1,2,3,4],geometry_valid=[True]*4,centroid_e=[1.]*4,centroid_n=[1.]*4,footprint_area_m2=[10.,20.,30.,40.],GBAUJ=[2015,2019,1990,np.nan],year_valid=[True,True,True,False],year_period_conflict=[False,True,False,False]))
 a=aggregate(toy).iloc[0];assert a.total_area==100 and a.dated_area==40 and a.recent_area==10
 records=[]
 for i,(e,n,y) in enumerate([(0,0,2010),(6,8,2020),(6,8.001,2020),(0,0,2011)]):
  records.append(dict(provider='apple',pano_id=str(i),build_id='1',date=str(y),year=y,month=1,lat=0.,lon=0.,e=e,n=n,camera_type='CAR',panorama_url=None))
 d=pd.DataFrame(records);q=pairs(d);qq=q[q.before_pano_id=='0'];assert len(qq)==1 and qq.iloc[0].after_pano_id=='1' and qq.iloc[0].separation_m==10
 assert len(pairs(pd.concat([d,d])))==len(q)
 x=d.copy();x.loc[1,'pano_id']='0';assert pairs(x).empty
 dump(OUT/'engineering_checks.json',dict(passed=True,checks=['recent construction numerator','unknown and conflicting years excluded','10m included','outside10m rejected','minimum year gap','duplicate rows','same panorama id excluded'],script_sha256=sha(__file__),spec_sha256=sha(SPEC)))
 print('PASS temporal discovery engineering checks',flush=True)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['battery','screen','query','match']);args=a.parse_args()
 OUT.mkdir(parents=True,exist_ok=True);globals()[args.stage]()
