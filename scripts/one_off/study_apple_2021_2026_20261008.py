#!/usr/bin/env python3
"""National GWR2022–2025 × Apple2021/2026 metadata search. CPU only; resumable."""
from pathlib import Path
import argparse,concurrent.futures as cf,datetime,gzip,hashlib,json,math,os,threading,time,zipfile
from collections import Counter,OrderedDict
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import Transformer
from scipy.spatial import cKDTree
import requests

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/human_study_20261001/apple_2021_2026_20261008'
PRIOR=ROOT/'outputs/human_study_20261001/environment_metadata_cpu_20261007/sources/gwr'
ZIP=Path('/media/jubooz/DISK_2/proxy_data/gwr_regbl_bulk/gwr_regbl_ch.zip')
SPEC=ROOT/'v2/human_study_apple_2021_2026_20261008.md'
TR=Transformer.from_crs(4326,2056,always_xy=True)
INV=Transformer.from_crs(2056,4326,always_xy=True)
CONFIG=dict(building_year_min=2022,building_year_max=2025,capture_years=[2021,2026],nearby_m=100.,pair_m=10.,tile_envelope_m=110.,zoom=17)
SCHEMA=pa.schema([('pano_id',pa.string()),('build_id',pa.string()),('lat',pa.float64()),('lon',pa.float64()),('e',pa.float64()),('n',pa.float64()),('date',pa.string()),('year',pa.int16()),('month',pa.int8()),('camera_type',pa.string()),('heading_rad',pa.float64()),('pitch_rad',pa.float64()),('roll_rad',pa.float64()),('tile_x',pa.int32()),('tile_y',pa.int32())])

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()

def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)

def save(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp.parquet')
 pq.write_table(d if isinstance(d,pa.Table) else pa.Table.from_pandas(d,preserve_index=False),t,compression='zstd');t.replace(p)

def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def guard():
 available=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024
 if available<32*2**30:raise RuntimeError('System memory reserve below32GiB')

def binding(stage,inputs):
 obj=dict(config=CONFIG,spec_sha256=sha(SPEC),implementation_sha256=sha(__file__),inputs=inputs)
 p=OUT/stage/'binding.json'
 if p.exists():assert json.loads(p.read_text())==obj,'Changed generation: '+stage
 else:dump(p,obj)
 return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def year_filter(d):return d.GBAUJ.between(CONFIG['building_year_min'],CONFIG['building_year_max'],inclusive='both')
def eligible(d):return d.is_existing.fillna(False)&d.coordinate_valid.fillna(False)&d.year_valid.fillna(False)&~d.year_period_conflict.fillna(True)

def tile_xy(lon,lat):
 lon=np.asarray(lon);lat=np.asarray(lat)
 return np.floor((lon+180)/360*2**17).astype(np.int64),np.floor((1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*2**17).astype(np.int64)

def tile_plan(e,n):
 # Four corners plus edge midpoints. Extra10m beyond inclusion radius is a conservative guard.
 points=np.array([(a,b) for a in [-110,0,110] for b in [-110,0,110]])
 lon,lat=INV.transform(e[:,None]+points[:,0],n[:,None]+points[:,1]);x,y=tile_xy(lon,lat)
 tiles=set()
 for x0,x1,y0,y1 in zip(x.min(1),x.max(1),y.min(1),y.max(1)):
  for a in range(int(x0),int(x1)+1):
   for b in range(int(y0),int(y1)+1):tiles.add((a,b))
 return sorted(tiles)

def inventory():
 paths=sorted(PRIOR.glob('part-*.parquet'));key=binding('inventory',[dict(path=str(p.resolve()),sha256=sha(p)) for p in paths]+[dict(path=str(ZIP),bytes=ZIP.stat().st_size,mtime_ns=ZIP.stat().st_mtime_ns)])
 done=OUT/'inventory/DONE.json'
 if done.exists():
  r=json.loads(done.read_text());assert r['key']==key and sha(OUT/'inventory/buildings.parquet')==r['buildings_sha256'];return r
 frames=[];all_rows=0;all_year_missing=0
 for p in paths:
  guard();d=pq.read_table(p).to_pandas();all_rows+=len(d);all_year_missing+=int(d.GBAUJ.isna().sum());frames.append(d[year_filter(d)])
 d=pd.concat(frames,ignore_index=True);assert d.EGID.is_unique
 # The same source contains month and administrative labels omitted in the prepared subset.
 enrich=[];cols=['EGID','GDEKT','GGDENR','GGDENAME','GBEZ','GBAUM']
 ids=set(d.EGID.astype(int))
 with zipfile.ZipFile(ZIP) as z,z.open('gebaeude_batiment_edificio.csv') as f:
  for chunk in pd.read_csv(f,sep='\t',usecols=cols,dtype=str,chunksize=100000):
   numeric=pd.to_numeric(chunk.EGID,errors='coerce');q=chunk[numeric.isin(ids)].copy();q['EGID']=numeric[numeric.isin(ids)].astype('int64');enrich.append(q)
 extra=pd.concat(enrich,ignore_index=True);assert extra.EGID.is_unique
 d=d.merge(extra,on='EGID',how='left',validate='one_to_one');assert d.GGDENAME.notna().all()
 d['construction_month']=pd.to_numeric(d.GBAUM,errors='coerce');d.loc[~d.construction_month.between(1,12),'construction_month']=np.nan
 d['query_eligible']=eligible(d);d['same_year_as_after_capture']=d.GBAUJ.eq(2026)
 d['lon'],d['lat']=INV.transform(d.GKODE.to_numpy(),d.GKODN.to_numpy())
 save(OUT/'inventory/buildings.parquet',d)
 q=d[d.query_eligible];tiles=tile_plan(q.GKODE.to_numpy(),q.GKODN.to_numpy());td=pd.DataFrame(tiles,columns=['tile_x','tile_y']);save(OUT/'inventory/tiles.parquet',td)
 report=dict(key=key,source_rows=all_rows,source_exact_year_missing=all_year_missing,construction_year_rows=len(d),query_eligible_buildings=len(q),excluded_buildings=len(d)-len(q),years={str(int(k)):int(v) for k,v in d.GBAUJ.value_counts().sort_index().items()},status_counts={str(int(k)):int(v) for k,v in d.GSTAT.value_counts().items()},export_dates=sorted(d.GEXPDAT.unique()),tiles=len(td),buildings_sha256=sha(OUT/'inventory/buildings.parquet'),tiles_sha256=sha(OUT/'inventory/tiles.parquet'),finished_at=stamp())
 dump(done,report);print(json.dumps(report,indent=2),flush=True);return report

class Session(requests.Session):
 def request(self,*a,**kw):kw.setdefault('timeout',(10,35));return super().request(*a,**kw)

class Limiter:
 def __init__(self,rps):self.lock=threading.Lock();self.next=0.;self.step=1/rps
 def wait(self):
  with self.lock:
   now=time.monotonic();wait=max(0,self.next-now);self.next=max(now,self.next)+self.step
  if wait:time.sleep(wait)

def decode(raw):
 from streetlevel.lookaround.proto import GroundMetadataTile_pb2
 from streetlevel.lookaround.parse import parse_coverage_tile
 obj=GroundMetadataTile_pb2.GroundMetadataTile();obj.ParseFromString(raw);return parse_coverage_tile(obj)

def records(panos,x,y):
 rows=[];counts=Counter()
 for p in panos:
  if p.date is None:counts['missing_date']+=1;continue
  counts[str(p.date.year)]+=1
  if p.date.year not in (2021,2026):continue
  e,n=TR.transform(p.lon,p.lat)
  if not math.isfinite(e+n):continue
  rows.append(dict(pano_id=str(p.id),build_id=str(p.build_id),lat=p.lat,lon=p.lon,e=e,n=n,date=p.date.isoformat(),year=p.date.year,month=p.date.month,camera_type=getattr(p.coverage_type,'name',None),heading_rad=p.heading,pitch_rad=p.pitch,roll_rad=p.roll,tile_x=x,tile_y=y))
 return pa.Table.from_pylist(rows,schema=SCHEMA),dict(counts)

def coverage(workers=16,rps=16):
 from streetlevel.lookaround import api
 plan=OUT/'inventory/tiles.parquet';key=binding('coverage',[dict(path=str(plan),sha256=sha(plan))]);tiles=[tuple(map(int,t)) for t in pd.read_parquet(plan).itertuples(index=False,name=None)]
 dest=OUT/'coverage';(dest/'raw').mkdir(exist_ok=True);(dest/'parsed').mkdir(exist_ok=True)
 ledger=dest/'receipts.jsonl';completed={};failed={}
 if ledger.exists():
  for line in ledger.read_text().splitlines():
   try:r=json.loads(line)
   except json.JSONDecodeError:continue
   t=tuple(r['tile'])
   if r['status']=='ok':completed[t]=r;failed.pop(t,None)
   else:failed[t]=r
 for t,r in list(completed.items()):
  if not (dest/'raw'/r['raw_name']).exists() or not (dest/'parsed'/r['parsed_name']).exists():completed.pop(t)
 limit=Limiter(rps);local=threading.local()
 def work(t):
  if not hasattr(local,'session'):local.session=Session()
  s=local.session;x,y=t;error=None
  for attempt in range(1,4):
   try:
    limit.wait();response=s.get(api.COVERAGE_TILE_ENDPOINT,headers=api._build_coverage_tile_request_headers(x,y))
    if response.status_code==429:
     time.sleep(min(30,float(response.headers.get('Retry-After',5))));response.raise_for_status()
    response.raise_for_status();raw=response.content
    panos=decode(raw);table,counts=records(panos,x,y)
    rn=f'{x}_{y}.pb.gz';pn=f'{x}_{y}.parquet';rp=dest/'raw'/rn;tp=rp.with_suffix('.tmp')
    tp.write_bytes(gzip.compress(raw,compresslevel=3,mtime=0));tp.replace(rp);save(dest/'parsed'/pn,table)
    return dict(status='ok',key=key,tile=[x,y],queried_at=stamp(),attempts=attempt,etag=response.headers.get('ETag'),raw_name=rn,raw_sha256=sha(rp),raw_payload_sha256=hashlib.sha256(raw).hexdigest(),parsed_name=pn,parsed_sha256=sha(dest/'parsed'/pn),records=len(panos),retained=len(table),year_counts=counts,camera_2026=dict(Counter(row['camera_type'] for row in table.to_pylist() if row['year']==2026)))
   except Exception as ex:
    error=f'{type(ex).__name__}: {str(ex)[:200]}'
    if attempt<3:time.sleep(attempt)
  return dict(status='failed',key=key,tile=[x,y],queried_at=stamp(),attempts=3,error=error)
 todo=[t for t in tiles if t not in completed];start=time.monotonic();n0=len(completed)
 print(f'coverage: {len(tiles)} tiles, {n0} complete, {len(todo)} to query, workers={workers}, rps={rps}',flush=True)
 with ledger.open('a',buffering=1) as out,cf.ThreadPoolExecutor(max_workers=workers) as ex:
  iterator=iter(todo);pending={}
  for _ in range(min(workers*2,len(todo))):
   t=next(iterator);pending[ex.submit(work,t)]=t
  while pending:
   done,_=cf.wait(pending,return_when=cf.FIRST_COMPLETED)
   for future in done:
    t=pending.pop(future);r=future.result();out.write(json.dumps(r)+'\n')
    if r['status']=='ok':completed[t]=r;failed.pop(t,None)
    else:failed[t]=r
    nxt=next(iterator,None)
    if nxt is not None:pending[ex.submit(work,nxt)]=nxt
   count=len(completed)-n0+len(failed)
   if count%100<max(1,len(done)) or not pending:
    state=dict(required=len(tiles),complete=len(completed),failed=len(failed),elapsed_s=time.monotonic()-start,tiles_with_2021=sum(r['year_counts'].get('2021',0)>0 for r in completed.values()),tiles_with_2026=sum(r['year_counts'].get('2026',0)>0 for r in completed.values()),updated_at=stamp())
    dump(dest/'STATUS.json',state);print(json.dumps(state),flush=True);guard()
 report=dict(key=key,required_tiles=len(tiles),complete_tiles=len(completed),failures=list(failed.values()),complete=len(completed)==len(tiles),ledger_sha256=sha(ledger),ended_at=stamp())
 dump(dest/'DONE.json',report)
 if failed:raise RuntimeError(f'{len(failed)} tiles failed; resume coverage before complete matching')

def pair_links(before,after,buildings,building_tree):
 """Returns indices and common building indices; callers tile/chunk the input."""
 if not len(before) or not len(after):return []
 bxy=before[['e','n']].to_numpy();axy=after[['e','n']].to_numpy();bx=buildings[['GKODE','GKODN']].to_numpy();bt=cKDTree(bxy);result=[]
 for j,p in enumerate(axy):
  ids=np.array(building_tree.query_ball_point(p,100),dtype=np.int64)
  if not len(ids):continue
  for i in bt.query_ball_point(p,10):
   if before.iloc[i].pano_id==after.iloc[j].pano_id:continue
   common=ids[np.linalg.norm(bx[ids]-bxy[i],axis=1)<=100]
   if len(common):result.append((i,j,common))
 return result

def match():
 coverage_done=json.loads((OUT/'coverage/DONE.json').read_text());assert coverage_done['complete'],'Coverage unfinished'
 inputs=[dict(path=str(p),sha256=sha(p)) for p in [OUT/'inventory/buildings.parquet',OUT/'coverage/receipts.jsonl']]
 key=binding('matching',inputs);dest=OUT/'matching';(dest/'parts').mkdir(exist_ok=True)
 buildings=pd.read_parquet(OUT/'inventory/buildings.parquet');buildings=buildings[buildings.query_eligible].reset_index(drop=True)
 bxy=buildings[['GKODE','GKODN']].to_numpy();tree=cKDTree(bxy);egids=buildings.EGID.to_numpy();seen={2021:set(),2026:set()};all_rows={};receipts={}
 for line in (OUT/'coverage/receipts.jsonl').read_text().splitlines():
  r=json.loads(line)
  if r['status']=='ok':receipts[tuple(r['tile'])]=r
 cache=OrderedDict();physically_reissued=0
 def load(tile):
  if tile in cache:cache.move_to_end(tile);return cache[tile]
  r=receipts.get(tile)
  if not r:return pd.DataFrame(columns=SCHEMA.names)
  p=OUT/'coverage/parsed'/r['parsed_name'];assert sha(p)==r['parsed_sha256']
  d=pd.read_parquet(p).drop_duplicates(['pano_id','build_id'])
  # Retain source files containing every reissue; one exact date/position per camera enters matches.
  d=d.sort_values(['pano_id','build_id']).drop_duplicates(['date','e','n','camera_type'])
  cache[tile]=d
  if len(cache)>64:cache.popitem(last=False)
  return d
 for tile,r in receipts.items():
  if r['retained']==0:continue
  d=load(tile)
  for year in (2021,2026):
   xy=d.loc[d.year.eq(year),['e','n']].to_numpy()
   for ids in tree.query_ball_point(xy,100):seen[year].update(ids)
 report_parts=[];supported=set();total=0
 targets=[t for t,r in receipts.items() if r['year_counts'].get('2026',0)>0]
 for number,tile in enumerate(sorted(targets)):
  p=dest/'parts'/f'{tile[0]}_{tile[1]}.parquet';done=p.with_suffix('.json')
  if done.exists():
   r=json.loads(done.read_text());assert r['key']==key and sha(p)==r['sha256']
   supported.update(r['supported_egids']);total+=r['pairs'];report_parts.append(r);continue
  after=load(tile);after=after[after.year.eq(2026)].reset_index(drop=True)
  neighbours=[load((tile[0]+dx,tile[1]+dy)) for dx in (-1,0,1) for dy in (-1,0,1)]
  before=pd.concat(neighbours,ignore_index=True);before=before[before.year.eq(2021)].drop_duplicates(['pano_id','build_id']).drop_duplicates(['date','e','n','camera_type']).reset_index(drop=True)
  links=pair_links(before,after,buildings,tree);records_out=[];local_supported=set()
  for i,j,ids in links:
   a,b=before.iloc[i],after.iloc[j];g=buildings.iloc[ids];d0=np.linalg.norm(bxy[ids]-[a.e,a.n],axis=1);d1=np.linalg.norm(bxy[ids]-[b.e,b.n],axis=1)
   row=dict(separation_m=float(math.hypot(a.e-b.e,a.n-b.n)),same_camera_type=a.camera_type==b.camera_type,building_count=len(ids),egids=[int(e) for e in egids[ids]],nearest_building_before_m=float(d0.min()),nearest_building_after_m=float(d1.min()),ground_area_sum_m2=float(g.loc[g.ground_area_valid,'GAREA'].sum()),ground_area_known_buildings=int(g.ground_area_valid.sum()),buildings_2026=int(g.GBAUJ.eq(2026).sum()),buildings_pre2026=int(g.GBAUJ.lt(2026).sum()),building_years=sorted(set(int(y) for y in g.GBAUJ)))
   for prefix,s in [('before',a),('after',b)]:
    for c in SCHEMA.names:row[prefix+'_'+c]=s[c]
   records_out.append(row);local_supported.update(row['egids'])
  df=pd.DataFrame(records_out);save(p,df)
  r=dict(key=key,tile=list(tile),pairs=len(df),supported_egids=sorted(local_supported),sha256=sha(p));dump(done,r)
  supported.update(local_supported);total+=len(df);report_parts.append(r)
  if number%50==0:print(f'matching {number+1}/{len(targets)} tiles; {total} pairs; {len(supported)} buildings',flush=True);guard()
 buildings['apple_2021_within100m']=[i in seen[2021] for i in range(len(buildings))];buildings['apple_2026_within100m']=[i in seen[2026] for i in range(len(buildings))];buildings['matched_pair_within10m']=buildings.EGID.isin(supported)
 save(dest/'building_coverage.parquet',buildings)
 report=dict(key=key,query_buildings=len(buildings),buildings_with_2021=len(seen[2021]),buildings_with_2026=len(seen[2026]),buildings_with_both_years=len(seen[2021]&seen[2026]),buildings_with_matched_pair=len(supported),pair_rows=total,parts=len(report_parts),building_coverage_sha256=sha(dest/'building_coverage.parquet'),scope='metadata candidates; construction completion and visible intervention not inferred',finished_at=stamp())
 dump(dest/'DONE.json',report);print(json.dumps(report,indent=2),flush=True)

def battery():
 d=pd.DataFrame(dict(GBAUJ=[2021.,2022.,2025.,2026.,np.nan],is_existing=[True]*5,coordinate_valid=[True]*5,year_valid=[True]*5,year_period_conflict=[False]*5))
 assert year_filter(d).tolist()==[False,True,True,False,False]
 d.loc[1,'is_existing']=False;d.loc[2,'year_period_conflict']=True;assert not eligible(d[year_filter(d)]).any()
 buildings=pd.DataFrame(dict(EGID=[1],GKODE=[0.],GKODN=[0.]));tree=cKDTree([[0.,0.]])
 before=pd.DataFrame(dict(e=[90.],n=[0.],pano_id=['a']));after=pd.DataFrame(dict(e=[100.,100.001,90.],n=[0.,0.,10.001],pano_id=['b','c','d']))
 links=pair_links(before,after,buildings,tree);assert [(a,b) for a,b,_ in links]==[(0,0)]
 assert pair_links(before,after.iloc[:0],buildings,tree)==[]
 e,n=2683000.,1248000.;tiles=set(tile_plan(np.array([e]),np.array([n])))
 for angle in np.linspace(0,2*np.pi,1001):
  lon,lat=INV.transform(e+100*np.cos(angle),n+100*np.sin(angle));x,y=tile_xy(lon,lat);assert (int(x),int(y)) in tiles
 t,counts=records([],0,0);assert len(t)==0 and t.schema==SCHEMA and counts=={}
 dump(OUT/'engineering_checks.json',dict(passed=True,checks=['inclusive2022/2025 and missing-year boundaries','status/conflict exclusions','10m pair boundary','100m building boundary','empty pair input','tile-boundary coverage on1001 circle points','empty provider schema'],script_sha256=sha(__file__),spec_sha256=sha(SPEC)))
 print('PASS seven Apple/GWR instrument checks',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['battery','inventory','coverage','match','all']);p.add_argument('--workers',type=int,default=16);p.add_argument('--rps',type=float,default=16);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 if a.stage=='battery':battery()
 else:
  r=json.loads((OUT/'engineering_checks.json').read_text());assert r['passed'] and r['script_sha256']==sha(__file__) and r['spec_sha256']==sha(SPEC)
  if a.stage in ('inventory','all'):inventory()
  if a.stage in ('coverage','all'):coverage(a.workers,a.rps)
  if a.stage in ('match','all'):match()
