"""Acquire held-manifest 2 m DEM tiles needed by all canonical coordinates; resumable."""
from pathlib import Path
import argparse,concurrent.futures,json,math,re,time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests,rasterio
from assemble_study_population_20261007 import DEFAULT_OUT,BASE,ROOT,digest,dump,guard

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--radius',type=float,required=True);ap.add_argument('--workers',type=int,default=12);args=ap.parse_args();out=args.out/'dem_source';out.mkdir(parents=True,exist_ok=True);manifest=ROOT/'geodata/ch.swisstopo.swissalti3d-IpCuIEGd.csv';captures=args.out/'captures';contract=dict(captures_sha256=digest(captures/'DONE.json'),manifest_sha256=digest(manifest),maximum_radius=args.radius,implementation_sha256=digest(__file__))
 if (out/'INPUTS.json').exists() and json.loads((out/'INPUTS.json').read_text())!=contract:raise ValueError('Changed input')
 dump(out/'INPUTS.json',contract)
 if (out/'DONE.json').exists():print('Already complete');return
 tiles={}
 for line in manifest.read_text().splitlines():
  m=re.search(r'swissalti3d_(\d{4})_(\d{4})-(\d{4})_2_2056_5728.tif$',line)
  if m:
   year,e,n=map(int,m.groups());key=(e,n)
   if key not in tiles or year>tiles[key][0]:tiles[key]=(year,line.strip())
 occupied=set()
 for p in sorted(captures.glob('part*.parquet')):
  t=pq.read_table(p,columns=['capture_e','capture_n']);xy=np.column_stack([t[c].to_numpy() for c in t.column_names]);occupied.update(map(tuple,np.unique(np.floor(xy/1000).astype(int),axis=0)))
 margin=math.ceil((args.radius+2)/1000);wanted={(int(e+dx),int(n+dy)) for e,n in occupied for dx in range(-margin,margin+1) for dy in range(-margin,margin+1)};available=sorted(wanted&tiles.keys());missing=sorted(wanted-tiles.keys());dump(out/'COVERAGE.json',dict(occupied_1km_cells=len(occupied),conservative_requested_tiles=len(wanted),available_manifest_tiles=len(available),absent_tile_coordinates=missing,scope='Acquisition bounding tiles, not an adopted study footprint; tile coverage must be computed for each circle'))
 old=BASE/'completion_v1/neighborhood_benchmark/measurements/dem_cache';start=time.time()
 def get(key):
  year,url=tiles[key]
  if not url.startswith('https://data.geo.admin.ch/ch.swisstopo.swissalti3d/'):raise ValueError('Unexpected source URL')
  name=url.rsplit('/',1)[-1];directory=out/str(key[0]);directory.mkdir(exist_ok=True);p=old/name if (old/name).exists() else directory/name
  def verify(path):
   with rasterio.open(path) as ds:
    if ds.count!=1 or ds.width!=500 or ds.height!=500 or not np.allclose([ds.transform.a,ds.transform.e],[2,-2]) or not np.allclose([ds.bounds.left,ds.bounds.bottom],np.array(key)*1000):raise ValueError('Unexpected source grid')
  error=None
  for attempt in range(3):
   try:
    if not p.exists():
     guard(out)
     with requests.get(url,stream=True,timeout=(20,90)) as response:
      response.raise_for_status();temp=p.with_suffix('.tmp')
      with temp.open('wb') as f:
       for block in response.iter_content(1<<20):f.write(block)
      verify(temp);temp.replace(p)
    verify(p)
    return dict(easting_km=key[0],northing_km=key[1],year=year,url=url,path=str(p),status='verified',bytes=p.stat().st_size,sha256=digest(p),error=None)
   except Exception as exc:error=type(exc).__name__+': '+str(exc);time.sleep(attempt+1)
  return dict(easting_km=key[0],northing_km=key[1],year=year,url=url,path=None,status='unavailable_after_retries',bytes=0,sha256=None,error=error)
 rows=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
  for i,result in enumerate(pool.map(get,available),1):
   rows.append(result)
   if i%250==0:
    target=out/f'progress-{i:06d}.parquet';pq.write_table(pa.Table.from_pylist(rows[-250:]),target,compression='zstd');print(json.dumps(dict(tiles=i,total=len(available),bytes=sum(x['bytes'] for x in rows),seconds=time.time()-start)),flush=True)
 pq.write_table(pa.Table.from_pylist(rows),out/'tiles.parquet',compression='zstd');dump(out/'DONE.json',dict(tiles=len(rows),verified=sum(x['status']=='verified' for x in rows),failed=sum(x['status']!='verified' for x in rows),bytes=sum(x['bytes'] for x in rows),seconds=time.time()-start,inputs_sha256=digest(out/'INPUTS.json')));print((out/'DONE.json').read_text(),flush=True)
if __name__=='__main__':main()
