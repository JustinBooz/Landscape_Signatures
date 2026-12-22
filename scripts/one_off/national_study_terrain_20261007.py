"""Native DEM moments and bounded empirical quantiles for every canonical capture."""
from pathlib import Path
import argparse,concurrent.futures,json,math,time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import pyproj
from rasterio.windows import from_bounds,Window
from numba import set_num_threads
from assemble_study_population_20261007 import DEFAULT_OUT,digest,dump,guard
from national_study_neighborhoods_20261007 import circle_sums
from national_study_geometry_20261007 import integral,reduce_pixels

def quantile_bounds(low,high,edges,q):
 nl=low.sum(axis=1);nu=high.sum(axis=1);cl=np.cumsum(low,axis=1);cu=np.cumsum(high,axis=1)
 denlo=cl+nu[:,None]-cu;denhi=cu+nl[:,None]-cl
 fl=np.divide(cl,denlo,out=np.zeros_like(cl),where=denlo>0);fu=np.divide(cu,denhi,out=np.ones_like(cu),where=denhi>0)
 ixlo=np.argmax(fu>=q,axis=1);ixhi=np.argmax(fl>=q,axis=1)
 a=edges[ixlo].astype(float);b=edges[ixhi+1].astype(float);a[nu==0]=np.nan;missing=~np.any(fl>=q,axis=1);last=high.shape[1]-1-np.argmax(high[:,::-1]>0,axis=1);b[missing]=edges[last[missing]+1];b[nu==0]=np.nan
 return a,b

def histogram_grid(arr,pixel=2.,cell=20.,width=10.):
 valid=np.isfinite(arr);h,w=arr.shape;factor=int(cell/pixel)
 if h%factor or w%factor:raise ValueError('Non-nested terrain grid')
 if not valid.any():return np.zeros((h//factor,w//factor,1),np.int32),np.array([0.,width])
 minimum=math.floor(float(np.min(arr[valid]))/width)*width;maximum=math.floor(float(np.max(arr[valid]))/width)*width+width;edges=np.arange(minimum,maximum+width/2,width);p=len(edges)-1
 # Bounded stripes avoid allocating coordinates for every native pixel at once.
 grid=np.zeros((h//factor,w//factor,p),np.int32)
 for start in range(0,h,100):
  block=arr[start:start+100];yy,xx=np.nonzero(np.isfinite(block));vv=block[yy,xx];bins=np.minimum(np.floor((vv-minimum)/width).astype(int),p-1)
  np.add.at(grid,((yy+start)//factor,xx//factor,bins),1)
 return grid,edges

def load_mosaic(bounds,tiles):
 x0,y0,x1,y1=map(int,bounds);arr=np.full(((y1-y0)//2,(x1-x0)//2),np.nan,np.float32);years=set();used=0
 for ex in range(math.floor(x0/1000),math.ceil(x1/1000)):
  for ny in range(math.floor(y0/1000),math.ceil(y1/1000)):
   source=tiles.get((ex,ny))
   if source is None:continue
   with rasterio.open(source['path']) as ds:
    if not pyproj.CRS(ds.crs).to_2d().equals(pyproj.CRS(2056)):raise ValueError('DEM CRS is not LV95')
    a=max(x0,int(ds.bounds.left));b=max(y0,int(ds.bounds.bottom));c=min(x1,int(ds.bounds.right));d=min(y1,int(ds.bounds.top))
    if c<=a or d<=b:continue
    window=from_bounds(a,b,c,d,ds.transform).round_offsets().round_lengths();part=ds.read(1,window=window,masked=True).astype(np.float32).filled(np.nan);part[np.abs(part)>1e10]=np.nan
    row=(y1-d)//2;col=(a-x0)//2
    if np.isfinite(arr[row:row+part.shape[0],col:col+part.shape[1]]).any():raise ValueError('Overlapping terrain source tiles')
    arr[row:row+part.shape[0],col:col+part.shape[1]]=part;years.add(int(source['year']));used+=1
 return arr,years,used

def measure(points,bounds,radii,tiles,threads):
 set_num_threads(threads);arr,years,used=load_mosaic(bounds,tiles);h,w=arr.shape;origin=(bounds[0]+1,bounds[1]+1);out={r:{} for r in radii}
 if not np.isfinite(arr).any():
  for r in radii:out[r].update(terrain_native_valid_pixels=np.zeros(len(points),dtype=np.int32),terrain_valid_area_fraction_pixel_centre_estimate=np.zeros(len(points)),terrain_slope_valid_pixels=np.zeros(len(points),dtype=np.int32),terrain_elevation_mean_m=np.full(len(points),np.nan),terrain_elevation_sd_m=np.full(len(points),np.nan),terrain_slope_mean_deg=np.full(len(points),np.nan),terrain_slope_sd_deg=np.full(len(points),np.nan),terrain_relief_p95_p05_lower_m=np.full(len(points),np.nan),terrain_relief_p95_p05_upper_m=np.full(len(points),np.nan),canonical_elevation_m=np.full(len(points),np.nan),canonical_slope_central_difference_deg=np.full(len(points),np.nan),canonical_aspect_sin=np.full(len(points),np.nan),canonical_aspect_cos=np.full(len(points),np.nan))
  return out,dict(source_tiles=used,source_years=sorted(years))
 # Ascending native grid, with whole-tile halo supplying finite differences beyond every queried circle.
 arr=arr[::-1].copy();dy,dx=np.gradient(arr,2.,2.);slope=np.degrees(np.arctan(np.hypot(dx,dy))).astype(np.float32)
 cc=np.floor((points[:,0]-bounds[0])/2).astype(int);rr=np.floor((points[:,1]-bounds[1])/2).astype(int);point_dx=dx[rr,cc];point_dy=dy[rr,cc];norm=np.hypot(point_dx,point_dy);valid=np.isfinite(norm)&(norm>0);sine=np.divide(-point_dx,norm,out=np.full(len(points),np.nan),where=valid);cosine=np.divide(-point_dy,norm,out=np.full(len(points),np.nan),where=valid)
 for r in radii:out[r].update(canonical_elevation_m=arr[rr,cc],canonical_slope_central_difference_deg=slope[rr,cc],canonical_aspect_sin=sine,canonical_aspect_cos=cosine)
 del dx,dy
 for name,a in [('elevation',arr),('slope',slope)]:
  valid=np.isfinite(a);values=np.where(valid,a,0.).astype(np.float64);grid=np.stack([valid,values,values**2],axis=2);del values;prefix=integral(grid);del grid
  for r in radii:
   count,total,square=circle_sums(prefix,points,r,*origin,2.).T;mean=np.divide(total,count,out=np.full(len(count),np.nan),where=count>0);sd=np.sqrt(np.maximum(0,np.divide(square,count,out=np.full(len(count),np.nan),where=count>0)-mean**2));unit='m' if name=='elevation' else 'deg';out[r]['terrain_'+name+'_mean_'+unit]=mean;out[r]['terrain_'+name+'_sd_'+unit]=sd
   if name=='elevation':out[r]['terrain_native_valid_pixels']=count.astype(np.int32);out[r]['terrain_valid_area_fraction_pixel_centre_estimate']=count*4/(math.pi*r*r)
   else:out[r]['terrain_slope_valid_pixels']=count.astype(np.int32)
  del prefix
 del slope
 grid,edges=histogram_grid(arr);prefix=integral(grid);del grid,arr;coarse_origin=(bounds[0]+10,bounds[1]+10);delta=10*math.sqrt(2)
 for r in radii:
  low=circle_sums(prefix,points,r-delta,*coarse_origin,20.);high=circle_sums(prefix,points,r+delta,*coarse_origin,20.);a,b=quantile_bounds(low,high,edges,.05);c,d=quantile_bounds(low,high,edges,.95)
  for bound in [a,b,c,d]:bound[out[r]['terrain_native_valid_pixels']==0]=np.nan
  out[r].update(terrain_elevation_p05_lower_m=a,terrain_elevation_p05_upper_m=b,terrain_elevation_p95_lower_m=c,terrain_elevation_p95_upper_m=d,terrain_relief_p95_p05_lower_m=np.maximum(0,c-b),terrain_relief_p95_p05_upper_m=d-a)
 return out,dict(source_tiles=used,source_years=sorted(years),year_scope='Years of tiles loaded for the computational tile plus halo, not a point observation date')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--radii',nargs='+',type=float,required=True);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--threads-per-worker',type=int,default=4);args=ap.parse_args();root=args.out;out=root/'neighborhood_terrain';out.mkdir(parents=True,exist_ok=True)
 if args.workers*args.threads_per_worker>12 or min(args.radii)<=40:raise ValueError('Invalid settings')
 contract=dict(implementation_sha256=digest(__file__),helper_sha256=digest(Path(__file__).with_name('national_study_geometry_20261007.py')),capture_receipt_sha256=digest(root/'captures/DONE.json'),dem_receipt_sha256=digest(root/'dem_source/DONE.json'),dem_manifest_sha256=digest(root/'dem_source/tiles.parquet'),radii=args.radii,quantile_bin_width_m=10.,spatial_bin_m=20.,tile_size_m=8000)
 if (out/'INPUTS.json').exists() and json.loads((out/'INPUTS.json').read_text())!=contract:raise ValueError('Changed input')
 dump(out/'INPUTS.json',contract)
 if (out/'DONE.json').exists():print('Already complete');return
 guard(out);start=time.time();locations=pa.concat_tables([pq.read_table(p,columns=['capture_id','capture_e','capture_n']) for p in sorted((root/'captures').glob('part*.parquet'))]);xy=np.column_stack([locations[c].to_numpy() for c in ['capture_e','capture_n']]);tile=np.floor(xy/8000).astype(int);order=np.lexsort((tile[:,0],tile[:,1]));ordered=tile[order];cuts=np.r_[0,np.flatnonzero(np.any(ordered[1:]!=ordered[:-1],axis=1))+1,len(order)];jobs=[(int(ordered[a,0]),int(ordered[a,1]),order[a:b]) for a,b in zip(cuts[:-1],cuts[1:])];tiles={(r['easting_km'],r['northing_km']):r for r in pq.read_table(root/'dem_source/tiles.parquet').to_pylist() if r['status']=='verified'}
 def run(job):
  tx,ty,ids=job;key=f'{tx}_{ty}';done=out/(key+'.json')
  if done.exists():return json.loads(done.read_text())
  guard(out);t=locations.take(pa.array(ids));points=np.column_stack([t[c].to_numpy() for c in ['capture_e','capture_n']]);halo=math.ceil((max(args.radii)+40)/20)*20;bounds=(tx*8000-halo,ty*8000-halo,(tx+1)*8000+halo,(ty+1)*8000+halo);values,source=measure(points,bounds,args.radii,tiles,args.threads_per_worker);outputs=[]
  for r,data in values.items():
   directory=out/f'r{r:g}';directory.mkdir(exist_ok=True);target=directory/(key+'.parquet');tmp=target.with_suffix('.tmp');pq.write_table(pa.table(dict(capture_id=t['capture_id'],capture_e=t['capture_e'],capture_n=t['capture_n'],radius_m=np.full(len(t),r),**data)),tmp,compression='zstd');tmp.replace(target);outputs.append(dict(path=str(target),sha256=digest(target),rows=len(t)))
  report=dict(tile=[tx,ty],rows=len(t),source=source,outputs=outputs);dump(done,report);return report
 total=0
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
  for i,r in enumerate(pool.map(run,jobs),1):
   total+=r['rows']
   if i%10==0:print(json.dumps(dict(tiles=i,total_tiles=len(jobs),rows=total,seconds=time.time()-start)),flush=True)
 dump(out/'DONE.json',dict(rows_per_radius=total,radii=args.radii,tiles=len(jobs),complete_population=True,seconds=time.time()-start,inputs_sha256=digest(out/'INPUTS.json')))
if __name__=='__main__':main()
