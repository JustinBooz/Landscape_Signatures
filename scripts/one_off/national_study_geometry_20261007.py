"""Tiled full-capture geometry and native-raster neighborhoods, bounded CPU memory.
Native raster statistics use exact pixel-centre circle membership. Vector areas
and lengths carry numerical bounds; candidate coordinates never change.
"""
from pathlib import Path
import argparse,concurrent.futures,json,math,time,threading
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
import rasterio
from rasterio.features import rasterize
from rasterio.enums import MergeAlg
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
from numba import set_num_threads
from assemble_study_population_20261007 import DEFAULT_OUT,BASE,digest,dump,binding,guard
from national_study_neighborhoods_20261007 import circle_sums,source
from derive_environment_neighborhoods_20261007 import GeoPackage,TLM
from environment_measurements_20261007 import pyproj
ROOT=Path(__file__).resolve().parents[2]


def integral(grid):
 prefix=np.zeros((grid.shape[0],grid.shape[1]+1,grid.shape[2]),dtype=grid.dtype);np.cumsum(grid,axis=1,out=prefix[:,1:]);return prefix

def reduce_pixels(a,factor):
 h,w=a.shape
 if h%factor or w%factor:raise ValueError('Pixel grids must nest exactly')
 return a.reshape(h//factor,factor,w//factor,factor).sum(axis=(1,3))

def raster_area_grid(geoms,bounds,pixel=2.,cell=20.,records=False):
 """Enclosures for union or summed record areas, including overlapping records."""
 x0,y0,x1,y1=bounds;shape=(int(round((y1-y0)/pixel)),int(round((x1-x0)/pixel)));transform=from_origin(x0,y1,pixel,pixel);factor=int(round(cell/pixel))
 if not len(geoms):return np.zeros((shape[0]//factor,shape[1]//factor,3),np.float64)
 kwargs=dict(out_shape=shape,transform=transform,fill=0,dtype='uint16' if records else 'uint8',merge_alg=MergeAlg.add if records else MergeAlg.replace)
 centre=rasterize([(g,1) for g in geoms],all_touched=False,**kwargs);edge=rasterize([(g,1) for g in shapely.boundary(geoms)],all_touched=True,**kwargs)
 lower=np.maximum(centre.astype(np.int32)-edge,0) if records else (centre.astype(bool)&~edge.astype(bool))
 result=np.empty((shape[0]//factor,shape[1]//factor,3),np.float64)
 result[:,:,0]=reduce_pixels(lower,factor)*pixel**2;result[:,:,1]=reduce_pixels(centre,factor)*pixel**2
 del lower,centre,edge
 upper=rasterize([(g,1) for g in geoms],all_touched=True,**kwargs);result[:,:,2]=reduce_pixels(upper,factor)*pixel**2
 return result[::-1].copy() # south to north, native ascending grid for circle_sums

def bounded_sums(grid,points,radii,origin,step,delta):
 p=integral(grid);results={}
 for r in radii:
  lo=circle_sums(p,points,r-delta,*origin,step)[:,0];mid=circle_sums(p,points,r,*origin,step)[:,1];hi=circle_sums(p,points,r+delta,*origin,step)[:,2]
  if (lo>mid+1e-6).any() or (mid>hi+1e-6).any():raise ValueError('Numerical enclosure ordering failed')
  results[r]=(lo,mid,hi)
 return results

def line_grid(geoms,bounds,cell=20.,segment=2.):
 x0,y0,x1,y1=bounds;nx=int(round((x1-x0)/cell));ny=int(round((y1-y0)/cell));grid=np.zeros((ny,nx))
 if not len(geoms):return np.repeat(grid[:,:,None],3,axis=2)
 parts=shapely.get_parts(shapely.union_all(geoms));parts=shapely.segmentize(parts,max_segment_length=segment);coords,idx=shapely.get_coordinates(parts,return_index=True)
 if len(coords)<2:return np.repeat(grid[:,:,None],3,axis=2)
 same=idx[:-1]==idx[1:];a=coords[:-1][same];b=coords[1:][same];mid=(a+b)/2;weight=np.linalg.norm(b-a,axis=1);ij=np.floor((mid-[x0,y0])/cell).astype(int);ok=(ij[:,0]>=0)&(ij[:,0]<nx)&(ij[:,1]>=0)&(ij[:,1]<ny)
 np.add.at(grid,(ij[ok,1],ij[ok,0]),weight[ok]);return np.repeat(grid[:,:,None],3,axis=2)

class RasterWindow:
 def __init__(self,path,scale=1.):
  self.ds=rasterio.open(path);self.scale=scale;self.to_native=pyproj.Transformer.from_crs(2056,pyproj.CRS(self.ds.crs).to_2d(),always_xy=True);self.to_lv95=pyproj.Transformer.from_crs(pyproj.CRS(self.ds.crs).to_2d(),2056,always_xy=True)
 def grid(self,bounds,agriculture=None):
  x0,y0=self.to_native.transform(bounds[0],bounds[1]);x1,y1=self.to_native.transform(bounds[2],bounds[3]);ds=self.ds
  if x1<ds.bounds.left or x0>ds.bounds.right or y1<ds.bounds.bottom or y0>ds.bounds.top:return None
  window=rasterio.windows.from_bounds(x0,y0,x1,y1,ds.transform).round_offsets().round_lengths();window=window.intersection(rasterio.windows.Window(0,0,ds.width,ds.height));a=ds.read(1,window=window,masked=True).astype(np.float64);valid=~np.ma.getmaskarray(a)&np.isfinite(a.data)&(np.abs(a.data)<1e30);data=np.where(valid,a.data*self.scale,0.)
  transform=ds.window_transform(window);h,w=data.shape;xx=transform.c+(np.arange(w)+.5)*transform.a;yy=transform.f+(np.arange(h)+.5)*transform.e
  # The held LV03 rasters transform to LV95 by a translation. Refuse a non-grid transform.
  ex,ny=self.to_lv95.transform([xx[0],xx[-1],xx[0]],[yy[0],yy[-1],yy[-1]])
  if not np.allclose([ex[1]-ex[0],ny[1]-ny[0],ex[2]-ex[0]], [xx[-1]-xx[0],yy[-1]-yy[0],0],atol=1e-5,rtol=0):raise ValueError('Raster needs explicit reprojection; not a translated regular grid')
  if abs(transform.a+transform.e)>1e-8:raise ValueError('Square raster pixels required')
  if agriculture is not None:
   ee=ex[0]+np.arange(w)*transform.a;nn=ny[0]+np.arange(h)*transform.e;domain=agriculture(ee,nn);valid &= domain;data=np.where(valid,data,0.)
  grid=np.stack([valid,data,data**2],axis=2)[::-1].copy();origin=(float(ex[0]),float(ny[1]));return grid,origin,float(transform.a)

class Engine:
 def __init__(self,mode):
  self.mode=mode;self.local=threading.local();self.foot=None;self.ag=None
  if mode=='geometry':
   cols=['footprint_id','contained_existing_gwr_count','GBAUP'];self.foot=pa.concat_tables([pq.read_table(p,columns=cols) for p in sorted((BASE/'v1/sources/footprint_features').glob('part*.parquet'))]).to_pandas().set_index('footprint_id')
  else:
   d,xy=source('arealstatistik',['AS_4']);ij=np.rint(xy/100).astype(int);self.ag_origin=ij.min(axis=0);ij-=self.ag_origin;size=ij.max(axis=0)+1;self.ag=np.zeros((size[1],size[0]),bool);self.ag[ij[:,1],ij[:,0]]=d.AS_4.eq(2)
 def agriculture(self,e,n):
  xx=np.rint(e/100).astype(int)-self.ag_origin[0];yy=np.rint(n/100).astype(int)-self.ag_origin[1];out=np.zeros((len(n),len(e)),bool);vx=(xx>=0)&(xx<self.ag.shape[1]);vy=(yy>=0)&(yy<self.ag.shape[0]);out[np.ix_(vy,vx)]=self.ag[np.ix_(yy[vy],xx[vx])];return out
 def gpkg(self):
  if not hasattr(self.local,'gpkg'):self.local.gpkg=GeoPackage(TLM)
  return self.local.gpkg
 def measure(self,tx,ty,table,radii,tile_size,threads):
  set_num_threads(threads);points=np.column_stack([table[c].to_numpy() for c in ['capture_e','capture_n']]);halo=math.ceil((max(radii)+40)/20)*20;bounds=(tx*tile_size-halo,ty*tile_size-halo,(tx+1)*tile_size+halo,(ty+1)*tile_size+halo);origin=(bounds[0]+10,bounds[1]+10);polygon=shapely.box(*bounds);out={r:{} for r in radii};source_report={}
  if self.mode=='rasters':
   folder=ROOT/'geodata/external/labes_rasters'
   for name,filename,scale,ag in [('ndvi','labes_ind_neu14_ndvi_2020_lv95.tif',1e-4,None),('agricultural_lwi','labes_ind_neu12_lwi_2019_lv95.tif',1.,self.agriculture)]:
    reader=RasterWindow(folder/filename,scale);result=reader.grid(bounds,ag);reader.ds.close()
    if result is None:
     for r in radii:out[r].update({name+'_native_valid_pixels':np.zeros(len(points),dtype=int),name+'_mean':np.full(len(points),np.nan),name+'_sd':np.full(len(points),np.nan),name+'_valid_area_fraction_pixel_centre_estimate':np.zeros(len(points))})
     continue
    grid,native_origin,step=result;prefix=integral(grid);del grid
    for r in radii:
     count,total,squares=circle_sums(prefix,points,r,*native_origin,step).T;mean=np.divide(total,count,out=np.full(len(count),np.nan),where=count>0);sd=np.sqrt(np.maximum(0,np.divide(squares,count,out=np.full(len(count),np.nan),where=count>0)-mean**2));out[r].update({name+'_native_valid_pixels':count.astype(np.int32),name+'_mean':mean,name+'_sd':sd,name+'_valid_area_fraction_pixel_centre_estimate':count*step**2/(math.pi*r*r)})
    del prefix
   return out,source_report
  gpkg=self.gpkg();g,d=gpkg.query('tlm_bauten_gebaeude_footprint',polygon,());ok=shapely.is_valid(g)&~shapely.is_empty(g);source_report['invalid_footprints_excluded']=int((~ok).sum());g=g[ok];d=d.loc[ok];fd=self.foot.loc[d.id.to_numpy()];one=fd.contained_existing_gwr_count.eq(1).to_numpy();period=fd.GBAUP.to_numpy();known=np.isin(period,range(8011,8024))&one
  categories={'building_union':(g,False),'building_record_all':(g,True),'building_record_unmatched':(g[fd.contained_existing_gwr_count.eq(0)],True),'building_record_ambiguous':(g[fd.contained_existing_gwr_count.gt(1)],True),'building_record_period_unknown_unique':(g[one&~known],True)}
  categories.update({'building_record_period_'+str(p):(g[one&(period==p)],True) for p in range(8011,8024)})
  for name,(geom,records) in categories.items():
   values=bounded_sums(raster_area_grid(geom,bounds,records=records),points,radii,origin,20.,math.sqrt(2)*10)
   for r,(lo,mid,hi) in values.items():
    for suffix,arr in [('lower',lo),('estimate',mid),('upper',hi)]:out[r][name+'_area_m2_'+suffix]=arr
  cover,cd=gpkg.query('tlm_bb_bodenbedeckung',polygon);ok=shapely.is_valid(cover);source_report['invalid_cover_excluded']=int((~ok).sum());cover=cover[ok];cd=cd.loc[ok]
  for name,kinds in [('forest',['Wald','Wald offen','Gebueschwald']),('water',['Stehende Gewaesser','Fliessgewaesser'])]:
   geom=cover[cd.objektart.isin(kinds).to_numpy()];values=bounded_sums(raster_area_grid(geom,bounds),points,radii,origin,20.,math.sqrt(2)*10)
   for r,(lo,mid,hi) in values.items():
    for suffix,arr in [('lower',lo),('estimate',mid),('upper',hi)]:out[r][name+'_area_m2_'+suffix]=arr
   if name=='water':
    geom=np.asarray([shapely.boundary(shapely.union_all(geom))],dtype=object) if len(geom) else np.empty(0,object);values=bounded_sums(line_grid(geom,bounds),points,radii,origin,20.,math.sqrt(2)*10+1.)
    for r,(lo,mid,hi) in values.items():
     for suffix,arr in [('lower',lo),('estimate',mid),('upper',hi)]:out[r]['water_original_boundary_m_'+suffix]=arr
  for layer,name in [('tlm_strassen_strasse','road'),('tlm_oev_eisenbahn','rail')]:
   geom,dd=gpkg.query(layer,polygon,['objektart','stufe','kunstbaute']);ok=shapely.is_valid(geom);source_report['invalid_'+name+'_records_excluded']=int((~ok).sum());geom=geom[ok];dd=dd.loc[ok].reset_index(drop=True)
   # Separate source classes AND levels/structures; never connect flyovers at planimetric crossings.
   for key,index in dd.groupby(['objektart','stufe','kunstbaute'],dropna=False).groups.items():
    key='__'.join(str(x) for x in key);values=bounded_sums(line_grid(geom[list(index)],bounds),points,radii,origin,20.,math.sqrt(2)*10+1.)
    for r,(lo,mid,hi) in values.items():
     for suffix,arr in [('lower',lo),('estimate',mid),('upper',hi)]:out[r][name+'__'+key+'__length_m_'+suffix]=arr
  for layer in ['tlm_namen_flurname','tlm_namen_name_pkt','tlm_namen_siedlungsname_zentrum']:
   geom,dd=gpkg.query(layer,polygon,());valid=shapely.get_type_id(geom)==0;coords=shapely.get_coordinates(geom[valid]);tree=cKDTree(coords)
   for r in radii:out[r][layer+'_record_count']=tree.query_ball_point(points,r,return_length=True,workers=threads)
  return out,source_report

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--captures',type=Path);ap.add_argument('--mode',choices=['rasters','geometry'],required=True);ap.add_argument('--radii',nargs='+',type=float,required=True);ap.add_argument('--workers',type=int,default=3);ap.add_argument('--threads-per-worker',type=int,default=4);ap.add_argument('--tile-size',type=int,default=8000);ap.add_argument('--limit-tiles',type=int);ap.add_argument('--tile-key',type=int,nargs=2);args=ap.parse_args()
 if args.tile_size%20 or args.workers*args.threads_per_worker>12 or min(args.radii)<=40:raise ValueError('Invalid computational settings')
 out=args.out/('neighborhood_'+args.mode);out.mkdir(parents=True,exist_ok=True);captures=args.captures or args.out/'captures';files=sorted(captures.glob('part*.parquet'))
 paths=[TLM] if args.mode=='geometry' else [ROOT/'geodata/external/labes_rasters'/n for n in ['labes_ind_neu14_ndvi_2020_lv95.tif','labes_ind_neu12_lwi_2019_lv95.tif']]
 contract=dict(captures_sha256=digest(captures/'DONE.json'),source_files=binding(paths),implementation_sha256=digest(__file__),helper_sha256=digest(Path(__file__).with_name('national_study_neighborhoods_20261007.py')),radii=args.radii,tile_size=args.tile_size,limit_tiles=args.limit_tiles,tile_key=args.tile_key,all_canonical_coordinates=True,primary_radius_adopted=False)
 contract['auxiliary_sources']=binding(sorted((BASE/'v1/sources'/('footprint_features' if args.mode=='geometry' else 'arealstatistik')).glob('part*.parquet')))
 if (out/'INPUTS.json').exists() and json.loads((out/'INPUTS.json').read_text())!=contract:raise ValueError('Changed-input resume refused')
 dump(out/'INPUTS.json',contract)
 if (out/'DONE.json').exists():print('Already complete',flush=True);return
 guard(out);start=time.time();locations=pa.concat_tables([pq.read_table(p,columns=['capture_id','capture_e','capture_n']) for p in files]);xy=np.column_stack([locations[c].to_numpy() for c in ['capture_e','capture_n']]);tiles=np.floor(xy/args.tile_size).astype(int);order=np.lexsort((tiles[:,0],tiles[:,1]));ordered=tiles[order];cuts=np.r_[0,np.flatnonzero(np.any(ordered[1:]!=ordered[:-1],axis=1))+1,len(order)];jobs=[(int(ordered[a,0]),int(ordered[a,1]),order[a:b]) for a,b in zip(cuts[:-1],cuts[1:])];jobs=jobs[:args.limit_tiles] if args.limit_tiles else jobs; jobs=[j for j in jobs if list(j[:2])==args.tile_key] if args.tile_key else jobs;engine=Engine(args.mode);print(json.dumps(dict(mode=args.mode,tiles=len(jobs),locations=len(locations))),flush=True)
 def run(job):
  tx,ty,ids=job;key=f'{tx}_{ty}';done=out/(key+'.json')
  if done.exists():return json.loads(done.read_text())
  guard(out);t=locations.take(pa.array(ids));values,source_report=engine.measure(tx,ty,t,args.radii,args.tile_size,args.threads_per_worker);outputs=[]
  for radius,data in values.items():
   directory=out/f'r{radius:g}';directory.mkdir(exist_ok=True);target=directory/(key+'.parquet');table=pa.table(dict(capture_id=t['capture_id'],capture_e=t['capture_e'],capture_n=t['capture_n'],radius_m=np.full(len(t),radius),**data));temp=target.with_suffix('.tmp');pq.write_table(table,temp,compression='zstd');temp.replace(target);outputs.append(dict(path=str(target),sha256=digest(target),rows=len(t)))
  report=dict(tile=[tx,ty],rows=len(ids),outputs=outputs,source_report=source_report);dump(done,report);return report
 total=0
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
  for count,report in enumerate(pool.map(run,jobs),1):
   total+=report['rows']
   if count%10==0:print(json.dumps(dict(mode=args.mode,tiles=count,rows=total,seconds=time.time()-start)),flush=True)
 dump(out/'METHOD.json',dict(rasters='Exact native pixel-centre Euclidean-circle statistics, source masks respected, no resampling; LWI domain from dated AS4 agriculture.',geometry='2 m centre/interior/all-touched area grids aggregate to 20 m computational cells; inner/outer radius displacement 10*sqrt(2) m encloses circle areas. Record-area sums count record overlap, union-area fields do not. Lines union within source class/level/structure then segment to <=2 m, weighted segment midpoints aggregated to 20 m cells; displacement bound 1+10*sqrt(2) m. Candidate coordinates remain unchanged.',missing_transport_class_field='zero mapped length for that source class/level/structure within a completed tile; not certified environmental absence',source_completeness='Mapped valid records only; invalid exclusions recorded per tile; point/circle outside national support must retain external coverage flags.'))
 dump(out/'DONE.json',dict(rows_per_radius=total,radii=args.radii,tiles=len(jobs),seconds=time.time()-start,complete_population=args.limit_tiles is None and args.tile_key is None,inputs_sha256=digest(out/'INPUTS.json')));print((out/'DONE.json').read_text(),flush=True)
if __name__=='__main__':main()
