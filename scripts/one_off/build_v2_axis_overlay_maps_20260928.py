#!/usr/bin/env python3
"""V1-style transparent geographic overlays of exact V2 atom-token directions.

The 32 leading directions mirror the V1 map-gallery depth, with direction 41
added so every direction shown in the campaign report is available. This is a
publication set, not a chosen number of landscape axes. All 1,024 directions
retain their existing 5-km diagnostic maps.
"""
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925'
OUT=BASE/'axis_overlay_v1style_20260928'
MAPS=OUT/'maps'
SCORES=Path('/media/jubooz/DISK_3/v2_sparse_atom_token_scores_r1024_20260925/mean.npy')
MANIFEST=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/manifest.parquet'
ORIGINAL=ROOT/'graph_pipeline/outputs_v2_vitl_maskaware_regionmean_geometry/original_row.npy'
GRID=json.loads((ROOT/'webapp/dist/data/gradient_grid.json').read_text())
LON0=float(GRID['lon0']);LAT0=float(GRID['lat0'])
DLON=0.0012;DLAT=0.0008
NX=int(np.ceil(GRID['nx']*GRID['clon']/DLON));NY=int(np.ceil(GRID['ny']*GRID['clat']/DLAT))
SIGMA=2.0
EXAMPLES=json.loads((BASE/'campaign_findings_20260927/global_axis_pairs/examples/examples.json').read_text())
EXAMPLE_AXES=sorted(x['direction'] for x in EXAMPLES)
DIRECTIONS=sorted(set(range(1,33))|set(EXAMPLE_AXES))

def write_json(path, data):
 path.write_text(json.dumps(data,ensure_ascii=False,indent=2))

def prepare():
 """Make a lossless compact-row -> fine-grid cell index with identity checked."""
 import pyarrow.parquet as pq
 from pyproj import Transformer
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'grid_complete.json').exists():return
 t0=time.time()
 table=pq.read_table(MANIFEST,columns=['original_global_index','lv95_easting','lv95_northing'])
 original=np.load(ORIGINAL,mmap_mode='r')
 assert len(table)==len(original)==15902406
 row=table['original_global_index'].to_numpy(zero_copy_only=False)
 assert np.array_equal(row,original),'Compact score rows and geodata must refer to the same original photographs'
 east=table['lv95_easting'].to_numpy(zero_copy_only=False)
 north=table['lv95_northing'].to_numpy(zero_copy_only=False)
 lon,lat=Transformer.from_crs(2056,4326,always_xy=True).transform(east,north)
 ix=np.floor((lon-LON0)/DLON).astype(np.int32)
 iy=np.floor((lat-LAT0)/DLAT).astype(np.int32)
 valid=np.isfinite(lon)&np.isfinite(lat)&(ix>=0)&(ix<NX)&(iy>=0)&(iy<NY)
 flat=np.full(len(row),-1,np.int32)
 flat[valid]=iy[valid]*NX+ix[valid]
 occupied,inverse=np.unique(flat[valid],return_inverse=True)
 compact=np.full(len(row),-1,np.int32)
 compact[valid]=inverse.astype(np.int32)
 counts=np.bincount(inverse,minlength=len(occupied)).astype(np.int32)
 np.save(OUT/'compact_cell.npy',compact)
 np.save(OUT/'occupied_cell.npy',occupied.astype(np.int32))
 np.save(OUT/'occupied_n.npy',counts)
 write_json(OUT/'grid_complete.json',dict(complete=True,images=len(row),in_bounds=int(valid.sum()),occupied_cells=len(occupied),nx=NX,ny=NY,lon0=LON0,lat0=LAT0,dlon=DLON,dlat=DLAT,elapsed_s=round(time.time()-t0,1),
  identity='manifest.original_global_index equals original_row.npy, row by row'))
 print('grid ready',int(valid.sum()),'images',len(occupied),'occupied cells',flush=True)

def aggregate():
 """Read the 32-GB row-major score store once in chunks; sum every mapped axis."""
 if (OUT/'aggregate_complete.json').exists():return
 t0=time.time();scores=np.load(SCORES,mmap_mode='r')
 ids=np.load(OUT/'compact_cell.npy',mmap_mode='r')
 occupied=np.load(OUT/'occupied_cell.npy',mmap_mode='r')
 assert scores.shape==(len(ids),1024) and scores.dtype==np.float16
 cols=np.array(DIRECTIONS,dtype=np.int32)-1
 sums=np.zeros((len(cols),len(occupied)),np.float64)
 chunk=250000
 for start in range(0,len(ids),chunk):
  stop=min(start+chunk,len(ids))
  c=np.asarray(ids[start:stop]);good=c>=0
  if not good.any():continue
  values=np.asarray(scores[start:stop][:,cols],np.float32)[good]
  assert np.isfinite(values).all(),f'Non-finite image score in {start}:{stop}'
  c=c[good];order=np.argsort(c,kind='stable');cs=c[order]
  breaks=np.r_[0,np.flatnonzero(cs[1:]!=cs[:-1])+1]
  u=cs[breaks]
  grouped=np.add.reduceat(values[order].astype(np.float64),breaks,axis=0)
  sums[:,u]+=grouped.T
  if (start//chunk)%8==0:print('aggregated',stop,'/',len(ids),'elapsed',round(time.time()-t0),'s',flush=True)
 np.save(OUT/'occupied_sums_f32.npy',sums.astype(np.float32))
 counts=np.load(OUT/'occupied_n.npy')
 overall=sums.sum(axis=1)/counts.sum()
 write_json(OUT/'aggregate_complete.json',dict(complete=True,directions=DIRECTIONS,images=int(counts.sum()),sum_shape=list(sums.shape),mean_by_direction={str(d):float(v) for d,v in zip(DIRECTIONS,overall)},elapsed_s=round(time.time()-t0,1),score_contract=str(BASE/'token_scores_r1024/contract.json')))
 print('axis aggregates ready',flush=True)

def render():
 from scipy.ndimage import gaussian_filter
 from matplotlib import colormaps
 from PIL import Image
 import geopandas as gpd, shapely
 OUT.mkdir(exist_ok=True);MAPS.mkdir(exist_ok=True)
 occupied=np.load(OUT/'occupied_cell.npy',mmap_mode='r')
 count=np.load(OUT/'occupied_n.npy',mmap_mode='r')
 sums=np.load(OUT/'occupied_sums_f32.npy',mmap_mode='r')
 assert sums.shape==(len(DIRECTIONS),len(occupied))
 count_grid=np.zeros(NX*NY,np.float32);count_grid[occupied]=count
 count_grid=count_grid.reshape(NY,NX)
 support=gaussian_filter(count_grid,SIGMA)
 positives=support[support>0]
 alpha=(np.clip(support/(np.percentile(positives,55)+1e-9),0,1)**0.55*235).astype(np.uint8)
 border=gpd.read_file(ROOT/'geodata/switzerland.geojson').union_all()
 shapely.prepare(border)
 xx,yy=np.meshgrid(LON0+(np.arange(NX)+.5)*DLON,LAT0+(np.arange(NY)+.5)*DLAT)
 inside=shapely.contains_xy(border,xx.ravel(),yy.ravel()).reshape(NY,NX)
 alpha[~inside]=0
 del xx,yy
 cmap=colormaps['coolwarm']
 limits={}
 for j,d in enumerate(DIRECTIONS):
  png=MAPS/f'd{d:03d}.png'
  webp=MAPS/f'd{d:03d}.webp'
  receipt=MAPS/f'd{d:03d}.json'
  if png.exists() and receipt.exists():
   if not webp.exists():Image.open(png).save(webp,'WEBP',quality=88,method=3)
   limits[str(d)]=json.loads(receipt.read_text())['display_limit_abs'];continue
  grid=np.zeros(NX*NY,np.float32);grid[occupied]=sums[j]
  smoothed=gaussian_filter(grid.reshape(NY,NX),SIGMA)
  value=np.divide(smoothed,support,out=np.zeros_like(smoothed),where=support>1e-6)
  observed=(count_grid>0)&inside
  limit=float(np.percentile(np.abs(value[observed]),98))
  assert np.isfinite(limit) and limit>0
  colour=np.clip(.5+value/(2*limit),0,1)
  rgba=(cmap(colour)*255).astype(np.uint8)
  rgba[...,3]=alpha
  rgba[support<=1e-6,3]=0
  Image.fromarray(rgba[::-1],'RGBA').save(png,optimize=True)
  Image.fromarray(rgba[::-1],'RGBA').save(webp,'WEBP',quality=88,method=3)
  (MAPS/f'd{d:03d}.pgw').write_text(f'{DLON:.10f}\n0\n0\n{-DLAT:.10f}\n{LON0+DLON/2:.10f}\n{LAT0+(NY-.5)*DLAT:.10f}\n')
  (MAPS/f'd{d:03d}.prj').write_text('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]')
  write_json(receipt,dict(direction=d,complete=True,display_limit_abs=limit,colour_zero=0,clip_quantile_of_abs_observed_score=98,coordinate_system='EPSG:4326',images=int(count.sum()),method='Gaussian Nadaraya-Watson of support-normalized image scores; original 8x8 retained-token score is already computed upstream; density controls alpha, outside Swiss border transparent'))
  limits[str(d)]=limit
  print('rendered',d,round(png.stat().st_size/1e6,2),'MB',flush=True)
 write_json(OUT/'method.json',dict(complete=True,directions=DIRECTIONS,selection='Leading 32 exact directions by eigenvalue, plus every direction displayed in the report. Publication/display scope only; no inferred axis count.',v1_comparison='same WGS84 fine grid and sigma-2-cell Gaussian support-weighted display, but V2 scores, exterior mask and atom-token axes are distinct; axis numbers and semantics do not transfer from V1',bounds=[[LAT0,LON0],[LAT0+NY*DLAT,LON0+NX*DLON]],nx=NX,ny=NY,sigma_cells=SIGMA,cell_size_degrees=[DLON,DLAT],alpha='smoothed photographic support, clipped at the positive-cell 55th percentile and exponent 0.55; outside Switzerland transparent',colour='coolwarm centered on true axis score zero; clipped at the 98th percentile of absolute smoothed score over observed Swiss cells',display_limits_abs=limits,score_source=str(SCORES),grid_receipt=str(OUT/'grid_complete.json'),aggregate_receipt=str(OUT/'aggregate_complete.json')))

def validate():
 """Compare un-smoothed fine-cell sums with the independently stored 5-km fields."""
 from pyproj import Transformer
 occupied=np.load(OUT/'occupied_cell.npy',mmap_mode='r')
 counts=np.load(OUT/'occupied_n.npy',mmap_mode='r')
 sums=np.load(OUT/'occupied_sums_f32.npy',mmap_mode='r')
 lon=LON0+(occupied%NX+.5)*DLON
 lat=LAT0+(occupied//NX+.5)*DLAT
 east,north=Transformer.from_crs(4326,2056,always_xy=True).transform(lon,lat)
 key=np.floor(east/5000).astype(np.int64)*100000+np.floor(north/5000).astype(np.int64)
 unique,inverse=np.unique(key,return_inverse=True)
 n=np.bincount(inverse,weights=counts)
 with np.load(BASE/'direction_atlas_r1024/block_means.npz') as z:
  reference=z['block_x']*100000+z['block_y'];truth=z['block_means']
 lookup={int(k):i for i,k in enumerate(reference)}
 mapped=np.array([lookup.get(int(k),-1) for k in unique])
 ok=(mapped>=0)&(n>=20)
 rows=[]
 for j,d in enumerate(DIRECTIONS):
  avg=np.bincount(inverse,weights=sums[j],minlength=len(unique))/np.maximum(n,1)
  t=truth[d-1,mapped[ok]];v=avg[ok];good=np.isfinite(t)
  corr=float(np.corrcoef(v[good],t[good])[0,1])
  mad=float(np.median(np.abs(v[good]-t[good])))
  rows.append(dict(direction=d,blocks=int(good.sum()),pearson_r=corr,median_absolute_difference=mad))
 assert min(x['pearson_r'] for x in rows)>.99,'Fine-to-coarse score reconciliation failed'
 write_json(OUT/'validation.json',dict(complete=True,comparison='Fine-cell centres assigned to stored 5-km blocks; independent coarse map averages were made directly from image coordinates, so border-cell differences are expected',minimum_pearson_r=min(x['pearson_r'] for x in rows),median_pearson_r=float(np.median([x['pearson_r'] for x in rows])),directions=rows))
 print('validation min r',min(x['pearson_r'] for x in rows),flush=True)

def page():
 import pandas as pd
 d=pd.read_parquet(BASE/'direction_atlas_r1024/directions.parquet').set_index('direction')
 manifest=json.loads((OUT/'method.json').read_text())
 entries=[]
 for axis in DIRECTIONS:
  r=d.loc[axis]
  entries.append(dict(axis=axis,variance_fraction=float(r.eigenvalue)/float(json.loads((BASE/'full_exact/complete.json').read_text())['full_atom_trace']),moran=float(r.morans_i_5km),split_cos=float(r.split_half_matched_cos),example=axis in EXAMPLE_AXES,limit=float(manifest['display_limits_abs'][str(axis)])))
 template=(ROOT/'scripts/one_off/v2_axis_overlay_template.html').read_text()
 html=template.replace('__AXES_JSON__',json.dumps(entries).replace('</','<\\/')).replace('__BOUNDS_JSON__',json.dumps(manifest['bounds']))
 (OUT/'index.html').write_text(html)
 print('explorer',OUT/'index.html',flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--step',choices=['all','prepare','aggregate','render','validate','page'],default='all');args=parser.parse_args()
 if args.step in ('all','prepare'):prepare()
 if args.step in ('all','aggregate'):aggregate()
 if args.step in ('all','render'):render()
 if args.step in ('all','validate'):validate()
 if args.step in ('all','page'):page()
