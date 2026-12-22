#!/usr/bin/env python3
"""GIS map handoff: every axis, measured support, recurrence and region cuts."""
from pathlib import Path
import json,hashlib,time,os
import numpy as np,pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.enums import ColorInterp
from pyproj import Transformer
OUT=Path(os.environ.get('MAP_OUTPUT','/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009'));PUB=OUT/'public';GIS=OUT/'geotiff';GIS.mkdir(exist_ok=True)
def main():
 m=json.loads((PUB/'manifest.json').read_text());grid=m['grid_m'];cells=pd.read_parquet(OUT/'cells.parquet');x=np.load(OUT/'observed.npy',mmap_mode='r');p=np.load(OUT/'predicted.npy',mmap_mode='r');v=np.load(OUT/'within_cell_variance.npy',mmap_mode='r')
 west=float(cells.e.min()-grid/2);north=float(cells.n.max()+grid/2);width=int((cells.e.max()-cells.e.min())/grid+1);height=int((cells.n.max()-cells.n.min())/grid+1)
 col=((cells.e.to_numpy()-west)/grid).astype(int);row=((north-cells.n.to_numpy())/grid).astype(int);transform=from_origin(west,north,grid,grid)
 files=[]
 def raster(name,data,descriptions,dtype='float32',nodata=np.nan,rgba=False):
  path=GIS/name
  if not path.exists():
   array=np.full((data.shape[1],height,width),0 if rgba else nodata,dtype=dtype);array[:,row,col]=data.T
   with rasterio.open(path,'w',driver='GTiff',width=width,height=height,count=data.shape[1],dtype=dtype,crs='EPSG:2056',transform=transform,nodata=None if rgba else nodata,compress='deflate',predictor=3 if dtype=='float32' else 2,tiled=True,blockxsize=256,blockysize=256) as dst:
    dst.write(array)
    for i,desc in enumerate(descriptions,1):dst.set_band_description(i,desc)
    dst.update_tags(model=m['model'],population=f'supported recorded captures aggregated by {grid}m display cell',geography='predictions averaged at observed capture coordinates; missing cells not interpolated',qualification='descriptive release; no calibrated place-error claim')
    if rgba:dst.colorinterp=(ColorInterp.red,ColorInterp.green,ColorInterp.blue,ColorInterp.alpha)
  with rasterio.open(path) as src:
   assert src.crs.to_epsg()==2056 and src.transform==transform and src.count==data.shape[1]
   # Independent file readback of every populated and missing raster cell.
   a=src.read();np.testing.assert_allclose(a[:,row,col],data.T,rtol=1e-6,atol=1e-8,equal_nan=True)
   mask=np.ones((height,width),bool);mask[row,col]=False
   if rgba:assert (a[3,mask]==0).all()
   elif np.isnan(nodata):assert np.isnan(a[:,mask]).all()
   else:assert (a[:,mask]==nodata).all()
  files.append({'file':str(path.relative_to(OUT)),'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bands':descriptions})
 for axis in range(m['axes']):
  raster(f'axis_{axis+1:04d}.tif',np.column_stack([x[:,axis],p[:,axis],np.sqrt(v[:,axis])]),['observed_capture_mean','predicted_intact_reference_mean','between_capture_standard_deviation'])
  if axis%200==0:print('axis rasters',axis,m['axes'],flush=True)
 raster('capture_support.tif',cells[['captures','verified_acquisition_captures']].to_numpy(),['recorded_capture_count','verified_acquisition_eligible_capture_count'],'int32',-1)
 for nn in [4,8,16]:
  for cut in [8,16,32,64]:raster(f'regions_neighbors{nn}_cut{cut}.tif',np.fromfile(PUB/f'regions_{nn}_{cut}.bin',dtype='<i4')[:,None],['exploratory_ward_region_id'],'int32',-1)
 rec=np.load(OUT/'recurrence.npz');rankbuf=np.fromfile(PUB/'recurrence.bin',dtype='<f4').reshape(len(cells),36)
 for j,radius in enumerate(rec['radii']):
  for ri,rank in enumerate(rec['neighbor_ranks']):
   raster(f'resemblance_{int(radius)}m_neighbor{int(rank)}.tif',np.column_stack([rec['distance'][:,j,ri],rankbuf[:,12+j*3+ri],rec['cross_dominant_source_distance'][:,j,ri]]),['full_profile_distance','resolved_cell_resemblance_percentile_0_to_1','different_dominant_source_distance'])
 rgb=np.fromfile(PUB/'colours.bin',dtype='<f4').reshape(-1,3);rgba=np.column_stack([np.rint(rgb*255),np.full(len(cells),255)]).astype('uint8');raster('similarity_display_rgba.tif',rgba,['red','green','blue','alpha'],'uint8',0,True)
 lon,lat=Transformer.from_crs(2056,4326,always_xy=True).transform(cells.e.to_numpy(),cells.n.to_numpy());features=[]
 for i in range(len(cells)):features.append({'type':'Feature','geometry':{'type':'Point','coordinates':[round(float(lon[i]),7),round(float(lat[i]),7)]},'properties':{'cell_index':i,'e':int(cells.e.iloc[i]),'n':int(cells.n.iloc[i]),'captures':int(cells.captures.iloc[i]),'role':f'{grid}m display-cell centre'}})
 (OUT/'cell_centres.geojson').write_text(json.dumps({'type':'FeatureCollection','features':features},separators=(',',':')))
 receipt={'model':m['model'],'crs':'EPSG:2056','transform':list(transform),'width':width,'height':height,'grid_m':grid,'axis_numbering':'1-based file names; original coordinates are zero-based','files':files,'raster_readback_verified':True,'completed':time.time()};(OUT/'MAP_RASTERS.json').write_text(json.dumps(receipt,indent=2));print('map rasters verified',len(files),flush=True)
if __name__=='__main__':main()
