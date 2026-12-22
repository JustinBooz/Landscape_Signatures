"""Independent direct native-pixel masks check the national prefix-sum products."""
from pathlib import Path
import math,time
import numpy as np,pyarrow.parquet as pq,rasterio
from assemble_study_population_20261007 import DEFAULT_OUT,ROOT,digest,dump
from national_study_geometry_20261007 import Engine
import environment_measurements_20261007 as em

def main():
 root=DEFAULT_OUT;files=sorted((root/'neighborhood_rasters/r1024').glob('*.parquet'));engine=Engine('rasters');checks=[];start=time.time()
 for ix in np.linspace(0,len(files)-1,12,dtype=int):
  path=files[ix];base=pq.read_table(path,columns=['capture_id']);index=len(base)//2
  for r in [512,1024,2048]:
   record=pq.read_table(path.parent.parent/f'r{r}'/path.name).slice(index,1).to_pylist()[0];e,n=record['capture_e'],record['capture_n']
   for name,filename,scale in [('ndvi','labes_ind_neu14_ndvi_2020_lv95.tif',1e-4),('agricultural_lwi','labes_ind_neu12_lwi_2019_lv95.tif',1.)]:
    with rasterio.open(ROOT/'geodata/external/labes_rasters'/filename) as ds:
     transform=em.pyproj.Transformer.from_crs(2056,em.pyproj.CRS(ds.crs).to_2d(),always_xy=True);x,y=transform.transform(e,n);window=rasterio.windows.from_bounds(x-r,y-r,x+r,y+r,ds.transform);c0=math.floor(window.col_off);r0=math.floor(window.row_off);window=rasterio.windows.Window(c0,r0,math.ceil(window.col_off+window.width)-c0,math.ceil(window.row_off+window.height)-r0)
     try:window=window.intersection(rasterio.windows.Window(0,0,ds.width,ds.height))
     except rasterio.errors.WindowError:window=None
     values=np.array([],float)
     if window is not None:
      a=ds.read(1,window=window,masked=True);t=ds.window_transform(window);xx=t.c+(np.arange(a.shape[1])+.5)*t.a;yy=t.f+(np.arange(a.shape[0])+.5)*t.e;valid=~np.ma.getmaskarray(a)&np.isfinite(a.data)&(np.abs(a.data)<1e30);valid &= (xx[None,:]-x)**2+(yy[:,None]-y)**2<=r*r
      if name=='agricultural_lwi':
       inverse=em.pyproj.Transformer.from_crs(em.pyproj.CRS(ds.crs).to_2d(),2056,always_xy=True);ex,_=inverse.transform(xx,np.full(len(xx),y));_,ny=inverse.transform(np.full(len(yy),x),yy);valid &= engine.agriculture(ex,ny)
      values=a.data[valid].astype(float)*scale
    expected=[len(values),float(values.mean()) if len(values) else np.nan,float(values.std()) if len(values) else np.nan];observed=[record[name+'_native_valid_pixels'],record[name+'_mean'],record[name+'_sd']]
    np.testing.assert_allclose(observed,expected,rtol=1e-7,atol=1e-6,equal_nan=True,err_msg=str((path.stem,record['capture_id'],r,name)));checks.append(dict(capture_id=record['capture_id'],radius=r,source=name,count=len(values),passed=True))
 dump(root/'native_raster_validation.json',dict(passed=True,checks=checks,queries=len(checks),implementation_sha256=digest(__file__),scope='Direct raster reads and explicit circle masks independent of prefix integration',seconds=time.time()-start));print('Passed',len(checks),'native raster comparisons',flush=True)
if __name__=='__main__':main()
