"""Independent native DEM windows validate production moments and quantile bounds."""
from pathlib import Path
import math,time
import numpy as np
import pyarrow.parquet as pq
import rasterio
from rasterio.windows import from_bounds
from assemble_study_population_20261007 import DEFAULT_OUT,digest,dump

def window(e,n,r,manifest):
    x0=math.floor((e-r-4)/2)*2;y0=math.floor((n-r-4)/2)*2
    x1=math.ceil((e+r+4)/2)*2;y1=math.ceil((n+r+4)/2)*2
    a=np.full(((y1-y0)//2,(x1-x0)//2),np.nan,np.float32)
    for ex in range(x0//1000,math.ceil(x1/1000)):
        for ny in range(y0//1000,math.ceil(y1/1000)):
            record=manifest.get((ex,ny))
            if record is None:continue
            with rasterio.open(record['path']) as ds:
                left=max(x0,int(ds.bounds.left));right=min(x1,int(ds.bounds.right))
                bottom=max(y0,int(ds.bounds.bottom));top=min(y1,int(ds.bounds.top))
                if right<=left or top<=bottom:continue
                pixels=ds.read(1,window=from_bounds(left,bottom,right,top,ds.transform),masked=True).astype(np.float32).filled(np.nan)
                pixels[np.abs(pixels)>1e10]=np.nan
                iy=(y1-top)//2;ix=(left-x0)//2;a[iy:iy+len(pixels),ix:ix+pixels.shape[1]]=pixels
    x=x0+2*np.arange(a.shape[1])+1;y=y1-2*np.arange(a.shape[0])-1
    return a,x,y

def main():
    root=DEFAULT_OUT;stage=root/'neighborhood_terrain'
    if not (stage/'DONE.json').exists():raise ValueError('Terrain stage must be complete')
    manifest={(r['easting_km'],r['northing_km']):r for r in pq.read_table(root/'dem_source/tiles.parquet').to_pylist() if r['status']=='verified'}
    files=sorted((stage/'r1024').glob('*.parquet'));checks=[];start=time.time()
    for ix in np.linspace(0,len(files)-1,12,dtype=int):
        path=files[ix];index=pq.ParquetFile(path).metadata.num_rows//2
        for r in [512,1024,2048]:
            row=pq.read_table(stage/f'r{r}'/path.name).slice(index,1).to_pylist()[0]
            a,x,y=window(row['capture_e'],row['capture_n'],r,manifest)
            inside=(x[None,:]-row['capture_e'])**2+(y[:,None]-row['capture_n'])**2<=r*r
            # Explicit central differences; production uses np.gradient over its full mosaic.
            dx=np.full_like(a,np.nan);dy=np.full_like(a,np.nan)
            dx[:,1:-1]=(a[:,2:]-a[:,:-2])/4;dy[1:-1,:]=(a[:-2,:]-a[2:,:])/4
            slope=np.degrees(np.arctan(np.hypot(dx,dy))).astype(np.float32)
            for name,array,unit,count_field in [('elevation',a,'m','terrain_native_valid_pixels'),('slope',slope,'deg','terrain_slope_valid_pixels')]:
                values=array[inside&np.isfinite(array)].astype(float)
                expected=[len(values),values.mean() if len(values) else np.nan,values.std() if len(values) else np.nan]
                observed=[row[count_field],row[f'terrain_{name}_mean_{unit}'],row[f'terrain_{name}_sd_{unit}']]
                np.testing.assert_allclose(observed,expected,atol=1e-5,rtol=1e-7,equal_nan=True,err_msg=str((path.stem,r,name)))
                if name=='elevation' and len(values):
                    for q in [5,95]:
                        truth=np.quantile(values,q/100,method='inverted_cdf')
                        assert row[f'terrain_elevation_p{q:02d}_lower_m']<=truth<=row[f'terrain_elevation_p{q:02d}_upper_m'],(path.stem,r,q,truth)
            # Production declares ascending LV95 bins: a point exactly on a horizontal
            # pixel boundary belongs to the cell immediately north of that boundary.
            px=int(np.floor((row['capture_e']-x[0]+1)/2));py=len(y)-1-int(np.floor((row['capture_n']-(y[-1]-1))/2))
            np.testing.assert_allclose([row['canonical_elevation_m'],row['canonical_slope_central_difference_deg']],[a[py,px],slope[py,px]],atol=1e-5,rtol=1e-7,equal_nan=True)
            norm=float(np.hypot(dx[py,px],dy[py,px]))
            aspect=[-float(dx[py,px])/norm,-float(dy[py,px])/norm] if np.isfinite(norm) and norm>0 else [np.nan,np.nan]
            np.testing.assert_allclose([row['canonical_aspect_sin'],row['canonical_aspect_cos']],aspect,atol=1e-6,rtol=1e-7,equal_nan=True)
            checks.append(dict(tile=path.stem,capture_id=row['capture_id'],radius=r,valid_pixels=row['terrain_native_valid_pixels'],passed=True))
    dump(root/'native_terrain_validation.json',dict(passed=True,queries=len(checks),checks=checks,scope='Independent small native DEM windows, direct circle masks and explicit central differences; moments and quantile enclosure checked against production',implementation_sha256=digest(__file__),seconds=time.time()-start))
    print('Passed',len(checks),'native terrain queries',flush=True)

if __name__=='__main__':main()
