"""Shared, explicit-support environmental measurements. See the completion contract."""
from pathlib import Path
import hashlib, json, math, os, sqlite3
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyproj
os.environ['PROJ_DATA']=pyproj.datadir.get_data_dir()
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window
import shapely
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]
BASE=Path('/media/jubooz/DISK_2/human_study_metadata_cpu_20261007')
PRIOR=BASE/'v1'
OUT=BASE/'completion_v1'

def gpkg_wkb(blob):
    if blob is None:return None
    if blob[:2]!=b'GP':raise ValueError('Not a GeoPackage geometry')
    return blob[8+{0:0,1:32,2:48,3:48,4:64}[(blob[3]>>1)&7]:]

def membership(tree,points):
    """Exact covered-by, accelerating with prepared source polygons; ambiguity stays null."""
    pairs=tree.query(points)
    if pairs.shape[1]:pairs=pairs[:,shapely.covers(tree.geometries[pairs[1]],points[pairs[0]])]
    count=np.bincount(pairs[0],minlength=len(points));ix=np.full(len(points),-1,dtype=np.int64)
    one=count[pairs[0]]==1;ix[pairs[0,one]]=pairs[1,one]
    return ix,count

def prepared_tree(geoms):
    geoms=np.asarray(geoms,dtype=object);shapely.prepare(geoms);return shapely.STRtree(geoms)

def class_membership(x,classes):
    x=np.asarray(x,dtype=float);valid=np.isfinite(x)
    return pa.array(np.isin(x,classes),mask=~valid),valid

def disclosure_bounds(x,small_class):
    x=np.asarray(x,dtype=float);valid=np.isfinite(x)&(x>=0)
    return np.where(valid,np.where(x==small_class,1,x),np.nan),np.where(valid,x,np.nan)

def weighted_summary(x,w,seed=0,draws=999):
    x=np.asarray(x,dtype=float);w=np.asarray(w,dtype=float);valid=np.isfinite(x)&np.isfinite(w)&(w>0)
    x=x[valid];w=w[valid];n=len(x)
    out=dict(n_valid=n,weight_sum=float(w.sum()),effective_n=None,weighted_mean=None,unweighted_mean=None,
             weighted_sd=None,bootstrap_lower=None,bootstrap_upper=None)
    if not n:return out
    sw=w.sum();neff=sw**2/np.square(w).sum();mean=float(np.dot(x,w)/sw)
    out.update(effective_n=float(neff),weighted_mean=mean,unweighted_mean=float(x.mean()))
    if n>1:
        out['weighted_sd']=float(np.sqrt(np.dot(w,np.square(x-mean))/(sw-np.square(w).sum()/sw)))
        # Ordinary respondent bootstrap, carrying each respondent's fixed survey weight.
        rng=np.random.default_rng(seed);means=[]
        for start in range(0,draws,100):
            ids=rng.integers(0,n,size=(min(100,draws-start),n));ww=w[ids]
            means.extend((np.sum(x[ids]*ww,axis=1)/ww.sum(axis=1)).tolist())
        out['bootstrap_lower'],out['bootstrap_upper']=[float(v) for v in np.quantile(means,[.025,.975])]
    return out

class Raster:
    def __init__(self,path,scale=1.,resident=False,assumed_crs=None):
        self.path=Path(path);self.ds=rasterio.open(path);self.scale=scale
        self.crs=pyproj.CRS.from_user_input(self.ds.crs or assumed_crs).to_2d()
        self.transformer=pyproj.Transformer.from_crs(2056,self.crs,always_xy=True)
        self.inverse=~self.ds.transform;self.data=None;self.mask=None
        if resident:
            self.data=self.ds.read(1,out_dtype='float32')
            # Large continuous rasters already carry nodata; do not allocate full extra masks.
            if self.ds.width*self.ds.height<100_000_000:self.mask=self.ds.read_masks(1)
    def sample(self,e,n):
        x,y=self.transformer.transform(e,n);cc,rr=self.inverse*(np.asarray(x),np.asarray(y));col=np.floor(cc).astype(np.int64);row=np.floor(rr).astype(np.int64)
        inside=(col>=0)&(row>=0)&(col<self.ds.width)&(row<self.ds.height)
        v=np.full(len(col),np.nan,dtype=np.float64);valid=np.zeros(len(col),bool);ids=np.flatnonzero(inside)
        if self.data is not None:
            v[ids]=self.data[row[ids],col[ids]];valid[ids]=True if self.mask is None else self.mask[row[ids],col[ids]]!=0
        else:
            # Read each touched block once, not one raster read per observation.
            bh,bw=self.ds.block_shapes[0];nc=math.ceil(self.ds.width/bw);keys=(row[ids]//bh)*nc+col[ids]//bw
            order=np.argsort(keys);skeys=keys[order];cuts=np.r_[0,np.flatnonzero(np.diff(skeys))+1,len(order)]
            for a,b in zip(cuts[:-1],cuts[1:]):
                subset=ids[order[a:b]];br=row[subset[0]]//bh;bc=col[subset[0]]//bw
                win=Window(bc*bw,br*bh,min(bw,self.ds.width-bc*bw),min(bh,self.ds.height-br*bh))
                arr=self.ds.read(1,window=win,masked=True);rv=row[subset]-br*bh;cv=col[subset]-bc*bw
                v[subset]=arr.data[rv,cv];valid[subset]=~np.ma.getmaskarray(arr)[rv,cv]
        valid &=np.isfinite(v)&(np.abs(v)<1e30)
        nodata=self.ds.nodata
        if nodata is not None and np.isfinite(nodata):valid &= v!=nodata
        v[~valid]=np.nan
        return v*self.scale,valid,inside
    def summarize(self,polygon,agriculture=None):
        # Project the actual analysis polygon; pixel-centre inclusion has explicit native support.
        from shapely.ops import transform
        geom=transform(self.transformer.transform,polygon);left,bottom,right,top=geom.bounds
        raw=rasterio.windows.from_bounds(left,bottom,right,top,self.ds.transform)
        c0=max(0,int(np.floor(raw.col_off)));r0=max(0,int(np.floor(raw.row_off)))
        c1=min(self.ds.width,int(np.ceil(raw.col_off+raw.width)));r1=min(self.ds.height,int(np.ceil(raw.row_off+raw.height)))
        if c1<=c0 or r1<=r0:return dict(mean=None,sd=None,valid_pixels=0,domain_pixels=0,valid_fraction=None)
        win=Window(c0,r0,c1-c0,r1-r0);arr=self.ds.read(1,window=win,masked=True);v=arr.data.astype(float)*self.scale
        inside=geometry_mask([shapely.geometry.mapping(geom)],out_shape=arr.shape,transform=self.ds.window_transform(win),invert=True)
        domain=inside.copy()
        if agriculture is not None:
            rows,cols=np.nonzero(inside);xx,yy=rasterio.transform.xy(self.ds.transform,rows+r0,cols+c0)
            back=pyproj.Transformer.from_crs(self.crs,2056,always_xy=True);ee,nn=back.transform(xx,yy)
            ok=agriculture(np.asarray(ee),np.asarray(nn));domain[rows,cols]=ok
        valid=domain&~np.ma.getmaskarray(arr)&np.isfinite(v)&(np.abs(v)<1e30)
        values=v[valid];den=int(domain.sum())
        return dict(mean=float(values.mean()) if len(values) else None,sd=float(values.std()) if len(values) else None,
                    valid_pixels=int(valid.sum()),domain_pixels=den,analysis_pixels=int(inside.sum()),valid_fraction=float(valid.sum()/den) if den else None,
                    p05=float(np.quantile(values,.05)) if len(values) else None,p95=float(np.quantile(values,.95)) if len(values) else None)
    def close(self):self.ds.close();self.data=None;self.mask=None

def building_metrics(geoms,records,polygon,cutoffs=()):
    geoms=np.asarray(geoms,dtype=object);valid=shapely.is_valid(geoms)&~shapely.is_empty(geoms)
    selected=valid&shapely.intersects(geoms,polygon);g=geoms[selected];d=records.loc[selected].reset_index(drop=True)
    area=shapely.area(g);clip=shapely.intersection(g,polygon);weights=shapely.area(clip)
    positive=weights>0;g=g[positive];area=area[positive];weights=weights[positive];clip=clip[positive];d=d.loc[positive].reset_index(drop=True)
    total=float(weights.sum());union=float(shapely.area(shapely.union_all(clip))) if len(clip) else 0.;den=polygon.area
    out=dict(footprint_record_count=len(g),footprint_record_count_per_ha=len(g)/(den/10000),building_footprint_fraction=union/den,
             footprint_area_median_m2=float(np.median(area)) if len(area) else None,
             footprint_area_iqr_m2=float(np.diff(np.quantile(area,[.25,.75]))[0]) if len(area) else None,
             footprint_record_clipped_area_m2=total,footprint_union_area_m2=union,overlapping_record_area_m2=total-union,invalid_footprint_records=int((~valid).sum()))
    counts=d.contained_existing_gwr_count.to_numpy() if len(d) else np.array([])
    periods=d.GBAUP.to_numpy(dtype=float) if len(d) else np.array([])
    known=(counts==1)&np.isin(periods,list(range(8011,8024)))
    groups={'unmatched':counts==0,'ambiguous':counts>1,'unknown_period':(counts==1)&~known}
    groups.update({str(code):known&(periods==code) for code in range(8011,8024)})
    for label,mask in groups.items():out['period_record_area_share_'+label]=float(weights[mask].sum()/total) if total else None
    shares=np.array([out['period_record_area_share_'+str(c)] or 0 for c in range(8011,8024)]);s=shares.sum()
    out['known_period_mix_entropy']=float(-np.sum((shares[shares>0]/s)*np.log(shares[shares>0]/s))) if s else None
    for cutoff in cutoffs:
        low=d.period_lower.to_numpy(dtype=float);high=d.period_upper.to_numpy(dtype=float)
        definite=known&np.isfinite(high)&(high<cutoff)
        possible=~known|~np.isfinite(low)|(low<cutoff)
        out[f'built_before_{cutoff}_record_area_share_lower']=float(weights[definite].sum()/total) if total else None
        out[f'built_before_{cutoff}_record_area_share_upper']=float(weights[possible].sum()/total) if total else None
    return out

def profile_metrics(profiles,coordinates,query_index,radius,exclusion_distance,weights=None,axis_scale=None):
    """Exact small/bounded query: no all-pairs matrix; metric configuration is explicit."""
    x=np.asarray(profiles,dtype=float);xy=np.asarray(coordinates,dtype=float)
    if x.ndim!=2 or len(x)!=len(xy) or not np.isfinite(x).all():raise ValueError('Finite aligned profiles required')
    if weights is None:raise ValueError('Capture/reference weights must be explicit')
    w=np.asarray(weights,dtype=float)
    if np.any(~np.isfinite(w)) or np.any(w<0):raise ValueError('Invalid weights')
    if axis_scale is None:raise ValueError('Axis distance scales must be explicit')
    scale=np.asarray(axis_scale,dtype=float)
    if np.any(~np.isfinite(scale)) or np.any(scale<=0):raise ValueError('Invalid scales')
    geo=cKDTree(xy);i=int(query_index);ids=geo.query_ball_point(xy[i],radius);ids=np.asarray(ids,dtype=int);good=w[ids]>0;ids=ids[good]
    out=dict(local_support=len(ids),local_weight=float(w[ids].sum()),local_dispersion=None,distant_analogue_index=None,distant_analogue_distance=None)
    if len(ids):
        scaled=x[ids]/scale;mean=np.average(scaled,axis=0,weights=w[ids]);out['local_dispersion']=float(np.average(np.sum((scaled-mean)**2,axis=1),weights=w[ids]))
    best=float('inf');bestid=None
    for start in range(0,len(x),50000):
        end=min(start+50000,len(x));ok=(np.linalg.norm(xy[start:end]-xy[i],axis=1)>=exclusion_distance)&(w[start:end]>0)
        ok[np.arange(start,end)==i]=False
        if not ok.any():continue
        ids=np.flatnonzero(ok)+start;dist=np.linalg.norm((x[ids]-x[i])/scale,axis=1);j=int(np.argmin(dist))
        if dist[j]<best:best=float(dist[j]);bestid=int(ids[j])
    out.update(distant_analogue_index=bestid,distant_analogue_distance=best if bestid is not None else None)
    return out
