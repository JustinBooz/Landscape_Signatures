#!/usr/bin/env python3
"""Explicit-location/radius environmental queries. No default candidate frame or radius."""
import argparse, concurrent.futures as cf, hashlib, json, math, os, re, sqlite3, threading, time, functools
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from scipy.spatial import cKDTree
import environment_measurements_20261007 as em
from environment_measurements_20261007 import ROOT,PRIOR,OUT
import complete_environment_metadata_20261007 as storage

TLM=ROOT/'geodata/SWISSTLM3D_2026_LV95_LN02.gpkg'
POP_COLUMNS=['BBTOT','BBMTOT','BBWTOT','HPTOT']+[f'BB{i}' for i in range(41,47)]+[f'BB{i}' for i in range(51,57)]+[f'BB{s}{i:02d}' for s in ['M','W'] for i in range(1,20)]+[f'HP{i:02d}' for i in range(1,7)]

class GeoPackage:
    def __init__(self,path):self.path=Path(path);self.local=threading.local()
    def connection(self):
        if not hasattr(self.local,'db'):self.local.db=sqlite3.connect('file:'+str(self.path)+'?mode=ro',uri=True)
        return self.local.db
    def query(self,table,polygon,columns=('objektart',)):
        db=self.connection();allowed={r[0] for r in db.execute('select table_name from gpkg_geometry_columns')}
        assert table in allowed
        fields={r[1] for r in db.execute('pragma table_info('+table+')')};assert set(columns).issubset(fields)
        x0,y0,x1,y1=polygon.bounds
        sql='select f.id,f.geom'+''.join(',f.'+c for c in columns)+' from '+table+' f join rtree_'+table+'_geom r on f.id=r.id where r.minx<=? and r.maxx>=? and r.miny<=? and r.maxy>=?'
        rows=db.execute(sql,(x1,x0,y1,y0)).fetchall()
        d=pd.DataFrame([[r[0],*r[2:]] for r in rows],columns=['id',*columns]);g=shapely.from_wkb([em.gpkg_wkb(r[1]) for r in rows])
        if len(g):
            hit=shapely.intersects(g,polygon);g=g[hit];d=d.loc[hit].reset_index(drop=True)
        return g,d

class StatisticalPoints:
    def __init__(self,name,columns,cell_centres=False):
        files=sorted((PRIOR/'sources'/name).glob('part-*.parquet'));names=pq.ParquetFile(files[0]).schema_arrow.names
        self.ec='E_KOORD' if 'E_KOORD' in names else 'E_COORD';self.nc='N_KOORD' if 'N_KOORD' in names else 'N_COORD'
        columns=list(dict.fromkeys([self.ec,self.nc]+columns));self.df=pa.concat_tables([pq.read_table(p,columns=columns) for p in files]).to_pandas()
        xy=self.df[[self.ec,self.nc]].to_numpy();self.xy=xy+(50 if cell_centres else 0);self.tree=cKDTree(self.xy)
        self.cell_centres=cell_centres
    def query(self,e,n,radius):
        ids=self.tree.query_ball_point([e,n],radius+(100/np.sqrt(2) if self.cell_centres else 0));d=self.df.iloc[ids].copy()
        return d
    def allocated(self,e,n,radius,polygon):
        d=self.query(e,n,radius);ee=d[self.ec].to_numpy();nn=d[self.nc].to_numpy()
        cells=shapely.box(ee,nn,ee+100,nn+100);area=shapely.area(shapely.intersection(cells,polygon));hit=area>0
        return d.loc[hit].reset_index(drop=True),area[hit]/10000

def interval_total(values,fractions,small_class):
    lo,hi=em.disclosure_bounds(values,small_class);valid=np.isfinite(lo)&np.isfinite(hi)
    # Boundary allocation bounds do not assume uniform within-cell population.
    whole=fractions>=1-1e-10
    return dict(observed_uniform_cell_estimate=float(np.sum(np.asarray(values)[valid]*fractions[valid])),
       disclosure_uniform_cell_lower=float(np.sum(lo[valid]*fractions[valid])),disclosure_uniform_cell_upper=float(np.sum(hi[valid]*fractions[valid])),
       location_and_disclosure_lower=float(lo[valid&whole].sum()),location_and_disclosure_upper=float(hi[valid].sum()),
       reported_cells=int(valid.sum()),fully_contained_reported_cells=int((valid&whole).sum()))

def composition_bounds(numerator,denominator):
    dl=denominator['disclosure_uniform_cell_lower'];du=denominator['disclosure_uniform_cell_upper']
    nl=numerator['disclosure_uniform_cell_lower'];nu=numerator['disclosure_uniform_cell_upper']
    if du<=0:return dict(lower=None,upper=None)
    return dict(lower=float(np.clip(nl/du,0,1)),upper=float(np.clip(nu/dl,0,1)) if dl>0 else 1.)

def weighted_interval_extreme(values,lower_weights,upper_weights,minimize):
    values=np.asarray(values,dtype=float);low=np.asarray(lower_weights,dtype=float);high=np.asarray(upper_weights,dtype=float)
    ok=np.isfinite(values)&np.isfinite(low)&(low>=0)&(high>=low)&(high>0);values=values[ok];low=low[ok];high=high[ok]
    if not len(values):return None
    a=float(values.min());b=float(values.max())
    for _ in range(60):
        middle=(a+b)/2;coefficient=values-middle
        use_high=(coefficient<0) if minimize else (coefficient>0)
        if np.any(use_high&np.isinf(high)):objective=-np.inf if minimize else np.inf
        else:objective=float(np.sum(np.where(use_high,high,low)*coefficient))
        if minimize:
            if objective<=0:b=middle
            else:a=middle
        else:
            if objective>=0:a=middle
            else:b=middle
    return (a+b)/2

def education_summary(d,fractions):
    count_intervals={1:(10,19),2:(20,29),3:(30,49),4:(50,119),5:(120,np.inf)}
    lo=np.array([count_intervals.get(int(x),(np.nan,np.nan))[0] if np.isfinite(x) else np.nan for x in d.BBTOT25_64_C])*fractions
    hi=np.array([count_intervals.get(int(x),(np.nan,np.nan))[1] if np.isfinite(x) else np.nan for x in d.BBTOT25_64_C])*fractions
    out=dict(reported_cells=len(d),support='Reported hectares with at least 10 residents aged 25–64; suppressed/unlocated population not represented',weight_basis='Classed population intervals times intersected hectare fraction; uniform allocation within cells')
    for col in ['COMPULSORY_C','SECONDARYII_C','TERTIARY_C']:
        v=d[col].to_numpy();valid=np.isin(v,[1,2,3,4,5]);low=np.where(valid,(v-1)/5,np.nan);high=np.where(valid,v/5,np.nan)
        out[col+'_share_lower']=weighted_interval_extreme(low,lo,hi,True);out[col+'_share_upper']=weighted_interval_extreme(high,lo,hi,False)
    imputation=d.IMPUTATION.to_numpy()/100;out['imputation_fraction_lower']=weighted_interval_extreme(imputation,lo,hi,True);out['imputation_fraction_upper']=weighted_interval_extreme(imputation,lo,hi,False)
    return out

def endpoint_branches(geoms,levels,polygon):
    incidence={};seen=set();unknown=0
    for g,level in zip(geoms,levels):
        if level in [None,'k_W']:unknown+=1;continue
        key=(shapely.to_wkb(g),str(level))
        if key in seen:continue
        seen.add(key);coords=shapely.get_coordinates(g)
        for p in [coords[0],coords[-1]]:
            key=(float(p[0]),float(p[1]),str(level));incidence[key]=incidence.get(key,0)+1
    points=[shapely.Point(x,y) for (x,y,level),degree in incidence.items() if degree>=3]
    return sum(bool(shapely.covers(polygon,p)) for p in points),unknown

class Neighborhoods:
    def __init__(self,dem_paths=()):
        self.gpkg=GeoPackage(TLM)
        cols=['footprint_id','contained_existing_gwr_count','GBAUP','period_lower','period_upper']
        self.foot=pa.concat_tables([pq.read_table(p,columns=cols) for p in sorted((PRIOR/'sources/footprint_features').glob('part-*.parquet'))]).to_pandas().set_index('footprint_id')
        self.land=StatisticalPoints('arealstatistik',['AS_4','AS_17','AS_72','LC_27','FJ'])
        self.pop=StatisticalPoints('statpop',POP_COLUMNS,True)
        self.jobs=StatisticalPoints('statent',['B08T','B08EMPT','B08EMPTS1','B08EMPTS2','B08EMPTS3','B08VZAT'],True)
        self.education=StatisticalPoints('education',['BBTOT25_64_C','COMPULSORY_C','SECONDARYII_C','TERTIARY_C','IMPUTATION'],True)
        self.popnoloc=StatisticalPoints('statpop_noloc',['BBTOT'],True);self.jobsnoloc=StatisticalPoints('statent_noloc',['B08T'],True)
        self.raster_local=threading.local();self.dem_paths=list(map(str,dem_paths))
        # A dense 100 m lattice lookup for fast, dated agricultural-domain sampling.
        d=self.land.df;self.land_keys=(d[self.land.ec].to_numpy(dtype=np.int64)*10000000+d[self.land.nc].to_numpy(dtype=np.int64))
        order=np.argsort(self.land_keys);self.land_keys=self.land_keys[order];self.land_classes=d.AS_4.to_numpy()[order];self.land_ag=self.land_classes==2
    def agriculture(self,e,n):
        keys=(np.rint(e/100).astype(np.int64)*100)*10000000+np.rint(n/100).astype(np.int64)*100
        ix=np.searchsorted(self.land_keys,keys);ok=ix<len(self.land_keys);valid=np.flatnonzero(ok);ok[valid]&=self.land_keys[ix[valid]]==keys[valid]
        result=np.zeros(len(e),bool);result[ok]=self.land_ag[ix[ok]];return result
    def rasters(self):
        if not hasattr(self.raster_local,'data'):
            r=ROOT/'geodata/external/labes_rasters'
            self.raster_local.data={'ndvi_2020':em.Raster(r/'labes_ind_neu14_ndvi_2020_lv95.tif',1e-4),
                'lwi_2016_2019_given_current_agriculture':em.Raster(r/'labes_ind_neu12_lwi_2019_lv95.tif')}
        return self.raster_local.data
    def measure(self,location,radius,cutoffs=()):
        storage.guard();e=float(location['easting']);n=float(location['northing']);polygon=shapely.Point(e,n).buffer(radius,quad_segs=64);den=polygon.area
        out=dict(location_id=str(location['location_id']),easting=e,northing=n,radius_m=radius,analysis_polygon_area_m2=den,
            nominal_circle_area_m2=math.pi*radius**2,circle_quad_segs=64,dem_status='not_supplied' if not self.dem_paths else 'supplied',
            mapped_geometry_scope='2026 TLM records; zeros mean no mapped eligible geometry, not independently certified environmental absence')
        geoms,rows=self.gpkg.query('tlm_bauten_gebaeude_footprint',polygon,())
        out.update(em.building_metrics(geoms,self.foot.loc[rows.id.to_numpy()].reset_index(),polygon,cutoffs))
        g,d=self.gpkg.query('tlm_bb_bodenbedeckung',polygon);valid=shapely.is_valid(g);g=g[valid];d=d.loc[valid].reset_index(drop=True)
        classareas={}
        for kind in sorted(d.objektart.unique()):classareas[kind]=float(shapely.area(shapely.union_all(shapely.intersection(g[d.objektart.eq(kind)],polygon))))
        out['tlm_cover_area_m2_by_source_class']=classareas
        for name,kinds in [('forest',['Wald','Wald offen','Gebueschwald']),('water',['Stehende Gewaesser','Fliessgewaesser'])]:
            selected=d.objektart.isin(kinds).to_numpy();union=shapely.union_all(shapely.intersection(g[selected],polygon));out[name+'_cover_fraction']=float(union.area/den)
        # Boundary of original water polygons, then clip; do not count the analysis-circle cut edge as shoreline.
        water=shapely.union_all(g[d.objektart.isin(['Stehende Gewaesser','Fliessgewaesser']).to_numpy()]);out['mapped_water_boundary_m_per_ha']=float(shapely.intersection(shapely.boundary(water),polygon).length/(den/10000)) if not water.is_empty else 0.
        for layer,prefix in [('tlm_strassen_strasse','road'),('tlm_oev_eisenbahn','rail')]:
            g,d=self.gpkg.query(layer,polygon,['objektart','stufe','kunstbaute']);valid=shapely.is_valid(g);g=g[valid];d=d.loc[valid].reset_index(drop=True)
            lengths={}
            for key,ids in d.groupby(['objektart','stufe','kunstbaute'],dropna=False).groups.items():
                lengths[' | '.join(map(str,key))]=float(shapely.length(shapely.union_all(shapely.intersection(g[list(ids)],polygon))))
            out[prefix+'_length_m_by_class_level_structure']=lengths
            out[prefix+'_length_m_per_ha_by_class_level_structure']={k:v/(den/10000) for k,v in lengths.items()}
            if prefix=='road':
                count,unknown=endpoint_branches(g,d.stufe.tolist(),polygon);out['road_endpoint_branchpoint_count']=count;out['road_endpoint_branchpoints_per_ha']=count/(den/10000);out['road_records_unknown_level']=unknown
                paths=d.objektart.str.contains('Weg|Spur|Klettersteig',regex=True).to_numpy();out['mapped_path_length_m_per_ha']=float(shapely.union_all(shapely.intersection(g[paths],polygon)).length/(den/10000))
        d=self.land.query(e,n,radius);out['landuse_valid_statistical_points']=len(d)
        out['landuse_observation_year_min']=int(d.FJ.min()) if len(d) else None;out['landuse_observation_year_max']=int(d.FJ.max()) if len(d) else None
        shares=d.AS_4.value_counts(normalize=True).to_dict();out['landuse_AS4_shares']={str(int(k)):float(v) for k,v in shares.items()};out['landuse_AS72_counts']={str(int(k)):int(v) for k,v in d.AS_72.value_counts().items()}
        frequencies=d.AS_72.value_counts(normalize=True).to_numpy();out['landuse_mix_entropy']=float(-np.sum(frequencies*np.log(frequencies))) if len(d) else None
        # Count the geometric lattice support, including absent/unclassified source points.
        ee=np.arange(math.ceil((e-radius)/100)*100,math.floor((e+radius)/100)*100+1,100);nn=np.arange(math.ceil((n-radius)/100)*100,math.floor((n+radius)/100)*100+1,100)
        expected=int(((ee[:,None]-e)**2+(nn[None,:]-n)**2<=radius**2).sum());out['landuse_geometric_lattice_points']=expected;out['landuse_point_support_fraction']=len(d)/expected if expected else None
        for name,source,columns,small in [('population',self.pop,POP_COLUMNS,3),('activity',self.jobs,['B08T','B08EMPT','B08EMPTS1','B08EMPTS2','B08EMPTS3'],4)]:
            selected,fractions=source.allocated(e,n,radius,polygon)
            for col in columns:
                m=interval_total(selected[col].to_numpy(),fractions,small);out[name+'_'+col]=m
            numerator=out[name+'_'+('BBTOT' if name=='population' else 'B08EMPT')];out[name+'_reported_uniform_cell_density_per_ha']=numerator['observed_uniform_cell_estimate']/(den/10000)
            for col in columns:
                if name=='population' and col.startswith('HP') and col!='HPTOT':
                    out[name+'_'+col+'_uniform_cell_share_bounds']=composition_bounds(out[name+'_'+col],out['population_HPTOT'])
                elif (name=='population' and col.startswith('BB') and col!='BBTOT') or (name=='activity' and col.startswith('B08EMPTS')):
                    out[name+'_'+col+'_uniform_cell_share_bounds']=composition_bounds(out[name+'_'+col],numerator)
            out[name+'_reporting_coverage_status']='observed source cells only; absent cells not certified zero'
        for name,source in [('population',self.popnoloc),('activity',self.jobsnoloc)]:
            d,f=source.allocated(e,n,radius,polygon);out[name+'_unlocated_collection_records_in_neighborhood']=len(d)
        d,f=self.education.allocated(e,n,radius,polygon);out['education_2023']=education_summary(d,f)
        for name,raster in self.rasters().items():out[name]=raster.summarize(polygon,self.agriculture if name.startswith('lwi_') else None)
        out['terrain']=terrain_summary(polygon,self.dem_paths) if self.dem_paths else None
        # Measured toponym records are a documentation count, not absence/presence of sense of place.
        out['mapped_toponym_record_counts']={}
        for layer in ['tlm_namen_flurname','tlm_namen_name_pkt','tlm_namen_siedlungsname_zentrum']:
            g,d=self.gpkg.query(layer,polygon,());out['mapped_toponym_record_counts'][layer]=len(d)
        return out

@functools.lru_cache(maxsize=4096)
def dem_bounds(path):
    with em.rasterio.open(path) as ds:
        if not em.pyproj.CRS(ds.crs).to_2d().equals(em.pyproj.CRS(2056)):
            raise ValueError('DEM tiles must be EPSG:2056 for area accounting')
        return tuple(ds.bounds)

def terrain_summary(polygon,paths):
    """Area-supported DEM relief and finite-difference slope on supplied tiles; nodata stays missing."""
    vals=[];slopes=[];domain=0;valid_count=0;covered=[];valid_area=0.;pixel_sizes=set()
    from shapely.ops import transform
    for path in paths:
        extent=shapely.box(*dem_bounds(str(path)))
        if not shapely.intersects(polygon,extent):continue
        with em.rasterio.open(path) as ds:
            tr=em.pyproj.Transformer.from_crs(2056,em.pyproj.CRS(ds.crs).to_2d(),always_xy=True);g=transform(tr.transform,polygon)
            if not shapely.intersects(g,shapely.box(*ds.bounds)):continue
            win=em.rasterio.windows.from_bounds(*g.bounds,ds.transform).round_offsets().round_lengths();win=win.intersection(em.rasterio.windows.Window(0,0,ds.width,ds.height))
            data=ds.read(1,window=win,masked=True).astype(float);mask=em.geometry_mask([shapely.geometry.mapping(g)],out_shape=data.shape,transform=ds.window_transform(win),invert=True)
            arr=data.filled(np.nan);valid=mask&np.isfinite(arr);vals.extend(arr[valid].tolist());domain+=int(mask.sum());valid_count+=int(valid.sum())
            pixel_area=abs(ds.transform.a*ds.transform.e);pixel_sizes.add(pixel_area);valid_area+=int(valid.sum())*pixel_area;covered.append(shapely.intersection(polygon,extent))
            if min(arr.shape)>=3:
                dy,dx=np.gradient(arr,abs(ds.transform.e),abs(ds.transform.a));slope=np.degrees(np.arctan(np.hypot(dx,dy)));ok=valid&np.isfinite(slope);slopes.extend(slope[ok].tolist())
    if len(pixel_sizes)>1:raise ValueError('Equal pixel areas required for unweighted terrain summaries')
    coverage=shapely.union_all(covered).area
    if sum(g.area for g in covered)-coverage>1e-4:raise ValueError('Overlapping DEM tiles would duplicate observations')
    return dict(valid_pixels=valid_count,domain_pixels=domain,valid_fraction_within_supplied_tiles=valid_count/domain if domain else None,
        tile_coverage_fraction=coverage/polygon.area,valid_area_fraction_pixel_centre_estimate=min(1.,valid_area/polygon.area),slope_valid_pixels=len(slopes),
        elevation_relief_p95_p05_m=float(np.diff(np.quantile(vals,[.05,.95]))[0]) if vals else None,
        slope_mean_deg=float(np.mean(slopes)) if slopes else None,slope_sd_deg=float(np.std(slopes)) if slopes else None,
        scope='Supplied nonoverlapping DEM tiles; finite differences, no gap filling')

def acquire_dem_tiles(locations,radius,manifest,cache):
    """Fetch only manifest-listed 2 m tiles intersecting query bounding boxes, retaining source dates."""
    import requests
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);tiles={}
    for line in Path(manifest).read_text().splitlines():
        match=re.search(r'swissalti3d_(\d{4})_(\d{4})-(\d{4})_2_2056_5728.tif$',line)
        if match:
            year,e,n=map(int,match.groups());key=(e,n)
            if key not in tiles or year>tiles[key][0]:tiles[key]=(year,line.strip())
    wanted=set()
    for row in locations.itertuples():
        for e in range(math.floor((row.easting-radius)/1000),math.floor((row.easting+radius)/1000)+1):
            for n in range(math.floor((row.northing-radius)/1000),math.floor((row.northing+radius)/1000)+1):wanted.add((e,n))
    records=[]
    def fetch(key):
        if key not in tiles:return dict(tile=list(key),status='absent_from_manifest')
        year,url=tiles[key];assert url.startswith('https://data.geo.admin.ch/ch.swisstopo.swissalti3d/')
        p=cache/url.rsplit('/',1)[-1]
        if not p.exists():
            storage.guard()
            with requests.get(url,stream=True,timeout=60) as response:
                if response.status_code!=200:return dict(tile=list(key),url=url,status='http_'+str(response.status_code))
                tmp=p.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    for block in response.iter_content(1024*1024):f.write(block)
                with em.rasterio.open(tmp) as ds:assert ds.count==1 and ds.crs is not None
                tmp.replace(p)
        return dict(tile=list(key),year=year,url=url,status='available',file=storage.identity(p))
    with cf.ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(fetch,sorted(wanted)))
    storage.dump(cache/'acquisition.json',dict(manifest=storage.identity(manifest),tiles=records))
    return [r['file']['path'] for r in records if r['status']=='available']

def encode_record(d):return {k:json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in d.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--locations',type=Path,required=True);p.add_argument('--radii',type=float,nargs='+',required=True);p.add_argument('--age-cutoffs',type=int,nargs='*',default=[]);p.add_argument('--out',type=Path,required=True);p.add_argument('--dem',nargs='*',default=[]);p.add_argument('--dem-manifest',type=Path);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if not all(np.isfinite(r) and r>0 for r in a.radii):raise ValueError('Positive finite radii required')
    a.out.mkdir(parents=True,exist_ok=True);locations=pq.read_table(a.locations).to_pandas();required=['location_id','easting','northing'];assert set(required).issubset(locations)
    assert not locations.location_id.duplicated().any();assert np.isfinite(locations[['easting','northing']].to_numpy()).all()
    if a.dem_manifest:a.dem+=acquire_dem_tiles(locations,max(a.radii),a.dem_manifest,a.out/'dem_cache')
    cfg=dict(locations=storage.identity(a.locations),radii=a.radii,age_cutoffs=a.age_cutoffs,dem=[storage.identity(p) for p in a.dem],code={str(q):hashlib.sha256(q.read_bytes()).hexdigest() for q in [Path(__file__),Path(em.__file__)]},
      source_receipts=[storage.identity(PRIOR/x/'DONE.json') for x in ['capture_context','sources/footprint_features','sources/arealstatistik','sources/statpop','sources/statent','sources/statpop_noloc','sources/statent_noloc','sources/education']],geometry=storage.identity(TLM),
      rasters=[storage.identity(ROOT/'geodata/external/labes_rasters'/x) for x in ['labes_ind_neu14_ndvi_2020_lv95.tif','labes_ind_neu12_lwi_2019_lv95.tif']])
    path=a.out/'INPUTS.json'
    if path.exists():assert json.loads(path.read_text())==cfg
    else:storage.dump(path,cfg)
    engine=Neighborhoods(a.dem);tasks=[(loc,float(r)) for loc in locations[required].to_dict('records') for r in a.radii]
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        # Bounded groups; no executor-wide eager prefetch.
        for start in range(0,len(tasks),max(1,a.workers*2)):
            pending=[]
            for i in range(start,min(start+a.workers*2,len(tasks))):
                target=a.out/f'part-{i:06d}.parquet'
                if target.exists():continue
                loc,r=tasks[i];pending.append((target,ex.submit(engine.measure,loc,r,a.age_cutoffs)))
            for target,future in pending:
                t=pa.Table.from_pylist([encode_record(future.result())]);temp=target.with_suffix('.tmp');pq.write_table(t,temp,compression='zstd');temp.replace(target)
            print(json.dumps(dict(completed=min(start+a.workers*2,len(tasks)),total=len(tasks))),flush=True)
    files=sorted(a.out.glob('part-*.parquet'));assert len(files)==len(tasks)
    storage.dump(a.out/'DONE.json',dict(rows=len(tasks),outputs=[storage.identity(f) for f in files],scope='Measurements at caller-supplied locations/radii; no selection or ranking'))
if __name__=='__main__':main()
