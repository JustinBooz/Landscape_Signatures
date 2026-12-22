#!/usr/bin/env python3
"""CPU-only, bounded, resumable environmental preparation. Contract: v2/environment_metadata_cpu_20261007.md."""
from __future__ import annotations
import argparse, concurrent.futures as cf, contextlib, csv, hashlib, io, json, os, re
import resource, shutil, sqlite3, struct, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
PROXY=Path('/media/jubooz/DISK_2/proxy_data')
DEFAULT_OUT=Path('/media/jubooz/DISK_2/human_study_metadata_cpu_20261007/v1')
PREP=ROOT/'graph_pipeline/outputs_v2_vitl_multilevel_axes_20261002'
AUDIT=ROOT/'outputs/human_study_20261001/environmental_metadata_inventory_20261007'
GIB=1024**3
VERSION='environment_metadata_cpu_v1'
OUT=DEFAULT_OUT
RESERVE_GIB=32
DISK_RESERVE_GIB=20
BATCH=50000
WORKERS=8
pa.set_cpu_count(4);pa.set_io_thread_count(4)

def identity(p):
    p=Path(p);s=p.stat();return dict(path=str(p.resolve()),bytes=s.st_size,mtime_ns=s.st_mtime_ns)
def atomic_json(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n');q.replace(p)
def guard():
    # Admission is additionally enforced by the shared gate and systemd cgroup.
    while True:
        mem={k:int(v.split()[0]) for k,v in (s.split(':',1) for s in Path('/proc/meminfo').read_text().splitlines())}
        free=shutil.disk_usage(OUT).free/GIB
        if free<DISK_RESERVE_GIB:raise RuntimeError(f'Output disk reserve reached: {free:.2f} GiB < {DISK_RESERVE_GIB}')
        if mem['MemAvailable']*1024/GIB>=RESERVE_GIB:return
        print(json.dumps(dict(event='waiting_for_memory',available_gib=mem['MemAvailable']*1024/GIB,reserve_gib=RESERVE_GIB)),flush=True)
        time.sleep(10)
def write_part(directory,index,table):
    guard();directory.mkdir(parents=True,exist_ok=True);path=directory/f'part-{index:05d}.parquet'
    tmp=path.with_suffix('.parquet.tmp');pq.write_table(table,tmp,compression='zstd',row_group_size=min(len(table),50000));tmp.replace(path)
    return path
def parts(name):return sorted((OUT/name).glob('part-*.parquet'))
def finish(name,inputs,rows,metrics=None):
    fs=parts(name);actual=sum(pq.ParquetFile(p).metadata.num_rows for p in fs)
    assert actual==rows,(name,actual,rows)
    r=dict(version=VERSION,stage=name,inputs=inputs,rows=rows,parts=len(fs),outputs=[identity(p) for p in fs],
           metrics=metrics or {},peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/GIB,
           code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),completed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    atomic_json(OUT/name/'DONE.json',r);print(json.dumps(dict(event='complete',stage=name,rows=rows,parts=len(fs))),flush=True)
    return r
def done(name,inputs):
    p=OUT/name/'DONE.json'
    if not p.exists():return False
    r=json.loads(p.read_text());assert r['version']==VERSION and r['inputs']==inputs,('Stale inputs; use new output generation',name)
    assert r['code_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),('Changed implementation; use new output generation',name)
    assert all(identity(x['path'])==x for x in r['outputs']),('Changed output',name)
    return True
def bind_stage(name,inputs):
    p=OUT/name/'INPUTS.json';r=dict(version=VERSION,inputs=inputs,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if p.exists():assert json.loads(p.read_text())==r,('Changed source during partial run',name)
    else:atomic_json(p,r)
def numeric(df,name):return pd.to_numeric(df[name],errors='coerce').to_numpy(dtype=np.float64,na_value=np.nan)
def statpop_bounds(x):
    x=np.asarray(x,dtype=float);valid=np.isfinite(x)&(x>=0)&(x==np.floor(x))
    return np.where(valid,np.where(x==3,1,x),np.nan),np.where(valid,x,np.nan)
def ratio_bounds(num,den):
    nl,nu=statpop_bounds(num);dl,du=statpop_bounds(den);ok=(dl>0)&np.isfinite(nl)&(nl<=du)
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.where(ok,np.clip(nl/du,0,1),np.nan),np.where(ok,np.clip(nu/dl,0,1),np.nan)
def valid_response(v,rule):
    if rule=='yes_1':return v.where(v.isin([0,1]))
    assert rule in ['likert_ge3','likert_ge4'],rule
    ok=v.between(1,5);threshold=3 if rule=='likert_ge3' else 4
    return (v>=threshold).astype(float).where(ok)
def source_input(path,member=None):return dict(file=identity(path),member=member)

SOURCE_SPECS={
 'statpop':('statpop_hectare/statpop_geodaten_latest.zip','STATPOP2024.csv'),
 'statpop_noloc':('statpop_hectare/statpop_geodaten_latest.zip','STATPOP2024_NOLOC.csv'),
 'statent':('statent_hectare/statent_geodaten_latest.zip','STATENT_2023.csv'),
 'statent_noloc':('statent_hectare/statent_geodaten_latest.zip','STATENT_NOLOC_2023.csv'),
 'accessibility':('bfs_erreichbarkeit/erreichbarkeit_2056.csv',None),
 'education':('bfs_bildungsstand_hectare/bildungsstand_2023_ha_2056.csv',None),
 'arealstatistik':(str(ROOT/'geodata/external/arealstatistik/arealstatistik_2056.csv.zip'),'arealstatistik_2056.csv'),
}
def prepare_source(name):
    rel,member=SOURCE_SPECS[name];path=Path(rel) if Path(rel).is_absolute() else PROXY/rel
    inputs=source_input(path,member);stage='sources/'+name
    if done(stage,inputs):return
    bind_stage(stage,inputs);n=0
    with contextlib.ExitStack() as stack:
        if member:
            z=stack.enter_context(zipfile.ZipFile(path));f=stack.enter_context(z.open(member))
        else:f=stack.enter_context(path.open('rb'))
        for i,df in enumerate(pd.read_csv(f,sep=';',chunksize=BATCH,dtype='float64')):
            guard();n+=len(df)
            if (OUT/stage/f'part-{i:05d}.parquet').exists():continue
            if name=='statpop':
                lo,hi=statpop_bounds(df.BBTOT);df['resident_count_lower']=lo;df['resident_count_upper']=hi
                for col in ['BB41','BB42','BB43','BB44','BB45','BB46','BB51','BB52','BB53','BB54','BB55','BB56']:
                    lo,hi=ratio_bounds(df[col],df.BBTOT);df[col+'_share_lower']=lo;df[col+'_share_upper']=hi
            write_part(OUT/stage,i,pa.Table.from_pandas(df,preserve_index=False))
    finish(stage,inputs,n,dict(disclosure='STATPOP: published 3 represents 1–3; bounds retained. STATENT/education raw classed counts preserved.',units='Native source cells/years; not neighborhood estimates'))

def period_mapping(z):
    df=pd.read_csv(z.open('kodes_codes_codici.csv'),sep='\t',dtype=str)
    # Preserve source codebook and derive only explicit German intervals.
    rows=[]
    for row in df.itertuples(index=False,name=None):
        if 'GBAUP' not in row:continue
        code=int(row[0]);text=row[2];yrs=[int(y) for y in re.findall(r'\b\d{4}\b',text)]
        if 'vor' in text.lower():lo,hi=None,yrs[0]-1
        elif 'nach' in text.lower():lo,hi=yrs[0]+1,None
        elif len(yrs)==2:lo,hi=yrs
        else:raise ValueError(('Unknown construction period',row))
        rows.append(dict(code=code,label=text,lower=lo,upper=hi))
    assert len(rows)>=13
    return rows
def prepare_gwr():
    path=PROXY/'gwr_regbl_bulk/gwr_regbl_ch.zip';member='gebaeude_batiment_edificio.csv';stage='sources/gwr'
    inputs=source_input(path,member)
    if done(stage,inputs):return
    bind_stage(stage,inputs);n=0;export_dates=set();missing_coordinates=0
    with zipfile.ZipFile(path) as z:
        mapping=period_mapping(z);atomic_json(OUT/stage/'period_codebook.json',mapping)
        lower={r['code']:r['lower'] for r in mapping};upper={r['code']:r['upper'] for r in mapping}
        cols=['EGID','GKODE','GKODN','GSTAT','GBAUJ','GBAUP','GAREA','GASTW','GANZWHG','GKAT','GKLAS','GEXPDAT']
        with z.open(member) as f:
            for i,df in enumerate(pd.read_csv(f,sep='\t',usecols=cols,dtype=str,chunksize=BATCH)):
                guard();n+=len(df);export_dates.update(df.GEXPDAT.dropna().unique())
                for c in cols:
                    if c!='GEXPDAT':df[c]=pd.to_numeric(df[c],errors='coerce')
                df['coordinate_valid']=np.isfinite(df.GKODE)&np.isfinite(df.GKODN)&(df.GKODE>0)&(df.GKODN>0)
                missing_coordinates+=int((df.GSTAT.eq(1004)&~df.coordinate_valid).sum())
                if (OUT/stage/f'part-{i:05d}.parquet').exists():continue
                df['EGID']=df.EGID.astype('Int64')
                year=df.GBAUJ;exportyear=pd.to_numeric(df.GEXPDAT.str[:4],errors='coerce')
                df['is_existing']=df.GSTAT.eq(1004);df['year_valid']=year.notna()&(year>0)&(year<=exportyear)
                df['period_lower']=df.GBAUP.map(lower);df['period_upper']=df.GBAUP.map(upper)
                df['period_known']=df.GBAUP.isin(lower)
                df['year_period_conflict']=df.year_valid&df.period_known&((df.period_lower.notna()&(year<df.period_lower))|(df.period_upper.notna()&(year>df.period_upper)))
                df['ground_area_valid']=df.GAREA.notna()&(df.GAREA>0)
                write_part(OUT/stage,i,pa.Table.from_pandas(df,preserve_index=False))
    finish(stage,inputs,n,dict(export_dates=sorted(export_dates),existing_records_without_valid_coordinates=missing_coordinates,period_intervals='Source intervals preserved; no midpoint years'))

def read_source(name,columns=None,filter_fn=None):
    ts=[]
    for p in parts('sources/'+name):
        t=pq.read_table(p,columns=columns)
        if filter_fn:t=filter_fn(t)
        ts.append(t)
    return pa.concat_tables(ts,promote_options='permissive').combine_chunks()
def read_vector(path):
    # pyogrio otherwise picks an incompatible system PROJ location on this host.
    import pyproj
    os.environ['PROJ_DATA']=pyproj.datadir.get_data_dir()
    import pyogrio
    return pyogrio.read_dataframe(path,read_geometry=False)

def source_contexts():
    import xml.etree.ElementTree as ET
    import yaml
    stage='sources/labes_context';spec=yaml.safe_load((ROOT/'config/labes_indicators.yaml').read_text())
    social=[x for x in spec['indicators'] if x['category']=='perception']
    survey=ROOT/social[0]['source']['path']
    ag=ROOT/'geodata/LABES/labes_2a_nutzungsvielfalt_in_der_lw_flaeche/LABES_2a_GIS/LABES_2a_Nutzungsvielfalt_in_der_LW_Flaeche_shapes/karte_anzahl_nutzungen_2018.shp'
    inputs=dict(survey=identity(survey),agriculture=identity(ag.with_suffix('.dbf')),agriculture_lineage=identity(str(ag)+'.xml'),spec=identity(ROOT/'config/labes_indicators.yaml'))
    if done(stage,inputs):return
    bind_stage(stage,inputs)
    lineage='\n'.join(x.text or '' for x in ET.parse(str(ag)+'.xml').iter('Process'))
    assert 'SUM_KULT_67YN' in lineage and 'SUM_KULT_35YN' in lineage
    agdf=read_vector(ag);assert ((agdf.SUM_KULT_6+agdf.SUM_KULT_3)==agdf.FREQUENCY).all()
    agout=agdf[['bfs_nummer','icc','SUM_KULT_6','SUM_KULT_3','FREQUENCY']].copy()
    agout.columns=['municipality_bfs_2018','country_code','agricultural_use_categories_67_scheme','other_use_categories_35_scheme','all_recorded_use_categories']
    # Source geometry remains the authoritative 2018 support; do not map by a 2025 ID without a crosswalk.
    pq.write_table(pa.Table.from_pandas(agout,preserve_index=False),OUT/stage/'agricultural_use_counts_2018.parquet',compression='zstd')
    atomic_json(OUT/stage/'agricultural_use_definition.json',dict(source=str(ag),field='SUM_KULT_6',source_full_field='SUM_KULT_67YN',lineage=lineage,
        evidence='Official LABES 2a protocol specifies 67 crop categories; XML binds SUM_KULT_6 to SUM_KULT_67YN. Both class-scheme counts sum to FREQUENCY for every source feature.',
        no_current_boundary_transfer=True))
    df=pd.read_csv(survey,sep=';',dtype=str);gem=pd.to_numeric(df['Gemnr'],errors='coerce');records=[]
    for s in social:
        src=s['source'];items=[]
        if 'element_map' in src:
            for col,slug in src['element_map'].items():
                v=pd.to_numeric(df[col].str.replace(',','.',regex=False),errors='coerce')
                if src.get('binarize_rule') in ['likert_ge3','likert_ge4']:
                    items.append((s['column_name']+'__'+slug+'__mean',v.where(v.between(1,5)),'unweighted item mean'))
                v=valid_response(v,src.get('binarize_rule','yes_1'))
                suffix='__share_ge4' if src.get('binarize_rule')=='likert_ge4' else '__share_ge3' if src.get('binarize_rule')=='likert_ge3' else '__share_yes'
                items.append((s['column_name']+'__'+slug+suffix,v,'valid-response proportion; threshold explicit in item name'))
        else:
            cols=src.get('value_columns') or [src['value_column']]
            v=pd.DataFrame({c:pd.to_numeric(df[c].str.replace(',','.',regex=False),errors='coerce') for c in cols})
            lo,hi=s.get('value_range',[None,None])
            if lo is not None:v=v.where(v>=lo)
            if hi is not None:v=v.where(v<=hi)
            items.append((s['column_name'],v.mean(axis=1),'unweighted mean'))
        for item,v,kind in items:
            data=pd.DataFrame(dict(municipality_bfs=gem,value=v)).dropna(subset=['municipality_bfs'])
            g=data.groupby('municipality_bfs').value.agg(['size','count','mean','std'])
            for bfs,row in g.iterrows():
                records.append(dict(item=item,municipality_bfs=int(bfs),n_respondents=int(row['size']),n_valid=int(row['count']),
                  n_missing=int(row['size']-row['count']),value=float(row['mean']) if pd.notna(row['mean']) else None,
                  respondent_sd=float(row['std']) if pd.notna(row['std']) else None,
                  aggregation=kind,weighting_basis='unweighted descriptive; weight selection unresolved',fallback_used=False,
                  survey_year=2020,uncertainty_status='design-based interval not yet estimated'))
    write_part(OUT/stage,0,pa.Table.from_pylist(records))
    finish(stage,inputs,len(records),dict(agricultural_field='SUM_KULT_6; not DURCHSCHNI or FREQUENCY',
       survey_weights_held=[c for c in df if 'gewicht' in c.lower()],survey_scope='Municipality estimates only; no automatic fallback or individual records exported',
       auxiliary_outputs=[identity(OUT/stage/'agricultural_use_counts_2018.parquet'),identity(OUT/stage/'agricultural_use_definition.json')]))

def gpkg_wkb(blob):
    if blob is None:return None
    assert blob[:2]==b'GP','Invalid GeoPackage geometry header'
    envelope=(blob[3]>>1)&7
    return blob[8+{0:0,1:32,2:48,3:48,4:64}[envelope]:]
def unique_polygon_matches(tree,points,values):
    pairs=tree.query(points,predicate='covered_by');n=len(points)
    count=np.bincount(pairs[0],minlength=n);result=np.full(n,-1,dtype=np.int64)
    one=count[pairs[0]]==1;result[pairs[0,one]]=pairs[1,one]
    return result,count

def load_gwr():
    cols=['EGID','GKODE','GKODN','GBAUJ','GBAUP','GAREA','GASTW','GANZWHG','GKAT','GKLAS','year_valid','period_lower','period_upper','period_known','year_period_conflict']
    # Filter before concatenation; explicitly restrict this derivative to existing buildings.
    ts=[]
    for p in parts('sources/gwr'):
        t=pq.read_table(p,columns=cols+['is_existing','coordinate_valid']);t=t.filter(pc.fill_null(pc.and_(t['is_existing'],t['coordinate_valid']),False));ts.append(t.select(cols))
    return pa.concat_tables(ts,promote_options='permissive').combine_chunks()
def native_footprints():
    import shapely
    stage='sources/footprint_features';path=ROOT/'geodata/SWISSTLM3D_2026_LV95_LN02.gpkg'
    inputs=dict(geometry=identity(path),registry=json.loads((OUT/'sources/gwr/DONE.json').read_text())['inputs'],match='existing registry points covered by each footprint; ambiguous stays unknown')
    if done(stage,inputs):return
    bind_stage(stage,inputs);gwr=load_gwr()
    xy=np.column_stack([gwr['GKODE'].to_numpy(),gwr['GKODN'].to_numpy()]);assert np.isfinite(xy).all()
    tree=shapely.STRtree(shapely.points(xy));egids=gwr['EGID'].to_numpy()
    c=sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True)
    cursor=c.execute('select id,geom,uuid from tlm_bauten_gebaeude_footprint order by id')
    n=0;i=0
    def transform(rows):
        ids=[r[0] for r in rows];geoms=shapely.from_wkb([gpkg_wkb(r[1]) for r in rows]);valid=shapely.is_valid(geoms)&~shapely.is_empty(geoms)
        area=shapely.area(geoms);bounds=shapely.bounds(geoms);cent=shapely.centroid(geoms)
        query_geoms=geoms.copy();query_geoms[~valid]=None
        pairs=tree.query(query_geoms,predicate='covers');counts=np.bincount(pairs[0],minlength=len(rows));idx=np.full(len(rows),-1,dtype=np.int64)
        one=(counts[pairs[0]]==1)&valid[pairs[0]];idx[pairs[0,one]]=pairs[1,one]
        out=dict(footprint_id=ids,uuid=[r[2] for r in rows],geometry_valid=valid,footprint_area_m2=np.where(valid,area,np.nan),
          centroid_e=shapely.get_x(cent),centroid_n=shapely.get_y(cent),xmin=bounds[:,0],ymin=bounds[:,1],xmax=bounds[:,2],ymax=bounds[:,3],
          contained_existing_gwr_count=counts,egid_unique_match=pa.array(np.where(idx>=0,egids[np.maximum(idx,0)],0),mask=idx<0,type=pa.int64()))
        for col in ['GBAUP','GBAUJ','period_lower','period_upper','year_valid','year_period_conflict']:
            vals=gwr[col].take(pa.array(idx,mask=idx<0,type=pa.int64()));out[col]=vals
        return pa.table(out)
    # Bounded submission: at most four geometry batches, not executor.map's unbounded prefetch.
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        pending=[]
        while True:
            guard();rows=cursor.fetchmany(10000)
            if not rows:break
            n+=len(rows)
            if (OUT/stage/f'part-{i:05d}.parquet').exists():i+=1;continue
            pending.append((i,ex.submit(transform,rows)));i+=1
            if len(pending)>=4:
                k,f=pending.pop(0);write_part(OUT/stage,k,f.result())
            if i%50==0:print(json.dumps(dict(stage=stage,scanned_rows=n)),flush=True)
        for k,f in pending:write_part(OUT/stage,k,f.result())
    c.close();finish(stage,inputs,n,dict(area='Native polygon area; no neighborhood radius selected',match='exact point coverage only; no nearest-distance acceptance threshold',reverse_relationship='An EGID can cover multiple footprint records; preserve this when aggregating area'))

def corrected_images():
    stage='image_adjustments';geo=ROOT/'graph_pipeline/outputs_v2_vitl/geodata_enriched.parquet';lab=ROOT/'graph_pipeline/outputs_v2_vitl/labes/labes_enriched.parquet'
    man=ROOT/'graph_pipeline/outputs_v2_vitl/manifest.parquet';inputs={x:identity(p) for x,p in [('geodata',geo),('labes',lab),('manifest',man),('readiness',AUDIT/'column_readiness.json')]}
    if done(stage,inputs):return
    bind_stage(stage,inputs);n=0
    rename={'road_density_100m':'road_segment_intersection_count_100m','road_density_250m':'road_segment_intersection_count_250m',
      'building_density_100m':'building_footprint_intersection_count_100m','building_density_250m':'building_footprint_intersection_count_250m',
      'landcover_class':'nearest_tlm_landcover_class','in_forest':'forest_within_25m',
      'labes_ind4_verkehr_flaeche_laenge':'nearest_transport_distance_m','labes_ind2_veraenderung_lw_flaeche':'regional_agricultural_area_1000ha',
      'labes_ind9_zerschneidung':'containing_fragment_area_km2'}
    blocked={'canton','municipality_name','labes_ind2a_nutzungsvielfalt_lw','labes_ind11a_veraenderung_fliessgewaesser',
      'labes_ind11b_veraenderung_stehende_gewaesser','labes_ind_neu12_lwi_raw_2019'}
    readiness=json.loads((AUDIT/'column_readiness.json').read_text())
    # Only defined/usable values and precise aliases enter this lean derivative. Held-back columns remain in original immutable inputs.
    usable={r['column'] for r in readiness['existing_columns'] if r['status']=='usable'}
    geocols=['global_index','image_uid']+[f for f in pq.ParquetFile(geo).schema_arrow.names if f in usable or f in rename or f in ['aspect_deg','slope_deg']]
    labcols=['global_index']+[f for f in pq.ParquetFile(lab).schema_arrow.names if (f in usable or f in rename) and f not in blocked]
    g=pq.ParquetFile(geo).iter_batches(batch_size=BATCH,columns=geocols)
    l=pq.ParquetFile(lab).iter_batches(batch_size=BATCH,columns=labcols)
    m=pq.ParquetFile(man).iter_batches(batch_size=BATCH,columns=['global_index','image_uid','lv95_easting','lv95_northing'])
    from itertools import zip_longest
    for i,(gb,lb,mb) in enumerate(zip_longest(g,l,m)):
        assert all(b is not None for b in [gb,lb,mb]);guard()
        gg,ll,mm=[pa.Table.from_batches([b]) for b in [gb,lb,mb]]
        for t in [gg,ll,mm]:assert np.array_equal(t['global_index'].to_numpy(),np.arange(n,n+len(t)))
        assert pc.all(pc.equal(gg['image_uid'],mm['image_uid'])).as_py();n+=len(gg)
        if (OUT/stage/f'part-{i:05d}.parquet').exists():continue
        arrays={}
        for t in [gg,ll]:
            for field in t.column_names:
                if field not in arrays:arrays[rename.get(field,field)]=t[field]
        arrays['metadata_easting']=mm['lv95_easting'];arrays['metadata_northing']=mm['lv95_northing']
        aspect=gg['aspect_deg'].to_numpy();slope=gg['slope_deg'].to_numpy();defined=np.isfinite(aspect)&(aspect>=0)&(aspect<=360)&np.isfinite(slope)&(slope>0)
        arrays['aspect_defined']=defined;arrays['aspect_sin']=np.where(defined,np.sin(np.deg2rad(aspect)),np.nan);arrays['aspect_cos']=np.where(defined,np.cos(np.deg2rad(aspect)),np.nan)
        arrays['aspect_flat_or_missing']=~defined
        # Fragment area is retained for diagnosis; missingness semantics have not yet been repaired.
        arrays['fragment_area_semantics_pending']=np.ones(len(gg),dtype=bool)
        write_part(OUT/stage,i,pa.table(arrays))
        if i%50==0:print(json.dumps(dict(stage=stage,rows=n)),flush=True)
    finish(stage,inputs,n,dict(aliases=rename,coordinate_scope='Original image coordinates, explicitly stored. Do not copy to shifted candidates without rejoin.',
      held_back='Registry attributes, nearest-building admin names, ambiguous masks, social means/majority strings, obsolete land-use labels, constants and raw LWI',aspect_rule='defined when finite aspect/slope and slope>0; no new positive flatness threshold'))

def cell_key(e,n,mode='floor'):
    fun=np.floor if mode=='floor' else np.rint
    return (fun(np.asarray(e)/100).astype(np.int64)*100)*10000000+(fun(np.asarray(n)/100).astype(np.int64)*100)
def lookup_index(keys,sorted_keys):
    pos=np.searchsorted(sorted_keys,keys);ok=pos<len(sorted_keys)
    ids=np.flatnonzero(ok);ok[ids]=sorted_keys[pos[ids]]==keys[ids]
    return pa.array(pos,mask=~ok,type=pa.int64()),ok
class CellSource:
    def __init__(self,name,cols,year=None):
        self.name=name
        available=pq.ParquetFile(parts('sources/'+name)[0]).schema_arrow.names
        ec='E_KOORD' if 'E_KOORD' in available else 'E_COORD';nc='N_KOORD' if 'N_KOORD' in available else 'N_COORD'
        fields=list(dict.fromkeys([ec,nc]+([] if name=='statent_noloc' else cols)+(['YEAR'] if year is not None else [])))
        self.t=read_source(name,fields,lambda t:t.filter(pc.equal(t['YEAR'],year)) if year is not None else t)
        if name=='statent_noloc':
            # Several unlocated-source records can use one collection cell. The cell
            # is a reporting device, not the location of those establishments.
            d=self.t.to_pandas().groupby([ec,nc],as_index=False).size().rename(columns={'size':'collection_record_count'})
            self.t=pa.Table.from_pandas(d,preserve_index=False)
        e=self.t[ec].to_numpy();n=self.t[nc].to_numpy();self.keys=cell_key(e,n)
        order=np.argsort(self.keys);self.keys=self.keys[order];self.t=self.t.take(pa.array(order))
        assert np.all(self.keys[1:]>self.keys[:-1]),('Duplicate cell keys',name)
        self.cols=cols
    def query(self,e,n,mode='floor'):
        idx,ok=lookup_index(cell_key(e,n,mode),self.keys)
        return self.t.select(self.cols).take(idx),ok

def capture_context():
    import shapely
    from scipy.spatial import cKDTree
    stage='capture_context';capture=PREP/'captures_partition.parquet'
    boundary=PROXY/'bfs_gemeindegrenzen/Generalisierte_Gemeindegrenzen__Geodaten.zip'
    inputs=dict(captures=identity(capture),boundaries=identity(boundary),sources={n:json.loads((OUT/'sources'/n/'DONE.json').read_text())['inputs'] for n in ['statpop','statpop_noloc','statent','statent_noloc','accessibility','education','arealstatistik','gwr']})
    if done(stage,inputs):return
    bind_stage(stage,inputs)
    with zipfile.ZipFile(boundary) as z:
        member=next(n for n in z.namelist() if 'G1 20250101/Communes_G1_20250101_2056.geojson' in n);features=json.loads(z.read(member))['features']
    geoms=shapely.from_geojson([json.dumps(f['geometry']) for f in features]);tree=shapely.STRtree(geoms)
    props=[f['properties'] for f in features]
    gwr=load_gwr();gxy=np.column_stack([gwr['GKODE'].to_numpy(),gwr['GKODN'].to_numpy()]);gkdtree=cKDTree(gxy)
    popcols=['BBTOT','resident_count_lower','resident_count_upper']+[c+suffix for c in ['BB41','BB42','BB43','BB44','BB45','BB46','BB51','BB52','BB53','BB54','BB55','BB56'] for suffix in ['_share_lower','_share_upper']]
    accesscols=[c for c in pq.ParquetFile(parts('sources/accessibility')[0]).schema_arrow.names if c.startswith('D_')]
    sources=[CellSource('statpop',popcols),CellSource('statpop_noloc',['BBTOT']),
             CellSource('statent',['B08T','B08EMPT','B08VZAT','B08S1','B08S2','B08S3']),CellSource('statent_noloc',['collection_record_count']),
             CellSource('accessibility',accesscols,year=2021),
             CellSource('education',['BBTOT25_64_C','COMPULSORY_C','SECONDARYII_C','TERTIARY_C','IMPUTATION']),
             CellSource('arealstatistik',['AS_72','AS_27','AS_17','AS_4','LC_27','LC_6','LU_46','LU_10','LU_4','FJ'])]
    cols=['capture_id','group_id','capture_e','capture_n','raw_e','raw_n','coord_basis','coord_discrepancy_m','capture_supported','n_rows','n_canonical_views','n_supported_views','source_code','season','year','date_resolution','identity_basis']
    n=0;matched=0;ambiguity=0
    for i,b in enumerate(pq.ParquetFile(capture).iter_batches(batch_size=BATCH,columns=cols)):
        guard();t=pa.Table.from_batches([b]);assert np.array_equal(t['capture_id'].to_numpy(),np.arange(n,n+len(t)));n+=len(t)
        if (OUT/stage/f'part-{i:05d}.parquet').exists():continue
        e=t['capture_e'].to_numpy();nn=t['capture_n'].to_numpy();assert np.isfinite(e).all() and np.isfinite(nn).all()
        ix,count=unique_polygon_matches(tree,shapely.points(e,nn),None);matched+=int((ix>=0).sum());ambiguity+=int((count>1).sum())
        out={c:t[c] for c in t.column_names};out['municipality_polygon_match_count']=count
        for field,target,typ in [('GDENR','municipality_bfs_2025',pa.int32()),('GDENAME','municipality_name_2025',pa.string()),('KTKZ','canton_2025',pa.string())]:
            out[target]=pa.array([props[j][field] if j>=0 else None for j in ix],type=typ)
        out['boundary_vintage']=pa.array(['2025-01-01']*len(t))
        distance,index=gkdtree.query(np.column_stack([e,nn]),workers=WORKERS);out['nearest_existing_gwr_distance_m']=distance
        for field in ['EGID','GBAUP','GBAUJ','GAREA','GASTW','GANZWHG','GKAT','GKLAS','year_valid','period_lower','period_upper','period_known','year_period_conflict']:
            out['nearest_existing_gwr_'+field]=gwr[field].take(pa.array(index))
        for s in sources:
            joined,ok=s.query(e,nn,'round' if s.name=='arealstatistik' else 'floor')
            out[s.name+'_cell_matched']=ok
            for col in s.cols:out[s.name+'__'+col]=joined[col]
        as72=out['arealstatistik__AS_72'];valid=pc.is_valid(as72)
        out['forest_statistical_point_member']=pc.if_else(valid,pc.is_in(as72,pa.array([50.,51.,52.,53.,54.,55.,56.,57.])),None)
        out['summer_pasture_statistical_point_member']=pc.if_else(valid,pc.is_in(as72,pa.array([45.,46.,47.,48.,49.])),None)
        out['landuse_observation_year']=out['arealstatistik__FJ']
        out['statistical_cell_easting']=np.floor(e/100)*100;out['statistical_cell_northing']=np.floor(nn/100)*100
        out['population_context_year']=np.full(len(t),2024,dtype=np.int16);out['employment_context_year']=np.full(len(t),2023,dtype=np.int16)
        out['accessibility_context_year']=np.full(len(t),2021,dtype=np.int16)
        write_part(OUT/stage,i,pa.table(out))
        if i%20==0:print(json.dumps(dict(stage=stage,rows=n,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/GIB)),flush=True)
    finish(stage,inputs,n,dict(boundary_member=member,municipality_scope='2025 generalized G1 boundaries, ambiguous boundaries remain null',
      accessibility='2021 inhabited source hectare; no nearest-cell extrapolation',landuse='Nearest 100m lattice point, numpy rint ties-to-even, preserves existing point sampler and exposes actual observation year',
      statistical_cells='Native 100m southwest cell keys; no missing cell converted to zero; NOLOC collection flags/counts describe reporting cells, never local people/jobs',
      survey='Not transferred from 2018/2020 municipality IDs to 2025 boundaries without crosswalk',
      rasters='Historical image rasters stay in image_adjustments; no silent transfer to shifted capture coordinates',
      partial_run_match_counts=dict(unique=matched,ambiguous=ambiguity)))

def report():
    r={}
    for p in OUT.glob('**/DONE.json'):
        d=json.loads(p.read_text());r[d['stage']]={k:d[k] for k in ['rows','parts','peak_rss_gib','completed_at','metrics']}
    atomic_json(OUT/'STATUS.json',dict(version=VERSION,stages=r,all_requested_stages_complete=len(r)==12,
      pending=['Model profiles/dispersion/distant analogues await qualified release','No neighborhood radius or population weight adopted; use source primitives for later queries',
               'Raster semantic masks, current-coordinate raster resampling, design-weighted survey inference and temporal municipal crosswalks remain separate work',
               'No site selection performed']))
    print(json.dumps(dict(event='report',completed_stages=list(r))),flush=True)

def main():
    global OUT,WORKERS,RESERVE_GIB,DISK_RESERVE_GIB
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=DEFAULT_OUT);p.add_argument('--stage',choices=['all','sources','contexts','images','captures','footprints','report'],default='all')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--reserve-gib',type=float,default=32);p.add_argument('--disk-reserve-gib',type=float,default=20);a=p.parse_args()
    OUT=a.out;OUT.mkdir(parents=True,exist_ok=True);WORKERS=a.workers;RESERVE_GIB=a.reserve_gib;DISK_RESERVE_GIB=a.disk_reserve_gib
    import fcntl
    lock=(OUT/'RUN.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic_json(OUT/'RUN.json',dict(version=VERSION,pid=os.getpid(),gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES'),workers=WORKERS,
                                  memory_reserve_gib=RESERVE_GIB,disk_reserve_gib=DISK_RESERVE_GIB,started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    guard()
    if a.stage in ['all','sources']:
        with cf.ThreadPoolExecutor(max_workers=4) as ex:
            tasks=[ex.submit(prepare_source,n) for n in SOURCE_SPECS]+[ex.submit(prepare_gwr)]
            for t in tasks:t.result()
    if a.stage in ['all','contexts']:source_contexts()
    if a.stage in ['all','images']:corrected_images()
    if a.stage in ['all','captures']:capture_context()
    if a.stage in ['all','footprints']:native_footprints()
    report()

if __name__=='__main__':
    try:main()
    except Exception as exc:
        import traceback
        atomic_json(OUT/'FAILED.json',dict(error=repr(exc),traceback=traceback.format_exc(),time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
        report()
        raise
