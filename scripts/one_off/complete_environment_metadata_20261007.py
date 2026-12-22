#!/usr/bin/env python3
"""CPU completion stages; sources remain immutable. Registered contract in v2/."""
import argparse, gc, hashlib, json, os, resource, shutil, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyreadstat
import yaml
import environment_measurements_20261007 as em
from environment_measurements_20261007 import ROOT,PRIOR,OUT
import shapely
import pyogrio

GIB=1024**3
pa.set_cpu_count(4);pa.set_io_thread_count(4)
CODE_FILES=[Path(__file__),Path(em.__file__)]

def identity(path):
    path=Path(path)
    if path.is_dir():return [identity(p) for p in sorted(path.iterdir()) if p.is_file()]
    st=path.stat();return dict(path=str(path.resolve()),bytes=st.st_size,mtime_ns=st.st_mtime_ns)
def dump(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n');temp.replace(path)
def guard():
    while True:
        if shutil.disk_usage(OUT).free<20*GIB:raise RuntimeError('20 GiB output disk reserve reached')
        mem={k:int(v.split()[0]) for k,v in (s.split(':',1) for s in Path('/proc/meminfo').read_text().splitlines())}
        if mem['MemAvailable']*1024>=32*GIB:return
        print('Waiting for 32 GiB available system RAM',flush=True);time.sleep(10)
def begin(stage,paths):
    inputs=dict(sources=[identity(p) for p in paths],code={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in CODE_FILES})
    directory=OUT/stage;directory.mkdir(parents=True,exist_ok=True);bind=directory/'INPUTS.json'
    if bind.exists():assert json.loads(bind.read_text())==inputs,('Changed inputs or implementation; use new generation',stage)
    else:dump(bind,inputs)
    done=directory/'DONE.json'
    if done.exists():
        d=json.loads(done.read_text());assert all(identity(x['path'])==x for x in d['outputs']);return False
    return True
def write(stage,index,t):
    guard();p=OUT/stage/f'part-{index:05d}.parquet';tmp=p.with_suffix('.tmp');pq.write_table(t,tmp,compression='zstd');tmp.replace(p)
def finish(stage,metrics):
    files=sorted((OUT/stage).glob('part-*.parquet'));d=dict(rows=sum(pq.ParquetFile(p).metadata.num_rows for p in files),outputs=[identity(p) for p in files],
       metrics=metrics,completed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/GIB)
    dump(OUT/stage/'DONE.json',d);print(json.dumps(dict(stage=stage,rows=d['rows'],peak_rss_gib=d['peak_rss_gib'])),flush=True)
def prior_parts():return sorted((PRIOR/'capture_context').glob('part-*.parquet'))
def nullable(x,ok):return pa.array(x,mask=~ok)

def stable_municipality_keys(january,october):
    jan=january.to_numpy(zero_copy_only=False);october=october.to_numpy(zero_copy_only=False)
    return jan,np.isfinite(jan)&np.isfinite(october)&(jan==october)

def items_from_survey(df,spec):
    for s in spec['indicators']:
        if s['category']!='perception':continue
        src=s['source'];prefix=s['column_name']
        if 'element_map' in src:
            for col,slug in src['element_map'].items():
                v=pd.to_numeric(df[col],errors='coerce')
                if src.get('binarize_rule')=='likert_ge4':
                    valid=v.between(1,5);yield prefix+'__'+slug+'__mean',v.where(valid)
                    yield prefix+'__'+slug+'__share_ge4',(v>=4).astype(float).where(valid)
                else:yield prefix+'__'+slug+'__share_yes',v.where(v.isin([0,1]))
        else:
            cols=src.get('value_columns') or [src['value_column']]
            v=df[cols].apply(pd.to_numeric,errors='coerce');lo,hi=s.get('value_range') or (None,None)
            if lo is not None:v=v.where(v>=lo)
            if hi is not None:v=v.where(v<=hi)
            yield prefix,v.mean(axis=1)

def survey_groups(df):
    names={'Jura':1,'Mittelland':2,'Alpennordflanke':3,'Westliche Zentralalpen':4,'Östliche Zentralalpen':5,'Alpensüdflanke':6}
    assert set(df.BIOGREG_R6.dropna().unique()).issubset(names)
    groups=[('national',0,np.arange(len(df)))]
    for field,support in [('Gemnr','municipality_2020'),('BIOGREG_R6','biogeoregion')]:
        for key,ids in df.groupby(field).groups.items():
            groups.append((support,names[key] if field=='BIOGREG_R6' else int(key),np.asarray(list(ids),dtype=int)))
    return groups

def survey():
    stage='survey';p=next((ROOT/'geodata/LABES').rglob('LABES_Rep_2020.sav'));specfile=ROOT/'config/labes_indicators.yaml'
    if not begin(stage,[p,specfile]):return
    df,meta=pyreadstat.read_sav(p);assert meta.column_names_to_labels['gewicht1']=='Gewicht repr. Stichprobe (national)'
    assert df.gewicht1.notna().all() and (df.gewicht1>0).all()
    spec=yaml.safe_load(specfile.read_text());records=[]
    groups=survey_groups(df)
    for item,v in items_from_survey(df,spec):
        for support,key,ids in groups:
            seed=int.from_bytes(hashlib.sha256(f'{item}|{support}|{key}'.encode()).digest()[:8],'little')
            stats=em.weighted_summary(v.iloc[ids],df.gewicht1.iloc[ids],seed=seed)
            records.append(dict(item=item,support=support,context_id=key,n_respondents=len(ids),n_missing=len(ids)-stats['n_valid'],
                weighting_basis='gewicht1; national representative-sample calibration weight',fallback_used=False,survey_year=2020,
                interval_basis='999 respondent bootstrap draws; conditional on observed respondents, not design-based',**stats))
    write(stage,0,pa.Table.from_pylist(records))
    dump(OUT/stage/'weight_metadata.json',{c:meta.column_names_to_labels[c] for c in meta.column_names if 'gewicht' in c.lower()})
    finish(stage,dict(weight='gewicht1',respondents=len(df),bootstrap_draws=999,bootstrap_scope='Respondent sampling variability only; no claim of municipal representativeness',
       no_automatic_fallback=True,original_sav=identity(p)))

def rasters():
    stage='capture_rasters';r=ROOT/'geodata/external/labes_rasters';p8=ROOT/'geodata/LABES/labes_8_bauen_ausserhalb_bauzone_neue_berechnung/LABES_8_GIS/LABES_8_Bauen_ausserhalb_Bauzone_neue_Berechnung_grids/edr12_5_20i'
    spec={
      'ndvi_2020':(r/'labes_ind_neu14_ndvi_2020_lv95.tif',1e-4),
      'lwi_2016_2019_raw':(r/'labes_ind_neu12_lwi_2019_lv95.tif',1.),
      'night_radiance_2020':(r/'labes_ind14_licht_2020_lv03_500m.tif',1.),
      'remoteness_minutes_2020':(r/'labes_ind_neu2_abgeschiedenheit_2020_lv95.tif',1.),
      'installation_class_2020':(r/'labes_ind32_anlagefrei_2020_lv95_classed.tif',1.),
      'distance_to_nearest_building_2020_rounded_m':(p8,1.)}
    if not begin(stage,[PRIOR/'capture_context/DONE.json']+[v[0] for v in spec.values()]):return
    loaded={}
    for key,(path,scale) in spec.items():guard();loaded[key]=em.Raster(path,scale,resident=True,assumed_crs=2056)
    totals={k:0 for k in spec};n=0
    for i,f in enumerate(prior_parts()):
        guard();t=pq.read_table(f,columns=['capture_id','capture_e','capture_n','arealstatistik__AS_4','arealstatistik__AS_72','arealstatistik__LC_27','landuse_observation_year'])
        n+=len(t)
        if (OUT/stage/f'part-{i:05d}.parquet').exists():continue
        e=t['capture_e'].to_numpy();north=t['capture_n'].to_numpy();out={c:t[c] for c in ['capture_id','capture_e','capture_n','landuse_observation_year']}
        as4=t['arealstatistik__AS_4'].to_numpy();as72=t['arealstatistik__AS_72'].to_numpy();lc=t['arealstatistik__LC_27'].to_numpy()
        for name,x,classes in [('settlement_statistical_point',as4,[1]),('agriculture_statistical_point',as4,[2]),('sealed_cover_statistical_point',lc,[11,12,13]),('alpine_fallow_statistical_point',as72,[64,65,69,70,72])]:
            out[name],ok=em.class_membership(x,classes);out[name+'_domain_valid']=ok
        for name,raster in loaded.items():
            v,valid,inside=raster.sample(e,north)
            if name=='installation_class_2020':valid &=np.isin(v,[1,2,3,4])
            if name=='ndvi_2020':valid &= (v>=-1)&(v<=1)
            if name=='distance_to_nearest_building_2020_rounded_m':valid &= (v>=0)&(v<=5000)
            out[name]=nullable(v,valid);out[name+'_source_valid']=valid;out[name+'_inside_raster_extent']=inside;totals[name]+=int(valid.sum())
            if name=='lwi_2016_2019_raw':
                domain=np.isfinite(as4)&(as4==2);out['lwi_given_current_agriculture']=nullable(v,valid&domain);out['lwi_agricultural_domain_valid']=np.isfinite(as4);out['lwi_conditional_valid']=valid&domain
        write(stage,i,pa.table(out))
        if i%20==0:print(json.dumps(dict(stage=stage,rows=n)),flush=True)
    for obj in loaded.values():obj.close()
    del loaded;gc.collect()
    finish(stage,dict(capture_rows=n,valid_counts_this_run=totals,mask_rule='Internal raster masks AND explicit nodata/finiteness/ranges',
      landuse='AS4/AS72/LC27 from dated statistical points; not empirical classes from the misnamed NOLC raster',
      lwi='2016–2019 intensity conditioned on latest dated AS4=2 agriculture; mask and intensity periods differ',
      distance='Rounded, maximum source search 5000m; zoning exclusion applied in capture_context_repairs',
      sampling_precision='Source arrays held as float32; sampled outputs float64. Not a claim of increased source precision.'))

def vector(path,layer=None,columns=None):
    kw={'layer':layer} if layer else {}
    if columns is not None:kw['columns']=columns
    d=pyogrio.read_dataframe(path,**kw);assert d.crs is not None
    if not em.pyproj.CRS(d.crs).to_2d().equals(em.pyproj.CRS(2056)):d=d.to_crs(2056)
    return d

def capture_context_repairs():
    stage='capture_context_repairs'
    ag=ROOT/'geodata/LABES/labes_2a_nutzungsvielfalt_in_der_lw_flaeche/LABES_2a_GIS/LABES_2a_Nutzungsvielfalt_in_der_LW_Flaeche_shapes/karte_anzahl_nutzungen_2018.shp'
    zone=ROOT/'geodata/LABES/labes_31a_gewaesserabschnitte_frei_begehbar/LABES_31a_GIS/LABES_31a_Gewaesserabschnitte_frei_begehbar_shapes/bauzone_2017_und_2007.shp'
    frag=ROOT/'geodata/LABES/labes_9_zerschneidung/LABES_9_GIS/LABES_9_Zerschneidung_2020.gdb'
    bjan=OUT/'sources/boundaries_2020-01.gpkg';boct=OUT/'sources/boundaries_2020-10.gpkg'
    paths=[PRIOR/'capture_context/DONE.json',OUT/'capture_rasters/DONE.json',OUT/'survey/DONE.json',frag,bjan,boct]
    paths.extend(p.with_suffix(ext) for p in [ag,zone] for ext in ['.shp','.shx','.dbf','.prj'])
    if not begin(stage,paths):return
    datasets={}
    for key,path in [('municipality_2020_jan',bjan),('municipality_2020_oct',boct)]:
        d=vector(path,'tlm_hoheitsgebiet',['bfs_nummer','icc','objektart']);d=d[d.icc.eq('CH')&d.objektart.eq('Gemeindegebiet')].reset_index(drop=True);datasets[key]=d
    d=vector(ag,columns=['bfs_nummer','icc','SUM_KULT_6','SUM_KULT_3']);datasets['agricultural_2018']=d[d.icc.eq('CH')].reset_index(drop=True)
    d=vector(zone,columns=['FID_ch_are']);datasets['building_zone_2017']=d[d.FID_ch_are>=0].reset_index(drop=True)
    datasets['fragment_2020']=vector(frag,'LABES_2020_Zerschneidung_9a',['Barriere','Shape_Area'])
    invalid={};trees={}
    for key,d in datasets.items():
        valid=shapely.is_valid(d.geometry)&~shapely.is_empty(d.geometry);invalid[key]=int((~valid).sum())
        datasets[key]=d.loc[valid].reset_index(drop=True);trees[key]=em.prepared_tree(datasets[key].geometry.to_numpy())
    surveytable=pq.read_table(OUT/'survey/part-00000.parquet').to_pandas();municipal=surveytable[surveytable.support.eq('municipality_2020')]
    respondent_counts=municipal.groupby('context_id').n_respondents.first().to_dict()
    # Values stay normalized by item/support in survey; captures carry exact context key and support.
    n=0;status_counts={}
    for i,f in enumerate(prior_parts()):
        guard();t=pq.read_table(f,columns=['capture_id','capture_e','capture_n']);n+=len(t)
        if (OUT/stage/f'part-{i:05d}.parquet').exists():continue
        pts=shapely.points(t['capture_e'].to_numpy(),t['capture_n'].to_numpy());out={c:t[c] for c in t.column_names};matches={}
        for key,tree in trees.items():
            ix,count=em.membership(tree,pts);matches[key]=(ix,count);out[key+'_polygon_match_count']=count;d=datasets[key]
            if key.startswith('municipality_') or key=='agricultural_2018':out[key+'_bfs']=pa.array([int(d.bfs_nummer.iloc[j]) if j>=0 else None for j in ix],type=pa.int32())
            if key=='agricultural_2018':out['agricultural_use_categories_67_scheme_2018']=pa.array([int(d.SUM_KULT_6.iloc[j]) if j>=0 else None for j in ix],type=pa.int16())
            if key=='fragment_2020':
                typ=np.array([str(d.Barriere.iloc[j]) if j>=0 else 'ambiguous' if ct>1 else 'unmatched' for j,ct in zip(ix,count)])
                out['fragment_membership_status']=typ;out['containing_nonbarrier_fragment_area_km2']=pa.array([float(d.Shape_Area.iloc[j])/1e6 if j>=0 and typ[k]=='NO' else None for k,j in enumerate(ix)])
                for value,ct in zip(*np.unique(typ,return_counts=True)):status_counts[value]=status_counts.get(value,0)+int(ct)
        jan,stable=stable_municipality_keys(out['municipality_2020_jan_bfs'],out['municipality_2020_oct_bfs'])
        out['municipality_2020_stable_between_snapshots']=stable;out['survey_context_bfs_2020']=nullable(jan,stable)
        out['survey_context_respondents']=pa.array([int(respondent_counts.get(int(x),0)) if good else None for x,good in zip(jan,stable)],type=pa.int32())
        out['survey_fallback_used']=np.zeros(len(t),bool)
        inzone=matches['building_zone_2017'][1]>0;out['inside_2017_building_zone']=inzone
        raster=pq.read_table(OUT/'capture_rasters'/f'part-{i:05d}.parquet',columns=['capture_id','distance_to_nearest_building_2020_rounded_m','distance_to_nearest_building_2020_rounded_m_source_valid','distance_to_nearest_building_2020_rounded_m_inside_raster_extent'])
        assert np.array_equal(t['capture_id'].to_numpy(),raster['capture_id'].to_numpy())
        dist=raster['distance_to_nearest_building_2020_rounded_m'].to_numpy();valid=raster['distance_to_nearest_building_2020_rounded_m_source_valid'].to_numpy()
        domain=np.isfinite(jan)&~inzone;out['outside_zone_nearest_building_distance_m']=nullable(dist,valid&domain)
        out['outside_zone_distance_status']=np.where(inzone,'excluded_zone_interior',np.where(~np.isfinite(jan),'national_coverage_unconfirmed',np.where(valid,'valid_rounded_distance','source_missing_or_over_5000m')))
        write(stage,i,pa.table(out))
        if i%20==0:print(json.dumps(dict(stage=stage,rows=n)),flush=True)
    finish(stage,dict(capture_rows=n,source_invalid_polygons_excluded=invalid,fragment_status_counts_this_run=status_counts,
      survey_join='Both 2020 snapshots must identify the same municipality; otherwise temporal ambiguity retained. No regional fallback.',
      zoning='Only FID_ch_are >=0 records from union of 2017 and 2007; 2017 membership',
      distance='Outside-zone observation point to nearest building; missing values cannot uniquely identify >5000 m censoring',
      agricultural_support='Original 2018 source polygons; counts refer to farm tax-municipality accounting'))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(OUT/'RUN.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','survey','rasters','context'],default='all');args=parser.parse_args()
    dump(OUT/'RUN.json',dict(started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),pid=os.getpid(),stage=args.stage,gpu_visible=os.environ.get('CUDA_VISIBLE_DEVICES')))
    guard()
    if args.stage in ['all','survey']:survey()
    if args.stage in ['all','rasters']:rasters()
    if args.stage in ['all','context']:capture_context_repairs()
    dump(OUT/'STATUS.json',{p.parent.name:json.loads(p.read_text()) for p in OUT.glob('*/DONE.json')})
if __name__=='__main__':
    try:main()
    except Exception as exc:
        dump(OUT/'FAILED.json',dict(error=repr(exc),traceback=traceback.format_exc()));raise
