#!/usr/bin/env python3
"""Independent current-panel coverage audit and actual-coordinate temporal context.

Never modifies the 2026-10-10 selection. Geometry/raster measurements reuse the
registered 2026-10-07 instruments, including numerical bounds and support fields.
The 84 temporal contexts are contemporary source layers shared by endpoints;
these values are NOT historical before/after environmental measurements.
"""
import argparse, gc, hashlib, json, math, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import shapely
from scipy.spatial import cKDTree
from assemble_study_population_20261007 import BASE, DEFAULT_OUT, digest, dump, binding
from national_study_neighborhoods_v2_20261007 import source, lattice_counts

ROOT = Path('/media/jubooz/DISK_4/study_panel_20261010')
NAT = ROOT / 'national'
OUT = ROOT / 'audit_20261011'
OPT = Path('/media/jubooz/EXTERNAL_3/human_study_options_20261009')
BOUND = Path('/media/jubooz/DISK_2/proxy_data/bfs_gemeindegrenzen/Generalisierte_Gemeindegrenzen__Geodaten.zip')
STATPOP = Path('/media/jubooz/DISK_2/proxy_data/statpop_hectare/statpop_geodaten_latest.zip')
R = 1024.0
FIELDS = ['built','pre1946_known','mean_footprint','land_entropy','ndvi','forest','water','roads','elevation','population']


def log(x): print(time.strftime('%H:%M:%S'), x, flush=True)

def clean(x):
    if isinstance(x, dict): return {k: clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x): return None
    return x

def boundary():
    with zipfile.ZipFile(BOUND) as z:
        key=next(x for x in z.namelist() if 'G1 20250101/Country_G1_20250101_2056.geojson' in x)
        raw=z.read(key); gj=json.loads(raw)
    return shapely.union_all([shapely.geometry.shape(f['geometry']) for f in gj['features']]), hashlib.sha256(raw).hexdigest()

def exact_border(g, xy):
    pts=shapely.points(np.asarray(xy,float)); inside=shapely.contains(g,pts)
    signed=shapely.distance(pts,g.boundary)*np.where(inside,1.,-1.)
    return inside,signed

def population_source():
    with zipfile.ZipFile(STATPOP) as z,z.open('STATPOP2024.csv') as f:
        p=pd.read_csv(f,sep=';',usecols=['E_KOORD','N_KOORD','BBTOT'])
    value=p.BBTOT.to_numpy(float); ok=np.isfinite(value)&(value>=0)
    return cKDTree(p[['E_KOORD','N_KOORD']].to_numpy(float)+50.), np.where(ok,value,0),ok

def pop_query(tree,val,xy):
    return np.array([val[i].sum() for i in tree.query_ball_point(xy,R)])/(math.pi*R*R/1e4)

def national_nearest(xy):
    ids=np.load(NAT/'capture_id.npy',mmap_mode='r');e=np.load(NAT/'e.npy',mmap_mode='r');n=np.load(NAT/'n.npy',mmap_mode='r')
    tree=cKDTree(np.c_[e,n]);d,ix=tree.query(xy);del tree
    return np.asarray(ids[ix]),d,ix

def audit():
    OUT.mkdir(exist_ok=True); p=json.loads((ROOT/'selection/proposal.json').read_text())
    ids=np.load(NAT/'capture_id.npy',mmap_mode='r');e=np.load(NAT/'e.npy',mmap_mode='r');n=np.load(NAT/'n.npy',mmap_mode='r');env=np.load(NAT/'env10.npy',mmap_mode='r')
    want=sorted({s['capture_id'] for s in p['singles']}|{a['capture_id'] for k,v in p['alternatives'].items() if k.startswith('single') for a in v})
    ix=np.flatnonzero(np.isin(ids,want));rows={int(ids[i]):int(i) for i in ix};assert len(rows)==len(want)
    md=ds.dataset(str(OPT/'metadata_r1024'),format='parquet',exclude_invalid_files=True).to_table(filter=ds.field('capture_id').isin(want),columns=['capture_id','capture_e','capture_n','landuse_point_support_fraction','ndvi_valid_area_fraction_pixel_centre_estimate','terrain_valid_area_fraction_pixel_centre_estimate']).to_pandas().set_index('capture_id')
    assert not md.index.has_duplicates
    g,bhash=boundary();inside,dist=exact_border(g,np.c_[e[ix],n[ix]])
    tree,vals,valid=population_source();pop=pop_query(tree,vals,np.c_[e[ix],n[ix]])
    old=np.load(NAT/'border.npz')['border_distance_m'];ind=np.load(NAT/'independent.npy',mmap_mode='r');disc=np.load(NAT/'coord_discrepancy.npy',mmap_mode='r')
    selected={s['capture_id'] for s in p['singles']};rec=[]
    for k,i in enumerate(ix):
        c=int(ids[i]);m=md.loc[c];rec.append(dict(capture_id=c,selected=c in selected,e=float(e[i]),n=float(n[i]),inside=bool(inside[k]),exact_G1_border_distance_m=float(dist[k]),whole_window_inside=bool(dist[k]>=R),old_raster_border_m=float(old[i]),metadata_join_offset_m=float(np.hypot(e[i]-m.capture_e,n[i]-m.capture_n)),independent_support_eligible=bool(ind[i]),coord_discrepancy_m=float(disc[i]),environment=dict(zip(FIELDS,env[i].tolist())),population_recount=float(pop[k]),population_abs_error=float(abs(pop[k]-env[i,9])),coverage={name:float(m[name]) for name in m.index if 'fraction' in name}))
    xy=np.array([(x['e'],x['n']) for x in p['pairs']]);tin,td=exact_border(g,xy);near,offset,nix=national_nearest(xy);tp=pop_query(tree,vals,xy)
    temporal=[]
    for k,pp in enumerate(p['pairs']):temporal.append(dict(**pp,actual_coordinate_whole_window_inside=bool(td[k]>=R),actual_coordinate_exact_G1_border_distance_m=float(td[k]),proxy_capture_id=int(near[k]),proxy_offset_m=float(offset[k]),proxy_population=float(env[nix[k],9]),actual_coordinate_population_recount=float(tp[k])))
    out=dict(proposal_sha256=digest(ROOT/'selection/proposal.json'),code_sha256=digest(__file__),boundary_geojson_sha256=bhash,boundary_scope='Exact distance to BFS generalized G1 boundary; generalization uncertainty remains, no 50 m raster approximation',source_files=binding([BOUND,STATPOP,NAT/'TABLE.json',OPT/'metadata_r1024/INPUTS.json']),singles_and_alternatives=rec,temporal=temporal,summary=dict(sites=len(rec),all_exact_windows_inside=bool((dist>=R).all() and (td>=R).all()),metadata_join_max_offset_m=max(r['metadata_join_offset_m'] for r in rec),population_max_abs_error=float(np.max(np.abs(pop-env[ix,9]))),environment_missing_by_field=dict(zip(FIELDS,np.isnan(env[ix]).sum(0).tolist())),independent_support_ineligible=int((~ind[ix]).sum())),finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    dump(OUT/'CURRENT_PANEL_METADATA_AUDIT.json',clean(out));log(out['summary'])

def temporal():
    from national_study_geometry_20261007 import Engine
    from national_study_terrain_20261007 import measure as terrain_measure
    from derive_study_environment_predictors_20261007 import derive
    OUT.mkdir(exist_ok=True);folder=OUT/'temporal_context';folder.mkdir(exist_ok=True)
    data=json.loads((OPT/'review/data.json').read_text())['temporal']
    rows=[dict(place_index=i,place_id=str(p.get('id',p['before']['id'])),before_id=p['before']['id'],e=float(p['e']),n=float(p['n']),municipality=p.get('municipality'),pair_ids=[q['id'] for q in p['pairs']]) for i,p in enumerate(data)]
    xy=np.array([(r['e'],r['n']) for r in rows]);g,bhash=boundary();inside,border=exact_border(g,xy)
    inputs=dict(coordinates=rows,radius_m=R,code_sha256=digest(__file__),helper_sha256={x:digest(Path(__file__).with_name(x)) for x in ['national_study_geometry_20261007.py','national_study_terrain_20261007.py','national_study_neighborhoods_v2_20261007.py','derive_study_environment_predictors_20261007.py']},source_files=binding([BOUND,STATPOP,DEFAULT_OUT/'dem_source/tiles.parquet']+sorted((BASE/'v1/sources/footprint_features').glob('part*.parquet'))+sorted((BASE/'v1/sources/arealstatistik').glob('part*.parquet'))),boundary_geojson_sha256=bhash,scope='Current mapped environment at actual before-location coordinate, shared by the pair; not a historical change measurement. Geometry and raster estimates retain original numerical uncertainty and source support.')
    if (folder/'INPUTS.json').exists() and json.loads((folder/'INPUTS.json').read_text())!=inputs:raise ValueError('Changed temporal inputs; refuse resume')
    dump(folder/'INPUTS.json',inputs)
    if (folder/'DONE.json').exists():log('Temporal context already complete');return
    # Same source points and centre-allocated 100 m footprints as the national table,
    # direct finite query instead of allocating a nationwide prefix grid for 84 points.
    d,lxy=source('arealstatistik',['AS_72','FJ']);lt=cKDTree(lxy);expected=lattice_counts(xy,R,100.)
    for i,index in enumerate(lt.query_ball_point(xy,R)):
        v=d.iloc[index];count=len(v);_,cnt=np.unique(v.AS_72,return_counts=True);prob=cnt/count if count else np.array([])
        rows[i].update(land_entropy=float(-np.sum(prob*np.log(prob))) if count else None,landuse_reported_statistical_points=count,landuse_expected_lattice_points=int(expected[i]),landuse_point_support_fraction=float(count/expected[i]),landuse_observation_year_min=int(v.FJ.min()) if count else None,landuse_observation_year_max=int(v.FJ.max()) if count else None)
    del d,lxy,lt;gc.collect();log('Land-use contexts measured')
    cols=['geometry_valid','centroid_e','centroid_n','footprint_area_m2'];d=pa.concat_tables([pq.read_table(p,columns=cols) for p in sorted((BASE/'v1/sources/footprint_features').glob('part*.parquet'))]).to_pandas();ok=d.geometry_valid&np.isfinite(d.centroid_e)&np.isfinite(d.centroid_n)&(d.footprint_area_m2>0);d=d.loc[ok];bxy=np.floor(d[['centroid_e','centroid_n']].to_numpy()/100)*100+50;bt=cKDTree(bxy);area=d.footprint_area_m2.to_numpy()
    for i,index in enumerate(bt.query_ball_point(xy,R)):rows[i].update(mean_footprint=float(area[index].mean()) if len(index) else None,building_centre_allocated_count=len(index))
    del d,bxy,bt,area;gc.collect();tree,vals,pok=population_source()
    population=pop_query(tree,vals,xy)
    for i,v in enumerate(population):rows[i]['population']=float(v)
    del tree,vals,pok;gc.collect();log('Footprint and population contexts measured')
    engines={'geometry':Engine('geometry'),'rasters':Engine('rasters')};dem={(r['easting_km'],r['northing_km']):r for r in pq.read_table(DEFAULT_OUT/'dem_source/tiles.parquet').to_pylist() if r['status']=='verified'}
    tile_size=2000;tile=np.floor(xy/tile_size).astype(int);keys=sorted(set(map(tuple,tile)));halo=math.ceil((R+40)/20)*20
    for done,(tx,ty) in enumerate(keys,1):
        q=np.flatnonzero((tile==[tx,ty]).all(1));target=folder/f'tile_{tx}_{ty}.json'
        if target.exists():
            vals=json.loads(target.read_text())['rows']
            for rr in vals:rows[rr['place_index']].update(rr)
            continue
        table=pa.table(dict(capture_id=q,capture_e=xy[q,0],capture_n=xy[q,1]));values={};reports={}
        for mode,engine in engines.items():
            result,report=engine.measure(tx,ty,table,[R],tile_size,2);values.update(result[R]);reports[mode]=report
        derived=derive(pa.table(values),R);values.update(derived)
        bounds=(tx*tile_size-halo,ty*tile_size-halo,(tx+1)*tile_size+halo,(ty+1)*tile_size+halo);tr,report=terrain_measure(xy[q],bounds,[R],dem,2);values.update(tr[R]);reports['terrain']=report
        for j,i in enumerate(q):
            r=rows[i];r.update({k:clean(v[j]) for k,v in values.items()});known=r['building_known_period_record_area_share_estimate'];pre=sum((r[f'building_period_{x}_record_area_share_estimate'] or 0) for x in (8011,8012));r.update(built=r['building_union_cover_fraction_estimate'],pre1946_known=pre/known if known and known>0 else None,ndvi=r['ndvi_mean'],forest=r['forest_cover_fraction_estimate'],water=r['water_cover_fraction_estimate'],roads=r['road_source_group_union_length_m_per_ha_estimate'],elevation=r['terrain_elevation_mean_m'],inside_switzerland=bool(inside[i]),exact_G1_border_distance_m=float(border[i]),whole_window_inside_switzerland=bool(border[i]>=R))
        dump(target,clean(dict(rows=[rows[i] for i in q],source_reports=reports)));log(f'Temporal tiles {done}/{len(keys)}')
    near,offset,nix=national_nearest(xy);env=np.load(NAT/'env10.npy',mmap_mode='r');changes=[]
    for i,r in enumerate(rows):
        r.update(previous_proxy_capture_id=int(near[i]),previous_proxy_offset_m=float(offset[i]));changes.append(dict(place_index=i,municipality=r['municipality'],offset_m=float(offset[i]),actual={k:r[k] for k in FIELDS},previous_proxy=dict(zip(FIELDS,env[nix[i]].tolist()))))
    dump(folder/'contexts.json',clean(dict(fields=FIELDS,rows=rows)));pq.write_table(pa.Table.from_pylist(clean(rows)),folder/'contexts.parquet',compression='zstd');dump(folder/'PROXY_COMPARISON.json',clean(changes));dump(folder/'DONE.json',dict(places=len(rows),pairs=sum(len(r['pair_ids']) for r in rows),all_fields_measured=True,missing_by_field={k:sum(r[k] is None for r in rows) for k in FIELDS},inside_windows=sum(r['whole_window_inside_switzerland'] for r in rows),inputs_sha256=digest(folder/'INPUTS.json'),contexts_sha256=digest(folder/'contexts.json'),finished=time.strftime('%Y-%m-%d %H:%M:%S')));log('Temporal contexts complete')

def sensitivity():
    """Fixed-panel sensitivity only: keep all chosen photos and other X columns."""
    proposal_path=ROOT/'selection/proposal.json'
    p=json.loads(proposal_path.read_text())
    context_path=OUT/'temporal_context/contexts.json'
    contexts=json.loads(context_path.read_text())['rows']
    by_pair={pid:r for r in contexts for pid in r['pair_ids']}
    ids=np.load(NAT/'capture_id.npy',mmap_mode='r')
    env=np.load(NAT/'env10.npy',mmap_mode='r')
    border=np.load(NAT/'border.npz')['border_distance_m']
    selected=[s['capture_id'] for s in p['singles']]
    found=np.flatnonzero(np.isin(ids,selected));by_id={int(ids[i]):int(i) for i in found}
    singles=np.array([env[by_id[c]] for c in selected],float)
    exact=np.array([[by_pair[q['pair_id']][k] for k in FIELDS] for q in p['pairs']],float)
    proxy_ids,_,proxy_ix=national_nearest(np.array([(q['e'],q['n']) for q in p['pairs']]))
    previous=np.asarray(env[proxy_ix],float)
    def ranks(values,j):
        ref=np.asarray(env[:,j]);ref=np.sort(ref[np.isfinite(ref)&(border>=R)])
        return ((np.searchsorted(ref,values,side='left')+np.searchsorted(ref,values,side='right'))/2/len(ref)).astype(np.float32)
    actual_sites=np.r_[singles,exact];previous_sites=np.r_[singles,previous]
    actual_z=np.column_stack([ranks(actual_sites[:,j],j) for j in range(10)])
    previous_z=np.column_stack([ranks(previous_sites[:,j],j) for j in range(10)])
    def pair_environment(z):
        z=np.r_[z[:12],np.repeat(z[12:],2,axis=0)]
        i,j=np.triu_indices(18,1);delta=z[i]-z[j];finite=np.isfinite(delta)
        return np.sqrt(np.where(finite,delta**2,0).sum(1)/np.maximum(finite.sum(1),1))
    old=np.load(ROOT/'selection/pair_design_X.npy')
    reconstruction_error=float(np.max(np.abs(pair_environment(previous_z)-old[:,4])))
    if reconstruction_error>1e-6:raise ValueError(f'Prior environment-distance reproduction failed: {reconstruction_error}')
    new=old.copy();new[:,4]=pair_environment(actual_z)
    def logdet(X):
        sign,value=np.linalg.slogdet(np.asarray(X,np.float64).T@np.asarray(X,np.float64))
        if sign<=0:raise ValueError('Nonpositive design information determinant')
        return float(value)
    def correlations(X):
        c=np.corrcoef(X[:,1:5].T);names=['content','configuration','geographic_profile','environment']
        return {names[i]+'~'+names[j]:float(c[i,j]) for i in range(4) for j in range(i+1,4)}
    before,after=logdet(old),logdet(new)
    np.save(OUT/'pair_design_X_exact_temporal_context.npy',new)
    changes=[]
    for i,q in enumerate(p['pairs']):
        changes.append(dict(pair_id=q['pair_id'],municipality=q['municipality'],previous_proxy_capture_id=int(proxy_ids[i]),previous_proxy_offset_m=q['env_offset_m'],actual_coordinate_environment=dict(zip(FIELDS,exact[i].tolist())),previous_proxy_environment=dict(zip(FIELDS,previous[i].tolist())),percentile_difference=dict(zip(FIELDS,(actual_z[12+i]-previous_z[12+i]).tolist()))))
    receipt=dict(scope='Sensitivity at fixed 18-photo proposal; only environmental pair distances changed. No candidates reselected or reranked. Existing ranks remain provisional until a new search uses exact context.',proposal_sha256=digest(proposal_path),contexts_sha256=digest(context_path),previous_X_sha256=digest(ROOT/'selection/pair_design_X.npy'),new_X_sha256=digest(OUT/'pair_design_X_exact_temporal_context.npy'),code_sha256=digest(__file__),radius_m=R,reference='Same national finite-field capture population with raster border distance >=1024 m as the 2026-10-10 selector; mid-rank percentiles.',old_environment_reconstruction_max_abs=reconstruction_error,logdet_before=before,logdet_after=after,logdet_change=after-before,pair_environment_distance_max_abs_change=float(np.max(np.abs(new[:,4]-old[:,4]))),pair_environment_distance_mean_abs_change=float(np.mean(np.abs(new[:,4]-old[:,4]))),correlations_before=correlations(old),correlations_after=correlations(new),pair_context_changes=changes,finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    dump(OUT/'FIXED_PANEL_EXACT_CONTEXT_SENSITIVITY.json',clean(receipt))
    log({k:receipt[k] for k in ['old_environment_reconstruction_max_abs','logdet_before','logdet_after','logdet_change','pair_environment_distance_max_abs_change']})


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['audit','temporal','sensitivity','all']);args=ap.parse_args()
    if args.stage in ('audit','all'):audit()
    if args.stage in ('temporal','all'):temporal()
    if args.stage == 'sensitivity':sensitivity()
