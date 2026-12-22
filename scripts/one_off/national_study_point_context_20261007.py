"""Resample mapped geometry proximity/context at actual canonical coordinates."""
from pathlib import Path
import argparse,concurrent.futures,json,time
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq,shapely,yaml
from assemble_study_population_20261007 import DEFAULT_OUT,ROOT,digest,dump,binding,guard
import environment_measurements_20261007 as em
import pyogrio
from scipy.spatial import cKDTree
from derive_environment_neighborhoods_20261007 import TLM

def walkable_mask(codes,near_path=False):return np.isin(codes,[110,111,112] if near_path else [100,101,102,110,111,112])

def measure_nearest(tree,points,attributes=None,count_radii=()):
 ids,dist=tree.query_nearest(points,all_matches=True,return_distance=True);out=np.full(len(points),np.nan);nearest=np.full(len(points),-1,dtype=int);out[ids[0]]=dist;nearest[ids[0]]=ids[1];ties=np.bincount(ids[0],minlength=len(points));result={'distance_m':out,'nearest_geometry_tie_count':ties}
 if attributes is not None:result['source_label']=[None if ix<0 or ties[j]!=1 or pd.isna(attributes[ix]) else str(attributes[ix]) for j,ix in enumerate(nearest)]
 for radius in count_radii:
  pairs=tree.query(points,predicate='dwithin',distance=radius);result[f'geometry_intersection_count_{radius:g}m']=np.bincount(pairs[0],minlength=len(points))
 return result

def branch_nodes(geoms,levels):
    incidence={};seen=set();unknown=0
    for geom,level in zip(geoms,levels):
        if pd.isna(level) or str(level) in ['k_W','nan','None']:unknown+=1;continue
        key=(shapely.to_wkb(geom),str(level))
        if key in seen:continue
        seen.add(key);coordinates=shapely.get_coordinates(geom)
        if len(coordinates)<2:continue
        for e,n in [coordinates[0],coordinates[-1]]:
            key=(float(e),float(n),str(level));incidence[key]=incidence.get(key,0)+1
    nodes=np.asarray([(e,n) for (e,n,level),degree in incidence.items() if degree>=3],float).reshape(-1,2)
    return nodes,unknown

def specs():
 result=[]
 for name,layer,label,radii,where in [('road','tlm_strassen_strasse','objektart',[100,250],None),('rail','tlm_oev_eisenbahn',None,[],None),('station','tlm_oev_haltestelle','name',[],None),('river','tlm_gewaesser_fliessgewaesser',None,[],None),('lake','tlm_gewaesser_stehendes_gewaesser',None,[],None),('forest','tlm_bb_bodenbedeckung',None,[],"objektart IN ('Wald', 'Wald offen', 'Gebueschwald')"),('landcover','tlm_bb_bodenbedeckung','objektart',[],None),('building_footprint','tlm_bauten_gebaeude_footprint',None,[100,250],None),('settlement_centre','tlm_namen_siedlungsname_zentrum','name',[],None)]:
  result.append(dict(name=name,path=str(TLM),layer=layer,label=label,count_radii=radii,where=where,mode='nearest'))
 cfg=yaml.safe_load((ROOT/'config/labes_indicators.yaml').read_text())
 for ind in cfg['indicators']:
  if ind.get('ind_id') not in ['35','36','neu_7','neu_9']:continue
  s=ind['source'];name={'35':'path_density_source_cell_2020','36':'municipal_wup_2018','neu_7':'overhead_powerline_2020','neu_9':'operational_wind_installation_2020'}[ind['ind_id']];where=None
  if s.get('filter_column'):where=s['filter_column']+" IN ("+','.join("'"+v.replace("'","''")+"'" for v in s['filter_values'])+")"
  result.append(dict(name=name,path=str(ROOT/s['path']),layer=s.get('layer'),label=None,count_radii=[],where=where,mode='polygon' if ind['ind_id'] in ['35','36'] else 'nearest',value=s.get('value_column')))
 for name in ['water_accessible_2020','water_accessible_near_path_2020']:
  result.append(dict(name=name,path=str(ROOT/'geodata/LABES/labes_31a_gewaesserabschnitte_frei_begehbar/LABES_31a_GIS/LABES_31a_Gewaesserabschnitte_frei_begehbar_shapes'),mode='walkable',label=None,count_radii=[]))
 return result

def load(spec):
 if spec['mode']=='walkable':
  frames=[pyogrio.read_dataframe(Path(spec['path'])/n,columns=['komb1']).to_crs(2056) for n in ['gew_inreg_2020.shp','fl_inreg1_2020.shp']];d=pd.concat(frames,ignore_index=True);d=d.loc[walkable_mask(d.komb1.to_numpy(),'near_path' in spec['name'])].reset_index(drop=True)
 else:
  columns=list({x for x in [spec.get('label'),spec.get('value')] if x})+(['stufe'] if spec['name']=='road' else []);d=pyogrio.read_dataframe(spec['path'],layer=spec.get('layer'),columns=columns,where=spec.get('where')).to_crs(2056)
 valid=shapely.is_valid(d.geometry.to_numpy())&~shapely.is_empty(d.geometry.to_numpy());invalid_geoms=d.geometry.to_numpy()[~valid];d=d.loc[valid].reset_index(drop=True);g=d.geometry.to_numpy()
 return d,g,invalid_geoms

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--workers',type=int,default=8);ap.add_argument('--only',nargs='+');ap.add_argument('--radii',type=float,nargs='+',required=True);args=ap.parse_args();root=args.out;out=root/'point_context';out.mkdir(parents=True,exist_ok=True);files=sorted((root/'captures').glob('part*.parquet'));plan=specs();plan=[s for s in plan if s['name'] in args.only] if args.only else plan
 for spec in plan:
  directory=out/spec['name'];directory.mkdir(exist_ok=True);p=Path(spec['path']);source_paths=sorted(p.glob('*')) if p.is_dir() else [p]
  if p.suffix=='.shp':source_paths=[q for q in p.parent.glob(p.stem+'.*') if q.is_file()]
  source_paths=[q for q in source_paths if q.is_file()];contract=dict(specification=spec,radii=args.radii,source_files=binding(source_paths),capture_receipt_sha256=digest(root/'captures/DONE.json'),implementation_sha256=digest(__file__))
  if (directory/'INPUTS.json').exists() and json.loads((directory/'INPUTS.json').read_text())!=contract:raise ValueError('Changed input')
  dump(directory/'INPUTS.json',contract)
  if (directory/'DONE.json').exists():continue
  guard(out);start=time.time();d,g,invalid=load(spec);tree=em.prepared_tree(g) if spec['mode']=='polygon' else shapely.STRtree(g);invalid_tree=shapely.STRtree(shapely.envelope(invalid)) if len(invalid) else None;labels=d[spec['label']].to_numpy() if spec.get('label') else None;branch_tree=None;unknown_levels=None
  if spec['name']=='road':nodes,unknown_levels=branch_nodes(g,d.stufe.to_numpy());branch_tree=cKDTree(nodes)
  def run(file):
   target=directory/file.name
   if target.exists() and target.with_suffix('.json').exists():return pq.ParquetFile(target).metadata.num_rows
   t=pq.read_table(file,columns=['capture_id','capture_e','capture_n']);points=shapely.points(t['capture_e'].to_numpy(),t['capture_n'].to_numpy());values={}
   if spec['mode']=='polygon':
    index,count=em.membership(tree,points);valid=index>=0;uncertain=np.zeros(len(t),bool)
    if invalid_tree is not None:
     pairs=invalid_tree.query(points,predicate='intersects');uncertain[np.unique(pairs[0])]=True;valid &= ~uncertain
    result=np.full(len(t),np.nan);result[valid]=d[spec['value']].to_numpy()[index[valid]];values=dict(source_polygon_match_count=count,invalid_source_envelope_overlap=uncertain,value=result)
   else:
    chunks=[]
    for a in range(0,len(t),4000):chunks.append(measure_nearest(tree,points[a:a+4000],labels,spec['count_radii']))
    for k in chunks[0]:values[k]=sum([c[k] for c in chunks],[]) if isinstance(chunks[0][k],list) else np.concatenate([c[k] for c in chunks])
   if branch_tree is not None:
    xy=np.column_stack([t['capture_e'].to_numpy(),t['capture_n'].to_numpy()])
    for radius in args.radii:values[f'endpoint_branch_count_{radius:g}m']=branch_tree.query_ball_point(xy,radius,return_length=True,workers=1)
   temp=target.with_suffix('.tmp');pq.write_table(pa.table(dict(capture_id=t['capture_id'],**{spec['name']+'__'+k:v for k,v in values.items()})),temp,compression='zstd');temp.replace(target);dump(target.with_suffix('.json'),dict(rows=len(t),sha256=digest(target)));return len(t)
  total=0
  with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
   for i,n in enumerate(pool.map(run,files),1):
    total+=n
    if i%20==0:print(json.dumps(dict(source=spec['name'],rows=total,seconds=time.time()-start)),flush=True)
  dump(directory/'DONE.json',dict(rows=total,source_valid_records=len(g),source_records_unknown_level=unknown_levels,invalid_source_records_excluded=len(invalid),seconds=time.time()-start,inputs_sha256=digest(directory/'INPUTS.json'),scope='Nearest mapped valid geometry, Euclidean metres; record-intersection counts are not length density. Polygon values retain source support/vintage. Tied nearest labels are identifiers, not robust contrasts.'));del d,g,tree
 dump(out/'DONE.json',dict(complete_population=True,layers=[s['name'] for s in plan],layer_receipts={s['name']:digest(out/s['name']/'DONE.json') for s in plan}))
if __name__=='__main__':main()
