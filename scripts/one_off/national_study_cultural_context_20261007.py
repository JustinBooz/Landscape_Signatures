"""Mapped cultural inventories and explicitly regional Zürich vegetation/amenities."""
from pathlib import Path
import argparse,concurrent.futures,fcntl,json,math,time
import numpy as np,pyarrow as pa,pyarrow.parquet as pq,shapely
from scipy.spatial import cKDTree
from numba import set_num_threads
from assemble_study_population_20261007 import DEFAULT_OUT,digest,dump,binding,guard
from derive_environment_supplements_20261007 import prepare,sources
from national_study_geometry_20261007 import raster_area_grid,line_grid,bounded_sums

def point_counts(g,points,radii):
 coords=shapely.get_coordinates(g);tree=cKDTree(coords);out={r:tree.query_ball_point(points,r,return_length=True,workers=1) for r in radii};nearest=tree.query(points,workers=1)[0] if len(coords) else np.full(len(points),np.nan);return out,nearest

def entropy_enclosure(geoms,labels,points,radius,record_counts,category_count):
    estimate=np.full(len(points),np.nan);lower=np.full(len(points),np.nan);upper=np.full(len(points),np.nan);active=np.flatnonzero(record_counts>0)
    if not len(active):return estimate,lower,upper
    centres=np.floor(points[active]/20)*20+10;unique,inverse=np.unique(centres,axis=0,return_inverse=True);tree=cKDTree(shapely.get_coordinates(geoms));delta=10*2**.5
    inner=tree.query_ball_point(unique,radius-delta,return_length=True,workers=1);outer=tree.query_ball_point(unique,radius+delta,return_length=True,workers=1);h=np.full(len(unique),np.nan)
    for start in range(0,len(unique),128):
        neighbors=tree.query_ball_point(unique[start:start+128],radius,workers=1)
        for j,ids in enumerate(neighbors):
            if ids:
                count=np.unique(labels[ids],return_counts=True)[1];prob=count/count.sum();h[start+j]=-np.sum(prob*np.log(prob))
    k=max(1,category_count);distance=np.divide(outer-inner,outer,out=np.ones(len(unique)),where=outer>0)
    if k==1:error=np.zeros(len(unique))
    else:
        distance=np.minimum(distance,1-1/k);binary=-np.where(distance>0,distance*np.log(np.maximum(distance,1e-300)),0)-np.where(distance<1,(1-distance)*np.log(np.maximum(1-distance,1e-300)),0);error=distance*np.log(k-1)+binary
    lo=np.maximum(0,np.nan_to_num(h,nan=0)-error);hi=np.minimum(np.log(k),np.nan_to_num(h,nan=np.log(k))+error)
    estimate[active]=h[inverse];lower[active]=lo[inverse];upper[active]=hi[inverse];return estimate,lower,upper

class Cultural:
 def __init__(self):
  self.layers=prepare(sources())
  for name,layer in self.layers.items():
   if layer.coverage is not None:
    # Inventory support is the stated regional geometry, not a completeness claim.
    if layer.mode=='points':
     ok=shapely.covers(layer.coverage,layer.g);layer.g=layer.g[ok];layer.d=layer.d.loc[ok].reset_index(drop=True);layer.tree=shapely.STRtree(layer.g)
    else:
     layer.source_records_before_clipping=len(layer.g);parts=shapely.get_parts(shapely.intersection(layer.g,layer.coverage));layer.g=parts[np.isin(shapely.get_type_id(parts),[3,6])&~shapely.is_empty(parts)];layer.tree=shapely.STRtree(layer.g)
 def measure(self,points,bounds,radii,threads):
  set_num_threads(threads);box=shapely.box(*bounds);origin=(bounds[0]+10,bounds[1]+10);out={r:{} for r in radii};coverage=None
  for name,layer in self.layers.items():
   if name=='stl':
    ids=layer.tree.query(box,predicate='intersects');geom=layer.g[ids];labels=layer.d.iloc[ids].category.astype(str).to_numpy()
    groups={'valid_source_coverage':geom}
    groups.update({'class_'+label:geom[labels==label] for label in sorted(set(labels))})
    for label,g in groups.items():
     values=bounded_sums(raster_area_grid(g,bounds),points,radii,origin,20.,10*2**.5)
     for r,(lo,mid,hi) in values.items():
      for suffix,a in [('lower',lo),('estimate',mid),('upper',hi)]:out[r]['stl__'+label+'__area_fraction_'+suffix]=np.clip(a/(math.pi*r*r),0,1)
    continue
   if layer.coverage is not None and coverage is None:
    g=np.array([layer.coverage],object) if shapely.intersects(layer.coverage,box) else np.empty(0,object);coverage=bounded_sums(raster_area_grid(g,bounds),points,radii,origin,20.,10*2**.5)
    for r,(lo,mid,hi) in coverage.items():
     for suffix,a in [('lower',lo),('estimate',mid),('upper',hi)]:out[r]['zh_inventory_covered_area_fraction_'+suffix]=np.clip(a/(math.pi*r*r),0,1)
   if layer.mode=='points':
    ids=layer.tree.query(box,predicate='intersects');g=layer.g[ids];counts,unused=point_counts(g,points,radii)
    for r,count in counts.items():
     values=count.astype(float)
     if layer.coverage is not None:values[coverage[r][2]==0]=np.nan
     out[r][name+'_mapped_record_count']=values
    if name in ['kgs','wikidata']:
     # Exact full-source nearest representative point, independent of tiled count query.
     tree=cKDTree(shapely.get_coordinates(layer.g));distance=tree.query(points,workers=1)[0]
     for r in radii:out[r][name+'_nearest_representative_point_m']=distance
    if name=='zh_trees':
     labels=layer.d.iloc[ids].category.fillna('unknown').astype(str).to_numpy();k=layer.d.category.fillna('unknown').nunique()
     for r,count in counts.items():
      estimate,lo,hi=entropy_enclosure(g,labels,points,r,count,k);out[r].update(zh_tree_recorded_taxon_entropy_estimate=estimate,zh_tree_recorded_taxon_entropy_lower=lo,zh_tree_recorded_taxon_entropy_upper=hi)
     # Retain status counts; no unexamined assumption that every inventory record is a living tree.
     for status in sorted(set(str(s) for s in layer.d.status.fillna('unknown'))):
      mask=layer.d.iloc[ids].status.fillna('unknown').astype(str).eq(status).to_numpy();by_status,_=point_counts(g[mask],points,radii)
      for r,count in by_status.items():
       a=count.astype(float);a[coverage[r][2]==0]=np.nan;out[r]['zh_tree_status__'+status+'__record_count']=a
   else:
    ids=layer.tree.query(box,predicate='intersects');geom=layer.g[ids]
    if layer.mode=='lines':
     values=bounded_sums(line_grid(geom,bounds),points,radii,origin,20.,10*2**.5+1.)
     for r,(lo,mid,hi) in values.items():
      for suffix,a in [('lower',lo),('estimate',mid),('upper',hi)]:out[r][name+'_union_length_m_'+suffix]=a
    else:
     values=bounded_sums(raster_area_grid(geom,bounds),points,radii,origin,20.,10*2**.5)
     for r,(lo,mid,hi) in values.items():
      for suffix,a in [('lower',lo),('estimate',mid),('upper',hi)]:
       if layer.coverage is not None:a[coverage[r][2]==0]=np.nan
       out[r][name+'_union_area_m2_'+suffix]=a
  return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--radii',nargs='+',type=float,required=True);args=ap.parse_args();root=args.out;out=root/'neighborhood_cultural';out.mkdir(parents=True,exist_ok=True)
 # Concurrent supervisors may consume this stage; exactly one writer owns its checkpoints.
 stage_lock=(out/'.writer.lock').open('a');fcntl.flock(stage_lock,fcntl.LOCK_EX)
 paths=sources();contract=dict(source_files=binding(paths.values()),capture_receipt_sha256=digest(root/'captures/DONE.json'),implementation_sha256=digest(__file__),geometry_helper_sha256=digest(Path(__file__).with_name('national_study_geometry_20261007.py')),inventory_helper_sha256=digest(Path(__file__).with_name('derive_environment_supplements_20261007.py')),radii=args.radii)
 if (out/'INPUTS.json').exists() and json.loads((out/'INPUTS.json').read_text())!=contract:raise ValueError('Changed inputs')
 dump(out/'INPUTS.json',contract)
 if (out/'DONE.json').exists():return
 guard(out);start=time.time();locations=pa.concat_tables([pq.read_table(p,columns=['capture_id','capture_e','capture_n']) for p in sorted((root/'captures').glob('part*.parquet'))]);xy=np.column_stack([locations[c].to_numpy() for c in ['capture_e','capture_n']]);tile=np.floor(xy/8000).astype(int);order=np.lexsort((tile[:,0],tile[:,1]));ordered=tile[order];cuts=np.r_[0,np.flatnonzero(np.any(ordered[1:]!=ordered[:-1],axis=1))+1,len(order)];jobs=[(int(ordered[a,0]),int(ordered[a,1]),order[a:b]) for a,b in zip(cuts[:-1],cuts[1:])];engine=Cultural();dump(out/'SOURCE_SUMMARY.json',{k:dict(records=len(v.g),invalid=v.invalid,regional=v.coverage is not None) for k,v in engine.layers.items()})
 def run(job):
  tx,ty,ids=job;key=f'{tx}_{ty}';receipt=out/(key+'.json')
  if receipt.exists():return json.loads(receipt.read_text())
  guard(out);t=locations.take(pa.array(ids));points=np.column_stack([t[c].to_numpy() for c in ['capture_e','capture_n']]);halo=math.ceil((max(args.radii)+40)/20)*20;bounds=(tx*8000-halo,ty*8000-halo,(tx+1)*8000+halo,(ty+1)*8000+halo);answer=engine.measure(points,bounds,args.radii,4);outputs=[]
  for r,data in answer.items():
   directory=out/f'r{r:g}';directory.mkdir(exist_ok=True);target=directory/(key+'.parquet');temp=target.with_suffix('.tmp');pq.write_table(pa.table(dict(capture_id=t['capture_id'],capture_e=t['capture_e'],capture_n=t['capture_n'],radius_m=np.full(len(t),r),**data)),temp,compression='zstd');temp.replace(target);outputs.append(dict(path=str(target),sha256=digest(target),rows=len(t)))
  report=dict(tile=[tx,ty],rows=len(t),outputs=outputs);dump(receipt,report);return report
 total=0
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  for i,r in enumerate(pool.map(run,jobs),1):
   total+=r['rows']
   if i%10==0:print(json.dumps(dict(tiles=i,total_tiles=len(jobs),rows=total,seconds=time.time()-start)),flush=True)
 dump(out/'DONE.json',dict(rows_per_radius=total,radii=args.radii,tiles=len(jobs),seconds=time.time()-start,complete_population=True,scope='Mapped inventories only; regional zeros withheld outside documented support. Native status counts retained. Heritage/name/entity density is not sense of place. Zürich crown and managed-green area intervals are regional, not national canopy/green-space cover.',inputs_sha256=digest(out/'INPUTS.json')))
if __name__=='__main__':main()
