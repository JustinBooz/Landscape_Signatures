"""Full-capture circle queries on native statistical lattices and bounded binned measures.

Candidate centres are never snapped. Prefix sums integrate the exact source-point
lattice circle for each real centre. For sources binned into cells, inner/outer
radii yield conservative membership bounds by the triangle inequality.
"""
from pathlib import Path
import argparse,json,math,time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit,prange,set_num_threads
from assemble_study_population_20261007 import DEFAULT_OUT,BASE,digest,dump,binding,guard

@njit(parallel=True,cache=True)
def circle_sums(prefix,xy,radius,e0,n0,step):
 n=len(xy);ny,nxp,p=prefix.shape;nx=nxp-1;out=np.zeros((n,p),dtype=np.float64)
 for i in prange(n):
  e=xy[i,0];north=xy[i,1];ymin=max(0,int(math.ceil((north-radius-n0)/step)));ymax=min(ny-1,int(math.floor((north+radius-n0)/step)))
  for y in range(ymin,ymax+1):
   remain=radius*radius-(n0+y*step-north)**2
   if remain<0:continue
   dx=math.sqrt(remain);lo=max(0,int(math.ceil((e-dx-e0)/step)));hi=min(nx-1,int(math.floor((e+dx-e0)/step)))
   if hi<lo:continue
   for j in range(p):out[i,j]+=prefix[y,hi+1,j]-prefix[y,lo,j]
 return out

@njit(parallel=True,cache=True)
def lattice_counts(xy,radius,step):
 result=np.zeros(len(xy),dtype=np.int32)
 for i in prange(len(xy)):
  e=xy[i,0];n=xy[i,1]
  for y in range(int(math.ceil((n-radius)/step)),int(math.floor((n+radius)/step))+1):
   dx=math.sqrt(max(0.,radius*radius-(y*step-n)**2));result[i]+=max(0,int(math.floor((e+dx)/step))-int(math.ceil((e-dx)/step))+1)
 return result

def prefix_grid(xy,values,step,offset):
 ij=np.rint((xy-offset)/step).astype(np.int64);origin=ij.min(axis=0);ij-=origin;nx,ny=ij.max(axis=0)+1
 if not np.allclose(xy,(ij+origin)*step+offset,atol=1e-7,rtol=0):raise ValueError('Source points not on declared lattice')
 prefix=np.zeros((ny,nx+1,values.shape[1]),dtype=values.dtype)
 np.add.at(prefix,(ij[:,1],ij[:,0]+1),values)
 np.cumsum(prefix,axis=1,dtype=values.dtype,out=prefix)
 return prefix,origin*step+offset

def source(name,columns):
 files=sorted((BASE/'v1/sources'/name).glob('part*.parquet'));names=pq.read_schema(files[0]).names
 ec='E_KOORD' if 'E_KOORD' in names else 'E_COORD';nc='N_KOORD' if 'N_KOORD' in names else 'N_COORD'
 t=pa.concat_tables([pq.read_table(p,columns=list(dict.fromkeys([ec,nc]+columns))) for p in files]);d=t.to_pandas();return d,d[[ec,nc]].to_numpy(dtype=float)

def build_land():
 d,xy=source('arealstatistik',['AS_4','AS_72','LC_27','FJ']);classes=sorted(int(x) for x in d.AS_72.unique());years=sorted(int(x) for x in d.FJ.unique())
 values=np.column_stack([d.AS_72.eq(c) for c in classes]+[d.AS_4.eq(c) for c in [1,2,3,4]]+[d.LC_27.isin([11,12,13]),d.AS_72.isin(range(45,50)),d.AS_72.isin([64,65,69,70,72])]+[d.FJ.eq(y) for y in years]).astype(np.int32)
 prefix,origin=prefix_grid(xy,values,100.,0.)
 return prefix,origin,dict(classes=classes,years=years,scope='Exact Euclidean-circle inclusion of dated 100 m statistical sample points at each unsnapped canonical coordinate; zero means no reported points',coordinate_error_bound_m=0.)

def reduce_land(sums,xy,radius,meta):
 nc=len(meta['classes']);ny=len(meta['years']);count=sums[:,:nc].sum(axis=1);den=np.where(count>0,count,np.nan);prob=sums[:,:nc]/den[:,None]
 entropy=-np.nansum(np.where(prob>0,prob*np.log(np.maximum(prob,1e-300)),0.),axis=1);entropy[count==0]=np.nan
 out=dict(landuse_reported_statistical_points=count.astype(np.int32),landuse_expected_lattice_points=lattice_counts(xy,radius,100.),landuse_AS72_entropy=entropy)
 for j,name in enumerate(['settlement','agriculture','wooded','unproductive']):out['landuse_'+name+'_point_fraction']=sums[:,nc+j]/den
 for j,name in enumerate(['sealed','summer_pasture','alpine_fallow']):out[name+'_point_fraction']=sums[:,nc+4+j]/den
 yy=sums[:,-ny:];years=np.asarray(meta['years']);out['landuse_observation_year_min']=np.where(count>0,np.min(np.where(yy>0,years[None,:],9999),axis=1),np.nan);out['landuse_observation_year_max']=np.where(count>0,np.max(np.where(yy>0,years[None,:],0),axis=1),np.nan)
 out['landuse_point_support_fraction']=np.divide(count,out['landuse_expected_lattice_points'],out=np.full(len(count),np.nan),where=out['landuse_expected_lattice_points']>0)
 return out

def build_buildings():
 files=sorted((BASE/'v1/sources/footprint_features').glob('part*.parquet'));cols=['geometry_valid','centroid_e','centroid_n','footprint_area_m2','contained_existing_gwr_count','GBAUP']
 d=pa.concat_tables([pq.read_table(p,columns=cols) for p in files]).to_pandas();valid=d.geometry_valid & np.isfinite(d.centroid_e)&np.isfinite(d.centroid_n)&(d.footprint_area_m2>0);d=d.loc[valid]
 xy=d[['centroid_e','centroid_n']].to_numpy();binned=np.floor(xy/100)*100+50;area=d.footprint_area_m2.to_numpy();one=d.contained_existing_gwr_count.eq(1).to_numpy();periods=list(range(8011,8024));known=one & d.GBAUP.isin(periods).to_numpy();bounds=2.**np.arange(0,25)
 names=['record_count','record_area_sum_m2','record_area_squared_sum_m4','unmatched_count','multiple_registry_match_count','known_period_count']+['period_'+str(p)+'_count' for p in periods]+['area_bin_'+str(i)+'_count' for i in range(len(bounds)+1)]
 bins=np.searchsorted(bounds,area,side='right');values=np.column_stack([np.ones(len(d)),area,area**2,d.contained_existing_gwr_count.eq(0),d.contained_existing_gwr_count.gt(1),known]+[one&d.GBAUP.eq(p).to_numpy() for p in periods]+[bins==i for i in range(len(bounds)+1)]).astype(float)
 prefix,origin=prefix_grid(binned,values,100.,50.)
 return prefix,origin,dict(fields=names,area_bin_edges_m2=bounds.tolist(),scope='TLM footprint centroids binned to 100 m cell centres. Counts and full-record footprint areas, NOT union building cover or clipped-area-weighted periods. Bounds enclose exact centroid-circle membership; mapped inventory completeness unverified.',coordinate_error_bound_m=math.sqrt(2)*50)

def reduce_buildings(mid,low,high,meta):
 out={}
 for j,name in enumerate(meta['fields'][:19]):
  for suffix,arr in [('centre_allocation',mid),('lower',low),('upper',high)]:out['building_'+name+'_'+suffix]=arr[:,j]
 count=mid[:,0];den=np.where(count>0,count,np.nan);mean=mid[:,1]/den
 out['building_full_record_area_mean_m2_centre_allocation']=mean;out['building_full_record_area_sd_m2_centre_allocation']=np.sqrt(np.maximum(0,mid[:,2]/den-mean**2))
 hist=mid[:,19:];edges=np.r_[0.,meta['area_bin_edges_m2'],np.inf];cum=np.cumsum(hist,axis=1)
 for q in [.25,.5,.75]:
  ix=np.argmax(cum>=count[:,None]*q,axis=1);out[f'building_area_q{int(q*100)}_bin_lower_m2']=np.where(count>0,edges[ix],np.nan);out[f'building_area_q{int(q*100)}_bin_upper_m2']=np.where(count>0,edges[ix+1],np.nan)
 out['building_area_quantile_scope']=np.repeat('Binned full-record area among centre-allocated footprints; spatial membership uncertainty is separate',len(mid))
 return out

def build_census(name):
 cols=['BBTOT','HPTOT','BB41','BB42','BB43','BB44','BB45','BB46','BB51','BB52','BB53','BB54','BB55','BB56'] if name=='population' else ['B08T','B08EMPT','B08EMPTS1','B08EMPTS2','B08EMPTS3','B08VZAT']
 d,xy=source('statpop' if name=='population' else 'statent',cols);xy+=50;small=3 if name=='population' else 4;values=[];names=[]
 for c in cols:
  x=d[c].to_numpy(dtype=float);ok=np.isfinite(x)&(x>=0);values +=[np.where(ok,x,0),np.where(ok,np.where(x==small,1,x),0),ok.astype(float)];names +=[c+'_published',c+'_disclosure_lower',c+'_reported_records']
 prefix,origin=prefix_grid(xy,np.column_stack(values).astype(float),100.,50.)
 return prefix,origin,dict(fields=names,columns=cols,scope='Reported hectares only, no NOLOC allocation and no zero imputation for unreported cells. Centre allocation is not uniform partial-cell allocation. Inner/outer bounds allow arbitrary person/job positions in each hectare plus source disclosure.',coordinate_error_bound_m=math.sqrt(2)*50)

def reduce_census(mid,low,high,meta,name):
 out={}
 for j,c in enumerate(meta['columns']):
  out[name+'_'+c+'_cell_centre_estimate']=mid[:,3*j];out[name+'_'+c+'_location_disclosure_lower']=low[:,3*j+1];out[name+'_'+c+'_location_disclosure_upper']=high[:,3*j];out[name+'_'+c+'_reported_cells_centre']=mid[:,3*j+2].astype(np.int32)
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--radii',type=float,nargs='+',required=True);ap.add_argument('--stage',choices=['land','buildings','population','activity'],required=True);ap.add_argument('--workers',type=int,default=12);ap.add_argument('--limit-parts',type=int);args=ap.parse_args();set_num_threads(args.workers)
 if any(r<=math.sqrt(2)*50 for r in args.radii):raise ValueError('Radii must exceed bin error')
 captures=args.out/'captures';out=args.out/('neighborhood_'+args.stage);out.mkdir(parents=True,exist_ok=True);files=sorted(captures.glob('part*.parquet'));files=files[:args.limit_parts] if args.limit_parts else files
 source_name={'land':'arealstatistik','buildings':'footprint_features','population':'statpop','activity':'statent'}[args.stage]
 contract=dict(captures_sha256=digest(captures/'DONE.json'),source_files=binding(sorted((BASE/'v1/sources'/source_name).glob('part*.parquet'))),implementation_sha256=digest(__file__),radii=args.radii,limit_parts=args.limit_parts,coordinate_population='Every canonical capture coordinate',primary_radius_adopted=False)
 if (out/'INPUTS.json').exists() and json.loads((out/'INPUTS.json').read_text())!=contract:raise ValueError('Changed-input resume refused')
 dump(out/'INPUTS.json',contract)
 if (out/'DONE.json').exists():print('Already complete',flush=True);return
 guard(out);start=time.time();prefix,origin,meta=build_land() if args.stage=='land' else build_buildings() if args.stage=='buildings' else build_census(args.stage);dump(out/'METHOD.json',meta)
 print(json.dumps(dict(stage=args.stage,prefix_shape=prefix.shape,prefix_GiB=prefix.nbytes/2**30,setup_seconds=time.time()-start)),flush=True);total=0
 for f in files:
  guard(out);t=pq.read_table(f,columns=['capture_id','capture_e','capture_n']);xy=np.column_stack([t[c].to_numpy() for c in ['capture_e','capture_n']]);rows=[]
  # Sorting queries improves memory locality without changing identities or coordinates.
  order=np.lexsort((xy[:,0],xy[:,1]));reverse=np.argsort(order);points=xy[order]
  for radius in args.radii:
   directory=out/f'r{radius:g}';directory.mkdir(exist_ok=True);target=directory/f.name;receipt=target.with_suffix('.json')
   if target.exists() and receipt.exists():continue
   mid=circle_sums(prefix,points,radius,*origin,100.)[reverse]
   if args.stage=='land':values=reduce_land(mid,xy,radius,meta)
   else:
    delta=meta['coordinate_error_bound_m'];low=circle_sums(prefix,points,radius-delta,*origin,100.)[reverse];high=circle_sums(prefix,points,radius+delta,*origin,100.)[reverse]
    if np.any(low>mid+1e-5) or np.any(mid>high+1e-5):raise ValueError('Nonmonotone membership bounds')
    values=reduce_buildings(mid,low,high,meta) if args.stage=='buildings' else reduce_census(mid,low,high,meta,args.stage)
   output=pa.table(dict(capture_id=t['capture_id'],capture_e=t['capture_e'],capture_n=t['capture_n'],radius_m=np.full(len(t),radius),**values));temp=target.with_suffix('.tmp');pq.write_table(output,temp,compression='zstd');temp.replace(target);dump(receipt,dict(rows=len(t),sha256=digest(target)))
  total+=len(t)
  if total%500000==0:print(json.dumps(dict(stage=args.stage,rows=total,seconds=time.time()-start)),flush=True)
 dump(out/'DONE.json',dict(rows_per_radius=total,radii=args.radii,queries=total*len(args.radii),seconds=time.time()-start,method_sha256=digest(out/'METHOD.json'),inputs_sha256=digest(out/'INPUTS.json'),complete_population=args.limit_parts is None));print((out/'DONE.json').read_text(),flush=True)
if __name__=='__main__':main()
