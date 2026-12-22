"""Remaining demographic bands and class-aware education bounds, all captures."""
from pathlib import Path
import argparse,json,math,time
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit,prange,set_num_threads
from assemble_study_population_20261007 import DEFAULT_OUT,BASE,digest,dump,binding,guard
from national_study_neighborhoods_20261007 import circle_sums,prefix_grid,source
from national_study_neighborhoods_v2_20261007 import reduce_census
from derive_environment_neighborhoods_20261007 import POP_COLUMNS

@njit(cache=True)
def ratio_extreme(values,low,high,minimize):
 best=np.inf if minimize else -np.inf
 for cut in range(len(values)+1):
  numerator=0.;denominator=0.
  for j in range(len(values)):
   use_high=(j<cut) if minimize else (j>=cut);w=high[j] if use_high and np.isfinite(high[j]) else low[j];numerator+=w*values[j];denominator+=w
  if denominator>0:
   z=numerator/denominator;best=min(best,z) if minimize else max(best,z)
 for j in range(len(values)):
  if np.isinf(high[j]):best=min(best,values[j]) if minimize else max(best,values[j])
 return best if np.isfinite(best) else np.nan

@njit(parallel=True,cache=True)
def education_bounds(low,high):
 n=len(low);result=np.empty((n,6));nlo=np.array([10.,20.,30.,50.,120.]);nhi=np.array([19.,29.,49.,119.,np.inf]);vlo=np.arange(5)/5.;vhi=np.arange(1,6)/5.
 for i in prange(n):
  for level in range(3):
   wl=np.zeros(5);wh=np.zeros(5)
   for j in range(5):
    for pop in range(5):
     index=level*25+pop*5+j;wl[j]+=low[i,index]*nlo[pop]
     if high[i,index]>0:wh[j]+=high[i,index]*nhi[pop]
   result[i,level*2]=ratio_extreme(vlo,wl,wh,True);result[i,level*2+1]=ratio_extreme(vhi,wl,wh,False)
 return result

def prepare(stage):
 if stage=='demography':
  existing=['BBTOT','HPTOT']+[f'BB{i}' for i in range(41,47)]+[f'BB{i}' for i in range(51,57)];cols=[c for c in POP_COLUMNS if c not in existing];d,xy=source('statpop',cols);values=[]
  for c in cols:
   x=d[c].to_numpy();ok=np.isfinite(x)&(x>=0);values +=[np.where(ok,x,0),np.where(ok,np.where(x==3,1,x),0),ok.astype(int)]
  value=np.column_stack(values)
  if not np.allclose(value,np.rint(value)) or np.any(value.sum(axis=0)>np.iinfo(np.int32).max):raise ValueError('Integer prefix range check failed')
  prefix,origin=prefix_grid(xy+50,value.astype(np.int32),100,50);return prefix,origin,dict(columns=cols)
 d,xy=source('education',['BBTOT25_64_C','COMPULSORY_C','SECONDARYII_C','TERTIARY_C','IMPUTATION']);values=[]
 for level in ['COMPULSORY_C','SECONDARYII_C','TERTIARY_C']:
  for population in range(1,6):
   for category in range(1,6):values.append((d.BBTOT25_64_C.eq(population)&d[level].eq(category)).to_numpy())
 x=d.IMPUTATION.to_numpy();valid=np.isfinite(x)&(x>=0)&(x<=100)
 if not np.allclose(x[valid],np.rint(x[valid])):raise ValueError('Noninteger imputation percentage needs new coding')
 values +=[(valid & (x==j)) for j in range(101)];values.append(np.ones(len(d),bool));prefix,origin=prefix_grid(xy+50,np.column_stack(values).astype(np.int32),100,50)
 return prefix,origin,dict(levels=['compulsory','secondary_ii','tertiary'],population_class_intervals=[[10,19],[20,29],[30,49],[50,119],[120,None]],scope='Only reported hectares aged25–64; shares bounded over population and education class intervals and arbitrary locations in each hectare. Unreported/suppressed people excluded from estimand. Imputation min/max enclosure over possible reported hectares, not an ordinal average.')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--radii',type=float,nargs='+',required=True);ap.add_argument('--stage',choices=['education','demography'],required=True);args=ap.parse_args();set_num_threads(12);out=args.out/('neighborhood_'+args.stage);out.mkdir(parents=True,exist_ok=True);captures=args.out/'captures';source_name='education' if args.stage=='education' else 'statpop';contract=dict(capture_receipt_sha256=digest(captures/'DONE.json'),sources=binding(sorted((BASE/'v1/sources'/source_name).glob('part*.parquet'))),implementation_sha256=digest(__file__),radii=args.radii)
 if (out/'INPUTS.json').exists() and json.loads((out/'INPUTS.json').read_text())!=contract:raise ValueError('Changed input')
 dump(out/'INPUTS.json',contract)
 if (out/'DONE.json').exists():print('Already complete');return
 guard(out);start=time.time();prefix,origin,meta=prepare(args.stage);dump(out/'METHOD.json',meta);total=0
 for f in sorted(captures.glob('part*.parquet')):
  guard(out);t=pq.read_table(f,columns=['capture_id','capture_e','capture_n']);xy=np.column_stack([t[c].to_numpy() for c in ['capture_e','capture_n']]);order=np.lexsort((xy[:,0],xy[:,1]));inverse=np.argsort(order);points=xy[order]
  for r in args.radii:
   directory=out/f'r{r:g}';directory.mkdir(exist_ok=True);target=directory/f.name
   if target.exists() and target.with_suffix('.json').exists():continue
   mid=circle_sums(prefix,points,r,*origin,100)[inverse];lo=circle_sums(prefix,points,r-50*2**.5,*origin,100)[inverse];hi=circle_sums(prefix,points,r+50*2**.5,*origin,100)[inverse]
   if args.stage=='demography':values=reduce_census(mid,lo,hi,meta,'population')
   else:
    answer=education_bounds(lo,hi);values={}
    for j,name in enumerate(meta['levels']):values['education_'+name+'_share_lower']=answer[:,2*j];values['education_'+name+'_share_upper']=answer[:,2*j+1]
    for suffix,a in [('inner',lo),('centre',mid),('outer',hi)]:values['education_reported_cells_'+suffix]=a[:,-1].astype(np.int32)
    possible=hi[:,75:176]>0;anyvalid=possible.any(axis=1);values['education_imputation_fraction_lower']=np.where(anyvalid,np.argmax(possible,axis=1)/100,np.nan);values['education_imputation_fraction_upper']=np.where(anyvalid,(100-np.argmax(possible[:,::-1],axis=1))/100,np.nan)
   temp=target.with_suffix('.tmp');pq.write_table(pa.table(dict(capture_id=t['capture_id'],capture_e=t['capture_e'],capture_n=t['capture_n'],radius_m=np.full(len(t),r),**values)),temp,compression='zstd');temp.replace(target);dump(target.with_suffix('.json'),dict(rows=len(t),sha256=digest(target)))
  total+=len(t)
  if total%500000==0:print(json.dumps(dict(stage=args.stage,rows=total,seconds=time.time()-start)),flush=True)
 dump(out/'DONE.json',dict(rows_per_radius=total,radii=args.radii,complete_population=True,seconds=time.time()-start,inputs_sha256=digest(out/'INPUTS.json')))
if __name__=='__main__':main()
