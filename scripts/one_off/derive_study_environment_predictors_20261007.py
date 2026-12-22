"""Explicit ratios, densities and period-mix enclosures from measured geometry."""
from pathlib import Path
import argparse,json,math,time
import numpy as np,pyarrow as pa,pyarrow.parquet as pq
from assemble_study_population_20261007 import DEFAULT_OUT,digest,dump,guard
PERIODS=[(-np.inf,1918),(1919,1945),(1946,1960),(1961,1970),(1971,1980),(1981,1985),(1986,1990),(1991,1995),(1996,2000),(2001,2005),(2006,2010),(2011,2015),(2016,np.inf)]

def ratio_bounds(nlo,nmid,nhi,dlo,dmid,dhi):
 lo=np.divide(nlo,dhi,out=np.full_like(nlo,np.nan),where=dhi>0);mid=np.divide(nmid,dmid,out=np.full_like(nmid,np.nan),where=dmid>0);hi=np.divide(nhi,dlo,out=np.where(dhi>0,1.,np.nan),where=dlo>0)
 return np.clip(lo,0,1),np.clip(mid,0,1),np.clip(hi,0,1)

def mix_entropy(lo,mid,hi):
 nl=lo.sum(axis=1);nm=mid.sum(axis=1);nh=hi.sum(axis=1);p=np.divide(mid,nm[:,None],out=np.zeros_like(mid),where=nm[:,None]>0);h=-np.sum(np.where(p>0,p*np.log(np.maximum(p,1e-300)),0),axis=1);k=mid.shape[1];delta=np.minimum(np.divide(nh-nl,nh,out=np.ones(len(nh)),where=nh>0),1-1/k);error=delta*np.log(k-1)-delta*np.log(np.maximum(delta,1e-300))-(1-delta)*np.log(np.maximum(1-delta,1e-300));lower=np.maximum(0,h-error);upper=np.minimum(np.log(k),h+error);h[nm==0]=np.nan;lower[nh==0]=np.nan;upper[nh==0]=np.nan
 # If the centre estimate is empty but possible mass exists, any mixture remains possible.
 lower[(nm==0)&(nh>0)]=0;upper[(nm==0)&(nh>0)]=np.log(k)
 return lower,h,upper

def derive(table,radius,cutoffs=()):
 out={};area=math.pi*radius**2;hectares=area/10000
 def triple(prefix):return [table[prefix+s].to_numpy().astype(float) for s in ['lower','estimate','upper']]
 for family in ['building_union','forest','water']:
  for suffix,value in zip(['lower','estimate','upper'],triple(family+'_area_m2_')):out[family+'_cover_fraction_'+suffix]=np.clip(value/area,0,1)
 total=triple('building_record_all_area_m2_');period=[triple(f'building_record_period_{p}_area_m2_') for p in range(8011,8024)]
 known=[np.sum([p[j] for p in period],axis=0) for j in range(3)]
 for name in ['unmatched','ambiguous','period_unknown_unique']:
  values=ratio_bounds(*triple('building_record_'+name+'_area_m2_'),*total)
  for suffix,a in zip(['lower','estimate','upper'],values):out['building_'+name+'_record_area_share_'+suffix]=a
 for code,values in zip(range(8011,8024),period):
  for suffix,a in zip(['lower','estimate','upper'],ratio_bounds(*values,*total)):out[f'building_period_{code}_record_area_share_'+suffix]=a
 for suffix,a in zip(['lower','estimate','upper'],ratio_bounds(*known,*total)):out['building_known_period_record_area_share_'+suffix]=a
 lo,mid,hi=mix_entropy(*[np.column_stack([p[j] for p in period]) for j in range(3)])
 for suffix,a in zip(['lower','estimate','upper'],[lo,mid,hi]):out['building_known_period_record_area_entropy_'+suffix]=a
 for cutoff in cutoffs:
  certain=[i for i,(a,b) in enumerate(PERIODS) if b<=cutoff];possible=[i for i,(a,b) in enumerate(PERIODS) if a<=cutoff];lower=sum([period[i][0] for i in certain],start=np.zeros(len(table)));upper=sum([period[i][2] for i in possible],start=np.zeros(len(table)))
  # Unknown registry periods/associations may all be on either side of a cutoff.
  for category in ['unmatched','ambiguous','period_unknown_unique']:upper+=triple('building_record_'+category+'_area_m2_')[2]
  low,unused,high=ratio_bounds(lower,np.full(len(table),np.nan),upper,*total);out[f'building_built_by_{cutoff:g}_record_area_share_lower']=low;out[f'building_built_by_{cutoff:g}_record_area_share_upper']=high
 for prefix in ['road','rail','path']:
  for suffix in ['lower','estimate','upper']:
   fields=[c for c in table.column_names if c.startswith(('road__' if prefix=='path' else prefix+'__')) and c.endswith('__length_m_'+suffix)]
   if prefix=='path':fields=[c for c in fields if any(s in c.split('__')[1] for s in ['Weg','Spur','Klettersteig'])]
   out[prefix+'_source_group_union_length_m_per_ha_'+suffix]=sum([table[c].to_numpy() for c in fields],start=np.zeros(len(table)))/hectares
 for suffix in ['lower','estimate','upper']:out['water_original_boundary_m_per_ha_'+suffix]=table['water_original_boundary_m_'+suffix].to_numpy()/hectares
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--radii',type=float,nargs='+',required=True);ap.add_argument('--cutoffs',type=float,nargs='*',default=[]);args=ap.parse_args();root=args.out;out=root/'neighborhood_predictors';out.mkdir(parents=True,exist_ok=True);source=root/'neighborhood_geometry';contract=dict(source_receipt_sha256=digest(source/'DONE.json'),implementation_sha256=digest(__file__),radii=args.radii,cutoffs=args.cutoffs,primary_radius_adopted=False,scope='Derived contrasts with uncertainty enclosures; no placelessness/modernism score; no imputation')
 if (out/'INPUTS.json').exists() and json.loads((out/'INPUTS.json').read_text())!=contract:raise ValueError('Changed input')
 dump(out/'INPUTS.json',contract)
 if (out/'DONE.json').exists():return
 totals={};start=time.time()
 for radius in args.radii:
  directory=out/f'r{radius:g}';directory.mkdir(exist_ok=True);total=0
  for path in sorted((source/f'r{radius:g}').glob('*.parquet')):
   target=directory/path.name
   if target.exists() and target.with_suffix('.json').exists():total+=pq.ParquetFile(target).metadata.num_rows;continue
   guard(out);table=pq.read_table(path);values=derive(table,radius,args.cutoffs);result=pa.table(dict(capture_id=table['capture_id'],capture_e=table['capture_e'],capture_n=table['capture_n'],radius_m=table['radius_m'],**values));temporary=target.with_suffix('.tmp');pq.write_table(result,temporary,compression='zstd');temporary.replace(target);dump(target.with_suffix('.json'),dict(rows=len(result),sha256=digest(target)));total+=len(result)
  totals[str(radius)]=total;print(json.dumps(dict(radius=radius,rows=total,seconds=time.time()-start)),flush=True)
 dump(out/'DONE.json',dict(rows_per_radius=totals,radii=args.radii,complete_population=True,seconds=time.time()-start,inputs_sha256=digest(out/'INPUTS.json'),scope='Period shares use summed clipped record areas, not union cover. Period entropy conditional on known periods. No arbitrary pre/post threshold adopted; cutoff list is explicit and defaults empty. Transport densities sum source-class/level/structure union lengths; overlaps across groups remain distinct.'))
if __name__=='__main__':main()
