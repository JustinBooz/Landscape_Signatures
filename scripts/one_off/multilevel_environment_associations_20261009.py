#!/usr/bin/env python3
"""Descriptive continuous-field associations at explicit 1km display support.
Not confirmatory tests; spatial blocks and source composition sensitivity retained.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','8')
from pathlib import Path
import json,time
import numpy as np,pandas as pd,pyarrow.parquet as pq
from scipy.sparse import csr_matrix
ROOT=Path('/home/jubooz/landscape_signatures');OUT=Path('/media/jubooz/EXTERNAL_3/multilevel_atlas_20261009');ENV=ROOT/'outputs/human_study_20261001/environment_metadata_national_20261007'
DEST=OUT/'environment';DEST.mkdir(exist_ok=True)
def dump(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def correlation(a,b):
 a=a-a.mean();b=b-b.mean(0);den=np.sqrt((a@a)*(b*b).sum(0));return np.divide(a@b,den,out=np.full(b.shape[1],np.nan),where=den>0)
def demean_group(y,x,group):
 _,g=np.unique(group,return_inverse=True);count=np.bincount(g);a=csr_matrix((np.ones(len(g)),(g,np.arange(len(g)))),shape=(len(count),len(g)))
 return y-(a@y/count)[g],x-(a@x/count[:,None])[g]
def main():
 cells=pd.read_parquet(OUT/'cells.parquet');x=np.load(OUT/'observed.npy');n,k=x.shape
 key=(cells.e.to_numpy()//1000).astype('int64')*10000+(cells.n.to_numpy()//1000).astype('int64');lookup=pd.Series(np.arange(n),index=key)
 fields=json.loads((ENV/'verified_bundle/FIELDS.json').read_text());sources=sorted(set(v['source'] for v in fields.values()))
 groups=[];excluded={}
 # Categorical references remain available as references, not numeric measurements.
 core_allowed={'nearest_existing_gwr_distance_m','nearest_existing_gwr_GBAUJ','nearest_existing_gwr_GAREA','nearest_existing_gwr_GASTW','nearest_existing_gwr_GANZWHG','nearest_existing_gwr_period_lower','nearest_existing_gwr_period_upper','ndvi_2020','lwi_given_current_agriculture','night_radiance_2020','remoteness_minutes_2020','distance_to_nearest_building_2020_rounded_m','containing_nonbarrier_fragment_area_km2'}
 for source in sources:
  f=[name for name,v in fields.items() if v['source']==source and v['type'] in ['double','float']]
  if source=='captures':f=[v for v in f if v in core_allowed or v.startswith(('accessibility__','statpop__','statent__'))]
  elif source.startswith('reference_context'):excluded[source]='categorical reference; numeric correlation not defined';continue
  elif source.startswith('point_context'):f=[v for v in f if 'distance_m' in v or 'density' in v or v=='municipal_wup_2018__value']
  else:f=[v for v in f if v not in ['capture_e','capture_n','radius_m'] and not v.endswith(('_code','_class','observation_year'))]
  if not f:excluded[source]='no admitted continuous measurement fields';continue
  for suffix in (['r512','r1024','r2048'] if source.startswith('neighborhood') else ['']):groups.append((source,suffix,sorted(f)))
 blockxy=np.floor(cells[['e','n']].to_numpy()/20000).astype(int);_,block=np.unique(blockxy,axis=0,return_inverse=True)
 dominant=cells[[c for c in cells if c.startswith('source_')]].to_numpy().argmax(1)
 summaries=[];capture_coordinates=None
 for source,suffix,names in groups:
  label=(source+'/'+suffix).strip('/').replace('/','__');target=DEST/(label+'.npz');receipt=DEST/(label+'.json')
  if receipt.exists():summaries.append(json.loads(receipt.read_text()));continue
  sums=np.zeros((n,len(names)),float);counts=np.zeros_like(sums)
  files=sorted((ENV/source/suffix).glob('*.parquet'))
  assert files,(source,suffix)
  for path in files:
   schema=pq.read_schema(path).names;present=[name for name in names if name in schema]
   if not present:continue
   if 'capture_e' in schema:
    frame=pd.read_parquet(path,columns=['capture_e','capture_n']+present)
   else:
    if capture_coordinates is None:
     capture_coordinates=pd.concat([pd.read_parquet(f,columns=['capture_id','capture_e','capture_n']) for f in sorted((ENV/'captures').glob('*.parquet'))],ignore_index=True).set_index('capture_id')
     assert capture_coordinates.index.is_unique
    frame=pd.read_parquet(path,columns=['capture_id']+present).join(capture_coordinates,on='capture_id',validate='many_to_one')
   good=np.isfinite(frame.capture_e)&np.isfinite(frame.capture_n);frame=frame.loc[good]
   keys=(frame.capture_e.to_numpy()//1000).astype('int64')*10000+(frame.capture_n.to_numpy()//1000).astype('int64');idx=lookup.reindex(keys).to_numpy();ok=np.isfinite(idx)
   idx=idx[ok].astype(int);a=csr_matrix((np.ones(len(idx)),(idx,np.arange(len(idx)))),shape=(n,len(idx)));values=frame[present].to_numpy(dtype=float,na_value=np.nan)[ok]
   finite=np.isfinite(values);pos=[names.index(name) for name in present];sums[:,pos]+=a@np.where(finite,values,0);counts[:,pos]+=a@finite.astype(float)
  means=np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0)
  raw=np.full((len(names),k),np.nan,np.float32);blocked=raw.copy();source_adjusted=raw.copy();valid_counts=[]
  for j,name in enumerate(names):
   ok=np.isfinite(means[:,j]);valid_counts.append(int(ok.sum()))
   if ok.sum()<3:continue
   y=means[ok,j];xx=x[ok].astype(float)
   raw[j]=correlation(y,xx)
   for group,arr in [(block[ok],blocked),(dominant[ok],source_adjusted)]:
    yy,zz=demean_group(y,xx,group);arr[j]=correlation(yy,zz)
  np.savez(target,fields=np.array(names),mean=means.astype('float32'),valid_capture_counts=counts.astype('int32'),pearson=raw,within_20km_block_pearson=blocked,within_dominant_source_pearson=source_adjusted)
  row={'source':source,'radius':suffix or None,'fields':len(names),'field_names':names,'finite_cells':valid_counts,'file':target.name,'status':'descriptive associations; equal cell weights; no p-values, causality or validated names','metadata_support':'mean of prepared capture-coordinate metadata in the same 1km cell; missing observations omitted with valid counts; metadata population can exceed scored-capture population'}
  dump(receipt,row);summaries.append(row);print(label,len(names),'finished',flush=True)
 public=OUT/'public'/'environment';public.mkdir(parents=True,exist_ok=True)
 for row in summaries:
  z=np.load(DEST/row['file']);name=Path(row['file']).stem
  for kind in ['pearson','within_20km_block_pearson','within_dominant_source_pearson']:
   z[kind].astype('<f4').tofile(public/(name+'__'+kind+'.bin'))
 dump(public/'index.json',{'groups':summaries,'axes':k,'layout':'field-major then axis; little endian float32; NaN means unavailable; descriptive only'})
 dump(DEST/'DONE.json',{'groups':summaries,'excluded':excluded,'axes':k,'grid_cells':n,'spatial_sensitivity':'demean within fixed 20km LV95 blocks; not a spatial-transfer test','source_sensitivity':'demean within dominant-source strata; not acquisition-disjoint validation','finished':time.time()})
if __name__=='__main__':main()
