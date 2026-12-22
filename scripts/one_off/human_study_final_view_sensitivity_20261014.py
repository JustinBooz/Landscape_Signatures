#!/usr/bin/env python3
"""Finalist-only frozen-view sensitivity. No training or population search."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
ROOT=Path('/home/jubooz/landscape_signatures')
sys.path.insert(0,str(ROOT/'v2_data/engineering/human_study_finish_20261014'))
import human_study_database_search_20261014 as s
from human_study_full_population_20261014 import save,sha
UP=Path('/media/jubooz/EXTERNAL_2/national_image_structure_20261014')
def main():
 final=json.loads((s.OUT/'FINALISTS.json').read_text());db=s.Database();photos=json.loads(Path(final['photos']).read_text());by={r['capture_id']:r for r in photos['records']}
 ids=sorted({c for st in final['sets'] for c in st['single_capture_ids']});views=[(cid,v) for cid in ids for v in by[cid]['photo']['views'] if v.get('n_usable',0)>0 and v.get('status')=='available']
 gidx=pq.read_table(UP/'metadata.parquet',columns=['global_index']).column(0).to_numpy();want=np.array([v['global_index'] for _,v in views]);pos=np.searchsorted(gidx,want);assert np.array_equal(gidx[pos],want)
 xp=np.empty((len(pos),2112),float);bindings=[]
 for t in json.loads((UP/'TILES.json').read_text()):
  mask=(pos>=t['start_row'])&(pos<t['start_row']+t['rows'])
  if not mask.any():continue
  p=UP/'tiles'/f"{t['tile']:05d}.npy";xp[mask]=np.load(p,mmap_mode='r')[pos[mask]-t['start_row']];bindings.append({'tile':t['tile'],'sha256_from_completed_upstream':t['sha256'],'bytes':p.stat().st_size})
 cp=s.profiles(ids);recovery=[]
 for i,cid in enumerate(ids):
  ix=[k for k,(c,v) in enumerate(views) if c==cid];err=float(np.max(np.abs(xp[ix].mean(0)-cp[i])));assert err<2e-6,(cid,err)
  recovery.append({'capture_id':cid,'views':len(ix),'max_mean_error':err})
 results=[]
 for st in final['sets']:
  ids6=st['single_capture_ids'];p,q,e,g,src,year,xy=db.anchors(ids6)
  def score(pp):
   qq=pp@db.vq;d=s.distances(pp,qq,e,g,pp,qq,e,g);d[np.arange(10),np.arange(10)]=0;return float(s.direct(d,src,year))
  baseline=score(p);assert abs(baseline-st['score'])<2e-6
  weighted=p.copy();omits=[]
  for i,cid in enumerate(ids6):
   ix=[k for k,(c,v) in enumerate(views) if c==cid];weights=np.array([views[k][1]['n_usable'] for k in ix],float)
   weighted[i]=np.average(xp[ix],axis=0,weights=weights)
   for k in ix:
    others=[j for j in ix if j!=k]
    if not others:continue
    pp=p.copy();pp[i]=xp[others].mean(0)
    omits.append({'capture_id':cid,'omitted_global_index':views[k][1]['global_index'],'retained_cells_in_omitted_view':views[k][1]['n_usable'],'score':score(pp)})
  results.append({'trajectory':st['trajectory'],'capture_ids':ids6,'baseline':baseline,'retained_cells_weighted_view_mean':score(weighted),'leave_one_single_view_out':omits,'leave_one_view_out_min':min(x['score'] for x in omits),'leave_one_view_out_max':max(x['score'] for x in omits)})
 result={'complete':True,'run':s.RUN,'method':'Recompute exact capture means from upstream frozen individual-view scores, then rescore each complete set after weighting each single-capture view by its retained-cell count and after omitting one single-capture view at a time. Temporal profiles, environment, geography, scaling, covariance scenarios and all other sites remain fixed. These are diagnostics, not alternative optimized sets or perceptual uncertainty intervals.','input_finalists_sha256':sha(s.OUT/'FINALISTS.json'),'upstream_complete_sha256':sha(UP/'COMPLETE.json'),'view_mean_recovery':recovery,'score_tile_bindings':bindings,'sets':results,'code_sha256':sha(__file__)}
 save(s.OUT/'VIEW_SENSITIVITY.json',result);print(json.dumps({'complete':True,'run':s.RUN,'max_mean_error':max(r['max_mean_error'] for r in recovery),'ranges':[(r['baseline'],r['leave_one_view_out_min'],r['leave_one_view_out_max']) for r in results]}))
if __name__=='__main__':main()
