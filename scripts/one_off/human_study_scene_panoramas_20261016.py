#!/usr/bin/env python3
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['STUDY_PANORAMA_OUT']='/media/jubooz/EXTERNAL_2/human_study_scene_alternatives_20261016/panoramas'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import json,concurrent.futures as cf
from pathlib import Path
import acquire_study_scene_panoramas_20261009 as A
from human_study_scene_alternatives_20261016 import OUT
exact=json.loads((OUT/'EXACT_METADATA.json').read_text());rows=[]
for cid,views in exact.items():
 v=views[0]
 if v['source']=='apple':rows.append(dict(capture_id=cid,**{k:v[k] for k in ['source','pano_id','lat','lon','capture_date']}))
done=[]
with cf.ThreadPoolExecutor(2) as pool:
 for result in pool.map(A.fetch,rows):
  done.append(result);print(result['location_id'],result['ready'],result.get('reason'),flush=True)
(OUT/'PANORAMAS.json').write_text(json.dumps(dict(complete=True,records=done,requested=len(rows),ready=sum(r['ready'] for r in done),scope='Exact Apple source panoramas only. Google scenes retain their four scored originals; no nearby substitution.'),indent=2))
