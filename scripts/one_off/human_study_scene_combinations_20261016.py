#!/usr/bin/env python3
"""Exact, bounded C alternatives containing an inspected Alpine scene."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['HS_RUN']=''
os.environ['HS_ELIGIBILITY']='T3_quality_vehicle_pano_summer';os.environ['HS_URBAN_PROXY']='built_population_0.9'
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import sys,json,itertools
from pathlib import Path
ROOT=Path('/home/jubooz/landscape_signatures')
sys.path.insert(0,str(ROOT/'v2_data/engineering/human_study_finish_20261014'))
import human_study_database_search_20261014 as s
import numpy as np
from threadpoolctl import threadpool_limits
from human_study_scene_alternatives_20261016 import OUT,DATA,PRIOR
from human_study_reselection_photos_20261013 import write,sha

def main():
 audit=json.loads((PRIOR/'C_EXCHANGE_AUDIT.json').read_text());review=json.loads((OUT/'VISUAL_REVIEW.json').read_text())
 assert sha(Path(audit['source']))==audit['source_sha256'] and review['complete']
 rev={r['capture_id']:r for r in review['records']};prop={r['capture_id']:r for r in audit['records']}
 ids=sorted(rev);base=audit['base'];db=s.Database();a=db.anchors(ids);ix={cid:i for i,cid in enumerate(ids)}
 p,q,e,g,source,year,xy=a
 distance=s.distances(p,q,e,g,p,q,e,g);distance[np.arange(len(distance)),np.arange(len(distance))]=0
 def score(st):
  j=np.r_[[ix[c] for c in st],np.arange(len(ids),len(ids)+4)]
  return float(s.direct(distance[j[:,None],j[None,:]],source[j],year[j]))
 maximum=0
 for r in audit['records']:
  v=score(r['set_capture_ids']);maximum=max(maximum,abs(v-r['score']));assert abs(v-r['score'])<2e-6
 alpine=[c for c in ids if rev[c]['include'] and 'A' in rev[c]['tags']]
 urban_edge=[c for c in ids if rev[c]['include'] and ('U' in rev[c]['tags'] or 'E' in rev[c]['tags']) and 'A' not in rev[c]['tags']]
 states={}
 def consider(st):
  if len(set(st))!=6 or any(not rev[c]['include'] for c in st):return
  tags=[rev[c]['tags'] for c in st]
  if not all(any(t in group for group in tags) for t in ['U','E','A']):return
  key=tuple(st)
  if key not in states:states[key]=dict(capture_ids=st.copy(),score=score(st),changed_slots=[i for i in range(6) if st[i]!=base[i]],alpine_capture_ids=[c for c in st if 'A' in rev[c]['tags']])
 for alpine_id in alpine:
  st=base.copy();slot=prop[alpine_id]['slot'];st[slot]=alpine_id;consider(st)
  for other in urban_edge:
   other_slot=prop[other]['slot']
   if other_slot==slot:continue
   trial=st.copy();trial[other_slot]=other;consider(trial)
 ordered=sorted(states.values(),key=lambda r:(-r['score'],r['capture_ids']))
 # Each preferred-condition scene gets its best evaluated companion. This is an
 # option menu, not a claim that the finite gallery defines national eligibility.
 chosen={}
 for cid in alpine+urban_edge:
  candidates=[r for r in ordered if cid in r['capture_ids']]
  if candidates:
   best=candidates[0];chosen[tuple(best['capture_ids'])]=best
 examples=sorted(chosen.values(),key=lambda r:(-r['score'],r['capture_ids']))
 for i,r in enumerate(examples,1):
  r['id']=f'S{i:02d}';r['score_ratio']=r['score']/audit['base_score'];r['alpine_required']=True
 # 100 nodes only, not a corpus-wide pairwise matrix. Retain exact local data for audit.
 np.savez(DATA/'comparison_kernel.npz',capture_ids=np.array(ids),distance=distance,source=source,year=year,xy=xy)
 write(OUT/'COMBINATIONS.json',dict(complete=True,base=base,base_score=audit['base_score'],reviewed_catalogue=96,alpine_candidates=alpine,urban_edge_candidates=urban_edge,evaluated_complete_sets=len(ordered),examples=examples,all_evaluated=ordered,scalar_parity_max_error=maximum,scalar_parity_checks=96,scope='All retained one-scene C alternatives reviewed. Examples exhaust the defined bounded menu: one Alpine exchange plus zero or one urban/edge exchange in their saved slots. Six single images plus unchanged four approved temporal endpoints. Each shown preferred-condition capture receives its highest-scoring tested companion; duplicates removed. This is not a new nationwide search, global optimum, or final participant panel.',bindings={str(z):sha(z) for z in [PRIOR/'C_EXCHANGE_AUDIT.json',OUT/'VISUAL_REVIEW.json',Path(s.__file__)]}))
 print('COMPLETE',len(ordered),'evaluated;',len(examples),'examples;',len(alpine),'alpine;',maximum,'error',flush=True)

if __name__=='__main__':
 with threadpool_limits(2):main()
