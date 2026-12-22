#!/usr/bin/env python3
"""Evaluate reviewed complete sets and explicit nomination sensitivity; no new fit."""
import itertools,json
import numpy as np
from human_study_image_set_search_20261014 import FastSearch,search,OUT,DATA
from human_study_image_inventory_nominees_20261014 import save

def main():
 s=FastSearch();s.scale=np.array(json.loads((OUT/'SET_SEARCH_REGISTRATION_ROUND1.json').read_text())['distance_scaling'])
 anchors=[325946,355548,400709]
 candidates=[68991,247677,284392,375889,423882,455330,936210,125063,263116]
 sets=[anchors+list(c) for c in itertools.combinations(candidates,3)]
 rows=np.searchsorted(s.ids,np.array(sets));assert np.array_equal(s.ids[rows],sets)
 b,c=s.metric(rows)
 values=[dict(single_capture_ids=ss,balanced=float(bb),coverage=float(cc)) for ss,bb,cc in zip(sets,b,c)]
 # These alternatives answer explicit comparative purposes, not ecological class claims.
 groups=[('LOWLAND','Urban/periurban, woodland and cultivated or industrial lowland contrasts',lambda x:247677 not in x and 375889 not in x),('LAKE','Urban/periurban and woodland with a lowland lake contrast',lambda x:125063 in x and 247677 not in x),('ALPINE','Urban/periurban and woodland with alpine reservoir/rock contrast',lambda x:247677 in x)]
 chosen=[]
 for name,reason,test in groups:
  valid=[r for r in values if test(r['single_capture_ids'])]
  frontier=[r for r in valid if not any(t['balanced']>=r['balanced'] and t['coverage']>=r['coverage'] and (t['balanced']>r['balanced'] or t['coverage']>r['coverage']) for t in valid)]
  chosen.append(dict(option=name,purpose=reason,maximum_balance=max(valid,key=lambda r:r['balanced']),maximum_environment_range=max(valid,key=lambda r:r['coverage']),pareto=frontier))
 oldsets=[[20016,36842,84876,125063,151455,263116],[90751,36842,84876,125063,355548,263116],[197716,84876,125063,355548,151455,263116]]
 ob,oc=s.metric(np.searchsorted(s.ids,oldsets))
 save(OUT/'REVIEWED_SET_COMPARISON.json',dict(complete=True,recommendations_complete=False,anchors=anchors,anchor_scope='Purposive photo-reviewed urban, previously accepted periurban and woodland examples; not optimal national anchors',candidate_pool=candidates,all_reviewed_combinations=values,options=chosen,old_comparators=[dict(ids=ss,balanced=float(bb),coverage=float(cc)) for ss,bb,cc in zip(oldsets,ob,oc)],limitations=['Photographic and field feasibility review reduces the pool; this is not all-population optimization','Coverage is mean percentile range, not representativeness','Panorama imagery is newly retrieved presentation, frozen original scores unchanged']))
 # Depth-one pool includes the same environmental/comparator extras, changing only pattern depth.
 rec=json.loads((OUT/'NOMINEES_PROGRESS.json').read_text())['records'];extra=json.loads((DATA/'EXTRA_NOMINATIONS.json').read_text())['records']
 depth1={v['capture_id'] for r in rec for v in r['roles'] if v['depth']==0};depth1.update(i for r in extra for i in r['capture_ids'])
 st=np.searchsorted(s.ids,[325946,455330,400709,936210,423882,546795]);s.prepare_distances(st);sens=[]
 for slot in range(2,6):
  best={k:(-1,None) for k in ['depth1','depth2']}
  for start in range(0,len(s.pool),512):
   ix=s.pool[start:start+512];states=np.tile(st,(len(ix),1));states[:,slot]=ix;bb,cc=s.metric(states)
   for k in best:
    valid=np.isfinite(bb)&(np.isin(s.ids[ix],list(depth1)) if k=='depth1' else True)
    if valid.any():
     jj=np.flatnonzero(valid)[np.argmax(bb[valid])]
     if bb[jj]>best[k][0]:best[k]=(float(bb[jj]),int(s.ids[ix[jj]]))
  sens.append(dict(slot=slot,best=best))
 save(OUT/'NOMINATION_DEPTH_SENSITIVITY.json',dict(complete=True,depth1_captures=len(depth1),depth2_captures=len(s.ids),conditional_single_exchange=sens,scope='Numerical best one-exchange scores around the same reviewed seed, remaining four slots; not whole-search or photographic equivalence'))
 print('COMPLETE reviewed combinations',len(values),flush=True)
if __name__=='__main__':
 with search.threadpool_limits(4):main()
