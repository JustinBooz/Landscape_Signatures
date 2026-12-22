#!/usr/bin/env python3
"""One-exchange alternatives for photographic review, not final recommendations."""
import json
import numpy as np
from human_study_image_set_search_20261014 import FastSearch,search,OUT,DATA
from human_study_image_inventory_nominees_20261014 import save
import human_study_image_finalist_photos_20261014 as photos

def main():
 target=OUT/'review_round2';target.mkdir(exist_ok=True)
 s=FastSearch()
 s.scale=np.array(json.loads((OUT/'SET_SEARCH_REGISTRATION_ROUND1.json').read_text())['distance_scaling'])
 seed=[325946,455330,400709,936210,423882,546795]
 state=np.searchsorted(s.ids,seed);assert np.array_equal(s.ids[state],seed)
 s.prepare_distances(state)
 nv=np.load(DATA/'n_views.npy');proposals=[]
 floor=json.loads((OUT/'RANDOM_CALIBRATION.json').read_text())['balanced_floor']
 save(target/'REGISTRATION.json',dict(seed=seed,retained_slots=[0,1],reason='Retain visually inspected urban and built/green edge anchors while exploring alternatives; these are provisional examples, not nationally optimal anchors.',scope='All eligible nominees remain in unrestricted arm; separate >=4-view arm is format sensitivity, not general exclusion.',search='Single exchanges in four remaining slots, top two per objective and arm; not converged whole-set optimization.',coverage_floor=floor,temporal_pairs_preserved=True))
 for slot in range(2,6):
  ranked=[]
  for start in range(0,len(s.pool),512):
   ix=s.pool[start:start+512];states=np.tile(state,(len(ix),1));states[:,slot]=ix;b,c=s.metric(states)
   ranked.extend((int(i),float(bb),float(cc)) for i,bb,cc in zip(ix,b,c) if np.isfinite(bb))
  for arm in ['all_formats','at_least_four_views']:
   eligible=[r for r in ranked if arm=='all_formats' or nv[r[0]]>=4]
   for obj in ['balanced','coverage']:
    rr=eligible if obj=='balanced' else [r for r in eligible if r[1]>=floor]
    rr=sorted(rr,key=lambda r:r[1 if obj=='balanced' else 2],reverse=True)[:2]
    for ix,b,c in rr:
     ids=seed.copy();ids[slot]=int(s.ids[ix]);proposals.append(dict(arm=arm,objective=obj,slot=slot,single_capture_ids=ids,balanced=b,coverage=c))
  save(target/'NUMERICAL_SET_PROPOSALS.json',dict(complete=slot==5,ready_for_recommendation=False,proposals=proposals))
  print('slot',slot,'complete',flush=True)
 photos.OUT=target;photos.PHOTO_DATA=DATA/'review_round2'
 photos.main()

if __name__=='__main__':
 with search.threadpool_limits(4):main()
