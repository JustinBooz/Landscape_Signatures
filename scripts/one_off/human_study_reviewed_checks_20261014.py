#!/usr/bin/env python3
import json,numpy as np
from scipy.stats import spearmanr
from human_study_image_set_search_20261014 import FastSearch,search,OUT,DATA
from human_study_image_inventory_nominees_20261014 import save
from human_study_whole_sets_10_20261013 import information

def main():
 s=FastSearch();s.scale=np.array(json.loads((OUT/'SET_SEARCH_REGISTRATION_ROUND1.json').read_text())['distance_scaling'])
 panels=json.loads((OUT/'whole_sets/GALLERY.json').read_text())['panels'];states=np.searchsorted(s.ids,[[e['capture_id'] for e in p['exposures'][:6]] for p in panels]);b,c=s.metric(states)
 geo=json.loads((OUT/'REVIEWED_GEOGRAPHY.json').read_text());assert geo['complete'];ix=np.searchsorted(s.ids,geo['capture_ids']);s.g[ix]=np.load(geo['path']);new,_=s.metric(states)
 ctx={r['capture_id']:r for r in json.loads((OUT/'reviewed_context/CONTEXT.json').read_text())['sites']};olds={r['capture_id']:r for r in s.old['singles']};out=[]
 for k,(p,st) in enumerate(zip(panels,states)):
  support=[];details=[]
  for cid in s.ids[st]:
   views=ctx[cid]['views'] if cid in ctx else olds[cid]['photos'];cells=[v['n_usable'] for v in views if v['n_usable']>0];support.append(np.mean(cells));details.append(dict(capture_id=int(cid),supported_views=len(cells),cells=cells))
  ii,jj=np.triu_indices(6,1);d=s.dist(st[ii],st[jj])/s.scale;sup=np.abs(np.array(support)[ii]-np.array(support)[jj])/64
  h0=information(d,np.ones((15,1)),np.eye(15));h1=information(d,np.c_[np.ones(15),sup],np.eye(15))
  correlations=[float(spearmanr(d[:,col],sup).statistic) for col in range(4)]
  out.append(dict(option=p['name'],cached_balance=float(b[k]),exact_geo_balance=float(new[k]),absolute_geo_score_change=float(abs(new[k]-b[k])),source_codes=np.unique(s.source[st]).tolist(),source_scope='All six singles and fixed temporal pairs use Apple: no provider mismatch column variation within these sets; no generalization to other providers established.',support=details,single_only_support_sensitivity=dict(dyads=15,without_support_covariate_min_eigenvalue=float(np.linalg.eigvalsh(h0)[0]),with_support_difference_covariate_min_eigenvalue=float(np.linalg.eigvalsh(h1)[0]),distance_support_spearman=correlations,scope='Six singles only, identity precision, intercept versus intercept+mean-retained-cell difference. Descriptive sensitivity, not independent dyads, not causal correction, not the whole-set objective.')))
 save(OUT/'REVIEWED_SET_CHECKS.json',dict(complete=True,records=out,browser_verified=False,browser_reason='Browser URL policy disallows local file URL; no workaround attempted. File bindings and image assets checked separately.'))
 print('CHECKS COMPLETE',flush=True)
if __name__=='__main__':
 with search.threadpool_limits(4):main()
