#!/usr/bin/env python3
"""Descriptive paired diagnostics, without an overlap or semantic admission threshold."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_7b/landscape_content_separation_20260923/full_capture_crossings_20260924'
ROLES=['same_place_cross_capture','same_capture_different_place','cross_capture_different_place']
METRICS=['reciprocal_matches','homography_inliers','homography_min_hull','fundamental_inliers','fundamental_min_hull']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def expand(records,arm):
 rows=[]
 for r in records:
  values={m:np.nan for m in METRICS}
  if r['status']=='analysed':
   values={'reciprocal_matches':r['reciprocal_ratio_matches']}
   for model in ['homography','fundamental']:
    values[model+'_inliers']=r[model]['inliers']
    values[model+'_min_hull']=min(r[model]['support_a']['hull_area_fraction'],r[model]['support_b']['hull_area_fraction'])
  for role in r['roles']:
   rows.append(dict(arm=arm,rectangle_id=role['rectangle_id'],role=role['role'],a=r['a'],b=r['b'],status=r['status'],**values))
 result=pd.DataFrame(rows)
 assert not result.duplicated(['rectangle_id','role','a','b']).any()
 return result

def aggregate(d):
 rows=[]
 for (arm,rid,role),g in d.groupby(['arm','rectangle_id','role'],sort=True):
  assert len(g)==2,'Expected exactly two pairs per role per rectangle'
  valid=(g.status=='analysed').all()
  rows.append(dict(arm=arm,rectangle_id=int(rid),role=role,all_pairs_observed=bool(valid),**{m:float(g[m].mean()) if valid else np.nan for m in METRICS}))
 return pd.DataFrame(rows)

def battery():
 r={'status':'analysed','a':1,'b':2,'reciprocal_ratio_matches':10,'roles':[{'rectangle_id':0,'role':ROLES[0]}]}
 for model in ['homography','fundamental']:r[model]={'inliers':8,'support_a':{'hull_area_fraction':.2},'support_b':{'hull_area_fraction':.1}}
 q=dict(r,a=3,b=4);d=expand([r,q],'original');a=aggregate(d);assert a.homography_min_hull.iloc[0]==.1 and a.reciprocal_matches.iloc[0]==10
 q=dict(q,status='image_missing');a=aggregate(expand([r,q],'original'));assert not a.all_pairs_observed.iloc[0] and pd.isna(a.reciprocal_matches.iloc[0])
 try:expand([r,r],'original')
 except AssertionError:pass
 else:raise AssertionError('duplicate pair accepted')

def main():
 battery()
 if '--battery' in sys.argv:print('PASS: minimum spatial support, balanced role aggregation, missingness preservation, duplicate refusal');return
 frames=[];inputs={}
 for arm,folder in [('original','photographic_overlap'),('closer','photographic_overlap_closer')]:
  p=BASE/folder;receipt=json.loads((p/'complete.json').read_text())
  assert receipt['rectangles']==64 and receipt['images_selected']==256
  for item in receipt['products']:assert sha(Path(item['path']))==item['sha256']
  inputs[arm]={'receipt':sha(p/'complete.json'),'pairs':sha(p/'pairs.json')}
  frames.append(expand(json.loads((p/'pairs.json').read_text()),arm))
 d=pd.concat(frames,ignore_index=True);a=aggregate(d)
 assert set(a.rectangle_id)==set(range(64)) and len(a)==64*3*2
 left=a[a.arm=='original'].drop(columns='arm');right=a[a.arm=='closer'].drop(columns='arm')
 paired=left.merge(right,on=['rectangle_id','role'],suffixes=('_original','_closer'),validate='one_to_one')
 paired['both_observed']=paired.all_pairs_observed_original & paired.all_pairs_observed_closer
 summary={}
 for role,g in paired.groupby('role'):
  ok=g[g.both_observed];item={'rectangles':len(g),'complete_paired_rectangles':len(ok),'metrics':{}}
  for m in METRICS:
   x=ok[m+'_original'].to_numpy();y=ok[m+'_closer'].to_numpy()
   item['metrics'][m]={'median_original':float(np.median(x)) if len(x) else None,'median_closer':float(np.median(y)) if len(y) else None,'median_paired_difference':float(np.median(y-x)) if len(x) else None,'increased':int((y>x).sum()),'equal':int((y==x).sum()),'decreased':int((y<x).sum())}
  summary[role]=item
 out=BASE/'photographic_comparison';out.mkdir(exist_ok=True)
 d.to_parquet(out/'all_pair_roles.parquet',index=False);paired.to_parquet(out/'paired_rectangle_roles.parquet',index=False)
 report={'complete':True,'inputs':inputs,'script_sha256':sha(Path(__file__)),'spec_sha256':sha(ROOT/'v2/photographic_overlap_summary_20260924.md'),'roles':summary,'scope':'Descriptive paired candidate-view diagnostics. No threshold, semantic label, independence certification or significance test. Missing images are not zero-match observations.','outputs':{f:sha(out/f) for f in ['all_pair_roles.parquet','paired_rectangle_roles.parquet']}}
 (out/'complete.tmp.json').write_text(json.dumps(report,indent=2)+'\n');(out/'complete.tmp.json').replace(out/'complete.json');print(json.dumps(report),flush=True)
if __name__=='__main__':main()
