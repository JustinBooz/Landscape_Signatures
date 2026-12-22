#!/usr/bin/env python3
"""Expand numerical review alternatives while preserving the first menu and rankings."""
import json,shutil,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/one_off'))
from build_study_model_options_20261009 import load,dump,sha

def singles():
 c,r,out,s=load()
 if (out/'MENU_EXPANDED.json').exists():return
 archive=out/'menu_v1';archive.mkdir(exist_ok=True)
 for name in ['coverage_options.parquet','review_options.parquet','option_canonical_metadata.parquet','option_metadata_r512.parquet','option_metadata_r1024.parquet','option_metadata_r2048.parquet','option_metadata_receipt.json','metadata_option_receipt.json']:
  if (out/name).exists():shutil.copyfile(out/name,archive/name)
 shutil.copyfile(out/'coverage/OPTIONS.json',archive/'coverage_OPTIONS.json')
 old=pd.read_parquet(out/'review_options.parquet');full=pd.read_parquet(out/'all_geographic_review_alternatives.parquet')
 frame=pq.read_table(r/'release/places/capture_locations.parquet',columns=['capture_id','capture_e','capture_n','source_code','year','season','n_supported_views']).to_pandas().set_index('capture_id')
 options=[]
 for group,q in full.groupby('coverage_group'):
  chosen=[]
  for row in q.sort_values(['distance_to_prototype','capture_id']).to_dict('records'):
   cid=int(row['capture_id']);xy=frame.loc[cid,['capture_e','capture_n']].to_numpy(float)
   if chosen and np.min(np.linalg.norm(np.array(chosen)-xy,axis=1))<1000:continue
   chosen.append(xy);options.append(dict(**row,option_number=len(chosen),reason='nearest model profile in a different review location'))
   if len(chosen)==16:break
 coverage=pd.DataFrame(options).merge(frame.reset_index(),on='capture_id',validate='many_to_one');coverage.to_parquet(out/'coverage_options.parquet',index=False)
 metadata=old[old.reason.ne('nearest model profile in a different review location')]
 combined=pd.concat([coverage,metadata],ignore_index=True,sort=False);assert set(old.capture_id)<=set(combined.capture_id)
 combined.to_parquet(out/'review_options.parquet',index=False)
 receipt=json.loads((out/'coverage/OPTIONS.json').read_text());receipt['review_options']=len(coverage);receipt['display_rule']=receipt['display_rule'].replace('eight options','sixteen options');receipt['expanded_menu_code_sha256']=sha(__file__);dump(out/'coverage/OPTIONS.json',receipt)
 for p in [out/'option_metadata_receipt.json',out/'option_view_receipt.json',out/'single_photo_receipt.json',out/'option_profile_receipt.json']:
  if p.exists():p.replace(archive/p.name)
 dump(out/'MENU_EXPANDED.json',dict(prior_single_locations=int(old.capture_id.nunique()),single_locations=int(combined.capture_id.nunique()),coverage_options=len(coverage),metadata_option_rows=len(metadata),all_prior_options_retained=True,source_ranking_sha256=sha(out/'all_geographic_review_alternatives.parquet'),code_sha256=sha(__file__)))
 print('Expanded single-image locations',combined.capture_id.nunique(),flush=True)

def temporal():
 c,r,out,s=load();t=out/'temporal_places'
 if (t/'MENU_EXPANDED.json').exists():return
 archive=t/'menu_v1';archive.mkdir(exist_ok=True)
 for name in ['review_options.parquet','review_pairs.parquet','review_photo_scope.json','review_photos.json','RANKED.json','INDEPENDENT_REVIEW_VERIFICATION.json']:
  if (t/name).exists():shutil.copyfile(t/name,archive/name)
 allp=pd.read_parquet(t/'all_ranked_locations.parquet');old=pd.read_parquet(t/'review_options.parquet');count_q=float(allp.building_count.quantile(.75));options=[]
 for group,q in allp.groupby('review_group'):
  for reason,z,num in [('nearest place profiles',q,12),('larger registered projects',q[q.building_area_percentile>=.75],12),('smaller registered projects',q[q.building_area_percentile<=.25],8),('upper-quartile associated-building counts',q[q.building_count>=count_q],8)]:
   chosen=[]
   for row in z.sort_values(['distance_to_place_prototype','endpoint_id']).to_dict('records'):
    xy=np.array([row['e'],row['n']]);
    if chosen and np.min(np.linalg.norm(np.array(chosen)-xy,axis=1))<1000:continue
    chosen.append(xy);options.append(dict(**row,option_reason=reason,option_number=len(chosen)))
    if len(chosen)==num:break
 result=pd.DataFrame(options);assert set(old.endpoint_id)<=set(result.endpoint_id);result.to_parquet(t/'review_options.parquet',index=False)
 report=json.loads((t/'RANKED.json').read_text());report['option_rows']=len(result);report['unique_review_locations']=int(result.endpoint_id.nunique());report['display_rule']='12 nearest profiles and 12 upper-area-quartile alternatives per group, plus 8 lower-area-quartile and 8 upper-building-count-quartile alternatives; >=1km within each review list. All prior options and complete rankings retained.';report['building_count_upper_quartile']=count_q;dump(t/'RANKED.json',report)
 dump(t/'MENU_EXPANDED.json',dict(prior_temporal_locations=int(old.endpoint_id.nunique()),temporal_locations=int(result.endpoint_id.nunique()),nomination_rows=len(result),all_prior_options_retained=True,building_count_upper_quartile=count_q,source_rankings_sha256=sha(t/'all_ranked_locations.parquet'),code_sha256=sha(__file__)))
 print('Expanded temporal locations',result.endpoint_id.nunique(),flush=True)
if __name__=='__main__':singles();temporal()
