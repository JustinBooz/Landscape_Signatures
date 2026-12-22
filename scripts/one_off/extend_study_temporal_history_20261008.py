#!/usr/bin/env python3
"""Join held identities, resolve local Google IDs, and record interval construction support."""
import json
import numpy as np
import pandas as pd
import study_temporal_candidates_20261008 as M
import study_temporal_support_20261008 as S

def main():
 held=pd.read_parquet(M.OUT/'local/held_images.parquet');foot=pd.read_parquet(M.OUT/'nearby_footprints.parquet')
 summary=[];s=M.Session();s.headers.update(M.HEADERS)
 for file in sorted((M.OUT/'sites').glob('*/panoramas.parquet')):
  name=file.parent.name;dest=M.OUT/'enriched_sites'/name;dest.mkdir(parents=True,exist_ok=True)
  base=pd.read_parquet(file);hs=held[held.site==name];rows=[];errors=[]
  existing=set(zip(base.provider,base.pano_id))
  for r in hs[hs.source=='google'].drop_duplicates('pano_id').itertuples():
   if ('google',r.pano_id) in existing:continue
   try:
    p=M.history(s,r.pano_id)
    if p:rows.append(M.pano_record(p,'google'))
    else:errors.append(dict(pano_id=r.pano_id,stage='held_id_live_lookup',status='unresolved; local crops retained'))
   except Exception as ex:errors.append(dict(pano_id=r.pano_id,error=str(ex)))
  if rows:base=pd.concat([base,pd.DataFrame(rows)],ignore_index=True).drop_duplicates(['provider','pano_id','build_id'])
  hc=hs.groupby(['source','pano_id']).size().to_dict();base['held_image_rows']=[hc.get((p,i),0) for p,i in zip(base.provider,base.pano_id)]
  base['archive_status']=np.where(base.held_image_rows>0,'exact_provider_id_held','not_held_under_this_id')
  M.save_frame(dest/'panoramas.parquet',base);pairs=S.fast_pairs(base)
  if len(pairs):
   for prefix in ['before','after']:
    pairs[prefix+'_held_image_rows']=[hc.get((p,i),0) for p,i in zip(pairs[prefix+'_provider'],pairs[prefix+'_pano_id'])]
   xy=foot[['centroid_e','centroid_n']].to_numpy();ok=M.dated(foot).to_numpy();years=foot.GBAUJ.to_numpy();area=foot.footprint_area_m2.to_numpy()
   cache={};stats=[]
   for row in pairs.itertuples():
    key=(row.before_e,row.before_n,int(row.before_year),int(row.after_year))
    if key not in cache:
     vals={};dist=np.linalg.norm(xy-[row.before_e,row.before_n],axis=1)
     for radius in [100,250]:
      within=dist<=radius;total=area[within].sum();known=area[within&ok].sum();interval=area[within&ok&(years>row.before_year)&(years<row.after_year)].sum()
      vals.update({f'total_record_area_r{radius}':float(total),f'dated_record_area_r{radius}':float(known),f'interval_record_area_r{radius}':float(interval),f'interval_share_total_r{radius}':float(interval/total) if total>0 else np.nan,f'exact_year_coverage_r{radius}':float(known/total) if total>0 else np.nan})
     cache[key]=vals
    stats.append(cache[key])
   pairs=pd.concat([pairs,pd.DataFrame(stats)],axis=1)
   pairs=pairs.sort_values(['interval_record_area_r100','separation_m'],ascending=[False,True]).reset_index(drop=True)
  M.save_frame(dest/'pairs.parquet',pairs)
  report=dict(site=name,panoramas=len(base),additional_google_records=len(rows),pairs=len(pairs),errors=errors,
   construction_scope='surviving full-record areas by centroid within exact circle; exact registry years strictly between capture years; not net change',
   inputs={str(p):M.sha(p) for p in [file,M.OUT/'local/held_images.parquet',M.OUT/'nearby_footprints.parquet']},script_sha256=M.sha(__file__),pairs_sha256=M.sha(dest/'pairs.parquet'))
  M.dump(dest/'DONE.json',report);summary.append(report);print(name,'added',len(rows),'pairs',len(pairs),'errors',len(errors),flush=True)
 M.dump(M.OUT/'enriched_summary.json',summary)

if __name__=='__main__':main()
