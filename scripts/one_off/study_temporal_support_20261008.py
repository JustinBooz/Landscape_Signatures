#!/usr/bin/env python3
"""CPU support for temporal candidate discovery: local joins and bounded exact circles."""
import argparse,json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
import study_temporal_candidates_20261008 as M

def fast_pairs(d):
 d=d.loc[d.year.notna()&np.isfinite(d.e)&np.isfinite(d.n)].drop_duplicates(['provider','pano_id','build_id']).reset_index(drop=True)
 if not len(d):return pd.DataFrame()
 xy=d[['e','n']].to_numpy();y=d.year.to_numpy();pv=d.provider.to_numpy();pid=d.pano_id.to_numpy();tree=cKDTree(xy)
 idx=[]
 for i in range(len(d)):
  js=np.array(tree.query_ball_point(xy[i],10),dtype=np.int64)
  js=js[(js>i)&(np.abs(y[js]-y[i])>=2)&~((pv[js]==pv[i])&(pid[js]==pid[i]))]
  for j in js:idx.append((i,j) if y[i]<y[j] else (j,i))
 if not idx:return pd.DataFrame()
 a,b=np.array(idx).T
 q=pd.DataFrame(dict(separation_m=np.linalg.norm(xy[a]-xy[b],axis=1),year_gap=(y[b]-y[a]).astype(int),same_provider=pv[a]==pv[b]))
 q['same_camera_type']=(d.camera_type.iloc[a].to_numpy()==d.camera_type.iloc[b].to_numpy())
 for prefix,ind in [('before',a),('after',b)]:
  for c in ['provider','pano_id','build_id','date','year','month','lat','lon','e','n','camera_type','panorama_url']:
   q[prefix+'_'+c]=d[c].to_numpy()[ind]
 return q

def matching():
 summaries=[]
 for p in sorted((M.OUT/'sites').glob('*/panoramas.parquet')):
  d=pd.read_parquet(p);q=fast_pairs(d);M.save_frame(p.parent/'pairs_v2.parquet',q)
  summaries.append(dict(site=p.parent.name,panoramas=len(d),pairs=len(q),same_provider=int(q.same_provider.sum()) if len(q) else 0))
 M.dump(M.OUT/'matching_summary_v2.json',dict(sites=summaries,script_sha256=M.sha(__file__),status='metadata only'))
 print(json.dumps(summaries,indent=2),flush=True)

def local():
 sites=json.loads((M.OUT/'seeds.json').read_text());xy=np.array([M.TR.transform(s['lon'],s['lat']) for s in sites]);tree=cKDTree(xy)
 source=M.ROOT/'graph_pipeline/outputs_v2_7b/manifest.parquet';stat=source.stat()
 key=dict(path=str(source.resolve()),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,script_sha256=M.sha(__file__),spec_sha256=M.sha(M.SPEC),seeds_sha256=M.sha(M.OUT/'seeds.json'))
 dest=M.OUT/'local';dest.mkdir(exist_ok=True)
 if (dest/'binding.json').exists():assert json.loads((dest/'binding.json').read_text())==key
 else:M.dump(dest/'binding.json',key)
 cols=['global_index','image_uid','source','pano_id','capture_date','lv95_easting','lv95_northing','lat','lon','sample_key','image_type','fov_variant','camera_type']
 chunks=[]
 for i,b in enumerate(pq.ParquetFile(source).iter_batches(batch_size=131072,columns=cols,use_threads=False)):
  p=dest/f'part-{i:04d}.parquet'
  if p.exists():chunks.append(pd.read_parquet(p));continue
  t=b.to_pandas();good=np.isfinite(t.lv95_easting)&np.isfinite(t.lv95_northing);t=t[good].copy()
  dist,near=tree.query(t[['lv95_easting','lv95_northing']].to_numpy(),workers=1)
  t['site']=[sites[j]['site'] for j in near];t=t[dist<=450]
  M.save_frame(p,t);chunks.append(t)
 d=pd.concat(chunks,ignore_index=True);M.save_frame(dest/'held_images.parquet',d)
 stats=d.groupby(['site','source']).agg(rows=('image_uid','size'),panos=('pano_id','nunique')).reset_index()
 M.dump(dest/'DONE.json',dict(inputs=key,rows=len(d),output_sha256=M.sha(dest/'held_images.parquet'),counts=stats.to_dict('records')))
 print(stats.to_string(index=False),flush=True)

def burden():
 sites=json.loads((M.OUT/'seeds.json').read_text());xy=np.array([M.TR.transform(s['lon'],s['lat']) for s in sites]);tree=cKDTree(xy)
 rows=[]
 cols=['footprint_id','geometry_valid','centroid_e','centroid_n','footprint_area_m2','GBAUJ','year_valid','year_period_conflict']
 for p in sorted(M.FOOT.glob('part-*.parquet')):
  d=pq.read_table(p,columns=cols).to_pandas();ok=d.geometry_valid.fillna(False)&np.isfinite(d.centroid_e)&np.isfinite(d.centroid_n);d=d[ok]
  dist,near=tree.query(d[['centroid_e','centroid_n']].to_numpy(),workers=1);d=d[dist<=750].copy();rows.append(d)
 d=pd.concat(rows,ignore_index=True);M.save_frame(M.OUT/'nearby_footprints.parquet',d)
 reports=[]
 for s,point in zip(sites,xy):
  q=d[np.linalg.norm(d[['centroid_e','centroid_n']].to_numpy()-point,axis=1)<=250];ok=M.dated(q)
  reports.append(dict(site=s['site'],radius_m=250,footprints=len(q),total_record_area_m2=float(q.footprint_area_m2.sum()),dated_area_m2=float(q.loc[ok,'footprint_area_m2'].sum()),recent_2010_2026_area_m2=float(q.loc[ok&q.GBAUJ.between(2010,2026),'footprint_area_m2'].sum()),by_exact_year={str(int(y)):float(a) for y,a in q[ok].groupby('GBAUJ').footprint_area_m2.sum().items()}))
 M.dump(M.OUT/'project_burden.json',dict(sites=reports,script_sha256=M.sha(__file__),scope='full record areas within centroid radius; surviving construction, not net change'))
 print('burden done',len(d),'nearby footprints',flush=True)

def battery():
 M.battery()
 for p in sorted((M.OUT/'sites').glob('*/panoramas.parquet')):
  d=pd.read_parquet(p).head(80);a=M.pairs(d);b=fast_pairs(d)
  cols=['before_provider','before_pano_id','after_provider','after_pano_id','separation_m']
  if not len(a):assert not len(b)
  else:pd.testing.assert_frame_equal(a[cols].sort_values(cols).reset_index(drop=True),b[cols].sort_values(cols).reset_index(drop=True),check_dtype=False)
 M.dump(M.OUT/'support_checks.json',dict(passed=True,script_sha256=M.sha(__file__),checks='optimized versus reference matches on all eight bounded provider fixtures'))
 print('PASS fast matching/reference checks',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['battery','matching','local','burden']);a=p.parse_args();globals()[a.stage]()
