#!/usr/bin/env python3
"""Inspect provisional photos while national metadata retrieval continues."""
import argparse,json,sys
import study_apple_2021_2026_20261008 as M
import review_study_apple_2021_2026_20261008 as R

parser=argparse.ArgumentParser();parser.add_argument('--name',default='scout');parser.add_argument('--panels',type=int,default=4);args=parser.parse_args()

b=M.pd.read_parquet(M.OUT/'inventory/buildings.parquet');b=b[b.query_eligible].reset_index(drop=True);tree=M.cKDTree(b[['GKODE','GKODN']])
receipts=[]
for line in (M.OUT/'coverage/receipts.jsonl').read_text().splitlines():
 try:receipts.append(json.loads(line))
 except json.JSONDecodeError:pass
receipts={tuple(r['tile']):r for r in receipts if r['status']=='ok'}
targets=[(t,r) for t,r in receipts.items() if r['year_counts'].get('2026',0)>0]
picks=[];cache={};areas=b.GAREA.fillna(0).to_numpy()
def read(t):
 if t not in cache:cache[t]=M.pd.read_parquet(M.OUT/'coverage/parsed'/receipts[t]['parsed_name'])
 return cache[t]
for tile,r in targets:
 a=read(tile);a=a[a.year==2026].drop_duplicates(['date','e','n','camera_type']).reset_index(drop=True)
 bs=[read((tile[0]+dx,tile[1]+dy)) for dx in (-1,0,1) for dy in (-1,0,1) if (tile[0]+dx,tile[1]+dy) in receipts]
 z=M.pd.concat(bs,ignore_index=True);z=z[z.year==2021].drop_duplicates(['date','e','n','camera_type']).reset_index(drop=True)
 links=M.pair_links(z,a,b,tree)
 if links:
  zxy=z[['e','n']].to_numpy();axy=a[['e','n']].to_numpy()
  i,j,ids=max(links,key=lambda r:(float(areas[r[2]].sum()),-float(M.np.linalg.norm(zxy[r[0]]-axy[r[1]]))))
  br,ar=z.iloc[i],a.iloc[j];g=b.iloc[ids].sort_values('GAREA',ascending=False)
  q=dict(municipality=g.iloc[0].GGDENAME,canton=g.iloc[0].GDEKT,ground_area_sum_m2=float(areas[ids].sum()),egids=[int(e) for e in g.EGID],separation_m=float(M.math.hypot(br.e-ar.e,br.n-ar.n)),building_count=len(ids),nearest_building_before_m=float(M.np.hypot(g.GKODE-br.e,g.GKODN-br.n).min()),nearest_building_after_m=float(M.np.hypot(g.GKODE-ar.e,g.GKODN-ar.n).min()))
  q['buildings']=R.plain(g[['EGID','GBAUJ','construction_month','GAREA','GGDENAME','GDEKT','GBEZ','GKODE','GKODN']].to_dict('records'))
  for prefix,d in [('before',br),('after',ar)]:
   for c in M.SCHEMA.names:q[prefix+'_'+c]=R.plain(d[c])
  picks.append(q)
 if len(cache)>128:cache.clear()
chosen=[]
for q in sorted(picks,key=lambda q:(-q['ground_area_sum_m2'],q['separation_m'])):
 if any(M.math.hypot(q['after_e']-r['after_e'],q['after_n']-r['after_n'])<1500 for r in chosen):continue
 q['rank']=len(chosen)+1;chosen.append(q)
 if len(chosen)>=args.panels:break
R.OUT=M.OUT/args.name;R.OUT.mkdir(exist_ok=True)
M.dump(R.OUT/'SUMMARY.json',dict(panels=chosen,completed_tiles_at_scout=len(receipts),scope='Provisional photo feasibility from completed tiles only; not national ranking or final site selection'))
print([(q['municipality'],q['ground_area_sum_m2'],q['separation_m']) for q in chosen],flush=True)
R.photos()
