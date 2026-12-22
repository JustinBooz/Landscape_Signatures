#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np,pyarrow.parquet as pq
from human_study_image_inventory_nominees_20261014 import OUT,save
UP=Path('/media/jubooz/EXTERNAL_2/national_image_structure_20261014')
def main():
 panels=json.loads((OUT/'whole_sets/GALLERY.json').read_text())['panels'];ids={e['capture_id'] for p in panels for e in p['exposures'][:6]}
 ctx={r['capture_id']:r['views'] for r in json.loads((OUT/'reviewed_context/CONTEXT.json').read_text())['sites']}
 old=json.loads((OUT.parent/'urban_revision_20261014/assets/ASSETS.json').read_text());ctx.update({r['capture_id']:r['photos'] for r in old['singles'] if r['capture_id'] not in ctx})
 views=[dict(capture_id=cid,global_index=v['global_index'],n_usable=v['n_usable']) for cid in sorted(ids) for v in ctx[cid] if v['n_usable']>0]
 g=pq.read_table(UP/'metadata.parquet',columns=['global_index']).column(0).to_numpy();assert np.all(g[1:]>g[:-1]);gids=np.array([v['global_index'] for v in views]);rows=np.searchsorted(g,gids);assert np.array_equal(g[rows],gids)
 thresholds=np.zeros((len(views),4224),bool);tiles=json.loads((UP/'TILES.json').read_text())
 for t in tiles:
  mask=(rows>=t['start_row'])&(rows<t['start_row']+t['rows'])
  if not mask.any():continue
  bits=np.load(UP/'bits'/f'{t["tile"]:05d}_t1.npy',mmap_mode='r')
  for idx in np.flatnonzero(mask):
   r=int(rows[idx]-t['start_row']);thresholds[idx]=((bits[:,r//64]>>np.uint64(r%64))&np.uint64(1)).astype(bool)
 index=pq.read_table(UP/'CANDIDATE_INDEX.parquet').to_pandas();a=2*index.axis_a.to_numpy()+index.pole_a.eq('high').to_numpy();b=2*index.axis_b.to_numpy()+index.pole_b.eq('high').to_numpy();av=thresholds[:,a];bv=thresholds[:,b];role=np.where(av&bv,0,np.where(av,1,np.where(bv,2,3)))
 names=['joint','a_only','b_only','neither'];records=[]
 for panel in panels:
  cids=[e['capture_id'] for e in panel['exposures'][:6]];ix=[i for i,v in enumerate(views) if v['capture_id'] in cids];candidates=[]
  for k,r in index.iterrows():
   groups={name:sorted({views[i]['capture_id'] for i in ix if role[i,k]==v}) for v,name in enumerate(names)}
   # At least three different physical captures instantiate joint / A-only / B-only.
   triples=[(x,y,z) for x in groups['joint'] for y in groups['a_only'] for z in groups['b_only'] if len({x,y,z})==3]
   if triples and r.category=='residual_tail_dependence':
    x,y,z=min(triples);evidence=[next(dict(views[i],role=names[v]) for i in ix if views[i]['capture_id']==cid and role[i,k]==v) for v,cid in enumerate([x,y,z])]
    candidates.append(dict(pattern_id=r.id,axis_a=int(r.axis_a),pole_a=r.pole_a,axis_b=int(r.axis_b),pole_b=r.pole_b,example_exact_views=evidence,scope='Different exact views at three distinct selected captures; not a claim that every view or the panorama has this role.'))
  records.append(dict(option=panel['name'],supported_constituent_contrast_count=len(candidates),contrasts=candidates))
 save(OUT/'SELECTED_PATTERN_CONTRASTS.json',dict(complete=True,views=views,all_controlled_patterns=len(index),records=records,scope='Post-selection descriptive audit of exact image memberships. Does not independently validate selected sets or certify landscape meaning.'))
 print([(r['option'],r['supported_constituent_contrast_count']) for r in records],flush=True)
if __name__=='__main__':main()
