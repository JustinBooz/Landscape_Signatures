#!/usr/bin/env python3
"""Same photographic engine, frozen closer-view metadata alternatives."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import audit_full_capture_photographic_overlap as core

ROOT=Path(__file__).resolve().parents[2]
SOURCE=core.INPUT/'viewpoint_sensitivity'
core.OUT=core.INPUT/'photographic_overlap_closer'
core.CONFIG=dict(core.CONFIG,selection='All 64 frozen metadata alternatives, same original creator-disjoint panel')
original_code_key=core.code_key

def code_key():
 return core.digest([original_code_key(),core.identity(__file__,True),core.identity(ROOT/'v2/closer_view_photographic_comparison_20260924.md',True)])
core.code_key=code_key

def prepare():
 source=SOURCE/'alternatives.parquet';done=json.loads((SOURCE/'complete.json').read_text())
 assert done['complete'] and core.identity(source,True)['sha256']==done['output_sha256']
 r=pd.read_parquet(source);assert len(r)==64 and r.alternative_found.all() and r.rectangle_id.is_unique
 r=r.rename(columns={'pc':'global_index_c_p','pd':'global_index_d_p','qc':'global_index_c_q','qd':'global_index_d_q'})
 d=pd.read_parquet(core.INPUT/'observations.parquet');assert d.global_index.is_unique
 cols=['global_index_c_p','global_index_d_p','global_index_c_q','global_index_d_q'];wanted=sorted(set(r[cols].to_numpy().ravel().tolist()));assert len(wanted)==256
 selected=d.loc[d.global_index.isin(wanted)].copy();ref=selected.set_index('global_index');used=set()
 for row in r.itertuples():
  a=ref.loc[[getattr(row,c) for c in cols]];creators=set(a.creator_id);assert len(creators)==2 and not creators&used;used|=creators
  assert a.physical_id_u64.nunique()==4
  assert a.sequence_id.iloc[0]==a.sequence_id.iloc[2] and a.sequence_id.iloc[1]==a.sequence_id.iloc[3]
 selected['physical_image_id']=selected.physical_id_u64.astype(str)
 selected['captured_at']=selected.captured_at_ms
 selected['capture_date']=pd.to_datetime(selected.captured_at_ms,unit='ms',utc=True).astype(str)
 selected['compass_angle']=selected.heading_normalized_deg
 meta=[]
 for batch in sorted({g//131072 for g in wanted}):
  f=pd.read_parquet(core.BASE/'landscape_signal_index_20260923/metadata'/f'{batch:04d}.parquet',columns=['global_index','image_uid','embedding_file','row_index_in_file','sample_key','image_type']);meta.append(f.loc[f.global_index.isin(wanted)])
 selected=selected.merge(pd.concat(meta,ignore_index=True),on=['global_index','image_uid'],validate='one_to_one').sort_values('global_index').reset_index(drop=True)
 assert len(selected)==256
 key=core.digest([code_key(),core.identity(source,True),core.identity(core.INPUT/'observations.parquet',True),core.identity(core.corpus_tars.INDEX,True)])
 core.OUT.mkdir(exist_ok=True);prior=core.OUT/'selection.done.json'
 if prior.exists():assert json.loads(prior.read_text())['key']==key,'Generation drift'
 r.to_parquet(core.OUT/'rectangles.parquet',index=False);selected.to_parquet(core.OUT/'selected.parquet',index=False)
 core.write_json(prior,dict(key=key,code_key=code_key(),config=core.CONFIG,rectangles=64,unique_images=256,unique_creators=len(used),standing='closer metadata candidates; no view or independence certification'))
 return key,r,selected
core.prepare=prepare

if __name__=='__main__':
 stage=sys.argv[1]
 if stage=='battery':core.battery()
 elif stage=='prepare':prepare()
 elif stage=='run':
  # Verify prerequisite products, not merely service inactivity.
  p=core.INPUT/'photographic_overlap/complete.json';r=json.loads(p.read_text())
  assert r['rectangles']==64 and r['images_selected']==256
  for product in r['products']:
   assert core.identity(product['path'],True)==product
  core.run(2)
 else:raise ValueError(stage)
