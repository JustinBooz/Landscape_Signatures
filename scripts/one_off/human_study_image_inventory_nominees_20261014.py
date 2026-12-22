#!/usr/bin/env python3
"""Nominate from completed same-image memberships without rediscovering patterns.
Deterministic circular offsets in one hash-permutation of the entire eligible
image population give every image access; no reference bank or semantic leads.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import json,time,hashlib
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from numba import njit
from human_study_full_population_20261014 import ROOT,NAT,h64,extras,sha,save
UP=Path('/media/jubooz/EXTERNAL_2/national_image_structure_20261014')
OUT=ROOT/'outputs/human_study_20261001/image_discovery_reselection_20261014'
DATA=Path('/media/jubooz/EXTERNAL_2/human_study_image_discovery_reselection_20261014')

@njit
def choose(order,offset,aval,bval,captures):
 # Return two distinct captures for each of joint, A-only, B-only and neither.
 result=np.full((4,2),-1,np.int64);count=np.zeros(4,np.int64);scanned=0
 for z in range(len(order)):
  row=order[(offset+z)%len(order)];a=aval[row];b=bval[row]
  role=0 if a and b else (1 if a else (2 if b else 3))
  scanned+=1
  if count[role]>=2:continue
  if count[role]==1 and captures[result[role,0]]==captures[row]:continue
  result[role,count[role]]=row;count[role]+=1
  if count.sum()==8:break
 return result,scanned

def main():
 OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
 complete=json.loads((UP/'COMPLETE.json').read_text());assert complete['complete']
 for r in complete['receipts'].values():assert sha(r['path'])==r['sha256']
 index=pq.read_table(UP/'CANDIDATE_INDEX.parquet').to_pandas();tiles=json.loads((UP/'TILES.json').read_text())
 meta=pq.read_table(UP/'metadata.parquet',columns=['global_index','capture_id','source_code','n_usable','group_id']).to_pandas()
 ids=np.load(NAT/'capture_id.npy');env=np.load(NAT/'env10.npy');source=np.load(NAT/'source.npy');border=np.load(NAT/'border.npz');eligible=border['inside']&(border['border_distance_m']>=1024);ec=np.isfinite(env).all(1)
 lookup=np.full(9945391,-1,np.int32);lookup[ids]=np.arange(len(ids),dtype=np.int32);ci=lookup[meta.capture_id.to_numpy()];assert (ci>=0).all()
 valid=eligible[ci];ok=valid&ec[ci];missing=valid&~ec[ci]
 order=np.flatnonzero(ok);order=order[np.argsort(h64(meta.global_index.to_numpy()[order],202610141),kind='stable')]
 missing_order=np.flatnonzero(missing);missing_order=missing_order[np.argsort(h64(meta.global_index.to_numpy()[missing_order],202610142),kind='stable')]
 config=dict(upstream_complete_sha256=sha(UP/'COMPLETE.json'),candidate_index_sha256=sha(UP/'CANDIDATE_INDEX.parquet'),code_sha256=sha(__file__),candidate_count=len(index),all_supported_images=len(meta),eligible_images=int(valid.sum()),eligible_complete_environment_images=int(ok.sum()),eligible_missing_environment_images=int(missing.sum()),candidate_rule='Each controlled combination, all four roles, first two distinct captures in a seeded hash permutation with pair-specific circular start. Complete and missing environmental strata retained separately. Sampling is a computational budget, not an eligibility boundary or national optimum.',eligibility='Existing Swiss inside and >=1024m border-window screen only; exact final verification pending. No source/support/season/1km separation exclusion.',unit='Same-image membership, with capture IDs retained for complete panoramic place review',minimum_separation_m=0)
 save(OUT/'NOMINATION_REGISTRATION.json',config)
 extra,edges=extras(ids,env,eligible,source);save(DATA/'EXTRA_NOMINATIONS.json',dict(config=config,records=extra,environment_decile_edges=edges))
 # Two unpacked pole arrays at a time, reusing compact upstream masks; no score pass.
 maps={t['tile']:np.load(UP/'bits'/f'{t["tile"]:05d}_t1.npy',mmap_mode='r') for t in tiles}
 def pole(feature):
  result=np.empty(len(meta),bool)
  for t in tiles:result[t['start_row']:t['start_row']+t['rows']]=np.unpackbits(np.ascontiguousarray(maps[t['tile']][feature]).view(np.uint8),bitorder='little')[:t['rows']]
  return result
 checkpoint=OUT/'NOMINEES_PROGRESS.json';records=[]
 if checkpoint.exists():
  d=json.loads(checkpoint.read_text());assert d['config']==config;records=d['records']
 capt=meta.capture_id.to_numpy();gids=meta.global_index.to_numpy();start=time.monotonic()
 for n in range(len(records),len(index)):
  r=index.iloc[n];a=2*int(r.axis_a)+int(r.pole_a=='high');b=2*int(r.axis_b)+int(r.pole_b=='high');av=pole(a);bv=pole(b)
  offset=int(h64([n],202610143)[0]%np.uint64(len(order)));selected,steps=choose(order,offset,av,bv,capt)
  mr=np.full((4,2),-1,np.int64);ms=0
  if len(missing_order):mr,ms=choose(missing_order,int(h64([n],202610144)[0]%np.uint64(len(missing_order))),av,bv,capt)
  rows=[]
  for stratum,arr in [('complete_environment',selected),('missing_environment',mr)]:
   for role,rr in zip(['joint','a_only','b_only','neither'],arr):
    for depth,row in enumerate(rr):
     if row<0:continue
     rows.append(dict(role=role,stratum=stratum,depth=depth,capture_id=int(capt[row]),global_index=int(gids[row]),metadata_row=int(row),source_code=int(meta.source_code.iloc[row]),n_usable=int(meta.n_usable.iloc[row])))
  records.append(dict(pattern_id=r.id,features=[a,b],category=r.category,new_nomination=bool(r.new_nomination),prior_pair=bool(r.prior_pair),roles=rows,permutation_positions_examined=int(steps),missing_positions_examined=int(ms)))
  if (n+1)%50==0 or n+1==len(index):
   save(checkpoint,dict(config=config,complete=n+1==len(index),records=records));print(json.dumps(dict(patterns=n+1,total=len(index),seconds=time.monotonic()-start)),flush=True)
 nominees=sorted({v['capture_id'] for r in records for v in r['roles']}|{cid for r in extra for cid in r['capture_ids']})
 save(OUT/'NOMINEE_CAPTURE_IDS.json',nominees);save(OUT/'NOMINATION_COMPLETE.json',dict(complete=True,patterns=len(records),unique_captures=len(nominees),registration_sha256=sha(OUT/'NOMINATION_REGISTRATION.json'),nominee_records_sha256=sha(checkpoint),upstream_complete_sha256=config['upstream_complete_sha256'],next='Fetch frozen profiles once for nominees, compare complete sets, verify exact finalist photographs and geography. No sets selected yet.'))
if __name__=='__main__':main()
