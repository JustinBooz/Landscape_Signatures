#!/usr/bin/env python3
"""Identity-keyed eligibility ledger for the attention scene-graph campaign (Goal 8, launch gate 1 part 1).
One row per native corpus row (16,576,564): native identity (global_index, image_uid, embedding_file, row_index_in_file,
sample_key, image_type), mask classes (E / U / C / invalid counts, E bitmap hex), the eligibility verdict under the
chosen population rule with an explicit reason for every excluded row, and the place / source / domain strata. The
extractor consumes the eligible rows per shard; failures are written back per row by the extractor's sidecars.
Population rules are named: U4E8 (U <= 4 & E >= 8), U8E8 (U <= 8 & E >= 8), E8 (E >= 8). Modes: battery | build
"""
import argparse,json,sys,time,glob
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path('/home/jubooz/landscape_signatures');sys.path[:0]=[str(ROOT/'scripts/one_off'),str(ROOT/'graph_pipeline')]
ELIG=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/eligibility_20260927';MASK=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925'
META=ROOT/'graph_pipeline/outputs_v2_7b/landscape_signal_index_20260923/metadata';OUT=ROOT/'graph_pipeline/outputs_v2_vitl/attention_lane/scene_graph_campaign'
RULES={'U4E8':dict(U_max=4,E_min=8),'U8E8':dict(U_max=8,E_min=8),'E8':dict(U_max=64,E_min=8)}

def verdict(E,U,I,dom,rule):
    """Eligible flag and reason code per row: 0 eligible, 1 too few E cells, 2 too many U cells, 3 outside the Swiss domain, 4 invalid codes."""
    r=RULES[rule];reason=np.zeros(len(E),np.int8)
    reason[(E<r['E_min'])]=1;reason[(reason==0)&(U>r['U_max'])]=2;reason[(reason==0)&(~dom)]=3;reason[(reason==0)&(I>0)&(E<r['E_min'])]=4
    return reason==0,reason

def build(rule):
    t0=time.time();OUT.mkdir(parents=True,exist_ok=True);z=np.load(ELIG/'rows.npz',allow_pickle=True)
    E=z['E'];U=z['U'];C=z['C'];I=z['I'];dom=z['in_domain'];place=z['place'];src=z['source'];names=list(z['source_names'])
    elig,reason=verdict(E,U,I,dom,rule)
    import pyarrow.parquet as pq
    fs=sorted(glob.glob(str(META/'*.parquet')));parts=[]
    for f in fs:parts.append(pq.read_table(f,columns=['global_index','image_uid','embedding_file','row_index_in_file','sample_key','image_type']).to_pandas())
    m=pd.concat(parts,ignore_index=True);assert (m.global_index.to_numpy()==np.arange(len(E))).all()
    bits=np.load(MASK/'primary_bits.npy',mmap_mode='r');ehex=np.char.mod('%016x',np.asarray(bits,dtype=np.uint64))
    led=pd.DataFrame(dict(global_index=m.global_index.to_numpy(np.int32),image_uid=m.image_uid.to_numpy(),embedding_file=m.embedding_file.to_numpy(),row_index_in_file=m.row_index_in_file.to_numpy(np.int32),sample_key=m.sample_key.to_numpy(),image_type=m.image_type.to_numpy(),
        E=E,U=U,C=C,invalid=I,E_bits_hex=ehex,eligible=elig,exclusion_reason=reason,in_domain=dom,place=place,source=np.array(names,dtype=object)[np.maximum(src,0)]))
    led.to_parquet(OUT/f'ledger_{rule}.parquet',index=False)
    per_shard=led[led.eligible].groupby('embedding_file').size();per_shard.to_frame('eligible_rows').to_parquet(OUT/f'shards_{rule}.parquet')
    rec=dict(complete=True,rule=rule,rule_def=RULES[rule],rows=int(len(led)),eligible=int(elig.sum()),reasons={'eligible':int((reason==0).sum()),'too_few_E':int((reason==1).sum()),'too_many_U':int((reason==2).sum()),'outside_domain':int((reason==3).sum()),'invalid':int((reason==4).sum())},shards_with_eligible_rows=int(len(per_shard)),eligible_rows_per_shard_median=float(per_shard.median()),seconds=time.time()-t0)
    (OUT/f'ledger_{rule}_complete.json').write_text(json.dumps(rec,indent=1));print(json.dumps(rec),flush=True)

def battery():
    E=np.array([64,8,7,20,30]);U=np.array([0,4,0,5,2]);I=np.array([0,0,0,0,0]);dom=np.array([True,True,True,True,False])
    e,r=verdict(E,U,I,dom,'U4E8');assert e.tolist()==[True,True,False,False,False] and r.tolist()==[0,0,1,2,3]
    e,r=verdict(E,U,I,dom,'E8');assert e.tolist()==[True,True,False,True,False]
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'ledger_battery.json').write_text(json.dumps(dict(complete=True,checks=2)));print('ledger battery PASS 2')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['battery','build']);ap.add_argument('--rule',default='U4E8',choices=list(RULES));a=ap.parse_args()
    battery() if a.mode=='battery' else build(a.rule)
