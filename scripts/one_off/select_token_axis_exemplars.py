#!/usr/bin/env python3
"""Select source-balanced region-token axis poles without spatial binning."""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import token_axis_fast_summary as A

OUT=A.OUT/'source_balanced_poles'
POLES=A.POLES
KEEP=16
DISPLAY_RANK=7

def source(stem):
    return re.sub(r'-\d{6}$','',stem.split('__')[-1])

def merge(top,row,score):
    good=np.isfinite(score)
    if not good.any():return top
    s=score[good];r=row[good]
    k=min(KEEP,len(s));ix=np.argpartition(-s,k-1)[:k]
    incoming=[(float(s[j]),int(r[j])) for j in ix]
    return sorted(top+incoming,key=lambda x:(-x[0],x[1]))[:KEEP]

def battery():
    x=merge([] ,np.array([5,6,7]),np.array([1.,3.,2.]))
    assert x==[(3.,6),(2.,7),(1.,5)]
    x=merge(x,np.array([8]),np.array([4.]))
    assert x[0]==(4.,8) and len(x)==4
    OUT.mkdir(exist_ok=True,parents=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=2,
        inputs={str(p):M.sha(p) for p in [Path(__file__),A.OUT/'complete.json']}))
    print('token-axis source pole selection battery PASS 2',flush=True)

def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['inputs']=={str(p):M.sha(p) for p in [Path(__file__),A.OUT/'complete.json']}
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    ct=dict(script_sha256=M.sha(__file__),axis_summary_sha256=M.sha(A.OUT/'complete.json'),
        inventory_sha256=M.sha(B.INDEX/'inventory.json'),poles=POLES,keep=KEEP,
        display_rank=DISPLAY_RANK,scope='One rank-8 regional pole per capture cohort, both signs')
    cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:M.save(cp,ct)
    pos=np.load(A.OUT/'pole_positive.npy',mmap_mode='r')
    neg=np.load(A.OUT/'pole_negative.npy',mmap_mode='r')
    pc=np.load(A.OUT/'pole_positive_cell.npy',mmap_mode='r')
    nc=np.load(A.OUT/'pole_negative_cell.npy',mmap_mode='r')
    ranked={};start=0
    for no,item in enumerate(inv,1):
        end=start+int(item['frames']);src=source(item['stem']);rows=np.arange(start,end)
        for axis in range(POLES):
            for side,arr in [('positive',pos),('negative',neg)]:
                key=(src,axis,side)
                score=np.asarray(arr[start:end,axis],np.float32)
                if side=='negative':score=-score
                ranked[key]=merge(ranked.get(key,[]),rows,score)
        start=end
        if no%250==0:print('pole candidates',no,'/',len(inv),flush=True)
    assert start==B.N
    records=[]
    for (src,axis,side),top in sorted(ranked.items()):
        assert len(top)>DISPLAY_RANK
        value,row=top[DISPLAY_RANK]
        cell=int((pc if side=='positive' else nc)[row,axis])
        assert 0<=cell<64
        records.append(dict(source=src,axis=axis,side=side,
            original_global_index=row,cell=cell,row=cell//8,column=cell%8,
            token_axis_score=value if side=='positive' else -value,
            within_source_rank=DISPLAY_RANK+1))
    path=OUT/'selection.json';M.save(path,dict(rows=records))
    M.save(OUT/'complete.json',dict(complete=True,records=len(records),
        sources=len({x['source'] for x in records}),axes=POLES,
        contract_sha256=M.sha(cp),selection_sha256=M.sha(path)))
    print('source-balanced token-axis pole selection',len(records),flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
