#!/usr/bin/env python3
"""Deterministic regional mass dominance mask; no labels or text inputs."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_part_evidence_ledger as L

OUT=ROOT/'graph_pipeline/outputs_v2_vitl_exterior_mask_v1_20260925'
SPEC=ROOT/'v2/exterior_mask_v1_20260925.md'
RULES={'primary':(2/3,.10),'relaxed':(.60,.15),'strict':(.75,.075)}


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def save(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');os.replace(t,p)


def pack(a):
    assert a.ndim==2 and a.shape[1]==64
    return np.packbits(a,axis=1,bitorder='little').copy().view('<u8').ravel()


def decide(scores,arm='primary'):
    assert scores.ndim==3 and scores.shape[1:]==(64,2)
    n=scores[:,:,0].astype(np.float32);l=scores[:,:,1].astype(np.float32)
    valid=np.isfinite(n)&np.isfinite(l)
    lt,nt=RULES[arm]
    e=valid&(l>=lt)&(n<=nt)
    c=valid&(n>=.20)&(l<2/3)
    u=valid&~(e|c)
    assert not np.any(e&c) and np.array_equal(e|c|u,valid)
    return e,c,u,valid


def contract():
    r=json.loads((L.OUT/'complete.json').read_text())
    assert r['complete'] and r['rows']==L.N and r['shards']==L.SHARDS
    return dict(rows=L.N,shards=L.SHARDS,rules={k:list(v) for k,v in RULES.items()},min_E_cells=8,
        source='canonical float16 part-evidence ledger',
        inputs={str(p):sha(p) for p in [SPEC,Path(__file__),L.OUT/'complete.json',
            L.INDEX/'inventory.json']})


def battery():
    s=np.zeros((2,64,2),np.float32);s[:,:,1]=.9
    s[0,0]=[.1,2/3];s[0,1]=[.3,.5];s[0,2]=[.12,.7];s[1]=np.nan
    e,c,u,v=decide(s)
    assert e[0,0] and c[0,1] and u[0,2] and not v[1].any()
    assert not (e[1]|c[1]|u[1]).any()
    a=np.zeros((2,64),bool);a[0,[0,63]]=True
    bits=pack(a);assert int(bits[0])==2**63+1 and bits[1]==0
    back=np.unpackbits(bits.view(np.uint8).reshape(-1,8),axis=1,bitorder='little').astype(bool)
    assert np.array_equal(a,back)
    assert np.all(decide(s,'strict')[0]<=e) and np.all(e<=decide(s,'relaxed')[0])
    OUT.mkdir(exist_ok=True)
    save(OUT/'battery.json',dict(complete=True,checks=6,contract=contract()))
    print('exterior mask battery PASS',flush=True)


def run():
    ct=contract();assert json.loads((OUT/'battery.json').read_text())['contract']==ct
    cp=OUT/'contract.json'
    if cp.exists():assert json.loads(cp.read_text())==ct
    else:save(cp,ct)
    (OUT/'parts').mkdir(exist_ok=True)
    names={**{f'{a}_bits':np.uint64 for a in RULES},
        'confound_bits':np.uint64,'uncertain_bits':np.uint64,'invalid_bits':np.uint64,
        'retained_regions':np.uint8,'eligible':np.bool_}
    maps={}
    for name,dtype in names.items():
        path=OUT/f'{name}.npy'
        maps[name]=np.load(path,mmap_mode='r+') if path.exists() else \
            np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=(L.N,))
        assert maps[name].shape==(L.N,) and maps[name].dtype==np.dtype(dtype)
    inventory=json.loads((L.INDEX/'inventory.json').read_text())
    receipts=[];cursor=0
    for number,item in enumerate(inventory,1):
        stem=item['stem'];n=int(item['frames']);sl=slice(cursor,cursor+n)
        index=L.CODES/f'{stem}.global_index.npy'
        gi=np.load(index,mmap_mode='r');assert np.array_equal(gi,np.arange(cursor,cursor+n))
        score=L.OUT/'parts'/f'{stem}.scores.npy'
        key=dict(contract_sha256=sha(cp),stem=stem,start=cursor,rows=n,
                 score_sha256=sha(score),index_sha256=sha(index))
        rp=OUT/'parts'/f'{stem}.json'
        if rp.exists():
            rec=json.loads(rp.read_text());assert rec['key']==key
            for name,expected in rec['array_hashes'].items():
                assert hashlib.sha256(np.ascontiguousarray(maps[name][sl]).tobytes()).hexdigest()==expected
        else:
            s=np.load(score,mmap_mode='r');assert s.shape==(n,64,2)
            e,c,u,v=decide(s);count=e.sum(axis=1).astype(np.uint8)
            values={'primary_bits':pack(e),'confound_bits':pack(c),'uncertain_bits':pack(u),
                    'invalid_bits':pack(~v),'retained_regions':count,'eligible':count>=8}
            for arm in ['relaxed','strict']:values[f'{arm}_bits']=pack(decide(s,arm)[0])
            for name,a in values.items():maps[name][sl]=a;maps[name].flush()
            rec=dict(key=key,eligible=int((count>=8).sum()),intact=int((count==64).sum()),
                E_cells=int(e.sum()),C_cells=int(c.sum()),U_cells=int(u.sum()),
                invalid_cells=int((~v).sum()),
                array_hashes={k:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
                              for k,a in values.items()})
            save(rp,rec)
        receipts.append(rec);cursor+=n
        if number%100==0:print('mask shards',number,'/2028',flush=True)
    assert cursor==L.N
    totals={k:sum(x[k] for x in receipts) for k in ['eligible','intact','E_cells','C_cells','U_cells','invalid_cells']}
    assert sum(totals[k] for k in ['E_cells','C_cells','U_cells','invalid_cells'])==L.N*64
    save(OUT/'complete.json',dict(complete=True,rows=L.N,shards=L.SHARDS,**totals,
        contract_sha256=sha(cp),products={name:sha(OUT/f'{name}.npy') for name in names},
        scope='Candidate frozen dominance mask; semantic validation separate'))
    print('mask complete',totals,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
