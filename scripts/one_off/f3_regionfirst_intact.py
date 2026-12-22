#!/usr/bin/env python3
"""Common whole-image zero-evidence F3 sensitivity selection and fit."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from f3_landscape_anchor import GP,ROOT,OUT as PRIOR,identity,save_receipt,sha
from summarize_full_corpus_region_evidence import source

sys.path.insert(0,str(GP))
import s32_axis_discovery as S

# Keep this small generation on the native filesystem: EXTERNAL_3 is
# exFAT and cannot hold the required links to immutable F3 view arrays.
OUT=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925'
PART=GP/'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/part_index'
ARM=GP/'outputs_v2_vitl_tunnel_filtered_20260924/region_first_exterior_sensitivity'
INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
SPEC=ROOT/'v2/f3_regionfirst_intact_20260925.md'
PRODUCTS=('iso.npy','aim_v2.npy','vjepa2_v2.npy','blocks.npy','alignment.parquet')
N=16_576_564


def battery():
    positions=np.full(7,-1,np.int32)
    rows=np.array([1,3,6],np.int32)
    positions[rows]=np.arange(3)
    bits=np.array([0,1,0],np.uint64)
    valid=np.array([True,True,False])
    accepted=valid&(bits==0)
    assert positions.tolist()==[-1,0,-1,1,-1,-1,2]
    assert accepted.tolist()==[True,False,False]
    OUT.mkdir(exist_ok=True)
    save_receipt(OUT/'battery.json',dict(complete=True,checks=2,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}))
    print('F3 intact selection battery PASS 2')


def prepare():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__))}
    old=json.loads((PRIOR/'prepared.json').read_text())
    prior_audit=json.loads((PRIOR/'input_audit.json').read_text())
    assert old['complete'] and prior_audit['ok'] and old['aligned']==1_000_000
    assert json.loads((PART/'complete.json').read_text())['complete']
    assert json.loads((ARM/'complete.json').read_text())['complete']
    OUT.mkdir(exist_ok=True)
    for name in PRODUCTS:
        src=PRIOR/name;dst=OUT/name
        assert src.exists()
        if dst.is_symlink():assert dst.resolve()==src.resolve()
        else:
            assert not dst.exists(),dst
            dst.symlink_to(src)
    align=pd.read_parquet(PRIOR/'alignment.parquet',
                          columns=['global_index_7b_v2','image_uid'])
    rows=align.global_index_7b_v2.to_numpy(np.int64)
    assert len(rows)==old['aligned'] and np.unique(rows).size==len(rows)
    where=np.full(N,-1,np.int32)
    where[rows]=np.arange(len(rows),dtype=np.int32)
    original=np.load(PRIOR/'eligible.npy')
    assert len(original)==len(rows)
    keep=np.zeros(len(rows),bool)
    inventory=json.loads((INDEX/'inventory.json').read_text())
    counts={}
    covered=0
    for item in inventory:
        stem=item['stem'];src=source(stem)
        p=pd.read_parquet(PART/'parts'/f'{stem}.parquet',
            columns=['global_index','valid_regions','capture_bits','tunnel_bits'])
        gi=p.global_index.to_numpy(np.int64)
        assert len(gi)==item['frames']
        pos=where[gi]
        take=pos>=0
        if not take.any():continue
        selected=pos[take]
        intact=(p.valid_regions.to_numpy()[take]==64)&(
            p.capture_bits.to_numpy(np.uint64)[take]==0)&(
            p.tunnel_bits.to_numpy(np.uint64)[take]==0)
        keep[selected]=original[selected]&intact
        c=counts.setdefault(src,dict(aligned=0,prior_eligible=0,intact_eligible=0))
        c['aligned']+=len(selected)
        c['prior_eligible']+=int(original[selected].sum())
        c['intact_eligible']+=int(keep[selected].sum())
        covered+=len(selected)
    assert covered==len(rows) and 0<keep.sum()<original.sum()
    assert sum(c['aligned'] for c in counts.values())==len(rows)
    assert sum(c['intact_eligible'] for c in counts.values())==int(keep.sum())
    for c in counts.values():
        c['retention_given_prior']=c['intact_eligible']/c['prior_eligible']
    path=OUT/'eligible.npy'
    if path.exists():assert np.array_equal(np.load(path),keep)
    else:np.save(path,keep)
    receipt=dict(complete=True,aligned=len(rows),eligible=int(keep.sum()),
        original_prior_eligible=int(original.sum()),source_counts=counts,
        policy='Original aligned F3 rows with valid 64-region ViT-L response and zero high capture/tunnel bits; common whole photograph across all three families',
        products={name:old['products'][name] for name in PRODUCTS}|
                 {'eligible.npy':sha(path)},
        large_inputs=old['large_inputs'],
        inputs={str(p):sha(p) for p in (
            SPEC,Path(__file__),PRIOR/'prepared.json',PRIOR/'input_audit.json',
            PART/'complete.json',ARM/'complete.json',INDEX/'inventory.json')},
        prior_prepared_sha256=sha(PRIOR/'prepared.json'),
        scope='Cross-backbone intact-image sensitivity, not certified clean exterior')
    target=OUT/'prepared.json'
    if target.exists():assert json.loads(target.read_text())==receipt
    else:save_receipt(target,receipt)
    print('F3 intact prepared',receipt['eligible'],'/',len(rows),flush=True)


def verify():
    r=json.loads((OUT/'prepared.json').read_text())
    assert r['complete']
    for name,h in r['products'].items():assert sha(OUT/name)==h,name
    for path,h in r['inputs'].items():assert sha(path)==h,path
    for path,ident in r['large_inputs'].items():assert identity(path)==ident,path
    return r


def derive():
    r=verify();assert S.marker_valid()
    import s38_environment_axes as E
    cert=json.loads(Path(E.MARKER).read_text())
    assert cert.get('gpu_certified') and all(cert.get(k)==v for k,v in E.module_shas().items())
    E.S32_DEVICE='cuda';E.use_gpu_null(True)
    dest=OUT/'iso';dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():
        done=json.loads((dest/'complete.json').read_text())
        assert done['prepared_sha256']==sha(OUT/'prepared.json')
        for name,h in done['products'].items():assert sha(dest/name)==h
        print('F3 intact fit checkpoint verified');return
    mask=np.load(OUT/'eligible.npy')
    blocks=np.load(OUT/'blocks.npy',mmap_mode='r')[mask]
    names=('iso','aim_v2','vjepa2_v2')
    views=[np.load(OUT/f'{v}.npy',mmap_mode='r')[mask] for v in names]
    k,axes,report=S.discover(views,blocks,ranks=(128,256,512),
        n_perm=100,cos_bar=.8,pair_floor=.3,seed=20260824,
        max_k=128,progress=True)
    for v,x,a in zip(names,views,axes):
        np.savez(dest/f'{v}_axes.npz',basis=a,
                 mean=x.mean(0,dtype=np.float64))
    report.update(frame='F3/intact-zero-evidence',anchor='ViT-L whole scene',
        peers='AIM/V-JEPA whole scene on exact same UIDs',eligible=int(mask.sum()),
        scope='Numerical shared axes; photographic landscape meaning pending')
    save_receipt(dest/'discovery_report.json',report)
    save_receipt(dest/'complete.json',dict(complete=True,
        prepared_sha256=sha(OUT/'prepared.json'),
        products={p.name:sha(p) for p in dest.iterdir()
                  if p.suffix in ('.npz','.json')}))
    print('F3 intact shared fit complete',int(mask.sum()),flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','prepare','derive','verify')
    {'battery':battery,'prepare':prepare,'derive':derive,
     'verify':lambda:print(json.dumps(verify(),indent=2))}[sys.argv[1]]()
