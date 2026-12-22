#!/usr/bin/env python3
"""Selected sparse-atom co-occurrences, normalized by retained-region support."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import reconstruct_exterior_mask_v1 as R
import build_region_first_exterior_sensitivity as B
import atom_field_region_fit as F

OUT=F.OUT
ATOM=ROOT/'graph_pipeline/outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.parquet'
SPEC=F.SPEC
P=32

def select():
    path=OUT/'cooccurrence_pairs.json'
    if path.exists():
        d=json.loads(path.read_text())
        assert d['atom_table_sha256']==M.sha(ATOM) and d['script_sha256']==M.sha(__file__)
        return d
    t=pd.read_parquet(ATOM,columns=['atom','n_fire','cofire_partner_s1',
                                    'cofire_corr_s1','cofire_partner_s2','cofire_corr_s2'])
    freq=t.set_index('atom').n_fire.to_dict()
    cand={}
    for r in t.itertuples():
        for partner,corr in [(r.cofire_partner_s1,r.cofire_corr_s1),
                             (r.cofire_partner_s2,r.cofire_corr_s2)]:
            a,b=sorted((int(r.atom),int(partner)))
            if a==b or b not in freq:continue
            if not (.2<=float(corr)<=.85):continue
            f=min(int(freq[a]),int(freq[b]))
            if f<100000:continue
            score=float(np.log1p(f)*corr*(1-corr))
            key=(a,b)
            if key not in cand or cand[key][0]<score:
                cand[key]=(score,f,float(corr))
    picked=[];used=set()
    for lo,hi in [(5,6),(6,7),(7,12)]:
        candidates=[(k,v) for k,v in cand.items() if lo<=np.log10(v[1])<hi]
        candidates.sort(key=lambda kv:(-kv[1][0],kv[0]))
        quota=11 if lo<7 else 10
        for (a,b),(score,f,corr) in candidates:
            if a in used or b in used:continue
            picked.append(dict(a=a,b=b,fit_min_fire=f,fit_cofire_corr=corr,
                               selection_score=score,frequency_band=f'{lo}-{hi}'))
            used.update((a,b))
            if sum(x['frequency_band']==f'{lo}-{hi}' for x in picked)>=quota:break
    assert len(picked)==P and len(used)==2*P
    d=dict(complete=True,pairs=picked,selection='Frozen old SAE fit cofire candidates, frequency-balanced and atom-disjoint; all E-region support measured downstream',
        atom_table_sha256=M.sha(ATOM),script_sha256=M.sha(__file__),
        spec_sha256=M.sha(SPEC))
    M.save(path,d)
    print('selected atom co-occurrence pairs',P,flush=True)
    return d

def battery():
    a=np.array([[[1,0,2,0],[1,1,0,0]],[[0,1,2,3],[0,0,1,0]]],np.float32)
    keep=np.array([[1,1],[1,0]],bool)
    hits=(a>0).astype(np.float32)
    pair=(hits[...,0]*hits[...,1]*keep).sum(1)/keep.sum(1)
    broad=(hits[...,0]*keep).sum(1)/keep.sum(1)*(hits[...,1]*keep).sum(1)/keep.sum(1)
    assert np.allclose(pair,[.5,0]) and np.allclose(broad,[.5,0])
    OUT.mkdir(exist_ok=True,parents=True)
    M.save(OUT/'cooccurrence_battery.json',dict(complete=True,checks=2,
        inputs={str(p):M.sha(p) for p in [Path(__file__),SPEC]}))
    print('atom co-occurrence battery PASS 2',flush=True)

def run():
    b=json.loads((OUT/'cooccurrence_battery.json').read_text())
    assert b['complete'] and b['inputs']=={str(p):M.sha(p) for p in [Path(__file__),SPEC]}
    d=select();pairs=d['pairs']
    assert len(pairs)==P
    if (OUT/'cooccurrence_complete.json').exists():
        done=json.loads((OUT/'cooccurrence_complete.json').read_text())
        assert done['pairs_sha256']==M.sha(OUT/'cooccurrence_pairs.json')
        for name,h in done['products'].items():assert M.sha(OUT/name)==h
        print('co-occurrence checkpoint verified');return
    bits=np.load(M.OUT/'primary_bits.npy',mmap_mode='r')
    atoms=np.array(sorted({x[k] for x in pairs for k in ['a','b']}),np.int32)
    lookup={int(a):i for i,a in enumerate(atoms)}
    ab=np.array([[lookup[x['a']],lookup[x['b']]] for x in pairs],np.int32)
    same=np.lib.format.open_memmap(OUT/'same_cell_cofire.npy',mode='r+' if (OUT/'same_cell_cofire.npy').exists() else 'w+',
        dtype=np.float16,shape=(B.N,P))
    scene=np.lib.format.open_memmap(OUT/'within_image_cooccurrence.npy',mode='r+' if (OUT/'within_image_cooccurrence.npy').exists() else 'w+',
        dtype=np.float16,shape=(B.N,P))
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    parts=OUT/'cooccurrence_parts';parts.mkdir(exist_ok=True)
    start=0;support=np.zeros(P,np.int64);eligible=0
    for no,item in enumerate(inv,1):
        stem=item['stem'];end=start+int(item['frames']);sl=slice(start,end)
        rp=parts/f'{stem}.json'
        if rp.exists():
            rec=json.loads(rp.read_text())
            assert rec['start']==start and rec['end']==end
            assert rec['output_sha256']==B.sha_bytes(same[sl],scene[sl])
        else:
            Rcodes=B.csr(B.CODES/f'{stem}.codes.npz',(end-start)*64)
            values=Rcodes[:,atoms].toarray().astype(np.float32).reshape(end-start,64,len(atoms))
            hit=values>0
            keep=R.unpack(bits[sl]);count=keep.sum(1)
            valid=count>=8
            same_block=np.full((end-start,P),np.nan,np.float32)
            scene_block=np.full((end-start,P),np.nan,np.float32)
            cofire=np.zeros(P,np.int64)
            for j,(a,b) in enumerate(ab):
                ha=hit[:,:,a]&keep;hb=hit[:,:,b]&keep
                joint=(ha&hb).sum(1)
                cofire[j]=int(joint.sum())
                same_block[valid,j]=joint[valid]/count[valid]
                pa=ha.sum(1);pb=hb.sum(1)
                scene_block[valid,j]=(pa[valid]/count[valid])*(pb[valid]/count[valid])
            same[sl]=same_block.astype(np.float16)
            scene[sl]=scene_block.astype(np.float16)
            same.flush();scene.flush()
            rec=dict(start=start,end=end,eligible=int(valid.sum()),
                cofire=cofire.tolist(),output_sha256=B.sha_bytes(same[sl],scene[sl]))
            M.save(rp,rec)
        support+=np.array(rec['cofire'],np.int64);eligible+=rec['eligible'];start=end
        if no%25==0:
            M.save(OUT/'cooccurrence_progress.json',dict(shards=no,rows=start,eligible=eligible))
            print('atom co-occurrence',no,'/',len(inv),flush=True)
    mask=json.loads((M.OUT/'complete.json').read_text())
    assert start==B.N and eligible==mask['eligible']
    assert (support>=10000).all(), 'preselected pair insufficiently supported on E regions'
    products={name:M.sha(OUT/name) for name in ['same_cell_cofire.npy','within_image_cooccurrence.npy']}
    M.save(OUT/'cooccurrence_complete.json',dict(complete=True,rows=start,
        eligible=eligible,pairs=P,cofire_region_counts=support.tolist(),
        pairs_sha256=M.sha(OUT/'cooccurrence_pairs.json'),products=products,
        scope='Same-cell and whole-observed-image pair rates, denominator E support; original row order'))
    print('all-image co-occurrences complete',flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','select','run')
    {'battery':battery,'select':select,'run':run}[sys.argv[1]]()
