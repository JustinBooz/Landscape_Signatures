#!/usr/bin/env python3
"""Exact-image decoder contrast: restore mixed ViT-L atoms on intact photos."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(ROOT/'scripts/one_off'))
from isolated_signal_reconstruction import load_decoder
from reconstruct_tunnel_filtered_vitl import ATOMS,FLAGS,PARAMS,read_masks

PANEL=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/landscape_role_extremes'
POOL=GP/'outputs_v2_7b/landscape_content_separation_20260923/pooled_region_responses/parts'
OLD=GP/'outputs_v2_vitl_tunnel_filtered_20260924'
REGION=OLD/'region_first_exterior_sensitivity'
OUT=PANEL/'mixed_atom_restoration'
SPEC=ROOT/'v2/mixed_atom_exterior_restoration_pilot_20260925.md'
N,D,M=16_576_564,1024,32768


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def masks():
    current,_=read_masks()
    a=pd.read_parquet(ATOMS,columns=['atom','tier']).sort_values('atom')
    f=pd.read_parquet(FLAGS,columns=['atom','tunnel_both_same_route']).sort_values('atom')
    assert len(a)==len(f)==M
    assert np.array_equal(a.atom.to_numpy(),np.arange(M))
    assert np.array_equal(f.atom.to_numpy(),np.arange(M))
    tier=a.tier.to_numpy();tunnel=f.tunnel_both_same_route.to_numpy(bool)
    inclusive=(tier!='capture-consistent')&~tunnel
    restored=inclusive&~current
    assert np.array_equal(restored,(tier=='mixed')&~tunnel)
    assert restored.sum()>0 and np.array_equal(current|restored,inclusive)
    return current,inclusive,restored


def decode(x,keep,W,b):
    z=np.asarray(x[:,keep]@W[keep],np.float32)+b
    norm=np.linalg.norm(z,axis=1)
    assert np.isfinite(z).all() and np.all(norm>0)
    return (z/norm[:,None]).astype(np.float32)


def battery():
    W=np.array([[1.,0.],[0.,1.],[0.,0.]],np.float32)
    b=np.zeros(2,np.float32)
    x=sparse.csr_matrix([[2.,1.,0.]],dtype=np.float32)
    a=decode(x,np.array([1,0,0],bool),W,b)[0]
    c=decode(x,np.array([1,1,0],bool),W,b)[0]
    assert np.allclose(a,[1,0])
    assert np.allclose(c,[2/np.sqrt(5),1/np.sqrt(5)])
    assert 0 < a@c < 1
    OUT.mkdir(exist_ok=True)
    (OUT/'battery.json').write_text(json.dumps(dict(complete=True,checks=4,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}),indent=2)+'\n')
    print('mixed-atom restoration battery PASS 4')


def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__))}
    done=json.loads((PANEL/'complete.json').read_text())
    assert done['complete'] and done['photos']==192
    current,inclusive,restored=masks()
    selected=pd.read_parquet(PANEL/'selected.parquet')
    assert len(selected)==192 and selected.global_index.is_unique and selected.image_uid.is_unique
    elig=np.load(REGION/'eligible.npy',mmap_mode='r')
    rows=selected.global_index.to_numpy(np.int64)
    assert elig[rows].all()
    W,b=load_decoder(PARAMS)
    assert W.shape==(M,D) and b.shape==(D,)
    old=np.memmap(OLD/'iso_embeddings_normed.mmap',dtype=np.float16,mode='r',shape=(N,D))
    region=np.memmap(REGION/'embeddings_normed.mmap',dtype=np.float16,mode='r',shape=(N,D))
    reports=[]
    for stem,g in selected.groupby(selected.embedding_file.str.removesuffix('.pt')):
        path=POOL/f'{stem}.means.npz'
        with np.load(path,allow_pickle=False) as z:
            gi=z['global_index']
            assert len(gi)==int(z['shape'][0]) and int(z['shape'][1])==M
            assert np.array_equal(gi,np.arange(gi[0],gi[0]+len(gi)))
            local=g.global_index.to_numpy(np.int64)-int(gi[0])
            assert np.all((local>=0)&(local<len(gi)))
            assert np.array_equal(gi[local],g.global_index.to_numpy(np.int64))
            x=sparse.csr_matrix((z['data'],z['indices'].astype(np.int32),z['indptr']),
                                shape=(len(gi),M),dtype=np.float32)[local]
        a=decode(x,current,W,b)
        c=decode(x,inclusive,W,b)
        old_rows=np.asarray(old[g.global_index.to_numpy(np.int64)],np.float32)
        region_rows=np.asarray(region[g.global_index.to_numpy(np.int64)],np.float32)
        assert np.array_equal(old_rows,region_rows),stem
        err=np.max(np.abs(a.astype(np.float16).astype(np.float32)-old_rows),axis=1)
        assert np.all(err<.002), (stem,float(err.max()))
        cosine=np.clip(np.sum(a*c,axis=1),-1,1)
        angle=np.degrees(np.arccos(cosine))
        added=np.asarray(x[:,restored].sum(axis=1)).ravel()
        total=np.asarray(x.sum(axis=1)).ravel()
        assert np.all(total>0)
        for i,row in enumerate(g.itertuples()):
            reports.append(dict(global_index=int(row.global_index),image_uid=row.image_uid,
                source=row.source,stratum=row.stratum,q90_landscape=float(row.q90_landscape),
                restored_mass_share=float(added[i]/total[i]),cosine=float(cosine[i]),
                angle_degrees=float(angle[i]),old_reproduction_maxerr=float(err[i])))
    d=pd.DataFrame(reports).sort_values('global_index').reset_index(drop=True)
    assert len(d)==192 and d.global_index.is_unique
    OUT.mkdir(exist_ok=True)
    d.to_parquet(OUT/'rows.parquet',index=False)
    by=d.groupby('source').agg(n=('global_index','size'),
        median_angle=('angle_degrees','median'),q90_angle=('angle_degrees',lambda x:x.quantile(.9)),
        median_restored_mass=('restored_mass_share','median')).reset_index()
    assert by.n.eq(24).all()
    by.to_csv(OUT/'source_summary.csv',index=False)
    summary=dict(complete=True,rows=len(d),current_atoms=int(current.sum()),
        inclusive_atoms=int(inclusive.sum()),restored_mixed_atoms=int(restored.sum()),
        median_angle_degrees=float(d.angle_degrees.median()),
        q90_angle_degrees=float(d.angle_degrees.quantile(.9)),
        max_old_reproduction_error=float(d.old_reproduction_maxerr.max()),
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__),ATOMS,FLAGS,PARAMS,
            PANEL/'complete.json',PANEL/'selected.parquet',REGION/'complete.json',OLD/'complete.json')},
        products={p:sha(OUT/p) for p in ('rows.parquet','source_summary.csv')},
        scope='Selected 192 intact photographs only; mixed-atom restoration is a sensitivity contrast, not certified exterior')
    (OUT/'complete.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('inputs','products')},indent=2),flush=True)


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
