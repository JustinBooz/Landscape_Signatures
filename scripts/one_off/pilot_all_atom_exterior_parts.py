#!/usr/bin/env python3
"""Exact-photo pilot: retain all atoms inside visually exterior ViT-L cells."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
from isolated_signal_reconstruction import load_decoder
import build_region_first_exterior_sensitivity as B

BASE=ROOT/'graph_pipeline/outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout'
OUT=BASE/'all_atom_exterior_part_pilot'
LABELS=BASE/'cell_labels/cells.parquet'
ROLES=ROOT/'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/atom_roles.parquet'
RAW=ROOT/'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924/iso_embeddings_normed.mmap'
N,D=16_576_564,1024


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def decode(code,W,b):
    z=np.asarray(code@W,np.float32).ravel()+b
    assert z.shape==(D,) and np.isfinite(z).all()
    norm=np.linalg.norm(z)
    assert norm>0
    return z/norm


def angle(a,b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b),-1,1))))


def battery():
    x=sparse.csr_matrix([[1.,0.],[0.,1.]],dtype=np.float32)
    w=np.eye(2,dtype=np.float32)
    z=np.asarray(x.mean(axis=0)@w).ravel()
    assert np.allclose(z,[.5,.5])
    OUT.mkdir(exist_ok=True)
    (OUT/'battery.json').write_text(json.dumps(dict(complete=True,checks=1,
        script_sha256=sha(Path(__file__))),indent=2)+'\n')
    print('all-atom part pilot battery PASS 1')


def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['script_sha256']==sha(Path(__file__))
    lock=json.loads((BASE/'cell_labels/complete.json').read_text())
    assert lock['complete'] and lock['products']['cells.parquet']==sha(LABELS)
    selected=pd.read_parquet(BASE/'selected.parquet')
    labels=pd.read_parquet(LABELS)
    roles=pd.read_parquet(ROLES).sort_values('atom')
    assert np.array_equal(roles.atom.to_numpy(),np.arange(32768))
    keep=roles.keep_primary.to_numpy(bool)
    assert keep.sum()==30291
    W,b=load_decoder(B.PARAMS)
    assert W.shape==(32768,D) and b.shape==(D,)
    raw=np.memmap(RAW,dtype=np.float16,mode='r',shape=(N,D))
    rows=[];receipts=[]
    for stem,group in selected.groupby('embedding_stem',sort=True):
        gi_path=B.CODES/f'{stem}.global_index.npy'
        code_path=B.CODES/f'{stem}.codes.npz'
        gi=np.load(gi_path,mmap_mode='r')
        R=B.csr(code_path,len(gi)*64)
        for row in group.itertuples():
            g=int(row.global_index);j=int(np.searchsorted(gi,g))
            assert gi[j]==g
            cells=labels[labels.global_index.eq(g)].sort_values('cell')
            assert len(cells)==64 and np.array_equal(cells.cell.to_numpy(),np.arange(64))
            assert cells.image_uid.iloc[0]==row.image_uid
            visual=cells.visual_label.to_numpy()
            patch=R[j*64:(j+1)*64]
            all_vec=decode(patch.mean(axis=0),W,b)
            ref=raw[g].astype(np.float32);ref/=np.linalg.norm(ref)
            e=visual=='E';eu=visual!='C'
            entry=dict(global_index=g,source=row.source,image_uid=row.image_uid,
                exterior_cells=int(e.sum()),nuisance_cells=int((visual=='C').sum()),
                uncertain_cells=int((visual=='U').sum()),
                all_atom_full_v_raw_angle=angle(all_vec,ref))
            if e.any():
                ev=decode(patch[e].mean(axis=0),W,b)
                mass=float(patch[e].sum())
                removed=float(patch[e][:,~keep].sum())
                entry.update(E_all_atom_v_full_angle=angle(ev,all_vec),
                    E_all_atom_v_raw_angle=angle(ev,ref),
                    excluded_atom_mass_share_in_E=removed/mass if mass else np.nan)
            else:
                entry.update(E_all_atom_v_full_angle=np.nan,E_all_atom_v_raw_angle=np.nan,
                             excluded_atom_mass_share_in_E=np.nan)
            if eu.any() and e.any():
                upper=decode(patch[eu].mean(axis=0),W,b)
                entry['E_only_v_E_plus_U_angle']=angle(ev,upper)
            else:entry['E_only_v_E_plus_U_angle']=np.nan
            rows.append(entry)
        receipts.append(dict(stem=stem,global_index_sha256=sha(gi_path),
                             codes_size=code_path.stat().st_size,
                             codes_mtime_ns=code_path.stat().st_mtime_ns))
    out=pd.DataFrame(rows).sort_values('global_index')
    assert len(out)==96 and out.global_index.is_unique
    out.to_parquet(OUT/'rows.parquet',index=False)
    summary=dict(complete=True,photos=96,
        all_atom_full_v_raw_angle_median=float(out.all_atom_full_v_raw_angle.median()),
        mixed_E_all_atom_v_full_angle_median=float(out.loc[out.nuisance_cells.gt(0)&out.exterior_cells.gt(0),
            'E_all_atom_v_full_angle'].median()),
        E_excluded_atom_mass_share_median=float(out.excluded_atom_mass_share_in_E.median()),
        road_examples={str(g):out.loc[out.global_index.eq(g),
            ['excluded_atom_mass_share_in_E','all_atom_full_v_raw_angle','E_all_atom_v_full_angle']].iloc[0].to_dict()
            for g in (1226164,4976544,9767227)},
        input_shards=receipts,
        inputs={str(p):sha(p) for p in (Path(__file__),LABELS,BASE/'cell_labels/complete.json',
            BASE/'selected.parquet',ROLES,B.PARAMS)},
        product_sha256=sha(OUT/'rows.parquet'),
        scope='Manual 96-photo part-selection mechanical pilot only; decoder saw original full-image context. All atoms retained inside E cells; no full-corpus mask or geometry claim.')
    (OUT/'complete.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('input_shards','inputs')},indent=2))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
