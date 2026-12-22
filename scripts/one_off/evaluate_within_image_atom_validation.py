#!/usr/bin/env python3
"""Locked, threshold-free atom-rank evaluation on blind 96-photo cell labels."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
sys.path.insert(0, str(ROOT / 'scripts/one_off'))
from diagnose_exterior_region_atom_roles import rows, NAMES

BASE = GP / 'outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_atom_validation'
OUT = BASE / 'rank_evaluation'
LABELS = BASE / 'cell_labels/cells.parquet'
SPEC = ROOT / 'v2/within_image_atom_validation_20260925.md'
ROLES = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/atom_roles.parquet'
ANCHORS = GP / 'outputs_v2_7b/global_atom_landscape_20260923/anchors/atoms.parquet'
CODES = GP / 'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
PART = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/full_corpus_region_evidence/part_index'
FIELDS = {
    'landscape_consistent':'E',
    'capture_consistent':'C',
    'stl_gain_given_source':'E',
    'place_repeatability_gap':'E',
    'source_gain_given_stl':'C',
}


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    os.replace(tmp,path)


def auc(y,x):
    valid=np.isfinite(x)
    if np.unique(y[valid]).size<2:return float('nan')
    return float(roc_auc_score(y[valid],x[valid]))


def battery():
    y=np.array([0,0,1,1],np.uint8)
    assert auc(y,np.array([0.,1.,2.,3.]))==1.
    assert auc(y,np.array([3.,2.,1.,0.]))==0.
    bits=np.array([np.uint64(1)<<np.uint64(63)],np.uint64)
    q=np.unpackbits(bits.view(np.uint8).reshape(-1,8),axis=1,bitorder='little')
    assert q[0,63]==1 and q.sum()==1
    OUT.mkdir(exist_ok=True)
    atomic_json(OUT/'battery.json',dict(complete=True,checks=3,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}))
    print('independent atom-rank evaluator battery PASS 3')


def atom_fields():
    roles=pd.read_parquet(ROLES).sort_values('atom')
    anchors=pd.read_parquet(ANCHORS).sort_values('atom')
    assert np.array_equal(roles.atom.to_numpy(),np.arange(32768))
    assert np.array_equal(anchors.atom.to_numpy(),np.arange(32768))
    role=np.array([NAMES.index(v) for v in roles.corrected_role],np.uint8)
    repeat=anchors[[f'place_repeatability_gap_fold{k}' for k in range(3)]].to_numpy(np.float64)
    count=np.isfinite(repeat).sum(axis=1)
    mean=np.full(32768,np.nan,np.float64)
    np.divide(np.nansum(repeat,axis=1),count,out=mean,where=count>0)
    fields={
        'stl_gain_given_source':anchors.stl_gain_given_source.to_numpy(np.float64),
        'source_gain_given_stl':anchors.source_gain_given_stl.to_numpy(np.float64),
        'stl_transfer_mean':anchors.stl_transfer_mean.to_numpy(np.float64),
        'place_repeatability_gap':mean,
    }
    return role,fields


def scored_cells(selected,role,fields):
    frames=[];part_frames=[];inputs=[]
    for stem,group in selected.groupby('embedding_stem',sort=True):
        gi_path=CODES/f'{stem}.global_index.npy'
        norm_path=CODES/f'{stem}.norms.npy'
        code_path=CODES/f'{stem}.codes.npz'
        part_path=PART/'parts'/f'{stem}.parquet'
        receipt=PART/'parts'/f'{stem}.done.json'
        gi=np.load(gi_path,mmap_mode='r')
        norm=np.load(norm_path,mmap_mode='r')
        with np.load(code_path,allow_pickle=False) as p:
            code=sparse.csr_matrix((p['data'].astype(np.float32),p['indices'],p['indptr']),
                                   shape=tuple(p['shape']))
        assert code.shape==(len(gi)*64,32768) and len(norm)==len(gi)*64
        positions=np.searchsorted(gi,group.global_index.to_numpy(np.int64))
        assert np.array_equal(gi[positions],group.global_index.to_numpy(np.int64))
        part=pd.read_parquet(part_path)
        assert np.array_equal(part.global_index.to_numpy(),gi)
        for row,j in zip(group.itertuples(),positions):
            sl=slice(int(j)*64,(int(j)+1)*64)
            valid=np.isfinite(norm[sl])&(norm[sl]>0)
            assert valid.all()
            f=pd.DataFrame(rows(code[sl],valid,role,fields,
                dict(global_index=int(row.global_index),image_uid=row.image_uid,
                     source=row.source)))
            assert np.array_equal(f.region.to_numpy(),np.arange(64))
            f=f.rename(columns={'region':'cell'})
            frames.append(f)
            q=part.iloc[int(j)]
            bit=np.uint64(q.capture_bits)|np.uint64(q.tunnel_bits)
            cells=np.unpackbits(np.array([bit],np.uint64).view(np.uint8),bitorder='little')
            part_frames.append(pd.DataFrame(dict(global_index=int(row.global_index),
                cell=np.arange(64),old_bit=cells.astype(bool))))
        inputs.append(dict(stem=stem,code_size=code_path.stat().st_size,
            code_mtime_ns=code_path.stat().st_mtime_ns,
            global_index_sha256=sha(gi_path),norms_sha256=sha(norm_path),
            part_receipt_sha256=sha(receipt)))
    data=pd.concat(frames,ignore_index=True)
    bits=pd.concat(part_frames,ignore_index=True)
    assert len(data)==len(bits)==len(selected)*64
    return data,bits,inputs


def evaluate():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__))}
    lc=json.loads((BASE/'cell_labels/complete.json').read_text())
    assert lc['complete'] and lc['photos']==96 and lc['cells']==6144
    selected=pd.read_parquet(BASE/'selected.parquet')
    labels=pd.read_parquet(LABELS)
    assert len(selected)==96 and len(labels)==6144
    role,fields=atom_fields()
    data,bits,code_inputs=scored_cells(selected,role,fields)
    data=data.merge(labels,on=['global_index','image_uid','source','cell'],
                    validate='one_to_one')
    data=data.merge(bits,on=['global_index','cell'],validate='one_to_one')
    assert len(data)==6144 and data.valid.all()
    assert data.groupby('global_index').size().eq(64).all()
    assert data.visual_label.value_counts().to_dict()==lc['counts']
    # Score only unambiguous cells; keep U explicitly outside the AUC.
    per=[]
    for (g,src),q in data.groupby(['global_index','source']):
        definite=q[q.visual_label.isin(['E','C'])]
        y=definite.visual_label.eq('E').to_numpy(np.uint8)
        entry=dict(global_index=int(g),source=src,
            exterior_cells=int((q.visual_label=='E').sum()),
            nuisance_cells=int((q.visual_label=='C').sum()),
            uncertain_cells=int((q.visual_label=='U').sum()),
            old_bit_exterior_loss=int(((q.visual_label=='E')&q.old_bit).sum()),
            old_bit_nuisance_miss=int(((q.visual_label=='C')&~q.old_bit).sum()))
        for field in FIELDS:
            entry[field+'_auc_E']=auc(y,definite[field].to_numpy(np.float64))
        per.append(entry)
    p=pd.DataFrame(per)
    mixed=p[(p.exterior_cells>0)&(p.nuisance_cells>0)]
    assert len(mixed)==lc['mixed_photos']
    summary={}
    for field,direction in FIELDS.items():
        values=mixed[field+'_auc_E'].to_numpy(np.float64)
        assert np.isfinite(values).all()
        rng=np.random.default_rng(20260925)
        draws=values[rng.integers(0,len(values),size=(10000,len(values)))].mean(axis=1)
        summary[field]=dict(expected_direction=direction,mixed_photos=len(values),
            equal_photo_mean_auc_E=float(values.mean()),
            median_auc_E=float(np.median(values)),
            min_auc_E=float(values.min()),
            photo_bootstrap_mean_95=[float(v) for v in np.quantile(draws,[.025,.975])],
            source_means={s:dict(n=len(q),mean_auc_E=float(q[field+'_auc_E'].mean()))
                for s,q in mixed.groupby('source')})
    data.to_parquet(OUT/'cells.parquet',index=False)
    p.to_csv(OUT/'per_photo.csv',index=False)
    report=dict(complete=True,photos=96,mixed_photos=len(mixed),
        exterior_cells=int((data.visual_label=='E').sum()),
        nuisance_cells=int((data.visual_label=='C').sum()),
        uncertain_cells=int((data.visual_label=='U').sum()),
        old_bit_exterior_loss=int(((data.visual_label=='E')&data.old_bit).sum()),
        old_bit_nuisance_miss=int(((data.visual_label=='C')&~data.old_bit).sum()),
        metrics=summary,code_inputs=code_inputs,
        inputs={str(q):sha(q) for q in (SPEC,Path(__file__),LABELS,
            BASE/'selected.parquet',BASE/'cell_labels/complete.json',ROLES,ANCHORS,
            PART/'complete.json')},
        products={'cells.parquet':sha(OUT/'cells.parquet'),
                  'per_photo.csv':sha(OUT/'per_photo.csv')},
        scope='Single-reviewer all-source selected challenge; rank transfer and old-bit costs, not corpus mask or national prevalence.')
    atomic_json(OUT/'complete.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('code_inputs','inputs','products')},indent=2))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':evaluate}[sys.argv[1]]()
