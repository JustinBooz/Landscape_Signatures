#!/usr/bin/env python3
"""Label-free scene-link support projected into reviewed ViT-L cells."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import evaluate_within_image_atom_validation as E

OUT=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/scene_link_part_probe'
SPEC=ROOT/'v2/scene_link_part_signal_probe_20260925.md'
LINKS=GP/'outputs_v2_7b/global_atom_landscape_20260923/scene_links/links.parquet'
PANEL1=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_atom_validation'
PANEL2=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for q in iter(lambda:f.read(8<<20),b''):h.update(q)
    return h.hexdigest()


def link_scores():
    d=pd.read_parquet(LINKS)
    assert d.region_atom.between(0,32767).all() and d['rank'].between(1,3).all()
    assert not d[['region_atom','rank']].duplicated().any()
    a=d.strict_validation_r.to_numpy(np.float64)
    b=d.strict_test_r.to_numpy(np.float64)
    candidate=np.where(np.isfinite(a)&np.isfinite(b),np.minimum(a,b),0)
    candidate=np.maximum(candidate,0)
    z=np.zeros(32768,np.float32)
    np.maximum.at(z,d.region_atom.to_numpy(np.int32),candidate.astype(np.float32))
    return z


def cell_score(R,z):
    assert R.shape[1]==32768 and len(z)==32768
    total=np.asarray(R.sum(axis=1),np.float64).ravel()
    num=np.asarray(R@z,np.float64).ravel()
    out=np.full(R.shape[0],np.nan,np.float32)
    np.divide(num,total,out=out,where=total>0)
    return out


def battery():
    z=np.zeros(32768,np.float32);z[:2]=[.2,.8]
    r=sparse.csr_matrix(([2.,1.],([0,0],[0,1])),shape=(2,32768))
    q=cell_score(r,z)
    assert np.isclose(q[0],.4) and np.isnan(q[1])
    OUT.mkdir(exist_ok=True)
    (OUT/'battery.json').write_text(json.dumps(dict(complete=True,checks=2,
        inputs={str(p):sha(p) for p in [SPEC,Path(__file__)]}),indent=2)+'\n')
    print('scene-link part battery PASS 2')


def run():
    b=json.loads((OUT/'battery.json').read_text())
    assert b['complete'] and b['inputs']=={str(p):sha(p) for p in [SPEC,Path(__file__)]}
    z=link_scores()
    selected=[];labels=[]
    for name,panel in [('first',PANEL1),('second',PANEL2)]:
        s=pd.read_parquet(panel/'selected.parquet')
        l=pd.read_parquet(panel/'cell_labels/cells.parquet')
        assert len(s)==96 and len(l)==6144
        s=s[['global_index','image_uid','source','embedding_stem']].copy();s['panel']=name
        l=l[['global_index','image_uid','source','cell','visual_label']].copy();l['panel']=name
        selected.append(s);labels.append(l)
    selection=pd.concat(selected,ignore_index=True)
    assert len(selection)==192 and selection.global_index.is_unique
    q=[];inputs=[]
    for stem,group in selection.groupby('embedding_stem',sort=True):
        index=E.CODES/f'{stem}.global_index.npy';code=E.CODES/f'{stem}.codes.npz'
        gi=np.load(index,mmap_mode='r')
        with np.load(code,allow_pickle=False) as data:
            R=sparse.csr_matrix((data['data'].astype(np.float32),data['indices'],data['indptr']),
                                shape=tuple(data['shape']))
        assert R.shape==(len(gi)*64,32768)
        for row in group.itertuples():
            j=int(np.searchsorted(gi,row.global_index));assert gi[j]==row.global_index
            score=cell_score(R[j*64:(j+1)*64],z)
            q.append(pd.DataFrame(dict(panel=row.panel,global_index=int(row.global_index),
                image_uid=row.image_uid,source=row.source,cell=np.arange(64),
                scene_link_support=score)))
        inputs.append(dict(stem=stem,code_sha256=sha(code),index_sha256=sha(index)))
    d=pd.concat(q,ignore_index=True).merge(pd.concat(labels,ignore_index=True),
        on=['panel','global_index','image_uid','source','cell'],validate='one_to_one')
    assert len(d)==192*64 and d.scene_link_support.notna().all()
    per=[]
    for (panel,g,source),frame in d.groupby(['panel','global_index','source']):
        known=frame[frame.visual_label.isin(['E','C'])]
        if known.visual_label.nunique()!=2:continue
        auc=roc_auc_score(known.visual_label.eq('E'),known.scene_link_support)
        per.append(dict(panel=panel,global_index=int(g),source=source,
                        exterior_auc=float(auc)))
    p=pd.DataFrame(per)
    roads={}
    for g in [1226164,4976544,9767227]:
        a=d[d.global_index.eq(g)].sort_values('cell')
        assert len(a)==64
        roads[str(g)]=dict(all_median=float(a.scene_link_support.median()),
            top_row_median=float(a[a.cell<8].scene_link_support.median()),
            bottom_row_median=float(a[a.cell>=56].scene_link_support.median()),
            grid=a.scene_link_support.to_numpy().reshape(8,8).round(3).tolist())
    OUT.mkdir(exist_ok=True)
    d.to_parquet(OUT/'cells.parquet',index=False)
    p.to_csv(OUT/'per_photo.csv',index=False)
    (OUT/'complete.json').write_text(json.dumps(dict(complete=True,
        photos=192,mixed_photos=len(p),mean_exterior_auc=float(p.exterior_auc.mean()),
        panel_means=p.groupby('panel').exterior_auc.mean().to_dict(),
        source_means=p.groupby('source').exterior_auc.agg(['count','mean']).to_dict('index'),
        road_examples=roads,nonzero_atom_scores=int(np.count_nonzero(z)),
        inputs={str(f):sha(f) for f in [SPEC,Path(__file__),LINKS,
            PANEL1/'selected.parquet',PANEL2/'selected.parquet',
            PANEL1/'cell_labels/cells.parquet',PANEL2/'cell_labels/cells.parquet']},
        code_inputs=inputs,products={x:sha(OUT/x) for x in ['cells.parquet','per_photo.csv']}),
        indent=2)+'\n')
    print('scene-link part probe complete',len(p),'mixed photos',
          'mean E AUC',round(p.exterior_auc.mean(),4))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
