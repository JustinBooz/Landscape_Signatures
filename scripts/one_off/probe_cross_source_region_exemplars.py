#!/usr/bin/env python3
"""Exact ViT-L 8x8 nearest-exemplar transfer across capture sources."""
import hashlib
import json
import os
from pathlib import Path
import sys

# Torch must load its CUDA runtime before FAISS on this pinned conda stack.
import torch
import faiss
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_region_first_exterior_sensitivity as B
from isolated_signal_reconstruction import load_decoder

GP=ROOT/'graph_pipeline'
TRAIN=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_atom_validation'
TEST=GP/'outputs_v2_vitl_regionfirst_f3_intact_20260925/within_image_joint_nuisance_holdout'
OUT=TEST/'cross_source_region_exemplars'
SPEC=ROOT/'v2/region_exemplar_cross_source_probe_20260925.md'
K=8
SEARCH_K=512
D=1024


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def save(path,obj):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(obj,indent=2)+'\n')
    os.replace(t,path)


def battery():
    x=np.eye(3,dtype=np.float32)
    idx=faiss.IndexFlatIP(3);idx.add(x)
    dist,where=idx.search(x[:1],2)
    assert where[0,0]==0 and dist[0,0]==1
    assert roc_auc_score([0,0,1,1],[0,1,2,3])==1
    OUT.mkdir(exist_ok=True)
    save(OUT/'battery.json',dict(complete=True,checks=2,
        inputs={str(p):sha(p) for p in (SPEC,Path(__file__))}))
    print('cross-source exemplar battery PASS 2')


def panel(base,W,b):
    chosen=pd.read_parquet(base/'selected.parquet')
    labels=pd.read_parquet(base/'cell_labels/cells.parquet')
    cert=json.loads((base/'cell_labels/complete.json').read_text())
    assert cert['complete'] and cert['products']['cells.parquet']==sha(base/'cell_labels/cells.parquet')
    assert len(chosen)==96 and len(labels)==6144
    vectors=[];meta=[];input_codes=[]
    for stem,group in chosen.groupby('embedding_stem',sort=True):
        gi_path=B.CODES/f'{stem}.global_index.npy'
        code_path=B.CODES/f'{stem}.codes.npz'
        gi=np.load(gi_path,mmap_mode='r')
        R=B.csr(code_path,len(gi)*64)
        for row in group.itertuples():
            g=int(row.global_index)
            j=int(np.searchsorted(gi,g))
            assert gi[j]==g
            cells=labels[labels.global_index.eq(g)].sort_values('cell')
            assert len(cells)==64 and np.array_equal(cells.cell.to_numpy(),np.arange(64))
            assert cells.image_uid.iloc[0]==row.image_uid and cells.source.iloc[0]==row.source
            z=np.asarray(R[j*64:(j+1)*64]@W,np.float32)+b
            assert z.shape==(64,D) and np.isfinite(z).all()
            norm=np.linalg.norm(z,axis=1)
            assert np.all(norm>0)
            z=np.ascontiguousarray(z/norm[:,None],np.float32)
            vectors.append(z)
            meta.append(cells[['global_index','image_uid','source','cell','visual_label']])
        input_codes.append(dict(stem=stem,index_sha256=sha(gi_path),
            code_size=code_path.stat().st_size,code_mtime_ns=code_path.stat().st_mtime_ns))
    m=pd.concat(meta,ignore_index=True)
    v=np.vstack(vectors)
    assert len(m)==len(v)==6144 and m[['global_index','cell']].duplicated().sum()==0
    return m,v,input_codes


def diverse_scores(query,exemplars,photos):
    assert exemplars.shape[1]==D and len(photos)==len(exemplars)
    unique=np.unique(photos)
    assert len(unique)>=K
    idx=faiss.IndexFlatIP(D)
    idx.add(np.ascontiguousarray(exemplars,np.float32))
    dist,where=idx.search(np.ascontiguousarray(query,np.float32),
                          min(SEARCH_K,len(exemplars)))
    scores=np.empty(len(query),np.float32)
    for i in range(len(query)):
        seen=set();values=[]
        for similarity,j in zip(dist[i],where[i]):
            if j<0:continue
            photo=int(photos[j])
            if photo in seen:continue
            seen.add(photo);values.append(float(similarity))
            if len(values)==K:break
        assert len(values)==K,(i,len(values),len(unique))
        scores[i]=np.mean(values)
    return scores


def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs']=={
        str(p):sha(p) for p in (SPEC,Path(__file__))}
    faiss.omp_set_num_threads(8)
    W,b=load_decoder(B.PARAMS)
    assert W.shape==(32768,D) and b.shape==(D,)
    a,av,ai=panel(TRAIN,W,b)
    z,zv,zi=panel(TEST,W,b)
    assert not (set(a.global_index.astype(int))&set(z.global_index.astype(int)))
    scores=np.empty(len(z),np.float32)
    score_e=np.empty(len(z),np.float32)
    score_c=np.empty(len(z),np.float32)
    for src in sorted(z.source.unique()):
        target=np.flatnonzero(z.source.to_numpy()==src)
        train=a[a.source.ne(src)]
        for label,out in [('E',score_e),('C',score_c)]:
            positions=train.index[train.visual_label.eq(label)].to_numpy()
            assert len(positions)>K
            out[target]=diverse_scores(zv[target],av[positions],
                                       a.iloc[positions].global_index.to_numpy(np.int64))
        scores[target]=score_c[target]-score_e[target]
        print('source',src,'query cells',len(target),flush=True)
    z=z.copy()
    z['exemplar_nuisance_score']=scores
    z['nearest_E_cosine']=score_e
    z['nearest_C_cosine']=score_c
    joint=pd.read_parquet(TEST/'joint_nuisance_evaluation/cells.parquet',
        columns=['global_index','cell','joint_nuisance'])
    z=z.merge(joint,on=['global_index','cell'],validate='one_to_one')
    assert len(z)==6144
    per=[]
    for (g,src),q in z.groupby(['global_index','source']):
        known=q[q.visual_label.isin(['E','C'])]
        if known.visual_label.nunique()!=2:continue
        y=known.visual_label.eq('C').to_numpy(np.uint8)
        per.append(dict(global_index=int(g),source=src,
            exterior_cells=int((known.visual_label=='E').sum()),
            nuisance_cells=int(y.sum()),
            exemplar_auc_C=float(roc_auc_score(y,known.exemplar_nuisance_score)),
            joint_role_auc_C=float(roc_auc_score(y,known.joint_nuisance))))
    p=pd.DataFrame(per)
    assert len(p)==35
    rng=np.random.default_rng(20260925)
    x=p.exemplar_auc_C.to_numpy(np.float64)
    boot=x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1)
    road={}
    for g in (1226164,4976544,9767227):
        q=z[z.global_index.eq(g)]
        assert q.visual_label.eq('E').all()
        road[str(g)]=dict(median_score=float(q.exemplar_nuisance_score.median()),
            top16_score=float(q.exemplar_nuisance_score.nlargest(16).median()),
            positive_cells=int(q.exemplar_nuisance_score.gt(0).sum()))
    OUT.mkdir(exist_ok=True)
    z.to_parquet(OUT/'cells.parquet',index=False)
    p.to_csv(OUT/'per_photo.csv',index=False)
    result=dict(complete=True,train_photos=96,test_photos=96,
        mixed_test_photos=35,mean_exemplar_auc_C=float(x.mean()),
        photo_bootstrap_95=[float(v) for v in np.quantile(boot,[.025,.975])],
        mean_joint_role_auc_C=float(p.joint_role_auc_C.mean()),
        source_means={s:dict(photos=len(q),exemplar_auc_C=float(q.exemplar_auc_C.mean()))
                      for s,q in p.groupby('source')},road_examples=road,
        train_code_inputs=ai,test_code_inputs=zi,
        inputs={str(path):sha(path) for path in (SPEC,Path(__file__),B.PARAMS,
            TRAIN/'selected.parquet',TRAIN/'cell_labels/cells.parquet',
            TEST/'selected.parquet',TEST/'cell_labels/cells.parquet',
            TEST/'joint_nuisance_evaluation/complete.json')},
        products={name:sha(OUT/name) for name in ('cells.parquet','per_photo.csv')},
        scope='Exploratory cross-source nearest-exemplar test; two panels were already reviewed. Not an adopted classifier, threshold or corpus mask.')
    save(OUT/'complete.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('train_code_inputs','test_code_inputs','inputs','products')},indent=2))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
