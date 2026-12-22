#!/usr/bin/env python3
"""Four-source label-free regional reference sensitivity."""
import hashlib
import json
from pathlib import Path
import sys

import torch
import faiss
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import probe_label_free_exterior_reference as P
from isolated_signal_reconstruction import load_decoder

OUT=P.OUT/'nondash_source_sensitivity'
SPEC=ROOT/'v2/nondash_exterior_reference_probe_20260925.md'
ALLOWED={'apple','commons','flickr','google'}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for q in iter(lambda:f.read(8<<20),b''):h.update(q)
    return h.hexdigest()


def run():
    orig=json.loads((P.OUT/'complete.json').read_text())
    assert orig['complete'] and orig['reference_photos']==400 and orig['query_photos']==272
    ref=pd.read_parquet(P.OUT/'reference_selected.parquet')
    ref=ref[ref.source.isin(ALLOWED)].copy()
    assert len(ref)==200 and ref.groupby('source').size().eq(50).all()
    query=[];labels=[]
    for name,base in [('first',P.PANEL1),('second',P.PANEL2),('third',P.PANEL3)]:
        s=pd.read_parquet(base/'selected.parquet')
        l=pd.read_parquet(base/'cell_labels/cells.parquet')
        s=s[['global_index','image_uid','source','embedding_stem']].copy();s['panel']=name
        l=l[['global_index','cell','visual_label']].copy();l['panel']=name
        query.append(s);labels.append(l)
    q=pd.concat(query,ignore_index=True)
    W,b=load_decoder(P.B.PARAMS)
    rm,rv,ri=P.vectors(ref,W,b)
    qm,qv,qi=P.vectors(q,W,b)
    qm=qm.merge(pd.concat(labels,ignore_index=True),on=['panel','global_index','cell'],
                validate='one_to_one')
    assert len(qm)==272*64
    scores=np.full(len(qm),np.nan,np.float32)
    faiss.omp_set_num_threads(8)
    resource=faiss.StandardGpuResources()
    for src in sorted(qm.source.unique()):
        rp=np.flatnonzero(rm.source.to_numpy()!=src)
        qp=np.flatnonzero(qm.source.to_numpy()==src)
        index=faiss.index_cpu_to_gpu(resource,1,faiss.IndexFlatIP(P.D))
        index.add(np.ascontiguousarray(rv[rp]))
        dist,where=index.search(np.ascontiguousarray(qv[qp]),P.SEARCH_K)
        photos=rm.global_index.to_numpy(np.int64)[rp]
        for i,pos in enumerate(qp):
            seen=set();values=[]
            for similarity,j in zip(dist[i],where[i]):
                if j<0:continue
                photo=int(photos[j])
                if photo in seen:continue
                seen.add(photo);values.append(float(similarity))
                if len(values)==P.K:break
            assert len(values)==P.K,(src,int(pos),len(values))
            scores[pos]=np.mean(values)
        del index
        print('nondash reference',src,len(qp),'cells',flush=True)
    assert np.isfinite(scores).all()
    qm['nondash_reference_cosine']=scores
    old=pd.read_parquet(P.OUT/'cells.parquet',columns=['panel','global_index','cell',
                                                       'exterior_reference_cosine'])
    qm=qm.merge(old,on=['panel','global_index','cell'],validate='one_to_one')
    per=[]
    for (panel,g,src),x in qm.groupby(['panel','global_index','source']):
        z=x[x.visual_label.isin(['E','C'])]
        if z.visual_label.nunique()!=2:continue
        y=z.visual_label.eq('E')
        per.append(dict(panel=panel,global_index=int(g),source=src,
            nondash_auc_E=float(roc_auc_score(y,z.nondash_reference_cosine)),
            original_auc_E=float(roc_auc_score(y,z.exterior_reference_cosine))))
    p=pd.DataFrame(per);assert len(p)==100
    examples={}
    for g in [1226164,4976544,9767227,8879669,12295294,12721670,9807279,
              14251684,6950956,3196022]:
        x=qm[qm.global_index.eq(g)]
        if len(x):examples[str(g)]=dict(
            median=float(x.nondash_reference_cosine.median()),
            bottom_median=float(x[x.cell>=56].nondash_reference_cosine.median()),
            E_median=float(x[x.visual_label.eq('E')].nondash_reference_cosine.median())
                if x.visual_label.eq('E').any() else None,
            C_median=float(x[x.visual_label.eq('C')].nondash_reference_cosine.median())
                if x.visual_label.eq('C').any() else None)
    OUT.mkdir(exist_ok=True)
    qm.to_parquet(OUT/'cells.parquet',index=False)
    p.to_csv(OUT/'per_photo.csv',index=False)
    (OUT/'complete.json').write_text(json.dumps(dict(complete=True,
        reference_photos=200,query_photos=272,mixed_photos=100,
        nondash_mean_auc_E=float(p.nondash_auc_E.mean()),
        original_mean_auc_E=float(p.original_auc_E.mean()),
        source_means={str(src):dict(count=int(len(x)),
            nondash_auc_E=float(x.nondash_auc_E.mean()),
            original_auc_E=float(x.original_auc_E.mean()))
            for src,x in p.groupby('source')},
        panel_means=p.groupby('panel')[['nondash_auc_E','original_auc_E']].mean().to_dict('index'),
        examples=examples,reference_inputs=ri,query_inputs=qi,
        inputs={str(f):sha(f) for f in [SPEC,Path(__file__),Path(P.__file__),P.B.PARAMS,
            P.OUT/'reference_selected.parquet',P.OUT/'complete.json']},
        products={x:sha(OUT/x) for x in ['cells.parquet','per_photo.csv']},
        scope='Matched-cell restricted-reference sensitivity; no automatic query exclusion or mask'),
        indent=2)+'\n')
    print('nondash reference AUC',p.nondash_auc_E.mean(),
          'original AUC',p.original_auc_E.mean())


if __name__=='__main__':run()
