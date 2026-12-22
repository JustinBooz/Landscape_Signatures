#!/usr/bin/env python3
"""Exact refit-and-match export for preregistered region-context models."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from fit_source_balanced_region_context import ROOT,GP,OUT,DICT,SEED,challenge_vectors

SPEC=ROOT/'v2/source_balanced_region_model_export_20260924.md'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    fit=json.loads((OUT/'fit.done.json').read_text())
    assert fit['complete'] and fit['fit_regions']==262144
    target=pd.read_parquet(OUT/'challenge_assignments.parquet')
    selected=pd.read_parquet(OUT/'selected_images.parquet')
    assert len(selected)==4096 and len(target)==18*64*2
    x=np.load(OUT/'training_vectors.npy',mmap_mode='r').astype(np.float32)
    assert x.shape==(262144,1024)
    pca=PCA(n_components=64,svd_solver='randomized',random_state=SEED)
    y=pca.fit_transform(x)
    assert abs(float(pca.explained_variance_ratio_.sum())-fit['pca_variance_64'])<1e-7
    atoms=np.load(DICT,mmap_mode='r')
    ref,rx,_,_=challenge_vectors(atoms)
    ry=pca.transform(rx)
    records=[];models={}
    for k in (64,128):
        km=KMeans(n_clusters=k,random_state=SEED,n_init=10)
        train=km.fit_predict(y)
        predicted=km.predict(ry).reshape(128,64)
        reported=target[target.k==k].sort_values(['review_id','region'])
        expected=np.array([predicted[int(r.review_id),int(r.region)]
                           for r in reported.itertuples()])
        assert np.array_equal(expected,reported.cluster.to_numpy()),f'challenge drift K{k}'
        count=pd.DataFrame(dict(cluster=train,source=np.repeat(selected.source.to_numpy(),64)))
        count=count.groupby(['cluster','source']).size().rename('cells').reset_index()
        old=pd.read_csv(OUT/f'k{k}_source_counts.csv')
        pd.testing.assert_frame_equal(count,old,check_dtype=False)
        records.append(pd.DataFrame(dict(global_index=np.repeat(selected.global_index.to_numpy(),64),
                                         region=np.tile(np.arange(64),len(selected)),
                                         k=k,cluster=train.astype(np.int16))))
        models[k]=km
    out=OUT/'model_export';out.mkdir(exist_ok=True)
    joblib.dump(pca,out/'pca64.joblib',compress=3)
    for k,model in models.items():joblib.dump(model,out/f'k{k}.joblib',compress=3)
    pd.concat(records,ignore_index=True).to_parquet(out/'training_assignments.parquet',index=False)
    products=['pca64.joblib','k64.joblib','k128.joblib','training_assignments.parquet']
    report=dict(complete=True,fit_regions=len(x),exact_training_counts=True,
                exact_challenge_assignments=True,environment=dict(
                    numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
                inputs={str(p):sha(p) for p in [SPEC,Path(__file__),OUT/'fit.done.json',
                         OUT/'training_vectors.npy',OUT/'selected_images.parquet',
                         OUT/'challenge_assignments.parquet']},
                products={p:sha(out/p) for p in products},
                scope='Exact persisted context fit; no cluster semantic certificate or mask.')
    (out/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print('model export complete',len(x),flush=True)


if __name__=='__main__':main()
