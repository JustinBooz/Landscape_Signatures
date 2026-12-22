#!/usr/bin/env python3
"""Same-process model persistence for frozen source-balanced region sample."""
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

from fit_source_balanced_region_context import ROOT,GP,OUT as BASE,DICT,SEED,challenge_vectors

SPEC=ROOT/'v2/source_balanced_region_context_v2_20260924.md'
LABELS=ROOT/'v2/exterior_region_part_challenge_labels_20260924.json'
OUT=BASE/'model_v2'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    extracted=json.loads((BASE/'extract.done.json').read_text())
    assert extracted['complete'] and extracted['regions']==262144
    x=np.load(BASE/'training_vectors.npy',mmap_mode='r').astype(np.float32)
    selected=pd.read_parquet(BASE/'selected_images.parquet')
    assert x.shape==(262144,1024) and len(selected)==4096
    OUT.mkdir(exist_ok=True)
    pca=PCA(n_components=64,svd_solver='randomized',random_state=SEED)
    pca.fit(x)
    # Score the training set through the same public transform used for
    # every later cell. fit_transform uses a distinct numerical path.
    y=pca.transform(x)
    pca_path=OUT/'pca64.joblib';joblib.dump(pca,pca_path,compress=3)
    atoms=np.load(DICT,mmap_mode='r')
    ref,rx,tmeta,tx=challenge_vectors(atoms)
    ry=pca.transform(rx);ty=pca.transform(tx)
    labels=json.loads(LABELS.read_text())['labels']
    train_records=[];challenge_records=[];external_records=[];products=[pca_path]
    models=[]
    for k in (64,128):
        km=KMeans(n_clusters=k,random_state=SEED,n_init=10)
        km.fit(y)
        # sklearn's labels_ may differ by a few boundary points from
        # predict() on its final persisted centroids. The deployable
        # assignment is the latter, identically recomputable after reload.
        tr=km.predict(y)
        path=OUT/f'k{k}.joblib';joblib.dump(km,path,compress=3);products.append(path)
        rc=km.predict(ry).reshape(128,64);tc=km.predict(ty)
        train_records.append(pd.DataFrame(dict(
            global_index=np.repeat(selected.global_index.to_numpy(),64),
            source=np.repeat(selected.source.to_numpy(),64),
            region=np.tile(np.arange(64),len(selected)),
            k=k,cluster=tr.astype(np.int16))))
        for rid,grid in labels.items():
            rid=int(rid)
            for region,(truth,cluster) in enumerate(zip(''.join(grid),rc[rid])):
                challenge_records.append(dict(k=k,review_id=rid,
                    image_uid=ref.iloc[rid].image_uid,source=ref.iloc[rid].source,
                    region=region,truth=truth,cluster=int(cluster)))
        for row,cluster in zip(tmeta.itertuples(),tc):
            external_records.append(dict(k=k,image_uid=row.image_uid,
                source=row.source,category=row.category,region=row.region,
                cluster=int(cluster)))
        reloaded=joblib.load(path)
        assert np.array_equal(reloaded.predict(y),tr)
        assert np.array_equal(reloaded.predict(ry).reshape(128,64),rc)
        assert np.array_equal(reloaded.predict(ty),tc)
        counts=pd.DataFrame(dict(source=np.repeat(selected.source.to_numpy(),64),
                                 cluster=tr)).groupby(['cluster','source']).size().rename('cells').reset_index()
        cp=OUT/f'k{k}_source_counts.csv';counts.to_csv(cp,index=False);products.append(cp)
        models.append(dict(k=k,clusters_with_all_8_sources=int(
            counts.groupby('cluster').source.nunique().eq(8).sum()),
            train_cluster_min=int(np.bincount(tr).min()),
            train_cluster_max=int(np.bincount(tr).max())))
        print('persisted K',k,'clusters',models[-1],flush=True)
    reloaded_y=joblib.load(pca_path).transform(x[:1024])
    assert np.allclose(reloaded_y,y[:1024],rtol=1e-5,atol=1e-5)
    assert all(np.array_equal(joblib.load(OUT/f'k{k}.joblib').predict(reloaded_y),
                              joblib.load(OUT/f'k{k}.joblib').predict(y[:1024]))
               for k in (64,128))
    tables={
        'training_assignments.parquet':pd.concat(train_records,ignore_index=True),
        'challenge_assignments.parquet':pd.DataFrame(challenge_records),
        'tunnel_assignments.parquet':pd.DataFrame(external_records),
    }
    for name,table in tables.items():
        p=OUT/name;table.to_parquet(p,index=False);products.append(p)
    report=dict(complete=True,fit_images=4096,fit_regions=len(x),
                pca_variance_64=float(pca.explained_variance_ratio_.sum()),
                models=models,exact_same_process_reload=True,
                environment=dict(numpy=np.__version__,scipy=scipy.__version__,
                                 sklearn=sklearn.__version__),
                inputs={str(p):sha(p) for p in [SPEC,Path(__file__),
                        BASE/'extract.done.json',BASE/'training_vectors.npy',
                        BASE/'selected_images.parquet',LABELS]},
                products={p.name:sha(p) for p in products},
                scope='Persisted unlabeled source-balanced context fit; no exterior mask.')
    (OUT/'complete.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
