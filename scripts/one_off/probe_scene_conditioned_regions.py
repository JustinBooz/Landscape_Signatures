#!/usr/bin/env python3
"""Probe scene-atom context for ambiguous ViT-L region-context clusters."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
INDEX = GP / 'outputs_v2_7b/landscape_signal_index_20260923/scene_csr'
REF = GP / 'outputs_v2_7b/landscape_filter_20260923/reference.parquet'
BASE = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/exterior_region_atom_diagnostic'
CONTEXT = BASE / 'context_probe'
TUN = GP / 'outputs_v2_vitl_tunnel_filtered_20260924/tunnel_structural_challenge/full_photo_review/selection.parquet'
SPEC = ROOT / 'v2/scene_conditioned_region_probe_20260924.md'
OUT = BASE / 'scene_conditioned_probe'
SEED = 20260924


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def scene_matrix(global_rows):
    ip = np.load(INDEX / 'indptr.npy', mmap_mode='r')
    ix = np.load(INDEX / 'indices.npy', mmap_mode='r')
    val = np.load(INDEX / 'data.npy', mmap_mode='r')
    assert len(ip) == 16576565
    ptr = [0];indices=[];values=[]
    for g in global_rows:
        a,b = int(ip[int(g)]),int(ip[int(g)+1])
        i = np.array(ix[a:b], np.int32);v=np.array(val[a:b], np.float32)
        assert len(i) and np.isfinite(v).all() and (v>=0).all()
        indices.append(i);values.append(v);ptr.append(ptr[-1]+len(i))
    z=sparse.csr_matrix((np.concatenate(values),np.concatenate(indices),
                         np.asarray(ptr,np.int32)),shape=(len(global_rows),32768))
    n=np.sqrt(z.multiply(z).sum(axis=1)).A.ravel()
    assert (n>0).all()
    return sparse.diags(1/n)@z


def main():
    assert json.loads((CONTEXT/'complete.json').read_text())['complete']
    ref=pd.read_parquet(REF).sort_values('review_id')
    assert np.array_equal(ref.review_id.to_numpy(),np.arange(128))
    regions=pd.read_parquet(CONTEXT/'assignments.parquet')
    challenge=sorted(regions.loc[regions.split=='challenge','review_id'].unique())
    assert len(challenge)==18
    z=scene_matrix(ref.global_index.to_numpy())
    train=~ref.review_id.isin(challenge).to_numpy()
    svd=TruncatedSVD(n_components=32,random_state=SEED,n_iter=7)
    x=svd.fit_transform(z[train]);allx=svd.transform(z)
    km=KMeans(n_clusters=8,random_state=SEED,n_init=10)
    km.fit(x)
    ref=ref[['review_id','image_uid','source','global_index']].copy()
    ref['scene_cluster']=km.predict(allx)
    assert ref.image_uid.is_unique
    regions=regions.merge(ref[['image_uid','scene_cluster']],on='image_uid',validate='many_to_one')
    OUT.mkdir(exist_ok=True)
    regions.to_parquet(OUT/'challenge_region_scene.parquet',index=False)
    t=pd.read_parquet(CONTEXT/'tunnel_assignments.parquet')
    tt=pd.read_parquet(TUN)
    assert set(t.image_uid)==set(tt.image_uid)
    tz=scene_matrix(tt.global_index.to_numpy())
    tt=tt[['image_uid','global_index']].copy()
    tt['scene_cluster']=km.predict(svd.transform(tz))
    t=t.merge(tt[['image_uid','scene_cluster']],on='image_uid',validate='many_to_one')
    t.to_parquet(OUT/'tunnel_region_scene.parquet',index=False)
    ch=regions[(regions.split=='challenge')&(regions.cluster==31)].groupby(
        ['scene_cluster','truth','review_id']).size().rename('cells').reset_index()
    ch.to_csv(OUT/'ambiguous_cluster31_challenge.csv',index=False)
    ex=t[t.cluster==31].groupby(['scene_cluster','category','source']).agg(
        cells=('region','size'),photos=('image_uid','nunique')).reset_index()
    ex.to_csv(OUT/'ambiguous_cluster31_external.csv',index=False)
    summary=dict(complete=True,fit_images=int(train.sum()),challenge_images=len(challenge),
                 external_tunnel_images=len(tt),svd_variance_32=float(svd.explained_variance_ratio_.sum()),
                 inputs={str(p):sha(p) for p in [SPEC,REF,CONTEXT/'assignments.parquet',
                         CONTEXT/'tunnel_assignments.parquet',TUN,Path(__file__)]},
                 products={p:sha(OUT/p) for p in ['challenge_region_scene.parquet',
                         'tunnel_region_scene.parquet','ambiguous_cluster31_challenge.csv',
                         'ambiguous_cluster31_external.csv']},
                 scope='Unsupervised selected-photo scene-context feasibility check; not a mask.')
    (OUT/'complete.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('SVD32 variance',summary['svd_variance_32'])
    print(ch.groupby(['scene_cluster','truth']).cells.sum().unstack(fill_value=0).to_string())
    print(ex.to_string(index=False))


if __name__=='__main__':main()
