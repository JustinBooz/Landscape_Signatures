#!/usr/bin/env python3
"""Checkpointed unlabeled 262k-cell ViT-L atom-context fit and challenges."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
INDEX=GP/'outputs_v2_7b/landscape_signal_index_20260923'
CODES=GP/'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/codes'
DICT=GP/'outputs_v2_vitl/region_sae/lattice8_vitl_m32768_k64_s0_conv/atoms.npy'
REF=GP/'outputs_v2_7b/landscape_filter_20260923'
TUN=GP/'outputs_v2_vitl_tunnel_filtered_20260924/tunnel_structural_challenge/full_photo_review'
LABELS=ROOT/'v2/exterior_region_part_challenge_labels_20260924.json'
SPEC=ROOT/'v2/source_balanced_region_context_20260924.md'
OUT=GP/'outputs_v2_vitl_tunnel_filtered_20260924/source_balanced_region_context'
SEED=20260924
PREFIXES={
    'apple':'fov_capped__corrected-apple',
    'commons':'native__corrected-commonscore',
    'flickr':'native__corrected-flickrcore',
    'google':'fov90__corrected-google',
    'mapillary_expansion':'native_corrected__expansion-mapillary_expansion',
    'mapillary_pano':'fov90__corrected-mapillary_pano',
    'mapillary_pano_ch':'fov90__corrected-mapillary_pano_ch',
    'mapillary_sequence':'native__corrected-mapillary_sequence',
}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()


def write_json(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    os.replace(tmp,path)


def source(stem):
    match=[s for s,p in PREFIXES.items() if stem.startswith(p+'-')]
    assert len(match)==1,stem
    return match[0]


def selected_shards(inventory):
    groups={s:[] for s in PREFIXES}
    for x in inventory:groups[source(x['stem'])].append(x)
    selected=[]
    for s,items in groups.items():
        items=sorted(items,key=lambda x:x['stem'])
        assert len(items)>=4
        indices=[int(round(q*(len(items)-1))) for q in (.10,.35,.65,.90)]
        assert len(set(indices))==4
        selected.extend((s,items[k]) for k in indices)
    assert len(selected)==32
    return selected


def normalize(x):
    x=np.asarray(x,np.float32)
    n=np.linalg.norm(x,axis=1)
    assert np.isfinite(x).all() and (n>0).all()
    return x/n[:,None]


def battery():
    inventory=json.loads((INDEX/'inventory.json').read_text())
    chosen=selected_shards(inventory)
    assert len(chosen)==32
    assert all(sum(s==source for source,_ in chosen)==4 for s in PREFIXES)
    x=np.array([[3.,4.],[5.,12.]],np.float32)
    n=normalize(x)
    assert np.allclose(np.linalg.norm(n,axis=1),1)
    z=sparse.csr_matrix([[1.,0.,2.],[0.,3.,0.]],dtype=np.float32)
    a=np.array([[1.,0.],[0.,1.],[2.,0.]],np.float32)
    assert np.allclose(z@a,[[5.,0.],[0.,3.]])
    original_shard=np.array([0,1,0],np.int16)
    original_local=np.array([0,0,1],np.int32)
    gi=np.array([0,2],np.int32)
    assert np.all(original_shard[gi]==0)
    assert np.array_equal(original_local[gi],np.arange(2))
    OUT.mkdir(exist_ok=True)
    write_json(OUT/'battery.json',dict(complete=True,checks=5,
               inputs={str(p):sha(p) for p in [SPEC,Path(__file__)]}))
    print('battery PASS 5')


def extract():
    OUT.mkdir(exist_ok=True)
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['complete'] and cert['inputs'][str(SPEC)]==sha(SPEC)
    assert cert['inputs'][str(Path(__file__))]==sha(Path(__file__))
    done=OUT/'extract.done.json'
    if done.exists():
        r=json.loads(done.read_text())
        assert r['complete'] and all(sha(OUT/p)==h for p,h in r['products'].items())
        return
    inventory=json.loads((INDEX/'inventory.json').read_text())
    chosen=selected_shards(inventory)
    original_shard=np.load(INDEX/'native_shard.npy',mmap_mode='r')
    original_local=np.load(INDEX/'native_local.npy',mmap_mode='r')
    decoded=np.load(INDEX/'patch_decode_valid.npy',mmap_mode='r')
    ref=pd.read_parquet(REF/'reference.parquet')
    tun=pd.read_parquet(TUN/'selection.parquet')
    held=set(ref.global_index)|set(tun.global_index)
    assert len(held)==203
    atoms=np.load(DICT,mmap_mode='r')
    assert atoms.shape==(32768,1024)
    rng=np.random.default_rng(SEED)
    vectors=[];records=[]
    for s,item in chosen:
        stem=item['stem'];shard=int(item['shard'])
        gi=np.load(CODES/f'{stem}.global_index.npy')
        norm=np.load(CODES/f'{stem}.norms.npy').reshape(len(gi),64)
        assert np.all(original_shard[gi]==shard)
        assert np.array_equal(original_local[gi],np.arange(len(gi)))
        good=np.all(np.isfinite(norm)&(norm>0),axis=1)&decoded[gi]
        good &= ~np.isin(gi,list(held))
        options=np.flatnonzero(good)
        assert len(options)>=128,(stem,len(options))
        picked=np.sort(rng.choice(options,128,replace=False))
        with np.load(CODES/f'{stem}.codes.npz',allow_pickle=False) as p:
            z=sparse.csr_matrix((p['data'].astype(np.float32),p['indices'],
                                 p['indptr']),shape=tuple(p['shape']))
        assert z.shape==(len(gi)*64,32768)
        rr=np.concatenate([np.arange(k*64,(k+1)*64) for k in picked])
        x=normalize(z[rr]@atoms)
        assert x.shape==(128*64,1024)
        vectors.append(x.astype(np.float16))
        records.extend(dict(source=s,stem=stem,shard=shard,
                            global_index=int(gi[k]),local=int(k)) for k in picked)
        print('extracted',s,stem,len(picked),flush=True)
    data=np.concatenate(vectors)
    assert data.shape==(4096*64,1024)
    np.save(OUT/'training_vectors.npy',data)
    pd.DataFrame(records).to_parquet(OUT/'selected_images.parquet',index=False)
    report=dict(complete=True,images=4096,regions=len(data),sources=8,shards=32,
                inputs={str(p):sha(p) for p in [SPEC,Path(__file__),DICT,
                         INDEX/'complete.json',REF/'reference.parquet',TUN/'selection.parquet']},
                products={p:sha(OUT/p) for p in ['training_vectors.npy','selected_images.parquet']})
    write_json(done,report)


def challenge_vectors(atoms):
    ref=pd.read_parquet(REF/'reference.parquet').sort_values('review_id')
    assert np.array_equal(ref.review_id.to_numpy(),np.arange(128))
    rz=sparse.vstack([sparse.load_npz(REF/'features'/f'{i:03d}.npz') for i in range(128)],format='csr')
    rx=normalize(rz@atoms)
    from probe_region_atom_context import tunnel_codes
    tz,tmeta=tunnel_codes()
    tx=normalize(tz@atoms)
    return ref,rx,tmeta,tx


def fit():
    extract()
    done=OUT/'fit.done.json'
    if done.exists():
        r=json.loads(done.read_text())
        assert r['complete'] and all(sha(OUT/p)==h for p,h in r['products'].items())
        return
    x=np.load(OUT/'training_vectors.npy',mmap_mode='r').astype(np.float32)
    assert x.shape==(262144,1024)
    pca=PCA(n_components=64,svd_solver='randomized',random_state=SEED)
    y=pca.fit_transform(x)
    atoms=np.load(DICT,mmap_mode='r')
    ref,rx,tmeta,tx=challenge_vectors(atoms)
    ry=pca.transform(rx);ty=pca.transform(tx)
    labels=json.loads(LABELS.read_text())['labels']
    frame=[];external=[];models=[]
    for k in (64,128):
        km=KMeans(n_clusters=k,random_state=SEED,n_init=10)
        training=km.fit_predict(y)
        rc=km.predict(ry).reshape(128,64)
        tc=km.predict(ty)
        for rid,grid in labels.items():
            rid=int(rid)
            for region,(truth,cluster) in enumerate(zip(''.join(grid),rc[rid])):
                frame.append(dict(k=k,review_id=rid,image_uid=ref.iloc[rid].image_uid,
                                  source=ref.iloc[rid].source,region=region,
                                  truth=truth,cluster=int(cluster)))
        for row,cluster in zip(tmeta.itertuples(),tc):
            external.append(dict(k=k,image_uid=row.image_uid,source=row.source,
                                 category=row.category,region=row.region,cluster=int(cluster)))
        counts=pd.DataFrame(dict(cluster=training,source=np.repeat(
            pd.read_parquet(OUT/'selected_images.parquet').source.to_numpy(),64)))
        source_counts=counts.groupby(['cluster','source']).size().rename('cells').reset_index()
        source_counts.to_csv(OUT/f'k{k}_source_counts.csv',index=False)
        models.append(dict(k=k,train_cluster_min=int(np.bincount(training).min()),
                           train_cluster_max=int(np.bincount(training).max()),
                           train_sources_per_cluster=source_counts.groupby('cluster').source.nunique().describe().to_dict()))
        print('fit K',k,'cluster sizes',models[-1]['train_cluster_min'],models[-1]['train_cluster_max'],flush=True)
    pd.DataFrame(frame).to_parquet(OUT/'challenge_assignments.parquet',index=False)
    pd.DataFrame(external).to_parquet(OUT/'tunnel_assignments.parquet',index=False)
    report=dict(complete=True,fit_images=4096,fit_regions=len(x),
                pca_variance_64=float(pca.explained_variance_ratio_.sum()),models=models,
                inputs={str(p):sha(p) for p in [SPEC,Path(__file__),OUT/'extract.done.json',LABELS]},
                products={p:sha(OUT/p) for p in ['challenge_assignments.parquet',
                         'tunnel_assignments.parquet','k64_source_counts.csv','k128_source_counts.csv']},
                scope='Unlabeled source-balanced exploratory context fit; no certified mask.')
    write_json(done,report)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['battery','extract','fit'])
    a=ap.parse_args()
    if a.stage=='battery':battery()
    elif a.stage=='extract':extract()
    else:fit()
