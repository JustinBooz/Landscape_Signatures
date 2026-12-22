#!/usr/bin/env python3
"""Label-free AIM/V-JEPA/cross-family scene-context probe on fixed photos."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
REF=GP/'outputs_v2_7b/landscape_filter_20260923/reference.parquet'
BASE=GP/'outputs_v2_vitl_tunnel_filtered_20260924/exterior_region_atom_diagnostic'
CONTEXT=BASE/'context_probe'
TUN=GP/'outputs_v2_vitl_tunnel_filtered_20260924/tunnel_structural_challenge/full_photo_review/selection.parquet'
SPEC=ROOT/'v2/cross_backbone_scene_context_probe_20260924.md'
OUT=BASE/'cross_backbone_scene_probe'
SEED=20260924
VIEWS={'aim':['aim'],'vjepa':['vjepa2'],'cross_family':['7b','aim','vjepa2']}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()


def vectors(variant, global_rows):
    b=GP/f'outputs_v2_{variant}'
    shape=json.loads((b/'embeddings_normed_shape.json').read_text())
    assert shape['complete'] and shape['shape'][0]==16576564 and shape['dtype']=='float16'
    mm=np.memmap(b/'embeddings_normed.mmap',dtype=np.float16,mode='r',shape=tuple(shape['shape']))
    x=np.asarray(mm[global_rows],np.float32)
    n=np.linalg.norm(x,axis=1)
    assert np.isfinite(x).all() and (n>0).all()
    return x/n[:,None]


def main():
    assert json.loads((CONTEXT/'complete.json').read_text())['complete']
    ref=pd.read_parquet(REF).sort_values('review_id')
    tun=pd.read_parquet(TUN).sort_values('image_uid')
    assert len(ref)==128 and len(tun)==75
    allrows=np.r_[ref.global_index.to_numpy(np.int64),tun.global_index.to_numpy(np.int64)]
    ids=[]
    for v in ['7b','aim','vjepa2']:
        m=pd.read_parquet(GP/f'outputs_v2_{v}/manifest.parquet',columns=['global_index','image_id'],
                          filters=[('global_index','in',allrows.tolist())]).sort_values('global_index')
        assert len(m)==203 and m.global_index.is_unique and set(m.global_index)==set(allrows)
        ids.append(m.image_id.to_numpy())
    assert np.array_equal(ids[0],ids[1]) and np.array_equal(ids[0],ids[2])
    arrays={v:vectors(v,allrows) for v in ['7b','aim','vjepa2']}
    r=pd.read_parquet(CONTEXT/'assignments.parquet')
    t=pd.read_parquet(CONTEXT/'tunnel_assignments.parquet')
    challenge=sorted(r.loc[r.split=='challenge','review_id'].unique())
    train=~ref.review_id.isin(challenge).to_numpy()
    assert len(challenge)==18 and train.sum()==110
    results=[];products=[]
    OUT.mkdir(exist_ok=True)
    for name,vs in VIEWS.items():
        x=np.concatenate([arrays[v]/np.sqrt(len(vs)) for v in vs],axis=1)
        pca=PCA(n_components=32,random_state=SEED,svd_solver='randomized')
        pca.fit(x[:128][train])
        projected=pca.transform(x)
        km=KMeans(n_clusters=8,random_state=SEED,n_init=10)
        km.fit(projected[:128][train])
        scene=km.predict(projected)
        lookup=dict(zip(ref.image_uid,scene[:128]))
        rc=r.copy();rc['scene_cluster']=rc.image_uid.map(lookup)
        assert rc.scene_cluster.notna().all()
        tc=t.copy();tc['scene_cluster']=tc.image_uid.map(dict(zip(tun.image_uid,scene[128:])))
        assert tc.scene_cluster.notna().all()
        a=rc[(rc.split=='challenge')&(rc.cluster==31)].groupby(
            ['scene_cluster','truth','review_id']).size().rename('cells').reset_index()
        b=tc[tc.cluster==31].groupby(['scene_cluster','category','source']).agg(
            cells=('region','size'),photos=('image_uid','nunique')).reset_index()
        pa=OUT/f'{name}_challenge.csv';pb=OUT/f'{name}_external.csv'
        a.to_csv(pa,index=False);b.to_csv(pb,index=False)
        products += [pa,pb]
        results.append(dict(view=name,pca_variance_32=float(pca.explained_variance_ratio_.sum()),
                            challenge=a.groupby(['scene_cluster','truth']).cells.sum().reset_index().to_dict('records'),
                            external=b.to_dict('records')))
    report=dict(complete=True,fit_images=110,challenge_images=18,external_images=75,
                manifest_identity='all 203 global rows have equal image_id in DINOv3-7B, AIM-7B, V-JEPA2',
                results=results,
                inputs={str(p):sha(p) for p in [SPEC,REF,TUN,CONTEXT/'assignments.parquet',
                        CONTEXT/'tunnel_assignments.parquet',Path(__file__)]},
                products={str(p.name):sha(p) for p in products},
                scope='Selected-photo unlabeled context check; no certified exterior segmentation.')
    (OUT/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    for rr in results: print(rr['view'],rr['pca_variance_32'],rr['challenge'])


if __name__=='__main__':main()
