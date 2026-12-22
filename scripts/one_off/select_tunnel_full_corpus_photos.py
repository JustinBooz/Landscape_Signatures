#!/usr/bin/env python3
"""Deterministic caption-free photo selector on the attested 16.6M-row index."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
GP=ROOT/'graph_pipeline'
INDEX=GP/'outputs_v2_vitl_iso/f3_landscape_anchor_20260924/semantic_counterexamples/corpus_context'
MANIFEST=GP/'outputs_v2_7b/manifest.parquet'
OUT=GP/'outputs_v2_vitl_tunnel_filtered_20260924/tunnel_full_corpus_photo_probe'
SPEC=ROOT/'v2/tunnel_full_corpus_photo_probe_20260924.md'
N=16576564
SOURCES=('apple','commons','flickr','google','mapillary_expansion','mapillary_pano',
         'mapillary_pano_ch','mapillary_sequence')
BANDS=(('high',.16,1.0001,10),('transition',.08,.16,5),
       ('low_mid',.03,.08,3),('baseline',0,.03,2))


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):
            h.update(b)
    return h.hexdigest()


def main():
    receipt=json.loads((INDEX/'complete.json').read_text())
    assert receipt['complete'] and receipt['rows']==N and sha(INDEX/'scores.npy')==receipt['scores_sha256']
    scores=np.load(INDEX/'scores.npy',mmap_mode='r')
    assert scores.shape==(N,4) and scores.dtype==np.float32
    score=np.asarray(scores[:,0])
    manifest_cols=['global_index','image_uid','source','lv95_easting','lv95_northing',
                   'embedding_file','sample_key','image_type']
    m=pd.read_parquet(MANIFEST,columns=manifest_cols)
    assert len(m)==N and np.array_equal(m.global_index.to_numpy(np.int64),np.arange(N))
    assert m.image_uid.is_unique and np.isfinite(m.lv95_easting).all() and np.isfinite(m.lv95_northing).all()
    assert set(m.source.unique())==set(SOURCES)
    source=m.source.to_numpy()
    east=np.floor(m.lv95_easting.to_numpy(np.float64)/1000).astype(np.int32)
    north=np.floor(m.lv95_northing.to_numpy(np.float64)/1000).astype(np.int32)
    uids=m.image_uid.to_numpy()
    selected=[];counts=[]
    for name in SOURCES:
        source_mask=source==name
        for band,lo,hi,quota in BANDS:
            candidates=np.flatnonzero(source_mask & np.isfinite(score) & (score>=lo) & (score<hi))
            best={}
            for i in candidates:
                ii=int(i);cell=(int(east[ii]),int(north[ii]))
                h=hashlib.sha256(f'tunnel-full-corpus-photo-v1|{uids[ii]}'.encode()).hexdigest()
                if cell not in best or h<best[cell][0]:
                    best[cell]=(h,ii)
            winners=sorted(best.values())[:quota]
            for h,ii in winners:
                row=m.iloc[ii]
                selected.append(dict(image_uid=row.image_uid,global_index=ii,source=name,band=band,
                    tunnel_mass=float(score[ii]),cell_e=int(east[ii]),cell_n=int(north[ii]),
                    selector_hash=h,embedding_file=row.embedding_file,sample_key=row.sample_key,
                    image_type=row.image_type))
            counts.append(dict(source=name,band=band,eligible_rows=len(candidates),
                               eligible_cells=len(best),quota=quota,selected=len(winners)))
            print(name,band,len(candidates),'rows',len(best),'cells',len(winners),'selected',flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    sel=pd.DataFrame(selected)
    assert sel.image_uid.is_unique and sel.global_index.is_unique
    sel.to_parquet(OUT/'selection.parquet',index=False)
    pd.DataFrame(counts).to_csv(OUT/'support.csv',index=False)
    result=dict(complete=True,selected=len(sel),rows=N,
        inputs={str(p):sha(p) for p in [INDEX/'complete.json',MANIFEST,SPEC,Path(__file__)]},
        products={n:sha(OUT/n) for n in ['selection.parquet','support.csv']},
        scope='Caption-free source/mass/cell/UID-hash selection on complete 16.6M-row atom index; photos not yet rendered.')
    (OUT/'selection.complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print('complete selection',len(sel),flush=True)


if __name__=='__main__':
    main()
