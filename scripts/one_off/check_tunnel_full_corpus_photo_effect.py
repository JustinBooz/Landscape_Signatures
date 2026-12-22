#!/usr/bin/env python3
"""Exact original/corrected ViT-L movement on 160 source-balanced photos."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'graph_pipeline/outputs_v2_vitl_tunnel_filtered_20260924'
OUT=BASE/'tunnel_full_corpus_photo_probe'
OLD=Path('/media/jubooz/DISK_2/v2_vitl_iso/embeddings_normed.mmap')
NEW=BASE/'iso_embeddings_normed.mmap'
N,D=16576564,1024


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):
            h.update(b)
    return h.hexdigest()


def ident(path):
    st=path.stat();assert st.st_size==N*D*2
    return dict(path=str(path),bytes=st.st_size,mtime_ns=st.st_mtime_ns)


def main():
    assert json.loads((OUT/'visual_review.complete.json').read_text())['complete']
    assert json.loads((BASE/'complete.json').read_text())['complete']
    d=pd.read_parquet(OUT/'visual_review.parquet')
    assert len(d)==160 and d.image_uid.is_unique
    g=d.global_index.to_numpy(np.int64)
    old=np.memmap(OLD,dtype=np.float16,mode='r',shape=(N,D))
    new=np.memmap(NEW,dtype=np.float16,mode='r',shape=(N,D))
    x,y=np.asarray(old[g],np.float32),np.asarray(new[g],np.float32)
    nx,ny=np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1)
    assert np.all((nx>.999)&(nx<1.001)&(ny>.999)&(ny<1.001))
    d['cos_old_new']=np.einsum('ij,ij->i',x,y)/(nx*ny)
    d['l2_old_new']=np.linalg.norm(x-y,axis=1)
    d.to_parquet(OUT/'visual_effect.parquet',index=False)
    summary=d.groupby(['band','category']).agg(n=('image_uid','size'),
        mass_median=('tunnel_mass','median'),cosine_median=('cos_old_new','median'),
        cosine_min=('cos_old_new','min'),cosine_max=('cos_old_new','max')).reset_index()
    summary.to_csv(OUT/'visual_effect_summary.csv',index=False)
    result=dict(complete=True,rows=len(d),old=ident(OLD),corrected=ident(NEW),
        inputs={str(p):sha(p) for p in [OUT/'visual_review.complete.json',OUT/'visual_review.parquet',
                                        BASE/'complete.json',Path(__file__)]},
        products={n:sha(OUT/n) for n in ['visual_effect.parquet','visual_effect_summary.csv']},
        scope='Score-stratified visually reviewed full-corpus photos; no semantic removal rate or population accuracy.')
    (OUT/'visual_effect.complete.json').write_text(json.dumps(result,indent=2)+'\n')
    print(summary.to_string(index=False))


if __name__=='__main__':main()
