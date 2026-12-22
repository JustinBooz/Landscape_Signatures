#!/usr/bin/env python3
"""Independent-UID caption probe on eight saved, uncertified F3-L iso axes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from common_caption_control_diagnostic import ROOT,C,P,sha
from score_f3_landscape_panel import BASE,identity,scores
from f3_landscape_external_caption_check import metadata,probe,MANIFEST
from partial_f3_caption_preview import numerical_lines,LOG

SPEC=ROOT/'v2/f3_landscape_partial_external_preview_20260924.md'

def main():
    fit=BASE/'iso';assert not (fit/'complete.json').exists()
    numerical_lines(LOG)
    prep=json.loads((BASE/'prepared.json').read_text());assert prep['complete']
    src=ROOT/'graph_pipeline/outputs_v2_vitl_iso/embeddings_normed.mmap'
    assert identity(src)==prep['large_inputs'][str(src)]
    assert sha(BASE/'alignment.parquet')==prep['products']['alignment.parquet']
    old=json.loads((P/'complete.json').read_text());assert sha(P/'pool.parquet')==old['products']['pool.parquet']
    capreceipt=json.loads((C/'complete.json').read_text());assert sha(C/'caption_terms_cache.parquet')==capreceipt['product_sha256']
    caption=pd.read_parquet(C/'caption_terms_cache.parquet');assert not caption.duplicated(['model','image_uid']).any()
    discover=pd.read_parquet(BASE/'alignment.parquet',columns=['image_uid']).image_uid
    previous=pd.read_parquet(P/'pool.parquet',columns=['image_uid']).image_uid
    pf=pq.ParquetFile(MANIFEST)
    cols=['image_uid','global_index','lv95_easting','lv95_northing','source']
    panel=metadata(set(caption.image_uid),discover,previous,pf.iter_batches(batch_size=131072,columns=cols))
    candidate=len(panel)
    panel=panel[np.isfinite(panel[['lv95_easting','lv95_northing']]).all(axis=1)].copy()
    coordinates_valid=len(panel)
    panel=panel.sort_values('image_uid').reset_index(drop=True)
    assert panel.global_index.between(0,16576563).all()
    with np.load(fit/'iso_axes.npz') as z:mu=z['mean'];b=z['basis'][:,:8]
    assert b.shape==(1024,8)
    mm=np.memmap(src,mode='r',dtype=np.float16,shape=(16576564,1024))
    rows=panel.global_index.to_numpy(np.int64);values=np.full((len(rows),8),np.nan,np.float32)
    for start in range(0,len(rows),1024):
        sl=slice(start,start+1024);values[sl]=scores(np.asarray(mm[rows[sl]],np.float32),mu,b)
    good=np.isfinite(values).all(1);panel=panel.loc[good].reset_index(drop=True);values=values[good]
    xy=panel[['lv95_easting','lv95_northing']].to_numpy(float)
    _,inv,cnt=np.unique(xy,axis=0,return_inverse=True,return_counts=True)
    panel['scene_weight']=1/cnt[inv]
    caption=caption[caption.image_uid.isin(panel.image_uid)]
    table,counts=probe(values,caption,panel)
    out=fit/'partial_external_caption_preview';out.mkdir(exist_ok=True)
    table.to_parquet(out/'associations.parquet',index=False);panel.to_parquet(out/'panel.parquet',index=False)
    report=dict(provisional=True,candidate_uids=candidate,coordinates_valid=coordinates_valid,
                vector_valid=len(panel),models=counts,
                products={n:sha(out/n) for n in ['associations.parquet','panel.parquet']},
                inputs={str(p):sha(p) for p in [fit/'iso_axes.npz',LOG,BASE/'prepared.json',BASE/'alignment.parquet',MANIFEST,P/'pool.parquet',C/'caption_terms_cache.parquet',SPEC,Path(__file__)]},
                scope='Unused caption UIDs on saved, uncertified iso directions 0–7; no fitted report or semantic admission.')
    (out/'preview.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Provisional external caption preview',len(panel),'images',flush=True)

if __name__=='__main__':main()
