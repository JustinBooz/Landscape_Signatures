#!/usr/bin/env python3
"""Source-stratified fixed-probe diagnostic on partial F3-L external panel."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common_caption_control_diagnostic import ROOT,C,TERMS,corr,sha
from score_f3_landscape_panel import BASE,identity,scores

SPEC=ROOT/'v2/f3_partial_external_source_diagnostic_20260924.md'

def main():
    fit=BASE/'iso';assert not (fit/'complete.json').exists()
    ext=fit/'partial_external_caption_preview';prev=json.loads((ext/'preview.json').read_text())
    assert prev['provisional']
    for n,h in prev['products'].items():assert sha(ext/n)==h
    panel=pd.read_parquet(ext/'panel.parquet');assert panel.image_uid.is_unique
    caption=pd.read_parquet(C/'caption_terms_cache.parquet');assert not caption.duplicated(['model','image_uid']).any()
    assert sha(C/'caption_terms_cache.parquet')==json.loads((C/'complete.json').read_text())['product_sha256']
    src=ROOT/'graph_pipeline/outputs_v2_vitl_iso/embeddings_normed.mmap'
    prepared=json.loads((BASE/'prepared.json').read_text());assert identity(src)==prepared['large_inputs'][str(src)]
    with np.load(fit/'iso_axes.npz') as z:mu=z['mean'];b=z['basis'][:,:8]
    mm=np.memmap(src,mode='r',dtype=np.float16,shape=(16576564,1024))
    rows=panel.global_index.to_numpy(np.int64);score=np.full((len(rows),8),np.nan,np.float32)
    for start in range(0,len(rows),1024):
        sl=slice(start,start+1024);score[sl]=scores(np.asarray(mm[rows[sl]],np.float32),mu,b)
    assert np.isfinite(score).all()
    out=fit/'partial_external_source_diagnostic';out.mkdir(exist_ok=True)
    np.save(out/'scores.npy',score)
    records=[];counts={}
    for source in sorted(panel.source.unique()):
        source_rows=panel.source.eq(source).to_numpy();counts[str(source)]=int(source_rows.sum())
        for model in sorted(caption.model.unique()):
            cap=caption[(caption.model==model)&caption.terms.map(len).gt(0)].set_index('image_uid')
            ix=np.flatnonzero(source_rows&panel.image_uid.isin(cap.index).to_numpy())
            if len(ix)<100:continue
            sub=panel.iloc[ix];terms=[set(t) for t in cap.loc[sub.image_uid,'terms']]
            y=np.array([[t in ts for t in TERMS] for ts in terms],float)
            co=corr(score[ix],y,sub.scene_weight.to_numpy(float))
            for axis in range(8):
                for j,term in enumerate(TERMS):
                    pos=int(y[:,j].sum());support=pos>=30 and len(ix)-pos>=30
                    records.append(dict(source=source,model=model,axis_0based=axis,term=term,
                                        rows=len(ix),positive=pos,supported=support,
                                        correlation=float(co[axis,j]) if support else np.nan))
    pd.DataFrame(records).to_parquet(out/'associations.parquet',index=False)
    receipt=dict(provisional=True,source_rows=counts,rows=len(panel),
                 inputs={str(p):sha(p) for p in [ext/'preview.json',ext/'panel.parquet',fit/'iso_axes.npz',C/'caption_terms_cache.parquet',SPEC,Path(__file__)]},
                 products={n:sha(out/n) for n in ['scores.npy','associations.parquet']},
                 scope='Exploratory source-specific caption associations on partial directions; no matched views or semantic admission.')
    (out/'diagnostic.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Source diagnostic',len(records),'records',flush=True)

if __name__=='__main__':main()
