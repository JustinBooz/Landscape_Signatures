#!/usr/bin/env python3
"""Exploratory caption probes on saved pre-report F3-L iso directions."""
import json,re
from pathlib import Path
import numpy as np
import pandas as pd
from common_caption_control_diagnostic import ROOT,C,P,TERMS,corr,sha
from score_f3_landscape_panel import BASE,identity,scores

SPEC=ROOT/'v2/f3_landscape_partial_preview_20260924.md'
LOG=ROOT/'v2_data/logs/f3_landscape_anchor_20260924.log'

def numerical_lines(path):
    lines=path.read_text().splitlines();found={}
    pat=re.compile(r'^\[s32\] k=(\d+): lam ([0-9.]+) defl ([0-9.]+)/null95 ([0-9.]+) cos ([0-9.]+) pair ([0-9.]+) ho ([0-9.]+)$')
    for line in lines:
        m=pat.match(line)
        if m:
            k=int(m.group(1));found[k]=[float(x) for x in m.groups()[1:]]
    assert all(i in found for i in range(8))
    for i in range(8):
        lam,obs,thr,cos,pair,ho=found[i]
        assert obs>thr and cos>=.8 and pair>=.3 and ho>=.3
    return found

def main():
    fit=BASE/'iso';assert not (fit/'complete.json').exists(),'Official fit exists; use it'
    found=numerical_lines(LOG)
    prepared=json.loads((BASE/'prepared.json').read_text());assert prepared['complete']
    source=ROOT/'graph_pipeline/outputs_v2_vitl_iso/embeddings_normed.mmap'
    assert identity(source)==prepared['large_inputs'][str(source)]
    prior=json.loads((P/'complete.json').read_text())
    assert sha(P/'pool.parquet')==prior['products']['pool.parquet']
    caprec=json.loads((C/'complete.json').read_text())
    assert sha(C/'caption_terms_cache.parquet')==caprec['product_sha256']
    with np.load(fit/'iso_axes.npz') as z:
        b=z['basis'][:,:8];mu=z['mean']
    assert b.shape==(1024,8) and mu.shape==(1024,)
    pool=pd.read_parquet(P/'pool.parquet')
    assert pool.image_uid.is_unique and pool.native_7b_row.between(0,16576563).all()
    mm=np.memmap(source,mode='r',dtype=np.float16,shape=(16576564,1024));s=np.full((len(pool),8),np.nan,np.float32)
    rows=pool.native_7b_row.to_numpy(np.int64)
    for j in range(0,len(rows),1024):
        sl=slice(j,j+1024);s[sl]=scores(np.asarray(mm[rows[sl]],np.float32),mu,b)
    captions=pd.read_parquet(C/'caption_terms_cache.parquet');assert not captions.duplicated(['model','image_uid']).any()
    frame=pool.fold.isin([2,3]).to_numpy()&np.isfinite(s).all(1)
    records=[];coverage={}
    for model in sorted(captions.model.unique()):
        cap=captions[(captions.model==model)&captions.terms.map(len).gt(0)].set_index('image_uid')
        ii=np.flatnonzero(frame&pool.image_uid.isin(cap.index).to_numpy());sub=pool.iloc[ii]
        y=np.array([[t in set(ts) for t in TERMS] for ts in cap.loc[sub.image_uid,'terms']],float)
        coverage[model]=dict(rows=len(ii),positive={t:int(y[:,j].sum()) for j,t in enumerate(TERMS)})
        for mode,group in [('ordinary',None),('within_source',sub.source.to_numpy())]:
            co=corr(s[ii],y,sub.scene_weight.to_numpy(),group)
            for axis in range(8):
                for j,term in enumerate(TERMS):
                    positive=int(y[:,j].sum());supported=positive>=30 and len(ii)-positive>=30
                    records.append(dict(model=model,mode=mode,axis_0based=axis,term=term,
                                        rows=len(ii),positive=positive,supported=supported,
                                        correlation=float(co[axis,j]) if supported else np.nan))
    out=fit/'partial_caption_preview';out.mkdir(exist_ok=True)
    pd.DataFrame(records).to_parquet(out/'associations.parquet',index=False)
    report=dict(provisional=True,first_directions=8,numerical_log_first_eight={str(i):found[i] for i in range(8)},
                pool_rows=len(pool),valid_scores=int(np.isfinite(s).all(1).sum()),
                discovery_overlap=int(pool.image_uid.isin(pd.read_parquet(BASE/'alignment.parquet',columns=['image_uid']).image_uid).sum()),
                coverage=coverage,inputs={str(p):sha(p) for p in [fit/'iso_axes.npz',fit/'aim_v2_axes.npz',fit/'vjepa2_v2_axes.npz',LOG,P/'pool.parquet',C/'caption_terms_cache.parquet',SPEC,Path(__file__)]},
                associations_sha256=sha(out/'associations.parquet'),
                scope='Provisional pre-report iso directions only; not a completed fit or semantic certification.')
    (out/'preview.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Provisional caption preview',out,flush=True)

if __name__=='__main__':main()
