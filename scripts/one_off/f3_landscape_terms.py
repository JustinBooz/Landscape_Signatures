#!/usr/bin/env python3
"""Measured candidate pole terms; descriptive rates, never validated names."""
import argparse,json,os
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from common_caption_control_diagnostic import sha,C,ROOT
BASE=Path(os.environ.get('F3_LANDSCAPE_BASE', ROOT/'graph_pipeline/outputs_v2_vitl_iso/f3_landscape_anchor_20260924'))
def rate(matrix,weights):
    return np.asarray(matrix.T@weights).ravel()/weights.sum()
def battery():
    m=sparse.csr_matrix([[1,0],[0,1],[1,1]],dtype=float);w=np.array([1.,2.,3.])
    assert np.allclose(rate(m,w),[4/6,5/6])
    assert np.allclose(rate(m[:2],w[:2])-rate(m[2:],w[2:]),[-2/3,-1/3])
    return {'weighted_presence':'pass','signed_rate_difference':'pass'}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['iso','rec','lo'],required=True);a=ap.parse_args();checks=battery()
    src=BASE/a.arm/'common_panel';r=json.loads((src/'complete.json').read_text());assert r['complete']
    for n,h in r['products'].items():assert sha(src/n)==h
    cp=json.loads((C/'complete.json').read_text());assert sha(C/'caption_terms_cache.parquet')==cp['product_sha256']
    pool=pd.read_parquet(src/'pool.parquet');scores=np.load(src/f'{a.arm}.npy');captions=pd.read_parquet(C/'caption_terms_cache.parquet')
    assert pool.image_uid.is_unique and not captions.duplicated(['model','image_uid']).any()
    finite=np.isfinite(scores).all(1)
    content=pool.landscape_fit_eligible.to_numpy() if 'landscape_fit_eligible' in pool.columns else np.ones(len(pool),bool)
    train=finite&content&pool.fold.isin([0,1]).to_numpy();thresholds=np.quantile(scores[train],[.1,.9],axis=0)
    records=[];panels=[];models={}
    for model in sorted(captions.model.unique()):
        c=captions[(captions.model==model)&captions.terms.map(lambda t:len(t)>0)].set_index('image_uid')
        available=pool.image_uid.isin(c.index).to_numpy()&finite&content;tr=np.flatnonzero(train&available)
        counts=Counter(t for ts in c.loc[pool.iloc[tr].image_uid,'terms'] for t in set(ts))
        vocab=sorted(t for t,n in counts.items() if n>=200 and len(tr)-n>=200);lookup={t:i for i,t in enumerate(vocab)}
        ix=np.flatnonzero(available&pool.fold.isin([2,3]).to_numpy());sub=pool.iloc[ix];rr=[];cc=[]
        for i,terms in enumerate(c.loc[sub.image_uid,'terms']):
            for t in set(terms):
                if t in lookup:rr.append(i);cc.append(lookup[t])
        matrix=sparse.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(ix),len(vocab)));w=sub.scene_weight.to_numpy()
        models[model]={'train_captions':len(tr),'test_captions':len(ix),'vocabulary':len(vocab)}
        for axis in range(scores.shape[1]):
            low=scores[ix,axis]<=thresholds[0,axis];high=scores[ix,axis]>=thresholds[1,axis]
            entry=dict(model=model,axis_0based=axis,negative_n=int(low.sum()),positive_n=int(high.sum()),supported=bool(min(low.sum(),high.sum())>=200))
            if not entry['supported']:
                panels.append(entry);continue
            neg=rate(matrix[low],w[low]);pos=rate(matrix[high],w[high]);delta=pos-neg
            negcount=np.asarray(matrix[low].sum(0)).ravel();poscount=np.asarray(matrix[high].sum(0)).ravel()
            for j,term in enumerate(vocab):records.append(dict(model=model,axis_0based=axis,term=term,positive_rate=float(pos[j]),negative_rate=float(neg[j]),difference=float(delta[j]),positive_count=int(poscount[j]),negative_count=int(negcount[j]),positive_n=int(high.sum()),negative_n=int(low.sum())))
            entry['positive_terms']=[vocab[j] for j in sorted(range(len(vocab)),key=lambda j:(-delta[j],vocab[j]))[:10] if delta[j]>0]
            entry['negative_terms']=[vocab[j] for j in sorted(range(len(vocab)),key=lambda j:(delta[j],vocab[j]))[:10] if delta[j]<0]
            panels.append(entry)
    out=src/'measured_terms';out.mkdir(exist_ok=True);pd.DataFrame(records).to_parquet(out/'associations.parquet',index=False)
    report=dict(complete=True,checks=checks,models=models,axes=panels,thresholds=thresholds.tolist(),score_receipt_sha256=sha(src/'complete.json'),caption_sha256=cp['product_sha256'],script_sha256=sha(__file__),spec_sha256=sha(ROOT/'v2/f3_landscape_terms_20260924.md'),product_sha256=sha(out/'associations.parquet'),scope='Literal measured candidate terms, not validated axis names. Caption-fold separation is retrospective relative to axis discovery; no independent-image significance tests.')
    (out/'complete.tmp.json').write_text(json.dumps(report,indent=2)+'\n');(out/'complete.tmp.json').replace(out/'complete.json');print(json.dumps(models,indent=2))
if __name__=='__main__':main()
