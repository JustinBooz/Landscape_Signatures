#!/usr/bin/env python3
"""Caption probe replication outside the F3 discovery and prior review panels."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from common_caption_control_diagnostic import ROOT,C,P,TERMS,corr,sha
from score_f3_landscape_panel import BASE
from f3_landscape_terms import rate

GP=ROOT/'graph_pipeline';SPEC=ROOT/'v2/f3_landscape_external_caption_check_20260924.md'
MANIFEST=GP/'outputs_v2_7b/manifest.parquet'
OUT=BASE/'external_caption_check'

def metadata(caption_uids, discovery_uids, previous_uids, batches):
    wanted=set(caption_uids)-set(discovery_uids)-set(previous_uids)
    chunks=[];seen=set()
    for batch in batches:
        x=batch if isinstance(batch,pd.DataFrame) else batch.to_pandas()
        sub=x[x.image_uid.isin(wanted)]
        assert not sub.image_uid.duplicated().any()
        assert not (set(sub.image_uid)&seen),'Duplicate manifest UID'
        seen.update(sub.image_uid)
        if len(sub):chunks.append(sub)
    assert seen==wanted,('Missing manifest UIDs',len(wanted-seen))
    result=pd.concat(chunks,ignore_index=True)
    assert result.global_index.is_unique and result.image_uid.is_unique
    return result

def probe(scores, captions, panel):
    assert len(scores)==len(panel) and np.isfinite(scores).all()
    assert panel.image_uid.is_unique and not captions.duplicated(['model','image_uid']).any()
    assert set(captions.image_uid).issubset(set(panel.image_uid))
    records=[];counts={};weights=panel.scene_weight.to_numpy(float)
    for model in sorted(captions.model.unique()):
        cap=captions[(captions.model==model)&captions.terms.map(len).gt(0)].set_index('image_uid')
        idx=np.flatnonzero(panel.image_uid.isin(cap.index).to_numpy());sub=panel.iloc[idx]
        terms=[set(t) for t in cap.loc[sub.image_uid,'terms']]
        y=np.array([[t in ts for t in TERMS] for ts in terms],float)
        counts[model]=dict(rows=len(idx),positive={t:int(y[:,j].sum()) for j,t in enumerate(TERMS)})
        if not len(idx):continue
        for mode,g in [('ordinary',None),('within_source',sub.source.to_numpy())]:
            co=corr(scores[idx],y,weights[idx],g)
            for j,t in enumerate(TERMS):
                present=int(y[:,j].sum());supported=present>=30 and len(idx)-present>=30
                for axis in range(scores.shape[1]):
                    records.append(dict(model=model,mode=mode,term=t,axis_0based=axis,
                                        n=len(idx),positive=present,supported=supported,
                                        correlation=float(co[axis,j]) if supported else np.nan))
    return pd.DataFrame(records),counts

def replicate_terms(scores,captions,panel,sheet,reference,arm):
    thresholds=np.asarray(sheet['thresholds'],float)
    assert thresholds.shape==(2,scores.shape[1])
    assert reference[['model','axis_0based','term']].duplicated().sum()==0
    ref=reference.set_index(['model','axis_0based','term'])['difference']
    output=[]
    for model in sorted(captions.model.unique()):
        entries=[e for e in sheet['axes'] if e['model']==model and e['supported']]
        vocab=sorted(set(t for e in entries for t in e['positive_terms']+e['negative_terms']))
        lookup={t:i for i,t in enumerate(vocab)}
        cap=captions[(captions.model==model)&captions.terms.map(len).gt(0)].set_index('image_uid')
        ix=np.flatnonzero(panel.image_uid.isin(cap.index).to_numpy());sub=panel.iloc[ix]
        w=sub.scene_weight.to_numpy(float)
        rr=[];cc=[]
        for row,terms in enumerate(cap.loc[sub.image_uid,'terms']):
            for term in set(terms):
                if term in lookup:rr.append(row);cc.append(lookup[term])
        mat=sparse.csr_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(ix),len(vocab)))
        for e in entries:
            axis=e['axis_0based'];low=scores[ix,axis]<=thresholds[0,axis];high=scores[ix,axis]>=thresholds[1,axis]
            supported=bool(min(low.sum(),high.sum())>=200)
            neg=rate(mat[low],w[low]) if low.any() else np.full(len(vocab),np.nan)
            pos=rate(mat[high],w[high]) if high.any() else np.full(len(vocab),np.nan)
            negcounts=np.asarray(mat[low].sum(0)).ravel();poscounts=np.asarray(mat[high].sum(0)).ravel()
            for pole,key in [('positive','positive_terms'),('negative','negative_terms')]:
                for term in e[key]:
                    j=lookup[term]
                    output.append(dict(arm=arm,model=model,axis_0based=axis,candidate_pole=pole,
                                       term=term,reference_difference=float(ref.loc[(model,axis,term)]),
                                       external_difference=float(pos[j]-neg[j]) if supported else np.nan,
                                       positive_rate=float(pos[j]) if supported else np.nan,
                                       negative_rate=float(neg[j]) if supported else np.nan,
                                       positive_count=int(poscounts[j]),negative_count=int(negcounts[j]),
                                       positive_n=int(high.sum()),negative_n=int(low.sum()),supported=supported))
    return pd.DataFrame(output)

def main():
    assert sha(C/'caption_terms_cache.parquet')==json.loads((C/'complete.json').read_text())['product_sha256']
    prep=json.loads((BASE/'prepared.json').read_text())
    assert sha(BASE/'alignment.parquet')==prep['products']['alignment.parquet']
    original=json.loads((P/'complete.json').read_text())
    assert sha(P/'pool.parquet')==original['products']['pool.parquet']
    caption=pd.read_parquet(C/'caption_terms_cache.parquet');assert not caption.duplicated(['model','image_uid']).any()
    discovery=pd.read_parquet(BASE/'alignment.parquet',columns=['image_uid']).image_uid
    previous=pd.read_parquet(P/'pool.parquet',columns=['image_uid']).image_uid
    wanted=set(caption.image_uid)-set(discovery)-set(previous)
    pf=pq.ParquetFile(MANIFEST)
    columns=['image_uid','global_index','lv95_easting','lv95_northing','source']
    panel=metadata(set(caption.image_uid),discovery,previous,pf.iter_batches(batch_size=131072,columns=columns))
    assert set(panel.image_uid)==wanted
    before=len(panel)
    panel=panel[np.isfinite(panel[['lv95_easting','lv95_northing']]).all(axis=1)].copy()
    coordinates_valid=len(panel)
    xy=panel[['lv95_easting','lv95_northing']].to_numpy(float)
    _,inv,count=np.unique(xy,axis=0,return_inverse=True,return_counts=True)
    panel['scene_weight']=1/count[inv]
    panel=panel.sort_values('image_uid').reset_index(drop=True)
    caption=caption[caption.image_uid.isin(panel.image_uid)].copy()
    OUT.mkdir(exist_ok=True,parents=True)
    records={};coverage={}
    for arm in ['iso','rec','lo']:
        fit=BASE/arm;fr=json.loads((fit/'complete.json').read_text())
        assert fr['complete'] and fr['prepared_sha256']==sha(BASE/'prepared.json')
        sr=json.loads((fit/'corpus_scores/complete.json').read_text())
        contract=fit/'corpus_scores/contract.json'
        assert sr['complete'] and sr['contract_sha256']==sha(contract)
        assert json.loads(contract.read_text())['fit_receipt_sha256']==sha(fit/'complete.json')
        assert sha(fit/'corpus_scores/scores.npy')==sr['array_sha256']
        arr=np.load(fit/'corpus_scores/scores.npy',mmap_mode='r')
        assert arr.shape[0]==pf.metadata.num_rows and panel.global_index.between(0,len(arr)-1).all()
        values=np.asarray(arr[panel.global_index.to_numpy(np.int64)],float)
        valid=np.isfinite(values).all(axis=1)
        # Use one common observed population across arms below.
        records[arm]=values;coverage[arm]=int(valid.sum())
    good=np.logical_and.reduce([np.isfinite(v).all(1) for v in records.values()])
    panel=panel.loc[good].reset_index(drop=True);caption=caption[caption.image_uid.isin(panel.image_uid)]
    output=[];term_output=[];by_model={};term_receipts={}
    for arm,v in records.items():
        table,counts=probe(v[good],caption,panel);table.insert(0,'arm',arm);output.append(table);by_model[arm]=counts
        termroot=BASE/arm/'common_panel/measured_terms'
        sheet=json.loads((termroot/'complete.json').read_text())
        assert sheet['complete'] and sha(termroot/'associations.parquet')==sheet['product_sha256']
        assert sheet['score_receipt_sha256']==sha(BASE/arm/'common_panel/complete.json')
        reference=pd.read_parquet(termroot/'associations.parquet',columns=['model','axis_0based','term','difference'])
        term_output.append(replicate_terms(v[good],caption,panel,sheet,reference,arm))
        term_receipts[arm]=sha(termroot/'complete.json')
    final=pd.concat(output,ignore_index=True)
    final.to_parquet(OUT/'associations.parquet',index=False)
    pd.concat(term_output,ignore_index=True).to_parquet(OUT/'term_replication.parquet',index=False)
    panel.to_parquet(OUT/'panel.parquet',index=False)
    receipt=dict(complete=True,caption_uid_candidates=len(wanted),manifest_found=before,
                 coordinates_valid=coordinates_valid,common_observed_rows=len(panel),
                 arm_observed=coverage,models=by_model,
                 products={n:sha(OUT/n) for n in ['panel.parquet','associations.parquet','term_replication.parquet']},
                 inputs={str(p):sha(p) for p in [C/'complete.json',C/'caption_terms_cache.parquet',P/'complete.json',P/'pool.parquet',BASE/'prepared.json',BASE/'alignment.parquet',MANIFEST,SPEC,Path(__file__)]},
                 score_receipts={arm:sha(BASE/arm/'corpus_scores/complete.json') for arm in records},
                 score_contracts={arm:sha(BASE/arm/'corpus_scores/contract.json') for arm in records},
                 term_receipts=term_receipts,
                 scope='Caption associations and frozen candidate-term pole replication outside discovery and prior review panels; all arms use identical observed UIDs. Selection still follows pre-existing caption campaign; terms do not certify photographed objects.')
    (OUT/'complete.tmp.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (OUT/'complete.tmp.json').replace(OUT/'complete.json')
    print('External caption check:',len(panel),'common observed rows',flush=True)

if __name__=='__main__':main()
