#!/usr/bin/env python3
"""Describe within-region residual axes with admitted caption terms and spatial test poles."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
ROOT=Path(__file__).resolve().parents[2];GP=ROOT/'graph_pipeline'
sys.path[:0]=[str(ROOT/'scripts/one_off'),str(GP)]
import exterior_v1_conditional_axes as L
from explanatory_axes.core import block_split,term_loadings,varimax,canonicalize,pole_reading,weighted_quantile


def main():
    fit=json.loads((L.OUT/'fit.json').read_text());assert fit['complete'] and fit['rank']==L.L
    termreceipt=json.loads((L.LANG/'complete.json').read_text());assert termreceipt['complete']
    inp=L.inputs();k=inp['k'];n=inp['n'];original=inp['original']
    q=pd.read_parquet(L.LANG/'caption_terms_cache.parquet')
    assert not q[['image_uid','model']].duplicated().any()
    gids=q.global_index.to_numpy(np.int64);loc=np.searchsorted(original,gids)
    assert (loc<n).all() and np.array_equal(original[loc],gids)
    labels=L.assign(inp['cells'].cell.to_numpy(np.int64),inp['cells'][f'region_k{k}'].to_numpy(np.int16),
        np.load(ROOT/'v2/partition/frame_cell.npy',mmap_mode='r')[gids])
    q['region']=labels;q['compact_row']=loc
    grouped=[]
    for (uid,gi,compact,region),g in q.groupby(['image_uid','global_index','compact_row','region'],sort=False):
        if region<0:continue
        grouped.append(dict(image_uid=uid,global_index=int(gi),compact_row=int(compact),region=int(region),terms=sorted(set(t for ts in g.terms for t in ts)),models=sorted(g.model.unique())))
    a=pd.DataFrame(grouped);assert a.image_uid.is_unique
    # Exact original row and UID are checked against the current corrected index.
    pieces=[];index=GP/'outputs_v2_7b/landscape_signal_index_20260923/metadata'
    for block,group in a.groupby(a.global_index//131072):
        source=pd.read_parquet(index/f'{int(block):04d}.parquet',columns=['global_index','image_uid','lv95_easting','lv95_northing'])
        selected=source[source.global_index.isin(group.global_index)]
        pieces.append(selected)
    m=pd.concat(pieces,ignore_index=True)
    a=a.merge(m,on=['global_index','image_uid'],validate='one_to_one')
    assert len(a)==len(grouped) and np.isfinite(a[['lv95_easting','lv95_northing']].to_numpy()).all()
    a['fold']=block_split(a[['lv95_easting','lv95_northing']].to_numpy())
    vectors=np.memmap(L.SOURCE/'embeddings_normed.mmap',dtype=np.float16,mode='r',shape=(n,L.D))
    with np.load(L.OUT/'local_bases.npz') as z:bases=z['basis'];means=z['means']
    assert bases.shape==(k,L.D,L.L) and means.shape==(k,L.D)
    out=L.OUT/'language';out.mkdir(exist_ok=True)
    result=[]
    for region in range(k):
        item=next(x for x in fit['regions'] if x['region']==region)
        subset=a[a.region==region].copy()
        if item['status']!='fit' or len(subset)<200:
            result.append(dict(region=region,status='underpowered',captioned=len(subset)));continue
        vocab=sorted({t for ts in subset.terms for t in ts});tid={t:i for i,t in enumerate(vocab)}
        pp=[];ii=[]
        for ts in subset.terms:
            ii.extend(tid[t] for t in ts);pp.append(len(ii))
        p=sparse.csr_matrix((np.ones(len(ii),np.float32),np.asarray(ii),np.array([0]+pp)),shape=(len(subset),len(vocab)))
        x=np.asarray(vectors[subset.compact_row.to_numpy(np.int64)],np.float64)
        x-=inp['mu'];x-=((x@inp['q'])@inp['q'].T);x-=means[region]
        scores=x@bases[region].astype(np.float64)
        folds=subset.fold.to_numpy();tr=folds<2;test=folds==3
        if tr.sum()<100 or test.sum()<20:
            result.append(dict(region=region,status='underpowered_blocks',captioned=len(subset)));continue
        try:loadings,eligible=term_loadings(scores[tr],p[tr],np.ones(tr.sum()),min_count=20)
        except ValueError:
            result.append(dict(region=region,status='underpowered_vocabulary',captioned=len(subset)));continue
        rot,rot_report=varimax(loadings,starts=4)
        qr,signs=canonicalize(bases[region].astype(np.float64)@rot)
        assert np.allclose(inp['q'].T@qr,0,atol=3e-3)
        sc=scores@(rot*signs);terms=np.asarray(vocab)[eligible];pe=p[:,eligible]
        thresholds=weighted_quantile(sc[tr],np.ones(tr.sum()))
        train=pole_reading(sc[tr],pe[tr],terms,thresholds,np.ones(tr.sum()),subset.image_uid.to_numpy()[tr])
        held=pole_reading(sc[test],pe[test],terms,thresholds,np.ones(test.sum()),subset.image_uid.to_numpy()[test])
        names=[]
        for t,h in zip(train,held):
            record={'axis':t['axis'],'positive':None,'negative':None,'status':'unresolved'}
            if h['status']=='descriptive':
                for side in ('positive','negative'):
                    ta={z['term'] for z in t['poles'].get(side,{}).get('terms',[])}
                    ha=[z['term'] for z in h['poles'].get(side,{}).get('terms',[])]
                    shared=[term for term in ha if term in ta]
                    record[side]=shared[0] if shared else None
                if record['positive'] and record['negative']:record['status']='measured_term_pair_for_photo_review'
            names.append(record)
        savepath=out/f'region_{region:03d}.json'
        L.save(savepath,dict(region=region,captioned=len(subset),train_captioned=int(tr.sum()),test_captioned=int(test.sum()),eligible_terms=int(eligible.sum()),rotation=rot_report,measured_name_candidates=names,train_poles=train,test_poles=held,
            status='descriptive terms; photograph and residual-confound review still required'))
        np.savez(out/f'region_{region:03d}_basis.npz',basis=qr.astype(np.float32),rotation=rot)
        result.append(dict(region=region,status='described',captioned=len(subset),term_pair_candidates=sum(x['status']=='measured_term_pair_for_photo_review' for x in names)))
        print('conditional terms region',region+1,'/',k,flush=True)
    L.save(out/'complete.json',dict(complete=True,working_rung=k,regions=result,inputs={str(p):L.sha(p) for p in [Path(__file__),L.SPEC,L.OUT/'fit.json',L.OUT/'local_bases.npz',L.LANG/'complete.json',L.LANG/'caption_terms_cache.parquet']}))
    print('conditional language complete',flush=True)
if __name__=='__main__':main()
