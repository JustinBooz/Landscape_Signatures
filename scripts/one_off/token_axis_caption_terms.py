#!/usr/bin/env python3
"""Exploratory measured caption terms at source/support-matched token-axis poles."""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/one_off'))
import build_exterior_mask_v1 as M
import build_region_first_exterior_sensitivity as B
import token_axis_fast_summary as A
import atom_field_fast_geometry as G

OUT=A.OUT/'caption_term_probe'
TERMS=ROOT/'v2_data/caption_campaign/targeted/exterior_v1/combined_parent_terms/caption_terms_cache.parquet'

def source(stem):return re.sub(r'-\d{6}$','',stem.split('__')[-1])

def pole_labels(values,groups):
    labels=np.zeros(len(values),np.int8)
    for group in np.unique(groups):
        ix=np.flatnonzero(groups==group)
        if len(ix)<100:continue
        x=values[ix]
        lo,hi=np.quantile(x,[.1,.9])
        labels[ix[x<=lo]]=-1
        labels[ix[x>=hi]]=1
    return labels

def battery():
    x=np.r_[np.arange(100),np.arange(100)].astype(float)
    g=np.r_[np.zeros(100,np.int8),np.ones(100,np.int8)]
    y=pole_labels(x,g)
    assert (y==-1).sum()==20 and (y==1).sum()==20
    OUT.mkdir(exist_ok=True,parents=True)
    M.save(OUT/'battery.json',dict(complete=True,checks=1,
        inputs={str(p):M.sha(p) for p in [Path(__file__),A.OUT/'complete.json',TERMS]}))
    print('token axis caption term battery PASS 1',flush=True)

def run():
    cert=json.loads((OUT/'battery.json').read_text())
    assert cert['inputs']=={str(p):M.sha(p) for p in [Path(__file__),A.OUT/'complete.json',TERMS]}
    ct=dict(script_sha256=M.sha(__file__),axis_sha256=M.sha(A.OUT/'complete.json'),
        term_sha256=M.sha(TERMS),count_sha256=M.sha(G.OUT/'retained_cells.npy'),
        inventory_sha256=M.sha(B.INDEX/'inventory.json'),
        scope='Caption terms from admitted views, descriptive candidate words only')
    cp=OUT/'contract.json'
    if cp.exists():
        old=json.loads(cp.read_text())
        if old!=ct:
            assert not (OUT/'complete.json').exists()
            M.save(cp,ct)
    else:M.save(cp,ct)
    if (OUT/'complete.json').exists():
        done=json.loads((OUT/'complete.json').read_text())
        assert done['contract_sha256']==M.sha(cp)
        print('token axis caption term checkpoint verified');return
    frame=pd.read_parquet(TERMS,columns=['global_index','terms'])
    wordsets=defaultdict(set)
    for row in frame.itertuples(index=False):
        wordsets[int(row.global_index)].update(row.terms)
    original=np.array(sorted(wordsets),np.int64)
    assert original.min()>=0 and original.max()<B.N
    all_count=np.load(G.OUT/'retained_cells.npy',mmap_mode='r')
    original=original[all_count[original]>=8]
    inv=json.loads((B.INDEX/'inventory.json').read_text())
    ends=np.cumsum([int(r['frames']) for r in inv])
    cohorts=np.array([source(r['stem']) for r in inv],object)[np.searchsorted(ends,original,side='right')]
    count=all_count[original]
    assert np.all(count>=8)
    support=np.digitize(count,[16,32,48]).astype(np.int8)
    groups=np.array([f'{s}:{int(c)}' for s,c in zip(cohorts,support)],object)
    score=np.load(A.OUT/'mean.npy',mmap_mode='r')[original,:A.POLES].astype(np.float32)
    assert np.isfinite(score).all()
    terms=[wordsets[int(row)] for row in original]
    source_names=np.unique(cohorts)
    source_id=np.searchsorted(source_names,cohorts)
    reports=[]
    for axis in range(A.POLES):
        pole=pole_labels(score[:,axis],groups)
        pos=np.flatnonzero(pole==1);neg=np.flatnonzero(pole==-1)
        assert len(pos)>100 and len(neg)>100
        counts=defaultdict(lambda:np.zeros((len(source_names),2),np.int32))
        for i in pos:
            for term in terms[i]:counts[term][source_id[i],0]+=1
        for i in neg:
            for term in terms[i]:counts[term][source_id[i],1]+=1
        source_pos=np.bincount(source_id[pos],minlength=len(source_names))
        source_neg=np.bincount(source_id[neg],minlength=len(source_names))
        entries=[]
        for term,by_source in counts.items():
            p,n=map(int,by_source.sum(axis=0))
            if p+n<30 or max(p,n)<20:continue
            odds=math.log2(((p+.5)/(len(pos)-p+.5))/((n+.5)/(len(neg)-n+.5)))
            # Count source cohorts where a term's pole preference transfers.
            transfer=0;contradiction=0
            for j in range(len(source_names)):
                if source_pos[j]<50 or source_neg[j]<50:continue
                pp,nn=by_source[j]
                if pp+nn<5:continue
                d=pp/source_pos[j]-nn/source_neg[j]
                if d*odds>0:transfer+=1
                elif d*odds<0:contradiction+=1
            entries.append(dict(term=term,positive=p,negative=n,log2_odds=round(odds,3),
                agreeing_sources=transfer,contradicting_sources=contradiction))
        positive=sorted((x for x in entries if x['log2_odds']>0),
                        key=lambda x:(-x['agreeing_sources'],x['contradicting_sources'],-x['log2_odds']))[:30]
        negative=sorted((x for x in entries if x['log2_odds']<0),
                        key=lambda x:(-x['agreeing_sources'],x['contradicting_sources'],x['log2_odds']))[:30]
        reports.append(dict(axis=axis,positive_images=len(pos),negative_images=len(neg),
            positive_terms=positive,negative_terms=negative))
        print('token-axis measured terms',axis+1,'/',A.POLES,flush=True)
    target=OUT/'terms.json'
    M.save(target,dict(axes=reports,captioned_parents=len(original),
        source_support_strata='within each capture cohort and retained-cell tier',
        standing='Exploratory measured words; photographs and transfer establish meanings'))
    M.save(OUT/'complete.json',dict(complete=True,axes=A.POLES,captioned_parents=len(original),
        contract_sha256=M.sha(cp),terms_sha256=M.sha(target)))
    print('token-axis caption term probe complete',len(original),flush=True)

if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('battery','run')
    {'battery':battery,'run':run}[sys.argv[1]]()
