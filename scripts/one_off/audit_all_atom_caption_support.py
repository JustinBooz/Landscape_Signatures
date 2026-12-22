#!/usr/bin/env python
"""Descriptive all-dictionary response coverage. No term associations or selection."""
from __future__ import annotations
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[name]='1'
import argparse
import json
from pathlib import Path
import resource
import time
import numpy as np
import pandas as pd
from scipy import sparse
from numba import njit
import index_landscape_signal as I

ROOT=I.BASE/'landscape_content_separation_20260923'
CACHE=ROOT/'caption_evidence/all_atom_responses'
OUT=ROOT/'caption_evidence/all_atom_caption_support'
GLOBAL=I.BASE/'global_atom_landscape_20260923'
POOL=ROOT/'pooled_region_responses'
SCOPES=['mapillary_expansion','mapillary_sequence','combined_mapillary']
CONTRACT={
 'version':1,'atoms':32768,
 'population':'Exactly completed all_atom_responses cache: 13,374 physically deduplicated caption-selected native Mapillary images. No new row, atom, geography, season, word or activation selection.',
 'units':'Count active images, distinct actual sequence IDs, distinct actual creators; distinct creators with both positive and zero images; and creators with at least two distinct observed response values. Response variation is counted separately for MEAN and MAX using exact stored-value inequality, including implicit sparse zeros.',
 'scopes':'Separate expansion and sequence collection routes plus their physical-image-deduplicated union. Combined actual sequences and creators are counted once across routes. Collection routes are within the same capture family.',
 'full_corpus_comparison':'Only after exact upstream inventory, dictionary-path/configuration, decode-mask and receipt identity checks. Copy existing per-atom valid-frame/region counts, and compare descriptive image frequencies using explicit denominators. Global units are manifest frames and can include duplicate physical photographs; caption units are unique physical photographs.',
 'zero':'Keep all 32,768 atoms and zero support. Zero caption activation means no support in this selected caption population, not absence of landscape signal.',
 'distribution':'For each count/scope, retain every integer bin from zero through its possible population denominator, including empty bins. Dictionary denominator is always 32,768. No semantic threshold or adequate-support decision.',
 'limitations':'Creator/sequence weights cannot repair the inherited caption selection, missing capture identities or source restriction. Coverage counts alone do not establish content, robustness or independence.',
 'outputs':'support.parquet, count_distributions.parquet, summary.json, certificate.json; immutable frozen contract with input identities, complete.json product hashes. No change to response-cache receipts.'}


def ident(path):return I.ident(path,True)


def verify(path,old):
    now=ident(path);assert now==old,f'Identity drift: {path}'
    return now


def validate_metadata(d):
    assert d.row_index.tolist()==list(range(len(d)))
    for c in ['global_index','image_uid','physical_image_id']:
        assert d[c].notna().all() and d[c].is_unique,f'Missing or duplicate {c}'
    for c in ['image_uid','physical_image_id','creator_id','sequence_id']:
        assert d[c].notna().all() and d[c].ne('').all(),f'Unknown identity {c}'
    assert d.response_observed.all() and d.response_decode_valid.all() and (d.valid_regions>0).all(),'Missing response is not a sparse zero'
    assert d.creator_id.notna().all() and d.sequence_id.notna().all()
    assert (d.groupby('sequence_id').creator_id.nunique()==1).all()


def validate_pair(mean,maximum,n,m):
    assert mean.shape==maximum.shape==(n,m)
    assert np.array_equal(mean.indptr,maximum.indptr) and np.array_equal(mean.indices,maximum.indices),'MEAN/MAX support mismatch'
    assert mean.has_canonical_format and maximum.has_canonical_format
    assert np.isfinite(mean.data).all() and np.isfinite(maximum.data).all()
    assert (mean.data>0).all() and (maximum.data>0).all() and (mean.data<=maximum.data).all()


@njit(cache=True)
def grouped_counts(ip,ix,means,maxima,creator,sequence,sequence_order,group_sizes,m):
    C=len(group_sizes)
    counts=np.zeros((C,m),np.int32)
    first_mean=np.empty((C,m),np.float32);first_max=np.empty((C,m),np.float32)
    mean_diff=np.zeros((C,m),np.bool_);max_diff=np.zeros((C,m),np.bool_)
    images=np.zeros(m,np.int64);sequences=np.zeros(m,np.int64);last_sequence=np.full(m,-1,np.int64)
    for f in sequence_order:
        c=creator[f];s=sequence[f]
        for j in range(ip[f],ip[f+1]):
            a=ix[j];images[a]+=1
            if last_sequence[a]!=s:
                sequences[a]+=1;last_sequence[a]=s
            if counts[c,a]==0:
                first_mean[c,a]=means[j];first_max[c,a]=maxima[j]
            else:
                if means[j]!=first_mean[c,a]:mean_diff[c,a]=True
                if maxima[j]!=first_max[c,a]:max_diff[c,a]=True
            counts[c,a]+=1
    active_creators=np.zeros(m,np.int64);both=np.zeros(m,np.int64)
    varying_mean=np.zeros(m,np.int64);varying_max=np.zeros(m,np.int64)
    for c in range(C):
        for a in range(m):
            if counts[c,a]>0:
                active_creators[a]+=1
                if counts[c,a]<group_sizes[c]:
                    both[a]+=1;varying_mean[a]+=1;varying_max[a]+=1
                else:
                    if mean_diff[c,a]:varying_mean[a]+=1
                    if max_diff[c,a]:varying_max[a]+=1
    return images,sequences,active_creators,both,varying_mean,varying_max


METRICS=['active_images','active_sequences','active_creators','creators_with_both_on_off','mean_response_varying_creators','max_response_varying_creators']


def measure(mean,maximum,creator,sequence):
    _,c=np.unique(np.asarray(creator,str),return_inverse=True);_,s=np.unique(np.asarray(sequence,str),return_inverse=True)
    sizes=np.bincount(c);order=np.argsort(s,kind='stable')
    result=grouped_counts(mean.indptr,mean.indices,mean.data,maximum.data,c,s,order,sizes,mean.shape[1])
    return dict(zip(METRICS,result)),dict(images=len(c),sequences=len(np.unique(s)),creators=len(sizes))


def dense_oracle(mean,maximum,creator,sequence):
    c=np.asarray(creator);s=np.asarray(sequence);result={k:[] for k in METRICS}
    for a in range(mean.shape[1]):
        active=mean[:,a]>0
        result['active_images'].append(int(active.sum()));result['active_sequences'].append(len(set(s[active])))
        result['active_creators'].append(len(set(c[active])))
        result['creators_with_both_on_off'].append(sum(np.any(active[c==v]) and not np.all(active[c==v]) for v in np.unique(c)))
        for name,y in [('mean_response_varying_creators',mean),('max_response_varying_creators',maximum)]:
            result[name].append(sum(len(np.unique(y[c==v,a]))>1 for v in np.unique(c)))
    return {k:np.asarray(v) for k,v in result.items()}


def battery():
    tests=[]
    def yes(name,value):assert value,name;tests.append(name)
    def refuse(name,fn):
        failed=False
        try:fn()
        except AssertionError:failed=True
        yes(name,failed)
    x=np.array([[1,0,2,0,0,0],[2,0,2,0,0,0],[3,1,2,0,0,0],[0,0,2,0,0,0],[0,1,2,0,0,0],[0,0,2,5,0,0]],np.float32)
    y=x*2;y[:,2]=[3,4,4,4,4,4];c=np.array(['a','a','a','b','b','c']);s=np.array(['q','q','r','s','s','t'])
    a=sparse.csr_matrix(x);b=sparse.csr_matrix(y);validate_pair(a,b,6,6)
    actual,pop=measure(a,b,c,s);expected=dense_oracle(x,y,c,s)
    yes('small sparse versus independent dense oracle',all(np.array_equal(actual[k],expected[k]) for k in METRICS))
    yes('same positive support can have different MEAN/MAX variation',actual['mean_response_varying_creators'][2]==0 and actual['max_response_varying_creators'][2]==1)
    yes('positive varying creator need not contain an OFF image',actual['creators_with_both_on_off'][0]==0 and actual['mean_response_varying_creators'][0]==1)
    yes('zero atoms retained explicitly',all(actual[k][4]==0 for k in METRICS))
    yes('single-image positive creator is constant',actual['active_creators'][3]==1 and actual['mean_response_varying_creators'][3]==0)
    yes('actual sequences counted once across routes',actual['active_sequences'][2]==4 and actual['active_images'][2]==6)
    order=np.array([4,1,5,0,3,2]);other,_=measure(a[order],b[order],c[order],s[order])
    yes('row reorder invariance',all(np.array_equal(actual[k],other[k]) for k in METRICS))
    bad=b.tolil();bad[0,5]=1;bad=bad.tocsr();refuse('MEAN/MAX support mismatch refused',lambda:validate_pair(a,bad,6,6))
    d=pd.DataFrame(dict(row_index=range(2),global_index=[1,2],image_uid=['x','y'],physical_image_id=['p','q'],response_observed=[True,True],response_decode_valid=[True,True],valid_regions=[64,64],creator_id=['a','b'],sequence_id=['s','t']))
    validate_metadata(d);yes('exact metadata IDs and observed flags accepted',True)
    d.loc[1,'physical_image_id']='p';refuse('physical duplicate refused',lambda:validate_metadata(d));d.loc[1,'physical_image_id']='q'
    d.loc[1,'response_observed']=False;refuse('missing response refused instead of zero-filled',lambda:validate_metadata(d))
    return dict(status='PASS',checks=len(tests),tests=tests,script=ident(__file__))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    inputs={str(Path(__file__)):ident(__file__)}
    for p in [CACHE/'complete.json',CACHE/'contract.json',POOL/'complete.json',POOL/'contract.json',GLOBAL/'complete.json',GLOBAL/'prepare.done.json',I.OUT/'inventory.json']:
        inputs[str(p)]=ident(p)
    cache=json.loads((CACHE/'complete.json').read_text())
    for path,old in cache['products'].items():inputs[path]=verify(path,old)
    pool=json.loads((POOL/'contract.json').read_text())
    verify(GLOBAL/'complete.json',pool['inputs'][str(GLOBAL/'complete.json')])
    verify(I.OUT/'inventory.json',pool['inputs'][str(I.OUT/'inventory.json')])
    complete=json.loads((GLOBAL/'complete.json').read_text());pre=json.loads((GLOBAL/'prepare.done.json').read_text())
    for p in [GLOBAL/'statistics.npz',GLOBAL/'summary.json']:
        inputs[str(p)]=verify(p,complete['products'][str(p)])
    for p in [GLOBAL/'config.json',GLOBAL/'batches.json',GLOBAL/'source.npy']:
        inputs[str(p)]=verify(p,pre['products'][str(p)])
    config=json.loads((GLOBAL/'config.json').read_text())
    assert config['base_prepare_identity']==pool['inputs'][str(I.OUT/'prepare.done.json')]
    batches=json.loads((GLOBAL/'batches.json').read_text());inventory=json.loads((I.OUT/'inventory.json').read_text())
    assert [entry for batch in batches for entry in batch]==inventory,'Full-corpus/code inventory mismatch'
    mask=I.OUT/'patch_decode_valid.npy';inputs[str(mask)]=verify(mask,pool['inputs'][str(mask)])
    pooled_complete=json.loads((POOL/'complete.json').read_text());inputs[pooled_complete['summary']['path']]=verify(pooled_complete['summary']['path'],pooled_complete['summary'])
    frozen=dict(contract=CONTRACT,inputs=inputs,identity_alignment=dict(shared_base_prepare=True,all_source_inventory_entries_identical=len(inventory),same_decode_mask=True,same_global_statistics_receipt=True))
    key=I.digest(frozen);path=OUT/'contract.json'
    if path.exists():assert json.loads(path.read_text())==frozen,'Frozen support contract/input drift'
    else:I.atomic_json(path,frozen)
    return key,config


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--test',action='store_true');parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.test:print(json.dumps(battery(),indent=2));return
    start=time.perf_counter();key,global_config=prepare()
    if args.prepare_only:print(json.dumps(dict(status='frozen',key=key,contract=str(OUT/'contract.json')),indent=2));return
    receipt=OUT/'complete.json'
    if receipt.exists():
        old=json.loads(receipt.read_text());assert old['key']==key
        for p,i in old['products'].items():verify(p,i)
        print('Already complete',OUT);return
    cert=battery();I.atomic_json(OUT/'certificate.json',cert)
    d=pd.read_parquet(CACHE/'metadata.parquet');validate_metadata(d);assert len(d)==13374
    mean=sparse.load_npz(CACHE/'mean.npz');maximum=sparse.load_npz(CACHE/'max.npz');validate_pair(mean,maximum,len(d),32768)
    with np.load(GLOBAL/'statistics.npz') as z:
        global_frames=z['frame_count'];global_regions=z['region_count'];source_frames=z['source_count']
    gs=json.loads((GLOBAL/'summary.json').read_text());ps=json.loads((POOL/'summary.json').read_text())
    assert global_frames.shape==global_regions.shape==(32768,) and source_frames.shape==(32768,len(global_config['sources']))
    assert np.array_equal(source_frames.sum(1),global_frames)
    assert int(global_frames.sum())==ps['positive_frame_atom_pairs']
    assert sum(p['decoded_zero_valid_regions'] for p in ps['counts'])==0
    assert sum(p['partially_valid_frames'] for p in ps['counts'])==0
    source=np.load(GLOBAL/'source.npy',mmap_mode='r');valid=np.load(I.OUT/'patch_decode_valid.npy',mmap_mode='r')
    global_den=int(valid.sum());assert global_den==gs['decoded_frames']==sum(p['observed_frames'] for p in ps['counts'])
    source_den=np.bincount(source[valid],minlength=len(global_config['sources']))
    tables=[];distributions=[];summaries=[]
    for scope in SCOPES:
        take=np.ones(len(d),bool) if scope=='combined_mapillary' else (d.source==scope).to_numpy()
        dd=d.loc[take];counts,pop=measure(mean[take],maximum[take],dd.creator_id.to_numpy(),dd.sequence_id.to_numpy())
        ids=[global_config['sources'].index(s) for s in (SCOPES[:2] if scope=='combined_mapillary' else [scope])]
        matched_global=source_frames[:,ids].sum(1);matched_den=int(source_den[ids].sum())
        assert (counts['active_images']<=matched_global).all()
        table=pd.DataFrame(dict(atom=np.arange(32768,dtype=np.int32),scope=scope,**counts))
        for name,n in pop.items():table['population_'+name]=n
        table['caption_image_frequency']=counts['active_images']/pop['images']
        table['full_corpus_active_frames']=global_frames;table['full_corpus_valid_frames']=global_den
        table['full_corpus_frame_frequency']=global_frames/global_den;table['full_corpus_active_regions']=global_regions
        table['matching_route_active_frames']=matched_global;table['matching_route_valid_frames']=matched_den
        table['matching_route_frame_frequency']=matched_global/matched_den
        tables.append(table);overview=dict(scope=scope,population=pop,dictionary_atoms=32768,full_corpus_valid_manifest_frames=global_den,matching_route_valid_manifest_frames=matched_den,metrics={})
        for metric,values in counts.items():
            denominator=pop['images'] if metric=='active_images' else pop['sequences'] if metric=='active_sequences' else pop['creators']
            histogram=np.bincount(values,minlength=denominator+1)
            assert len(histogram)==denominator+1 and int(histogram.sum())==32768
            distributions.append(pd.DataFrame(dict(scope=scope,metric=metric,count=np.arange(denominator+1),atoms_at_count=histogram,dictionary_denominator=32768,population_denominator=denominator)))
            overview['metrics'][metric]=dict(atoms_with_count_zero=int(histogram[0]),atoms_with_count_one=int(histogram[1]),atoms_with_count_two=int(histogram[2]),minimum=int(values.min()),maximum=int(values.max()),count_denominator=denominator)
        summaries.append(overview)
    for name,table in [('support.parquet',pd.concat(tables,ignore_index=True)),('count_distributions.parquet',pd.concat(distributions,ignore_index=True))]:
        temp=OUT/(name+'.tmp');table.to_parquet(temp,index=False);temp.replace(OUT/name)
    summary=dict(key=key,scope=CONTRACT['population'],dictionary_atoms=32768,rows=32768*3,populations=summaries,
        full_corpus_atoms_with_activation=int((global_frames>0).sum()),full_corpus_active_frame_atom_pairs=int(global_frames.sum()),
        qualifications=[CONTRACT['zero'],CONTRACT['limitations'],CONTRACT['full_corpus_comparison']],
        seconds=time.perf_counter()-start,peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    I.atomic_json(OUT/'summary.json',summary)
    products=[OUT/n for n in ['contract.json','certificate.json','support.parquet','count_distributions.parquet','summary.json']]
    I.atomic_json(receipt,dict(key=key,products={str(p):ident(p) for p in products}))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
