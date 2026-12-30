#!/usr/bin/env python3
"""Independent saved-output replay of the fixed Apple native-7B Step 9T2 analysis.

No producer numerical imports, model inference, Google replay, or effect selection.
"""
from __future__ import annotations

from collections import defaultdict
from io import BytesIO
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from step9_native7b_check import (Meter,pool_native,selftest as old_selftest,
    independent_basis,exhaustive_kernels,terms,POOL_ATOL,POOL_RTOL,
    MOMENT_ATOL,MOMENT_RTOL,KERNEL_ATOL,KERNEL_RTOL)

ROOT=Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_second_provider_20261230')
POP=ROOT/'population/analysis_input.json'
EXTRACT=ROOT/'extraction'
PROD=ROOT/'analysis'
OUT=ROOT/'independent_analysis'
VARIANTS=('within','field','cross','content')
FIELDS=('raw','permutation_mean','centered','mixed')
STATS=('C','same_place_cross_visit_distance','same_visit_between_place_distance','cross_visit_between_place_distance')


def sha(raw):return hashlib.sha256(raw).hexdigest()

def save(path,obj):
    raw=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=raw:raise FileExistsError(f'Independent output exists with different content: {path}')
        return
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('xb') as h:h.write(raw)
    os.replace(tmp,path)


def close(meter,actual,expected,name,atol=KERNEL_ATOL,rtol=KERNEL_RTOL):
    meter.close(actual,expected,name,atol=atol,rtol=rtol)


def load_inputs(meter):
    pop=meter.json(POP);index=meter.json(EXTRACT/'manifest.json')
    interface_raw=meter.read(EXTRACT/'interface.json');interface=json.loads(interface_raw)
    run=meter.json(EXTRACT/'run_receipt.json')
    if pop['status']!='frozen' or len(pop['captures'])!=15 or len(pop['quartets'])!=26:
        raise ValueError('Frozen Apple 15/26 population differs')
    rows=index['rows']
    if len(rows)!=120 or interface['population']['face_count']!=120 or interface['population']['capture_count']!=15:
        raise ValueError('Complete 15×8 extraction required')
    if sha((EXTRACT/'manifest.json').read_bytes())!=interface['population']['rows_sha256']:
        raise ValueError('Extractor manifest/interface binding differs')
    if run['status']!='complete' or run['face_count']!=120 or run['interface_sha256']!=sha(interface_raw):
        raise ValueError('Complete extraction receipt differs')
    bykey=defaultdict(list)
    for row in rows:bykey[row['capture_key']].append(row)
    ids={c['capture_id'] for c in pop['captures']}
    if set(bykey)!=ids:raise ValueError('Extractor keys differ from population')
    for key,rr in bykey.items():
        if sorted((r['phase_deg'],r['slot']) for r in rr)!=[(p,s) for p in (0,45) for s in range(4)]:
            raise ValueError(f'Incomplete phase/sector slots: {key}')
    return pop,rows,bykey,sha(interface_raw)


def reconstruct(meter,bykey,interface_sha):
    basis={p:independent_basis(p) for p in (0,45)}
    blocks={};regional_bindings={}
    for key,rows in sorted(bykey.items()):
        block={'m0_content':np.zeros(4096,np.float64),
               'dense_m1':np.zeros((8,12288),np.complex128),
               'dense_m2':np.zeros((8,12288),np.complex128)}
        receipts=[]
        for row in sorted(rows,key=lambda r:(r['phase_deg'],r['slot'])):
            rp=Path(row['receipt_path']);rec_raw=meter.read(rp);rec=json.loads(rec_raw)
            if (rec['status']!='complete' or rec['interface_sha256']!=interface_sha or
                rec['capture_key']!=key or rec['phase_deg']!=row['phase_deg'] or rec['slot']!=row['slot'] or
                rec['source']['rgb_sha256']!=row['rgb_sha256'] or rec['source']['path']!=row['path']):
                raise ValueError(f'Face receipt/input differs: {rp}')
            native_raw=meter.read(rp.parent/'patch_tokens.pt',expected=rec['patch_sha256'])
            native=torch.load(BytesIO(native_raw),map_location='cpu',weights_only=True)
            if tuple(native.shape)!=(1,1089,4096) or native.dtype!=torch.bfloat16:
                raise ValueError(f'Native patch contract differs: {rp}')
            patch=native.float().numpy().reshape(33,33,4096)
            pooled=pool_native(patch)
            regional_raw=meter.read(Path(row['regional_path']),expected=rec['regional_sha256'])
            regional=np.load(BytesIO(regional_raw),allow_pickle=False)
            if regional.shape!=(64,4096) or regional.dtype!=np.float32 or not np.isfinite(regional).all():
                raise ValueError(f'Regional contract differs: {rp}')
            close(meter,pooled,regional,'all_face_pool',POOL_ATOL,POOL_RTOL)
            phase,slot=row['phase_deg'],row['slot'];b=basis[phase]
            block['m0_content']+=.5*(b[0,:,0].real@regional)
            for m in (1,2):
                block[f'dense_m{m}'][(0 if phase==0 else 4)+slot]=(b[m].T@regional).T.ravel()
            receipts.append({'phase_deg':phase,'slot':slot,'regional_sha256':rec['regional_sha256'],
                             'patch_sha256':rec['patch_sha256'],'face_receipt_sha256':sha(rec_raw)})
            meter.counts['faces_pool_checked']+=1
        blocks[key]=block;regional_bindings[key]=receipts
        meter.counts['capture_blocks_reconstructed']+=1
    return blocks,regional_bindings


def compare_blocks(meter,blocks):
    build=meter.json(PROD/'build_receipt.json')
    if build['status']!='complete' or build['capture_count']!=15 or len(build['records'])!=15:
        raise ValueError('Producer block census differs')
    seen=set()
    for rec in build['records']:
        key=rec['capture_key'];seen.add(key)
        raw=meter.read(Path(rec['block_path']),expected=rec['block_sha256'])
        if len(raw)!=rec['block_bytes']:raise ValueError('Producer block byte size differs')
        with np.load(BytesIO(raw),allow_pickle=False) as data:
            for name in ('m0_content','dense_m1','dense_m2'):
                close(meter,blocks[key][name],data[name],f'block_{name}',MOMENT_ATOL,MOMENT_RTOL)
        meter.counts['producer_blocks_checked']+=1
    if seen!=set(blocks):raise ValueError('Producer block identities differ')
    return build


def required_edges(quartets):
    edges=set()
    for q in quartets:
        ids=(q['ep'],q['eq'],q['lp'],q['lq'])
        for a in ids:
            for b in ids:edges.add(tuple(sorted((a,b))))
    return edges


def kernels_from_blocks(meter,blocks,edges):
    out={}
    for a,b in sorted(edges):
        aa,bb=blocks[a],blocks[b]
        grams=[aa[f'dense_m{m}'].conj()@bb[f'dense_m{m}'].T for m in (1,2)]
        kk=exhaustive_kernels(grams)
        out[(a,b)]={v:terms(kk[v]) for v in VARIANTS[:3]}
        out[(a,b)]['content']={'original':float(np.dot(aa['m0_content'],bb['m0_content']))}
        meter.counts['edge_full_24x24_reconstructed']+=1
    return out


def compare_edges(meter,kernels,result):
    meta=result['edge_kernels'];raw=meter.read(Path(meta['path']),expected=meta['sha256'])
    rows=[json.loads(x) for x in raw.splitlines()]
    if len(rows)!=meta['count'] or len(rows)!=len(kernels):raise ValueError('Edge census differs')
    seen=set()
    lookup={'raw':'original','permutation_mean':'mean_mean','centered':'residual','mixed':'mixed'}
    for row in rows:
        key=tuple(sorted((row['capture_a'],row['capture_b'])))
        if key in seen or key not in kernels:raise ValueError('Unexpected/duplicate producer edge')
        seen.add(key)
        for v in VARIANTS:
            for f in (FIELDS if v!='content' else ('raw',)):
                expected=kernels[key][v][lookup[f]]
                close(meter,expected,row[v][f],f'edge_{v}_{f}')
        meter.counts['producer_edges_checked']+=1


def kval(kernels,a,b,v,f):
    t=kernels[tuple(sorted((a,b)))][v]
    return t[{'raw':'original','permutation_mean':'mean_mean','centered':'residual','mixed':'mixed'}[f]]


def quartet(kernels,q,v,f):
    ep,eq,lp,lq=(q[x] for x in ('ep','eq','lp','lq'))
    k=lambda a,b:kval(kernels,a,b,v,f)
    c=k(ep,lp)-k(ep,lq)-k(eq,lp)+k(eq,lq)
    if f=='mixed':return {'C':c,**{n:None for n in STATS[1:]}}
    def d(a,b):
        x=k(a,a)+k(b,b)-2*k(a,b)
        if x<-1e-8*max(1,abs(k(a,a)),abs(k(b,b))):raise ArithmeticError('Negative feature distance')
        return max(0.,x)
    return {'C':c,'same_place_cross_visit_distance':.5*(d(ep,lp)+d(eq,lq)),
            'same_visit_between_place_distance':.5*(d(ep,eq)+d(lp,lq)),
            'cross_visit_between_place_distance':.5*(d(ep,lq)+d(eq,lp))}


def mean(xs):return float(sum(xs)/len(xs))

def aggregate(rows):
    if not rows:return {'quartet_count':0,**{s:None for s in STATS},'C_over_same_visit_between_place_distance':None}
    vals={s:(mean([r[s] for r in rows]) if rows[0][s] is not None else None) for s in STATS}
    den=vals['same_visit_between_place_distance']
    return {'quartet_count':len(rows),**vals,
            'C_over_same_visit_between_place_distance':(vals['C']/den if den is not None and den>0 else None)}


def pair_equal(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['place_a']].append(r);groups[r['place_b']].append(r)
    if not groups:return {'pair_hypothesis_count':0,**{s:None for s in STATS},'C_over_same_visit_between_place_distance':None}
    av={s:(mean([mean([r[s] for r in rr]) for rr in groups.values()]) if rows[0][s] is not None else None) for s in STATS}
    den=av['same_visit_between_place_distance']
    return {'pair_hypothesis_count':len(groups),**av,
            'C_over_same_visit_between_place_distance':(av['C']/den if den is not None and den>0 else None)}


def summaries(rows,captures,components):
    allrows=aggregate(rows)
    greedy=aggregate([r for r in rows if r['greedy_capture_disjoint']])
    capture=[{'excluded_capture_id':k,**aggregate([r for r in rows if k not in (r['ep'],r['eq'],r['lp'],r['lq'])])} for k in captures]
    comp=[{'excluded_site_component_id':k,**aggregate([r for r in rows if k not in (r['component_a'],r['component_b'])])} for k in components]
    return {'equal_quartet':allrows,'pair_hypothesis_equal':pair_equal(rows),
            'frozen_greedy_capture_disjoint':greedy,'leave_one_capture_out':capture,
            'leave_one_site_component_out':comp}


def compare_tree(meter,actual,expected,name):
    if isinstance(actual,dict):
        if not isinstance(expected,dict) or set(actual)-set(expected):raise ValueError(f'Missing summary keys: {name}')
        for k,v in actual.items():compare_tree(meter,v,expected[k],name+'.'+k)
    elif isinstance(actual,list):
        if not isinstance(expected,list) or len(actual)!=len(expected):raise ValueError(f'Summary length differs: {name}')
        for i,(a,b) in enumerate(zip(actual,expected)):compare_tree(meter,a,b,f'{name}.{i}')
    elif isinstance(actual,(float,np.floating)):
        close(meter,actual,expected,name)
    elif actual!=expected:raise ValueError(f'Summary metadata differs: {name}: {actual}/{expected}')


def validate_result(meter,pop,kernels):
    result=meter.json(PROD/'results.json')
    receipt=meter.json(PROD/'result_receipt.json')
    if receipt['status']!='complete' or receipt['result_sha256']!=sha((PROD/'results.json').read_bytes()):
        raise ValueError('Result receipt binding differs')
    compare_edges(meter,kernels,result)
    raw=meter.read(Path(result['quartet_rows']['path']),expected=result['quartet_rows']['sha256'])
    saved=[json.loads(x) for x in raw.splitlines()]
    if len(saved)!=26*13 or len(saved)!=result['quartet_rows']['count'] or len(result['metric_summaries'])!=13:
        raise ValueError('Quartet/summary census differs')
    byid={(r['quartet_id'],r['variant'],r['field']):r for r in saved}
    if len(byid)!=len(saved):raise ValueError('Duplicate quartet metric row')
    captures=sorted(c['capture_id'] for c in pop['captures'])
    comps=sorted({c['site_component'] for c in pop['captures']})
    smap={(r['variant'],r['field']):r for r in result['metric_summaries']}
    for v in VARIANTS:
        for f in (FIELDS if v!='content' else ('raw',)):
            bucket=[]
            for q in pop['quartets']:
                key=(q['quartet_id'],v,f)
                if key not in byid:raise ValueError(f'Missing quartet metric: {key}')
                target=byid.pop(key)
                if target['measurement_status']!='measured':raise ValueError('Unexpected unavailable quartet')
                for name,val in q.items():
                    if target[name]!=val:raise ValueError(f'Quartet identity differs: {key}/{name}')
                own=quartet(kernels,q,v,f)
                for name,val in own.items():compare_tree(meter,val,target[name],f'quartet.{v}.{f}.{name}')
                bucket.append({**q,**own})
                meter.counts['quartet_metric_rows_checked']+=1
            ownsum=summaries(bucket,captures,comps)
            if (v,f) not in smap:raise ValueError('Missing metric summary')
            for name,val in ownsum.items():compare_tree(meter,val,smap[(v,f)][name],f'summary.{v}.{f}.{name}')
            meter.counts['metric_summaries_checked']+=1
    if byid:raise ValueError('Unmatched producer quartet metric rows')
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('operation',choices=('selftest','check'))
    op=ap.parse_args().operation
    if op=='selftest':
        old=old_selftest();assert old['status']=='pass'
        fixture=[{'C':float(i-13),'same_place_cross_visit_distance':2.,
                  'same_visit_between_place_distance':4.,'cross_visit_between_place_distance':6.,
                  'place_a':f'p{i%11}','place_b':f'p{(i+1)%11}',
                  'greedy_capture_disjoint':i in (0,1),'ep':f'c{i%15}','eq':f'c{(i+1)%15}',
                  'lp':f'c{(i+2)%15}','lq':f'c{(i+3)%15}',
                  'component_a':f'k{i%4}','component_b':f'k{(i+1)%4}'} for i in range(26)]
        got=summaries(fixture,[f'c{i}' for i in range(15)],[f'k{i}' for i in range(4)])
        assert got['equal_quartet']['C_over_same_visit_between_place_distance']==-.125
        assert len(got['leave_one_capture_out'])==15 and len(got['leave_one_site_component_out'])==4
        save(OUT/'synthetic_checks.json',{'status':'passed','old_checker_fixture_status':old['status'],
              'quartets':26,'metrics':13,'source_sha256':sha(Path(__file__).read_bytes())})
        return
    meter=Meter()
    with threadpool_limits(limits=4):
        pop,rows,bykey,interface_sha=load_inputs(meter)
        blocks,bindings=reconstruct(meter,bykey,interface_sha)
        compare_blocks(meter,blocks)
        edges=required_edges(pop['quartets'])
        kernels=kernels_from_blocks(meter,blocks,edges)
        result=validate_result(meter,pop,kernels)
    receipt={'schema':'step9_provider_independent_analysis_check/1','status':'passed','pass':True,
             'population_sha256':sha(POP.read_bytes()),
             'extract_manifest_sha256':sha((EXTRACT/'manifest.json').read_bytes()),
             'extract_interface_sha256':interface_sha,
             'extract_run_receipt_sha256':sha((EXTRACT/'run_receipt.json').read_bytes()),
             'analysis_admission_sha256':sha((ROOT/'admission.json').read_bytes()),
             'producer_source_sha256':sha(Path(__file__).with_name('step9_provider_analysis.py').read_bytes()),
             'producer_results_sha256':sha((PROD/'results.json').read_bytes()),
             'producer_result_receipt_sha256':sha((PROD/'result_receipt.json').read_bytes()),
             'checker_source_sha256':sha(Path(__file__).read_bytes()),
             'capture_count':len(blocks),'face_pool_checks':meter.counts['faces_pool_checked'],
             'edge_count':len(kernels),'quartet_metric_rows':meter.counts['quartet_metric_rows_checked'],
             'metric_summaries':meter.counts['metric_summaries_checked'],
             'bytes_read':meter.bytes,'files_read':meter.files,
             'max_abs_disagreement':dict(meter.max_abs),
             'tolerances':{'pool_atol':POOL_ATOL,'pool_rtol':POOL_RTOL,
                           'moment_atol':MOMENT_ATOL,'moment_rtol':MOMENT_RTOL,
                           'kernel_and_aggregate_atol':KERNEL_ATOL,'kernel_and_aggregate_rtol':KERNEL_RTOL},
             'elapsed_seconds':time.monotonic()-meter.started,
             'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    save(OUT/'review.json',receipt)
    print(json.dumps({'status':'passed','faces':receipt['face_pool_checks'],
                      'edges':receipt['edge_count'],'quartet_rows':receipt['quartet_metric_rows'],
                      'seconds':receipt['elapsed_seconds']}))

if __name__=='__main__':main()
