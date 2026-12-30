#!/usr/bin/env python3
"""Independent saved-field check of the registered Step 9 expansion.

This checker imports only the previously independent 7B angular-basis,
24-by-24 permutation and native-pooling oracles. It never imports producer
moment/statistics code, runs a model, or builds a national all-pairs matrix.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date
from io import BytesIO
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import tempfile
import time

import numpy as np
from PIL import Image
import torch
from threadpoolctl import threadpool_limits
from step9_native7b_check import independent_basis, exhaustive_kernels, terms, pool_native, selftest as oracle_selftest

ARMS=("google_repeat","apple_repeat","cross_provider")
TREATMENTS=("authentic","horizon_context25")
PHASES={"A":(0.,45.),"B":(22.5,67.5)}
PAIRS=(("A","A"),("A","B"),("B","A"),("B","B"))
VARIANTS=("within","field","cross","content")
FIELDS=("raw","permutation_mean","centered","mixed")
DISTANCES=("same_visit_between_place_distance","same_place_cross_visit_distance","cross_visit_between_place_distance")
POOL_ATOL,POOL_RTOL=1e-6,1e-5
MOMENT_ATOL,MOMENT_RTOL=1e-11,1e-9
KERNEL_ATOL,KERNEL_RTOL=1e-11,1e-8


def digest(raw:bytes)->str:return hashlib.sha256(raw).hexdigest()
def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for piece in iter(lambda:stream.read(8*1024*1024),b''):h.update(piece)
    return h.hexdigest()


class Meter:
    def __init__(self):
        self.bytes=0;self.files=0;self.counts=defaultdict(int);self.max_abs=defaultdict(float)
        self.started=time.monotonic()
    def raw(self,path:Path,expected:str|None=None)->bytes:
        raw=path.read_bytes()
        if not raw or (expected is not None and digest(raw)!=expected):raise ValueError(f'Bound input differs: {path}')
        self.bytes+=len(raw);self.files+=1
        return raw
    def obj(self,path:Path,expected:str|None=None)->dict:
        obj=json.loads(self.raw(path,expected))
        if not isinstance(obj,dict):raise ValueError('JSON object required')
        return obj
    def close(self,a,b,name,atol=KERNEL_ATOL,rtol=KERNEL_RTOL):
        if a is None or b is None:
            if a is not None or b is not None:raise ValueError(f'Null value differs: {name}')
            return
        aa=np.asarray(a);bb=np.asarray(b)
        if aa.shape!=bb.shape or not np.isfinite(aa).all() or not np.isfinite(bb).all():
            raise ValueError(f'Shape/nonfinite differs: {name}')
        err=float(np.max(np.abs(aa-bb)))
        bucket=name.split('.',1)[0]
        self.max_abs[bucket]=max(self.max_abs[bucket],err)
        np.testing.assert_allclose(aa,bb,atol=atol,rtol=rtol,err_msg=name)
        self.counts['scalar_values_checked']+=aa.size


def indexed_inputs(m:Meter,plan_path:Path,extraction:Path,moment_path:Path,effects_path:Path):
    plan=m.obj(plan_path);inter_path=extraction/'interface.json';index_path=extraction/'manifest.json';run_path=extraction/'run_receipt.json'
    inter=m.obj(inter_path);index=m.obj(index_path);done=m.obj(run_path)
    moment=m.obj(moment_path);effects=m.obj(effects_path)
    if plan.get('schema')!='step9_expansion_analysis/1' or plan.get('status')!='frozen':raise ValueError('Frozen analysis plan required')
    if inter.get('schema')!='step9_expansion_extraction/1' or done.get('status')!='complete' or done.get('interface_sha256')!=sha(inter_path) or done.get('unchanged_canary_exact') is not True:raise ValueError('Complete canary-bound extraction required')
    if index.get('schema')!='step9_expansion_extraction/1_index' or inter['population']['rows_sha256']!=sha(index_path):raise ValueError('Extracted face index differs')
    if done['face_count']!=len(index['rows']) or len(index['rows'])!=32*inter['population']['capture_count']:raise ValueError('All 32 physical/treatment views required')
    if moment.get('status')!='complete' or moment['bindings']['interface_sha256']!=sha(inter_path) or moment['bindings']['index_sha256']!=sha(index_path):raise ValueError('Complete bound moments required')
    if effects.get('schema')!='step9_expansion_effects/1' or effects.get('status')!='complete_fixed_analysis' or effects['bindings']['plan_sha256']!=sha(plan_path) or effects['bindings']['moments_receipt_sha256']!=sha(moment_path):raise ValueError('Bound fixed effects required')
    rows=index['rows'];bygroup=defaultdict(list)
    for row in rows:
        bygroup[(row['capture_key'],row['layout'],row['treatment'])].append(row)
    keys={r['capture_key'] for r in rows}
    if len(bygroup)!=4*len(keys) or len(keys)!=inter['population']['capture_count'] or moment['capture_count']!=len(keys):raise ValueError('Capture/block census differs')
    for (key,layout,treat),rr in bygroup.items():
        if layout not in PHASES or treat not in TREATMENTS or len(rr)!=8 or sorted((float(r['phase_deg']),r['slot']) for r in rr)!=sorted((p,s) for p in PHASES[layout] for s in range(4)):
            raise ValueError(f'Incomplete capture arm: {key}/{layout}/{treat}')
    recs={(r['capture_key'],r['layout'],r['treatment']):r for r in moment['records']}
    if len(recs)!=len(moment['records']) or set(recs)!=set(bygroup) or moment['block_count']!=len(recs):raise ValueError('Moment block identities differ')
    for (key,layout,treat),rec in recs.items():
        if rec.get('bindings')!=moment['bindings'] or float(rec.get('origin_deg'))!=PHASES[layout][0]:
            raise ValueError(f'Moment source/origin binding differs: {key}/{layout}/{treat}')
    caps={c['capture_key']:c for c in plan['captures']};areas={a['area_id']:a for a in plan['areas']}
    if len(caps)!=len(plan['captures']) or len(areas)!=len(plan['areas']) or not set(caps)<=keys:raise ValueError('Registered capture/area census differs')
    if any(row['capture_key'] in caps and row['provider']!=caps[row['capture_key']]['provider'] for row in rows):
        raise ValueError('Registered provider and extracted source differ')
    return plan,inter,index,moment,effects,bygroup,recs,caps,areas


def validate_quartet(q,cap,plan):
    ids=[q[k] for k in ('ep','eq','lp','lq')]
    if len(set(ids))!=4 or any(k not in cap for k in ids):raise ValueError('Quartet capture identity differs')
    cc=[cap[k] for k in ids]
    if q['arm'] not in ARMS or q['area_id'] in plan['development_areas_excluded_from_primary'] or any(c['area_id']!=q['area_id'] or c.get('position_eligible') is not True for c in cc) or len({c['stl_type'] for c in cc})!=1:raise ValueError('Registered area/type/position differs')
    providers=[c['provider'] for c in cc]
    if providers!=(['apple','apple','google','google'] if q['arm']=='cross_provider' else [q['arm'].split('_')[0]]*4):raise ValueError('Provider quartet differs')
    starts=[date.fromisoformat(c['date_start']) for c in cc];ends=[date.fromisoformat(c['date_end']) for c in cc]
    if any(a>b for a,b in zip(starts,ends)) or plan['within_visit_date_matching']!='calendar_month' or any((a.year,a.month)!=(b.year,b.month) for a,b in zip(starts,ends)) or (starts[0].year,starts[0].month)!=(starts[1].year,starts[1].month) or (starts[2].year,starts[2].month)!=(starts[3].year,starts[3].month):raise ValueError('Calendar-month visit match differs')
    if q['arm']!='cross_provider' and any((starts[i+2]-ends[i]).days<plan['minimum_repeat_gap_days'] for i in (0,1)):raise ValueError('Repeat gap differs')
    p=np.array([[c['E'],c['N']] for c in cc],np.float64)
    if any(np.linalg.norm(p[i]-p[i+2])>10 for i in (0,1)) or not 100<=np.linalg.norm((p[0]+p[2]-p[1]-p[3])/2)<=500:raise ValueError('Direct-place geometry differs')
    if not q.get('strata') or len(set(q['strata']))!=len(q['strata']) or 'primary' not in q['strata'] or not set(q['strata'])<=set(plan['population_strata']):raise ValueError('Unregistered stratum')


def face(m:Meter,row:dict,interface_sha:str,regional_cache:dict)->tuple[np.ndarray,str,str]:
    rp=Path(row['receipt_path']);rec=m.obj(rp)
    if rec.get('status')!='complete' or rec.get('capture_key')!=row['capture_key'] or float(rec['phase_deg'])!=float(row['phase_deg']) or rec.get('slot')!=row['slot'] or rec.get('source',{}).get('rgb_sha256')!=row['rgb_sha256']:
        raise ValueError('Face receipt identity differs')
    if row.get('reused'):
        if row['layout']!='A' or row['treatment']!='authentic' or sha(rp)!=row['original_receipt_sha256'] or rec['interface_sha256']!=row['original_interface_sha256']:
            raise ValueError('Reused authentic-A receipt differs')
        if sha(Path(row['original_interface_path']))!=row['original_interface_sha256']:raise ValueError('Reused model interface changed')
    elif rec.get('interface_sha256')!=interface_sha or any(rec.get(k)!=row[k] for k in ('provider','layout','treatment')):
        raise ValueError('New face measurement interface/arm differs')
    if not row.get('reused') and (rec.get('source',{}).get('path')!=row['path'] or rec['source'].get('sha256')!=row['sha256']):
        raise ValueError('New face PNG receipt differs')
    raw=m.raw(Path(row['path']),row['sha256'])
    if len(raw)!=row['png_bytes']:raise ValueError('View byte count differs')
    with Image.open(BytesIO(raw)) as im:
        if im.mode!='RGB' or im.size!=(518,518) or digest(np.asarray(im).tobytes())!=row['rgb_sha256']:
            raise ValueError('Encoder RGB source differs')
    regional_raw=m.raw(Path(row['regional_path']),rec['regional_sha256'])
    if row.get('reused') and rec['regional_sha256']!=row['regional_sha256']:raise ValueError('Reused regional binding differs')
    value=np.load(BytesIO(regional_raw),allow_pickle=False)
    if value.shape!=(64,4096) or value.dtype!=np.float32 or not np.isfinite(value).all():raise ValueError('Regional field shape/precision differs')
    position=(row['provider'],row['layout'],row['treatment'],float(row['phase_deg']),row['slot'])
    previous=regional_cache.get(position)
    if previous is None or row['capture_key']<previous[0]:
        regional_cache[position]=(row['capture_key'],row,rec,value.copy())
    m.counts['regional_faces_verified']+=1
    return value,sha(rp),rec['regional_sha256']


def reconstruct(m:Meter,key:tuple,rows:list[dict],moment_rec:dict,interface_sha:str,regional_cache:dict):
    capture,layout,treat=key
    ordered=sorted(rows,key=lambda r:(float(r['phase_deg']),r['slot']))
    block={'m0_content':np.zeros(4096,np.float64),'dense_m1':np.zeros((8,12288),np.complex128),'dense_m2':np.zeros((8,12288),np.complex128)}
    basis={0.:independent_basis(0.),45.:independent_basis(45.)}
    sources=[]
    for row in ordered:
        phase=float(row['phase_deg']);relative=phase-PHASES[layout][0]
        if relative not in basis:raise ValueError('Physical phase/ring differs')
        regional,receipt_sha,regional_sha=face(m,row,interface_sha,regional_cache)
        rp=Path(row['receipt_path'])
        sources.append({'receipt_path':str(rp),'receipt_sha256':receipt_sha,
            'regional_path':str(row['regional_path']),'regional_sha256':regional_sha,
            'phase_deg':phase,'slot':row['slot'],'reused':bool(row.get('reused'))})
        b=basis[relative];i=(0 if relative==0 else 4)+row['slot']
        block['m0_content']+=.5*(b[0,:,0].real@regional)
        for order in (1,2):block[f'dense_m{order}'][i]=(b[order].T@regional).T.ravel()
    rec=moment_rec
    if rec['capture_key']!=capture or rec['layout']!=layout or rec['treatment']!=treat:
        raise ValueError('Moment receipt identity differs')
    if rec.get('sources')!=sources:raise ValueError('Moment source field/receipt bindings differ')
    raw=m.raw(Path(rec['block_path']),rec['block_sha256'])
    if len(raw)!=rec['block_bytes']:raise ValueError('Moment block byte count differs')
    with np.load(BytesIO(raw),allow_pickle=False) as saved:
        if set(saved.files)!=set(block):raise ValueError('Moment fields differ')
        for name in block:m.close(block[name],saved[name],f'moment_{name}',MOMENT_ATOL,MOMENT_RTOL)
    m.counts['moment_blocks_reconstructed']+=1
    return block


def kernel(a:dict,b:dict):
    gram=[a[f'dense_m{order}'].conj()@b[f'dense_m{order}'].T for order in (1,2)]
    full=exhaustive_kernels(gram)
    output={v:terms(full[v]) for v in VARIANTS[:3]}
    output['content']={'original':float(np.dot(a['m0_content'],b['m0_content']))}
    return output


def kval(edges,a,b,variant,field):
    value=edges[tuple(sorted((a,b)))][variant]
    return value[{'raw':'original','permutation_mean':'mean_mean','centered':'residual','mixed':'mixed'}[field]]


def effect(edges,ids,variant,field):
    a,b,c,d=ids;k=lambda x,y:kval(edges,x,y,variant,field)
    C=k(a,c)-k(a,d)-k(b,c)+k(b,d)
    if field=='mixed':return {'C':C,**{f:None for f in DISTANCES}}
    def dist(x,y):
        value=k(x,x)+k(y,y)-2*k(x,y)
        if value<-1e-8*max(1,abs(k(x,x)),abs(k(y,y))):raise ArithmeticError('Negative squared feature distance')
        return max(0.,value)
    return {'C':C,'same_visit_between_place_distance':.5*(dist(a,b)+dist(c,d)),
            'same_place_cross_visit_distance':.5*(dist(a,c)+dist(b,d)),
            'cross_visit_between_place_distance':.5*(dist(a,d)+dist(b,c))}


def compare_dict(m:Meter,expected:dict,actual:dict,label:str):
    if set(expected)!=set(actual):raise ValueError(f'Field set differs: {label}')
    for key,value in expected.items():
        got=actual[key]
        if value is None or isinstance(value,(float,np.floating)):
            m.close(value,got,label+'.'+key)
        elif value!=got:raise ValueError(f'Identity differs: {label}.{key}: {value}/{got}')


def mean_metric(rows:list[dict])->dict:
    out={}
    for name in ('C',*DISTANCES):
        vals=[r[name] for r in rows]
        out[name]=None if any(x is None for x in vals) else float(sum(vals)/len(vals))
    d=out['same_visit_between_place_distance']
    out['C_over_D']=None if d is None or d<=0 else out['C']/d
    out['quartet_count']=len(rows)
    return out


def expected_summaries(rows:list[dict]):
    grouped=defaultdict(list)
    for r in rows:grouped[(r['stratum'],r['area_id'],r['arm'],r['treatment'],r['layout_pair'],r['variant'],r['field'])].append(r)
    result=[]
    for k,rr in sorted(grouped.items()):
        result.append(dict(zip(('stratum','area_id','arm','treatment','layout_pair','variant','field'),k),**mean_metric(rr)))
    byq=defaultdict(list)
    for r in rows:byq[(r['stratum'],r['quartet_id'],r['area_id'],r['arm'],r['treatment'],r['variant'],r['field'])].append(r)
    layout=[]
    for k,rr in byq.items():
        if len(rr)!=4 or {r['layout_pair'] for r in rr}!={'AA','AB','BA','BB'}:raise ValueError('Four physical layout contrasts required')
        layout.append(dict(zip(('stratum','quartet_id','area_id','arm','treatment','variant','field'),k),layout_pair='layout_expectation',**mean_metric(rr)))
    grouped=defaultdict(list)
    for r in layout:grouped[(r['stratum'],r['area_id'],r['arm'],r['treatment'],r['variant'],r['field'])].append(r)
    for k,rr in sorted(grouped.items()):
        d=dict(zip(('stratum','area_id','arm','treatment','variant','field'),k));d['layout_pair']='layout_expectation';d.update(mean_metric(rr));result.append(d)
    return result


def aggregate(area_rows:list[dict],areas:dict,plan:dict):
    grouped=defaultdict(list)
    for r in area_rows:grouped[(r['stratum'],r['arm'],r['treatment'],r['layout_pair'],r['variant'],r['field'])].append(r)
    result=[]
    for k,rr in sorted(grouped.items()):
        rr=sorted(rr,key=lambda x:x['area_id'])
        item=dict(zip(('stratum','arm','treatment','layout_pair','variant','field'),k))
        scores=[r['C_over_D'] for r in rr]
        item.update(area_count=len(rr),area_equal_C=float(sum(r['C'] for r in rr)/len(rr)),
                    area_equal_score=None if any(s is None for s in scores) else float(sum(scores)/len(scores)),
                    per_area=[{'area_id':r['area_id'],'C':r['C'],'D':r['same_visit_between_place_distance'],
                               'score':r['C_over_D'],'quartets':r['quartet_count']} for r in rr])
        if item['area_equal_score'] is not None:
            vals=np.array(scores,np.float64);item['positive_area_count']=int((vals>0).sum())
            item['area_score_range']=[float(vals.min()),float(vals.max())];item['geographic_uncertainty']=[]
            for scheme_index,scheme in enumerate(plan['geographic_block_schemes']):
                groups=defaultdict(list)
                for i,r in enumerate(rr):groups[str(areas[r['area_id']]['blocks'][scheme])].append(i)
                names=sorted(groups);G=len(names)
                entry={'scheme':scheme,'block_count':G,'label':'cluster bootstrap across selected geographic blocks; not a national probability-sample interval'}
                omit=[float(np.mean(np.delete(vals,groups[g]))) for g in names] if G>1 else []
                entry['leave_one_block_out_range']=None if not omit else [min(omit),max(omit)]
                if G<plan['minimum_blocks_for_interval']:
                    entry.update(interval_95=None,status='too_few_geographic_blocks_for_registered_interval')
                else:
                    rng=np.random.default_rng(plan['seed']+ARMS.index(k[1])*100+scheme_index)
                    draws=rng.integers(0,G,size=(plan['bootstrap_replicates'],G))
                    means=np.array([vals[groups[g]].sum() for g in names]);counts=np.array([len(groups[g]) for g in names])
                    samples=means[draws].sum(axis=1)/counts[draws].sum(axis=1)
                    entry.update(interval_95=[float(v) for v in np.quantile(samples,[.025,.975])],status='computed_approximate',replicates=plan['bootstrap_replicates'])
                item['geographic_uncertainty'].append(entry)
        result.append(item)
    return result


def compare_tree(m:Meter,expected,actual,label):
    if isinstance(expected,dict):
        if not isinstance(actual,dict) or set(expected)!=set(actual):raise ValueError(f'Tree fields differ: {label}')
        for key in expected:compare_tree(m,expected[key],actual[key],label+'.'+key)
    elif isinstance(expected,list):
        if not isinstance(actual,list) or len(expected)!=len(actual):raise ValueError(f'Tree length differs: {label}')
        for i,(a,b) in enumerate(zip(expected,actual)):compare_tree(m,a,b,f'{label}.{i}')
    elif isinstance(expected,(float,np.floating)) or expected is None:m.close(expected,actual,label)
    elif expected!=actual:raise ValueError(f'Tree identity differs: {label}: {expected}/{actual}')


def native_spotcheck(m:Meter,regional_cache:dict):
    providers={p for p,_,_,_,_ in regional_cache}
    if providers!={'google','apple'}:raise ValueError('Both providers required for native pooling coverage')
    expected={(p,l,t,phase,s) for p in providers for l,ps in PHASES.items() for phase in ps for t in TREATMENTS for s in range(4)}
    if set(regional_cache)!=expected:raise ValueError('All provider/physical/treatment native sampling positions required')
    chosen=[]
    for position,(key,row,rec,regional) in sorted(regional_cache.items()):
        native_raw=m.raw(Path(row['patch_path']),rec['patch_sha256'])
        native=torch.load(BytesIO(native_raw),map_location='cpu',weights_only=True)
        if tuple(native.shape)!=(1,1089,4096) or native.dtype!=torch.bfloat16:raise ValueError('Native 7B tensor differs')
        pooled=pool_native(native.float().numpy().reshape(33,33,4096))
        m.close(pooled,regional,'native_pool',POOL_ATOL,POOL_RTOL)
        chosen.append({'provider':position[0],'layout':position[1],'treatment':position[2],
                       'phase_deg':position[3],'slot':position[4],'capture_key':key,'patch_sha256':rec['patch_sha256']})
    return chosen


def check(plan_path:Path,extraction:Path,moment_path:Path,effects_path:Path,out:Path):
    m=Meter()
    with threadpool_limits(limits=4):
        plan,inter,index,moments,effects,bygroup,moment_recs,caps,areas=indexed_inputs(m,plan_path,extraction,moment_path,effects_path)
        groups=defaultdict(list);qids=set()
        for q in plan['quartets']:
            if q['quartet_id'] in qids:raise ValueError('Duplicate registered quartet')
            qids.add(q['quartet_id']);validate_quartet(q,caps,plan)
            if q['area_id'] not in areas or any(s not in areas[q['area_id']]['blocks'] for s in plan['geographic_block_schemes']):raise ValueError('Geographic assignment missing')
            groups[q['area_id']].append(q)
        if not groups:raise ValueError('No registered quartet')
        expected_rows=[];expected_phase=[];regional_cache={};edge_count=0
        verified_groups=set()
        interface_sha=sha(extraction/'interface.json')
        for area,quartets in sorted(groups.items()):
            used_keys={q[k] for q in quartets for k in ('ep','eq','lp','lq')}
            blocks={}
            for key in sorted(used_keys):
                for treat in TREATMENTS:
                    for layout in ('A','B'):
                        ident=(key,layout,treat)
                        blocks[ident]=reconstruct(m,ident,bygroup[ident],moment_recs[ident],interface_sha,regional_cache)
                        verified_groups.add(ident)
            edges={}
            def get(a,b):
                k=tuple(sorted((a,b)))
                if k not in edges:edges[k]=kernel(blocks[k[0]],blocks[k[1]])
                return edges[k]
            def value(a,b,var,field):return get(a,b)[var][{'raw':'original','permutation_mean':'mean_mean','centered':'residual','mixed':'mixed'}[field]]
            for key in sorted(used_keys):
                for treat in TREATMENTS:
                    a=(key,'A',treat);b=(key,'B',treat)
                    for var in VARIANTS:
                        for field in (FIELDS[:3] if var!='content' else ('raw',)):
                            aa=value(a,a,var,field);ab=value(a,b,var,field);bb=value(b,b,var,field)
                            den=.5*(aa+bb);distance=aa+bb-2*ab
                            expected_phase.append({'capture_key':key,'provider':caps[key]['provider'],'area_id':area,'treatment':treat,'variant':var,'field':field,
                                'A_norm_squared':aa,'B_norm_squared':bb,'cross_inner_product':ab,'phase_distance_squared':distance,
                                'phase_distance_over_mean_norm':None if den<=0 else distance/den})
            saved_path=effects_path.parent/'areas'/f'{area}.jsonl'
            saved=[json.loads(line) for line in m.raw(saved_path).splitlines()]
            expected=[]
            for q in quartets:
                for treat in TREATMENTS:
                    for early,late in PAIRS:
                        ids=[(q[k],early if i<2 else late,treat) for i,k in enumerate(('ep','eq','lp','lq'))]
                        # Populate every needed edge lazily; no national pair matrix.
                        for x in ids:
                            for y in ids:get(x,y)
                        for var in VARIANTS:
                            for field in (FIELDS if var!='content' else ('raw',)):
                                values=effect(edges,ids,var,field)
                                for stratum in q['strata']:
                                    expected.append({'stratum':stratum,'quartet_id':q['quartet_id'],'area_id':area,'arm':q['arm'],
                                        'treatment':treat,'layout_pair':early+late,'variant':var,'field':field,**values})
            if len(expected)!=len(saved):raise ValueError(f'Area quartet row count differs: {area}')
            for i,(own,actual) in enumerate(zip(expected,saved)):
                compare_dict(m,own,actual,f'quartet.{area}.{i}')
            expected_rows.extend(expected);edge_count+=len(edges)
            m.counts['areas_checked']+=1;m.counts['quartet_metric_rows_checked']+=len(expected)
            blocks.clear();edges.clear()
        for ident in sorted(set(bygroup)-verified_groups):
            reconstruct(m,ident,bygroup[ident],moment_recs[ident],interface_sha,regional_cache)
        if m.counts['moment_blocks_reconstructed']!=len(bygroup):raise ValueError('Every extraction moment must be reconstructed once')
        chosen=native_spotcheck(m,regional_cache)
        actual_phase=m.obj(effects_path.parent/'same_capture_physical_layout.json')['rows']
        if len(actual_phase)!=len(expected_phase):raise ValueError('Same-capture phase row count differs')
        for i,(own,actual) in enumerate(zip(expected_phase,actual_phase)):compare_dict(m,own,actual,f'physical_layout.{i}')
        area_rows=expected_summaries(expected_rows)
        compare_tree(m,area_rows,effects['area_summaries'],'area_summaries')
        summary=aggregate(area_rows,areas,plan)
        compare_tree(m,summary,effects['aggregate_summaries'],'aggregate_summaries')
        if (effects['quartet_count']!=len(plan['quartets']) or effects['metric_row_count']!=len(expected_rows)
                or effects['areas']!=len(groups) or effects['used_kernel_edges']!=edge_count):raise ValueError('Effects count/resource census differs')
        result={'schema':'step9_expansion_independent_check/1','status':'passed','inputs':{
                'plan_sha256':sha(plan_path),'interface_sha256':sha(extraction/'interface.json'),
                'index_sha256':sha(extraction/'manifest.json'),'run_receipt_sha256':sha(extraction/'run_receipt.json'),
                'moments_receipt_sha256':sha(moment_path),'effects_sha256':sha(effects_path)},
                'counts':dict(m.counts),'capture_count':len({r['capture_key'] for r in index['rows']}),
                'quartet_count':len(plan['quartets']),'used_kernel_edges':edge_count,
                'native_pool_spotcheck_coverage':chosen,'max_abs_error':dict(m.max_abs),
                'resources':{'input_bytes_read':m.bytes,'input_files_read':m.files,
                    'elapsed_seconds':time.monotonic()-m.started,
                    'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
                'scope':'Independent saved-field algebra and selected native pooling, not model inference or new selection'}
        out.mkdir(parents=True,exist_ok=True);path=out/'check_receipt.json';raw=(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
        if path.exists():raise FileExistsError('Independent check already completed')
        temp=path.with_name(path.name+'.tmp')
        with temp.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
        print(json.dumps({'status':'passed','capture_count':result['capture_count'],'quartets':result['quartet_count'],
                          'edges':edge_count,'native_spotchecks':len(chosen),'elapsed_seconds':result['resources']['elapsed_seconds']},sort_keys=True))


def fixture():
    # Tiny generated moments test the independent permutation oracle and
    # layout/area aggregation without touching saved experiment fields.
    rng=np.random.default_rng(20261231)
    oracle=oracle_selftest()
    if oracle['status']!='pass':raise AssertionError('Prior independent angular/native oracle failed')
    b0=independent_basis(0.);b45=independent_basis(45.)
    if b0.shape!=(3,64,3) or b45.shape!=(3,64,3):raise AssertionError('Independent angular basis differs')
    with tempfile.TemporaryDirectory(prefix='step9_expansion_check_fixture_') as tmp:
        root=Path(tmp);image_path=root/'source.png'
        Image.new('RGB',(518,518),(90,120,150)).save(image_path)
        png_sha=sha(image_path)
        rgb_sha=digest(np.asarray(Image.open(image_path)).tobytes())
        rows=[];sources=[];zeros=np.zeros((64,4096),np.float32)
        for phase in PHASES['A']:
            for slot in range(4):
                dest=root/f'{int(phase)}_{slot}';dest.mkdir()
                regional=dest/'regional.npy';np.save(regional,zeros,allow_pickle=False)
                recpath=dest/'receipt.json'
                rec={'status':'complete','capture_key':'synthetic','provider':'google',
                     'layout':'A','treatment':'authentic','phase_deg':phase,'slot':slot,
                     'interface_sha256':'synthetic-interface','source':{'path':str(image_path),
                     'sha256':png_sha,'rgb_sha256':rgb_sha},'regional_sha256':sha(regional)}
                recpath.write_text(json.dumps(rec))
                row={'capture_key':'synthetic','provider':'google','layout':'A','treatment':'authentic',
                     'phase_deg':phase,'slot':slot,'reused':False,'receipt_path':str(recpath),
                     'regional_path':str(regional),'path':str(image_path),'sha256':png_sha,
                     'png_bytes':image_path.stat().st_size,'rgb_sha256':rgb_sha}
                rows.append(row)
                sources.append({'receipt_path':str(recpath),'receipt_sha256':sha(recpath),
                    'regional_path':str(regional),'regional_sha256':sha(regional),
                    'phase_deg':phase,'slot':slot,'reused':False})
        block_path=root/'moments.npz'
        np.savez_compressed(block_path,m0_content=np.zeros(4096,np.float64),
            dense_m1=np.zeros((8,12288),np.complex128),dense_m2=np.zeros((8,12288),np.complex128))
        moment_rec={'capture_key':'synthetic','layout':'A','treatment':'authentic',
                    'block_path':str(block_path),'block_sha256':sha(block_path),
                    'block_bytes':block_path.stat().st_size,'sources':sources}
        fm=Meter();reconstruct(fm,('synthetic','A','authentic'),rows,moment_rec,'synthetic-interface',{})
        if fm.counts['regional_faces_verified']!=8 or fm.counts['moment_blocks_reconstructed']!=1:
            raise AssertionError('Synthetic face/moment IO fixture differs')
    aa={'m0_content':rng.normal(size=3),'dense_m1':rng.normal(size=(8,6))+1j*rng.normal(size=(8,6)),
        'dense_m2':rng.normal(size=(8,6))+1j*rng.normal(size=(8,6))}
    bb={'m0_content':rng.normal(size=3),'dense_m1':rng.normal(size=(8,6))+1j*rng.normal(size=(8,6)),
        'dense_m2':rng.normal(size=(8,6))+1j*rng.normal(size=(8,6))}
    ab=kernel(aa,bb);ba=kernel(bb,aa)
    names=('original','mean_mean','residual','mixed')
    err=max(abs(ab[v][f]-ba[v][f]) for v in VARIANTS for f in (names if v!='content' else ('original',)))
    if err>1e-9:raise AssertionError('Independent kernel symmetry differs')
    rows=[]
    for area,n,c,d in (('a',4,2.,4.),('b',1,-1.,2.)):
        for q in range(n):
            for pair in ('AA','AB','BA','BB'):
                rows.append({'stratum':'primary','quartet_id':f'{area}{q}','area_id':area,'arm':'google_repeat',
                    'treatment':'authentic','layout_pair':pair,'variant':'within','field':'centered','C':c,
                    'same_visit_between_place_distance':d,'same_place_cross_visit_distance':3.,
                    'cross_visit_between_place_distance':3.+c})
    summaries=expected_summaries(rows)
    areas={'a':{'blocks':{'test':'x'}},'b':{'blocks':{'test':'y'}}}
    plan={'geographic_block_schemes':['test'],'minimum_blocks_for_interval':3,'seed':20261231,'bootstrap_replicates':10}
    aggregate_rows=aggregate(summaries,areas,plan)
    if len(summaries)!=10 or len(aggregate_rows)!=5 or any(x['area_equal_score']!=0 for x in aggregate_rows):raise AssertionError('Area/layout equal weighting differs')
    print(json.dumps({'status':'passed','kernel_symmetry_max_abs_error':err,
                      'area_equal_weighting':True,'all_four_layouts':True,'too_few_blocks_interval_null':True,
                      'independent_angular_and_pool_oracle':oracle['status'],
                      'synthetic_eight_face_moment_io':True},sort_keys=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('fixture','check'))
    p.add_argument('--plan',type=Path);p.add_argument('--extraction',type=Path)
    p.add_argument('--moments',type=Path);p.add_argument('--effects',type=Path);p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.command=='fixture':fixture();return
    if any(x is None for x in (args.plan,args.extraction,args.moments,args.effects,args.out)):
        p.error('check requires --plan --extraction --moments --effects --out')
    check(args.plan,args.extraction,args.moments,args.effects,args.out)


if __name__=='__main__':main()
