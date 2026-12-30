#!/usr/bin/env python3
"""Fixed quartet contrasts with physical-layout controls and geographic units.

No selection, fitting, metadata requests or model inference. Effects require a
frozen plan and a separately bound admission. Only explicitly required kernel
edges are computed, streamed by area; no national all-pairs matrix is created.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import date
from io import BytesIO
import json
from pathlib import Path
import time
import resource
import numpy as np
import step9_native7b_analysis as instrument

sha=instrument.sha_file
encode=instrument.encoded
write=instrument.write_new
ARMS=('google_repeat','apple_repeat','cross_provider')
TREATMENTS=('authentic','horizon_context25')
LAYOUT_PAIRS=(('A','A'),('A','B'),('B','A'),('B','B'))
DISTANCES=('same_visit_between_place_distance','same_place_cross_visit_distance','cross_visit_between_place_distance')

def validate_quartet(q,cap,plan):
    keys=[q[k] for k in ('ep','eq','lp','lq')]
    if len(set(keys))!=4 or any(k not in cap for k in keys):raise ValueError('Four distinct registered captures required')
    cc=[cap[k] for k in keys]
    if q['area_id'] in plan['development_areas_excluded_from_primary']:raise ValueError('Effect-inspected development area in primary')
    if any(c['area_id']!=q['area_id'] or c.get('position_eligible') is not True for c in cc) or len({c['stl_type'] for c in cc})!=1:raise ValueError('Area/type/position eligibility mismatch')
    providers=[c['provider'] for c in cc]
    if q['arm']=='cross_provider':
        if providers!=['apple','apple','google','google']:raise ValueError('Cross-provider quartet direction differs')
    elif providers!=[q['arm'].split('_')[0]]*4:raise ValueError('Repeat quartet provider differs')
    starts=[date.fromisoformat(c['date_start']) for c in cc]
    ends=[date.fromisoformat(c['date_end']) for c in cc]
    if any(a>b for a,b in zip(starts,ends)):raise ValueError('Capture date interval reversed')
    if plan['within_visit_date_matching']=='calendar_month':
        months=[(d.year,d.month) for d in starts]
        if any((d.year,d.month)!=m for d,m in zip(ends,months)) or months[0]!=months[1] or months[2]!=months[3]:raise ValueError('Visit date strata differ')
    else:raise ValueError('Unregistered date matching')
    if q['arm']!='cross_provider' and min((starts[i+2]-ends[i]).days for i in (0,1))<plan['minimum_repeat_gap_days']:raise ValueError('Repeat date gap insufficient')
    p=np.array([[c['E'],c['N']] for c in cc])
    offsets=[float(np.linalg.norm(p[0]-p[2])),float(np.linalg.norm(p[1]-p[3]))]
    sep=float(np.linalg.norm((p[0]+p[2]-p[1]-p[3])/2))
    if max(offsets)>10 or not 100<=sep<=500:raise ValueError('Registered geometric comparison limits violated')

def contrast(edge,ids,variant,field):
    a,b,c,d=ids
    k=lambda x,y:edge(x,y)[variant][field]
    C=k(a,c)-k(a,d)-k(b,c)+k(b,d)
    if field=='mixed':return {'C':C,**{f:None for f in DISTANCES}}
    distance=lambda x,y:k(x,x)+k(y,y)-2*k(x,y)
    return {'C':C,'same_visit_between_place_distance':.5*(distance(a,b)+distance(c,d)),
            'same_place_cross_visit_distance':.5*(distance(a,c)+distance(b,d)),
            'cross_visit_between_place_distance':.5*(distance(a,d)+distance(b,c))}

def mean_rows(rows):
    out={}
    for key in ('C',*DISTANCES):
        vals=[r[key] for r in rows]
        out[key]=None if any(v is None for v in vals) else float(np.mean(vals))
    den=out['same_visit_between_place_distance']
    out['C_over_D']=None if den is None or den<=0 else out['C']/den
    out['quartet_count']=len(rows)
    return out

def summaries(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[(r['stratum'],r['area_id'],r['arm'],r['treatment'],r['layout_pair'],r['variant'],r['field'])].append(r)
    areas=[]
    for key,rr in sorted(grouped.items()):
        stratum,area,arm,treat,pair,var,field=key
        areas.append(dict(stratum=stratum,area_id=area,arm=arm,treatment=treat,layout_pair=pair,variant=var,field=field,**mean_rows(rr)))
    # Random-layout expectation: mean C and D over the four fixed pairings.
    byquartet=defaultdict(list)
    for r in rows:byquartet[(r['stratum'],r['quartet_id'],r['area_id'],r['arm'],r['treatment'],r['variant'],r['field'])].append(r)
    mixed=[]
    for key,rr in byquartet.items():
        if len(rr)!=4 or {r['layout_pair'] for r in rr}!={'AA','AB','BA','BB'}:raise ValueError('All four physical pairings required')
        stratum,q,area,arm,treat,var,field=key
        mixed.append(dict(stratum=stratum,quartet_id=q,area_id=area,arm=arm,treatment=treat,layout_pair='layout_expectation',variant=var,field=field,**mean_rows(rr)))
    grouped=defaultdict(list)
    for r in mixed:grouped[(r['stratum'],r['area_id'],r['arm'],r['treatment'],r['variant'],r['field'])].append(r)
    for key,rr in sorted(grouped.items()):
        stratum,area,arm,treat,var,field=key
        areas.append(dict(stratum=stratum,area_id=area,arm=arm,treatment=treat,layout_pair='layout_expectation',variant=var,field=field,**mean_rows(rr)))
    return areas

def inference(area_rows,area_meta,plan):
    grouped=defaultdict(list)
    for r in area_rows:grouped[(r['stratum'],r['arm'],r['treatment'],r['layout_pair'],r['variant'],r['field'])].append(r)
    outputs=[]
    for key,rr in sorted(grouped.items()):
        stratum,arm,treat,pair,var,field=key
        result=dict(stratum=stratum,arm=arm,treatment=treat,layout_pair=pair,variant=var,field=field,area_count=len(rr),
                    area_equal_C=float(np.mean([r['C'] for r in rr])),
                    area_equal_score=None if any(r['C_over_D'] is None for r in rr) else float(np.mean([r['C_over_D'] for r in rr])),
                    per_area=[{'area_id':r['area_id'],'C':r['C'],'D':r['same_visit_between_place_distance'],'score':r['C_over_D'],'quartets':r['quartet_count']} for r in rr])
        if result['area_equal_score'] is not None:
            vals=np.array([r['C_over_D'] for r in rr],np.float64)
            result['positive_area_count']=int((vals>0).sum());result['area_score_range']=[float(vals.min()),float(vals.max())]
            result['geographic_uncertainty']=[]
            for scheme in plan['geographic_block_schemes']:
                groups=defaultdict(list)
                for n,r in enumerate(rr):groups[str(area_meta[r['area_id']]['blocks'][scheme])].append(n)
                ids=sorted(groups);G=len(ids)
                entry={'scheme':scheme,'block_count':G,'label':'cluster bootstrap across selected geographic blocks; not a national probability-sample interval'}
                omission=[float(np.mean([vals[i] for i in range(len(vals)) if i not in set(groups[g])])) for g in ids] if G>1 else []
                entry['leave_one_block_out_range']=None if not omission else [min(omission),max(omission)]
                if G<plan['minimum_blocks_for_interval']:
                    entry['interval_95']=None;entry['status']='too_few_geographic_blocks_for_registered_interval'
                else:
                    # Shared deterministic draws across all readouts of this arm/scheme.
                    rng=np.random.default_rng(plan['seed']+ARMS.index(arm)*100+plan['geographic_block_schemes'].index(scheme))
                    draws=rng.integers(0,G,size=(plan['bootstrap_replicates'],G))
                    sums=np.array([vals[groups[g]].sum() for g in ids]);counts=np.array([len(groups[g]) for g in ids])
                    boot=sums[draws].sum(1)/counts[draws].sum(1)
                    entry['interval_95']=[float(x) for x in np.quantile(boot,[.025,.975])]
                    entry['status']='computed_approximate';entry['replicates']=plan['bootstrap_replicates']
                result['geographic_uncertainty'].append(entry)
        outputs.append(result)
    return outputs

def run(plan_path,admission_path,out):
    plan=json.loads(plan_path.read_bytes());admission=json.loads(admission_path.read_bytes())
    if plan.get('schema')!='step9_expansion_analysis/1' or plan.get('status')!='frozen':raise ValueError('Frozen analysis plan required')
    if admission.get('status')!='admitted' or admission['plan_sha256']!=sha(plan_path) or admission['statistics_source_sha256']!=sha(Path(__file__)):raise ValueError('Analysis admission differs')
    mr=Path(admission['moments_receipt']['path'])
    if sha(mr)!=admission['moments_receipt']['sha256']:raise ValueError('Moment receipt differs')
    moments=json.loads(mr.read_bytes());assert moments['status']=='complete'
    if moments['bindings']['instrument_sha256']!=sha(Path(instrument.__file__)):raise ValueError('Moment instrument differs from effect instrument')
    cap={r['capture_key']:r for r in plan['captures']};areas={r['area_id']:r for r in plan['areas']}
    if len(cap)!=len(plan['captures']) or len(areas)!=len(plan['areas']):raise ValueError('Duplicate registered capture or area')
    records={(r['capture_key'],r['layout'],r['treatment']):r for r in moments['records']}
    if len(records)!=len(moments['records']):raise ValueError('Duplicate moment identity')
    groups=defaultdict(list);qids=set()
    for q in plan['quartets']:
        if q['quartet_id'] in qids or q['arm'] not in ARMS:raise ValueError('Duplicate or invalid quartet')
        qids.add(q['quartet_id']);validate_quartet(q,cap,plan)
        if not q.get('strata') or len(set(q['strata']))!=len(q['strata']) or 'primary' not in q['strata'] or not set(q['strata'])<=set(plan['population_strata']):raise ValueError('Unregistered population stratum')
        groups[q['area_id']].append(q)
    if not groups:raise ValueError('No registered comparisons')
    # All population/support lookups are checked before exposing any effects.
    for area,qq in groups.items():
        if area not in areas or any(s not in areas[area]['blocks'] for s in plan['geographic_block_schemes']):raise ValueError('Registered geographic block assignment missing')
        keys={q[k] for q in qq for k in ('ep','eq','lp','lq')}
        for key in keys:
            for treatment in TREATMENTS:
                for layout in ('A','B'):
                    rec=records.get((key,layout,treatment))
                    if rec is None or rec['bindings']!=moments['bindings'] or not Path(rec['block_path']).is_file():raise ValueError('Complete bound moment support missing')
    binding={'plan_sha256':sha(plan_path),'admission_sha256':sha(admission_path),'statistics_source_sha256':sha(Path(__file__)),'instrument_source_sha256':sha(Path(instrument.__file__)),'moments_receipt_sha256':sha(mr)}
    out.mkdir(parents=True,exist_ok=True);write(out/'bindings.json',encode(binding))
    if (out/'results.json').exists():raise FileExistsError('Completed effects will not be replayed')
    started=time.monotonic();allrows=[];phase_rows=[];read_bytes=0;edge_total=0
    for area,qq in sorted(groups.items()):
        keys={q[k] for q in qq for k in ('ep','eq','lp','lq')};blocks={}
        for key in keys:
            for treatment in TREATMENTS:
                for layout in ('A','B'):
                    ident=(key,layout,treatment);rec=records[ident];raw=Path(rec['block_path']).read_bytes();read_bytes+=len(raw)
                    if instrument.sha(raw)!=rec['block_sha256']:raise ValueError('Moment block differs')
                    with np.load(BytesIO(raw),allow_pickle=False) as z:blocks[ident]={k:z[k] for k in z.files}
        edges={}
        def edge(a,b):
            k=tuple(sorted((a,b)))
            if k not in edges:edges[k]=instrument.kernel_terms(blocks[k[0]],blocks[k[1]])
            return edges[k]
        # Direct same-capture comparison separates physical crop sensitivity
        # from recurrence across visits, without requiring reliable heading.
        for key in sorted(keys):
            for treatment in TREATMENTS:
                a=(key,'A',treatment);b=(key,'B',treatment)
                aa,ab,bb=edge(a,a),edge(a,b),edge(b,b)
                for var in (*instrument.VARIANTS,'content'):
                    for field in (('raw','permutation_mean','centered') if var!='content' else ('raw',)):
                        va,vab,vb=aa[var][field],ab[var][field],bb[var][field]
                        den=.5*(va+vb)
                        phase_rows.append({'capture_key':key,'provider':cap[key]['provider'],'area_id':area,'treatment':treatment,'variant':var,'field':field,'A_norm_squared':va,'B_norm_squared':vb,'cross_inner_product':vab,'phase_distance_squared':va+vb-2*vab,'phase_distance_over_mean_norm':None if den<=0 else (va+vb-2*vab)/den})
        rr=[]
        for q in qq:
            for treatment in TREATMENTS:
                for early,late in LAYOUT_PAIRS:
                    ids=[(q[k],early if n<2 else late,treatment) for n,k in enumerate(('ep','eq','lp','lq'))]
                    for var in (*instrument.VARIANTS,'content'):
                        for field in (instrument.FIELDS if var!='content' else ('raw',)):
                            values=contrast(edge,ids,var,field)
                            for stratum in q['strata']:rr.append({'stratum':stratum,'quartet_id':q['quartet_id'],'area_id':area,'arm':q['arm'],'treatment':treatment,'layout_pair':early+late,'variant':var,'field':field,**values})
        raw=b''.join(encode(r).replace(b'\n',b'')+b'\n' for r in rr)
        write(out/'areas'/f'{area}.jsonl',raw);allrows.extend(rr);edge_total+=len(edges)
    area_rows=summaries(allrows);summary=inference(area_rows,areas,plan)
    write(out/'same_capture_physical_layout.json',encode({'scope':'Descriptive same-capture physical crop-grid sensitivity; not algebraic heading-origin test or independent observations','rows':phase_rows}))
    result={'schema':'step9_expansion_effects/1','status':'complete_fixed_analysis','bindings':binding,'area_summaries':area_rows,'aggregate_summaries':summary,'quartet_count':len(plan['quartets']),'metric_row_count':len(allrows),'areas':len(groups),'used_kernel_edges':edge_total,'resources':{'moment_bytes_read':read_bytes,'elapsed_seconds':time.monotonic()-started,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},'interpretation':'Effect estimates and approximate geography-cluster uncertainty; independent check and scientific interpretation remain required.'}
    write(out/'results.json',encode(result));print(json.dumps({k:result[k] for k in ['status','quartet_count','metric_row_count','areas','used_kernel_edges','resources']}))

def fixture():
    rows=[]
    for area,n,C,D in [('many',20,10.,10.),('few',1,-1.,1.)]:
        for q in range(n):
            for pair in ('AA','AB','BA','BB'):
                rows.append(dict(stratum='primary',area_id=area,quartet_id=f'{area}{q}',arm='google_repeat',treatment='authentic',layout_pair=pair,variant='within',field='centered',C=C,same_visit_between_place_distance=D,same_place_cross_visit_distance=2.,cross_visit_between_place_distance=2.+C))
    a=summaries(rows);s=inference(a,{'many':{'blocks':{'test':'m'}},'few':{'blocks':{'test':'f'}}},{'seed':20261230,'geographic_block_schemes':['test'],'minimum_blocks_for_interval':10,'bootstrap_replicates':100})
    assert len(s)==5 and all(x['area_equal_score']==0 for x in s)
    assert all(x['geographic_uncertainty'][0]['interval_95'] is None for x in s)
    rng=np.random.default_rng(20261230)
    blocks=[{**{f'dense_m{m}':rng.normal(size=(8,9))+1j*rng.normal(size=(8,9)) for m in (1,2)},'m0_content':rng.normal(size=3)} for _ in range(2)]
    ab=instrument.kernel_terms(*blocks);ba=instrument.kernel_terms(*blocks[::-1])
    err=max(abs(ab[v][f]-ba[v][f]) for v in ab for f in ab[v])
    assert err<1e-9
    print(json.dumps({'status':'pass','unequal_quartet_counts_cannot_overweight_areas':True,'all_four_layouts_retained':True,'insufficient_clusters_not_given_interval':True,'all_kernel_fields_symmetric_max_abs_error':err}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['fixture','run']);p.add_argument('--plan',type=Path);p.add_argument('--admission',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.command=='fixture':fixture()
    elif any(x is None for x in (a.plan,a.admission,a.out)):p.error('--plan --admission --out required')
    else:run(a.plan,a.admission,a.out)
