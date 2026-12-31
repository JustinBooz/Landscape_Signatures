#!/usr/bin/env python3
"""Deterministic presentation of completed, independently checked Step 9 effects.

No fitted models, hypothesis selection, new effects, or uncertainty calculation.
Inputs are frozen by SHA-256 in the output. Run only after the numerical check passes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import math

ARMS=('google_repeat','apple_repeat','cross_provider')
TREATMENTS=('authentic','horizon_context25')
LAYOUTS=('AA','AB','BA','BB','layout_expectation')
PRIMARY=('within','centered')

def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def load(path:Path):return json.loads(path.read_text())

def dump(path:Path,value):
    raw=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    with path.open('xb') as f:f.write(raw)

def cell(x):
    if x is None:return '—'
    if isinstance(x,float):return format(x,'.8g')
    return str(x).replace('|','\\|').replace('\n',' ')

def interval(row,scheme):
    if row is None:return None
    return next((x for x in row.get('geographic_uncertainty',[]) if x['scheme']==scheme),None)

def mean_area_D(row):
    if row is None:return None
    values=[a['D'] for a in row['per_area'] if a.get('D') is not None]
    return sum(values)/len(values) if values else None

def occupied_blocks(row,areas,scheme):
    if row is None:return 0
    return len({areas[a['area_id']]['blocks'][scheme] for a in row['per_area']})

def quantiles(values):
    x=sorted(float(v) for v in values)
    def q(p):
        t=(len(x)-1)*p;i=math.floor(t);j=math.ceil(t)
        return x[i]+(t-i)*(x[j]-x[i])
    return {'count':len(x),'min':x[0],'q1':q(.25),'median':q(.5),'q3':q(.75),'max':x[-1]}

def render_plot(rows,root:Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'authentic':'#2b6cb0','horizon_context25':'#bf6b25'}
    fig,axes=plt.subplots(3,1,figsize=(14,10),sharex=False,constrained_layout=True)
    for ax,arm in zip(axes,ARMS):
        selected={t:next((r for r in rows if (r['stratum'],r['arm'],r['treatment'],r['layout_pair'],r['variant'],r['field'])==('primary',arm,t,'layout_expectation','within','centered')),None) for t in TREATMENTS}
        places=sorted({p['area_id'] for r in selected.values() if r for p in r['per_area']})
        for t,offset in (('authentic',-.14),('horizon_context25',.14)):
            r=selected[t]
            if r is None:continue
            area={p['area_id']:p['score'] for p in r['per_area']}
            x=[i+offset for i,a in enumerate(places) if area.get(a) is not None]
            y=[area[a] for a in places if area.get(a) is not None]
            ax.scatter(x,y,s=17,color=colors[t],alpha=.75,label=t.replace('_',' '))
            ci=interval(r,'lv95_20km')
            text=f"{t}: mean={r['area_equal_score']:.4g}; 20 km blocks={ci['block_count'] if ci else 'NA'}"
            if ci and ci.get('interval_95') is not None:text+=f"; CI [{ci['interval_95'][0]:.4g}, {ci['interval_95'][1]:.4g}]"
            else:text+='; no registered interval'
            ax.text(.01,.98-(0 if t=='authentic' else .11),text,transform=ax.transAxes,va='top',fontsize=8,color=colors[t])
        ax.axhline(0,color='#555555',lw=.7)
        ax.set_title(arm.replace('_',' '),loc='left',fontsize=11)
        ax.set_ylabel('area C/D')
        ax.set_xticks(range(len(places)),[a.replace('FRESH-','') for a in places],rotation=90,fontsize=5)
        ax.set_xlim(-.6,max(len(places)-.4,.6))
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Registered within-ring centered arrangement • area-equal primary score',fontsize=12)
    fig.text(.5,0,'Selected-area cluster intervals are approximate; these areas are not a national probability sample. No interval is reported below ten occupied blocks.',ha='center',fontsize=8)
    fig.savefig(root/'primary_area_scores.png',dpi=160)
    fig.savefig(root/'primary_area_scores.svg')
    plt.close(fig)

def build(effects_path:Path,same_path:Path,plan_path:Path,collection_path:Path,check_path:Path,out:Path):
    for p in (effects_path,same_path,plan_path,collection_path,check_path):
        if not p.is_file():raise FileNotFoundError(p)
    effects,same,plan,collection,check=map(load,(effects_path,same_path,plan_path,collection_path,check_path))
    if effects.get('schema')!='step9_expansion_effects/1' or effects.get('status')!='complete_fixed_analysis':raise ValueError('Completed fixed effects required')
    if plan.get('schema')!='step9_expansion_analysis/1' or plan.get('status')!='frozen':raise ValueError('Frozen plan required')
    if check.get('schema')!='step9_expansion_independent_check/1' or check.get('status')!='passed':raise ValueError('Passing independent numerical check required')
    if check.get('inputs',{}).get('effects_sha256')!=sha(effects_path) or check.get('inputs',{}).get('plan_sha256')!=sha(plan_path) or effects.get('bindings',{}).get('plan_sha256')!=sha(plan_path):raise ValueError('Numerical check/effects/plan binding mismatch')
    if same.get('scope')!='Descriptive same-capture physical crop-grid sensitivity; not algebraic heading-origin test or independent observations':raise ValueError('Same-capture diagnostic scope differs')
    if effects_path.parent!=same_path.parent:raise ValueError('Same-capture diagnostic must belong to effects directory')
    summaries=effects['aggregate_summaries'];keys=[(r['stratum'],r['arm'],r['treatment'],r['layout_pair'],r['variant'],r['field']) for r in summaries]
    if len(set(keys))!=len(keys):raise ValueError('Duplicate aggregate identity')
    idx=dict(zip(keys,summaries));strata=list(plan['population_strata']);quartets=plan['quartets']
    if not all(s in strata for q in quartets for s in q['strata']):raise ValueError('Quartet uses unknown stratum')
    if any(q['arm'] not in ARMS for q in quartets):raise ValueError('Unknown provider/date arm')
    readouts=sorted({(r['variant'],r['field']) for r in summaries})
    if len(readouts)!=13:raise ValueError(f'Expected 13 fixed readouts; found {len(readouts)}')
    if not summaries or not same.get('rows'):raise ValueError('Completed aggregate and diagnostic rows required')
    needed={(s,a,t,l,var,field) for s in strata for a in ARMS for t in TREATMENTS for l in LAYOUTS for var,field in readouts}
    extra=set(keys)-needed
    if extra:raise ValueError(f'Unregistered aggregate keys: {len(extra)}')
    quartet_support=Counter((s,q['arm']) for q in quartets for s in q['strata'])
    missing_supported=[k for k in needed if quartet_support[(k[0],k[1])]>0 and k not in idx]
    if missing_supported:raise ValueError(f'Missing registered aggregate rows for supported cohorts: {len(missing_supported)}')
    area_support={k:len({q['area_id'] for q in quartets if k[0] in q['strata'] and k[1]==q['arm']}) for k in ((s,a) for s in strata for a in ARMS)}
    area_meta={a['area_id']:a for a in plan['areas']}
    selected=[]
    for s in strata:
        for a in ARMS:
            for t in TREATMENTS:
                key=(s,a,t,'layout_expectation',*PRIMARY);rr=idx.get(key)
                selected.append({'stratum':s,'arm':a,'treatment':t,'quartet_support':quartet_support[(s,a)],'area_support':area_support[(s,a)],'status':'supported' if rr else 'unsupported_zero_eligible_quartets','aggregate':rr,'mean_area_D':mean_area_D(rr),'primary_20km_block_count':occupied_blocks(rr,area_meta,'lv95_20km'),'primary_20km_uncertainty':interval(rr,'lv95_20km')})
    grid=[]
    for a in ARMS:
        for t in TREATMENTS:
            for l in LAYOUTS:
                grid.append({'arm':a,'treatment':t,'layout_pair':l,'centered_within':idx.get(('primary',a,t,l,*PRIMARY)),'content_companion':idx.get(('primary',a,t,l,'content','raw'))})
    grouped=defaultdict(list)
    for x in same['rows']:
        v=x['phase_distance_over_mean_norm']
        if v is not None:grouped[(x['provider'],x['treatment'],x['variant'],x['field'])].append(v)
    same_grid=[]
    phase_readouts=sorted({(x['variant'],x['field']) for x in same['rows']})
    for provider in ('apple','google'):
        for t in TREATMENTS:
            for var,field in phase_readouts:
                vals=grouped.get((provider,t,var,field),[])
                same_grid.append({'provider':provider,'treatment':t,'variant':var,'field':field,'status':'supported' if vals else 'unsupported','ratio_summary':quantiles(vals) if vals else None})
    bindings={'effects':{'path':str(effects_path.resolve()),'sha256':sha(effects_path)},'same_capture':{'path':str(same_path.resolve()),'sha256':sha(same_path)},'plan':{'path':str(plan_path.resolve()),'sha256':sha(plan_path)},'collection_and_support':{'path':str(collection_path.resolve()),'sha256':sha(collection_path)},'independent_numerical_check':{'path':str(check_path.resolve()),'sha256':sha(check_path)}}
    report={'schema':'step9_expansion_reporting/1','status':'completed_checked_inputs','bindings':bindings,'fixed_primary_target':{'stratum':'primary','variant':'within','field':'centered','layout_pair':'layout_expectation','area_weighting':'uniform mean of area-level C/D'},'primary_and_registered_strata':selected,'primary_layout_and_content_grid':grid,'same_capture_physical_layout_ratio':{'definition':'literal saved phase_distance_squared / mean(A_norm_squared,B_norm_squared); descriptive physical layout comparison, not heading-origin invariance','rows':same_grid},'aggregate_row_count':len(summaries),'all_aggregate_rows':summaries,'collection_and_support':collection,'limitations':['Intervals are approximate for selected areas, not national probability-sample intervals.','Unsupported strata are shown with zero eligible quartet support; no estimate is imputed.','Physical A/B same-capture ratios do not test digital azimuth-origin invariance.']}
    out.mkdir(parents=True,exist_ok=True)
    dump(out/'reporting.json',report)
    cols=['stratum','arm','treatment','layout_pair','variant','field','quartets','areas','20km_blocks','mean_area_C','mean_area_D','mean_area_C_over_D','20km_CI','20km_LOBO','status']
    lines=['# Complete registered aggregate table','','Every effect aggregate row is shown. Rows with zero eligible quartets are explicitly unsupported. `mean_area_C` and `mean_area_D` are separate uniform means across areas; `mean_area_C_over_D` is the uniform mean of area-level ratios and is generally not their ratio. The 20 km interval is an approximate selected-area geographic cluster bootstrap, not a national probability-sample interval. Mixed readouts have no defined denominator or interval, though their occupied block count is shown.','','| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
    for k in sorted(needed,key=lambda k:(strata.index(k[0]),ARMS.index(k[1]),TREATMENTS.index(k[2]),LAYOUTS.index(k[3]),readouts.index((k[4],k[5])))):
        rr=idx.get(k);ci=interval(rr,'lv95_20km');count=quartet_support[(k[0],k[1])]
        cells=[*k,count,rr['area_count'] if rr else 0,occupied_blocks(rr,area_meta,'lv95_20km'),rr['area_equal_C'] if rr else None,mean_area_D(rr),rr['area_equal_score'] if rr else None,ci['interval_95'] if ci else None,ci['leave_one_block_out_range'] if ci else None,'supported' if rr else 'unsupported_zero_eligible_quartets']
        lines.append('| '+' | '.join(cell(x) for x in cells)+' |')
    (out/'full_aggregate_table.md').write_text('\n'.join(lines)+'\n')
    render_plot(summaries,out)
    dump(out/'receipt.json',{'schema':'step9_expansion_report_adapter_receipt/1','status':'complete','bindings':bindings,'aggregate_rows':len(summaries),'table_rows':len(needed),'same_capture_groups':len(same_grid),'files':{name:sha(out/name) for name in ('reporting.json','full_aggregate_table.md','primary_area_scores.png','primary_area_scores.svg')},'source_sha256':sha(Path(__file__))})
    print(json.dumps({'status':'complete','aggregate_rows':len(summaries),'table_rows':len(needed),'output':str(out)}))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('effects','same_capture','plan','collection','check','out'):ap.add_argument('--'+name.replace('_','-'),type=Path,required=True)
    a=ap.parse_args();build(a.effects,a.same_capture,a.plan,a.collection,a.check,a.out)
