#!/usr/bin/env python3
"""Prespecified component summaries and matched controls for repeat expansion.

Only consume a frozen, visually qualified graph and its bound feature manifest.
Controls are descriptive; neither cells nor proxy campaigns imply independence.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from panorama_repeat_analysis import binding, dump, _feature_vector, _cosdist, EXPECTED_DIMS


def metric(a,b):
    c=float(a@b);d=float((a@a+b@b)/2)
    residual=float((a-b)@(a-b)/2)
    error=abs((d-c)-residual)
    if error>1e-10:raise ValueError('Contrast algebraic reconstruction failed')
    return {'C':c,'D':d,'alignment':None if d<=0 else c/d,
            'half_squared_difference':residual,'algebraic_identity_error':error}


def summary(rows):
    c=math.fsum(r['C'] for r in rows);d=math.fsum(r['D'] for r in rows)
    groups=defaultdict(list)
    for r in rows:groups[r['component']].append(r)
    vals=[]
    for k,v in sorted(groups.items()):
        cc=math.fsum(r['C'] for r in v);dd=math.fsum(r['D'] for r in v)
        vals.append({'component':k,'n':len(v),'C':cc,'D':dd,'alignment':None if dd<=0 else cc/dd})
    finite=[v['alignment'] for v in vals if v['alignment'] is not None]
    return {'n':len(rows),'sum_C':c,'sum_D':d,'pooled_alignment':None if d<=0 else c/d,
            'component_count':len(groups),'component_alignments':vals,
            'equal_component_alignment':None if not finite else float(np.mean(finite,dtype=np.float64)),
            'positive_C':sum(r['C']>0 for r in rows),'undefined_components':len(vals)-len(finite)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--graph',type=Path,action='append',required=True)
    p.add_argument('--core-result',type=Path,action='append',required=True,
                   help='Completed unchanged-engine result for each exact frozen graph')
    p.add_argument('--features',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise SystemExit('Result already exists; refuse overwrite')
    graphs=[json.loads(x.read_text()) for x in a.graph]
    core={}
    feature_binding=binding(a.features)
    for path in a.core_result:
        result=json.loads(path.read_text())
        if result['schema']!='panorama_repeat_fp64_contrasts_v1':raise ValueError('Wrong core result schema')
        if result['features_manifest']['sha256']!=feature_binding['sha256']:raise ValueError('Core feature manifest differs')
        if result.get('missing_phase0'):raise ValueError('Incomplete core analysis')
        core[result['graph']['sha256']]=binding(path)
    if {binding(path)['sha256'] for path in a.graph}!=set(core):
        raise ValueError('Each graph must pass unchanged-engine identity and model provenance gates first')
    for g in graphs:
        expected=g['input_bindings'].get('diagnostics_source')
        if expected is None or binding(__file__)['sha256']!=expected['sha256']:
            raise ValueError('Diagnostics source not frozen before effects')
        for b in g['input_bindings'].values():
            if binding(b['path'])['sha256']!=b['sha256']:raise ValueError('Changed graph input')
    # Join every descriptor to the image generation frozen in the graph, not
    # merely to a self-consistent descriptor/sidecar pair with the same UID.
    flat={}
    for g in graphs:
        for line in Path(g['input_bindings']['flat_manifest']['path']).read_text().splitlines():
            if not line.strip():continue
            r=json.loads(line);key=(r['capture_key'],r['variant'],r['phase'],int(r['view_index']))
            if key in flat and flat[key]!=r:raise ValueError('Conflicting bound image row')
            flat[key]=r
    ff=json.loads(a.features.read_text());fr=ff['rows']
    index={}
    for r in fr:
        key=(r['model'],r['capture_key'],r['variant'],r['phase'],int(r['view_index']))
        if key in index:raise ValueError('Duplicate feature row')
        f=flat.get(key[1:])
        if f is None or r['image_sha256']!=f['sha256'] or Path(r['image_path']).resolve()!=Path(f['path']).resolve():
            raise ValueError('Feature does not match graph-bound image')
        expected_uid=f"{r['capture_key']}|{r['variant']}|{r['phase']}|v{int(r['view_index'])}"
        if r['uid']!=expected_uid:raise ValueError('Feature UID mismatch')
        if r['model'] not in EXPECTED_DIMS or r['model_dim']!=EXPECTED_DIMS[r['model']]:raise ValueError('Native dimension mismatch')
        index[key]=r
    models=sorted({r['model'] for r in fr});cache={}
    def mean(model,key,var,phase):
        ck=(model,key,var,phase)
        if ck in cache:return cache[ck]
        rr=[index[(model,key,var,phase,i)] for i in range(4)]
        vv=[]
        for r in rr:
            if binding(r['feature_path'])['sha256']!=r['feature_sha256']:raise ValueError('Feature SHA')
            if binding(r['feature_sidecar_path'])['sha256']!=r['feature_sidecar_sha256']:raise ValueError('Sidecar SHA')
            sc=json.loads(Path(r['feature_sidecar_path']).read_text())
            if sc['uid']!=r['uid'] or sc['input_sha256']!=r['image_sha256'] or sc['version_key']!=r['version_key']:raise ValueError('Feature identity')
            v,_=_feature_vector(r['feature_path'],r['uid'],EXPECTED_DIMS[model]);vv.append(v)
        cache[ck]=np.mean(np.stack(vv),axis=0,dtype=np.float64)
        return cache[ck]
    out=[]
    for graph in graphs:
      qq=graph['selected_quartets']
      for model in models:
        groups=defaultdict(list)
        for q in qq:
            var=q['variant']
            phases=['phase0']+(['phase45','eight_view'] if q['phase45_clean'] else [])
            for phase in phases:
                def get(key):
                    if phase=='eight_view':return (mean(model,key,var,'phase0')+mean(model,key,var,'phase45'))/2
                    return mean(model,key,var,phase)
                va,vb,wa,wb=[get(k) for k in q['keys']]
                da,db=va-wa,vb-wb;m=metric(da,db)
                r={**m,'quartet_id':q['quartet_id'],'component':q['component'],
                   'stl_type':q['stl_type'],'campaign':q['provider']+':'+':'.join(q['datepair']),
                   'year_a':q['datepair'][0][:4],'year_b':q['datepair'][1][:4],
                   'regions_50km':sorted({f'{math.floor(e/50000)}:{math.floor(n/50000)}' for e,n in q['place_centers_EN']}),
                   'both_offsets_le3m':max(q['repeat_offsets_m'])<=3,'same_calendar_month':q['same_calendar_month'],
                   'same_place_cosdist':(_cosdist(va,vb)+_cosdist(wa,wb))/2,
                   'different_place_cosdist':(_cosdist(va,wa)+_cosdist(vb,wb))/2}
                groups[(q['provider'],q['scale'],var,phase)].append((q,r,da,db))
        for (provider,scale,var,phase),entries in sorted(groups.items()):
            rows=[e[1] for e in entries]
            result={'model':model,'label':graph['label'],'allocation':graph['allocation'],'provider':provider,
                    'scale':scale,'variant':var,'phase':phase,'repeat':summary(rows),'rows':rows,
                    'same_place_farther_count':sum(r['same_place_cosdist']>r['different_place_cosdist'] for r in rows),
                    'STL_types':sorted({r['stl_type'] for r in rows}),'campaign_proxies':sorted({r['campaign'] for r in rows})}
            loo={}
            for field in ['component','campaign','stl_type','year_a','year_b']:
                loo[field]=[{'excluded':value,**summary([r for r in rows if r[field]!=value])}
                            for value in sorted({r[field] for r in rows})]
            loo['regions_50km']=[{'excluded':value,**summary([r for r in rows if value not in r['regions_50km']])}
                               for value in sorted({v for r in rows for v in r['regions_50km']})]
            result['leave_group_out']=loo
            result['subsets']={field:{str(value):summary([r for r in rows if r[field]==value]) for value in [False,True]}
                               for field in ['both_offsets_le3m','same_calendar_month']}
            # Stable cyclic donor assignment; exact acquisition, category and
            # measurement support, different dependence component. No fallback.
            ordered=sorted(entries,key=lambda e:hashlib.sha256(('repeat-control-20261229'+e[0]['quartet_id']).encode()).hexdigest())
            controls=[];paired=[];donors=[]
            for i,(q,r,da,db) in enumerate(ordered):
                donor=None
                for step in range(1,len(ordered)):
                    z=ordered[(i+step)%len(ordered)]
                    if z[0]['stl_type']==q['stl_type'] and z[0]['datepair']==q['datepair'] and z[0]['component']!=q['component']:
                        donor=z;break
                if donor is None:continue
                control={**metric(da,donor[3]),'component':r['component'],'quartet_id':q['quartet_id'],'donor_id':donor[0]['quartet_id']}
                controls.append(control);paired.append(r);donors.append(donor[0]['quartet_id'])
            result['mismatched_place_control']={'control':summary(controls),'paired_same_queries':summary(paired),
                'rows':controls,'unmatched':len(rows)-len(controls),'donor_use_counts':dict(Counter(donors)),
                'exchangeable_null':False}
            phase_rows=[]
            if phase=='phase0':
                for q,r,_,_ in entries:
                    if not q['phase45_clean']:continue
                    for visit,idx in [('A',(0,2)),('B',(1,3))]:
                        k,l=[q['keys'][i] for i in idx]
                        x=mean(model,k,var,'phase0')-mean(model,l,var,'phase0')
                        y=mean(model,k,var,'phase45')-mean(model,l,var,'phase45')
                        phase_rows.append({**metric(x,y),'component':q['component'],'quartet_id':q['quartet_id'],'visit':visit})
                result['within_visit_phase_agreement']={'summary':summary(phase_rows),'rows':phase_rows,'mathematical_ceiling':False}
            out.append(result)
    dump(a.out,{'schema':'panorama_expansion_diagnostics_v1','source':binding(__file__),
                'graphs':[binding(x) for x in a.graph],'features':binding(a.features),
                'validated_core_results':list(core.values()),
                'results':out,'population_p_or_ci':None,'effect_based_selection_or_stopping':False})
    print(json.dumps({'result_cells':len(out),'output':str(a.out)}))


if __name__=='__main__':main()
