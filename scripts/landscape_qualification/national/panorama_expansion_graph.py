#!/usr/bin/env python3
"""Bind qualified expansion quartets to the unchanged repeat numerical engine.

No features are read. Visual dispositions and canonical pixel QC are mandatory.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from panorama_repeat_analysis import binding, dump


def build(selections, flat_path, qc_paths, visual_path, output):
    rows=[q for p in selections for q in json.loads(Path(p).read_text())['quartets']]
    ids=[k for q in rows for k in q['keys']]
    if len(ids)!=len(set(ids)):raise ValueError('Across-batch capture reuse')
    flat=[json.loads(x) for x in Path(flat_path).read_text().splitlines() if x.strip()]
    index=defaultdict(list)
    for r in flat:index[(r['capture_key'],r['variant'],r['phase'])].append(r)
    qc={}
    for p in qc_paths:
        for r in json.loads(Path(p).read_text())['rows']:
            key=(r['capture_key'],r['variant'],r['phase'])
            if key in qc:raise ValueError('Duplicate canonical pixel QC')
            qc[key]=r
    visual=json.loads(Path(visual_path).read_text())
    labels={r['capture_key']:r for r in visual['captures']}
    if not set(ids)<=set(labels):raise ValueError('Incomplete visual eligibility audit')
    if any(labels[k]['disposition'] not in ('exterior','tunnel','ambiguous','technical_failure') for k in ids):
        raise ValueError('Unknown visual disposition')
    # Contrast components link any shared 5km cell or exposed sequence ID.
    parent={q['quartet_id']:q['quartet_id'] for q in rows}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    seen={}
    for q in rows:
        tokens=[('cell',tuple(c)) for c in q['cells_5km']]
        tokens += [('sequence',q.get('provider'),str(s)) for s in q.get('acquisition_sequences',[]) if s]
        for token in tokens:
            if token in seen:union(q['quartet_id'],seen[token])
            else:seen[token]=q['quartet_id']
    binds={f'selection_{i}':binding(p) for i,p in enumerate(selections)}
    binds.update({f'pixel_qc_{i}':binding(p) for i,p in enumerate(qc_paths)})
    binds.update(flat_manifest=binding(flat_path),visual_audit=binding(visual_path),preparer=binding(__file__))
    binds['diagnostics_source']=binding(Path(__file__).with_name('panorama_expansion_diagnostics.py'))
    source=Path(__file__).with_name('panorama_repeat_analysis.py')
    cohorts=defaultdict(list)
    for q in rows:cohorts[(q['label'],q['allocation'])].append(q)
    outputs=[]
    for (label,allocation),qq in sorted(cohorts.items()):
        roster=[];groups={};excluded=[];selected=[]
        for q in qq:
            if any(labels[k]['disposition']!='exterior' for k in q['keys']):
                excluded.append({'quartet_id':q['quartet_id'],'reason':'visual_eligibility','labels':{k:labels[k]['disposition'] for k in q['keys']}});continue
            variants=[{v for k,v,ph in index if k==key and ph=='phase0'} for key in q['keys']]
            common=set.intersection(*variants)
            if len(common)!=1:raise ValueError('Missing or ambiguous common matched variant')
            variant=common.pop()
            for k in q['keys']:
                vv=index[(k,variant,'phase0')]
                if sorted(r['view_index'] for r in vv)!=[0,1,2,3]:raise ValueError('Incomplete four-view input')
                if (k,variant,'phase0') not in qc:raise ValueError('Missing canonical QC')
            if any(qc[(k,variant,'phase0')]['any_magenta_glitch'] for k in q['keys']):
                excluded.append({'quartet_id':q['quartet_id'],'reason':'magenta_corruption'});continue
            ph45=all(sorted(r['view_index'] for r in index.get((k,variant,'phase45'),[]))==[0,1,2,3]
                     and (k,variant,'phase45') in qc and not qc[(k,variant,'phase45')]['any_magenta_glitch'] for k in q['keys'])
            provider=q['provider'];arm=provider+('_same_month' if q['same_calendar_month'] else '_other_month')
            st=[q['stl_type'],*q['datepair'],provider,variant]
            gkey=(arm,tuple(st),q['scale'])
            graph=groups.setdefault(gkey,{'arm':arm,'variant':variant,'stratum':st,'scale':q['scale'],'selected_edges':[],'eligible_places':0})
            places=[]
            for i in range(2):
                pid=q['quartet_id']+':'+str(i);places.append(pid)
                roster.append({'id':pid,'a':q['keys'][i*2],'b':q['keys'][i*2+1],'variant':variant,
                    'dependency_component':find(q['quartet_id']),'phase45_clean':ph45,
                    'phase45_available':ph45,'eligible':True,'stl_type':q['stl_type'],
                    'midpoint_EN':q['place_centers_EN'][i],'repeat_offset_m':q['repeat_offsets_m'][i],
                    'month_a':q['datepair'][0],'month_b':q['datepair'][1],
                    'acquisition_sequence_pair':q.get('acquisition_sequences')})
            graph['selected_edges'].append({'place_a':places[0],'place_b':places[1],'distance_m':q['distance_m'],'quartet_id':q['quartet_id']})
            graph['eligible_places']+=2
            selected.append({**q,'component':find(q['quartet_id']),'variant':variant,'phase45_clean':ph45})
        for g in groups.values():g['selected_edge_count']=len(g['selected_edges'])
        doc={'schema':'panorama_repeat_metadata_graph_v1','source_sha256':binding(source)['sha256'],'input_bindings':binds,
             'label':label,'allocation':allocation,'roster':roster,'graphs':list(groups.values()),
             'selected_quartets':selected,'excluded_quartets':excluded,'new_effects_read':False}
        p=Path(output)/f'{label}__{allocation}.json';dump(p,doc)
        outputs.append({'path':str(p),'sha256':binding(p)['sha256'],'selected':len(selected),'excluded':len(excluded)})
    dump(Path(output)/'receipt.json',{'graphs':outputs,'source':binding(__file__),'new_effects_read':False})
    return outputs


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selection',action='append',required=True)
    p.add_argument('--flat',required=True);p.add_argument('--qc',action='append',required=True)
    p.add_argument('--visual',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(json.dumps(build(a.selection,a.flat,a.qc,a.visual,a.out)))
