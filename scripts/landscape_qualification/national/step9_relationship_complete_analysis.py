#!/usr/bin/env python3
"""CPU-only readout of the finite Step 9 completed relationship population.

Each stage is explicit, requires its completed producer receipt, and writes a
separate immutable analysis checkpoint. No graph or producer source is changed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import resource
import time
from pathlib import Path

import step9_crop_phase_relations as OLD
import step9_relationship_complete as ENGINE

ROOT = ENGINE.ROOT
EVIDENCE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
REPEAT_PLAN = EVIDENCE/'step9_repeat_validation_20261230/analysis/plan.json'
STRICT = EVIDENCE/'step9_relationship_support_20261230/readout'
DEV_PROTOCOL = EVIDENCE/'step9_crop_phase_20261230/protocol.json'
DEV_MANIFEST = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229/whole_panorama_fallback/family_heading_panel/closeout_attempt/input_manifest.json')
PROTOCOL = ENGINE.PROTOCOL
MAX_METADATA = 35 * 1024**2
MAX_GRAPH = 2 * 1024**3   # forecast safeguard for one selected stage
MAX_OUTPUT = 100 * 1024**2
COLUMNS = OLD.COLUMNS
METRICS = ('repeat_contrast','same_place_distance','within_visit_between_place_distance',
           'cross_visit_between_place_distance')
DEGENERATE = {'sin_delta_azimuth':'algebraically_zero',
              'target_elevation_rad':'duplicate_source_elevation'}


def sha(path: Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def read(path: Path, bindings: dict, *, max_bytes: int):
    size=path.stat().st_size
    if size>max_bytes:raise ValueError(f'named source above read forecast: {path} ({size})')
    raw=path.read_bytes()
    if len(raw)!=size:raise ValueError(f'named source size changed: {path}')
    bindings[str(path.resolve())]={'bytes':size,'sha256':hashlib.sha256(raw).hexdigest()}
    return json.loads(raw)


def save(path: Path, obj):
    payload=(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if len(payload)>MAX_OUTPUT:raise ValueError('single output exceeds 100 MiB forecast')
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=payload:raise RuntimeError(f'existing analysis checkpoint differs: {path}')
        return
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_bytes(payload);temp.replace(path)


def mean(xs):
    return sum(xs)/len(xs) if xs else None


def four(x,y,z,w):
    """iA,iB,jA,jB, preserving the old polarization convention."""
    contrast=(x-z)*(y-w)
    same=((x-y)**2+(z-w)**2)/2
    within=((x-z)**2+(y-w)**2)/2
    cross=((x-w)**2+(z-y)**2)/2
    if not math.isclose(contrast,cross-same,rel_tol=1e-10,abs_tol=1e-10):
        raise ValueError('polarization identity failed')
    return {'repeat_contrast':contrast,'same_place_distance':same,
            'within_visit_between_place_distance':within,
            'cross_visit_between_place_distance':cross,
            'polarization_residual':contrast-(cross-same)}


def stage_inputs(stage):
    plan=ENGINE.bound_plan()
    plan_sha=sha(ROOT/'plan.json')
    run_path=ROOT/'measurement'/f'{stage}_run_receipt.json'
    if not run_path.is_file():raise RuntimeError(f'{stage} measurement stage incomplete')
    bindings={}
    run=read(run_path,bindings,max_bytes=100_000)
    if run.get('status')!='complete' or run.get('stage')!=stage or run.get('plan_sha256')!=plan_sha:
        raise ValueError('producer stage receipt differs from frozen plan')
    selected=[u for u in plan['units'] if u['dataset']==stage]
    if len(selected)!=(384 if stage=='development' else 828):raise ValueError('stage population differs')
    named=(Path(__file__),Path(OLD.__file__),Path(ENGINE.__file__),PROTOCOL,ROOT/'plan.json')
    for path in named:
        size=path.stat().st_size
        if size>MAX_METADATA:raise ValueError(f'named source unexpectedly large: {path}')
        bindings[str(path.resolve())]={'bytes':size,'sha256':sha(path)}
    # Every exact graph path is preflighted before any graph content is opened.
    specs=[]; pending_receipts={}
    for u in selected:
        if u['pending_slots']:
            receipt_path=ENGINE.output_dir(u)/'receipt.json'
            if not receipt_path.is_file():raise RuntimeError(f'missing completed unit: {u["unit_id"]}')
            receipt=read(receipt_path,bindings,max_bytes=100_000)
            if (receipt.get('status')!='complete' or receipt.get('plan_sha256')!=plan_sha
                    or receipt.get('unit_id')!=u['unit_id']
                    or sorted(f['slot'] for f in receipt['new_faces'])!=u['pending_slots']):
                raise ValueError(f'new unit receipt differs: {u["unit_id"]}')
            pending_receipts[u['unit_id']]=receipt
        for slot,face in enumerate(u['faces']):
            if face['status']=='measured':
                graph=Path(face['old_graph']['path'])
                expected_size=face['old_graph']['bytes']
                expected_sha=None
                provenance='archived_strict'
            elif face['eligible']:
                graph=ENGINE.output_dir(u)/f'f{slot}'/'graph.json'
                entry=next(f for f in pending_receipts[u['unit_id']]['new_faces'] if f['slot']==slot)
                expected_size=None
                expected_sha=entry['sha256']['graph.json']
                provenance='new_E_supported'
            else:
                raise ValueError(f'noneligible excluded face violates expected completion: {u["unit_id"]}')
            if not graph.is_file():raise ValueError(f'graph missing: {graph}')
            size=graph.stat().st_size
            if size>2*1024**2 or expected_size is not None and size!=expected_size:
                raise ValueError(f'graph size invalid: {graph}')
            specs.append((u,slot,graph,size,expected_sha,provenance))
    total=sum(row[3] for row in specs)
    if len(specs)!=4*len(selected) or total>MAX_GRAPH:
        raise ValueError(f'graph count/read forecast exceeded: {len(specs)}, {total}')
    return plan,plan_sha,selected,specs,bindings,total


def face_rows(specs, bindings):
    rows=[]; graph_bindings={}; category_totals=defaultdict(Counter)
    for u,slot,path,size,expected_sha,provenance in specs:
        raw=path.read_bytes()
        if len(raw)!=size:raise ValueError(f'graph changed while reading: {path}')
        digest=hashlib.sha256(raw).hexdigest()
        if expected_sha is not None and digest!=expected_sha:
            raise ValueError(f'new graph hash differs from completion receipt: {path}')
        public=json.loads(raw)
        if public.get('graph_status')!='measured_public_graph' or public.get('observation_id') is None:
            raise ValueError(f'graph schema/status invalid: {path}')
        face=u['faces'][slot]['input_face']
        expected_id=f"crop_phase:{u['capture_key']}:yaw{face['yaw_deg']:05.1f}:w{u['width']}"
        if public['observation_id']!=expected_id or public['pixel_sha256']!=face['rgb_sha256']:
            raise ValueError(f'graph pixel identity differs: {path}')
        result=OLD.face_readout(public,u['phase_deg']+90*slot)
        if result['status']!='measured_public_graph':raise ValueError('face graph unavailable')
        for name,cats in result['categories'].items():category_totals[name].update(cats)
        graph_bindings[str(path.resolve())]={'bytes':size,'sha256':digest}
        rows.append({'dataset':u['dataset'],'unit_id':u['unit_id'],
                     'capture_key':u['capture_key'],'quartet':u['qi'],
                     'width':u['width'],'phase_deg':u['phase_deg'],'slot':slot,
                     'provenance':provenance,'graph_path':str(path.resolve()),
                     'columns':result['columns'],'denominators':result['denominators'],
                     'categories':result['categories']})
    return rows,graph_bindings,{k:dict(v) for k,v in category_totals.items()}


def capture_rows(units,faces):
    by_unit=defaultdict(dict)
    for f in faces:by_unit[f['unit_id']][f['slot']]=f
    four_rows={}
    for u in units:
        ff=by_unit[u['unit_id']]
        if set(ff)!=set(range(4)):raise ValueError('missing a graph face')
        cols={};support={}
        for c in COLUMNS:
            valid=[ff[i] for i in range(4) if ff[i]['columns'][c] is not None]
            cols[c]=mean([f['columns'][c] for f in valid]) if len(valid)==4 else None
            support[c]={'observed_faces':len(valid),'required_faces':4,
                        'directed_observations':sum(f['denominators'][c] for f in valid)}
        four_rows[u['unit_id']]={'unit_id':u['unit_id'],'capture_key':u['capture_key'],
                                'quartet':u['qi'],'width':u['width'],'phase_deg':u['phase_deg'],
                                'columns':cols,'support':support}
    grouped=defaultdict(dict)
    for u in units:grouped[u['capture_key'],u['width']][u['phase_deg']]=four_rows[u['unit_id']]
    expected_phases=(0,22.5,45,67.5) if units[0]['dataset']=='development' else (0,45)
    eight_rows={}
    for key,phases in grouped.items():
        if set(phases)!=set(expected_phases):raise ValueError(f'capture phase set differs: {key}')
        layouts={'A':(0,45),'B':(22.5,67.5)} if len(expected_phases)==4 else {'repeat':(0,45)}
        for label,(pa,pb) in layouts.items():
            a,b=phases[pa],phases[pb]
            cols={};support={}
            for c in COLUMNS:
                face_list=[f for u in units if u['capture_key']==key[0] and u['width']==key[1]
                           and u['phase_deg'] in (pa,pb) for f in by_unit[u['unit_id']].values()]
                valid=[f for f in face_list if f['columns'][c] is not None]
                okay=(len(valid)==8 and a['columns'][c] is not None and b['columns'][c] is not None)
                cols[c]=mean([f['columns'][c] for f in valid]) if okay else None
                support[c]={'observed_faces':len(valid),'required_faces':8,
                            'directed_observations':sum(f['denominators'][c] for f in valid),
                            'eligible':okay}
                if okay and not math.isclose(cols[c],(a['columns'][c]+b['columns'][c])/2,
                                             rel_tol=1e-11,abs_tol=1e-11):
                    raise ValueError('equal eight-face/four-face identity failed')
            eight_rows[key[0],key[1],label]={'capture_key':key[0],'width':key[1],
                'layout':label,'phases':[pa,pb],'columns':cols,'support':support}
    return list(four_rows.values()),list(eight_rows.values()),eight_rows


def development(units,eight,bindings):
    protocol=read(DEV_PROTOCOL,bindings,max_bytes=500_000)
    manifest_path=Path(protocol['source_manifest']['path'])
    if manifest_path!=DEV_MANIFEST or sha(manifest_path)!=protocol['source_manifest']['sha256']:
        raise ValueError('development source manifest binding differs')
    manifest=read(manifest_path,bindings,max_bytes=500_000)
    quartets=manifest['first_12_quartets_lexical']
    if len(quartets)!=12 or protocol['quartet_role_order']!=['iA','iB','jA','jB']:
        raise ValueError('development quartet role universe differs')
    prepare_source=manifest['source_manifest']
    prepare_path=Path(prepare_source['path'])
    if prepare_path.stat().st_size!=prepare_source['bytes'] or sha(prepare_path)!=prepare_source['sha256']:
        raise ValueError('development preparation manifest binding differs')
    prepared=read(prepare_path,bindings,max_bytes=2*1024**2)
    selected={}
    for entry in prepared['source_inputs']:
        path=Path(entry['path'])
        if path.name not in ('google_batch1_selection.json','google_batch2_selection.json'):
            continue
        if path.stat().st_size!=entry['bytes'] or sha(path)!=entry['sha256']:
            raise ValueError('development selection source binding differs')
        selected.update({q['quartet_id']:q for q in read(path,bindings,max_bytes=500_000)['quartets']})
    if any(q['quartet_id'] not in selected or selected[q['quartet_id']]['keys']!=q['keys']
           for q in quartets):
        raise ValueError('original quartet selection/roles differ')
    rows=[]
    for qi,q in enumerate(quartets):
        keys=q['keys']
        original=selected[q['quartet_id']]
        for w in (512,1024):
            cols={}
            for c in COLUMNS:
                values=[[eight[key,w,layout]['columns'][c] for layout in ('A','B')] for key in keys]
                shifts=[(v[0]-v[1])**2 if None not in v else None for v in values]
                refs=[]
                for layout_idx in (0,1):
                    for ia,ja in ((0,2),(1,3)):
                        x,y=values[ia][layout_idx],values[ja][layout_idx]
                        refs.append((x-y)**2 if x is not None and y is not None else None)
                n=mean(shifts) if all(v is not None for v in shifts) else None
                d=mean(refs) if all(v is not None for v in refs) else None
                ratio=n/d if n is not None and d is not None and d>0 else None
                cols[c]={'phase_shift_supported':sum(v is not None for v in shifts),
                         'phase_shift_required':4,'same_layout_reference_supported':sum(v is not None for v in refs),
                         'reference_required':4,'phase_shift_mean_squared':n,
                         'same_layout_between_place_mean_squared':d,'ratio':ratio,
                         'interpretation':DEGENERATE.get(c,'descriptive')}
            rows.append({'quartet_index':qi,'quartet_id':q['quartet_id'],'width':w,
                         'role_order':['iA','iB','jA','jB'],'capture_keys':keys,
                         'allocation':q.get('allocation'),'label':q.get('label'),
                         'actual_separation_m':original['distance_m'],
                         'separation_scale':original['scale'],
                         'repeat_offsets_m':original['repeat_offsets_m'],
                         'separation_source':'bound original Google batch selection',
                         'columns':cols})
    aggregates=[]
    for w in (512,1024):
        group=[r for r in rows if r['width']==w]
        for c in COLUMNS:
            eligible=[r['columns'][c] for r in group if r['columns'][c]['ratio'] is not None]
            n=mean([v['phase_shift_mean_squared'] for v in eligible])
            d=mean([v['same_layout_between_place_mean_squared'] for v in eligible])
            ratios=[v['ratio'] for v in eligible]
            classification=('unavailable' if not ratios else
                            'consistently_below_1' if all(x<1 for x in ratios) else
                            'consistently_at_or_above_1' if all(x>=1 for x in ratios) else
                            'mixed_across_quartets')
            aggregates.append({'width':w,'column':c,'quartets_total':12,
                               'quartets_complete_positive_reference':len(eligible),
                               'phase_shift_equal_quartet_mean_squared':n,
                               'same_layout_reference_equal_quartet_mean_squared':d,
                               'ratio_of_equal_quartet_means':n/d if n is not None and d is not None and d>0 else None,
                               'classification':classification,
                               'support_status':'complete' if len(eligible)==12 else 'partial_or_unavailable',
                               'interpretation':DEGENERATE.get(c,'descriptive')})
    return {'schema':'step9_relationship_completion_development/1','per_quartet':rows,
            'aggregate':aggregates,'layouts':{'A':[0,45],'B':[22.5,67.5]},
            'reference':'same-visit between-place squared distances within A and within B'}


def repeat(units,eight,bindings):
    plan=read(REPEAT_PLAN,bindings,max_bytes=25*1024**2)
    if plan.get('schema')!='step9_repeat_analysis_plan/1' or len(plan['strata'])!=17:
        raise ValueError('repeat stratum plan differs')
    strict_capture_doc=read(STRICT/'captures.json',bindings,max_bytes=1*1024**2)
    strict_quartet_doc=read(STRICT/'quartets.json',bindings,max_bytes=8*1024**2)
    strict_keys={r['capture_key'] for r in strict_capture_doc['rows']}
    if len(strict_keys)!=56:raise ValueError('old strict-56 population differs')
    strict_capture={r['capture_key']:r for r in strict_capture_doc['rows']}
    for key in strict_keys:
        old=strict_capture[key]['columns']
        new=eight[key,1024,'repeat']['columns']
        for c in COLUMNS:
            if old[c] is None or new[c] is None:
                if old[c]!=new[c]:raise ValueError(f'strict-56 support changed: {key}/{c}')
            elif not math.isclose(old[c],new[c],rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError(f'strict-56 scalar changed: {key}/{c}')
    old_relation={(r['stratum_id'],r['selection'],r['pair_a'],r['pair_b'],r['column']):r
                  for r in strict_quartet_doc['rows'] if r['kind']=='relationship'}
    rows=[];strata=[];strict_subset=[]
    for s in plan['strata']:
        sid=s['stratum_id'];pairs={p['pair_id']:p for p in s['repeat_pairs']}
        for selection in ('all_quartets','greedy_quartets'):
            candidates=s[selection]
            col_metrics=defaultdict(list);subset_metrics=defaultdict(list)
            for q in candidates:
                pa,pb=pairs[q['pair_a']],pairs[q['pair_b']]
                keys=[pa['early_key'],pa['late_key'],pb['early_key'],pb['late_key']]
                if len(set(keys))!=4:raise ValueError('quartet capture identity overlap')
                cols={}
                strict_all=all(k in strict_keys for k in keys)
                for c in COLUMNS:
                    vals=[eight[k,1024,'repeat']['columns'][c] for k in keys]
                    if any(v is None for v in vals):
                        cols[c]={'status':'incomplete_column','complete_captures':sum(v is not None for v in vals),
                                 'metrics':{m:None for m in METRICS},'polarization_residual':None}
                        continue
                    metrics=four(*vals)
                    cols[c]={'status':'complete','complete_captures':4,
                             'metrics':{m:metrics[m] for m in METRICS},
                             'polarization_residual':metrics['polarization_residual']}
                    col_metrics[c].append((keys,q,metrics))
                    if strict_all:
                        old=old_relation.get((sid,selection,q['pair_a'],q['pair_b'],c))
                        if old is None:raise ValueError('old strict quartet row missing')
                        for m in METRICS:
                            if not math.isclose(old['metrics'][m],metrics[m],rel_tol=1e-12,abs_tol=1e-12):
                                raise ValueError(f'old strict quartet metric differs: {sid}/{c}/{m}')
                        subset_metrics[c].append((keys,q,metrics))
                rows.append({'stratum_id':sid,'selection':selection,'pair_a':q['pair_a'],
                             'pair_b':q['pair_b'],'capture_keys_iA_iB_jA_jB':keys,
                             'midpoint_distance_m':q['midpoint_distance_m'],
                             'offset_strata':q.get('offset_strata'),
                             'strict56_all_four_captures':strict_all,'columns':cols})
            base={k:s[k] for k in ('stratum_id','area_id','arm','ordered_datepair','provider','stl_type','width')}
            summaries={};strict_summaries={}
            for c in COLUMNS:
                entries=col_metrics[c];subset=subset_metrics[c]
                def summarize(items):
                    keys={k for tup,_,_ in items for k in tup}
                    pair_ids={p for _,q,_ in items for p in (q['pair_a'],q['pair_b'])}
                    return {'quartets':len(items),'distinct_captures':len(keys),
                            'distinct_repeat_pairs':len(pair_ids),
                            'means':{m:mean([r[m] for _,_,r in items]) for m in METRICS},
                            'interpretation':DEGENERATE.get(c,'descriptive')}
                summaries[c]=summarize(entries)
                strict_summaries[c]=summarize(subset)
            strata.append({**base,'selection':selection,'planned_quartets':len(candidates),
                           'columns':summaries})
            strict_subset.append({**base,'selection':selection,'columns':strict_summaries})
    old_expected={('all_quartets',c):9 for c in COLUMNS}
    old_expected.update({('greedy_quartets',c):5 for c in COLUMNS})
    for selection in ('all_quartets','greedy_quartets'):
        for c in COLUMNS:
            count=sum(r['columns'][c]['quartets'] for r in strict_subset if r['selection']==selection)
            if count!=old_expected[selection,c]:
                raise ValueError(f'strict-56 quartet count differs: {selection}/{c}: {count}')
    # Equal stratum weight inside a date/area, then equal date weight within
    # each area, then equal area weight. Keep arms and selections separate.
    date_groups=defaultdict(list)
    for s in strata:
        date_groups[s['arm'],s['selection'],s['area_id'],s['ordered_datepair']].append(s)
    date_rows=[]
    for (arm,selection,area,date),group in sorted(date_groups.items()):
        cols={}
        for c in COLUMNS:
            vals=[s['columns'][c] for s in group if s['columns'][c]['quartets']]
            cols[c]={'strata_total':len(group),'strata_supported':len(vals),
                     'means':{m:mean([v['means'][m] for v in vals]) for m in METRICS}}
        date_rows.append({'arm':arm,'selection':selection,'area_id':area,
                          'ordered_datepair':date,'columns':cols})
    area_groups=defaultdict(list)
    for row in date_rows:area_groups[row['arm'],row['selection'],row['area_id']].append(row)
    area_rows=[]
    for (arm,selection,area),group in sorted(area_groups.items()):
        cols={}
        for c in COLUMNS:
            vals=[r['columns'][c] for r in group if r['columns'][c]['strata_supported']]
            cols[c]={'datepairs_total':len(group),'datepairs_supported':len(vals),
                     'means':{m:mean([v['means'][m] for v in vals]) for m in METRICS}}
        area_rows.append({'arm':arm,'selection':selection,'area_id':area,'columns':cols})
    grand=[]
    for arm in ('primary_season_matched','other_month'):
        for selection in ('all_quartets','greedy_quartets'):
            group=[r for r in area_rows if r['arm']==arm and r['selection']==selection]
            cols={}
            for c in COLUMNS:
                vals=[r['columns'][c] for r in group if r['columns'][c]['datepairs_supported']]
                cols[c]={'areas_total':len(group),'areas_supported':len(vals),
                         'means':{m:mean([v['means'][m] for v in vals]) for m in METRICS},
                         'interpretation':DEGENERATE.get(c,'descriptive')}
            grand.append({'arm':arm,'selection':selection,'columns':cols})
    return {'schema':'step9_relationship_completion_repeat/1','quartets':rows,
            'strata':strata,'strict56_population_selection_sensitivity':strict_subset,
            'equal_date_within_area':date_rows,'equal_area':area_rows,
            'equal_area_grand':grand,'strict56_capture_count':56,
            'old_strict_readout_paths':[str((STRICT/'captures.json').resolve()),
                                        str((STRICT/'quartets.json').resolve())]}


def main(stage):
    start=time.monotonic()
    target=ROOT/'analysis'/stage
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f'{stage} analysis checkpoint exists; refusing to overwrite')
    plan,plan_sha,units,specs,bindings,graph_bytes=stage_inputs(stage)
    faces,graph_bindings,cats=face_rows(specs,bindings)
    four_rows,eight_rows,eight=capture_rows(units,faces)
    if stage=='development':
        result=development(units,eight,bindings)
    else:
        result=repeat(units,eight,bindings)
    status_counts=Counter(f['provenance'] for f in faces)
    support={'schema':'step9_relationship_completion_support/1','dataset':stage,
             'units':len(units),'faces':len(faces),'captured_panorama_widths':len({(u['capture_key'],u['width']) for u in units}),
             'face_provenance':dict(status_counts),'complete_eight_by_column':
             {c:sum(r['columns'][c] is not None for r in eight_rows) for c in COLUMNS},
             'E_counts':dict(Counter(f['E_count'] for u in units for f in u['faces'])),
             'U_counts':dict(Counter(f['U_count'] for u in units for f in u['faces'])),
             'native_support_counts':dict(Counter(f['native_support_count'] for u in units for f in u['faces'])),
             'category_totals_directed':cats}
    metadata={'schema':'step9_relationship_completion_analysis_metadata/1','stage':stage,
              'plan_sha256':plan_sha,'protocol_sha256':sha(PROTOCOL),
              'source_bindings':bindings,'graph_bindings':graph_bindings,
              'graph_files':len(specs),'graph_bytes':graph_bytes,
              'columns':list(COLUMNS),'degenerate_noninterpreted':DEGENERATE,
              'elapsed_seconds':time.monotonic()-start,
              'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'output_limit_bytes':MAX_OUTPUT,
              'interpretation':'Descriptive within-face E-supported contextual relationships; no national estimate or independent N.'}
    summary={'schema':'step9_relationship_completion_analysis_summary/1','stage':stage,
             'plan_sha256':plan_sha,'support':support,
             'results':result['aggregate'] if stage=='development' else result['equal_area_grand'],
             'strict56_population_selection_sensitivity':
                 None if stage=='development' else result['strict56_population_selection_sensitivity']}
    outputs={'metadata.json':metadata,'faces.json':{'rows':faces},
             'four_view.json':{'rows':four_rows},'eight_view.json':{'rows':eight_rows},
             'support.json':support,'result.json':result,'summary.json':summary}
    payloads={name:(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
              for name,obj in outputs.items()}
    if sum(map(len,payloads.values()))>MAX_OUTPUT:
        raise ValueError('stage output forecast exceeded')
    target.mkdir(parents=True,exist_ok=True)
    for name,payload in payloads.items():
        path=target/name
        if path.exists():raise RuntimeError(f'analysis artifact already exists: {path}')
        tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_bytes(payload);tmp.replace(path)
    print(json.dumps({'status':'complete','stage':stage,'output':str(target),
                      'graph_bytes':graph_bytes,'output_bytes':sum(map(len,payloads.values())),
                      'elapsed_seconds':time.monotonic()-start}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=('development','repeat'))
    args=parser.parse_args()
    main(args.stage)
