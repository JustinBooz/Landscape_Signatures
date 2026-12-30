"""Finite, support-conditional Step 9 relationship readout from saved public graphs."""
from __future__ import annotations

import hashlib
import json
import math
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import step9_crop_phase_relations as old

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
SUP = ROOT / 'step9_relationship_support_20261230'
REP = ROOT / 'step9_repeat_validation_20261230'
OUT = SUP / 'readout'
LIMIT_GRAPH = 527_049_677  # Operational forecast: entire saved graph population.
LIMIT_OUTPUT = 30_000_000  # Operational forecast, not a user-set cap.
DEGENERATE = {'sin_delta_azimuth', 'target_elevation_rad'}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path, bindings: dict) -> dict:
    size = path.stat().st_size
    raw = path.read_bytes()
    if len(raw) != size:
        raise ValueError(f'File size changed while reading: {path}')
    bindings[str(path)] = {'bytes': size, 'sha256': digest(raw)}
    return json.loads(raw)


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def four(x: float, y: float, z: float, w: float) -> dict:
    contrast = (x-z)*(y-w)
    same = ((x-y)**2+(z-w)**2)/2
    within = ((x-z)**2+(y-w)**2)/2
    cross = ((x-w)**2+(z-y)**2)/2
    if not math.isclose(contrast, cross-same, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError('Distance polarization identity failed')
    return {'repeat_contrast': contrast, 'same_place_distance': same,
            'within_visit_between_place_distance': within,
            'cross_visit_between_place_distance': cross}


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit('Readout checkpoint already exists; reuse it. Refusing to overwrite evidence.')
    start = time.monotonic()
    bindings = {}
    protocol = Path('/home/jubooz/landscape_signatures/v2/step9_relationship_support_protocol_20261230.md')
    binding = read_json(SUP/'protocol_binding.json', bindings)
    protocol_size = protocol.stat().st_size
    raw_protocol = protocol.read_bytes()
    if len(raw_protocol) != protocol_size or digest(raw_protocol) != binding['sha256']:
        raise ValueError('Frozen protocol binding differs')
    bindings[str(protocol)] = {'bytes': protocol_size, 'sha256': digest(raw_protocol)}
    inventory = read_json(SUP/'inventory.json', bindings)
    support = read_json(SUP/'support_summary.json', bindings)
    plan = read_json(REP/'analysis/plan.json', bindings)
    for obj, schema in ((inventory,'step9_relationship_support_inventory/1'),
                        (support,'step9_relationship_support_summary/1'),
                        (plan,'step9_repeat_analysis_plan/1')):
        if obj.get('schema') != schema: raise ValueError(f'Schema mismatch: {schema}')
    if len(inventory['units']) != 828 or len(plan['strata']) != 17:
        raise ValueError('Frozen population differs')
    if len(old.COLUMNS) != 15: raise ValueError('Column specification differs')

    units = {(u['capture_key'], u['phase_deg']):u for u in inventory['units']}
    if len(units) != 828 or set(u['phase_deg'] for u in inventory['units']) != {0,45}:
        raise ValueError('Unit key universe differs')
    complete = sorted(k for k in {u['capture_key'] for u in inventory['units']}
                      if units[k,0]['complete_four'] and units[k,45]['complete_four'])
    if len(complete) != support['population']['complete_eight_captures']:
        raise ValueError('Complete capture census differs')
    if len(complete) != 56: raise ValueError('Expected 56 complete captures')

    # Stat the entire exact selected graph set before opening any selected graph.
    graph_specs = []
    for key in complete:
        for phase in (0,45):
            unit = units[key,phase]
            if unit['width'] != 1024 or not unit['complete_four'] or unit['measured_faces'] != 4:
                raise ValueError('Complete unit metadata differs')
            for slot, face in enumerate(unit['faces']):
                path = Path(unit['unit_path']) / f'f{slot}' / 'graph.json'
                size = path.stat().st_size
                if face['slot'] != slot or face['status'] != 'measured' or size != face['graph_bytes']:
                    raise ValueError(f'Graph inventory differs: {path}')
                graph_specs.append((key,phase,slot,path,size))
    graph_bytes = sum(row[-1] for row in graph_specs)
    if len(graph_specs) != 448 or graph_bytes > LIMIT_GRAPH:
        raise ValueError('Selected graph read forecast exceeded or graph count differs')

    faces = {}; graph_bindings = {}
    for key,phase,slot,path,size in graph_specs:
        raw = path.read_bytes()
        if len(raw) != size: raise ValueError(f'Graph changed during read: {path}')
        public = json.loads(raw)
        if public.get('graph_status') != 'measured_public_graph' or not isinstance(public.get('graph'),dict):
            raise ValueError(f'Public graph schema differs: {path}')
        graph = public['graph']
        if graph.get('grid',{}).get('n') != 33 or not isinstance(graph.get('part_relations',{}).get('items'),list):
            raise ValueError(f'Graph grid/relation schema differs: {path}')
        result = old.face_readout(public, phase+90*slot)
        faces[key,phase,slot] = result
        graph_bindings[str(path)] = {'bytes':size,'sha256':digest(raw)}

    face_rows=[]; capture_rows=[]; captures={}; category_totals=defaultdict(Counter)
    for key in complete:
        phase_rows={}
        for phase in (0,45):
            one=[faces[key,phase,s] for s in range(4)]
            ring=old.ring_readout(one)
            if ring['status'] != 'complete_four_view_ring': raise ValueError('Complete producer ring differs')
            phase_rows[phase]=ring
            for slot,face in enumerate(one):
                for name,cats in face['categories'].items(): category_totals[name].update(cats)
                face_rows.append({'capture_key':key,'phase_deg':phase,'face_slot':slot,
                                  'status':face['status'],'columns':face['columns'],
                                  'directed_denominators':face['denominators'],
                                  'categories':face['categories']})
        cols={};support_cols={};phase_displacement={}
        for col in old.COLUMNS:
            one=[faces[key,p,s] for p in (0,45) for s in range(4)]
            observed=[f for f in one if f['columns'][col] is not None]
            eligible=len(observed)==8 and all(phase_rows[p]['columns'][col] is not None for p in (0,45))
            cols[col]=mean([f['columns'][col] for f in observed]) if eligible else None
            support_cols[col]={'observed_faces':len(observed),'required_faces':8,
                               'directed_observations':sum(f['denominators'][col] for f in observed),
                               'eligible':eligible}
            phase_displacement[col]=(phase_rows[0]['columns'][col]-phase_rows[45]['columns'][col])**2 if eligible else None
            if eligible and not math.isclose(cols[col],(phase_rows[0]['columns'][col]+phase_rows[45]['columns'][col])/2,rel_tol=1e-11,abs_tol=1e-11):
                raise ValueError('Equal eight-face identity failed')
        row={'capture_key':key,'columns':cols,'support':support_cols,
             'four_view_columns':{str(p):phase_rows[p]['columns'] for p in (0,45)},
             'phase_four_view_squared_displacement':phase_displacement}
        capture_rows.append(row);captures[key]=row

    pair_lookup={p['pair_id']:p for p in inventory['pair_records']}
    if len(pair_lookup)!=787: raise ValueError('Repeat-pair universe differs')
    inv_quartets={(q['stratum_id'],q['selection'],q['pair_a'],q['pair_b']):q for q in inventory['quartet_records']}
    quartet_rows=[];stratum_rows=[]
    support_counts=Counter()
    for stratum in plan['strata']:
        sid=stratum['stratum_id']
        for selection,plan_key in (('all_quartets','all_quartets'),('greedy_quartets','greedy_quartets')):
            selected=stratum[plan_key]
            eligible_by_col=defaultdict(list); count_rows=[]
            for q in selected:
                qa,qb=q['pair_a'],q['pair_b']
                iq=inv_quartets.get((sid,selection,qa,qb))
                if iq is None: raise ValueError('Frozen quartet join differs')
                a,b=pair_lookup[qa],pair_lookup[qb]
                if a['stratum_id']!=sid or b['stratum_id']!=sid: raise ValueError('Pair stratum differs')
                keys=(a['early_key'],a['late_key'],b['early_key'],b['late_key'])
                if len(set(keys))!=4: raise ValueError('Quartet capture overlap differs')
                counts=[sum(units[k,p]['measured_faces'] for p in (0,45)) for k in keys]
                count_metrics=four(*counts)
                all_complete=all(k in captures for k in keys)
                if all_complete != iq['complete_eight_all_four']:
                    raise ValueError('Inventory complete-eight quartet differs')
                support_counts[selection]+=int(all_complete)
                count_rows.append(count_metrics)
                quartet_rows.append({'stratum_id':sid,'selection':selection,'pair_a':qa,'pair_b':qb,
                                     'kind':'complete_face_count','values':dict(zip(('iA','iB','jA','jB'),counts)),
                                     'metrics':count_metrics,'unit':'count_squared'})
                if not all_complete: continue
                for col in old.COLUMNS:
                    vals=[captures[k]['columns'][col] for k in keys]
                    if any(v is None for v in vals): continue
                    metrics=four(*vals)
                    eligible_by_col[col].append((keys,(qa,qb),metrics))
                    quartet_rows.append({'stratum_id':sid,'selection':selection,'pair_a':qa,'pair_b':qb,
                                         'kind':'relationship','column':col,'metrics':metrics,
                                         'interpreted':col not in DEGENERATE})
            base={k:stratum[k] for k in ('stratum_id','area_id','arm','ordered_datepair','provider','stl_type','width')}
            count_summary={'quartets':len(count_rows),
                           'means':{m:mean([r[m] for r in count_rows]) for m in ('repeat_contrast','same_place_distance','within_visit_between_place_distance','cross_visit_between_place_distance')},
                           'unit':'count_squared'}
            col_summary={}
            for col in old.COLUMNS:
                entries=eligible_by_col[col]
                keys=set(k for row in entries for k in row[0])
                pairs=set(pair for row in entries for pair in row[1])
                metrics=[row[2] for row in entries]
                col_summary[col]={'quartets':len(entries),'distinct_captures':len(keys),
                                  'distinct_repeat_pairs':len(pairs),
                                  'means':{m:mean([r[m] for r in metrics]) for m in ('repeat_contrast','same_place_distance','within_visit_between_place_distance','cross_visit_between_place_distance')},
                                  'phase_four_view_squared_displacement_equal_unique_capture_mean':mean([captures[k]['phase_four_view_squared_displacement'][col] for k in keys]) if keys else None,
                                  'interpreted':col not in DEGENERATE}
            stratum_rows.append({**base,'selection':selection,'planned_quartets':len(selected),
                                 'complete_face_count_diagnostic':count_summary,'columns':col_summary,
                                 'status':'descriptive' if any(c['quartets'] for c in col_summary.values()) else 'unrun_no_column_complete_quartet'})
    if support_counts != Counter({'all_quartets':9,'greedy_quartets':5}):
        raise ValueError(f'Exact complete-eight quartet census differs: {support_counts}')
    if len(stratum_rows)!=34: raise ValueError('Stratum-selection universe differs')

    source_paths=(Path(__file__),Path(old.__file__))
    for source_path in source_paths:
        source_size=source_path.stat().st_size
        source_raw=source_path.read_bytes()
        if len(source_raw)!=source_size: raise ValueError(f'Source changed while reading: {source_path}')
        bindings[str(source_path)]={'bytes':source_size,'sha256':digest(source_raw)}
    metadata={'schema':'step9_relationship_readout_metadata/1','protocol_binding':binding,
              'source_bindings':bindings,'graph_bindings':graph_bindings,
              'producer_face_arithmetic':'step9_crop_phase_relations.face_readout unchanged',
              'columns':list(old.COLUMNS),'degenerate_noninterpreted':sorted(DEGENERATE),
              'selected_graph_files':len(graph_specs),'selected_graph_bytes':graph_bytes,
              'selected_complete_captures':len(complete),
              'exact_support_quartets':dict(support_counts),
              'category_totals_directed':{k:dict(v) for k,v in category_totals.items()},
              'elapsed_seconds':time.monotonic()-start,
              'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'retry_history':[],
              'limits':'operational forecasts only; no user-set monetary limit',
              'interpretation':'Within-face, support-conditional descriptive contrasts; four-view phase sensitivity; no significance or national estimate.'}
    outputs={'metadata.json':metadata,
             'faces.json':{'schema':'step9_relationship_readout_faces/1','rows':face_rows},
             'captures.json':{'schema':'step9_relationship_readout_captures/1','rows':capture_rows},
             'quartets.json':{'schema':'step9_relationship_readout_quartets/1','rows':quartet_rows},
             'strata.json':{'schema':'step9_relationship_readout_strata/1','rows':stratum_rows}}
    payloads={name:(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n').encode() for name,obj in outputs.items()}
    total=sum(map(len,payloads.values()))
    if total>LIMIT_OUTPUT: raise ValueError(f'Output forecast exceeded: {total}')
    OUT.mkdir(parents=True,exist_ok=True)
    for name,payload in payloads.items():
        tmp=OUT/(name+'.tmp');tmp.write_bytes(payload);tmp.replace(OUT/name)
    print(json.dumps({'status':'complete','output':str(OUT),'graph_bytes':graph_bytes,
                      'output_bytes':total,'elapsed_seconds':time.monotonic()-start,
                      'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      'support_quartets':dict(support_counts)}))


if __name__ == '__main__': main()
