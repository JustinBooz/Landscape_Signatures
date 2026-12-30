#!/usr/bin/env python3
"""Independent support and scalar replay for the fixed Step 9 relationship task."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import resource
import time
import traceback
import zipfile
import difflib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
ROOT = BASE / 'step9_relationship_support_20261230'
OLD = BASE / 'step9_repeat_validation_20261230'
OUT = ROOT / 'independent' / 'check.json'
SOURCE = Path('/home/jubooz/landscape_signatures/v2/step9_relationship_support_protocol_20261230.md')
COLS = ('angular_separation_rad', 'source_elevation_rad', 'target_elevation_rad',
        'cos_delta_azimuth', 'sin_delta_azimuth', 'attention',
        'attention_x_angular_separation', 'attention_x_source_elevation',
        'attention_x_target_elevation', 'attention_x_cos_delta_azimuth',
        'attention_x_sin_delta_azimuth', 'touch_fraction', 'attention_x_touch',
        'depth_order_x_sin_delta_azimuth', 'occlusion_order_x_sin_delta_azimuth')
METRICS = ('repeat_contrast', 'same_place_distance',
           'within_visit_between_place_distance', 'cross_visit_between_place_distance')


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for piece in iter(lambda: f.read(1 << 20), b''):
            h.update(piece)
    return h.hexdigest()


def eq(a, b, label: str) -> None:
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        if not math.isfinite(float(a)) or not math.isfinite(float(b)) or abs(a-b) > 1e-10 + 1e-8*max(abs(a), abs(b)):
            raise AssertionError(json.dumps({'kind':'numerical_mismatch','label':label,'expected':a,'observed':b,
                                             'error':abs(a-b)}))
    elif a != b:
        raise AssertionError(json.dumps({'kind':'value_mismatch','label':label,
                                         'expected':repr(a),'observed':repr(b)}))


def mean(values: list[float]) -> float | None:
    return math.fsum(values)/len(values) if values else None


def scalar_metrics(x: tuple[float, float, float, float]) -> dict[str, float]:
    ia, ib, ja, jb = x
    answer = {'repeat_contrast': (ia-ja)*(ib-jb),
              'same_place_distance': ((ia-ib)**2+(ja-jb)**2)/2,
              'within_visit_between_place_distance': ((ia-ja)**2+(ib-jb)**2)/2,
              'cross_visit_between_place_distance': ((ia-jb)**2+(ja-ib)**2)/2}
    eq(answer['repeat_contrast'], answer['cross_visit_between_place_distance']-
       answer['same_place_distance'], 'internal_polarization')
    return answer


def mask_members(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    # Read only the two named ZIP members, avoiding every bulk teacher array.
    with zipfile.ZipFile(path) as archive:
        e_info, u_info = archive.getinfo('E.npy'), archive.getinfo('U.npy')
        e = np.load(io.BytesIO(archive.read(e_info)), allow_pickle=False)
        u = np.load(io.BytesIO(archive.read(u_info)), allow_pickle=False)
    if e.shape != (64,) or u.shape != (64,) or e.dtype != bool or u.dtype != bool:
        raise AssertionError(f'mask_member_shape_or_dtype:{path}')
    return e, u, e_info.compress_size + u_info.compress_size


def census(inventory: dict, support: dict, plan: dict, eligible: dict) -> tuple[dict, dict]:
    units = inventory['units']
    if len(units) != 828 or len(eligible['captures']) != 414:
        raise AssertionError('unit_or_capture_population')
    eligible_keys = {c['key'] for c in eligible['captures']}
    by_capture = defaultdict(dict)
    counters = Counter()
    member_payload = 0
    unique_paths = set()
    unit_receipt_bytes = 0
    ring_bytes = 0
    teacher_json_bytes = 0
    for unit in units:
        key, phase = unit['capture_key'], str(unit['phase_deg'])
        if key not in eligible_keys or phase not in ('0','45') or phase in by_capture[key]:
            raise AssertionError(f'unit_membership:{key}:{phase}')
        base = Path(unit['unit_path'])
        if hashlib.sha256(key.encode()).hexdigest() not in str(base):
            raise AssertionError(f'unit_path_digest:{key}')
        receipt_path, ring_path = base/'receipt.json', base/'ring.json'
        receipt, ring = read_json(receipt_path), read_json(ring_path)
        unit_receipt_bytes += receipt_path.stat().st_size
        ring_bytes += ring_path.stat().st_size
        if receipt['capture_key'] != key or str(receipt['phase_deg']) != phase:
            raise AssertionError(f'unit_receipt_binding:{key}:{phase}')
        if len(unit['faces']) != 4:
            raise AssertionError(f'face_count_unit:{key}:{phase}')
        measured = 0
        for face in unit['faces']:
            slot = face['slot']
            if slot not in range(4):
                raise AssertionError(f'face_slot:{key}:{phase}:{slot}')
            directory = base/f'f{slot}'
            teacher_path = directory/'teacher.json'
            npz_path = directory/'teacher.npz'
            graph_path = directory/'graph.json'
            teacher = read_json(teacher_path)
            e, u, member_bytes = mask_members(npz_path)
            member_payload += member_bytes
            teacher_json_bytes += teacher_path.stat().st_size
            unique_paths.update((str(receipt_path),str(ring_path),str(teacher_path),str(npz_path)))
            ec, uc = int(e.sum()), int(u.sum())
            admitted = ec >= 8 and uc <= 8
            status = 'measured' if admitted else 'mask_excluded'
            reason = 'admitted' if admitted else 'E_lt_8' if ec < 8 else 'U_gt_8'
            eq(ec, face['E_count'], f'E:{key}:{phase}:{slot}')
            eq(uc, face['U_count'], f'U:{key}:{phase}:{slot}')
            eq(status, face['status'], f'face_status:{key}:{phase}:{slot}')
            eq(reason, face['mask_reason'], f'mask_reason:{key}:{phase}:{slot}')
            eq(status, teacher['status'], f'teacher_status:{key}:{phase}:{slot}')
            eq(status, receipt['statuses'][slot], f'unit_face_status:{key}:{phase}:{slot}')
            eq(graph_path.stat().st_size, face['graph_bytes'], f'graph_size:{key}:{phase}:{slot}')
            eq(npz_path.stat().st_size, face['teacher_npz_bytes'], f'teacher_size:{key}:{phase}:{slot}')
            counters['faces'] += 1
            counters[status] += 1
            counters[reason] += 1
            counters[f'phase_{phase}_{status}'] += 1
            measured += int(admitted)
        complete = measured == 4
        eq(measured, unit['measured_faces'], f'unit_measured:{key}:{phase}')
        eq(complete, unit['complete_four'], f'unit_complete:{key}:{phase}')
        eq(complete, ring['status'] == 'complete_four_view_ring', f'ring_status:{key}:{phase}')
        by_capture[key][phase] = measured
        counters['units'] += 1
        counters[f'phase_{phase}_complete_four'] += int(complete)
    if len(by_capture) != 414 or set(by_capture) != eligible_keys:
        raise AssertionError('capture_set_mismatch')
    complete8 = {k for k,v in by_capture.items() if v['0'] == 4 and v['45'] == 4}
    eq(len(complete8), support['population']['complete_eight_captures'], 'complete_eight_capture_count')
    eq(len(complete8), 56, 'registered_complete_eight_capture_count')
    for key, by_phase in by_capture.items():
        s = support['by_capture'][key]
        eq(by_phase['0']+by_phase['45'], s['measured_faces'], f'capture_measured:{key}')
        eq(int(by_phase['0']==4)+int(by_phase['45']==4), s['complete_four'], f'capture_complete4:{key}')
    for label in ('faces','measured','mask_excluded'):
        expected = (support['population']['faces'] if label=='faces' else support['face_status'][label])
        eq(counters[label], expected, f'census_{label}')
    for phase in ('0','45'):
        eq(counters[f'phase_{phase}_complete_four'], support['by_phase'][phase]['complete_four'],
           f'phase_complete:{phase}')
        eq(counters[f'phase_{phase}_measured'], support['by_phase'][phase]['measured_faces'],
           f'phase_measured:{phase}')
    for reason, value in support['mask_reasons'].items():
        eq(counters[reason], value, f'mask_reason_total:{reason}')

    expected_pairs = []
    expected_quartets = []
    strata_counts = {}
    for s in plan['strata']:
        sid = s['stratum_id']
        pairs = {p['pair_id']:p for p in s['repeat_pairs']}
        pair_complete = {}
        for p in s['repeat_pairs']:
            early, late = p['early_key'], p['late_key']
            pair_complete[p['pair_id']] = early in complete8 and late in complete8
            expected_pairs.append((sid,p['pair_id'],pair_complete[p['pair_id']]))
        result = {'pairs_complete_eight':sum(pair_complete.values())}
        for selection, quartets in (('all_quartets',s['all_quartets']),
                                    ('greedy_quartets',s['greedy_quartets'])):
            count = sum(pair_complete[q['pair_a']] and pair_complete[q['pair_b']] for q in quartets)
            result[f'quartets_{"all" if selection=="all_quartets" else "greedy"}_complete_eight'] = count
            for q in quartets:
                expected_quartets.append((sid,selection,q['pair_a'],q['pair_b'],
                                          pair_complete[q['pair_a']] and pair_complete[q['pair_b']]))
        strata_counts[sid] = result
    pindex = {(p['stratum_id'],p['pair_id']):p for p in inventory['pair_records']}
    qindex = {(q['stratum_id'],q['selection'],q['pair_a'],q['pair_b']):q
              for q in inventory['quartet_records']}
    if len(pindex) != len(expected_pairs) or len(qindex) != len(expected_quartets):
        raise AssertionError('pair_or_quartet_inventory_count')
    for sid,pid,complete in expected_pairs:
        eq(complete, pindex[(sid,pid)]['complete_eight_both'], f'pair_complete:{sid}:{pid}')
    for sid,sel,pa,pb,complete in expected_quartets:
        eq(complete, qindex[(sid,sel,pa,pb)]['complete_eight_all_four'],
           f'quartet_complete:{sid}:{sel}:{pa}:{pb}')
    summary_index = {s['stratum_id']:s for s in support['strata']}
    for sid, counts in strata_counts.items():
        for k,v in counts.items():
            eq(v, summary_index[sid][k], f'stratum_support:{sid}:{k}')
    eq(sum(v['quartets_all_complete_eight'] for v in strata_counts.values()),9,'all_complete_quartets')
    eq(sum(v['quartets_greedy_complete_eight'] for v in strata_counts.values()),5,'greedy_complete_quartets')
    primary = [s for s in plan['strata'] if s['arm']=='primary_season_matched']
    eq(sum(strata_counts[s['stratum_id']]['quartets_all_complete_eight'] for s in primary),0,
       'primary_complete_quartets')
    return {'complete8':complete8,'by_capture':by_capture,'strata':strata_counts}, {
        'units':counters['units'],'faces':counters['faces'],'measured_faces':counters['measured'],
        'complete_eight_captures':len(complete8),'all_complete_quartets':9,
        'greedy_complete_quartets':5,'mask_member_compressed_payload_bytes':member_payload,
        'unique_source_file_count':len(unique_paths),'unit_receipt_bytes':unit_receipt_bytes,
        'ring_bytes':ring_bytes,'teacher_json_bytes':teacher_json_bytes}


def graph_scalar(public: dict, yaw_deg: float) -> tuple[dict,dict,dict]:
    if public.get('graph_status') != 'measured_public_graph':
        raise AssertionError('selected_graph_not_measured')
    graph = public['graph']
    if graph['grid']['n'] != 33:
        raise AssertionError('graph_grid')
    parts = {p['id']:p for p in graph['parts'] if p['level']==3}
    if set(parts) != {f'p3.{i}' for i in range(8)}:
        raise AssertionError('graph_parts')
    rays = {}
    yaw = math.radians(yaw_deg)
    for pid,p in parts.items():
        cells=p['cells']
        if not cells:
            continue
        col=mean([c%33 for c in cells]); row=mean([c//33 for c in cells])
        u=2*(col+.5)/33-1; v=1-2*(row+.5)/33
        n=math.sqrt(1+u*u+v*v)
        x,y,z=1/n,u/n,v/n
        xx=x*math.cos(yaw)-y*math.sin(yaw)
        yy=x*math.sin(yaw)+y*math.cos(yaw)
        rays[pid]=(math.atan2(yy,xx),math.atan2(z,math.hypot(xx,yy)),(xx,yy,z))
    accum={c:[] for c in COLS}
    categories={k:Counter() for k in ('depth','occlusion','touch')}
    relations=graph['part_relations']['items']
    if len(relations)!=28:
        raise AssertionError('graph_relation_count')
    depth={'a_nearer':1,'b_nearer':-1,'indeterminate':0}
    occlusion={'a_occludes_b':1,'b_occludes_a':-1,'none':0,'undetermined':0}
    for r in relations:
        a,b=r['a'],r['b']
        if not r['both_present'] or a not in rays or b not in rays:
            for cat in categories.values():cat['unknown']+=2
            continue
        categories['depth'][r['relative_depth'] or 'unknown']+=2
        categories['occlusion'][r['occlusion'] or 'unknown']+=2
        categories['touch'][str(r['touch']).lower() if r['touch'] is not None else 'unknown']+=2
        for src,dst,orientation,att in ((a,b,1,r['attention_a_to_b']),
                                        (b,a,-1,r['attention_b_to_a'])):
            az1,el1,v1=rays[src];az2,el2,v2=rays[dst]
            delta=math.atan2(math.sin(az2-az1),math.cos(az2-az1))
            cosine,sine=math.cos(delta),math.sin(delta)
            sep=math.acos(max(-1,min(1,sum(x*y for x,y in zip(v1,v2)))))
            base={'angular_separation_rad':sep,'source_elevation_rad':el1,
                  'target_elevation_rad':el2,'cos_delta_azimuth':cosine,
                  'sin_delta_azimuth':sine}
            for k,v in base.items():accum[k].append(v)
            if att is not None and math.isfinite(float(att)):
                att=float(att);accum['attention'].append(att)
                for k,v in base.items():accum['attention_x_'+k.replace('_rad','')].append(att*v)
                if r['touch'] is not None:accum['attention_x_touch'].append(att*float(r['touch']))
            if r['touch'] is not None:accum['touch_fraction'].append(float(r['touch']))
            if r['relative_depth'] is not None:
                accum['depth_order_x_sin_delta_azimuth'].append(depth[r['relative_depth']]*orientation*sine)
            if r['occlusion'] is not None:
                accum['occlusion_order_x_sin_delta_azimuth'].append(occlusion[r['occlusion']]*orientation*sine)
    return {k:mean(v) for k,v in accum.items()}, {k:len(v) for k,v in accum.items()}, \
        {k:dict(v) for k,v in categories.items()}


def readout(readout_root: Path, census_result: dict, plan: dict) -> dict:
    paths={n:readout_root/f'{n}.json' for n in ('faces','captures','quartets','strata','metadata')}
    receipt_path=readout_root/'run_receipt.json'
    for path in (*paths.values(),receipt_path):
        if not path.is_file():raise FileNotFoundError(path)
    outputs_bytes=sum(p.stat().st_size for p in paths.values())
    if outputs_bytes > 30_000_000:raise AssertionError(f'readout_output_budget:{outputs_bytes}')
    docs={name:read_json(path) for name,path in paths.items()}
    receipt=read_json(receipt_path)
    for name,path in paths.items():
        binding=receipt['final_output_bindings'][path.name]
        eq(path.stat().st_size,binding['bytes'],f'readout_size:{name}')
        eq(digest(path),binding['sha256'],f'readout_hash:{name}')
    metadata=docs['metadata']
    patch_entries=read_json(ROOT/'checkpoint_guard_patch.json')
    producer_executed={str(Path('/home/jubooz/landscape_signatures')/entry['source']):
                       entry for entry in patch_entries}
    guard_lines={
        'step9_relationship_support.py':(
            "    if (OUT/'inventory.json').exists() or (OUT/'support_summary.json').exists():",
            "        raise SystemExit('Support checkpoint already exists; reuse it. Refusing to overwrite evidence.')"),
        'step9_relationship_readout.py':(
            '    if OUT.exists() and any(OUT.iterdir()):',
            "        raise SystemExit('Readout checkpoint already exists; reuse it. Refusing to overwrite evidence.')")}
    for path_text,binding in metadata['source_bindings'].items():
        path=Path(path_text)
        executed=path
        if path_text in producer_executed:
            entry=producer_executed[path_text]
            executed=Path(entry['executed_snapshot'])
            eq(digest(executed),entry['before_sha256'],f'executed_snapshot_hash:{path.name}')
            eq(digest(path),entry['after_sha256'],f'current_guard_hash:{path.name}')
            difference=list(difflib.unified_diff(executed.read_text().splitlines(),
                                                 path.read_text().splitlines()))
            added=tuple(line[1:] for line in difference if line.startswith('+') and not line.startswith('+++'))
            removed=tuple(line[1:] for line in difference if line.startswith('-') and not line.startswith('---'))
            eq(added,guard_lines[path.name],f'guard_only_additions:{path.name}')
            eq(removed,(),f'guard_only_removals:{path.name}')
        eq(executed.stat().st_size,binding['bytes'],f'source_size:{path.name}')
        eq(digest(executed),binding['sha256'],f'source_hash:{path.name}')
    if metadata['columns'] != list(COLS) or metadata['degenerate_noninterpreted'] != \
            ['sin_delta_azimuth','target_elevation_rad']:
        raise AssertionError('column_or_degeneracy_registration')
    faces=docs['faces']['rows']; captures=docs['captures']['rows']
    quartets=docs['quartets']['rows']; strata=docs['strata']['rows']
    if len(faces)!=448 or len(captures)!=56 or len(quartets)!=10314 or len(strata)!=34:
        raise AssertionError('readout_row_population')
    face_index={(r['capture_key'],str(r['phase_deg']),r['face_slot']):r for r in faces}
    if len(face_index)!=448 or set(r['capture_key'] for r in faces)!=census_result['complete8']:
        raise AssertionError('face_index_or_population')
    category_total={kind:Counter() for kind in ('depth','occlusion','touch')}
    for r in faces:
        eq(r['status'],'measured_public_graph',f'face_graph_status:{r["capture_key"]}')
        for col in COLS:
            n=r['directed_denominators'][col]
            if not isinstance(n,int) or n<0 or n>56:
                raise AssertionError(f'directed_denominator:{r["capture_key"]}:{col}:{n}')
            if (r['columns'][col] is None)!=(n==0):
                raise AssertionError(f'missing_denominator_mismatch:{r["capture_key"]}:{col}')
        for kind in category_total:
            eq(sum(r['categories'][kind].values()),56,
               f'category_56:{r["capture_key"]}:{kind}')
            category_total[kind].update(r['categories'][kind])
    for kind,counts in category_total.items():
        for category,value in metadata['category_totals_directed'][kind].items():
            eq(counts[category],value,f'category_total:{kind}:{category}')

    capture_index={r['capture_key']:r for r in captures}
    if set(capture_index)!=census_result['complete8']:
        raise AssertionError('complete_capture_readout_set')
    for key,r in capture_index.items():
        eight=[face_index[(key,p,slot)] for p in ('0','45') for slot in range(4)]
        for col in COLS:
            available=[f['columns'][col] for f in eight]
            supported=all(v is not None for v in available)
            eq(supported,r['support'][col]['eligible'],f'capture_support:{key}:{col}')
            eq(sum(v is not None for v in available),r['support'][col]['observed_faces'],
               f'capture_observed_faces:{key}:{col}')
            eq(sum(f['directed_denominators'][col] for f in eight),
               r['support'][col]['directed_observations'],f'capture_denominator:{key}:{col}')
            eq(mean(available) if supported else None,r['columns'][col],
               f'capture_column:{key}:{col}')
            phases=[]
            for p in ('0','45'):
                four=[face_index[(key,p,slot)]['columns'][col] for slot in range(4)]
                phase_mean=mean(four) if all(v is not None for v in four) else None
                eq(phase_mean,r['four_view_columns'][p][col],
                   f'phase_four_mean:{key}:{p}:{col}')
                phases.append(phase_mean)
            displacement=(phases[0]-phases[1])**2 if None not in phases else None
            eq(displacement,r['phase_four_view_squared_displacement'][col],
               f'phase_displacement:{key}:{col}')

    plan_by_sid={s['stratum_id']:s for s in plan['strata']}
    qlookup={}
    count_rows={}; relationship_rows=defaultdict(list)
    for s in plan['strata']:
        for selection,items in (('all_quartets',s['all_quartets']),
                                ('greedy_quartets',s['greedy_quartets'])):
            for q in items:
                qlookup[(s['stratum_id'],selection,q['pair_a'],q['pair_b'])]=(s,q)
    for row in quartets:
        key=(row['stratum_id'],row['selection'],row['pair_a'],row['pair_b'])
        if key not in qlookup:raise AssertionError(f'quartet_outside_plan:{key}')
        s,q=qlookup[key]
        pairs={p['pair_id']:p for p in s['repeat_pairs']}
        pa,pb=pairs[q['pair_a']],pairs[q['pair_b']]
        keys=(pa['early_key'],pa['late_key'],pb['early_key'],pb['late_key'])
        if row['kind']=='complete_face_count':
            if key in count_rows:raise AssertionError(f'duplicate_count_quartet:{key}')
            observed=tuple(sum(census_result['by_capture'][k].values()) for k in keys)
            for label,val in zip(('iA','iB','jA','jB'),observed,strict=True):
                eq(val,row['values'][label],f'count_value:{key}:{label}')
            for metric,val in scalar_metrics(observed).items():
                eq(val,row['metrics'][metric],f'count_metric:{key}:{metric}')
            count_rows[key]=row
        elif row['kind']=='relationship':
            col=row['column']
            if col not in COLS:raise AssertionError(f'unknown_column:{col}')
            values=tuple(capture_index[k]['columns'][col] for k in keys)
            if any(v is None for v in values):
                raise AssertionError(f'unsupported_relationship_quartet:{key}:{col}')
            for metric,val in scalar_metrics(values).items():
                eq(val,row['metrics'][metric],f'relationship_metric:{key}:{col}:{metric}')
            relationship_rows[(key[0],key[1],col)].append((row,keys))
        else:raise AssertionError(f'unknown_quartet_kind:{row["kind"]}')
    if set(count_rows)!=set(qlookup):raise AssertionError('count_quartet_coverage')
    strata_index={(r['stratum_id'],r['selection']):r for r in strata}
    if len(strata_index)!=34:raise AssertionError('stratum_selection_index')
    for (sid,selection),report in strata_index.items():
        s=plan_by_sid[sid]
        planned=s['all_quartets'] if selection=='all_quartets' else s['greedy_quartets']
        eq(len(planned),report['planned_quartets'],f'planned_quartet_count:{sid}:{selection}')
        corresponding=[count_rows[(sid,selection,q['pair_a'],q['pair_b'])] for q in planned]
        complete=report['complete_face_count_diagnostic']
        eq(len(corresponding),complete['quartets'],f'count_quartets:{sid}:{selection}')
        for metric in METRICS:
            eq(mean([r['metrics'][metric] for r in corresponding]),complete['means'][metric],
               f'count_stratum_mean:{sid}:{selection}:{metric}')
        for col in COLS:
            member=relationship_rows[(sid,selection,col)]
            expected=[]
            pairs={p['pair_id']:p for p in s['repeat_pairs']}
            for q in planned:
                a,b=pairs[q['pair_a']],pairs[q['pair_b']]
                keys=(a['early_key'],a['late_key'],b['early_key'],b['late_key'])
                if all(k in capture_index and capture_index[k]['columns'][col] is not None for k in keys):
                    expected.append((q,keys))
            eq(len(expected),len(member),f'column_eligible_count:{sid}:{selection}:{col}')
            by_pair={(r['pair_a'],r['pair_b']) for r,_ in member}
            eq(by_pair,{(q['pair_a'],q['pair_b']) for q,_ in expected},
               f'column_quartet_set:{sid}:{selection}:{col}')
            column_report=report['columns'][col]
            eq(len(expected),column_report['quartets'],f'column_quartet_count:{sid}:{selection}:{col}')
            distinct_keys={k for _,keys in expected for k in keys}
            distinct_pairs={pid for q,_ in expected for pid in (q['pair_a'],q['pair_b'])}
            eq(len(distinct_keys),column_report['distinct_captures'],
               f'column_capture_count:{sid}:{selection}:{col}')
            eq(len(distinct_pairs),column_report['distinct_repeat_pairs'],
               f'column_pair_count:{sid}:{selection}:{col}')
            for metric in METRICS:
                eq(mean([r['metrics'][metric] for r,_ in member]),column_report['means'][metric],
                   f'column_stratum_mean:{sid}:{selection}:{col}:{metric}')
            phase_value=mean([capture_index[k]['phase_four_view_squared_displacement'][col]
                              for k in distinct_keys]) if distinct_keys else None
            eq(phase_value,column_report['phase_four_view_squared_displacement_equal_unique_capture_mean'],
               f'phase_companion:{sid}:{selection}:{col}')
            eq(col not in metadata['degenerate_noninterpreted'],column_report['interpreted'],
               f'column_interpretation:{sid}:{selection}:{col}')
    all_admitted=sum(len(v) for (sid,selection,col),v in relationship_rows.items()
                     if selection=='all_quartets' and col==COLS[0])
    greedy_admitted=sum(len(v) for (sid,selection,col),v in relationship_rows.items()
                        if selection=='greedy_quartets' and col==COLS[0])
    eq(all_admitted,9,'readout_all_complete');eq(greedy_admitted,5,'readout_greedy_complete')

    # A fixed 3-capture × 2-phase × 2-face graph-level audit, with no
    # favorable-outcome selection and no other graph payload reads.
    selected=sorted(capture_index)
    chosen=[selected[i] for i in sorted({0,len(selected)//2,len(selected)-1})]
    graph_bytes=0; graph_checks=0; selected_paths=[]
    for key in chosen:
        unit_hash=hashlib.sha256(key.encode()).hexdigest()
        for phase,pname in (('0','p000'),('45','p045')):
            for slot in (0,2):
                matches=[Path(p) for p in metadata['graph_bindings']
                         if unit_hash in p and f'/{pname}/f{slot}/graph.json' in p]
                if len(matches)!=1:raise AssertionError(f'graph_selection:{key}:{phase}:{slot}')
                path=matches[0];binding=metadata['graph_bindings'][str(path)]
                eq(path.stat().st_size,binding['bytes'],f'graph_bytes:{key}:{phase}:{slot}')
                eq(digest(path),binding['sha256'],f'graph_hash:{key}:{phase}:{slot}')
                graph=read_json(path)
                derived,denominators,categories=graph_scalar(graph,int(phase)+90*slot)
                saved=face_index[(key,phase,slot)]
                for col in COLS:
                    eq(derived[col],saved['columns'][col],f'graph_scalar:{key}:{phase}:{slot}:{col}')
                    eq(denominators[col],saved['directed_denominators'][col],
                       f'graph_denominator:{key}:{phase}:{slot}:{col}')
                    graph_checks+=2
                for kind in categories:
                    for cat,count in categories[kind].items():
                        eq(count,saved['categories'][kind].get(cat,0),
                           f'graph_category:{key}:{phase}:{slot}:{kind}:{cat}')
                        graph_checks+=1
                graph_bytes+=path.stat().st_size
                selected_paths.append(str(path))
    return {'readout_output_bytes':outputs_bytes,'graph_sample_count':len(selected_paths),
            'graph_sample_bytes':graph_bytes,'graph_sample_checks':graph_checks,
            'face_rows':len(faces),'capture_rows':len(captures),
            'count_quartet_rows':len(count_rows),'relationship_quartet_rows':
                sum(len(v) for v in relationship_rows.values()),
            'stratum_selection_rows':len(strata),'all_admitted_quartets':all_admitted,
            'greedy_admitted_quartets':greedy_admitted,
            'selected_graph_paths':selected_paths}


def main() -> None:
    started=time.monotonic()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    try:
        named={'protocol':SOURCE,'binding':ROOT/'protocol_binding.json',
               'inventory':ROOT/'inventory.json','support':ROOT/'support_summary.json',
               'run_receipt':ROOT/'run_receipt.json',
               'eligibility':OLD/'images/eligibility_manifest.json',
               'measurement_plan':OLD/'measurement/plan.json',
               'analysis_plan':OLD/'analysis/plan.json',
               'analysis_results':OLD/'analysis/results.json'}
        sizes={k:p.stat().st_size for k,p in named.items()}
        if sum(sizes.values())>100_000_000:
            raise AssertionError(f'named_metadata_forecast_exceeded:{sum(sizes.values())}')
        docs={k:read_json(p) if p.suffix=='.json' else p.read_text() for k,p in named.items()}
        eq(digest(SOURCE),docs['binding']['sha256'],'protocol_sha256')
        plan=docs['analysis_plan']
        census_result,census_receipt=census(docs['inventory'],docs['support'],plan,docs['eligibility'])
        readout_receipt=readout(ROOT/'readout',census_result,plan)
        result={'status':'pass','schema':'step9_relationship_independent_check/1',
                'named_metadata_bytes':sizes,'census':census_receipt,
                'readout':readout_receipt,'limitations':
                  ['Numerical/source consistency does not establish national landscape meaning.',
                   'Graph-level arithmetic sampled 12 deterministic graphs; all saved face, capture, quartet and stratum arithmetic was replayed.']}
    except Exception as exc:
        result={'status':'fail','schema':'step9_relationship_independent_check/1',
                'error':str(exc),'traceback':traceback.format_exc(limit=8)}
    result['elapsed_seconds']=time.monotonic()-started
    result['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tmp=OUT.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    os.replace(tmp,OUT)
    print(json.dumps({k:v for k,v in result.items() if k not in ('named_metadata_bytes','readout')},sort_keys=True))
    if result['status']!='pass':raise SystemExit(1)


if __name__=='__main__':main()
