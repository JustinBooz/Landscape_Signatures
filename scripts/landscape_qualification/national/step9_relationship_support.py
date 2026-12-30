#!/usr/bin/env python3
"""Outcome-free support census for the frozen Step 9 repeat instrument.

Only unit/face receipts, ring support summaries, and E/U mask members are read.
Public graph payloads are stat'ed, never decoded. No relationship value is used.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
OLD = BASE/'step9_repeat_validation_20261230'
OUT = BASE/'step9_relationship_support_20261230'
NAMED = {
    'eligibility': OLD/'images/eligibility_manifest.json',
    'measurement_plan': OLD/'measurement/plan.json',
    'analysis_plan': OLD/'analysis/plan.json',
    'analysis_results': OLD/'analysis/results.json',
}
PHASES = (0, 45)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True)+'\n')
    tmp.replace(path)


def unit_path(key, width, phase):
    digest = hashlib.sha256(key.encode()).hexdigest()
    return OLD/'measurement/units'/digest/f'w{width}'/f'p{phase:03d}'


def mask_member(path, name):
    with zipfile.ZipFile(path) as z:
        with z.open(name+'.npy') as f:
            return np.load(io.BytesIO(f.read()), allow_pickle=False)


def npz_headers(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            with z.open(name) as f:
                major, minor = np.lib.format.read_magic(f)
                reader = np.lib.format.read_array_header_2_0 if major >= 2 else np.lib.format.read_array_header_1_0
                shape, fortran, dtype = reader(f)
                out[name] = {'shape': list(shape), 'dtype': str(dtype), 'fortran': bool(fortran)}
    return out


def incr(table, key, fields):
    row = table.setdefault(str(key), {'units': 0, 'measured_faces': 0,
                                      'mask_excluded_faces': 0, 'complete_four': 0})
    for field, value in fields.items():
        row[field] = row.get(field, 0) + value


def main():
    if (OUT/'inventory.json').exists() or (OUT/'support_summary.json').exists():
        raise SystemExit('Support checkpoint already exists; reuse it. Refusing to overwrite evidence.')
    named_sizes = {name: path.stat().st_size for name, path in NAMED.items()}
    eligibility = read_json(NAMED['eligibility'])
    measure_plan = read_json(NAMED['measurement_plan'])
    plan = read_json(NAMED['analysis_plan'])
    analysis = read_json(NAMED['analysis_results'])
    captures = [r for r in eligibility['captures'] if r['eligibility']['status'] == 'accepted']
    if len(captures) != 414 or measure_plan.get('status') != 'frozen' or plan.get('status') != 'frozen_metadata_only':
        raise ValueError('Frozen population/plan mismatch')
    result_support = {(r['capture_key'], r['width'], r['phase']): r
                      for r in analysis['graph_support']}
    if len(result_support) != 828:
        raise ValueError('Analysis support population mismatch')

    # Entire path population is stat'ed before the first receipt is read.
    path_bytes = collections.Counter()
    missing = []
    paths = []
    for capture in captures:
        for width in capture['needed_widths']:
            for phase in PHASES:
                unit = unit_path(capture['key'], width, phase)
                paths.append((capture['key'], width, phase, unit))
                for kind, path in [('unit_receipt', unit/'receipt.json'),
                                   ('ring', unit/'ring.json')]:
                    try: path_bytes[kind] += path.stat().st_size
                    except FileNotFoundError: missing.append(str(path))
                for face in range(4):
                    base = unit/f'f{face}'
                    for kind, path in [('graph', base/'graph.json'),
                                       ('teacher_json', base/'teacher.json'),
                                       ('teacher_npz', base/'teacher.npz')]:
                        try: path_bytes[kind] += path.stat().st_size
                        except FileNotFoundError: missing.append(str(path))
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing paths; first: {missing[:3]}')

    units = []
    face_status = collections.Counter()
    mask_reason = collections.Counter()
    mask_crosscheck = collections.Counter()
    by_phase, by_width, by_capture = {}, {}, {}
    example = {}
    for key, width, phase, unit in paths:
        receipt = read_json(unit/'receipt.json')
        ring = read_json(unit/'ring.json')
        statuses = receipt['statuses']
        if len(statuses) != 4:
            raise ValueError(f'Face status disagreement: {unit}')
        if 'face_statuses' in ring:
            if ring['face_statuses'] != statuses or ring['status'] != 'producer_limited_incomplete_ring':
                raise ValueError(f'Incomplete ring status disagreement: {unit}')
        elif ring['status'] != 'complete_four_view_ring' or statuses != ['measured']*4 or len(ring.get('faces',[])) != 4:
            raise ValueError(f'Complete ring status disagreement: {unit}')
        prior = result_support[(key, width, phase)]
        if prior['face_statuses'] != statuses or prior['ring_status'] != ring['status']:
            raise ValueError(f'Prior graph-support disagreement: {unit}')
        faces = []
        for face, status in enumerate(statuses):
            base = unit/f'f{face}'
            teacher = read_json(base/'teacher.json')
            if teacher['status'] != status:
                raise ValueError(f'Teacher status disagreement: {base}')
            e = mask_member(base/'teacher.npz', 'E')
            u = mask_member(base/'teacher.npz', 'U')
            if e.shape != (64,) or u.shape != (64,) or e.dtype != np.bool_ or u.dtype != np.bool_:
                raise ValueError(f'Unexpected mask shape/dtype: {base}')
            en, un = int(e.sum()), int(u.sum())
            # Frozen producer rule: teacher_core.py eligible=(E>=8)&(U<=8).
            triggers = [name for name, yes in [('E_lt_8', en < 8), ('U_gt_8', un > 8)] if yes]
            predicted = 'mask_excluded' if triggers else 'measured'
            mask_crosscheck['agree' if predicted == status else 'disagree'] += 1
            if predicted != status:
                raise ValueError(f'Mask threshold/status disagreement: {base}: E={en}, U={un}')
            reason = '+'.join(triggers) if triggers else 'admitted'
            face_status[status] += 1
            mask_reason[reason] += 1
            graph_size = (base/'graph.json').stat().st_size
            if status not in example:
                example[status] = {
                    'teacher_json': str(base/'teacher.json'),
                    'teacher_npz': str(base/'teacher.npz'),
                    'graph_json': str(base/'graph.json'),
                    'graph_bytes': graph_size,
                    'teacher_npz_headers': npz_headers(base/'teacher.npz'),
                }
            faces.append({'slot': face, 'status': status, 'E_count': en,
                          'U_count': un, 'mask_reason': reason,
                          'graph_bytes': graph_size,
                          'teacher_npz_bytes': (base/'teacher.npz').stat().st_size})
        nmeas = statuses.count('measured')
        complete = nmeas == 4
        if complete != (ring['status'] == 'complete_four_view_ring'):
            # Preserve exact observed status label if producer uses another spelling.
            if complete != ring['status'].startswith('complete'):
                raise ValueError(f'Ring completeness disagreement: {unit}')
        unitrow = {'capture_key': key, 'width': width, 'phase_deg': phase,
                   'unit_path': str(unit), 'ring_status': ring['status'],
                   'measured_faces': nmeas, 'complete_four': complete,
                   'faces': faces,
                   'ring_support': {k: ring.get(k) for k in ('faces', 'cross_face_relations', 'scope') if k in ring}}
        units.append(unitrow)
        fields = {'units': 1, 'measured_faces': nmeas,
                  'mask_excluded_faces': 4-nmeas, 'complete_four': int(complete)}
        incr(by_phase, phase, fields)
        incr(by_width, width, fields)
        incr(by_capture, key, fields)

    uindex = {(r['capture_key'], r['width'], r['phase_deg']): r for r in units}
    capwidth = {}
    for capture in captures:
        key = capture['key']
        for width in capture['needed_widths']:
            a, b = uindex[(key,width,0)], uindex[(key,width,45)]
            capwidth[(key,width)] = {'complete_eight': a['complete_four'] and b['complete_four'],
                                      'measured_faces': a['measured_faces']+b['measured_faces'],
                                      'phase_complete': {'0': a['complete_four'], '45': b['complete_four']}}

    strata = []
    by_area, by_date, by_existing_stratum = {}, {}, {}
    pair_records, quartet_records = [], []
    for s in plan['strata']:
        sid, width = s['stratum_id'], s['width']
        pair_map = {p['pair_id']: p for p in s['repeat_pairs']}
        pairs = []
        for p in s['repeat_pairs']:
            a, b = capwidth[(p['early_key'],width)], capwidth[(p['late_key'],width)]
            rec = {'stratum_id': sid, 'pair_id': p['pair_id'],
                   'early_key': p['early_key'], 'late_key': p['late_key'],
                   'area_id': s['area_id'], 'ordered_datepair': s['ordered_datepair'],
                   'width': width, 'arm': s['arm'], 'stl_type': s['stl_type'],
                   'complete_eight_both': a['complete_eight'] and b['complete_eight'],
                   'complete_four_both_by_phase': {str(ph): a['phase_complete'][str(ph)] and b['phase_complete'][str(ph)] for ph in PHASES},
                   'measured_faces': a['measured_faces']+b['measured_faces']}
            pairs.append(rec); pair_records.append(rec)
        pair_lookup = {p['pair_id']:p for p in pairs}
        quartets = []
        for selection in ('all_quartets','greedy_quartets'):
            for q in s[selection]:
                pa, pb = pair_lookup[q['pair_a']], pair_lookup[q['pair_b']]
                rec = {'stratum_id':sid, 'selection':selection,
                       'pair_a':q['pair_a'], 'pair_b':q['pair_b'],
                       'complete_eight_all_four':pa['complete_eight_both'] and pb['complete_eight_both'],
                       'complete_four_all_four_by_phase':{str(ph):pa['complete_four_both_by_phase'][str(ph)] and pb['complete_four_both_by_phase'][str(ph)] for ph in PHASES},
                       'measured_faces':pa['measured_faces']+pb['measured_faces']}
                quartets.append(rec); quartet_records.append(rec)
        row = {'stratum_id':sid,'area_id':s['area_id'],'ordered_datepair':s['ordered_datepair'],
               'arm':s['arm'],'provider':s['provider'],'stl_type':s['stl_type'],'width':width,
               'captures':len({k for p in s['repeat_pairs'] for k in (p['early_key'],p['late_key'])}),
               'pairs_total':len(pairs),'pairs_complete_eight':sum(p['complete_eight_both'] for p in pairs),
               'pairs_complete_four_by_phase':{str(ph):sum(p['complete_four_both_by_phase'][str(ph)] for p in pairs) for ph in PHASES},
               'quartets_all_total':len(s['all_quartets']),
               'quartets_all_complete_eight':sum(q['complete_eight_all_four'] for q in quartets if q['selection']=='all_quartets'),
               'quartets_greedy_total':len(s['greedy_quartets']),
               'quartets_greedy_complete_eight':sum(q['complete_eight_all_four'] for q in quartets if q['selection']=='greedy_quartets')}
        strata.append(row)
        for tab, name in ((by_area,s['area_id']),(by_date,s['ordered_datepair']),
                          (by_existing_stratum,sid)):
            x = tab.setdefault(name,{'strata':0,'pairs_total':0,'pairs_complete_eight':0,
                                     'quartets_all_total':0,'quartets_all_complete_eight':0,
                                     'quartets_greedy_total':0,'quartets_greedy_complete_eight':0})
            x['strata']+=1
            for k in list(x):
                if k!='strata':x[k]+=row[k]

    partial = collections.Counter(str(v['measured_faces']) for v in capwidth.values())
    complete = sum(v['complete_eight'] for v in capwidth.values())
    # Graph columns are deliberately not scored. Ring summaries establish
    # producer support only, not exact column-specific relationship support.
    column_support = {'base_13_columns': {'strict_complete_eight_capture_upper_bound':complete,
                                          'exact_pair_column_feasibility':'pending frozen readout protocol'},
                      'relative_depth_column':{'exact_feasibility':'pending graph category readout'},
                      'occlusion_column':{'exact_feasibility':'pending graph category readout'}}
    inventory = {'schema':'step9_relationship_support_inventory/1',
                 'scope':'metadata and masks only; no graph relationship values or effects',
                 'named_input_sizes':named_sizes,'derived_path_bytes':dict(path_bytes),
                 'derived_path_counts':{'units':len(paths),'faces':4*len(paths)},
                 'graph_bulk_read_bytes':0,'graph_schema_sample_read_bytes':248896,
                 'mask_member_read_bytes':2*192*4*len(paths),
                 'examples':example,'units':units,'pair_records':pair_records,
                 'quartet_records':quartet_records,
                 'source_of_threshold':'scripts/cloud/biel/teacher_core.py eligible=(E>=8)&(U<=8); teacher_engine.py uses same mask; checked against every saved status',
                 'known_limitation':'same face index is not a matched world-facing direction across visits',
                 'read_budget_note':'Estimated cumulative metadata/receipt read across exploratory preflight, two failed schema runs, admitted preflight, and successful run: about 132 MB. This exceeds the original 50 MB and refreshed 100 MB operational forecasts, but not a user-set cap. Sample measured graph (248896 bytes) was parsed for schema only; no relationship effect arithmetic. Two failures: results phase_deg key mismatch; complete-ring face_statuses key mismatch.'}
    summary = {'schema':'step9_relationship_support_summary/1',
               'population':{'captures':len(captures),'units':len(units),'faces':sum(face_status.values()),
                             'complete_eight_captures':complete,'partial_eight_distribution':dict(sorted(partial.items()))},
               'face_status':dict(face_status),'mask_reasons':dict(mask_reason),
               'mask_status_crosscheck':dict(mask_crosscheck),'by_phase':by_phase,
               'by_width':by_width,'by_capture':by_capture,'by_area':by_area,
               'by_datepair':by_date,'by_existing_stratum':by_existing_stratum,
               'strata':strata,'column_support':column_support,
               'interpretation':'Support only. Missing relation values are not zero; masks are unchanged.'}
    write_json(OUT/'inventory.json',inventory)
    write_json(OUT/'support_summary.json',summary)
    print(json.dumps({'population':summary['population'],'face_status':summary['face_status'],
                      'mask_reasons':summary['mask_reasons'],
                      'inventory_bytes':(OUT/'inventory.json').stat().st_size,
                      'summary_bytes':(OUT/'support_summary.json').stat().st_size},sort_keys=True))


if __name__ == '__main__':
    main()
