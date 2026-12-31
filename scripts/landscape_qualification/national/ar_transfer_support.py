#!/usr/bin/env python3
"""Descriptive recurrence of relation-support fractions on the fixed Step 9 cohort.

This is a separate availability readout. It does not use relation values,
attention moments, bootstrap intervals, or a fitted model.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import time

EVIDENCE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/ar_transfer_20261231')
COHORT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_decisive_expansion_20261230/cohort_v1/analysis.json')
PROTOCOL = Path(__file__).resolve().parents[3] / 'v2/ar_transfer_protocol_20261231.md'
DESCRIPTORS = EVIDENCE / 'analysis/descriptors.json'
OUTPUT = EVIDENCE / 'support_recurrence.json'
POSSIBLE_PER_LAYOUT = 8 * 56
PAIRS = ('AA', 'AB', 'BA', 'BB')
ARMS = ('cross_provider', 'apple_repeat', 'google_repeat')
COLUMNS = (
    'angular_separation_rad', 'source_elevation_rad', 'target_elevation_rad',
    'cos_delta_azimuth', 'sin_delta_azimuth', 'attention',
    'attention_x_angular_separation', 'attention_x_source_elevation',
    'attention_x_target_elevation', 'attention_x_cos_delta_azimuth',
    'attention_x_sin_delta_azimuth', 'touch_fraction', 'attention_x_touch',
    'depth_order_x_sin_delta_azimuth', 'occlusion_order_x_sin_delta_azimuth',
)


def read_named(path: Path, maximum: int, bindings: dict):
    size = path.stat().st_size
    if size > maximum:
        raise ValueError(f'Named file exceeds read bound: {path} ({size})')
    raw = path.read_bytes()
    if len(raw) != size:
        raise ValueError(f'Named file changed during read: {path}')
    bindings[str(path.resolve())] = {'bytes': size, 'sha256': sha256(raw).hexdigest()}
    return raw


def support_record(record: dict, column: str):
    item = record.get('support', {}).get(column)
    if item is None:
        return {'fraction': None, 'known': None, 'unknown': None,
                'possible': POSSIBLE_PER_LAYOUT, 'known_faces': None,
                'status': 'support_metadata_missing'}
    possible = POSSIBLE_PER_LAYOUT
    known = item['directed_observations']
    faces = item['known_faces']
    if (item['required_faces'] != 8 or not isinstance(known, int)
            or not isinstance(faces, int) or not 0 <= known <= possible
            or not 0 <= faces <= 8):
        raise ValueError('Invalid strict-eight-face relation support metadata')
    return {'fraction': known/possible, 'known': known,
            'unknown': possible-known, 'possible': possible,
            'known_faces': faces,
            'status': 'complete_eight_face_value' if faces == 8 else 'incomplete_eight_face_value'}


def scalar_effect(values):
    if any(v is None or not math.isfinite(v) for v in values):
        return None
    ep, eq, lp, lq = values
    return {'C': (ep-eq)*(lp-lq),
            'D': .5*((ep-eq)**2+(lp-lq)**2)}


def mean_effect(rows):
    if not rows:
        return {'C': None, 'D': None, 'C_over_D': None, 'rows': 0,
                'D_status': 'no_supported_rows'}
    C = math.fsum(r['C'] for r in rows)/len(rows)
    D = math.fsum(r['D'] for r in rows)/len(rows)
    return {'C': C, 'D': D, 'C_over_D': C/D if D > 0 else None,
            'rows': len(rows), 'D_status': 'defined' if D > 0 else 'zero_constant_or_unresolved'}


def analyze(cohort: dict, descriptor: dict):
    caps = {r['capture_key']: r for r in cohort['captures']}
    record = {}
    for r in descriptor['scalar_columns']:
        ident = (r['capture_key'], r['layout'])
        if ident in record or ident[0] not in caps or ident[1] not in ('A', 'B'):
            raise ValueError('Duplicate or unexpected capture/layout support record')
        record[ident] = r
    if len(record) != 708 or any((key, layout) not in record for key in caps for layout in ('A', 'B')):
        raise ValueError('All 354 captures need both support layouts')
    support = {(key, layout, col): support_record(row, col)
               for (key, layout), row in record.items() for col in COLUMNS}
    quartet_rows = []
    quartet_expectation = []
    byarea = defaultdict(list)
    arm_capture_keys = defaultdict(set)
    for q in cohort['quartets']:
        if 'primary' not in q['strata']:
            continue
        arm, area, qid = q['arm'], q['area_id'], q['quartet_id']
        if arm not in ARMS:
            raise ValueError('Unknown frozen arm')
        keys = [q[x] for x in ('ep', 'eq', 'lp', 'lq')]
        if len(set(keys)) != 4:
            raise ValueError('Quartet capture identity repeats')
        arm_capture_keys[arm].update(keys)
        for col in COLUMNS:
            pairs = []
            for pair in PAIRS:
                early, late = pair
                ss = [support[keys[i], early if i < 2 else late, col] for i in range(4)]
                effect = scalar_effect([x['fraction'] for x in ss])
                base = {'quartet_id': qid, 'area_id': area, 'arm': arm,
                        'column': col, 'layout_pair': pair,
                        'support': [{'capture_key': keys[i], 'layout': early if i < 2 else late,
                                     **ss[i]} for i in range(4)],
                        'status': 'defined' if effect is not None else 'missing_support_metadata'}
                if effect is not None:
                    base.update(effect)
                    pairs.append(base)
                quartet_rows.append(base)
            if len(pairs) == 4:
                mixed = {'quartet_id': qid, 'area_id': area, 'arm': arm, 'column': col,
                         'layout_pair': 'layout_expectation',
                         'C': math.fsum(r['C'] for r in pairs)/4,
                         'D': math.fsum(r['D'] for r in pairs)/4,
                         'status': 'defined'}
                byarea[arm, col, area].append(mixed)
            else:
                mixed = {'quartet_id': qid, 'area_id': area, 'arm': arm, 'column': col,
                         'layout_pair': 'layout_expectation', 'C': None, 'D': None,
                         'status': 'incomplete_layout_pairings'}
            quartet_expectation.append(mixed)
    area_rows = []
    arm_area_ids = defaultdict(set)
    for q in cohort['quartets']:
        if 'primary' in q['strata']:
            arm_area_ids[q['arm']].add(q['area_id'])
    for arm in ARMS:
        for col in COLUMNS:
            for area in sorted(arm_area_ids[arm]):
                rr = byarea.get((arm, col, area), [])
                stats = mean_effect(rr)
                area_rows.append({'arm': arm, 'column': col, 'area_id': area,
                                  'quartets_expected': sum(q['arm'] == arm and q['area_id'] == area
                                                           and 'primary' in q['strata'] for q in cohort['quartets']),
                                  'quartets_available': len(rr), **stats})
    aggregate = []
    for arm in ARMS:
        for col in COLUMNS:
            rr = [r for r in area_rows if r['arm'] == arm and r['column'] == col]
            valid = [r for r in rr if r['C_over_D'] is not None]
            vals = [support[key, layout, col] for key in arm_capture_keys[arm] for layout in ('A', 'B')]
            known = [v['known'] for v in vals if v['known'] is not None]
            aggregate.append({'arm': arm, 'column': col,
                              'areas_expected': len(rr), 'areas_with_defined_D': len(valid),
                              'areas_undefined_D': [r['area_id'] for r in rr if r['C_over_D'] is None],
                              'area_equal_C_over_D': None if not valid else math.fsum(r['C_over_D'] for r in valid)/len(valid),
                              'area_equal_C': None if not valid else math.fsum(r['C'] for r in valid)/len(valid),
                              'area_equal_D': None if not valid else math.fsum(r['D'] for r in valid)/len(valid),
                              'capture_layout_support_count': len(vals),
                              'missing_support_metadata_count': len(vals)-len(known),
                              'known_directed_total': sum(known),
                              'unknown_directed_total': len(known)*POSSIBLE_PER_LAYOUT-sum(known),
                              'possible_directed_total': len(known)*POSSIBLE_PER_LAYOUT,
                              'support_fraction_min_max': None if not known else [min(known)/POSSIBLE_PER_LAYOUT,
                                                                                  max(known)/POSSIBLE_PER_LAYOUT],
                              'constant_support_fraction': len(known) == len(vals) and len(set(known)) <= 1,
                              'interpretation': 'descriptive availability recurrence; no uncertainty interval or landscape-value claim'})
    layout_support = [{'capture_key': key, 'provider': caps[key]['provider'],
                       'area_id': caps[key]['area_id'], 'layout': layout,
                       'columns': {col: support[key, layout, col] for col in COLUMNS}}
                      for key in sorted(caps) for layout in ('A', 'B')]
    return {'layout_support': layout_support, 'quartet_rows': quartet_rows,
            'quartet_layout_expectation': quartet_expectation,
            'area_rows': area_rows, 'aggregate': aggregate}


def self_test():
    effect = scalar_effect((.2, .4, .5, .1))
    assert math.isclose(effect['C'], -.08) and math.isclose(effect['D'], .1)
    assert scalar_effect((.2, None, .5, .1)) is None
    assert mean_effect([{'C': 0., 'D': 0.}])['D_status'] == 'zero_constant_or_unresolved'
    x = {'support': {'attention': {'directed_observations': 0, 'known_faces': 0, 'required_faces': 8}}}
    s = support_record(x, 'attention')
    assert s['fraction'] == 0 and s['unknown'] == 448 and s['status'] == 'incomplete_eight_face_value'
    assert support_record(x, 'touch_fraction')['fraction'] is None
    print(json.dumps({'status': 'passed', 'checks': 5}))


def main(out: Path):
    start = time.monotonic()
    if out.exists():
        raise FileExistsError(f'Support readout already exists: {out}')
    bindings = {}
    protocol = read_named(PROTOCOL, 2*1024**2, bindings)
    descriptor = json.loads(read_named(DESCRIPTORS, 20*1024**2, bindings))
    cohort = json.loads(read_named(COHORT, 2*1024**2, bindings))
    read_named(Path(__file__), 2*1024**2, bindings)
    if (not protocol or descriptor.get('schema') != 'ar_transfer_compact_descriptors/1'
            or cohort.get('status') != 'frozen' or len(cohort['captures']) != 354
            or len(cohort['quartets']) != 191):
        raise ValueError('Bound protocol, descriptor or cohort differs')
    result = analyze(cohort, descriptor)
    result.update({'schema': 'ar_transfer_support_recurrence/1',
                   'status': 'complete_descriptive', 'scope': 'primary frozen stratum, all three arms, all 15 relation support columns',
                   'metric': 'directed_observations/(8*56), separate from observed relation value',
                   'aggregation': 'four layout pairing C,D means per quartet; within-area C,D means; equal-area mean C/D among defined D',
                   'bindings': bindings, 'elapsed_seconds': time.monotonic()-start,
                   'limits': ['no uncertainty interval or significance test',
                              'shared captures and overlapping quartets are not independent observations',
                              'unavailable relations are not observed neutral categories']})
    raw = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    if len(raw) > 32*1024**2:
        raise ValueError('Support result exceeds 32 MiB output bound')
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix('.tmp')
    temp.write_bytes(raw); temp.replace(out)
    print(json.dumps({'status': result['status'], 'bytes': len(raw),
                      'capture_layouts': len(result['layout_support']),
                      'quartet_layout_rows': len(result['quartet_rows']),
                      'areas': len(result['area_rows']),
                      'seconds': result['elapsed_seconds']}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=('self-test', 'run'))
    ap.add_argument('--out', type=Path, default=OUTPUT)
    args = ap.parse_args()
    self_test() if args.command == 'self-test' else main(args.out)
