#!/usr/bin/env python3
"""Independent metadata replay and prior-catalog exposure account.

Does not import discovery/collector/census code, read imagery or model outputs,
or certify unknown project/pretraining exposure. Geographic joins use a tree.
"""
from __future__ import annotations

import argparse
import calendar
import collections
import datetime as dt
import hashlib
import json
import math
import time
from pathlib import Path

from scipy.spatial import cKDTree


def interval(record):
    value, precision = record.get('value'), record.get('precision')
    if not value:
        return None
    if precision == 'month':
        y, m = (int(x) for x in value.split('-'))
        start = dt.datetime(y, m, 1, tzinfo=dt.timezone.utc)
        finish = start + dt.timedelta(days=calendar.monthrange(y, m)[1], microseconds=-1)
    elif precision == 'day':
        start = dt.datetime.fromisoformat(value).replace(tzinfo=dt.timezone.utc)
        finish = start + dt.timedelta(days=1, microseconds=-1)
    elif precision == 'instant':
        start = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
        if start.tzinfo is None:
            raise ValueError('Instant has no timezone')
        finish = start
    else:
        return None
    return start.timestamp(), finish.timestamp()


def pair_key(area, a, b):
    return area, *sorted((a, b))


def quartet_key(q):
    pairs = sorted((tuple(sorted(q['place_a_pair'])), tuple(sorted(q['place_b_pair']))))
    return (q['area_id'], q['temporal_arm'], q['matching_policy'], q['band'],
            q['provider'], tuple(q['shared_visit_date_pair']), *pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--discovery', type=Path, required=True)
    parser.add_argument('--prior-catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    files = [args.discovery / x for x in ('normalized_observations.jsonl',
             'same_place_pairs.jsonl', 'candidate_quartets.jsonl')]
    files.append(args.prior_catalog)
    sizes = {str(p): p.stat().st_size for p in files}
    if sum(sizes.values()) > 128 * 2**20:
        raise RuntimeError('Named input files exceed 128 MiB review forecast; assess before reading')
    bindings = []
    data = []
    for p in files:
        raw = p.read_bytes()
        bindings.append({'path': str(p), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()})
        data.append(json.loads(raw) if p == args.prior_catalog else
                    [json.loads(line) for line in raw.splitlines()])
    records, saved_pairs, saved_quartets, prior = data
    by_id = {q['key']: q for q in records}
    errors = []
    if len(by_id) != len(records):
        errors.append('duplicate normalized provider key')
    by_area = collections.defaultdict(list)
    for q in records:
        position = q['position_checks']
        if not (position['eligible_position'] and position['inside_requested_STL_type']
                and position['STL_type_ids_covering'] == [int(q['stl_type'])]):
            errors.append('ineligible geography: ' + q['key'])
        if q['actual_cell_20km'] != [math.floor(q['E']/20000), math.floor(q['N']/20000)]:
            errors.append('wrong actual cell: ' + q['key'])
        if q['panorama_verified']:
            for area in q['area_ids']:
                by_area[area].append(q)
    expected_pairs = {}
    for area, members in by_area.items():
        tree = cKDTree([(q['E'], q['N']) for q in members])
        for i, j in tree.query_pairs(10):
            a, b = members[i], members[j]
            ai, bi = interval(a['capture_date']), interval(b['capture_date'])
            if ai is None or bi is None:
                continue
            early, late = sorted((ai, bi))
            gap = (late[0] - early[1]) / 86400
            if gap <= 0:
                continue
            same_month = a['capture_date']['value'][5:7] == b['capture_date']['value'][5:7]
            arm = ('primary_same_month_long_gap' if same_month else 'other_month_long_gap') if gap >= 365 else 'short_or_uncertain_gap'
            expected_pairs[pair_key(area, a['key'], b['key'])] = {
                'a': a, 'b': b, 'gap': gap, 'arm': arm,
                'distance': math.hypot(a['E']-b['E'], a['N']-b['N']),
                'center': ((a['E']+b['E'])/2, (a['N']+b['N'])/2)}
    saved_pair_map = {pair_key(q['area_id'], q['a'], q['b']): q for q in saved_pairs}
    pair_missing = set(expected_pairs) - set(saved_pair_map)
    pair_extra = set(saved_pair_map) - set(expected_pairs)
    if len(saved_pair_map) != len(saved_pairs):
        errors.append('duplicate saved pairs')
    max_distance_error = max_gap_error = 0.0
    for key in set(expected_pairs) & set(saved_pair_map):
        want, got = expected_pairs[key], saved_pair_map[key]
        max_distance_error = max(max_distance_error, abs(want['distance']-got['distance_m']))
        max_gap_error = max(max_gap_error, abs(want['gap']-got['conservative_min_gap_days']))
        if want['arm'] != got['arm']:
            errors.append('incorrect temporal arm: ' + repr(key))
    expected_quartets = {}
    for policy in ('source_precision', 'calendar_month_proxy_sensitivity'):
        grouped = collections.defaultdict(list)
        for (area, _, _), p in expected_pairs.items():
            a, b = p['a'], p['b']
            if p['arm'] == 'short_or_uncertain_gap' or a['provider'] != b['provider']:
                continue
            def date_key(q):
                d = q['capture_date']
                return d['value'][:7] if policy == 'calendar_month_proxy_sensitivity' or d['precision'] == 'month' else d['value'][:10]
            dates = tuple(sorted((date_key(a), date_key(b))))
            grouped[(area, p['arm'], a['provider'], a['stl_type'], dates)].append(p)
        for (area, arm, provider, typ, dates), pairs in grouped.items():
            tree = cKDTree([p['center'] for p in pairs])
            for i, j in tree.query_pairs(2000):
                a, b = pairs[i], pairs[j]
                keys = {p[x]['key'] for p in (a, b) for x in ('a','b')}
                if len(keys) != 4:
                    continue
                distance = math.dist(a['center'], b['center'])
                if distance < 100:
                    continue
                band = 'primary_100_500m' if distance <= 500 else 'sensitivity_500_2000m'
                row = {'area_id': area, 'temporal_arm': arm, 'matching_policy': policy,
                       'band': band, 'provider': provider, 'shared_visit_date_pair': dates,
                       'place_a_pair': [a[x]['key'] for x in ('a','b')],
                       'place_b_pair': [b[x]['key'] for x in ('a','b')]}
                expected_quartets[quartet_key(row)] = distance
    saved_quartet_map = {quartet_key(q): q for q in saved_quartets}
    for q in saved_quartets:
        for name in ('place_a_pair', 'place_b_pair'):
            early, late = (by_id[key] for key in q[name])
            if interval(early['capture_date'])[0] >= interval(late['capture_date'])[0]:
                errors.append('quartet visits not early-to-late: ' + repr(quartet_key(q)))
    if len(saved_quartet_map) != len(saved_quartets):
        errors.append('duplicate saved quartet keys')
    quartet_missing = set(expected_quartets) - set(saved_quartet_map)
    quartet_extra = set(saved_quartet_map) - set(expected_quartets)
    quartet_distance_error = max((abs(expected_quartets[k] - saved_quartet_map[k]['place_pair_distance_m'])
                                 for k in set(expected_quartets) & set(saved_quartet_map)), default=0)
    prior_records = prior['captures']
    if isinstance(prior_records, dict):
        prior_records = list(prior_records.values())
    old_ids = {q['key'] for q in prior_records}
    old_cells = {(math.floor(q['E']/20000), math.floor(q['N']/20000)) for q in prior_records}
    tree = cKDTree([(q['E'], q['N']) for q in prior_records])
    candidate_ids = {key for q in saved_quartets for key in q['place_a_pair']+q['place_b_pair']}
    exposure = []
    for q in records:
        distance, index = tree.query([q['E'], q['N']], k=1)
        exposure.append({'key': q['key'], 'candidate_quartet_member': q['key'] in candidate_ids,
                         'prior_catalog_id_overlap': q['key'] in old_ids,
                         'prior_catalog_actual_20km_cell_overlap': tuple(q['actual_cell_20km']) in old_cells,
                         'nearest_prior_capture_distance_m': float(distance),
                         'nearest_prior_capture_key': prior_records[int(index)]['key'],
                         'other_project_and_pretraining_exposure': 'unresolved'})
    candidate_exposure = [q for q in exposure if q['candidate_quartet_member']]
    strata = collections.defaultdict(list)
    for q in saved_quartets:
        strata[(q['provider'], q['temporal_arm'], q['matching_policy'], q['band'])].append(q)
    support = []
    for stratum, rows in sorted(strata.items()):
        # Shared captures, observed sequence IDs, and actual 5 km cells link
        # dependencies. Unknown campaigns stay unknown; this is not effective N.
        parents = list(range(len(rows)))
        def find(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i
        owners = {}
        for i, q in enumerate(rows):
            for key in q['place_a_pair'] + q['place_b_pair']:
                obs = by_id[key]
                tokens = [('capture', key), ('cell5', math.floor(obs['E']/5000), math.floor(obs['N']/5000))]
                if obs.get('sequence_id'):
                    tokens.append(('sequence', obs['provider'], str(obs['sequence_id'])))
                for token in tokens:
                    if token in owners:
                        parents[find(i)] = find(owners[token])
                    else:
                        owners[token] = i
        captures = {key for q in rows for key in q['place_a_pair']+q['place_b_pair']}
        sizes_group = collections.Counter(find(i) for i in range(len(rows)))
        support.append({'provider': stratum[0], 'temporal_arm': stratum[1],
                        'matching_policy': stratum[2], 'band': stratum[3],
                        'quartets': len(rows), 'captures': len(captures),
                        'areas': len({q['area_id'] for q in rows}),
                        'stl_types': sorted({by_id[key]['stl_type'] for key in captures}),
                        'observed_dependency_components': len(sizes_group),
                        'quartets_per_component': sorted(sizes_group.values(), reverse=True),
                        'campaign_dependence': 'unresolved; counts are not effective sample sizes'})
    checks = {'missing_pairs': len(pair_missing), 'extra_pairs': len(pair_extra),
              'missing_quartets': len(quartet_missing), 'extra_quartets': len(quartet_extra),
              'max_pair_distance_error_m': max_distance_error,
              'max_gap_error_days': max_gap_error,
              'max_quartet_distance_error_m': quartet_distance_error,
              'other_errors': errors}
    passed = not (pair_missing or pair_extra or quartet_missing or quartet_extra or errors) and max_distance_error < 1e-8 and max_gap_error < 1e-8 and quartet_distance_error < 1e-8
    report = {'schema': 'step9_population_independent_check_v1', 'passed': passed,
              'generated_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'source_bindings': bindings, 'source_read_bytes': sum(sizes.values()),
              'wall_seconds': time.monotonic()-started,
              'observations': len(records), 'pairs': len(expected_pairs), 'quartets': len(expected_quartets),
              'checks': checks,
              'support_by_stratum': support,
              'candidate_exposure_summary': {
                  'captures': len(candidate_exposure),
                  'prior_catalog_id_overlap': sum(q['prior_catalog_id_overlap'] for q in candidate_exposure),
                  'prior_catalog_actual_20km_cell_overlap': sum(q['prior_catalog_actual_20km_cell_overlap'] for q in candidate_exposure),
                  'nearest_prior_distance_min_m': min((q['nearest_prior_capture_distance_m'] for q in candidate_exposure), default=None)},
              'exposure_rows': exposure,
              'interpretation': 'Metadata replay and selected-catalog geography audit only. Image eligibility, acquisition independence, and unknown exposure are not certified.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: report[k] for k in ('passed','observations','pairs','quartets','checks','candidate_exposure_summary','wall_seconds')}))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
