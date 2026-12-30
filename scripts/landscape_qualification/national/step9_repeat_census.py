#!/usr/bin/env python3
"""Outcome-blind postcollection population census for the fixed Step 9 anchors.

Run after collection stops. Reads bounded compact per-task metadata, not raw HTTP
bodies, images, features, or model outcomes. Retains failures in the support table.
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import math
import sys
from pathlib import Path

from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step9_repeat_discovery import pair, date_interval, bound, put, EXPOSED  # noqa: E402

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
DISCOVERY = BASE / 'step9_repeat_validation_20261230/discovery'
COLLECTION = DISCOVERY / 'collection'
MAX_SOURCE_BYTES = 64 << 20


def native_date(value):
    if value is None:
        return {'value': None, 'precision': 'missing'}
    v = str(value)
    if len(v) == 7 and v[4] == '-':
        return {'value': v, 'precision': 'month'}
    if len(v) == 10 and v[4] == '-' and v[7] == '-':
        return {'value': v, 'precision': 'day'}
    if 'T' in v or ' ' in v:
        # A naive clock reading has no verified timezone. Day is its conservative
        # interval for certain-gap classification; raw string remains separately.
        if v.endswith('Z') or '+' in v[10:] or '-' in v[10:]:
            return {'value': v.replace(' ', 'T'), 'precision': 'instant'}
        return {'value': v[:10], 'precision': 'day', 'native_value': v,
                'precision_note': 'clock present, timezone unverified'}
    return {'value': v, 'precision': 'source-string'}


def normalize(q, provider, seed, prior, source_path):
    pid = str(q.get('provider_id') or q.get('id'))
    key = provider + ':' + pid
    pos = q.get('position_checks') or {}
    if (not pos.get('eligible_position') or not pos.get('inside_requested_STL_type') or
        pos.get('STL_type_ids_covering') != [int(seed['stl_type'])] or
        (q.get('stl_type') is not None and int(q['stl_type']) != int(seed['stl_type']))):
        return None, 'ineligible_actual_geography'
    e, n = float(pos['E']), float(pos['N'])
    d = math.hypot(e - seed['anchor_EN'][0], n - seed['anchor_EN'][1])
    if d > 150:
        return None, 'outside_fixed_anchor_150m'
    if provider == 'google':
        date = q.get('capture_date') or {'value': None, 'precision': 'missing'}
        pano = q.get('panorama_verified') is True
        sequence = q.get('sequence_id')
        source_pano = 'exact_google_2to1_image_size'
        exact = True
    elif provider == 'apple':
        date = q.get('capture_date') or {'value': None, 'precision': 'missing'}
        pano = q.get('panorama_verified') is True
        sequence = None
        source_pano = 'Apple_Look_Around_panorama_record'
        exact = True
    else:
        date = native_date(q.get('captured_at'))
        pano = q.get('is_pano') is True
        sequence = q.get('sequence_id')
        source_pano = ('provider_explicit_full_sphere' if pano else
                       ('provider_explicit_not_full_sphere' if q.get('is_pano') is False else 'unknown'))
        exact = False
    return {'key': key, 'provider': provider, 'provider_id': pid,
            'E': e, 'N': n, 'lat': q.get('lat'), 'lon': q.get('lon'),
            'capture_date': date, 'stl_type': seed['stl_type'], 'anchor_ids': [seed['seed_id']],
            'area_ids': [seed['area_id']], 'distance_to_anchor_m': d,
            'actual_cell_20km': [math.floor(e / 20000), math.floor(n / 20000)],
            'anchor_cell_20km': [math.floor(seed['anchor_EN'][0] / 20000), math.floor(seed['anchor_EN'][1] / 20000)],
            'readout_geographic_exposure': 'unresolved_actual_cell_and_selection_audit',
            'panorama_verified': pano, 'panorama_evidence': source_pano,
            'position_checks': pos, 'exact_id_verified': exact,
            'sequence_id': sequence, 'campaign_id': None,
            'campaign_evidence': 'unknown; sequence is not campaign' if sequence else 'unknown',
            'prior_effect_exposed': key in prior, 'other_exposure': 'unknown',
            'source_record': str(source_path)}, None


def main():
    cache_path = DISCOVERY / 'cache_reuse.json'
    plan_path = DISCOVERY / 'missing_query_plan.json'
    files = sorted((COLLECTION / 'metadata').glob('*.json'))
    sources = [cache_path, plan_path, EXPOSED] + files
    sizes = {str(p): p.stat().st_size for p in sources}
    if sum(sizes.values()) > MAX_SOURCE_BYTES:
        raise RuntimeError('named compact collection metadata exceeds 64 MiB: ' +
                           json.dumps({'total_bytes': sum(sizes.values()), 'largest': sorted(sizes.items(), key=lambda x: -x[1])[:6]}))
    cache = json.loads(cache_path.read_text())
    plan = json.loads(plan_path.read_text())
    if plan['cache_reuse_sha256'] != bound(cache_path)['sha256']:
        raise RuntimeError('cache/plan identity changed')
    anchors = {q['seed_id']: q for q in cache['anchors']}
    prior = set(json.loads(EXPOSED.read_text())['capture_keys'])
    rejection = collections.Counter()
    observations = {}
    for original in cache['observations']:
        q = dict(original)
        pos = q.get('position_checks') or {}
        if (not pos.get('eligible_position') or not pos.get('inside_requested_STL_type') or
            pos.get('STL_type_ids_covering') != [int(q['stl_type'])]):
            rejection[(q['provider'], 'cached_actual_geography_unverified')] += 1
            continue
        q['actual_cell_20km'] = [math.floor(q['E'] / 20000), math.floor(q['N'] / 20000)]
        q['readout_geographic_exposure'] = 'unresolved_actual_cell_and_selection_audit'
        observations[q['key']] = q
    for q in observations.values():
        q['area_ids'] = sorted({anchors[s]['area_id'] for s in q['anchor_ids']})
        q['other_exposure'] = 'unknown'
    tasks = []
    conflicts = []
    for path in files:
        task = json.loads(path.read_text())
        provider = task['provider']
        tasks.append({'task': task['task'], 'provider': provider, 'status': task['status'],
                      'seed_ids': task['seed_ids'],
                      'requested_id': task.get('requested_id'),
                      'request_attempts_delta': task.get('request_attempts_delta', 0),
                      'response_bytes_delta': task.get('response_bytes_delta', 0),
                      'record_count': len(task.get('records', []))})
        for raw in task.get('records', []):
            for sid in task['seed_ids']:
                if sid not in anchors:
                    raise RuntimeError('collection task outside frozen frame: ' + sid)
                q, reason = normalize(raw, provider, anchors[sid], prior, path)
                if q is None:
                    rejection[(provider, reason)] += 1
                    continue
                old = observations.get(q['key'])
                if old:
                    if math.hypot(old['E'] - q['E'], old['N'] - q['N']) > .1 or old['capture_date'] != q['capture_date']:
                        conflicts.append({'key': q['key'], 'old_source': old.get('source_record'), 'new_source': str(path)})
                        continue
                    old['anchor_ids'] = sorted(set(old['anchor_ids']) | {sid})
                    old['area_ids'] = sorted(set(old['area_ids']) | {anchors[sid]['area_id']})
                    old['distance_to_anchor_m'] = min(old['distance_to_anchor_m'], q['distance_to_anchor_m'])
                    if old.get('sequence_id') is None and q.get('sequence_id') is not None:
                        old['sequence_id'] = q['sequence_id']
                else:
                    observations[q['key']] = q
    conflicted_keys = {q['key'] for q in conflicts}
    for key in conflicted_keys:
        observations.pop(key, None)
    # Area/type comparisons use a spatial index and only genuine panoramic
    # captures with nonoverlapping recorded date intervals.
    by_area = collections.defaultdict(list)
    for q in observations.values():
        if q['panorama_verified']:
            for area_id in q['area_ids']:
                by_area[area_id].append(q)
    repeat = []
    for area_id, members in sorted(by_area.items()):
        if len(members) < 2:
            continue
        tree = cKDTree([(q['E'], q['N']) for q in members])
        for i, j in sorted(tree.query_pairs(10.0)):
            a, b = members[i], members[j]
            result = pair(a, b)
            if result is None or result['conservative_min_gap_days'] <= 0:
                continue
            result['area_id'] = area_id
            result['stl_type'] = a['stl_type']
            result['provider_pair'] = sorted([a['provider'], b['provider']])
            result['same_provider'] = a['provider'] == b['provider']
            result['date_month_pair'] = sorted([a['capture_date']['value'][:7], b['capture_date']['value'][:7]])
            result['midpoint_EN'] = [(a['E'] + b['E']) / 2, (a['N'] + b['N']) / 2]
            result['offset_bin'] = '0-3m' if result['distance_m'] <= 3 else ('>3-5m' if result['distance_m'] <= 5 else '>5-10m')
            result['sequence_relation'] = ('same' if a['sequence_id'] == b['sequence_id'] else 'distinct') if (
                result['same_provider'] and a.get('sequence_id') and b.get('sequence_id')) else 'unknown'
            result['campaign_relation'] = 'unknown'
            repeat.append(result)
    repeat.sort(key=lambda q: (q['area_id'], q['distance_m'], q['a'], q['b']))
    # Two-place pairing: same type, provider, year/month visits, disjoint captures.
    # The two distance bands are separate; no all-pairs geographic matrix.
    quartets = []
    def date_key(obs, month_only):
        d = obs['capture_date']
        return d['value'][:7] if month_only or d['precision'] == 'month' else d['value'][:10]
    def ordered_visits(row):
        """Return the two disjoint same-place captures in calendar order."""
        endpoints = [observations[row['a']], observations[row['b']]]
        endpoints.sort(key=lambda q: (date_interval(q['capture_date'])[0],
                                      date_interval(q['capture_date'])[1], q['key']))
        return [q['key'] for q in endpoints]
    for policy, month_only in (('source_precision', False), ('calendar_month_proxy_sensitivity', True)):
      grouped = collections.defaultdict(list)
      for r in repeat:
        if r['arm'] not in ('primary_same_month_long_gap', 'other_month_long_gap') or not r['same_provider']:
            continue
        a, b = observations[r['a']], observations[r['b']]
        dates = tuple(sorted((date_key(a, month_only), date_key(b, month_only))))
        grouped[(r['arm'], r['stl_type'], r['provider_pair'][0], dates, r['area_id'])].append(r)
      for (arm, typ, provider, dates, area_id), rows in sorted(grouped.items()):
        if len(rows) < 2:
            continue
        tree = cKDTree([r['midpoint_EN'] for r in rows])
        for i, j in sorted(tree.query_pairs(2000.0)):
            a, b = rows[i], rows[j]
            if len({a['a'], a['b'], b['a'], b['b']}) != 4:
                continue
            d = math.dist(a['midpoint_EN'], b['midpoint_EN'])
            band = 'primary_100_500m' if 100 <= d <= 500 else ('sensitivity_500_2000m' if 500 < d <= 2000 else None)
            if band is None:
                continue
            a_visits, b_visits = ordered_visits(a), ordered_visits(b)
            quartets.append({'area_id': area_id, 'stl_type': typ, 'provider': provider,
                             'temporal_arm': arm,
                             'shared_visit_date_pair': list(dates), 'matching_policy': policy,
                             'shared_year_month_pair': list(a['date_month_pair']), 'place_pair_distance_m': d,
                             'band': band, 'place_a_pair': a_visits, 'place_b_pair': b_visits,
                             'visit_order': 'early_then_late_by_nonoverlapping_native_date_interval',
                             'same_place_offsets_m': [a['distance_m'], b['distance_m']],
                             'acquisition_tier': 'provider_date_matched_conditional',
                             'campaign_cancellation_verified': False,
                             'prior_effect_exposed_count': a['prior_effect_exposed_count'] + b['prior_effect_exposed_count']})
    arm_rank = {'primary_same_month_long_gap': 0, 'other_month_long_gap': 1}
    policy_rank = {'source_precision': 0, 'calendar_month_proxy_sensitivity': 1}
    band_rank = {'primary_100_500m': 0, 'sensitivity_500_2000m': 1}
    quartets.sort(key=lambda q: (arm_rank[q['temporal_arm']], policy_rank[q['matching_policy']],
                                 band_rank[q['band']], q['area_id'],
                                 sum(q['same_place_offsets_m']), max(q['same_place_offsets_m']),
                                 q['place_pair_distance_m'], q['place_a_pair'], q['place_b_pair']))
    provider_status = collections.Counter((q['provider'], q['status']) for q in tasks)
    attempted_provider_tasks = {q['task'] for q in tasks}
    planned_provider_tasks = {q['provider'] + '_' + q['seed_id']: q
                              for q in plan['missing_anchor_provider_lookups']}
    unattempted_provider = [q for task_id, q in sorted(planned_provider_tasks.items())
                            if task_id not in attempted_provider_tasks]
    attempted_google_ids = {q['requested_id'] for q in tasks if q['provider'] == 'google' and q.get('requested_id')}
    unattempted_google_ids = [q['provider_id'] for q in plan['google']['missing_exact_ids']
                              if q['provider_id'] not in attempted_google_ids]
    cached_exact_google = {q['provider_id'] for q in cache['observations'] if q['provider'] == 'google' and q.get('exact_id_verified')}
    google_rechecked = sorted({q['task'] for q in tasks if q['provider'] == 'google'
                               and q.get('requested_id') in cached_exact_google})
    google_quartet_ids = sorted({key for q in quartets if q['provider'] == 'google'
                                 for key in q['place_a_pair'] + q['place_b_pair']})
    area_support = []
    for area in cache['areas']:
        aid = area['area_id']
        obs_area = [q for q in observations.values() if aid in q['area_ids']]
        pairs_area = [q for q in repeat if q['area_id'] == aid]
        quartets_area = [q for q in quartets if q['area_id'] == aid]
        task_area = [q for q in tasks if set(q['seed_ids']) & set(area['anchor_ids'])]
        unattempted_area = [q for q in unattempted_provider if q['seed_id'] in area['anchor_ids']]
        area_support.append({'area_id': aid, 'stl_type': area['stl_type'],
            'anchor_ids': area['anchor_ids'], 'cell_20km': area['cell_20km'],
            'observation_by_provider': dict(collections.Counter(q['provider'] for q in obs_area)),
            'verified_panorama_by_provider': dict(collections.Counter(q['provider'] for q in obs_area if q['panorama_verified'])),
            'same_place_pairs_by_arm': dict(collections.Counter(q['arm'] for q in pairs_area)),
            'quartets_by_arm_policy_band_provider': dict(collections.Counter(q['temporal_arm'] + ':' + q['matching_policy'] + ':' + q['band'] + ':' + q['provider'] for q in quartets_area)),
            'provider_task_status': dict(collections.Counter(q['provider'] + ':' + q['status'] for q in task_area))})
        area_support[-1]['planned_provider_lookups_not_attempted'] = dict(collections.Counter(q['provider'] for q in unattempted_area))
    support = {'schema': 'step9_repeat_metadata_support_census_v1', 'generated_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
               'stage': 'metadata_only_pre_image_review', 'allocation': cache['allocation'],
               'census_script': bound(__file__),
               'cache': bound(cache_path), 'plan': bound(plan_path),
               'collection_summary': bound(COLLECTION / 'summary.json') if (COLLECTION / 'summary.json').exists() else None,
               'source_read_bytes': sum(sizes.values()), 'source_read_limit_bytes': MAX_SOURCE_BYTES,
               'task_status_by_provider': {p: {s: n for (pp, s), n in provider_status.items() if pp == p}
                                           for p in sorted({p for p, _ in provider_status})},
               'task_count': len(tasks), 'tasks': tasks,
               'planned_provider_lookup_count': len(planned_provider_tasks),
               'planned_provider_lookups_not_attempted': unattempted_provider,
               'planned_google_by_id_count': plan['google']['missing_exact_id_count'],
               'planned_google_ids_not_attempted': unattempted_google_ids,
               'google_cached_exact_ids_rechecked_count': len(google_rechecked),
               'google_cached_exact_recheck_tasks': google_rechecked,
               'google_exact_candidate_keys_in_quartets': google_quartet_ids,
               'area_support': area_support,
               'rejected_actual_points': {f'{p}:{reason}': n for (p, reason), n in sorted(rejection.items())},
               'metadata_conflicts': conflicts,
               'conflicted_ids_excluded_from_analysis': sorted(conflicted_keys),
               'observation_counts_by_provider': dict(collections.Counter(q['provider'] for q in observations.values())),
               'verified_panorama_counts_by_provider': dict(collections.Counter(q['provider'] for q in observations.values() if q['panorama_verified'])),
               'same_place_pairs_by_arm_provider': dict(collections.Counter(r['arm'] + ':' + '+'.join(r['provider_pair']) for r in repeat)),
               'primary_same_provider_pair_count': sum(r['arm'] == 'primary_same_month_long_gap' and r['same_provider'] for r in repeat),
               'quartets_by_arm_policy_band_provider': dict(collections.Counter(q['temporal_arm'] + ':' + q['matching_policy'] + ':' + q['band'] + ':' + q['provider'] for q in quartets)),
               'quartet_area_count': len({q['area_id'] for q in quartets}),
               'verified_shared_campaign_quartets': 0,
               'limitations': ['No image eligibility or feature outcomes evaluated.',
                               'Shared provider/year-month is not verified campaign cancellation.',
                               'Backbone/dictionary/readout exposure remains separately unresolved.',
                               'Overlap and dependency graph must be frozen before inference.']}
    # Keep the exact metadata manifest for downstream image eligibility review.
    obs_path = DISCOVERY / 'normalized_observations.jsonl'
    with obs_path.open('w') as f:
        for q in sorted(observations.values(), key=lambda z: z['key']):
            f.write(json.dumps(q, sort_keys=True, allow_nan=False) + '\n')
    pair_path = DISCOVERY / 'same_place_pairs.jsonl'
    with pair_path.open('w') as f:
        for q in repeat:
            f.write(json.dumps(q, sort_keys=True, allow_nan=False) + '\n')
    quartet_path = DISCOVERY / 'candidate_quartets.jsonl'
    with quartet_path.open('w') as f:
        for q in quartets:
            f.write(json.dumps(q, sort_keys=True, allow_nan=False) + '\n')
    support['output_bindings'] = [bound(p) for p in (obs_path, pair_path, quartet_path)]
    put('support_census.json', support)
    print(json.dumps({'task_count': len(tasks), 'observations': len(observations),
                      'same_place_pairs': len(repeat), 'quartets': len(quartets),
                      'quartets_by_arm_policy_band_provider': support['quartets_by_arm_policy_band_provider'],
                      'support': str(DISCOVERY / 'support_census.json')}))


if __name__ == '__main__':
    main()
