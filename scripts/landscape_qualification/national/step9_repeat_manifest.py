#!/usr/bin/env python3
"""Bind blind image decisions and the independently checked repeat population.

Run eligibility, the measurement adapter's plan, then analysis. No image or
feature values are read, and existing differing manifests are never replaced.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/step9_repeat_validation_20261230')


def binding(path):
    raw = path.read_bytes()
    return {'path': str(path), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def read(name):
    p = ROOT/name
    if p.stat().st_size > 16*1024**2:
        raise ValueError(f'Named metadata file exceeds 16 MiB: {p}')
    return json.loads(p.read_text())


def lines(name):
    p = ROOT/name
    if p.stat().st_size > 16*1024**2:
        raise ValueError(f'Named metadata file exceeds 16 MiB: {p}')
    return [json.loads(x) for x in p.read_text().splitlines() if x]


def save(name, value):
    p = ROOT/name
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if json.loads(p.read_text()) != value:
            raise RuntimeError(f'Frozen manifest differs: {p}')
        return
    p.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    print(p, binding(p)['sha256'])


def eligibility():
    selection = read('images/image_selection_plan.json')
    assembly = {x['key']: x for x in read('images/assembly_index.json')['records']}
    decisions = read('images/visual_review.json')['records']
    reviewed = {x['key']: x for x in decisions}
    assert len(reviewed) == len(decisions), 'Duplicate visual decisions'
    assert set(reviewed) == {x['key'] for x in selection['captures']}, 'Unreviewed capture'
    captures = []
    for chosen in selection['captures']:
        key = chosen['key']
        a, d = assembly[key], reviewed[key]
        assert a['status'] == 'complete', key
        assert a['native_assembly'] == d['native_assembly'], key
        assert d['new_feature_outcomes_read'] is False
        assert d['decision'] in ('eligible_exterior', 'excluded'), key
        captures.append({'key': key, 'source_file': a['native_assembly'],
                         'source_wh': a['native_dimensions'], 'needed_widths': [1024],
                         'eligibility': {'status': 'accepted' if d['decision'] == 'eligible_exterior' else 'rejected',
                                         'reason': d['reason']},
                         'metadata_record_binding': chosen['metadata_source'],
                         'exact_detail_wire': chosen['exact_detail_wire'],
                         'review_image': d['review_image']})
    save('images/eligibility_manifest.json', {
        'schema': 'step9_repeat_measure_manifest/1', 'captures': captures,
        'inputs': {n: binding(ROOT/n) for n in (
            'images/image_selection_plan.json', 'images/assembly_index.json',
            'images/visual_review.json', 'images/image_review_protocol.json')},
        'new_feature_outcomes_read': False})


def analysis():
    eligible = read('images/eligibility_manifest.json')
    accepted = {x['key'] for x in eligible['captures'] if x['eligibility']['status'] == 'accepted'}
    observations = {x['key']: x for x in lines('discovery/normalized_observations.jsonl')}
    pair_rows = lines('discovery/same_place_pairs.jsonl')
    pair_index = {(x['area_id'], frozenset((x['a'], x['b']))): x for x in pair_rows}
    quartets = [x for x in lines('discovery/candidate_quartets.jsonl')
                if x['provider'] == 'google' and x['matching_policy'] == 'source_precision'
                and x['band'] == 'primary_100_500m'
                and set(x['place_a_pair']+x['place_b_pair']) <= accepted]
    assert quartets
    # Conservative dependencies span both temporal arms: shared captures or
    # actual 5 km cells connect areas. No effective-sample-size claim is made.
    parent = {k: k for k in accepted}
    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a,b)] = min(a,b)
    by_cell = {}
    for k in sorted(accepted):
        o = observations[k]
        cell = (int(o['E']//5000), int(o['N']//5000))
        if cell in by_cell: union(k, by_cell[cell])
        else: by_cell[cell] = k
    for q in quartets:
        keys = q['place_a_pair']+q['place_b_pair']
        for k in keys[1:]: union(keys[0],k)
    labels = {p: f'dependency_{i+1:02d}' for i,p in enumerate(sorted({find(k) for k in accepted}))}
    grouped = defaultdict(dict)
    counts = defaultdict(int)
    arms = {'primary_same_month_long_gap': 'primary_season_matched', 'other_month_long_gap': 'other_month'}
    for q in quartets:
        group = (q['temporal_arm'],q['area_id'],q['stl_type'],q['provider'],tuple(q['shared_visit_date_pair']))
        counts[group] += 1
        for keys in (q['place_a_pair'],q['place_b_pair']):
            early, late = keys
            p = pair_index[(q['area_id'],frozenset(keys))]
            assert observations[early]['capture_date']['value'] < observations[late]['capture_date']['value']
            assert 0 <= p['distance_m'] <= 10
            pair_id = hashlib.sha256((early+'|'+late).encode()).hexdigest()[:24]
            grouped[group][pair_id] = {
                'pair_id': pair_id, 'place_id': pair_id, 'early_key': early, 'late_key': late,
                'midpoint_EN': p['midpoint_EN'], 'offset_m': p['distance_m'],
                'dependency_group': labels[find(early)]}
    strata = []
    for group, pairs in sorted(grouped.items()):
        arm, area, stl, provider, dates = group
        strata.append({'stratum_id': '|'.join((arms[arm],area,provider,*dates)),
                       'arm': arms[arm], 'area_id': area, 'stl_type': stl,
                       'provider': provider, 'ordered_datepair': '|'.join(dates), 'width': 1024,
                       'expected_all_quartets': counts[group],
                       'repeat_pairs': [pairs[k] for k in sorted(pairs)]})
    save('analysis/input_manifest.json', {
        'schema': 'step9_repeat_analysis_manifest/1', 'strata': strata,
        'protocol_sha256': read('protocol_binding.json')['sha256'],
        'measurement_plan_sha256': binding(ROOT/'measurement/plan.json')['sha256'],
        'eligibility_manifest_sha256': binding(ROOT/'images/eligibility_manifest.json')['sha256'],
        'inputs': {n: binding(ROOT/n) for n in (
            'discovery/normalized_observations.jsonl', 'discovery/same_place_pairs.jsonl',
            'discovery/candidate_quartets.jsonl', 'population/independent_collection_check.json',
            'protocol_binding.json')},
        'dependency_rule': 'Connected shared captures and actual 5km cells across arms; no effective N',
        'new_feature_outcomes_read': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=('eligibility','analysis'))
    args = parser.parse_args()
    eligibility() if args.operation == 'eligibility' else analysis()
