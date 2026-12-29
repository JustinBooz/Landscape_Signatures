#!/usr/bin/env python3
"""Outcome-blind 2–20 km Google contrasts from two saved exact-metadata waves.

This is a separate acquisition cohort. It never changes the three earlier
selections, requests imagery, or reads features. Global primary/supplement
allocation is left to the final combined adapter.
"""
from collections import defaultdict
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

from scipy.spatial import cKDTree


BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/panorama_repeat_expansion_20261229')
SOURCES = [
    (BASE / 'google/google_refs_r1/contrast_candidates.json',
     BASE / 'google/google_refs_r1/exact_quartet_handoff.json'),
    (BASE / 'google_fresh_r1/contrast_candidates.json',
     BASE / 'google_fresh_r1/exact_quartet_handoff.json'),
]
PREVIOUS = [
    BASE / 'google_batch1_selection.json',
    BASE / 'other_sources/apple_collection/primary1664/normalized_selection.json',
    BASE / 'google_batch2_selection.json',
]
FRAME = BASE / 'fresh_geographic_seeds.json'
EXPOSED = BASE / 'prior_effect_exposed_captures.json'
OUTPUT = BASE / 'google_batch3_saved_baselines_selection.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(path):
    return {'path': str(path.resolve()), 'sha256': sha(path)}


def min_month_gap(a, b):
    ay, am = map(int, a.split('-'))
    by, bm = map(int, b.split('-'))
    end_a = (dt.date(ay + 1, 1, 1) if am == 12 else dt.date(ay, am + 1, 1)) - dt.timedelta(days=1)
    return (dt.date(by, bm, 1) - end_a).days


def main():
    if OUTPUT.exists():
        raise SystemExit(f'Frozen output exists: {OUTPUT}')
    captures = {}
    pairs = []
    for candidate_path, handoff_path in SOURCES:
        candidates = json.loads(candidate_path.read_text())
        handoff = json.loads(handoff_path.read_text())
        for key, row in handoff['captures'].items():
            if key in captures and (row['E'], row['N'], row['capture_date']) != (
                captures[key]['E'], captures[key]['N'], captures[key]['capture_date']):
                raise ValueError(f'Conflicting exact metadata: {key}')
            captures[key] = row
        pairs.extend(candidates['all_repeat_pairs'])
    prior = [q for path in PREVIOUS for q in json.loads(path.read_text())['quartets']]
    prior_keys = {k for q in prior for k in q['keys']}
    exposure = set(json.loads(EXPOSED.read_text())['capture_keys'])
    prior_centres = [c for q in prior for c in q['place_centers_EN']]
    prior_tree = cKDTree(prior_centres)
    pilot_cells = {tuple(c) for c in json.loads(FRAME.read_text())['pilot_cells_5km']}

    # Exact own-metadata validation before sparse spatial pairing. Near/fresh
    # sources can report the same capture or repeat pair; collapse exact keys.
    available = {}
    rejected = defaultdict(int)
    for p in pairs:
        keys = ['google:' + p['a_id'], 'google:' + p['b_id']]
        if len(set(keys)) != 2 or any(k not in captures for k in keys):
            rejected['missing_or_duplicate_capture'] += 1
            continue
        if set(keys) & (prior_keys | exposure):
            rejected['prior_selected_or_scored_capture'] += 1
            continue
        a, b = (captures[k] for k in keys)
        if not all(r.get('eligible_position') and r.get('exact_id_verified') for r in (a, b)):
            rejected['ineligible_own_position'] += 1
            continue
        if a['stl_type'] != b['stl_type'] or a['stl_type'] != p['stl_type']:
            rejected['type_mismatch'] += 1
            continue
        ma, mb = [r['capture_date']['value'][:7] for r in (a, b)]
        if [ma, mb] != p['ordered_months'] or min_month_gap(ma, mb) < 365:
            rejected['date_or_gap'] += 1
            continue
        offset = math.dist((a['E'], a['N']), (b['E'], b['N']))
        center = [(a['E'] + b['E']) / 2, (a['N'] + b['N']) / 2]
        if offset > 10 or abs(offset-p['repeat_offset_m']) > 1e-4 or math.dist(center, p['midpoint_EN']) > 1e-4:
            rejected['repeat_geometry'] += 1
            continue
        if prior_tree.query(center)[0] < 20:
            rejected['prior_place_within_20m'] += 1
            continue
        if p['stratum'] != [p['stl_type'], ma, mb, 'google', 'standard64']:
            rejected['stratum_mismatch'] += 1
            continue
        available[tuple(keys)] = p

    by_stratum = defaultdict(list)
    for p in sorted(available.values(), key=lambda p: (
            p['repeat_offset_m'], p['stratum'], p['a_id'], p['b_id'])):
        by_stratum[tuple(p['stratum'])].append(p)
    places = []
    for _, rows in sorted(by_stratum.items()):
        # Greedy 20 m place de-duplication, matching the source procedure,
        # using a sparse radius query rather than an all-pairs matrix.
        tree = cKDTree([p['midpoint_EN'] for p in rows])
        kept = set()
        for i, p in enumerate(rows):
            if any(j in kept for j in tree.query_ball_point(p['midpoint_EN'], r=20-1e-8)):
                continue
            kept.add(i)
            places.append(p)

    strata = defaultdict(list)
    for p in places:
        strata[tuple(p['stratum'])].append(p)
    groups = defaultdict(list)
    candidate_count = 0
    for stratum, rows in sorted(strata.items()):
        if len(rows) < 2:
            continue
        tree = cKDTree([p['midpoint_EN'] for p in rows])
        for i, j in tree.query_pairs(r=20000.0):
            a, b = sorted((rows[i], rows[j]), key=lambda p: (p['a_id'], p['b_id']))
            d = math.dist(a['midpoint_EN'], b['midpoint_EN'])
            if not 2000 < d <= 20000:
                continue
            keys = ['google:' + p[k] for p in (a, b) for k in ('a_id', 'b_id')]
            if len(set(keys)) != 4:
                continue
            cells5 = sorted({(math.floor(x/5000), math.floor(y/5000)) for x, y in
                             (a['midpoint_EN'], b['midpoint_EN'])})
            cells20 = sorted({(math.floor(x/20000), math.floor(y/20000)) for x, y in
                              (a['midpoint_EN'], b['midpoint_EN'])})
            label = 'pilot_adjacent' if set(cells5) & pilot_cells else 'fresh_area'
            qid = hashlib.sha256('|'.join(keys).encode()).hexdigest()[:20]
            row = {'quartet_id': qid, 'keys': keys, 'provider': 'google', 'label': label,
                   'cells_5km': [list(x) for x in cells5], 'cells_20km': [list(x) for x in cells20],
                   'scale': '2000_20000m', 'stl_type': a['stl_type'],
                   'datepair': a['ordered_months'], 'source_stratum': a['stratum'],
                   'place_centers_EN': [a['midpoint_EN'], b['midpoint_EN']],
                   'distance_m': d, 'repeat_offsets_m': [a['repeat_offset_m'], b['repeat_offset_m']],
                   'gap_days': [a['gap_days'], b['gap_days']],
                   'same_calendar_month': a['same_calendar_month'],
                   'allocation': 'pending_global_allocation'}
            group = (label, tuple(cells20), a['stl_type'], tuple(a['ordered_months']))
            groups[group].append(row)
            candidate_count += 1

    # Fresh geographic groups first; hash order within each class avoids STL,
    # month and coordinate order preferences. Within a group, larger baseline
    # distance precedes repeat-offset/ID ties. One edge per group per round.
    for rows in groups.values():
        rows.sort(key=lambda q: (-q['distance_m'], max(q['repeat_offsets_m']), q['keys']))
    order = sorted(groups, key=lambda g: (
        g[0] != 'fresh_area', hashlib.sha256(('saved-baseline-allocation-20261229' + repr(g)).encode()).hexdigest()))
    selected = []
    used_keys = set(prior_keys)
    used_centres = list(prior_centres)
    selected_tree = cKDTree(used_centres)
    cursor = defaultdict(int)
    while True:
        progress = False
        for g in order:
            rows = groups[g]
            while cursor[g] < len(rows):
                q = rows[cursor[g]]
                cursor[g] += 1
                if set(q['keys']) & used_keys:
                    continue
                if any(selected_tree.query(c)[0] < 20 for c in q['place_centers_EN']):
                    continue
                selected.append(q)
                used_keys.update(q['keys'])
                used_centres.extend(q['place_centers_EN'])
                selected_tree = cKDTree(used_centres)
                progress = True
                break
        if not progress:
            break
    chosen = {k: captures[k] for q in selected for k in q['keys']}
    paths = [p for pair in SOURCES for p in pair] + PREVIOUS + [FRAME, EXPOSED]
    out = {'schema': 'panorama_expansion_frozen_saved_baselines_v1',
           'description': 'Exact saved-metadata 2–20 km contrasts; no new HTTP, imagery, features or effects.',
           'quartets': selected, 'captures': chosen,
           'counts': {'source_repeat_pairs': len(pairs), 'unique_available_repeat_pairs': len(available),
                      'dedup_available_places': len(places), 'sparse_candidate_edges_2_20km': candidate_count,
                      'selected_quartets': len(selected), 'selected_captures': len(chosen),
                      'fresh_area': sum(q['label'] == 'fresh_area' for q in selected),
                      'geographic_5km_cells': len({tuple(c) for q in selected for c in q['cells_5km']}),
                      'geographic_20km_cells': len({tuple(c) for q in selected for c in q['cells_20km']}),
                      'STL_types': len({q['stl_type'] for q in selected})},
           'rejected_repeat_pair_counts': dict(rejected),
           'prior_selection_quartets': len(prior), 'prior_selection_captures': len(prior_keys),
           'selection_source': bind(Path(__file__)), 'bindings': [bind(p) for p in paths],
           'prior_scored_captures_excluded': True, 'new_effects_read': False,
           'global_allocation_pending': True}
    OUTPUT.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'output': str(OUTPUT), 'sha256': sha(OUTPUT), 'counts': out['counts']}))


if __name__ == '__main__':
    main()
