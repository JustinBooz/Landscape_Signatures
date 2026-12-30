#!/usr/bin/env python3
"""Construct Task 9 metadata-only, capture-disjoint repeat and control cohorts.

The frozen input roster is qualified engineering support, not an outcome. This
script reads no image pixels or family features. It reports population loss and
control feasibility at predeclared geography thresholds for design freezing.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path

import networkx as nx


INPUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task9_family_qualification_20261230')
OUTPUT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/task9_matched_experiment_20261230/cohort')
THRESHOLDS_M = (50, 100, 250)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def edge_key(p: dict) -> tuple:
    return (round(p['distance_m'], 12), min(p['id_a'], p['id_b']), max(p['id_a'], p['id_b']))


def seq_key(p: dict) -> tuple[int, int]:
    return tuple(sorted((p['seq_a'], p['seq_b'])))


def dist(a: dict, b: dict) -> float:
    return math.hypot(a['capture_e'] - b['capture_e'], a['capture_n'] - b['capture_n'])


def match_repeats(pairs: list[dict]) -> tuple[list[dict], dict]:
    grouped = collections.defaultdict(list)
    for p in pairs:
        grouped[seq_key(p)].append(p)
    local = []
    local_counts = []
    for key, edges in sorted(grouped.items()):
        graph = nx.Graph()
        by_ends = {}
        for i, p in enumerate(sorted(edges, key=edge_key)):
            a, b = sorted((p['id_a'], p['id_b']))
            # Integral weights make maximum cardinality exact and break distance
            # ties deterministically without affecting the 1 mm distance rank.
            weight = 10**15 - round(p['distance_m'] * 1000) * 10**6 - i
            graph.add_edge(a, b, weight=weight)
            by_ends[(a, b)] = p
        chosen = [by_ends[tuple(sorted(ab))] for ab in nx.max_weight_matching(graph, maxcardinality=True)]
        local.extend(chosen)
        local_counts.append({'sequence_pair': list(key), 'candidate_edges': len(edges), 'local_matched': len(chosen)})
    used = set()
    global_chosen = []
    for p in sorted(local, key=edge_key):
        if p['id_a'] not in used and p['id_b'] not in used:
            global_chosen.append(p)
            used.update((p['id_a'], p['id_b']))
    return global_chosen, {'by_sequence_pair': local_counts, 'local_matched': len(local),
                           'global_overlap_removed': len(local) - len(global_chosen)}


def oriented(p: dict, captures: dict[int, dict]) -> tuple[int, int]:
    if p['seq_a'] < p['seq_b']:
        return p['id_a'], p['id_b']
    return p['id_b'], p['id_a']


def midpoint(p: dict, captures: dict[int, dict]) -> tuple[float, float]:
    a, b = captures[p['id_a']], captures[p['id_b']]
    return ((a['capture_e'] + b['capture_e']) / 2,
            (a['capture_n'] + b['capture_n']) / 2)


def separated_repeats(repeats: list[dict], captures: dict[int, dict], spacing_m: float = 20) -> tuple[list[dict], int]:
    retained = []
    for p in sorted(repeats, key=edge_key):
        m = midpoint(p, captures)
        if all(math.dist(m, midpoint(q, captures)) >= spacing_m for q in retained):
            retained.append(p)
    return retained, len(repeats) - len(retained)


def comparison_edges(repeats: list[dict], captures: dict[int, dict], threshold: int) -> list[dict]:
    grouped = collections.defaultdict(list)
    for p in repeats:
        grouped[seq_key(p)].append(p)
    edges = []
    for key, group in sorted(grouped.items()):
        group = sorted(group, key=edge_key)
        for i, p in enumerate(group):
            ai, bi = oriented(p, captures)
            for q in group[i + 1:]:
                aj, bj = oriented(q, captures)
                da, db = dist(captures[ai], captures[aj]), dist(captures[bi], captures[bj])
                dc1, dc2 = dist(captures[ai], captures[bj]), dist(captures[aj], captures[bi])
                dm = math.dist(midpoint(p, captures), midpoint(q, captures))
                if min(da, db, dc1, dc2, dm) < threshold:
                    continue
                ma, mb = midpoint(p, captures), midpoint(q, captures)
                edges.append({'sequence_pair': list(key), 'creator_id': p['creator_id'],
                              'place_i': {'a': ai, 'b': bi}, 'place_j': {'a': aj, 'b': bj},
                              'other_place_controls': [[ai, bj], [aj, bi]],
                              'same_sequence_a_m': da, 'same_sequence_b_m': db,
                              'cross_distances_m': [dc1, dc2], 'midpoint_distance_m': dm,
                              'block_i_500m': [math.floor(ma[0] / 500), math.floor(ma[1] / 500)],
                              'block_j_500m': [math.floor(mb[0] / 500), math.floor(mb[1] / 500)]})
    annotate_dependence(edges, captures)
    weight_edges(edges)
    return edges


def weight_edges(edges: list[dict]) -> None:
    per_pair = collections.Counter(tuple(e['sequence_pair']) for e in edges)
    per_creator_pairs = collections.defaultdict(set)
    for e in edges:
        per_creator_pairs[e['creator_id']].add(tuple(e['sequence_pair']))
    for e in edges:
        e['weight_equal_sequence_pair'] = 1 / per_pair[tuple(e['sequence_pair'])]
        e['weight_equal_creator_and_sequence_pair'] = 1 / (len(per_creator_pairs) * len(per_creator_pairs[e['creator_id']]) * per_pair[tuple(e['sequence_pair'])])


def annotate_dependence(edges: list[dict], captures: dict[int, dict]) -> None:
    graph = nx.Graph()
    for e in edges:
        for place in (e['place_i'], e['place_j']):
            a, b = place['a'], place['b']
            graph.add_edge(('capture', a), ('capture', b))
            for cid in (a, b):
                graph.add_edge(('capture', cid), ('group', captures[cid]['group_id']))
    components = sorted(nx.connected_components(graph), key=lambda c: min(n[1] for n in c if n[0] == 'capture'))
    lookup = {n[1]: f'acq_dep_{i:03d}' for i, c in enumerate(components, 1) for n in c if n[0] == 'capture'}
    for e in edges:
        ids = {lookup[cid] for place in (e['place_i'], e['place_j']) for cid in place.values()}
        assert len(ids) == 1
        e['acquisition_dependence_unit'] = ids.pop()


def weighted_subset(edges: list[dict], same_block: bool, captures: dict[int, dict]) -> list[dict]:
    rows = [dict(e) for e in edges if (e['block_i_500m'] == e['block_j_500m']) == same_block]
    annotate_dependence(rows, captures)
    weight_edges(rows)
    return rows


def dependence_units(edges: list[dict], repeats: list[dict], captures: dict[int, dict]) -> dict:
    # Captures and acquisition groups are joint dependence links. A connected
    # component is a resampling unit, never a claim of a single physical place.
    graph = nx.Graph()
    selected_ids = {cid for e in edges for place in (e['place_i'], e['place_j']) for cid in place.values()}
    for p in repeats:
        if p['id_a'] not in selected_ids:
            continue
        a, b = p['id_a'], p['id_b']
        graph.add_edge(('capture', a), ('capture', b))
        for cid in (a, b):
            graph.add_edge(('capture', cid), ('group', captures[cid]['group_id']))
    for e in edges:
        a, b = e['place_i']['a'], e['place_j']['b']
        graph.add_edge(('capture', a), ('capture', b))
    components = list(nx.connected_components(graph))
    return {'count': len(components),
            'capture_counts': sorted([sum(n[0] == 'capture' for n in comp) for comp in components], reverse=True)}


def main() -> None:
    roster_path = INPUT / 'roster.json'
    roster = json.loads(roster_path.read_text())
    for name in ('images.jsonl', 'pairs.jsonl'):
        p = INPUT / name
        assert p.stat().st_size == roster['files'][name]['bytes']
        assert digest(p) == roster['files'][name]['sha256']
    images = read_jsonl(INPUT / 'images.jsonl')
    pairs = read_jsonl(INPUT / 'pairs.jsonl')
    captures = {}
    for x in images:
        cid = x['capture_id']
        if cid not in captures:
            captures[cid] = x
    assert len(images) == 4 * len(captures) == roster['image_count']
    assert len(pairs) == roster['candidate_pair_count']
    assert all(p['distance_m'] <= 10 and p['seq_a'] != p['seq_b'] for p in pairs)
    assert all(c['capture_track'] == 0 and c['territory_role'] == 'train' for c in captures.values())
    primary_candidates = [p for p in pairs if not (captures[p['id_a']]['development_only'] or captures[p['id_b']]['development_only'])]
    sensitivity_candidates = [p for p in pairs if p not in primary_candidates]
    primary_unspaced, pdiag = match_repeats(primary_candidates)
    allfit_unspaced, allfit_diag = match_repeats(pairs)
    allfit_spaced, allfit_spacing_removed = separated_repeats(allfit_unspaced, captures)
    sensitivity, sdiag = match_repeats(sensitivity_candidates)
    primary, removed_spacing = separated_repeats(primary_unspaced, captures)
    assert len({cid for p in primary for cid in (p['id_a'], p['id_b'])}) == 2 * len(primary)
    repeat_rows = []
    for p in sorted(primary, key=edge_key):
        a, b = captures[p['id_a']], captures[p['id_b']]
        e, n = (a['capture_e'] + b['capture_e']) / 2, (a['capture_n'] + b['capture_n']) / 2
        repeat_rows.append({**p, 'sequence_pair': list(seq_key(p)), 'midpoint_e': e,
                            'midpoint_n': n, 'block_250m': [math.floor(e / 250), math.floor(n / 250)],
                            'block_500m': [math.floor(e / 500), math.floor(n / 500)],
                            'capture_gap_days': abs(int(a['original_metadata']['capture_date']) - int(b['original_metadata']['capture_date'])) / 86400000})
    edges_by_threshold = {t: comparison_edges(primary, captures, t) for t in THRESHOLDS_M}
    unspaced_edges_by_threshold = {t: comparison_edges(primary_unspaced, captures, t) for t in THRESHOLDS_M}
    allfit_edges_by_threshold = {spacing: {t: comparison_edges(repeats, captures, t) for t in THRESHOLDS_M}
                                 for spacing, repeats in [('0m', allfit_unspaced), ('20m', allfit_spaced)]}
    nearest_midpoint_m = [min((math.dist(midpoint(p, captures), midpoint(q, captures))
                               for q in primary if q is not p), default=None) for p in primary]
    report = {
        'schema': 'task9_metadata_cohort_v1',
        'inputs': {name: digest(INPUT / name) for name in ('roster.json', 'images.jsonl', 'pairs.jsonl')},
        'rules': {'repeat_distance_m_max': 10, 'different_acquisition_sequence': True,
                  'both_fit_known_train': True, 'primary_excludes_development_only': True,
                  'repeat_matching': 'maximum cardinality then minimum 1mm distance within each sequence pair; global capture overlap closest-first; then midpoint neighborhoods >=20m closest-first',
                  'control': 'same sequence pair, different repeat place, all three anchor/cross distances at least threshold; unique A and B control assignments',
                  'control_thresholds_m': list(THRESHOLDS_M),
                  'geography_blocks': 'EPSG:2056 midpoint regular 250m and 500m grids; only metadata labels, not folds'},
        'design_status': 'Two frozen metadata alternatives (0m and 20m midpoint separation) and three parallel proximity tiers; no effect-based selection or image eligibility decision.',
        'candidate_edges': len(pairs), 'primary_candidate_edges': len(primary_candidates),
        'development_only_touching_edges': len(sensitivity_candidates),
        'unspaced_repeat_pairs': len(primary_unspaced), 'spacing_removed_repeat_pairs': removed_spacing,
        'primary_repeat_pairs': len(primary), 'primary_capture_count': 2 * len(primary),
        'unspaced_creators': dict(collections.Counter(str(p['creator_id']) for p in primary_unspaced)),
        'minimum_repeat_midpoint_separation_m': min(x for x in nearest_midpoint_m if x is not None),
        'primary_sequence_pairs': len({seq_key(p) for p in primary}),
        'primary_creators': dict(collections.Counter(str(p['creator_id']) for p in primary)),
        'primary_blocks_250m': len({tuple(x['block_250m']) for x in repeat_rows}),
        'primary_blocks_500m': len({tuple(x['block_500m']) for x in repeat_rows}),
        'primary_match_diagnostics': pdiag,
        'development_sensitivity_repeat_pairs': len(sensitivity),
        'development_sensitivity_match_diagnostics': sdiag,
        'allfit_unspaced_repeat_pairs': len(allfit_unspaced),
        'allfit_20m_repeat_pairs': len(allfit_spaced),
        'allfit_20m_spacing_removed': allfit_spacing_removed,
        'allfit_match_diagnostics': allfit_diag,
        'paired_place_comparisons': {str(t): {'edge_count': len(rows),
                                            'unique_repeat_places': len({(e['place_i']['a'], e['place_i']['b']) for e in rows} | {(e['place_j']['a'], e['place_j']['b']) for e in rows}),
                                            'sequence_pairs': len({tuple(e['sequence_pair']) for e in rows}),
                                            'creators': dict(collections.Counter(str(e['creator_id']) for e in rows)),
                                            'same_500m_block_edges': sum(e['block_i_500m'] == e['block_j_500m'] for e in rows),
                                            'cross_500m_block_edges': sum(e['block_i_500m'] != e['block_j_500m'] for e in rows),
                                            'within_block_creators': dict(collections.Counter(str(e['creator_id']) for e in rows if e['block_i_500m'] == e['block_j_500m'])),
                                            'within_block_dependence_units': dependence_units([e for e in rows if e['block_i_500m'] == e['block_j_500m']], primary, captures),
                                            'dependence_units': dependence_units(rows, primary, captures),
                                            'leave_one_creator_out_edges': {str(creator): sum(e['creator_id'] != creator for e in rows) for creator in sorted({p['creator_id'] for p in primary})},
                                            'weight_rule': 'Equal creator, then equal acquisition-sequence pair, then equal eligible comparison edge.'}
                                     for t, rows in edges_by_threshold.items()},
        'unspaced_paired_place_comparisons': {str(t): {'edge_count': len(rows),
                                                     'unique_repeat_places': len({(e['place_i']['a'], e['place_i']['b']) for e in rows} | {(e['place_j']['a'], e['place_j']['b']) for e in rows}),
                                                     'sequence_pairs': len({tuple(e['sequence_pair']) for e in rows}),
                                                     'creators': dict(collections.Counter(str(e['creator_id']) for e in rows)),
                                                     'same_500m_block_edges': sum(e['block_i_500m'] == e['block_j_500m'] for e in rows),
                                                     'cross_500m_block_edges': sum(e['block_i_500m'] != e['block_j_500m'] for e in rows),
                                                     'within_block_creators': dict(collections.Counter(str(e['creator_id']) for e in rows if e['block_i_500m'] == e['block_j_500m'])),
                                                     'dependence_units': dependence_units(rows, primary_unspaced, captures),
                                                     'within_block_dependence_units': dependence_units([e for e in rows if e['block_i_500m'] == e['block_j_500m']], primary_unspaced, captures),
                                                     'leave_one_creator_out_edges': {str(creator): sum(e['creator_id'] != creator for e in rows) for creator in sorted({p['creator_id'] for p in primary_unspaced})}}
                                             for t, rows in unspaced_edges_by_threshold.items()},
        'allfit_paired_place_comparisons': {
            spacing: {str(t): {'edge_count': len(rows),
                               'same_500m_block_edges': sum(e['block_i_500m'] == e['block_j_500m'] for e in rows),
                               'within_block_creators': dict(collections.Counter(str(e['creator_id']) for e in rows if e['block_i_500m'] == e['block_j_500m'])),
                               'within_block_dependence_units': dependence_units(weighted_subset(rows, True, captures), allfit_unspaced if spacing == '0m' else allfit_spaced, captures)}
                      for t, rows in by_t.items()}
            for spacing, by_t in allfit_edges_by_threshold.items()},
        'support_metadata': {'view_count': len(images),
                             'fov_values': sorted({x['original_metadata'].get('fov') for x in images}),
                             'crop_hfov_values': sorted({json.loads(x['camera_json']).get('crop_hfov_deg') for x in images}),
                             'exterior_mask_pattern_count': len({x['E_bits_hex'] for x in images}),
                             'usable_mask_pattern_count': len({x['usable_bits'] for x in images}),
                             'exterior_usable_bitwise_equal_views': sum(x['E_bits_hex'] == x['usable_bits'] for x in images),
                             'exterior_admitted_cell_count_min': min(int(x['E_bits_hex'], 16).bit_count() for x in images),
                             'exterior_admitted_cell_count_max': max(int(x['E_bits_hex'], 16).bit_count() for x in images),
                             'pixel_dimensions_recorded': any(any(k in x for k in ('width', 'height', 'pixel_width', 'pixel_height')) for x in images),
                             'explicit_tunnel_exclusion_recorded': any(any('tunnel' in k.lower() for k in x) for x in images),
                             'explicit_qc_exclusion_recorded': any(any('qc' in k.lower() or 'exclu' in k.lower() for k in x) for x in images)},
        'interpretation': 'Metadata-only candidate cohort. Exterior/usable bits are patch support, not an image-level tunnel or scientific exclusion. Pixel equality, blur, tunnel and photograph eligibility remain unverified. Creator and geography counts are dependence diagnostics, not national transfer evidence.'
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'report.json').write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    for name, rows in [('primary_repeats.jsonl', repeat_rows),
                       ('unspaced_repeats.jsonl', sorted(primary_unspaced, key=edge_key)),
                       ('allfit_unspaced_repeats.jsonl', sorted(allfit_unspaced, key=edge_key)),
                       ('allfit_20m_repeats.jsonl', sorted(allfit_spaced, key=edge_key)),
                       ('development_sensitivity_repeats.jsonl', sorted(sensitivity, key=edge_key)),
                       *[(f'paired_place_comparisons_{t}m.jsonl', edges_by_threshold[t]) for t in THRESHOLDS_M],
                       *[(f'paired_place_comparisons_{t}m_within_500m_block.jsonl', weighted_subset(edges_by_threshold[t], True, captures)) for t in THRESHOLDS_M],
                       *[(f'unspaced_paired_place_comparisons_{t}m.jsonl', unspaced_edges_by_threshold[t]) for t in THRESHOLDS_M],
                       *[(f'unspaced_paired_place_comparisons_{t}m_within_500m_block.jsonl', weighted_subset(unspaced_edges_by_threshold[t], True, captures)) for t in THRESHOLDS_M],
                       *[(f'allfit_{spacing}_paired_place_comparisons_{t}m_within_500m_block.jsonl', weighted_subset(allfit_edges_by_threshold[spacing][t], True, captures)) for spacing in ('0m', '20m') for t in THRESHOLDS_M]]:
        with (OUTPUT / name).open('w') as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True) + '\n')
    print(json.dumps({k: report[k] for k in ('primary_candidate_edges', 'unspaced_repeat_pairs', 'primary_repeat_pairs', 'primary_sequence_pairs', 'primary_creators', 'development_sensitivity_repeat_pairs', 'paired_place_comparisons')}, indent=2))


if __name__ == '__main__':
    main()
