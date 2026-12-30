"""Existing Mapillary candidate metadata for broader-study design; no features."""
from pathlib import Path
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import resource
import time

import numpy as np
import pyarrow.parquet as pq

BASE = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex')
SRC = BASE / 'national_repeat_overlap_20261228'
OUT = BASE / 'broadening_A_20261230/national_matrix'


class UnionFind:
    def __init__(self):
        self.parents = {}

    def find(self, x):
        self.parents.setdefault(x, x)
        while x != self.parents[x]:
            self.parents[x] = self.parents[self.parents[x]]
            x = self.parents[x]
        return x

    def union(self, a, b):
        self.parents[self.find(b)] = self.find(a)


def summarize(rows):
    uf = UnionFind()
    for r in rows:
        uf.union(r['sequence_a'], r['sequence_b'])
    return {
        'candidate_pairs': len(rows),
        'unique_captures': len({r[k] for r in rows for k in ['capture_a', 'capture_b']}),
        'creators': dict(Counter(str(r['creator']) for r in rows)),
        'ordered_sequence_pairs': len({(r['sequence_a'], r['sequence_b']) for r in rows}),
        'selected_edge_graph_components': len({uf.find(r['sequence_a']) for r in rows}),
        'known_sequence_connected_components': len({r['known_sequence_component'] for r in rows}),
        'known_component_pair_counts': sorted(Counter(r['known_sequence_component'] for r in rows).values(), reverse=True),
        'types': dict(sorted(Counter(str(r['type']) for r in rows).items())),
        'cells_5km': len({tuple(r['cell_5km']) for r in rows}),
        'cells_20km': len({tuple(r['cell_20km']) for r in rows}),
        'offset_bins': dict(Counter('0_3m' if r['distance_m'] <= 3 else '3_5m' if r['distance_m'] <= 5 else '5_10m' for r in rows)),
        'years': sorted({r[k][:4] for r in rows for k in ['date_a', 'date_b']}),
        'gaps_days_min_max': [min(r['gap_days'] for r in rows), max(r['gap_days'] for r in rows)] if rows else None,
    }


def main():
    start = time.monotonic()
    paths = {
        'typed_edges': SRC/'candidate_types/actual_v2_operation/run/edges.jsonl.gz',
        'typed_endpoints': SRC/'candidate_types/actual_v2_operation/run/endpoints.jsonl.gz',
        'roles': SRC/'candidate_roles_actual_v1_operation/run/candidate_endpoints.parquet',
        'times': SRC/'actual_stream_v1_operation/run/eligible_metadata.npz',
        'old_packet': BASE/'task9_family_qualification_20261230/pairs.jsonl',
    }
    sizes = {k: p.stat().st_size for k, p in paths.items()}
    with gzip.open(paths['typed_endpoints'], 'rt') as f:
        coords = {r['capture_id']: r for r in map(json.loads, f)}
    roles = {r['capture_id']: r for r in pq.read_table(paths['roles']).to_pylist()}
    with np.load(paths['times'], allow_pickle=False) as z:
        ids, stamps = z['id'], z['time']
    times = {int(k): int(t) for k, t in zip(ids, stamps) if int(k) in roles}
    old_lines = [json.loads(l) for l in paths['old_packet'].read_text().splitlines()]
    # Exposure membership is joined below only when its capture-ID schema is explicit.
    old_keys = set(old_lines[0]) if old_lines else set()
    old_captures = set()
    for pair in old_lines:
        for key in ('capture_a', 'capture_b', 'id_a', 'id_b', 'capture_id_a', 'capture_id_b'):
            if key in pair:
                old_captures.add(int(pair[key]))
    with gzip.open(paths['typed_edges'], 'rt') as f:
        all_edges = list(map(json.loads, f))
    known = UnionFind()
    for e in all_edges:
        known.union(roles[e['id_a']]['sequence_id'], roles[e['id_b']]['sequence_id'])
    roots = defaultdict(list)
    for seq in known.parents:
        roots[known.find(seq)].append(seq)
    component_id = {seq: min(group) for group in roots.values() for seq in group}
    rows, counts = [], Counter()
    max_error = 0.0
    if all_edges:
        for e in all_edges:
            counts['all_saved_candidate_edges'] += 1
            if not e['radius_10m']:
                continue
            counts['within_10m_all_roles'] += 1
            if not e['in_scope'] or not e['same_unique_type']:
                continue
            a, b = int(e['id_a']), int(e['id_b'])
            ra, rb = roles[a], roles[b]
            if ra['development_only'] or rb['development_only']:
                counts['development_excluded'] += 1
                continue
            if times[a] > times[b]:
                a, b, ra, rb = b, a, rb, ra
            ca, cb = coords[a], coords[b]
            distance = float(np.hypot(ca['e']-cb['e'], ca['n']-cb['n']))
            max_error = max(max_error, abs(distance-e['distance_m']))
            assert distance <= 10.0000001
            assert ra['creator_id'] == rb['creator_id']
            mid = [(ca['e']+cb['e'])/2, (ca['n']+cb['n'])/2]
            row = dict(capture_a=a, capture_b=b, capture_key_a=ra['capture_key'], capture_key_b=rb['capture_key'],
                       sequence_a=ra['sequence_id'], sequence_b=rb['sequence_id'], creator=ra['creator_id'],
                       date_a=str(np.datetime64(times[a], 'ms')), date_b=str(np.datetime64(times[b], 'ms')),
                       gap_days=(times[b]-times[a])/86400000, distance_m=distance, type=e['type_a'],
                       midpoint_EN=mid, cell_5km=[int(x//5000) for x in mid], cell_20km=[int(x//20000) for x in mid],
                       strict_buffer_pass=e['strict_buffer_pass'],
                       minimum_reserved_distance_m=min(ra['group_min_dist_reserved_m'], rb['group_min_dist_reserved_m']),
                       includes_old_task9_capture=bool({a,b} & old_captures),
                       known_sequence_component=component_id[ra['sequence_id']],
                       local_dictionary_exposure='fit_track; not representation-independent confirmation',
                       protection='existing in-scope fit/train/four-view metadata; future collection eligibility not certified')
            rows.append(row)
    # Deterministic closest-first capture-disjoint design roster, not optimal matching or independent sites.
    used = set()
    disjoint = []
    for r in sorted(rows, key=lambda r: (r['distance_m'], r['capture_a'], r['capture_b'])):
        if r['capture_a'] in used or r['capture_b'] in used:
            continue
        disjoint.append(r)
        used.update((r['capture_a'], r['capture_b']))
    groups = defaultdict(list)
    for r in disjoint:
        groups[(r['creator'], r['sequence_a'], r['sequence_b'], r['type'])].append(r)
    supported_blocks = []
    for key, group in sorted(groups.items()):
        # Only declared candidate comparisons; no dense all-pairs distance matrix.
        by_scale = Counter()
        for i, a in enumerate(group):
            for b in group[i+1:]:
                dist = float(np.hypot(*(np.array(a['midpoint_EN'])-np.array(b['midpoint_EN']))))
                if 100 <= dist <= 2000:
                    by_scale['100_500m' if dist < 500 else '500_2000m'] += 1
        if by_scale:
            supported_blocks.append({'creator':key[0], 'sequence_a':key[1], 'sequence_b':key[2], 'type':key[3],
                                     'repeat_pairs':len(group), 'candidate_place_contrasts':dict(by_scale),
                                     'cells_5km':sorted({tuple(x['cell_5km']) for x in group})})
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in [('candidates',rows),('capture_disjoint_candidates',disjoint),('supported_sequence_blocks',supported_blocks)]:
        (OUT/(name+'.jsonl')).write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in data))
    summary = {
        'scope':'Existing selected same-creator, same-calendar-month, >=365d national Mapillary candidate metadata. Not an all-years repeat census.',
        'funnel':dict(counts), 'all_scope_candidates':summarize(rows), 'capture_disjoint_candidates':summarize(disjoint),
        'supported_sequence_blocks':len(supported_blocks),
        'candidate_place_contrast_counts':dict(sum((Counter(x['candidate_place_contrasts']) for x in supported_blocks),Counter())),
        'buffer_sensitivity':{b:summarize([r for r in rows if r['strict_buffer_pass'][b]]) for b in ['0','1000','2500','5000','10000','20000']},
        'distance_max_abs_error_m':max_error,
        'task9_exposure_join':{'keys':sorted(old_keys),'old_capture_count':len(old_captures),'pairs_touching_old_capture':sum(r['includes_old_task9_capture'] for r in rows)},
        'limits':['Known sequence components inherit ALL saved 20m candidate links, including unused rows; cutting selection edges cannot create new independent units. They remain dependence proxies, not certified campaigns; shared geography remains.',
                  'Capture-disjoint roster is not a count of independent places; camera/season/protection/source gaps remain.',
                  'Short-gap and different-season absence cannot be inferred from this preselected candidate table.',
                  'Counts include metadata availability only; raw panoramas and family extraction not admitted.',
                  'Independent confirmation is not established by absence from the Task9 packet.'],
        'inputs':{k:{'path':str(p),'bytes':sizes[k]} for k,p in paths.items()},
        'source_file_bytes_one_read_sum':sum(sizes.values()), 'wall_seconds':time.monotonic()-start,
        'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'outputs_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.jsonl')},
    }
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ['all_scope_candidates','capture_disjoint_candidates','supported_sequence_blocks','candidate_place_contrast_counts','distance_max_abs_error_m','task9_exposure_join','wall_seconds','peak_rss_bytes']}))


if __name__ == '__main__':
    main()
