"""Finite, metadata-frozen preparation for spatial Package A.

`metadata` never reads score payloads. It freezes a geographically/acquisition
stratified anchor roster, routes donors, and draws fixed metadata samples.
`scores` is deliberately unavailable until the coordinator freezes the score
protocol. All paths and exclusion decisions are recorded in preparation JSON.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .package_a_contexts import PackageAContexts, ROOT
    from .national_score_store import NationalScoreStore
except ImportError:
    from package_a_contexts import PackageAContexts, ROOT
    from national_score_store import NationalScoreStore

LEGACY = Path('/media/jubooz/DISK_4/visual_analogue_dispersion_20261013')
SEED = 20261231
RADII = np.array([100., 250., 500., 1000.])
BASE_PER_SOURCE = 192
PAIR_CAP = 128
DRAWS = 128


def _save_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def _hash64(values, salt):
    """Stable vectorized SplitMix64; no Python or platform hash dependence."""
    x = np.asarray(values, dtype=np.uint64) ^ np.uint64(salt)
    with np.errstate(over='ignore'):
        x = x + np.uint64(0x9e3779b97f4a7c15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return x ^ (x >> np.uint64(31))


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def _process_io():
    path = Path('/proc/self/io')
    if not path.exists():
        return None
    try:
        return {line.split(':', 1)[0]: int(line.split(':', 1)[1])
                for line in path.read_text().splitlines()}
    except (OSError, ValueError):
        return None


def _write_parquet(path, columns):
    table = pa.table(columns)
    tmp = path.with_suffix('.tmp.parquet')
    pq.write_table(table, tmp, compression='zstd')
    os.replace(tmp, path)


def _base_roster(c):
    """One-per-cell round robin, cycling occupied 1km density terciles.

    Terciles rank occupied 1km cells by within-source eligible capture count;
    ties break with a seed-derived cell hash. Candidates within every
    (20km cell, tercile) are ordered by a seed-derived capture-ID hash. The
    20km cells have their own seeded hash order, cycled one candidate/cell/pass.
    An unavailable tercile falls through cyclically to another nonempty tier.
    This is design support only: no visual score or legacy outcome is consulted.
    """
    x = c.catalog['capture_e']
    y = c.catalog['capture_n']
    mask = c.anchor_mask(mode='public', fit_only=True, complete_four_only=True) & c.donor_eligible
    out, accounting = [], {}
    for source in (0, 1, 2, 3):
        rows = np.flatnonzero(mask & (c.catalog['source_code'] == source))
        if len(rows) < BASE_PER_SOURCE:
            raise ValueError(f'Source {source} has fewer than 192 eligible anchors')
        fine = np.floor(np.column_stack((x[rows], y[rows])) / 1000).astype(np.int32)
        coarse = np.floor(np.column_stack((x[rows], y[rows])) / 20000).astype(np.int32)
        unique_fine, fine_inverse, fine_count = np.unique(
            fine, axis=0, return_inverse=True, return_counts=True)
        unique_coarse, coarse_inverse = np.unique(coarse, axis=0, return_inverse=True)
        fine_key = (unique_fine[:, 0].astype(np.int64) << 32) ^ (unique_fine[:, 1].astype(np.int64) & 0xffffffff)
        fine_hash = _hash64(fine_key, SEED ^ (source + 1) * 0x101)
        rank = np.lexsort((fine_hash, fine_count))
        tercile = np.empty(len(unique_fine), np.int8)
        tercile[rank] = np.minimum(2, (3 * np.arange(len(rank))) // len(rank)).astype(np.int8)
        member_tier = tercile[fine_inverse]
        member_hash = _hash64(c.ids[rows], SEED ^ (source + 1) * 0x9871)
        order = np.lexsort((c.ids[rows], member_hash, member_tier, coarse_inverse))
        pools = [[[] for _ in range(3)] for _ in range(len(unique_coarse))]
        for j in order:
            pools[int(coarse_inverse[j])][int(member_tier[j])].append(int(rows[j]))
        coarse_key = (unique_coarse[:, 0].astype(np.int64) << 32) ^ (unique_coarse[:, 1].astype(np.int64) & 0xffffffff)
        coarse_hash = _hash64(coarse_key, SEED ^ (source + 1) * 0x7411)
        cell_order = np.lexsort((unique_coarse[:, 1], unique_coarse[:, 0], coarse_hash))
        selected = []
        pointers = np.zeros((len(pools), 3), np.int32)
        pass_index = 0
        while len(selected) < BASE_PER_SOURCE:
            advanced = False
            for cell in cell_order:
                preferred = (pass_index + int(cell)) % 3
                for shift in range(3):
                    tier = (preferred + shift) % 3
                    if pointers[cell, tier] < len(pools[cell][tier]):
                        selected.append(pools[cell][tier][pointers[cell, tier]])
                        pointers[cell, tier] += 1
                        advanced = True
                        break
                if len(selected) == BASE_PER_SOURCE:
                    break
            if not advanced:
                raise ValueError(f'Source {source} exhausted before 192 anchors')
            pass_index += 1
        out.extend(selected)
        accounting[str(source)] = dict(eligible_rows=int(len(rows)),
                                       occupied_1km_cells=int(len(unique_fine)),
                                       occupied_20km_cells=int(len(unique_coarse)),
                                       selected_rows=len(selected),
                                       selected_20km_cells=int(len(np.unique(coarse_inverse[np.searchsorted(rows, selected)]))),
                                       selected_density_terciles={str(k): int(np.sum(member_tier[np.searchsorted(rows, selected)] == k))
                                                                   for k in (0, 1, 2)},
                                       passes=pass_index)
    return np.asarray(out, np.int32), accounting


def _legacy_pairs(c, base_rows):
    """Resolve stored row indexes to reference capture IDs, then gate pairs."""
    panel = pq.read_table(LEGACY / 'PANEL.parquet', columns=['capture_id', 'capture_e', 'capture_n'])
    refs = pq.read_table(LEGACY / 'prepared/reference.parquet',
                         columns=['capture_id', 'capture_e', 'capture_n'])
    qid = panel['capture_id'].to_numpy()
    rid = refs['capture_id'].to_numpy()
    with np.load(LEGACY / 'PANEL_MATCHES.npz', allow_pickle=False) as packet:
        match_qid = packet['query_id']
        match_row = packet['reference_row']
    if not np.array_equal(qid, match_qid) or match_row.shape[0] != len(qid):
        raise ValueError('Legacy panel/query alignment differs')
    if np.any((match_row < 0) | (match_row >= len(rid))):
        raise ValueError('Legacy reference row out of bounds')
    query_eligible = (c.anchor_mask(mode='public', complete_four_only=True) &
                      (c.catalog['capture_track'] == 1) &
                      ~c.identity_has_protected_test & ~c.group_has_protected_test)
    reference_eligible = (c.anchor_mask(mode='public', fit_only=True, complete_four_only=True) &
                          c.donor_eligible)
    lookup = np.searchsorted(c.ids, qid)
    found = lookup < len(c.ids)
    found[found] &= c.ids[lookup[found]] == qid[found]
    reasons = Counter(panel_query_count=len(qid), query_in_catalog=int(found.sum()),
                      query_score_access_complete_four_public_matched=int(
                          np.sum(query_eligible[lookup[found]])))
    candidates = []
    for i, query_id in enumerate(qid):
        if not found[i]:
            reasons['query_not_in_panorama_catalog'] += 1
            continue
        if not query_eligible[lookup[i]]:
            reasons['query_not_legacy_eligible'] += 1
            continue
        qr = int(lookup[i])
        if np.hypot(c.catalog['capture_e'][qr] - panel['capture_e'][i].as_py(),
                    c.catalog['capture_n'][qr] - panel['capture_n'][i].as_py()) > 0.01:
            raise ValueError('Legacy query coordinates differ from national catalog')
        accepted = False
        for rank, ref_row in enumerate(match_row[i]):
            ref_id = int(rid[ref_row])
            rr = int(np.searchsorted(c.ids, ref_id))
            if rr == len(c.ids) or c.ids[rr] != ref_id or not reference_eligible[rr]:
                reasons['stored_reference_not_primary_eligible'] += 1
                continue
            if np.hypot(c.catalog['capture_e'][rr] - refs['capture_e'][ref_row].as_py(),
                        c.catalog['capture_n'][rr] - refs['capture_n'][ref_row].as_py()) > 0.01:
                raise ValueError('Legacy reference coordinates differ from national catalog')
            if c.catalog['group_id'][rr] == c.catalog['group_id'][qr]:
                reasons['stored_reference_same_group'] += 1
                continue
            distance = float(np.hypot(c.catalog['capture_e'][rr] - c.catalog['capture_e'][qr],
                                      c.catalog['capture_n'][rr] - c.catalog['capture_n'][qr]))
            if distance < 100000:
                reasons['stored_reference_under_100km'] += 1
                continue
            candidates.append((int(query_id), ref_id, distance, rank))
            accepted = True
            break
        if not accepted:
            reasons['query_no_eligible_stored_match'] += 1
    # Seeded cap applies only after each query's first valid stored match is fixed.
    candidates.sort(key=lambda p: (int(_hash64(np.array([p[0]]), SEED ^ 0xabc1)[0]), p[0]))
    chosen = candidates[:PAIR_CAP]
    reasons['eligible_query_pairs_before_cap'] = len(candidates)
    reasons['selected_pairs'] = len(chosen)
    reasons['capped_pairs'] = len(candidates) - len(chosen)
    base_ids = set(map(int, c.ids[base_rows]))
    additional = set()
    for q, r, _, _ in chosen:
        if q not in base_ids:
            additional.add(q)
        if r not in base_ids:
            additional.add(r)
    if len(base_rows) + len(additional) > 1024:
        raise AssertionError('Anchor cap exceeded')
    return chosen, additional, dict(reasons)


def _write_selection(c, out):
    base_rows, base_counts = _base_roster(c)
    pairs, additional, pair_counts = _legacy_pairs(c, base_rows)
    base_ids = list(map(int, c.ids[base_rows]))
    ids = np.asarray(base_ids + sorted(additional), np.int64)
    if len(np.unique(ids)) != len(ids):
        raise AssertionError('Duplicate anchor ID')
    rows = np.searchsorted(c.ids, ids)
    base_set = set(base_ids)
    reference_set = set()
    evaluation_set = set()
    for source in (0, 1, 2, 3):
        source_ids = c.ids[base_rows[c.catalog['source_code'][base_rows] == source]]
        if len(source_ids) != BASE_PER_SOURCE:
            raise AssertionError('Base source quota differs')
        hashed = _hash64(source_ids, SEED ^ 0x63a7)
        ordered = source_ids[np.lexsort((source_ids, hashed))]
        reference_set.update(map(int, ordered[:BASE_PER_SOURCE//2]))
        evaluation_set.update(map(int, ordered[BASE_PER_SOURCE//2:]))
    if reference_set & evaluation_set or len(reference_set) != 384 or len(evaluation_set) != 384:
        raise AssertionError('Base reference/evaluation split differs')
    pair_first = {}
    pair_queries = {p[0] for p in pairs}
    pair_references = {p[1] for p in pairs}
    for i, (q, r, _, _) in enumerate(pairs):
        pair_first.setdefault(q, i)
        pair_first.setdefault(r, i)
    cols = {name: c.catalog[name][rows] for name in
            ('capture_id', 'capture_e', 'capture_n', 'source_code', 'group_id',
             'capture_track', 'year', 'season', 'identity_stratum', 'coord_basis')}
    cols.update(base_anchor=np.array([int(i) in base_set for i in ids]),
                reference_anchor=np.array([int(i) in reference_set for i in ids]),
                evaluation_anchor=np.array([int(i) in evaluation_set for i in ids]),
                legacy_pair_member=np.array([int(i) in pair_first for i in ids]),
                legacy_query_member=np.array([int(i) in pair_queries for i in ids]),
                legacy_reference_member=np.array([int(i) in pair_references for i in ids]),
                legacy_pair_id=np.array([pair_first.get(int(i), -1) for i in ids], np.int32),
                public_edge_index=c.attachments['public']['edge_index'][rows],
                public_measure_m=c.attachments['public']['measure_m'][rows],
                public_offset_m=c.attachments['public']['offset_m'][rows],
                strict_attachment_status=c.attachments['strict']['status'][rows],
                strict_edge_index=c.attachments['strict']['edge_index'][rows],
                strict_measure_m=c.attachments['strict']['measure_m'][rows],
                strict_offset_m=c.attachments['strict']['offset_m'][rows])
    pair_cols = dict(pair_id=np.arange(len(pairs), dtype=np.int32),
                     query_id=np.asarray([p[0] for p in pairs], np.int64),
                     reference_id=np.asarray([p[1] for p in pairs], np.int64),
                     euclidean_distance_m=np.asarray([p[2] for p in pairs], np.float64),
                     stored_rank=np.asarray([p[3] for p in pairs], np.int16))
    labels = np.column_stack((cols['reference_anchor'], cols['evaluation_anchor'])).astype(np.uint8)
    receipt = dict(schema='package_a_selection/3', seed=SEED,
                   base_selection='192/source; eligible fit complete-four public-matched identity-gated; seeded hashed 20km cells round robin with occupied 1km density terciles',
                   base_counts=base_counts, base_anchors=len(base_ids),
                   base_split_rule='within each source, seeded capture-ID hash order; first96 reference, next96 evaluation',
                   reference_anchors=len(reference_set), evaluation_anchors=len(evaluation_set),
                   base_labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
                   legacy_pair_rule='query track1 score-accessible complete-four public-matched with no protected identity/group; reference fit identity-gated complete-four public-matched; first eligible stored match per query, distinct original group, at least100km LV95 Euclidean; seeded cap128',
                   legacy_role='outcome-selected illustrative anchors; excluded from base reference/frequency estimates',
                   legacy_pair_counts=pair_counts, legacy_pairs=len(pairs),
                   total_unique_anchors=len(ids), radii_m=RADII.tolist(),
                   bindings=c.binding,
                   legacy_inputs={str(p): _digest(p) for p in
                                  (LEGACY / 'PANEL.parquet', LEGACY / 'PANEL_MATCHES.npz',
                                   LEGACY / 'prepared/reference.parquet')},
                   anchor_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
    path = out / 'selection.json'
    if path.exists():
        if json.loads(path.read_text()) != receipt:
            raise ValueError('Frozen selection differs; choose new output directory')
    else:
        _write_parquet(out / 'anchors.parquet', cols)
        _write_parquet(out / 'legacy_pairs.parquet', pair_cols)
        _save_json(path, receipt)
    return ids, receipt


def _seed(anchor_id, radius, variant):
    text = f'package_a/1/{SEED}/{int(anchor_id)}/{int(radius)}/{variant}'.encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], 'little')


def _draw(c, donor_rows, donor_ids, anchor_id, radius, variant, *, min_donors=8,
          min_groups=2):
    empty_id = np.full(DRAWS, -1, np.int64)
    empty_weight = np.zeros(DRAWS, np.float64)
    groups = c.catalog['group_id'][donor_rows]
    if len(donor_ids) < min_donors or len(np.unique(groups)) < min_groups:
        return empty_id, empty_weight, 0.0, 0
    if variant == 'capture_uniform':
        weights = np.full(len(donor_ids), 1. / len(donor_ids), np.float64)
    else:
        _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
        weights = 1. / (len(counts) * counts[inverse])
        weights /= weights.sum()
    rng = np.random.default_rng(_seed(anchor_id, radius, variant))
    ess = float(1. / np.square(weights).sum())
    if len(donor_ids) <= DRAWS:
        order = rng.permutation(len(donor_ids))
        empty_id[:len(order)] = donor_ids[order]
        empty_weight[:len(order)] = weights[order]
        return empty_id, empty_weight, ess, len(order)
    sample = rng.choice(donor_ids, size=DRAWS, replace=True, p=weights)
    return sample.astype(np.int64), np.full(DRAWS, 1. / DRAWS), ess, int(len(np.unique(sample)))


def _halves(c, donor_rows, anchor_id):
    """Split original groups once by seeded hash, never individual captures."""
    group = c.catalog['group_id'][donor_rows]
    unique = np.unique(group)
    order = np.lexsort((unique, _hash64(unique, SEED ^ int(anchor_id) ^ 0x51a7)))
    first = unique[order[:len(unique)//2]]
    return np.isin(group, first)


def _counts(c, rows):
    return dict(unique_n=int(len(rows)), original_groups=int(len(np.unique(c.catalog['group_id'][rows]))),
                source={str(k): int(v) for k, v in Counter(c.catalog['source_code'][rows]).items()},
                year={str(k): int(v) for k, v in Counter(c.catalog['year'][rows]).items()},
                season={str(k): int(v) for k, v in Counter(c.catalog['season'][rows]).items()})


def _save_route(path, public, strict):
    np.savez_compressed(path, capture_id=np.int64(public['capture_id']),
                        public_id=public['donor_capture_ids'],
                        public_row=public['donor_catalog_rows'],
                        public_distance_m=public['donor_distance_m'],
                        public_offset_m=public['donor_offset_m'],
                        public_before=public['cumulative_counts_before_group_exclusion'],
                        public_same_group=public['same_group_candidate_counts'],
                        public_traversal_status=np.asarray(public['traversal_status'] or 'unsupported_attachment'),
                        public_settled_nodes=np.int32(public['settled_nodes']),
                        strict_id=strict['donor_capture_ids'],
                        strict_row=strict['donor_catalog_rows'],
                        strict_distance_m=strict['donor_distance_m'],
                        strict_offset_m=strict['donor_offset_m'],
                        strict_before=strict['cumulative_counts_before_group_exclusion'],
                        strict_same_group=strict['same_group_candidate_counts'],
                        strict_attachment_status=np.int8(strict['attachment_status']),
                        strict_traversal_status=np.asarray(strict['traversal_status'] or 'unsupported_attachment'),
                        strict_settled_nodes=np.int32(strict['settled_nodes']))


def _load_route(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def metadata(root=ROOT, output=None):
    started = time.monotonic()
    root = Path(root)
    out = Path(output) if output else root / 'package_a_20261231/preparation'
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / 'receipt.json'
    if receipt_path.exists():
        prior = json.loads(receipt_path.read_text())
        if prior.get('status') != 'complete' or prior.get('schema') != 'package_a_preparation/1':
            raise ValueError('Existing preparation receipt differs')
        for name, meta in prior['files'].items():
            path = out / name
            if path.stat().st_size != meta['bytes'] or _digest(path) != meta['sha256']:
                raise ValueError(f'Completed preparation file changed: {name}')
        return prior
    c = PackageAContexts(root)
    ids, selection = _write_selection(c, out)
    route_dir = out / 'route_checkpoints'
    route_dir.mkdir(exist_ok=True)
    for i, cid in enumerate(ids):
        path = route_dir / f'{int(cid)}.npz'
        if path.exists():
            continue
        public = c.route(int(cid), radii=RADII, mode='public',
                         complete_four_only=True, exclude_same_group=True)
        strict = c.route(int(cid), radii=(500.,), mode='strict',
                         complete_four_only=True, exclude_same_group=True)
        tmp = path.with_suffix('.tmp.npz')
        _save_route(tmp, public, strict)
        os.replace(tmp, path)
        if (i + 1) % 32 == 0:
            print(json.dumps({'routed': i + 1, 'total': len(ids), 'elapsed_seconds': time.monotonic()-started}), flush=True)
    shape = (len(ids), len(RADII), DRAWS)
    group_equal = np.full(shape, -1, np.int64)
    group_equal_weight = np.zeros(shape, np.float64)
    repeat = np.full(shape, -1, np.int64)
    repeat_weight = np.zeros(shape, np.float64)
    uniform = np.full(shape, -1, np.int64)
    uniform_weight = np.zeros(shape, np.float64)
    strict_draw = np.full((len(ids), DRAWS), -1, np.int64)
    strict_weight = np.zeros((len(ids), DRAWS), np.float64)
    half_a = np.full((len(ids), DRAWS), -1, np.int64)
    half_a_weight = np.zeros((len(ids), DRAWS), np.float64)
    half_b = np.full((len(ids), DRAWS), -1, np.int64)
    half_b_weight = np.zeros((len(ids), DRAWS), np.float64)
    support = []
    public_id, public_distance, public_offset, public_ptr = [], [], [], [0]
    strict_id, strict_distance, strict_offset, strict_ptr = [], [], [], [0]
    public_status, strict_status, public_settled, strict_settled = [], [], [], []
    for i, cid in enumerate(ids):
        route = _load_route(route_dir / f'{int(cid)}.npz')
        if int(route['capture_id']) != cid:
            raise ValueError('Route checkpoint capture ID mismatch')
        p_id, p_row, p_dist = route['public_id'], route['public_row'], route['public_distance_m']
        s_id, s_row, s_dist = route['strict_id'], route['strict_row'], route['strict_distance_m']
        public_id.append(p_id); public_distance.append(p_dist); public_offset.append(route['public_offset_m'])
        strict_id.append(s_id); strict_distance.append(s_dist); strict_offset.append(route['strict_offset_m'])
        public_ptr.append(public_ptr[-1] + len(p_id))
        strict_ptr.append(strict_ptr[-1] + len(s_id))
        public_status.append(str(route['public_traversal_status']))
        strict_status.append(str(route['strict_traversal_status']))
        public_settled.append(int(route['public_settled_nodes']))
        strict_settled.append(int(route['strict_settled_nodes']))
        for j, radius in enumerate(RADII):
            chosen = p_dist <= radius
            donor_ids, donor_rows = p_id[chosen], p_row[chosen]
            d1, w1, ess1, uniq1 = _draw(c, donor_rows, donor_ids, cid, radius, 'group_equal')
            d2, w2, ess2, uniq2 = _draw(c, donor_rows, donor_ids, cid, radius, 'group_equal_repeat')
            d3, w3, ess3, uniq3 = _draw(c, donor_rows, donor_ids, cid, radius, 'capture_uniform')
            group_equal[i, j] = d1; group_equal_weight[i, j] = w1
            repeat[i, j] = d2; repeat_weight[i, j] = w2
            uniform[i, j] = d3; uniform_weight[i, j] = w3
            strict_count = 0; strict_groups = 0; strict_ess = 0.; strict_unique = 0
            strict_before = 0; strict_same = 0; strict_sources = '{}'; strict_years = '{}'; strict_seasons = '{}'
            half_a_n = 0; half_b_n = 0; half_a_groups = 0; half_b_groups = 0
            half_a_ess = 0.; half_b_ess = 0.; half_a_unique = 0; half_b_unique = 0
            if j == 2:
                strict_count = int(len(s_id))
                strict_groups = int(len(np.unique(c.catalog['group_id'][s_row])))
                strict_before = int(route['strict_before'][0]); strict_same = int(route['strict_same_group'][0])
                strict_draw[i], strict_weight[i], strict_ess, strict_unique = _draw(
                    c, s_row, s_id, cid, radius, 'strict_group_equal')
                smeta = _counts(c, s_row)
                strict_sources = json.dumps(smeta['source'], sort_keys=True)
                strict_years = json.dumps(smeta['year'], sort_keys=True)
                strict_seasons = json.dumps(smeta['season'], sort_keys=True)
                if len(donor_ids) >= 8 and len(np.unique(c.catalog['group_id'][donor_rows])) >= 2:
                    half_mask = _halves(c, donor_rows, cid)
                    half_a_n = int(half_mask.sum()); half_b_n = int((~half_mask).sum())
                    half_a_groups = int(len(np.unique(c.catalog['group_id'][donor_rows[half_mask]])))
                    half_b_groups = int(len(np.unique(c.catalog['group_id'][donor_rows[~half_mask]])))
                    half_a[i], half_a_weight[i], half_a_ess, half_a_unique = _draw(
                        c, donor_rows[half_mask], donor_ids[half_mask], cid, radius, 'half_a',
                        min_donors=1, min_groups=1)
                    half_b[i], half_b_weight[i], half_b_ess, half_b_unique = _draw(
                        c, donor_rows[~half_mask], donor_ids[~half_mask], cid, radius, 'half_b',
                        min_donors=1, min_groups=1)
            meta = _counts(c, donor_rows)
            support.append(dict(anchor_id=int(cid), radius_m=float(radius), donor_count=meta['unique_n'],
                                original_groups=meta['original_groups'],
                                before_group_exclusion=int(route['public_before'][j]),
                                same_group_candidates=int(route['public_same_group'][j]),
                                supported=meta['unique_n'] >= 8 and meta['original_groups'] >= 2,
                                source_json=json.dumps(meta['source'], sort_keys=True),
                                year_json=json.dumps(meta['year'], sort_keys=True),
                                season_json=json.dumps(meta['season'], sort_keys=True),
                                group_equal_ess=ess1, group_equal_sampled_unique=uniq1,
                                repeat_ess=ess2, repeat_sampled_unique=uniq2,
                                capture_uniform_ess=ess3, capture_uniform_sampled_unique=uniq3,
                                strict_attachment_status=int(route['strict_attachment_status']),
                                public_traversal_status=str(route['public_traversal_status']),
                                public_settled_nodes=int(route['public_settled_nodes']),
                                strict_traversal_status=str(route['strict_traversal_status']),
                                strict_settled_nodes=int(route['strict_settled_nodes']),
                                strict_500_donor_count=strict_count,
                                strict_500_original_groups=strict_groups,
                                strict_500_before_group_exclusion=strict_before,
                                strict_500_same_group_candidates=strict_same,
                                strict_500_supported=(strict_count >= 8 and strict_groups >= 2) if j == 2 else False,
                                strict_500_source_json=strict_sources,
                                strict_500_year_json=strict_years,
                                strict_500_season_json=strict_seasons,
                                strict_500_group_equal_ess=strict_ess,
                                strict_500_sampled_unique=strict_unique,
                                half_a_donor_count=half_a_n, half_b_donor_count=half_b_n,
                                half_a_original_groups=half_a_groups, half_b_original_groups=half_b_groups,
                                half_a_ess=half_a_ess, half_b_ess=half_b_ess,
                                half_a_sampled_unique=half_a_unique,
                                half_b_sampled_unique=half_b_unique))
    draws_tmp = out / 'draws.tmp.npz'
    np.savez_compressed(draws_tmp, anchor_id=ids, radii_m=RADII,
                        group_equal_id=group_equal, group_equal_weight=group_equal_weight,
                        group_equal_repeat_id=repeat, group_equal_repeat_weight=repeat_weight,
                        capture_uniform_id=uniform, capture_uniform_weight=uniform_weight,
                        strict_500_id=strict_draw, strict_500_weight=strict_weight,
                        half_a_id=half_a, half_a_weight=half_a_weight,
                        half_b_id=half_b, half_b_weight=half_b_weight)
    os.replace(draws_tmp, out / 'draws.npz')
    routes_tmp = out / 'routes.tmp.npz'
    np.savez_compressed(routes_tmp, anchor_id=ids, public_ptr=np.asarray(public_ptr, np.int64),
                        public_id=np.concatenate(public_id), public_distance_m=np.concatenate(public_distance),
                        public_offset_m=np.concatenate(public_offset),
                        public_traversal_status=np.asarray(public_status),
                        public_settled_nodes=np.asarray(public_settled, np.int32),
                        strict_ptr=np.asarray(strict_ptr, np.int64), strict_id=np.concatenate(strict_id),
                        strict_distance_m=np.concatenate(strict_distance), strict_offset_m=np.concatenate(strict_offset),
                        strict_traversal_status=np.asarray(strict_status),
                        strict_settled_nodes=np.asarray(strict_settled, np.int32))
    os.replace(routes_tmp, out / 'routes.npz')
    _write_parquet(out / 'support.parquet', {k: [row[k] for row in support] for k in support[0]})
    donor_ids = np.unique(np.concatenate(public_id + strict_id))
    donor_rows = np.searchsorted(c.ids, donor_ids)
    if np.any(donor_rows == len(c.ids)) or not np.array_equal(c.ids[donor_rows], donor_ids):
        raise ValueError('Donor ID missing from catalog')
    donor_cols = {name: c.catalog[name][donor_rows] for name in
                  ('capture_id', 'capture_e', 'capture_n', 'source_code', 'group_id',
                   'capture_track', 'year', 'season', 'identity_stratum', 'coord_basis')}
    donor_cols['public_edge_index'] = c.attachments['public']['edge_index'][donor_rows]
    donor_cols['public_measure_m'] = c.attachments['public']['measure_m'][donor_rows]
    donor_cols['public_offset_m'] = c.attachments['public']['offset_m'][donor_rows]
    donor_cols['strict_attachment_status'] = c.attachments['strict']['status'][donor_rows]
    _write_parquet(out / 'donors.parquet', donor_cols)
    receipt = dict(schema='package_a_preparation/1', status='complete', seed=SEED,
                   selection_sha256=_digest(out / 'selection.json'),
                   anchors=len(ids), base_anchors=selection['base_anchors'],
                   legacy_pairs=selection['legacy_pairs'], radii_m=RADII.tolist(),
                   public_routed_queries=len(ids), strict_routed_queries=len(ids),
                   public_500_supported=int(sum(x['supported'] for x in support if x['radius_m'] == 500.)),
                   strict_500_supported=int(sum(x['strict_500_supported'] for x in support if x['radius_m'] == 500.)),
                   unsupported_policy='retain metadata and -1/zero draws when fewer than8 donors or fewer than2 original groups',
                   files={p.name: dict(bytes=p.stat().st_size, sha256=_digest(p)) for p in
                          (out / 'anchors.parquet', out / 'legacy_pairs.parquet', out / 'donors.parquet',
                           out / 'support.parquet',
                           out / 'draws.npz', out / 'routes.npz')},
                   route_checkpoint_count=len(ids),
                   elapsed_seconds=time.monotonic()-started,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   score_payloads_read=False)
    _save_json(receipt_path, receipt)
    return receipt


def scores(root=ROOT, output=None):
    """Gather selected exact float32 vectors once after frozen-protocol checks."""
    started = time.monotonic()
    start_unix = time.time()
    io_start = _process_io()
    root = Path(root)
    out = Path(output) if output else root / 'package_a_20261231/preparation'
    freeze_path = root / 'package_a_20261231/protocol_freeze.json'
    freeze = json.loads(freeze_path.read_text())
    if freeze['status'] != 'frozen_before_new_score_reads' or freeze['seed'] != SEED:
        raise ValueError('Package A protocol is not frozen for score access')
    if _digest(freeze['protocol_path']) != freeze['protocol_sha256']:
        raise ValueError('Frozen protocol content changed')
    preparation = json.loads((out / 'receipt.json').read_text())
    selection = json.loads((out / 'selection.json').read_text())
    if preparation['status'] != 'complete' or preparation['selection_sha256'] != _digest(out / 'selection.json'):
        raise ValueError('Metadata preparation is incomplete or changed')
    if selection['schema'] != 'package_a_selection/3' or selection['seed'] != freeze['seed'] or \
            selection['total_unique_anchors'] > freeze['total_anchor_limit']:
        raise ValueError('Selected roster does not match frozen bounds')
    for name, meta in preparation['files'].items():
        path = out / name
        if path.stat().st_size != meta['bytes'] or _digest(path) != meta['sha256']:
            raise ValueError(f'Preparation binding changed: {name}')
    old = out / 'score_receipt.json'
    if old.exists():
        prior = json.loads(old.read_text())
        if prior['protocol_sha256'] != freeze['protocol_sha256'] or \
                prior['selection_sha256'] != _digest(out / 'selection.json'):
            raise ValueError('Existing score bank has different binding')
        for name in ('bank.npy', 'bank_ids.npy'):
            if _digest(out / name) != prior['files'][name]['sha256']:
                raise ValueError('Existing score bank changed')
        return prior
    c = PackageAContexts(root)
    if c.binding != selection['bindings']:
        raise ValueError('Catalog/identity/graph binding differs from selection')
    anchors = pq.read_table(out / 'anchors.parquet', columns=[
        'capture_id', 'capture_track', 'base_anchor', 'reference_anchor', 'evaluation_anchor',
        'legacy_query_member', 'legacy_reference_member'])
    anchor_id = anchors['capture_id'].to_numpy()
    if hashlib.sha256(anchor_id.tobytes()).hexdigest() != selection['anchor_ids_sha256']:
        raise ValueError('Anchor ID order differs from frozen selection')
    anchor_row = np.searchsorted(c.ids, anchor_id)
    if not np.array_equal(c.ids[anchor_row], anchor_id):
        raise ValueError('Anchor ID absent from catalog')
    base = anchors['base_anchor'].to_numpy()
    labels = np.column_stack((anchors['reference_anchor'].to_numpy(),
                              anchors['evaluation_anchor'].to_numpy())).astype(np.uint8)
    if hashlib.sha256(labels.tobytes()).hexdigest() != selection['base_labels_sha256'] or \
            int(labels[:, 0].sum()) != 384 or int(labels[:, 1].sum()) != 384 or \
            np.any(labels.sum(axis=1) != base.astype(np.uint8)):
        raise ValueError('Frozen reference/evaluation labels differ')
    if np.any(base & ~c.donor_eligible[anchor_row]):
        raise ValueError('Base anchor fails fit identity gate')
    query_member = anchors['legacy_query_member'].to_numpy()
    reference_member = anchors['legacy_reference_member'].to_numpy()
    track = c.catalog['capture_track'][anchor_row]
    if np.any((~base) & ~(query_member | reference_member)):
        raise ValueError('Non-base anchor lacks a legacy pair role')
    if np.any((track == 0) & ~c.donor_eligible[anchor_row]):
        raise ValueError('Fit anchor fails donor identity gate')
    if np.any((track != 0) & ((track != 1) | ~query_member |
                              c.identity_has_protected_test[anchor_row] |
                              c.group_has_protected_test[anchor_row])):
        raise ValueError('Legacy query anchor fails protected identity/group gate')
    if np.any(reference_member & (track != 0)):
        raise ValueError('Legacy reference is not a fit donor')
    if not np.all(c.catalog['score_access'][anchor_row]) or \
            not np.all(c.catalog['complete_four_supported'][anchor_row]):
        raise ValueError('Anchor score/view support differs')
    with np.load(out / 'draws.npz', allow_pickle=False) as z:
        if not np.array_equal(z['anchor_id'], anchor_id) or not np.array_equal(z['radii_m'], RADII):
            raise ValueError('Draw roster/radii differ')
        draw_ids = [z[name] for name in ('group_equal_id', 'group_equal_repeat_id',
                                        'capture_uniform_id', 'strict_500_id',
                                        'half_a_id', 'half_b_id')]
        selected_donor_ids = np.unique(np.concatenate([v.ravel() for v in draw_ids]))
    selected_donor_ids = selected_donor_ids[selected_donor_ids >= 0]
    donor_row = np.searchsorted(c.ids, selected_donor_ids)
    if np.any(donor_row >= len(c.ids)) or not np.array_equal(c.ids[donor_row], selected_donor_ids):
        raise ValueError('Draw contains ID absent from catalog')
    if np.any(~c.donor_eligible[donor_row]) or \
            np.any(~c.catalog['complete_four_supported'][donor_row]):
        raise ValueError('Draw promotes an ineligible donor')
    bank_ids = np.unique(np.concatenate((anchor_id, selected_donor_ids)))
    if np.any(c.catalog['capture_track'][np.searchsorted(c.ids, bank_ids)] == 3):
        raise PermissionError('Protected test score read requested')
    # The complete catalog-gated roster is the store's authorization boundary;
    # exact requested IDs are its selected subset, read once in shard order.
    allowed = np.unique(np.concatenate((c.ids[c.donor_eligible & c.catalog['complete_four_supported']],
                                        anchor_id[track == 1])))
    store = NationalScoreStore(eligible_capture_ids=allowed)
    tmp_bank = out / 'bank.tmp.npy'
    bank = np.lib.format.open_memmap(tmp_bank, mode='w+', dtype=np.float32,
                                     shape=(len(bank_ids), store.axes))
    n_views_counts = Counter()
    for bucket in range(store.shard_count):
        positions = np.flatnonzero(bank_ids % store.shard_count == bucket)
        if not len(positions):
            continue
        got = store.get(bank_ids[positions])
        if not got['found'].all() or not np.all(got['n_views'] == 4) or \
                not np.isfinite(got['scores']).all():
            raise ValueError(f'October source score support/precision failed in shard {bucket}')
        bank[positions] = got['scores']
        n_views_counts.update(map(int, got['n_views']))
    bank.flush()
    del bank
    id_tmp = out / 'bank_ids.tmp.npy'
    np.save(id_tmp, bank_ids)
    os.replace(tmp_bank, out / 'bank.npy')
    os.replace(id_tmp, out / 'bank_ids.npy')
    receipt = dict(schema='package_a_score_bank/1', status='complete',
                   protocol_sha256=freeze['protocol_sha256'],
                   selection_sha256=_digest(out / 'selection.json'),
                   anchor_ids_sha256=selection['anchor_ids_sha256'],
                   model=store.model, axes=store.axes, dtype='float32',
                   captures=len(bank_ids), anchor_count=len(anchor_id),
                   selected_unique_donors=len(selected_donor_ids),
                   selected_payload_bytes=int(len(bank_ids) * store.axes * np.dtype('float32').itemsize),
                   n_views_counts={str(k): int(v) for k, v in n_views_counts.items()},
                   allowed_roster_count=len(allowed), protected_test_reads=0,
                   source_shards_opened=len(store._cache),
                   files={p.name: dict(bytes=p.stat().st_size, sha256=_digest(p)) for p in
                          (out / 'bank.npy', out / 'bank_ids.npy')},
                   start_unix=start_unix, end_unix=time.time(),
                   process_io_start=io_start, process_io_end=_process_io(),
                   elapsed_seconds=time.monotonic()-started,
                   peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    _save_json(old, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('metadata', 'scores'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run = metadata if args.stage == 'metadata' else scores
    print(json.dumps(run(args.root, args.output), indent=2), flush=True)


if __name__ == '__main__':
    main()
