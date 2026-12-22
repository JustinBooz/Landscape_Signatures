#!/usr/bin/env python3
"""Small independent brute-force checks for the visual-analogue dispersion map.

The oracle writes eligibility, distances and group weights independently, using
direct float64 vector subtraction. No production helper defines expected values.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import time

import numpy as np


RADII = np.asarray([1000., 5000., 20000., 50000., 100000.])
RANKS = (16, 32, 64)


def oracle_select(qx, query, rx, reference, k=64):
    """Direct-subtraction nearest neighbours, known-group exclusion before rank."""
    output = np.full((len(qx), k), -1, np.int64)
    distance = np.full((len(qx), k), np.inf, np.float64)
    for qi, vector in enumerate(np.asarray(qx, np.float64)):
        possible = []
        for ri, other in enumerate(np.asarray(rx, np.float64)):
            if query['views'][qi] < 1 or reference['views'][ri] != query['views'][qi]:
                continue
            if query['ids'][qi] == reference['ids'][ri]:
                continue
            if query['groups'][qi] >= 0 and reference['groups'][ri] == query['groups'][qi]:
                continue
            d2 = float(np.sum((vector - other) ** 2))
            if np.isfinite(d2):
                possible.append((d2, int(reference['ids'][ri]), ri))
        possible.sort()
        for slot, (d2, _, ri) in enumerate(possible[:k]):
            output[qi, slot] = ri
            distance[qi, slot] = d2
    return output, distance


def oracle_summary(indices, distance_squared, reference, radii=RADII):
    valid = (np.asarray(indices) >= 0) & np.isfinite(distance_squared)
    ids = np.asarray(indices)[valid]
    if not len(ids):
        return {'dispersion': np.full(len(radii), np.nan), 'groups': 0,
                'effective_count': 0., 'mean_distance_squared': np.nan,
                'weights': np.asarray([], np.float64)}
    keys = [('group', int(reference['groups'][i])) if reference['groups'][i] >= 0
            else ('capture', int(reference['ids'][i])) for i in ids]
    counts = {key: keys.count(key) for key in set(keys)}
    weights = np.asarray([1. / counts[key] for key in keys], np.float64)
    weights /= weights.sum()
    dispersion = np.zeros(len(radii), np.float64)
    for j, ri in enumerate(ids):
        for k, rj in enumerate(ids):
            spatial = np.hypot(*(reference['xy'][ri] - reference['xy'][rj]))
            dispersion += weights[j] * weights[k] * (spatial > radii)
    return {'dispersion': dispersion, 'groups': len(counts),
            'effective_count': float(1. / np.sum(weights ** 2)),
            'mean_distance_squared': float(weights @ np.asarray(distance_squared)[valid]),
            'weights': weights}


def meta(ids, groups=None, views=None, xy=None):
    ids = np.asarray(ids, np.int64)
    n = len(ids)
    return {'ids': ids, 'groups': ids.copy() if groups is None else np.asarray(groups, np.int64),
            'views': np.ones(n, np.int64) if views is None else np.asarray(views, np.int64),
            'xy': np.zeros((n, 2)) if xy is None else np.asarray(xy, np.float64)}


def known_answers():
    checks = []
    # Two separated acquisition groups have half their probability mass in each place.
    ref = meta([10, 11, 12, 13], groups=[100, 100, 200, 200],
               xy=[[0, 0], [100, 0], [60000, 0], [60100, 0]])
    ans = oracle_summary(np.arange(4), np.ones(4), ref)
    np.testing.assert_allclose(ans['dispersion'], [.5, .5, .5, .5, 0.])
    assert ans['groups'] == 2 and ans['effective_count'] == 4.
    close = dict(ref, xy=np.asarray([[0, 0], [100, 0], [200, 0], [300, 0]]))
    np.testing.assert_array_equal(oracle_summary(np.arange(4), np.ones(4), close)['dispersion'], np.zeros(5))
    checks.append('concentrated versus geographically distributed analogues')

    # Replicating all observations in one group at the same place does not add group mass.
    two = meta([10, 20], groups=[100, 200], xy=[[0, 0], [60000, 0]])
    copied = meta([10, 11, 12, 20], groups=[100, 100, 100, 200],
                  xy=[[0, 0], [0, 0], [0, 0], [60000, 0]])
    a = oracle_summary(np.arange(2), np.ones(2), two)
    b = oracle_summary(np.arange(4), np.ones(4), copied)
    np.testing.assert_allclose(a['dispersion'], b['dispersion'])
    assert b['groups'] == 2
    np.testing.assert_allclose(b['weights'], [1/6, 1/6, 1/6, 1/2])
    checks.append('fixed-set same-place group duplication does not add group probability')

    # Unknown identities are distinct capture keys, not a fabricated shared group -1.
    unknown = meta([10, 11, 20], groups=[-1, -1, -1], xy=[[0, 0], [0, 0], [60000, 0]])
    u = oracle_summary(np.arange(3), np.ones(3), unknown)
    assert u['groups'] == 3
    np.testing.assert_allclose(u['dispersion'][2], 4/9)
    checks.append('unknown acquisition identities remain separate unverified captures')

    boundary = meta([10, 20], xy=[[0, 0], [20000, 0]])
    assert oracle_summary(np.arange(2), np.ones(2), boundary)['dispersion'][2] == 0
    assert np.all(np.diff(ans['dispersion']) <= 0)
    checks.append('strict separation boundary and monotonic radius curve')

    # Nearest inadmissible observations must be removed before top-K, not afterward.
    q = meta([100, 101, 102], groups=[9, -1, -1], views=[1, 4, 0])
    r = meta([100, 2, 3, 4, 5, 6], groups=[9, 9, -1, -1, 10, 11], views=[1, 1, 4, 1, 1, 4])
    qx = np.zeros((3, 2112)); rx = np.zeros((6, 2112))
    rx[:, 0] = [0, .01, .02, .03, .04, .05]
    ii, dd = oracle_select(qx, q, rx, r, 4)
    np.testing.assert_array_equal(ii, [[3, 4, -1, -1], [2, 5, -1, -1], [-1, -1, -1, -1]])
    np.testing.assert_allclose(dd[0, :2], [.0009, .0016])
    assert np.isnan(oracle_summary(ii[2], dd[2], r)['dispersion']).all()
    checks.append('self/group/view-format admission precedes selection; absent support remains missing')

    # K is an exposed resolution parameter; the score need not be invariant to it.
    rr = meta(np.arange(64), xy=np.column_stack([np.r_[np.zeros(16), np.full(16, 60000.), np.full(32, 120000.)], np.zeros(64)]))
    h = [oracle_summary(np.arange(k), np.ones(k), rr)['dispersion'][2] for k in RANKS]
    np.testing.assert_allclose(h, [0., .5, .625])
    checks.append('16/32/64 neighbour sensitivity retained rather than asserted invariant')

    # A weak visual neighbour remains weak despite a broad normalized geography.
    weak = oracle_summary(np.arange(4), np.full(4, 99.), ref)
    strong = oracle_summary(np.arange(4), np.ones(4), ref)
    np.testing.assert_array_equal(weak['dispersion'], strong['dispersion'])
    assert weak['mean_distance_squared'] == 99. and strong['mean_distance_squared'] == 1.
    assert max(0., 1. - weak['mean_distance_squared']/100.) < .011
    checks.append('geographic dispersion cannot substitute for analogue strength')
    return {'passed': True, 'checks': checks,
            'limits': ['Top-K membership can change under duplication before weighting.',
                       'Uneven duplication at different positions within one group changes its conditional geography.',
                       'Unknown identities do not establish independent acquisitions.',
                       'Group-balanced effective point count is not independent-group count.']}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--oracle-only', action='store_true')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--panel', type=Path, help='Also check a completed real-data panel against its entire reference bank.')
    args = parser.parse_args()
    result = {'schema': 'visual-analogue-dispersion-independent-tests-v1',
              'known_answers': known_answers(), 'tested_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
              'test_source_sha256': sha(__file__)}
    if not args.oracle_only:
        result['production_comparison'] = compare_producer(args.device)
    else:
        result['production_comparison'] = {'status': 'pending', 'passed': False}
    result['passed'] = result['known_answers']['passed'] and result['production_comparison'].get('passed', False)
    if args.panel:
        result['real_panel'] = check_panel(args.panel)
        result['passed'] &= result['real_panel']['passed']
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


def compare_producer(device='cpu'):
    import pandas as pd
    import torch
    producer = importlib.import_module('visual_analogue_dispersion_20261013')
    torch.set_num_threads(4)
    rng = np.random.default_rng(271828)
    rx = rng.normal(0, .1, (195, 2112)).astype(np.float32)
    qx = rng.normal(0, .1, (5, 2112)).astype(np.float32)
    reference = meta(np.arange(195), groups=np.arange(195)//3,
                     views=np.r_[np.ones(129, np.int64), np.full(65, 4), [2]],
                     xy=rng.uniform([2480000., 1080000.], [2800000., 1280000.], (195, 2)))
    reference['groups'][::7] = -1
    query = meta([20, 999, 998, 997, 996], groups=[5, -1, -1, -1, 8], views=[1, 4, 0, 2, 1])
    rx[15:18] = qx[0] # These otherwise perfect candidates share the query's group.
    rx[20] = qx[0]    # A perfect self-match must also be excluded.
    support = rng.uniform(1/64, 1, len(rx))
    frame = pd.DataFrame({'capture_id': reference['ids'], 'group_id': reference['groups'],
        'n_supported_views': reference['views'], 'capture_e': reference['xy'][:, 0],
        'capture_n': reference['xy'][:, 1], 'support_fraction': support})
    index = producer.NativeIndex(rx, frame, device=device, batch=2)
    actual_i, actual_d = index.search(qx, query['ids'], query['groups'], query['views'])
    expected_i, expected_d = oracle_select(qx, query, rx, reference)
    np.testing.assert_array_equal(actual_i, expected_i)
    np.testing.assert_allclose(actual_d, expected_d, rtol=2e-12, atol=2e-12)
    baseline = np.asarray([np.mean(np.sum((rx[reference['views']==v].astype(np.float64)-q.astype(np.float64))**2, axis=1))
                           if np.any(reference['views']==v) else np.nan for q, v in zip(qx, query['views'])])
    random_d = index.random_distance(qx, query['views'])
    np.testing.assert_allclose(random_d, baseline, rtol=2e-12, atol=2e-12, equal_nan=True)
    result = producer.summarize(actual_i, actual_d, frame, random_d)
    for qi in range(len(qx)):
        for k in RANKS:
            enough = np.sum(expected_i[qi]>=0) >= k
            exp = oracle_summary(expected_i[qi, :k], expected_d[qi, :k], reference)
            observed = (np.asarray([result[f'dispersion_gt_{int(r/1000)}_km'][qi] for r in RADII])
                        if k == 32 else np.asarray([result[f'k{k}_dispersion_gt_20_km'][qi]]))
            if not enough:
                assert np.isnan(observed).all()
                continue
            target = exp['dispersion'] if k == 32 else exp['dispersion'][[2]]
            np.testing.assert_allclose(observed, target, rtol=2e-12, atol=2e-12)
            if k == 32:
                assert result['supported'][qi]
                np.testing.assert_allclose(result['effective_groups'][qi], exp['groups'])
                np.testing.assert_allclose(result['effective_matches'][qi], exp['effective_count'])
                np.testing.assert_allclose(result['match_gain'][qi], max(0., 1.-exp['mean_distance_squared']/baseline[qi]))
                np.testing.assert_allclose(result['reference_support_fraction'][qi], exp['weights'] @ support[expected_i[qi, :k]])
        assert bool(result['supported'][qi]) == bool(np.sum(expected_i[qi]>=0) >= 32)
    # Support metadata is reported as uncertainty, never used to alter native distances.
    changed = frame.copy(); changed['support_fraction'] = 1 - changed.support_fraction
    alternate = producer.summarize(actual_i, actual_d, changed, random_d)
    np.testing.assert_allclose(result['dispersion_gt_20_km'], alternate['dispersion_gt_20_km'], equal_nan=True)
    # An undefined comparison denominator must not manufacture maximal confidence.
    for bad in (0., np.nan):
        undefined = producer.summarize(actual_i, actual_d, frame, np.full(len(qx), bad))
        assert np.isnan(undefined['match_gain']).all()
        assert not undefined['supported'].any()
    finite = np.isfinite(expected_d)
    return {'passed': True, 'device': device,
            'gpu': torch.cuda.get_device_name() if device.startswith('cuda') else None,
            'queries': len(qx), 'references': len(rx), 'coordinates': 2112,
            'maximum_squared_distance_error': float(np.max(np.abs(actual_d[finite]-expected_d[finite]))),
            'source_sha256': sha(producer.__file__),
            'checks': ['production nearest-neighbour identities and exact distances versus direct subtraction',
                'known-group and self exclusions before selection', 'same supported-view-count reference eligibility',
                'missing format and fewer-than-32-reference handling', 'independent group-weighted geographic curves',
                'independent exact random-reference baseline', 'native support metadata does not alter geometry',
                'zero or absent random baseline yields missing match gain']}


def check_panel(folder):
    """Re-search a bounded real query set over the complete prepared bank on CPU."""
    import pandas as pd
    from scipy.spatial.distance import cdist
    from threadpoolctl import threadpool_limits
    folder = Path(folder)
    reference_frame = pd.read_parquet(folder/'prepared/reference.parquet')
    reference_x = np.load(folder/'prepared/profiles.npy', mmap_mode='r')
    panel = pd.read_parquet(folder/'PANEL.parquet')
    z = np.load(folder/'PANEL_MATCHES.npz')
    np.testing.assert_array_equal(z['query_id'], panel.capture_id.to_numpy())
    original = Path('/media/jubooz/DISK_4/direct_recurrence_20261013')
    original_meta = pd.read_parquet(original/'queries.parquet')
    original_x = np.load(original/'queries.npy')
    rows = {int(v): i for i, v in enumerate(original_meta.capture_id)}
    chosen = []
    # Two fixed-ID queries per represented format; bounded numerical audit, not a semantic sample.
    for _, group in panel.groupby('n_supported_views'):
        chosen.extend(group.sort_values('capture_id').index[:2].tolist())
    chosen = np.asarray(chosen[:8], np.int64)
    qm = panel.iloc[chosen]
    qx = np.asarray([original_x[rows[int(v)]] for v in qm.capture_id], np.float64)
    ref = meta(reference_frame.capture_id, groups=reference_frame.group_id,
               views=reference_frame.n_supported_views,
               xy=reference_frame[['capture_e', 'capture_n']].to_numpy())
    best_d = np.full((len(qm), 64), np.inf)
    best_i = np.full((len(qm), 64), -1, np.int64)
    random_sum = np.zeros(len(qm)); random_count = np.zeros(len(qm), np.int64)
    with threadpool_limits(limits=4):
        for start in range(0, len(reference_x), 8192):
            stop = min(start+8192, len(reference_x)); rr = np.arange(start, stop)
            distances = cdist(qx, reference_x[start:stop].astype(np.float64), 'sqeuclidean')
            for qi, q in enumerate(qm.itertuples(index=False)):
                same_format = ref['views'][rr] == q.n_supported_views
                random_sum[qi] += distances[qi, same_format].sum()
                random_count[qi] += same_format.sum()
                ok = same_format & (ref['ids'][rr] != q.capture_id)
                if q.group_id >= 0:
                    ok &= ref['groups'][rr] != q.group_id
                ids = np.r_[best_i[qi], rr[ok]]
                vals = np.r_[best_d[qi], distances[qi, ok]]
                ordering = np.argsort(vals, kind='stable')[:64]
                best_i[qi] = ids[ordering]; best_d[qi] = vals[ordering]
    actual_d = z['distance_squared'][chosen]
    actual_i = z['reference_row'][chosen]
    np.testing.assert_allclose(actual_d, best_d, rtol=2e-10, atol=2e-12)
    baseline = np.divide(random_sum, random_count, out=np.full(len(qm), np.nan), where=random_count>0)
    np.testing.assert_allclose(z['random_distance_squared'][chosen], baseline, rtol=2e-10, atol=2e-12)
    maximum_summary_error = 0.
    identity_differences = 0
    for qi, (row, query) in enumerate(zip(chosen, qm.itertuples(index=False))):
        valid = actual_i[qi]>=0
        selected = actual_i[qi, valid]
        assert np.all(ref['ids'][selected] != query.capture_id)
        assert np.all(ref['views'][selected] == query.n_supported_views)
        if query.group_id >= 0:
            assert np.all(ref['groups'][selected] != query.group_id)
        direct = np.sum((reference_x[selected].astype(np.float64)-qx[qi])**2, axis=1)
        np.testing.assert_allclose(direct, actual_d[qi, valid], rtol=2e-10, atol=2e-12)
        identity_differences += int(np.sum(actual_i[qi] != best_i[qi]))
        if valid.sum() >= 32:
            expected = oracle_summary(actual_i[qi, :32], actual_d[qi, :32], ref)
            mapped = panel.iloc[row][[f'dispersion_gt_{int(r/1000)}_km' for r in RADII]].to_numpy(float)
            np.testing.assert_allclose(mapped, expected['dispersion'], rtol=2e-12, atol=2e-12)
            maximum_summary_error = max(maximum_summary_error, float(np.max(np.abs(mapped-expected['dispersion']))))
        for k in (16, 64):
            if valid.sum() >= k:
                expected = oracle_summary(actual_i[qi, :k], actual_d[qi, :k], ref)['dispersion'][2]
                np.testing.assert_allclose(panel.iloc[row][f'k{k}_dispersion_gt_20_km'], expected, rtol=2e-12, atol=2e-12)
    finite = np.isfinite(best_d)
    return {'passed': True, 'queries': len(qm), 'query_ids': qm.capture_id.tolist(),
            'reference_count': len(reference_frame), 'coordinates': 2112,
            'maximum_squared_distance_error': float(np.max(np.abs(actual_d[finite]-best_d[finite]), initial=0.)),
            'maximum_summary_error': maximum_summary_error,
            'equidistant_candidate_order_differences': identity_differences,
            'scope': 'Complete-bank independent SciPy direct-distance CPU search for fixed bounded real queries; selected-pair eligibility and H independently reconstructed.'}


if __name__ == '__main__':
    main()
