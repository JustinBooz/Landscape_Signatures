"""Reconcile completed descriptive fields with preserved strict metadata."""
from pathlib import Path
import argparse
import hashlib
import json
import resource
import time

import numpy as np


def process_io():
    return {key: int(value) for key, value in
            (line.split(':') for line in Path('/proc/self/io').read_text().splitlines())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    initial_io = process_io()
    root = args.root
    new = root / 'descriptive_20261231'
    old = root / 'materialized'
    status = json.loads((new / 'status.json').read_text())
    binding = json.loads((new / 'binding.json').read_text())
    assert status['complete'] and status.get('fixture', False) is False
    anchors = np.load(old / 'anchors.npy', mmap_mode='r')
    assert len(anchors) == status['rows_completed'] == binding['anchor_count']
    radii = binding['radii_m']
    counts = np.empty((len(anchors), 4), np.int32)
    totals = {k: np.zeros(4, np.int64) for k in (
        'available', 'singleton', 'zero', 'old_supported', 'newly_available',
        'own_group_only', 'with_own_group', 'with_track_1_or_2', 'with_zero_distance')}
    source_summary = {str(i): {'anchors': 0, 'available': np.zeros(4, np.int64),
                              'old_supported': np.zeros(4, np.int64)} for i in range(4)}
    track_donor_totals = np.zeros((4, 4), np.int64)
    source_donor_totals = np.zeros((4, 4), np.int64)
    bytes_read = 0
    markers = sorted((new / 'chunks').glob('chunk_*.json'))
    assert len(markers) == status['target_chunks']
    expected_start = 0
    for marker_path in markers:
        marker = json.loads(marker_path.read_text())
        start, stop = marker['start'], marker['stop']
        assert start == expected_start and stop > start
        expected_start = stop
        payload = marker_path.with_suffix('.npz')
        previous = old / 'chunks' / payload.name
        bytes_read += payload.stat().st_size + previous.stat().st_size
        with np.load(payload, allow_pickle=False) as z, np.load(previous, allow_pickle=False) as p:
            assert np.array_equal(z['capture_id'], anchors[start:stop])
            assert np.array_equal(z['capture_id'], p['capture_id'])
            n, available, single = z['donor_count'], z['available'], z['singleton']
            assert np.array_equal(available, n > 0)
            assert np.array_equal(single, n == 1)
            assert np.all(n[:, 1:] >= n[:, :-1])
            assert np.all(n >= p['donor_count'])
            assert np.all(~p['supported'] | available)
            for key in ('source', 'track'):
                component = z[f'{key}_counts']
                assert np.array_equal(component.sum(axis=2), n)
                mass = z[f'{key}_weight_mass']
                assert np.all(np.isnan(mass[~available]))
                np.testing.assert_allclose(mass[available], component[available] / n[available, None],
                                           rtol=0, atol=1e-15)
            assert not np.any(z['track_counts'][:, :, 3])
            np.testing.assert_array_equal(z['ess'][available], n[available])
            assert np.all(np.isnan(z['ess'][~available]))
            own = z['own_group_count']
            assert np.all((own >= 0) & (own <= n))
            assert np.array_equal(z['own_group_only'], available & (own == n))
            np.testing.assert_allclose(z['own_group_fraction'][available], own[available] / n[available],
                                       rtol=0, atol=1e-15)
            assert np.all(z['zero_distance_count'] <= n)
            for key in ('nearest_distance_m', 'farthest_distance_m', 'trace_variance'):
                assert np.all(np.isfinite(z[key][available]))
                assert np.all(np.isnan(z[key][~available]))
                assert np.all(z[key][available] >= 0)
            assert np.all(z['nearest_distance_m'][available] <= z['farthest_distance_m'][available])
            assert np.all(np.where(available, z['farthest_distance_m'], 0) <= np.asarray(radii))
            assert np.all(z['trace_variance'][single] == 0)
            counts[start:stop] = n
            conditions = {'available': available, 'singleton': single, 'zero': ~available,
                          'old_supported': p['supported'], 'newly_available': available & ~p['supported'],
                          'own_group_only': z['own_group_only'], 'with_own_group': own > 0,
                          'with_track_1_or_2': z['track_counts'][:, :, 1:3].sum(axis=2) > 0,
                          'with_zero_distance': z['zero_distance_count'] > 0}
            for key, value in conditions.items():
                totals[key] += value.sum(axis=0)
            track_donor_totals += z['track_counts'].sum(axis=0)
            source_donor_totals += z['source_counts'].sum(axis=0)
            for source in range(4):
                select = z['source_code'] == source
                source_summary[str(source)]['anchors'] += int(select.sum())
                source_summary[str(source)]['available'] += available[select].sum(axis=0)
                source_summary[str(source)]['old_supported'] += p['supported'][select].sum(axis=0)
    assert expected_start == len(anchors)
    np.testing.assert_array_equal(totals['available'], status['available_per_radius'])
    np.testing.assert_array_equal(totals['singleton'], status['singleton_per_radius'])
    # Check actual production readback against the independently accepted fixture.
    check = json.loads((root / 'review/independent_descriptive_fixture_check.json').read_text())
    assert check['status'] == 'PASS' and check['fixture_rows'] == 16
    with np.load(new / 'fixture/chunk_000000.npz') as fixture:
        pos = np.searchsorted(anchors, fixture['capture_id'])
        assert np.array_equal(anchors[pos], fixture['capture_id'])
        for j, radius in enumerate(radii):
            means = np.load(new / f'means_{radius}.npy', mmap_mode='r')
            assert means.dtype == np.float64 and means.shape == (len(anchors), 2112)
            np.testing.assert_array_equal(means[pos], fixture['mean'][:, j])
            bytes_read += len(pos) * 2112 * 8
    result = {'schema': 'national_a_descriptive_completion_audit/1', 'status': 'PASS',
              'anchors': len(anchors), 'radii_m': radii, 'chunks': len(markers),
              'totals': {k: v.tolist() for k, v in totals.items()},
              'donor_count_quantile_levels': [0, .25, .5, .75, .95, 1],
              'donor_count_quantiles': np.quantile(counts, [0, .25, .5, .75, .95, 1], axis=0).tolist(),
              'source_summary': {k: {a: b.tolist() if isinstance(b, np.ndarray) else b
                                     for a, b in v.items()} for k, v in source_summary.items()},
              'track_donor_totals': track_donor_totals.tolist(),
              'source_donor_totals': source_donor_totals.tolist(),
              'production_fixture_readback_rows': 16,
              'retained_output_bytes': sum(p.stat().st_size for p in new.rglob('*') if p.is_file()),
              'selected_payload_container_bytes_upper_bound': bytes_read,
              'process_io_delta': {k: v - initial_io[k] for k, v in process_io().items()},
              'elapsed_seconds': time.monotonic() - started,
              'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'descriptive_only': True, 'split_safe_for_validation': False}
    target = root / 'review/descriptive_completion_audit.json'
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
