"""Known-answer tests of observed-photo geography, independent of display resolution."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

MODULE = Path(__file__).resolve().parents[1] / 'spatial.py'


def module():
    if not MODULE.is_file():
        raise unittest.SkipTest('Spatial consumer is not yet available')
    spec = importlib.util.spec_from_file_location('independent_spatial_target', MODULE)
    target = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(target)
    return target


class SpatialContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = module()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='landscape-spatial-fixture-')
        self.addCleanup(self.directory.cleanup)

    def index(self, meta, binding='fixture-A'):
        return self.target.SpatialIndex(meta, self.directory.name, binding)

    def edges(self):
        return pd.DataFrame({
            'capture_e': [2600000., 2600000., 2600000., 2600999.999999,
                          2601000., 2600500., 2599999.999999, 2600500.],
            'capture_n': [1200000., 1200000., 1200000., 1200999.999999,
                          1200500., 1201000., 1200500., 1200500.],
            'n_usable': [64, 32, 16, 64, 8, 32, 64, 32],
            'family': [0, 1, 0, 4, 3, 2, 0, 2],
        })

    def test_half_open_edges_keep_exact_positions_and_adjacent_partition(self):
        index = self.index(self.edges())
        left = index.rows([2600000., 1200000., 2601000., 1201000.])
        right = index.rows([2601000., 1200000., 2602000., 1201000.])
        both = index.rows([2600000., 1200000., 2602000., 1201000.])
        np.testing.assert_array_equal(np.sort(left), [0, 1, 2, 3, 7])
        np.testing.assert_array_equal(right, [4])
        self.assertEqual(len(np.intersect1d(left, right)), 0)
        np.testing.assert_array_equal(np.sort(np.concatenate([left, right])), np.sort(both))
        # Lookup buckets are 1 km but a micron-scale window can distinguish
        # the original float64 position immediately below the bucket edge.
        fine = index.rows([2600999.999998, 1200999.999998, 2601000., 1201000.])
        np.testing.assert_array_equal(fine, [3])

    def test_coincident_photographs_are_counted_not_silently_deduplicated(self):
        result = self.index(self.edges()).map([2600000., 1200000., 2601000., 1201000.],
                                              members=np.array([1, 4, 7], np.int32))
        self.assertEqual(result['mode'], 'points')
        self.assertEqual(result['cell_m'], 0)
        self.assertEqual(result['totals'], {'views': 5, 'matches': 2})
        self.assertEqual(len(result['items']), 3)
        point = next(p for p in result['items'] if p['e'] == 2600000 and p['n'] == 1200000)
        self.assertEqual(point['views'], 3)
        self.assertEqual(point['matches'], 1)
        self.assertEqual(point['rate'], 1 / 3)
        self.assertEqual(point['source_counts'], [2, 1, 0, 0, 0])
        self.assertAlmostEqual(point['mean_support'], (64 + 32 + 16) / (3 * 64))
        self.assertEqual(sum(p['views'] for p in result['items']), result['totals']['views'])
        self.assertEqual(sum(p['matches'] for p in result['items']), result['totals']['matches'])

    def test_grid_size_and_clipped_edge_cells_do_not_change_denominators(self):
        ids = np.arange(3000)
        meta = pd.DataFrame({'capture_e': 2600000 + (ids % 60) * 7.5,
                             'capture_n': 1200000 + (ids // 60) * 11.2,
                             'n_usable': 1 + ids % 64, 'family': ids % 5})
        index = self.index(meta)
        bbox = [2600003., 1200004., 2600438., 1200542.]
        inside = ((meta.capture_e >= bbox[0]) & (meta.capture_e < bbox[2]) &
                  (meta.capture_n >= bbox[1]) & (meta.capture_n < bbox[3])).to_numpy()
        members = np.flatnonzero(ids % 3 == 0).astype(np.int32)
        expected = {'views': int(inside.sum()), 'matches': int(np.count_nonzero(inside & (ids % 3 == 0)))}
        sizes = []
        for pixels in (100, 1000, 3000):
            result = index.map(bbox, members=members, pixels=pixels)
            self.assertEqual(result['mode'], 'cells')
            self.assertEqual(result['totals'], expected)
            self.assertEqual(sum(p['views'] for p in result['items']), expected['views'])
            self.assertEqual(sum(p['matches'] for p in result['items']), expected['matches'])
            self.assertTrue(all(sum(p['source_counts']) == p['views'] for p in result['items']))
            self.assertTrue(all(p['rate'] == p['matches'] / p['views'] for p in result['items']))
            self.assertIn('edge cells', result['boundary'])
            sizes.append(result['cell_m'])
        self.assertGreater(sizes[0], sizes[-1])

    def test_empty_viewport_is_no_evidence_and_invalid_bounds_are_rejected(self):
        index = self.index(self.edges())
        result = index.map([2700000, 1100000, 2701000, 1101000])
        self.assertEqual(result['totals'], {'views': 0, 'matches': 0})
        self.assertEqual(result['items'], [])
        for bbox in ([0, 0, 0, 1], [2, 0, 1, 1], [0, 0, 1, float('nan')],
                     [0, 0, 1, float('inf')], [0, 1, 2], [0, 0, 1e9, 2]):
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                index.rows(bbox)

    def test_persistent_lookup_rejects_changed_generation_and_corruption(self):
        meta = self.edges()
        first = self.index(meta)
        expected = first.rows([2600000, 1200000, 2601000, 1201000])
        second = self.index(meta)
        np.testing.assert_array_equal(second.rows([2600000, 1200000, 2601000, 1201000]), expected)
        with self.assertRaises(ValueError):
            self.index(meta, 'other-generation')
        path = Path(self.directory.name) / 'order.npy'
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 1
        path.write_bytes(raw)
        with self.assertRaises(ValueError):
            self.index(meta)

    def test_national_grid_is_finer_bounded_and_preserves_all_observations(self):
        east, north = np.meshgrid(np.linspace(2450001., 2879999., 300),
                                  np.linspace(1055001., 1324999., 250))
        ids = np.arange(east.size)
        meta = pd.DataFrame({'capture_e': east.ravel(), 'capture_n': north.ravel(),
                             'n_usable': 1 + ids % 64, 'family': ids % 5})
        index = self.index(meta)
        members = ids[ids % 7 == 0].astype(np.int32)
        bbox = [2450000., 1055000., 2880000., 1325000.]
        for pixels in (600, 1000, 3000):
            with self.subTest(pixels=pixels):
                result = index.map(bbox, members=members, pixels=pixels)
                self.assertLessEqual(result['cell_m'], 2500)
                self.assertLessEqual(len(result['items']), 257 ** 2)
                self.assertEqual(result['totals'], {'views': len(ids), 'matches': len(members)})
                self.assertEqual(sum(p['views'] for p in result['items']), len(ids))
                self.assertEqual(sum(p['matches'] for p in result['items']), len(members))
                self.assertTrue(all(sum(p['source_counts']) == p['views'] for p in result['items']))
                np.testing.assert_allclose(
                    sum(p['mean_support'] * p['views'] for p in result['items']),
                    np.sum(meta.n_usable.to_numpy() / 64))

    def test_point_photo_drill_keeps_exact_coincident_group_not_nearby_points(self):
        spec = importlib.util.spec_from_file_location('independent_point_service', MODULE.with_name('service.py'))
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
        meta = pd.DataFrame({'global_index': [10, 20, 30, 40],
                             'capture_e': [2600000.5, 2600000.5, 2600000.51, 2600000.5],
                             'capture_n': [1200000.5, 1200000.5, 1200000.5, 1200000.51],
                             'n_usable': [64, 32, 48, 16], 'family': [0, 1, 2, 3]})
        backend = service.Index.__new__(service.Index)
        backend.meta = meta
        backend.spatial = self.index(meta)
        backend.metadata = lambda r: {'global_index': int(meta.global_index.iat[int(r)])}
        backend.member_rows = lambda _: np.array([0, 2], np.int32)
        bbox = [2600000.45, 1200000.45, 2600000.55, 1200000.55]
        point = [2600000.5, 1200000.5]
        self.assertEqual(backend.viewport_photos(bbox)['total'], 4)
        page = backend.viewport_photos(bbox, point=point)
        self.assertEqual(page['total'], 2)
        self.assertEqual([r['global_index'] for r in page['items']], [10, 20])
        matched = backend.viewport_photos(bbox, pattern='fixture', point=point)
        self.assertEqual(matched['total'], 1)
        self.assertEqual([r['global_index'] for r in matched['items']], [10])
        for point in ([float('nan'), 1200000.5], [2600000.5], [2600000.5, 1200000.5, 0]):
            with self.subTest(point=point), self.assertRaises(ValueError):
                backend.viewport_photos(bbox, point=point)


def verify_live_extensions(url='http://127.0.0.1:8770', output=None):
    """Bounded live checks against raw per-view scores, not map internals.

    Uses one 500 m viewport, selected metadata columns and its two pattern
    score coordinates. It never launches an encoder or expands a score tile.
    """
    from collections import defaultdict
    from datetime import datetime, timezone
    import hashlib
    import json
    import time
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError
    import pyarrow.parquet as pq

    data = Path('/media/jubooz/EXTERNAL_2/national_image_structure_20261014')
    output = Path(output or '/media/jubooz/EXTERNAL_2/landscape_index_20261019/LIVE_EXTENSION_FINAL_VERIFICATION.json')
    read = lambda p: json.loads(Path(p).read_text())
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    started = time.monotonic()
    calls = []
    def request(path, expected=200, body=None, headers=None):
        stamp = time.monotonic()
        try:
            response = urlopen(Request(url + path, data=body, headers=headers or {}), timeout=45)
        except HTTPError as error:
            response = error
        raw = response.read()
        assert response.status == expected, (path, response.status, raw[:200])
        calls.append(dict(path=path, status=response.status, seconds=round(time.monotonic() - stamp, 3)))
        return json.loads(raw) if response.headers.get('Content-Type', '').startswith('application/json') else raw

    summary = request('/api/summary')
    assert summary['capabilities']['uploads'] is True
    assert summary['population']['rows'] == 16031413
    bbox = [2600000., 1200000., 2600500., 1200500.]
    filters = [('capture_e', '>=', bbox[0]), ('capture_e', '<', bbox[2]),
               ('capture_n', '>=', bbox[1]), ('capture_n', '<', bbox[3])]
    local = pq.read_table(data / 'metadata.parquet', filters=filters, use_threads=False,
                          columns=['global_index', 'capture_id', 'capture_e', 'capture_n',
                                   'family', 'n_usable', 'usable_bits']).to_pandas()
    metadata = pq.ParquetFile(data / 'metadata.parquet')
    gid_column = metadata.schema_arrow.names.index('global_index')
    row_start = 0
    positions = np.full(len(local), -1, np.int64)
    for group in range(metadata.num_row_groups):
        rg = metadata.metadata.row_group(group)
        stat = rg.column(gid_column).statistics
        chosen = np.flatnonzero((local.global_index.to_numpy() >= stat.min) & (local.global_index.to_numpy() <= stat.max))
        if len(chosen):
            gids = metadata.read_row_group(group, columns=['global_index']).column(0).to_numpy()
            offsets = np.searchsorted(gids, local.global_index.to_numpy()[chosen])
            np.testing.assert_array_equal(gids[offsets], local.global_index.to_numpy()[chosen])
            positions[chosen] = row_start + offsets
        row_start += rg.num_rows
    assert np.all(positions >= 0)
    candidate = read(data / 'candidates/I0010.json')
    thresholds = np.load(data / 'thresholds.npy')[1]
    members = np.ones(len(local), bool)
    for tile in read(data / 'TILES.json'):
        chosen = np.flatnonzero((positions >= tile['start_row']) & (positions < tile['start_row'] + tile['rows']))
        if not len(chosen):
            continue
        raw = np.load(data / 'tiles' / f'{tile["tile"]:05d}.npy', mmap_mode='r')
        offsets = positions[chosen] - tile['start_row']
        for feature in candidate['features']:
            axis, pole = divmod(feature, 2)
            values = np.asarray(raw[offsets, axis], np.float64)
            members[chosen] &= values >= thresholds[pole, axis] if pole else values <= thresholds[pole, axis]
        raw._mmap.close()

    expected = defaultdict(lambda: dict(views=0, matches=0, source_counts=[0] * 5, support_sum=0))
    for i in range(len(local)):
        point = expected[(float(local.capture_e.iat[i]), float(local.capture_n.iat[i]))]
        point['views'] += 1
        point['matches'] += int(members[i])
        point['source_counts'][int(local.family.iat[i])] += 1
        point['support_sum'] += int(local.n_usable.iat[i])
    box = ','.join(map(str, bbox))
    result = request(f'/api/map?bbox={box}&pattern=I0010&pixels=1000')
    assert result['mode'] == 'points' and result['cell_m'] == 0
    assert result['totals'] == dict(views=len(local), matches=int(members.sum()))
    assert len(result['items']) == len(expected)
    for item in result['items']:
        rec = expected[(item['e'], item['n'])]
        for key in ('views', 'matches', 'source_counts'):
            assert item[key] == rec[key], (key, item, rec)
        assert item['rate'] == rec['matches'] / rec['views']
        assert np.isclose(item['mean_support'], rec['support_sum'] / (64 * rec['views']))
    selected = max(result['items'], key=lambda r: (r['matches'] > 0, r['views']))
    point_e, point_n = selected['e'], selected['n']
    at_point = (local.capture_e.to_numpy() == point_e) & (local.capture_n.to_numpy() == point_n)
    for pattern, eligible in [('', at_point), ('I0010', at_point & members)]:
        page = request(f'/api/map/photos?bbox={box}&point={point_e},{point_n}&pattern={pattern}&limit=24')
        assert page['total'] == int(eligible.sum())
        assert page['total'] == selected['matches' if pattern else 'views']
        assert [v['global_index'] for v in page['items']] == np.sort(local.global_index.to_numpy()[eligible])[:24].tolist()
    # Split exactly on a recorded easting: equality must belong only to right.
    split = float(np.sort(local.capture_e.unique())[len(local.capture_e.unique()) // 2])
    totals = []
    for side, region in [('left', [bbox[0], bbox[1], split, bbox[3]]), ('right', [split, bbox[1], bbox[2], bbox[3]])]:
        chosen = local.capture_e.to_numpy() < split if side == 'left' else local.capture_e.to_numpy() >= split
        page = request('/api/map?pattern=I0010&bbox=' + ','.join(map(str, region)))
        assert page['totals'] == dict(views=int(chosen.sum()), matches=int((chosen & members).sum()))
        totals.append(page['totals'])
    assert sum(r['views'] for r in totals) == len(local)
    for pattern, eligible in [('', np.ones(len(local), bool)), ('I0010', members)]:
        ordered = np.sort(local.global_index.to_numpy()[eligible])
        for offset in (0, max(0, len(ordered) - 5)):
            page = request(f'/api/map/photos?bbox={box}&pattern={pattern}&offset={offset}&limit=24')
            assert page['total'] == len(ordered)
            assert [v['global_index'] for v in page['items']] == ordered[offset:offset + 24].tolist()
            for item in page['items']:
                row = local.index[local.global_index == item['global_index']][0]
                assert item['usable_bits_hex'] == f'{int(local.usable_bits.iat[row]):016x}'
    national = request('/api/map?bbox=2480000,1070000,2840000,1310000&pattern=I0010&pixels=500')
    assert national['mode'] == 'cells'
    assert national['totals'] == dict(views=16031413, matches=candidate['joint_count'])
    assert sum(r['views'] for r in national['items']) == 16031413
    assert sum(r['matches'] for r in national['items']) == candidate['joint_count']
    relationships = request('/api/relationships/5674608')
    assert relationships['status'] == 'available'
    assert relationships['provenance']['reference_captures'] == 262144
    assert relationships['provenance']['model'] == summary['model']
    for key in ('joint', 'content', 'configuration'):
        values = [r[key + '_distance'] for r in relationships['neighbors'][key]]
        assert len(values) == 12 and np.isfinite(values).all() and np.all(np.diff(values) >= 0)

    errors = [('/api/map?bbox=nan,0,1,1', 400), ('/api/map?bbox=0,0,0,1', 400),
              ('/api/map?bbox=0,0,1,1&pixels=0', 400), ('/api/map?bbox=0,0,1,1&pattern=NOPE', 400),
              ('/api/map/photos?bbox=0,0,1,1&limit=999', 400),
              ('/api/map/photos?bbox=0,0,1,1&point=nan,0', 400),
              ('/api/relationships/216', 400), ('/api/uploads/' + 'f' * 32, 400),
              ('/uploads/../../etc/passwd', 404), ('/uploads/' + 'f' * 32 + '/input.image', 404)]
    for path, status in errors:
        request(path, expected=status)
    request('/api/uploads', expected=400, body=b'not an image')
    request('/api/uploads', expected=413, body=b'')
    request('/api/uploads', expected=413, body=b'', headers={'Content-Length': str(24 * 2**20 + 1)})
    request('/api/uploads', expected=400, body=b'', headers={'Transfer-Encoding': 'chunked'})
    request('/api/uploads', expected=403, body=b'invalid', headers={'Origin': 'https://external.example'})
    request('/api/uploads', expected=403, body=b'invalid', headers={'Host': 'external.example'})
    request('/api/not-upload', expected=404, body=b'invalid')

    receipt = dict(complete=True, completed_utc=datetime.now(timezone.utc).isoformat(),
                   model=summary['model'], source_complete_sha256=sha(data / 'COMPLETE.json'),
                   source_metadata_sha256=read(data / 'BINDING.json')['metadata_sha256'],
                   component_sha256={p: sha(MODULE.parent / p) for p in ['service.py', 'spatial.py', 'unseen.py', 'uploads.py', 'relationships.py']},
                   verification_source_sha256=sha(__file__),
                   exact_viewport=dict(bbox=bbox, original_photographs=len(local), matching_photographs=int(members.sum()), exact_positions=len(expected), compared_against='original metadata plus two raw per-view score coordinates', exact_coincident_counts=True, exact_source_counts=True, exact_support=True, half_open_boundary_split=split),
                   exact_point_drill=dict(e=point_e, n=point_n, photographs=selected['views'], matches=selected['matches'], all_ids_exact=True),
                   national_totals=national['totals'], reference_bank_scope_checked=True,
                   invalid_http_requests_rejected=len(errors) + 7,
                   model_forward_executed=False, full_corpus_scores_scanned=False,
                   seconds=round(time.monotonic() - started, 3), calls=calls)
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(receipt, indent=2) + '\n')
    temporary.replace(output)
    print(json.dumps({k: receipt[k] for k in ['complete', 'exact_viewport', 'national_totals', 'invalid_http_requests_rejected', 'seconds']}, indent=2))
    return receipt


if __name__ == '__main__':
    import sys
    if '--live' in sys.argv:
        verify_live_extensions()
    else:
        unittest.main(verbosity=2)
