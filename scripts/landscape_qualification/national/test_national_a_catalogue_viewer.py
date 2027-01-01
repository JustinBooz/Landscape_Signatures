"""Bounded synthetic and first-shard checks for the partial catalogue viewer."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from national_a_catalogue_viewer import CatalogueViewer, DEFAULT_ROOT, digest, identity


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class PartialViewerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        cat = self.root / 'catalogue_20270101'
        scope = cat / 'full'
        ids = np.array([11, 22, 33], np.int64)
        (self.root / 'materialized').mkdir()
        np.save(self.root / 'materialized' / 'anchors.npy', ids)
        ids_sha = hashlib.sha256(ids.tobytes()).hexdigest()
        write_json(cat / 'binding.json', dict(schema='national_a_catalogue_binding/1', anchor_count=3,
            anchor_ids_sha256=ids_sha, query_chunk_size=2, top_k=8,
            channel_names=['local', 'context500'], provider_names=['Google', 'Mapillary', 'Apple']))
        write_json(scope / 'scope.json', dict(schema='national_a_catalogue_scope/1', mode='full',
            binding_sha256=digest(cat / 'binding.json'), query_ids_sha256=ids_sha,
            query_count=3, query_chunk_size=2))
        write_json(scope / 'progress.json', dict(schema='national_a_catalogue_progress/1',
            binding_sha256=digest(cat / 'binding.json'), rows_completed=2, target_rows=3,
            chunks_completed=1, target_chunks=2, complete=False, updated_unix=1,
            eta_seconds=None, paused_reason=None))
        arrays = dict(query_id=ids[:2], channel_available=np.array([[True, True], [True, False]]))
        for kind in ('raw', 'diverse'):
            match_ids = np.full((2, 2, 3, 8), -1, np.int64)
            distances = np.full((2, 2, 3, 8), np.nan, np.float64)
            counts = np.zeros((2, 2, 3), np.uint8)
            shortfalls = np.full((2, 2, 3), 8, np.uint8)
            match_ids[0, 0, 0, 0] = 999
            distances[0, 0, 0, 0] = 1.25
            counts[0, 0, 0] = 1
            shortfalls[0, 0, 0] = 7
            arrays[f'{kind}_id'] = match_ids
            arrays[f'{kind}_l2'] = distances
            arrays[f'{kind}_count'] = counts
            arrays[f'{kind}_shortfall'] = shortfalls
        base = scope / 'shards' / 'chunk_000000'
        base.parent.mkdir()
        np.savez_compressed(base.with_suffix('.npz'), **arrays)
        self.payload = base.with_suffix('.npz')
        self.marker = base.with_suffix('.json')
        write_json(self.marker, dict(schema='national_a_catalogue_shard/1', index=0, start=0, stop=2, rows=2,
            scope_sha256=digest(scope / 'scope.json'), query_ids_sha256=hashlib.sha256(ids[:2].tobytes()).hexdigest(),
            payload_identity=identity(self.payload), payload_sha256=digest(self.payload)))
        self.viewer = CatalogueViewer(self.root)

    def test_partial_pending_missing_and_context_mask(self):
        self.assertEqual(self.viewer.query(33)['status'], 'pending')
        self.assertEqual(self.viewer.query(44)['status'], 'missing')
        first = self.viewer.query(11)
        self.assertEqual(len(first['lists']), 12)
        self.assertEqual(first['lists'][0]['items'], [{'capture_id': 999, 'exact_l2': 1.25}])
        second = self.viewer.query(22)
        self.assertEqual(second['lists'][0]['status'], 'ready')
        self.assertEqual(second['lists'][6]['status'], 'missing')
        self.assertEqual(self.viewer.status()['rows_completed'], 2)

    def test_corrupt_receipt_rejected(self):
        marker = json.loads(self.marker.read_text())
        marker['payload_sha256'] = 'wrong'
        write_json(self.marker, marker)
        with self.assertRaisesRegex(ValueError, 'receipt or payload differs'):
            self.viewer.query(11)

    def test_photos_are_selected_exact_and_cached_by_default(self):
        calls = []
        def adapter(ids, directory, cached_only):
            calls.append((ids, directory, cached_only))
            return {i: {'capture_id': i, 'views': [], 'missing_views': ['unavailable']} for i in ids}
        self.viewer.photo_loader = adapter
        self.assertEqual(self.viewer.photos(11, 'local', 'Google', 'raw', [999])['status'], 'ready')
        self.assertEqual(calls[0][0], [11, 999])
        self.assertTrue(calls[0][2])
        with self.assertRaisesRegex(ValueError, 'outside selected'):
            self.viewer.photos(11, 'local', 'Google', 'raw', [123])
        self.assertEqual(len(calls), 1)

    def test_first_saved_shard_parity(self):
        if not (DEFAULT_ROOT / 'catalogue_20270101/full/shards/chunk_000000.json').exists():
            self.skipTest('First national shard unavailable')
        actual = CatalogueViewer(DEFAULT_ROOT)
        path = DEFAULT_ROOT / 'catalogue_20270101/full/shards/chunk_000000.npz'
        with np.load(path, allow_pickle=False) as z:
            for row, cid in enumerate(z['query_id']):
                cid = int(cid)
                response = actual.query(cid)
                self.assertEqual(response['status'], 'ready')
                self.assertEqual(response['capture_id'], cid)
                for ci, channel in enumerate(('local', 'context500')):
                    for pi, provider in enumerate(('Google', 'Mapillary', 'Apple')):
                        for kind in ('raw', 'diverse'):
                            listed = next(x for x in response['lists'] if x['channel'] == channel and x['provider'] == provider and x['list'] == kind)
                            if not bool(z['channel_available'][row, ci]):
                                self.assertEqual(listed['status'], 'missing')
                                continue
                            count = int(z[f'{kind}_count'][row, ci, pi])
                            self.assertEqual([x['capture_id'] for x in listed['items']], z[f'{kind}_id'][row, ci, pi, :count].tolist())
                            self.assertEqual([x['exact_l2'] for x in listed['items']], z[f'{kind}_l2'][row, ci, pi, :count].tolist())
                            self.assertEqual(listed['shortfall'], int(z[f'{kind}_shortfall'][row, ci, pi]))


if __name__ == '__main__':
    unittest.main()
