"""Generated, small-file checks for the local national A inspector."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from . import national_a_viewer as v
except ImportError:
    import national_a_viewer as v


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


class ViewerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.m = base / 'materialized'; self.r = base / 'retrieval'
        self.m.mkdir(); self.r.mkdir()
        self.ids = np.array([100, 101, 102], np.int64)
        np.save(self.m / 'anchors.npy', self.ids)
        anchor_sha = hashlib.sha256(self.ids.tobytes()).hexdigest()
        binding = dict(schema='national_a_materialize/1', chunk_size=2,
                       anchor_count=3, anchor_ids_sha256=anchor_sha)
        write_json(self.m / 'binding.json', binding)
        bind_sha = v.sha(self.m / 'binding.json')
        for index, ids in enumerate((self.ids[:2], self.ids[2:])):
            start = index * 2
            count = len(ids)
            pos = np.arange(start, start + count)
            fields = dict(capture_id=ids,
                capture_e=np.array([2600000., 2750000., 2800000.])[pos],
                capture_n=np.full(count, 1200000.), group_id=np.array([1, 2, 3])[pos],
                source_code=np.array([0, 1, 3])[pos], capture_track=np.zeros(count, np.int8),
                year=np.array([2020, -1, 2022])[pos], season=np.array([1, 0, 3])[pos],
                source_offset_m=np.full(count, 1.5),
                supported=np.ones((count, 4), bool), donor_count=np.full((count, 4), 12),
                group_count=np.full((count, 4), 3), ess=np.full((count, 4), 10.),
                trace_variance=np.full((count, 4), 2.),
                source_counts=np.tile([8, 2, 1, 1], (count, 4, 1)),
                source_weight_mass=np.tile([.5, .25, .125, .125], (count, 4, 1)),
                season_counts=np.tile([0, 12, 0, 0, 0], (count, 4, 1)),
                season_weight_mass=np.tile([0, 1, 0, 0, 0], (count, 4, 1)),
                year_min=np.full((count, 4), 2020), year_max=np.full((count, 4), 2022),
                year_distinct=np.full((count, 4), 2), year_unknown_count=np.zeros((count, 4), int),
                same_group_removed=np.zeros((count, 4), int))
            path = self.m / 'chunks' / f'chunk_{index:06d}.npz'
            path.parent.mkdir(exist_ok=True)
            np.savez(path, **fields)
            write_json(path.with_suffix('.json'), dict(binding_sha256=bind_sha,index=index,start=start,
                stop=start+count,rows=count,anchor_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                metadata_identity=v.identity(path),metadata_sha256=v.sha(path)))
        qual = dict(admitted=True,binding_sha256=bind_sha,panel_ids_sha256='panel')
        write_json(self.r / 'qualification.json', qual)
        write_json(self.r / 'search_run.json', dict(binding_sha256=bind_sha,
            anchor_ids_sha256=anchor_sha,qualification_sha256=v.sha(self.r / 'qualification.json'),
            query_chunk_size=2,query_count=3,chunk_count=2))
        for index, ids in enumerate((self.ids[:2], self.ids[2:])):
            start = index * 2
            records = []
            for query_id in ids:
                for channel in ('local', 'context500'):
                    for family in v.FAMILY:
                        for list_type in ('raw', 'diverse'):
                            selected = int(query_id) == 100 and channel == 'local' and \
                                family == 'Mapillary' and list_type == 'raw'
                            records.append(dict(query_id=int(query_id), channel=channel,
                                target_family=family, list=list_type,
                                partner_ids=[101] if selected else [],
                                exact_l2=[1.23456789] if selected else [],
                                eligible_candidate_count=1 if selected else 0,
                                candidate_count=3 if selected else 0,search_depth=256,
                                list_shortfall=7 if selected else 8,support_label=1))
            write_json(self.r / 'search_chunks' / f'chunk_{index:06d}.json', dict(
                binding_sha256=bind_sha,panel_ids_sha256='panel',
                qualification_sha256=v.sha(self.r / 'qualification.json'),
                chunk_index=index,query_chunk_size=2,start=start,stop=start+len(ids),
                query_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),records=records))
        def fake_loader(ids, directory, cached_only):
            return {i: dict(capture_id=i, status='missing', views=[], missing_views=[0,1,2,3])
                    for i in ids}
        self.viewer = v.NationalAViewer(self.m, self.r, base / 'photos', photo_loader=fake_loader)
        actual_import = __import__
        def guarded_import(name, *args, **kwargs):
            if name.endswith('package_a_atlas'):
                raise AssertionError('Synthetic test attempted real photo adapter import')
            return actual_import(name, *args, **kwargs)
        guard = patch('builtins.__import__', side_effect=guarded_import)
        guard.start()
        self.addCleanup(guard.stop)

    def test_exact_id_nearby_and_retained_match(self):
        result = self.viewer.query(capture_id=100)
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['anchor']['capture_id'], 100)
        self.assertEqual(result['anchor']['contexts'][2]['source_weight_mass'], [.5, .25, .125, .125])
        listing = next(x for x in result['matches']['lists'] if x['channel'] == 'local' and
                       x['target_family'] == 'Mapillary' and x['list_type'] == 'raw')
        match = listing['items'][0]
        self.assertEqual(match['capture_id'], 101)
        self.assertEqual(match['exact_l2'], 1.23456789)
        self.assertEqual(match['straight_line_km'], 150.)
        near = self.viewer.query(e=2_751_000, n=1_200_000)
        self.assertEqual(near['anchor']['capture_id'], 101)
        self.assertEqual(near['anchor']['requested_position_distance_m'], 1000.)

    def test_pending_and_binding_refusal(self):
        (self.r / 'search_run.json').unlink()
        result = self.viewer.query(capture_id=100)
        self.assertEqual(result['matches']['status'], 'pending')
        path = self.m / 'chunks/chunk_000000.json'
        receipt = json.loads(path.read_text()); receipt['metadata_sha256'] = 'bad'
        write_json(path, receipt)
        fresh = v.NationalAViewer(self.m, self.r, self.m / 'photos')
        with self.assertRaisesRegex(ValueError, 'receipt changed'):
            fresh.query(capture_id=100)

    def test_photos_require_selected_ids_and_cap(self):
        with self.assertRaises(PermissionError):
            self.viewer.photos(100, [102])
        with self.assertRaises(ValueError):
            self.viewer.photos(100, list(range(9)))
        result = self.viewer.photos(100, [101])
        self.assertEqual(set(result['photographs']), {'100', '101'})
        self.assertEqual(result['photographs']['101']['views'], [])

    def test_tampered_partner_cannot_reach_photo_adapter(self):
        path = self.r / 'search_chunks/chunk_000000.json'
        packet = json.loads(path.read_text())
        target = next(r for r in packet['records'] if r['query_id'] == 100 and
                      r['target_family'] == 'Mapillary' and r['list'] == 'raw' and r['channel'] == 'local')
        target['partner_ids'] = [102]  # Apple, outside target provider.
        write_json(path, packet)
        self.viewer._photo_loader = lambda *args, **kwargs: self.fail('photo adapter reached')
        with self.assertRaisesRegex(ValueError, 'provider/group/distance gate'):
            self.viewer.photos(100, [102])

    def test_missing_and_duplicate_query_lists_block_photos(self):
        path = self.r / 'search_chunks/chunk_000000.json'
        packet = json.loads(path.read_text())
        packet['records'] = [r for r in packet['records'] if r['query_id'] != 101]
        write_json(path, packet)
        with self.assertRaisesRegex(ValueError, 'lacks required'):
            self.viewer.photos(101, [])
        packet['records'] = [r for r in packet['records'] if r['query_id'] == 100]
        packet['records'].append(dict(packet['records'][0]))
        write_json(path, packet)
        with self.assertRaisesRegex(ValueError, 'duplicate list'):
            self.viewer.photos(100, [])


if __name__ == '__main__':
    unittest.main()
