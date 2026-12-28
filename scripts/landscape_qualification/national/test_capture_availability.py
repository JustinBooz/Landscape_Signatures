"""Known-answer generated fixtures for national capture availability; no actual-row access."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from . import capture_availability as C


class CaptureAvailabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='capture_availability_generated_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source.parquet'
        self.output = self.root / 'result'

    def fixture(self, ids=None, type_override=None):
        ids = [0, 1, 2, 3, 4, 5] if ids is None else ids
        n = len(ids)
        values = dict(
            capture_id=ids, source_code=[0, 0, 0, 1, None, 99],
            capture_track=[0, 0, 1, 2, 0, 99],
            development_only=[False, False, True, None, True, False],
            capture_supported=[True, True, False, True, None, True],
            coord_basis=[0, 1, 2, 3, None, 99],
            capture_e=[1.0, 3.0, 5.0, None, float('nan'), 9.0],
            capture_n=[2.0, 4.0, 6.0, 7.0, 8.0, 10.0],
            date_resolution=[3, 4, 0, 6, None, 99],
            date_basis=[0, 1, 0, 1, None, 99],
            year=[2020, 2021, 0, None, 2022, 2023],
            season=[0, 1, 2, 3, None, 99],
            census_captured_at=[1, 0, None, 2, -1, 3],
            census_matched=[True, False, True, None, True, True],
            sequence_id=['a', ' ', 'b', None, 'c', 'd'],
            creator_id=[1, 0, -1, None, 2, 3],
            identity_stratum=[0, 1, 2, 3, None, 99],
            n_rows=[2, 1, 3, 1, 2, 4],
            n_supported_views=[2, 0, 1, 1, None, 2],
            feature_trap=['DO_NOT_READ'] * 6,
        )
        arrays = {}
        for name, seq in values.items():
            dtype = type_override if name == 'capture_id' and type_override else C.TYPES.get(name, 'string')
            arrays[name] = pa.array(seq[:n], type=pa.type_for_alias(dtype))
        pq.write_table(pa.table(arrays), self.source, row_group_size=2)
        return hashlib.sha256(self.source.read_bytes()).hexdigest()

    def run_census(self, sha, *, output=None, rows=6, caps=None):
        return C.census(self.source, sha, rows, output or self.output, caps or C.Caps())

    def test_hand_known_counts_invalid_buckets_and_projection(self):
        sha = self.fixture()
        original = pq.ParquetFile
        projections = []
        class Spy:
            def __init__(self, *args, **kwargs):
                self.parquet = original(*args, **kwargs)
                self.pre_buffer = kwargs.get('pre_buffer')
            def __getattr__(self, name): return getattr(self.parquet, name)
            def iter_batches(self, *, batch_size, columns, use_threads):
                self.assert_projection(batch_size, columns, use_threads)
                projections.append(tuple(columns))
                yield from self.parquet.iter_batches(batch_size=batch_size, columns=columns, use_threads=use_threads)
            def assert_projection(self, batch_size, columns, use_threads):
                assert batch_size == 16384 and columns == list(C.COLUMNS) and use_threads is False
                assert self.pre_buffer is False
        with patch.object(pq, 'ParquetFile', Spy):
            result = self.run_census(sha)
        self.assertEqual(projections, [C.COLUMNS])
        self.assertEqual(result['counted_rows'], 6)
        self.assertEqual(sum(x['captures'] for x in result['strata']), 6)
        self.assertEqual(sum(x.get('finite_coords', 0) for x in result['strata']), 4)
        self.assertEqual(sum(x.get('finite_coords_basis_own_manifest', 0) for x in result['strata']), 1)
        self.assertEqual(sum(x.get('finite_coords_basis_census', 0) for x in result['strata']), 1)
        self.assertEqual(sum(x.get('finite_coords_basis_pair_anchor', 0) for x in result['strata']), 1)
        self.assertEqual(sum(x.get('positive_year', 0) for x in result['strata']), 4)
        self.assertEqual(sum(x.get('date_resolution_day_or_finer', 0) for x in result['strata']), 2)
        self.assertEqual(sum(x.get('joint_recorded_field_availability', 0) for x in result['strata']), 1)
        self.assertEqual(sum(x.get('sum_n_rows', 0) for x in result['strata']), 13)
        self.assertEqual(sum(x.get('sum_n_supported_views', 0) for x in result['strata']), 6)
        self.assertEqual(result['enum_buckets']['source_code']['null'], 1)
        self.assertEqual(result['enum_buckets']['source_code']['invalid'], 1)
        self.assertEqual(result['enum_buckets']['date_resolution']['null'], 1)
        self.assertEqual(result['enum_buckets']['date_resolution']['invalid'], 1)
        for hist in result['histograms'].values():
            self.assertEqual(sum(x['captures'] for x in hist), 6)
        self.assertEqual(result['campaign_verification_field'], 'absent')
        self.assertEqual(result['cost']['full_hash_bytes'], self.source.stat().st_size)
        self.assertGreater(result['cost']['parquet_logical_read_bytes'], 0)
        self.assertTrue((self.output/'result.json').exists())
        completion = json.loads((self.output/'completion.json').read_text())
        self.assertEqual(completion['result_sha256'], hashlib.sha256((self.output/'result.json').read_bytes()).hexdigest())
        self.assertEqual(completion['cost']['full_hash_bytes'], self.source.stat().st_size)
        self.assertGreaterEqual(completion['cost']['wall_seconds'], result['cost']['wall_seconds'])

    def test_bad_hash_refuses_before_body_decode(self):
        self.fixture()
        original = pq.ParquetFile
        class NoDecode:
            def __init__(self, *args, **kwargs): self.parquet = original(*args, **kwargs)
            def __getattr__(self, name): return getattr(self.parquet, name)
            def iter_batches(self, **kwargs): raise AssertionError('body decoded')
        with patch.object(pq, 'ParquetFile', NoDecode):
            with self.assertRaisesRegex(C.Refusal, 'SHA-256'):
                self.run_census('0' * 64)
        self.assertFalse(self.output.exists())

    def test_wrong_type_and_noncontiguous_key_refuse(self):
        sha = self.fixture(type_override='int32')
        with self.assertRaisesRegex(C.Refusal, 'wrong-type'):
            self.run_census(sha)
        self.assertFalse(self.output.exists())
        sha = self.fixture(ids=[0, 2, 2, 3, 4, 5])
        with self.assertRaisesRegex(C.Refusal, 'contiguous'):
            self.run_census(sha)
        self.assertFalse(self.output.exists())

    def test_read_batch_output_and_existing_output_caps(self):
        sha = self.fixture()
        with self.assertRaises(C.Refusal):
            self.run_census(sha, caps=C.Caps(max_read_bytes=1))
        with self.assertRaisesRegex(C.Refusal, 'Decoded batch'):
            self.run_census(sha, caps=C.Caps(max_batch_bytes=1))
        with self.assertRaisesRegex(C.Refusal, 'output byte'):
            self.run_census(sha, caps=C.Caps(max_output_bytes=1))
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        with self.assertRaisesRegex(C.Refusal, 'new directory'):
            self.run_census(sha)

    def test_path_drift_during_projected_batches_refuses(self):
        sha = self.fixture()
        original = pq.ParquetFile
        path = self.source
        class Drift:
            def __init__(self, *args, **kwargs): self.parquet = original(*args, **kwargs)
            def __getattr__(self, name): return getattr(self.parquet, name)
            def iter_batches(self, **kwargs):
                for batch in self.parquet.iter_batches(**kwargs):
                    with path.open('ab') as handle: handle.write(b'drift')
                    yield batch
                    return
        with patch.object(pq, 'ParquetFile', Drift):
            with self.assertRaisesRegex(C.Refusal, 'drift'):
                self.run_census(sha)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
