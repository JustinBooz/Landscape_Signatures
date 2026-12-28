"""Known-answer, generated-only tests of projected identity qualification."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from . import row_group_identity as Q


class ProjectedIdentity(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='generated_row_group_identity_')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'generated.parquet'

    def write(self, ids, group_size=2):
        table = pa.table({'global_index': pa.array(ids, type=pa.int64()),
                          'feature_trap': pa.array(['MUST_NOT_READ_' + str(i) for i in range(len(ids))])})
        pq.write_table(table, self.path, row_group_size=group_size)
        return Q.file_identity(self.path)

    def limits(self, **changes):
        values = dict(max_file_bytes=1 << 20, max_read_bytes=1 << 20, max_footer_bytes=1 << 18,
                      max_rows=1000, max_row_groups=20, max_rows_per_group=100,
                      max_allowed_ids=100, max_ram_bytes=64 << 20)
        values.update(changes)
        return Q.Limits(**values)

    def qualify(self, identity, allowed, **kwargs):
        return Q.qualify_row_groups(self.path, expected_identity=identity, allowed_ids=allowed,
                                    expected_allowed_sha256=Q.allowed_digest(allowed),
                                    limits=kwargs.pop('limits', self.limits()), **kwargs)

    def test_gapped_safe_ids_repeats_multiple_groups_and_projection_trap(self):
        identity = self.write([1, 5, 5, 9, 9, 1], group_size=3)
        original = pq.ParquetFile
        calls = []

        class Trap:
            def __init__(self, *args, **kwargs):
                self.parquet = original(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self.parquet, name)

            def read_row_group(self, index, *, columns, use_threads):
                assert columns == ['global_index'] and use_threads is False
                calls.append((index, tuple(columns)))
                return self.parquet.read_row_group(index, columns=columns, use_threads=use_threads)

        with patch.object(pq, 'ParquetFile', Trap):
            result = self.qualify(identity, {1, 5, 9})
        self.assertTrue(result['qualified'])
        self.assertEqual(calls, [(0, ('global_index',)), (1, ('global_index',))])
        self.assertEqual(result['counts'], dict(admitted=6, unadmitted=0, foreign=0, unknown=0, null=0))
        self.assertEqual(result['distinct_admitted_ids_seen'], 3)
        self.assertEqual(result['repeated_admitted_rows'], 3)
        self.assertEqual(len(result['row_groups']), 2)
        self.assertFalse(result['source_digest_verified'])
        self.assertEqual(len(result['projected_ids_sha256']), 64)

    def test_mixed_unadmitted_foreign_unknown_and_null_all_refuse(self):
        identity = self.write([1, 3, 9, 7, None, 5], group_size=3)
        result = self.qualify(identity, {1, 5}, known_unadmitted_ids={3}, foreign_ids={9})
        self.assertFalse(result['qualified'])
        self.assertEqual(result['counts'], dict(admitted=2, unadmitted=1, foreign=1, unknown=1, null=1))
        self.assertFalse(result['row_groups'][0]['qualified'])
        self.assertFalse(result['row_groups'][1]['qualified'])
        parquet = pq.ParquetFile(self.path)
        expected_decoded_max = max(parquet.read_row_group(i, columns=['global_index']).nbytes
                                   for i in range(parquet.metadata.num_row_groups))
        self.assertEqual(result['cost']['decoded_projected_bytes_max'], expected_decoded_max)

    def test_frozen_allowed_digest_and_disjoint_sets_required(self):
        identity = self.write([1, 5])
        with self.assertRaisesRegex(Q.InvalidQualification, 'frozen digest'):
            Q.qualify_row_groups(self.path, expected_identity=identity, allowed_ids={1},
                                 expected_allowed_sha256=Q.allowed_digest({1, 5}), limits=self.limits())
        with self.assertRaisesRegex(Q.InvalidQualification, 'pairwise disjoint'):
            self.qualify(identity, {1, 5}, foreign_ids={5})
        with self.assertRaisesRegex(Q.InvalidQualification, 'non-int64'):
            self.qualify(identity, {True, 5})

    def test_source_identity_before_and_after_projected_read(self):
        identity = self.write([1, 5])
        with self.assertRaises(Q.IdentityDrift):
            self.qualify([*identity[:2], identity[2] + 1, *identity[3:]], {1, 5})
        original = pq.ParquetFile
        path = self.path

        class Drift:
            def __init__(self, *args, **kwargs):
                self.parquet = original(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self.parquet, name)

            def read_row_group(self, index, *, columns, use_threads):
                value = self.parquet.read_row_group(index, columns=columns, use_threads=use_threads)
                with path.open('ab') as handle:
                    handle.write(b'changed after the projected read')
                return value

        with patch.object(pq, 'ParquetFile', Drift):
            with self.assertRaisesRegex(Q.IdentityDrift, 'changed during'):
                self.qualify(identity, {1, 5})

    def test_explicit_file_footer_read_row_group_row_and_ram_caps(self):
        identity = self.write([1, 5, 9, 1], group_size=2)
        for changes in (dict(max_file_bytes=1), dict(max_footer_bytes=1), dict(max_read_bytes=1),
                        dict(max_rows=3), dict(max_row_groups=1), dict(max_rows_per_group=1),
                        dict(max_ram_bytes=1)):
            with self.subTest(changes):
                with self.assertRaises(Q.BudgetExceeded):
                    self.qualify(identity, {1, 5, 9}, limits=self.limits(**changes))

    def test_ram_preflight_precedes_id_set_and_digest_copies(self):
        identity = self.write([1])
        allowed = tuple(range(40_000))
        with patch.object(Q, '_ids', side_effect=AssertionError('ID copying started')):
            with self.assertRaisesRegex(Q.BudgetExceeded, 'RAM budget'):
                Q.qualify_row_groups(self.path, expected_identity=identity, allowed_ids=allowed,
                                     expected_allowed_sha256='not reached',
                                     limits=self.limits(max_allowed_ids=40_000, max_ram_bytes=16 << 20))

    def test_rejected_integer_values_have_distinct_projected_digests(self):
        negative = []
        for value in (-1, -2):
            negative.append(self.qualify(self.write([value]), {1}))
        self.assertTrue(all(r['counts']['unknown'] == 1 and not r['qualified'] for r in negative))
        self.assertNotEqual(negative[0]['projected_ids_sha256'], negative[1]['projected_ids_sha256'])

        oversized = []
        for value in ((1 << 63), (1 << 63) + 1):
            pq.write_table(pa.table({'global_index': pa.array([value], type=pa.uint64())}), self.path)
            oversized.append(self.qualify(Q.file_identity(self.path), {1}))
        self.assertTrue(all(r['counts']['unknown'] == 1 and not r['qualified'] for r in oversized))
        self.assertNotEqual(oversized[0]['projected_ids_sha256'], oversized[1]['projected_ids_sha256'])


if __name__ == '__main__':
    unittest.main()
