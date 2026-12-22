"""Small completion and no-fallback checks; never reads production scores."""
import json
from pathlib import Path
import tempfile
import unittest

from webapp_v2 import current_manifold_data as manifold


class NationalBuildGateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.source = Path(self.temporary.name)
        (self.source/'parts').mkdir()
        (self.source/'references').mkdir()
        self.write('PLAN.json', {'reference_settings': {'rows_per_shard': 1}})
        self.identity = manifold.sha(self.source/'PLAN.json')
        files = []
        for shard in range(2):
            name = f'parts/{shard:03d}_000000.parquet'
            # The fast gate verifies inventory and existence; the score
            # packager separately verifies Parquet bytes and column values.
            (self.source/name).write_bytes(b'placeholder')
            files.append({'file': name, 'rows': 2,
                          'sha256': manifold.sha(self.source/name)})
            self.write(f'references/{shard:03d}.json',
                       {'identity_hash': self.identity, 'rows': [{'capture_id': shard}]})
        status = {'ok': 1, 'numerical_precision_not_met': 2,
                  'truth_outside_swiss_domain': 1}
        self.receipt = dict(schema='conditional-geography-national-v1', complete=True,
            model=manifold.MODEL, axes=manifold.AXES, captures=4, expected_captures=4,
            in_domain_captures=3, scored_captures=3, precision_target_met_captures=1,
            status_counts=status, files=files, identity_hash=self.identity,
            validation=dict(status_counts=status, finite_in_domain_estimates=3,
                precision_target_met_captures=1, numerical_reference_rows=2))
        self.write('NATIONAL.json', self.receipt)

    def write(self, name, value):
        (self.source/name).write_text(json.dumps(value))

    def check(self):
        return manifold.require_complete_national(self.source,
            expected_captures=4, expected_shards=2)

    def test_finite_flagged_estimates_remain_in_completed_population(self):
        result = self.check()
        self.assertEqual(result['captures'], 4)
        self.assertEqual(result['scored_captures'], 3)
        self.assertEqual(result['precision_target_met_captures'], 1)

    def test_row_complete_receipt_cannot_hide_missing_references(self):
        (self.source/'references/001.json').unlink()
        with self.assertRaisesRegex(ValueError, 'reference shard 1 is missing'):
            self.check()

    def test_reference_must_belong_to_same_plan(self):
        self.write('references/001.json', {'identity_hash': 'stale', 'rows': [{'capture_id': 1}]})
        with self.assertRaisesRegex(ValueError, 'incomplete or stale'):
            self.check()

    def test_reference_capture_cannot_be_counted_twice(self):
        self.write('references/001.json', {'identity_hash': self.identity, 'rows': [{'capture_id': 0}]})
        with self.assertRaisesRegex(ValueError, 'repeated capture ID'):
            self.check()

    def test_partial_generation_is_rejected(self):
        self.receipt['complete'] = False
        self.write('NATIONAL.json', self.receipt)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.check()

    def test_duplicate_part_is_rejected(self):
        self.receipt['files'][1] = self.receipt['files'][0]
        self.write('NATIONAL.json', self.receipt)
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            self.check()

    def test_inconsistent_finite_population_is_rejected(self):
        self.receipt['scored_captures'] = 4
        self.write('NATIONAL.json', self.receipt)
        with self.assertRaisesRegex(ValueError, 'status counts'):
            self.check()


class ManifoldFallbackTests(unittest.TestCase):
    def test_missing_new_package_leaves_existing_manifest_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            path = stage/'atlas/current_manifold/MANIFOLD.json'
            path.parent.mkdir(parents=True)
            original = b'{"metric_id":"earlier-metric","keep":"exact bytes"}\n'
            path.write_bytes(original)
            with self.assertRaisesRegex(ValueError, 'no earlier metric fallback'):
                manifold.package_current_manifold(stage)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_wrong_new_metric_is_rejected_before_geometry_read(self):
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory)
            path = stage/'atlas/plonk_field/PLONK_FIELD.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(schema='plonk-capture-field-v1', complete=True,
                model=manifold.MODEL, axes=manifold.AXES, metric_id=manifold.METRIC,
                captures=manifold.CAPTURES, manifold_summary={'rows': manifold.ROWS})))
            with self.assertRaisesRegex(ValueError, 'matching per-capture'):
                manifold.package_current_manifold(stage)
            self.assertFalse((stage/'atlas/current_manifold').exists())


if __name__ == '__main__':
    unittest.main()
