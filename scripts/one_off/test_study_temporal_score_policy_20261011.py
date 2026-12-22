"""Regression cases for the observed low-support fallback and finite-score gate."""
import unittest
import numpy as np
from study_temporal_score_policy_20261011 import primary_pair_scores


class TemporalPrimaryScorePolicyTests(unittest.TestCase):
    def setUp(self):
        self.valid = np.linspace(-1, 1, 2112, dtype=np.float32)

    def test_missing_primary_is_rejected_even_with_valid_alternative(self):
        result, reasons = primary_pair_scores(
            {'crop': None, 'sphere_h': self.valid}, {'crop': self.valid})
        self.assertIsNone(result)
        self.assertEqual(reasons, ['before:missing_primary_crop_score'])

    def test_valid_primary_is_preserved_without_alternative_substitution(self):
        after = self.valid + 1
        result, reasons = primary_pair_scores(
            {'crop': self.valid, 'sphere_h': np.zeros(2112)},
            {'crop': after, 'sphere_h': np.ones(2112)})
        self.assertEqual(reasons, [])
        np.testing.assert_array_equal(result[0], self.valid)
        np.testing.assert_array_equal(result[1], after)

    def test_nonfinite_primary_is_not_a_supported_observation(self):
        for value in (np.nan, np.inf):
            broken = self.valid.copy()
            broken[123] = value
            result, reasons = primary_pair_scores({'crop': self.valid}, {'crop': broken, 'sphere_h': self.valid})
            self.assertIsNone(result)
            self.assertEqual(reasons, ['after:nonfinite_primary_score'])

    def test_shape_mismatch_is_not_silently_broadcast(self):
        result, reasons = primary_pair_scores({'crop': self.valid}, {'crop': self.valid[:512]})
        self.assertIsNone(result)
        self.assertEqual(reasons, ['after:wrong_primary_score_shape'])


if __name__ == '__main__':
    unittest.main()
