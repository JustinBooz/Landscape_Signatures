"""Independent algebra and numerical behavior checks for bounded pair reads."""
import unittest

import numpy as np

try:
    from .biel_family_query import invariant_distances
    from .biel_pair_distances import BLOCKS, batchpairs
except ImportError:  # direct script invocation
    from biel_family_query import invariant_distances
    from biel_pair_distances import BLOCKS, batchpairs


class PairDistanceTests(unittest.TestCase):
    def test_matches_reference_query_for_all_blocks(self):
        rng = np.random.default_rng(3021)
        bank = (rng.normal(size=(3, 7, 3, 3)) + 1j*rng.normal(size=(3, 7, 3, 3))).astype(np.complex128)
        result = batchpairs({'dense': bank}, [1, 2], [0, 0])
        named = dict(zip(result['metric_names'], result['values'].T))
        for block in BLOCKS:
            exact = invariant_distances(bank, 0, block, return_terms=True)
            for term, truth in [('distance', exact['distance']), ('unit_distance', exact['unit_distance']),
                                ('self_left', exact['self']), ('self_right', exact['reference_self']),
                                ('twice_cross', exact['twice_cross'])]:
                np.testing.assert_allclose(named[f'dense.{block}.{term}'], truth[[1, 2]], rtol=2e-13, atol=2e-12)

    def test_independent_yaw_and_zero_nan_support(self):
        rng = np.random.default_rng(90)
        base = (rng.normal(size=(1, 5, 3, 3)) + 1j*rng.normal(size=(1, 5, 3, 3))).astype(np.complex128)
        yaw = 0.83
        rotated = base.copy()
        for m in (1, 2):
            rotated[:, :, :, m] *= np.exp(1j*m*yaw)
        bank = np.concatenate([base, rotated, np.zeros_like(base), np.full_like(base, np.nan)])
        got = batchpairs({'dense': bank}, [0, 0, 2, 0], [1, 2, 2, 3],
                         relationship_rates={'known_fraction': np.array([.2, .6, 0, np.nan])})
        col = dict(zip(got['metric_names'], got['values'].T))
        for block in ('K2', 'K3'):
            self.assertLess(col[f'dense.{block}.distance'][0], 1e-9)
            self.assertLess(col[f'dense.{block}.unit_distance'][0], 1e-9)
            self.assertTrue(np.isnan(col[f'dense.{block}.unit_distance'][1]))
            self.assertTrue(np.isnan(col[f'dense.{block}.unit_distance'][2]))
            self.assertTrue(np.isnan(col[f'dense.{block}.distance'][3]))
        self.assertAlmostEqual(col['relationship.known_fraction.absolute_difference'][0], .4)
        self.assertTrue(np.isnan(col['relationship.known_fraction.absolute_difference'][3]))

    def test_attention_layers_independent_and_batch_bound(self):
        attention = np.zeros((2, 4, 16, 3, 3), np.complex128)
        attention[0, 0, 0, 0, 0] = 2
        attention[1, 0, 0, 0, 0] = 3
        attention[1, 1, 0, 0, 0] = 7
        result = batchpairs({'attention': attention}, [0], [1])
        col = dict(zip(result['metric_names'], result['values'].T))
        self.assertAlmostEqual(col['attention.layer0.content.distance'][0], 1)
        self.assertAlmostEqual(col['attention.layer1.content.distance'][0], 49)
        self.assertEqual(len(result['metric_names']), 4*2*5)
        with self.assertRaises(ValueError):
            batchpairs({'attention': attention}, [0]*33, [1]*33, max_batch=32)


if __name__ == '__main__':
    unittest.main()
