import unittest
import numpy as np

from biel_family_query import invariant_distances, scalar_contexts


class QueryChecks(unittest.TestCase):
    def test_explicit_tensors_and_independent_yaw(self):
        rng = np.random.default_rng(20261230)
        a = rng.normal(size=(4, 2, 3, 3))+1j*rng.normal(size=(4, 2, 3, 3))
        a[:, :, :, 0] = a[:, :, :, 0].real
        first = a[:, :, :, 1].reshape(4, -1)
        second = a[:, :, :, 2].reshape(4, -1)
        tensors2 = np.concatenate([
            np.einsum('ni,nj->nij', v, v.conj()).reshape(4, -1)
            for v in (first, second)], axis=1)
        tensors3 = np.einsum('ni,nj,nk->nijk', first, first, second.conj()).reshape(4, -1)
        phase = rng.uniform(-np.pi, np.pi, 4)
        rotated = a*np.exp(-1j*phase[:, None, None, None]*np.arange(3)[None, None, None, :])
        for block, tensor in [('K2', tensors2), ('K3', tensors3)]:
            expected = np.sum(abs(tensor-tensor[0])**2, axis=1)
            np.testing.assert_allclose(invariant_distances(a, 0, block), expected, rtol=1e-12, atol=1e-10)
            np.testing.assert_allclose(invariant_distances(rotated, 0, block), expected, rtol=1e-12, atol=1e-10)
            terms = invariant_distances(a, 0, block, return_terms=True)
            np.testing.assert_allclose(terms['self'], np.sum(abs(tensor)**2, axis=1), rtol=1e-12)
            unit = tensor/np.linalg.norm(tensor, axis=1)[:,None]
            np.testing.assert_allclose(terms['unit_distance'], np.sum(abs(unit-unit[0])**2, axis=1), atol=1e-12)

    def test_missing_local_and_sparse_context_denominators(self):
        a = np.ones((3, 2, 3, 3), dtype=np.complex128)
        a[1] = np.nan
        a[2, :, 0, 0] = 3
        np.testing.assert_allclose(invariant_distances(a, 0, 'content'), [0, np.nan, 8])
        with self.assertRaises(ValueError):
            invariant_distances(a, 1, 'content')
        contexts = scalar_contexts([0, np.nan, 8], [0, 0, 1], [1, 2, 2],
                                   [2, 3, 2], [np.nan, 4, 2], 3, [2, 5])
        np.testing.assert_allclose(contexts['network_mean'], [[np.nan, 8], [8, 8], [np.nan, np.nan]])
        np.testing.assert_array_equal(contexts['network_count'], [[0, 1], [1, 1], [0, 0]])
        np.testing.assert_allclose(contexts['network_sd'], [[np.nan, 0], [0, 0], [np.nan, np.nan]])

    def test_zero_norm_and_centered_spread(self):
        a = np.zeros((2, 2, 3, 3), dtype=np.complex128)
        a[1] = 1
        self.assertTrue(np.isnan(invariant_distances(a, 0, 'K2', return_terms=True)['unit_distance']).all())
        c = scalar_contexts([1e12, 1e12+2], [0, 0], [0, 1], [1, 1], [1, 1], 1, [2])
        self.assertEqual(c['network_sd'][0, 0], 1)


if __name__ == '__main__':
    unittest.main()
