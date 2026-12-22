import sys
from pathlib import Path
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from national_structure_statistics import (baseline_transfer, conditional_copula,
                                           gaussian_joint, rank_gaussian)


class StructureStatisticsTests(unittest.TestCase):
    def test_normal_scores_ties_and_constants(self):
        z = rank_gaussian([1., 2., 2., 8., 9.])
        self.assertEqual(z.dtype, np.float32)
        self.assertEqual(z[1], z[2])
        self.assertAlmostEqual(float(z.mean()), 0., places=6)
        self.assertAlmostEqual(float(np.mean(z * z)), 1., places=6)
        np.testing.assert_array_equal(rank_gaussian([7, 7, 7]), [0, 0, 0])
        for bad in ([], [1, float('nan')], [[1, 2]]):
            with self.assertRaises(ValueError): rank_gaussian(bad)

    def test_exact_independence_endpoints_and_arcsine_identity(self):
        pa = np.array([0., 1., .03, .2, .8])
        pb = np.array([.9, .2, .8, .4, .7])
        np.testing.assert_array_equal(gaussian_joint(pa, pb, 0.), pa * pb)
        np.testing.assert_allclose(gaussian_joint(pa, pb, 1.), np.minimum(pa, pb), atol=0)
        np.testing.assert_allclose(gaussian_joint(pa, pb, -1.), np.maximum(pa + pb - 1, 0), atol=0)
        rho = np.array([-.999999999, -.9, -.4, 0., .6, .99, .999999999])
        np.testing.assert_allclose(gaussian_joint(.5, .5, rho), .25 + np.arcsin(rho)/(2*np.pi), atol=2e-10)

    def test_symmetry_complements_and_near_singular_quadrature(self):
        pa = np.array([.001, .01, .05, .1, .4, .999])
        pb = np.array([.003, .12, .05, .11, .8, .998])
        for rho in (-.99999999, -.85, .25, .99, .99999999):
            joint = gaussian_joint(pa, pb, rho)
            np.testing.assert_allclose(joint, gaussian_joint(pb, pa, rho), atol=2e-10)
            np.testing.assert_allclose(joint + gaussian_joint(pa, 1-pb, -rho), pa, atol=2e-10)
        with self.assertRaises(ValueError): gaussian_joint(.2, .3, 1.01)
        with self.assertRaises(ValueError): gaussian_joint(.2, .3, np.nan)

    def test_generated_gaussian_reference_and_mixed_poles(self):
        rng = np.random.default_rng(271)
        a = rng.normal(size=80000)
        b = .65*a + np.sqrt(1-.65**2)*rng.normal(size=len(a))
        groups = np.zeros(len(a), np.int8)
        ma, mb = a >= np.quantile(a, .9), b >= np.quantile(b, .9)
        result = conditional_copula(a, b, ma, mb, groups)
        self.assertAlmostEqual(result['strata'][0]['rho_raw'], .65, delta=.015)
        self.assertLess(abs(result['observed_modelled'] - result['expected_modelled']) / len(a), .003)
        low_b = b <= np.quantile(b, .1)
        opposite = conditional_copula(a, b, ma, low_b, groups)
        self.assertEqual(opposite['poleB'], 'low')
        self.assertLess(opposite['strata'][0]['rho'], -.6)
        self.assertLess(opposite['expected_modelled'], result['expected_modelled'])

    def test_against_independent_conditional_normal_integral(self):
        for pa, pb, rho in ((.01, .15, .7), (.4, .2, -.6), (.1, .1, .95),
                            (.8, .02, -.85), (.95, .8, .3), (.005, .03, -.2)):
            a, b = ndtri(pa), ndtri(pb)
            expected, error = quad(
                lambda z: np.exp(-z*z/2) / np.sqrt(2*np.pi)
                * ndtr((b-rho*z) / np.sqrt(1-rho*rho)),
                -np.inf, a, epsabs=1e-12, epsrel=1e-10)
            self.assertLess(error, 1e-10)
            self.assertAlmostEqual(gaussian_joint(pa, pb, rho), expected, delta=1e-10)

    def test_non_gaussian_tail_mixture_exceeds_correlation_reference(self):
        rng = np.random.default_rng(442)
        a = rng.normal(size=50000)
        b = np.where(np.abs(a) > 1.5, a, -a)
        ma, mb = a >= np.quantile(a, .95), b >= np.quantile(b, .95)
        result = conditional_copula(a, b, ma, mb, np.zeros(len(a), np.int8))
        self.assertGreater(result['observed_modelled'] / result['expected_modelled'], 5)

    def test_sparse_deterministic_and_missing_transfer_coverage(self):
        a = np.r_[np.arange(10), np.full(6, 30.)]
        b = a.copy()
        result = conditional_copula(a, b, a >= 5, b >= 5, np.r_[np.zeros(10), np.ones(6)])
        self.assertEqual(result['modelled_n'], 6)
        self.assertEqual(result['unmodelled_n'], 10)
        self.assertEqual(result['observed_unmodelled'], 5)
        self.assertEqual(result['expected_modelled'], 6.)
        self.assertEqual(result['strata'][1]['status'], 'deterministic_marginal')
        transfer = baseline_transfer([np.nan, np.nan, .5], [0., .2, .1], [.8, .3, .2])
        self.assertEqual(transfer[0], 0.)
        self.assertTrue(np.isnan(transfer[1]))
        self.assertAlmostEqual(transfer[2], gaussian_joint(.1, .2, .5))
        with self.assertRaises(ValueError):
            conditional_copula(a, b, np.arange(len(a)) % 2 == 0, b >= 5, np.zeros(len(a)))


if __name__ == '__main__':
    unittest.main()
