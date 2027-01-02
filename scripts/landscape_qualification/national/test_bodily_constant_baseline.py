import unittest
import numpy as np
from .bodily_constant_baseline import solve_constant


class ConstantBaselineTests(unittest.TestCase):
    def test_matches_independent_weighted_design_with_ridge_rows(self):
        rng = np.random.default_rng(20270102)
        B = rng.normal(size=(5, 7, 3))
        weights = rng.uniform(.1, 2, size=5)
        targets = rng.normal(size=(5, 7))
        designs = [np.c_[np.eye(7), B[c]] for c in range(5)]
        X = np.concatenate([np.sqrt(weights[c])*designs[c] for c in range(5)])
        y = np.concatenate([np.sqrt(weights[c])*targets[c] for c in range(5)])
        rhs = X.T@y
        lam, kappa, mass = 0.7, 0.3, 12.
        penalty = lam*kappa**4*mass
        expected = np.linalg.lstsq(np.r_[X,np.sqrt(penalty)*np.eye(10)],
                                  np.r_[y,np.zeros(10)],rcond=None)[0]
        h,q,receipt = solve_constant(B,weights,rhs[:7],rhs[7:],
                                    lam=lam,kappa=kappa,mass_total=mass)
        np.testing.assert_allclose(np.r_[h,q],expected,rtol=2e-13,atol=2e-13)
        self.assertLess(receipt['relative_normal_residual'],1e-12)

    def test_unobserved_cells_do_not_change_solution(self):
        B=np.array([[[1.,2.]],[[100.,-200.]]])
        one=solve_constant(B[:1],np.array([1.]),np.array([2.]),np.array([2.,4.]),
                           lam=1.,kappa=1.,mass_total=1.)
        two=solve_constant(B,np.array([1.,0.]),np.array([2.]),np.array([2.,4.]),
                           lam=1.,kappa=1.,mass_total=1.)
        np.testing.assert_array_equal(one[0],two[0])
        np.testing.assert_array_equal(one[1],two[1])


if __name__=='__main__':
    unittest.main()
