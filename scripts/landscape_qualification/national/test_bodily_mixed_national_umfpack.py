"""Fixture-only checks for the distinct int64 UMFPACK national backend."""
from pathlib import Path
import sys
import unittest

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).parent))
from bodily_mixed_direct import DirectStructuredMixed
from bodily_mixed_national import (ORDER_UMF64, OUT_UMF64, GATE_TOKEN_UMF64,
    ORDER_AMD, ORDER_MMD, factorize_with_umfpack64, int64_csc,
    ordering_contract, umfpack_symbolic_report)
from bodily_mixed_scaling import ScaledMixedFixture, high_precision_reference
from test_bodily_mixed_direct import cases


class UMFPACK64BackendTest(unittest.TestCase):
    def test_versioned_contract_and_explicit_int64_symbolic(self):
        self.assertEqual(ordering_contract(ORDER_UMF64),(OUT_UMF64,GATE_TOKEN_UMF64))
        self.assertNotEqual(OUT_UMF64,ordering_contract(ORDER_MMD)[0])
        self.assertNotEqual(OUT_UMF64,ordering_contract(ORDER_AMD)[0])
        matrix=int64_csc(sp.csc_matrix([[4.,1.],[1.,-3.]]))
        self.assertEqual(matrix.indices.dtype,np.dtype('int64'))
        self.assertEqual(matrix.indptr.dtype,np.dtype('int64'))

    def test_four_difficult_original_accuracy_fixtures_and_multiple_rhs(self):
        for name,fixture,rhs in cases():
            with self.subTest(name=name):
                scaled=ScaledMixedFixture(fixture)
                solver=DirectStructuredMixed(fixture.M,fixture.S,fixture.R,
                    fixture.stiffness,kappa=fixture.kappa,lam=fixture.lam,
                    factorize_now=False)
                symbolic=umfpack_symbolic_report(solver)
                self.assertFalse(solver._pending_umf64.is_numeric)
                self.assertEqual(symbolic['int_index_dtype'],'int64')
                self.assertGreater(symbolic['numeric_peak_estimate_bytes'],0)
                self.assertIn('differs from CHOLMOD',symbolic['ordering'])
                factorize_with_umfpack64(solver)
                self.assertEqual(solver.factor.itype,np.dtype('int64'))
                self.assertTrue(solver.factor.is_numeric)
                self.assertFalse(hasattr(solver,'_pending_umf64'))
                rng=np.random.default_rng(45)
                B=rng.normal(size=(2*solver.n,3))
                e=solver.equilibration
                X=e[:,None]*solver.factor.solve(e[:,None]*B)
                rel=float(np.linalg.norm(solver.K@X-B)/np.linalg.norm(B))
                self.assertLess(rel,1e-8,(name,rel))
                np.testing.assert_allclose(X[:,0],solver.solve_factor(B[:,0]),
                                           rtol=1e-10,atol=1e-10)
                oracle=high_precision_reference(fixture,rhs,dps=80)
                structured_ref=scaled.coords.encode_high_precision(
                    oracle['x_high_precision_decimal'])
                self.assertLessEqual(oracle['high_precision_structured_residual'](
                    structured_ref,scaled.coords),1e-8)
                u,t,report=solver.solve(rhs,scaled.original_action,
                    max_refinement=6,rtol=1e-8)
                self.assertTrue(report['accepted'],(name,report))
                target=np.r_[solver.coords.transpose(rhs),np.zeros(solver.n)]
                self.assertLessEqual(np.linalg.norm(target-solver.action(np.r_[u,t]))/
                                     np.linalg.norm(target),1e-8)
                self.assertLessEqual(np.linalg.norm(rhs-scaled.original_action(u)) /
                                     np.linalg.norm(rhs),1e-8)


if __name__=='__main__': unittest.main()
