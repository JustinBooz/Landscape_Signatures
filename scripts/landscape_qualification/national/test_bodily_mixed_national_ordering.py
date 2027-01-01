"""AMD permutation and original-K checks; fixtures only, no national reads."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).parent))
from bodily_metric_operator import Alpha2Action, assemble_p1
from bodily_mixed_direct import DirectStructuredMixed
from bodily_mixed_national import (ORDER_AMD, ORDER_MMD, OUT, OUT_AMD,
    GATE_TOKEN, GATE_TOKEN_AMD, PermutedSuperLU, factorize_with_amd,
    ordering_contract, permutation_hash, symbolic_fill_report, validate_permutation)
from bodily_mixed_scaling import ScaledMixedFixture
from test_bodily_mixed_direct import cases


class MixedOrderingTest(unittest.TestCase):
    def test_versioned_amd_output_and_gate_are_distinct(self):
        self.assertEqual(ordering_contract(ORDER_MMD),(OUT,GATE_TOKEN))
        self.assertEqual(ordering_contract(ORDER_AMD),(OUT_AMD,GATE_TOKEN_AMD))
        self.assertNotEqual(OUT,OUT_AMD)
        self.assertNotEqual(GATE_TOKEN['registration_id'],GATE_TOKEN_AMD['registration_id'])

    def fixture(self):
        n=7
        M,S=assemble_p1(np.arange(n-1),np.arange(1,n),
                        np.linspace(.2,1.3,n-1),n)
        R=sp.diags(np.linspace(.5,1.4,n),format='csr')
        solver=DirectStructuredMixed(M,S,R,lambda x: S@x,
            kappa=.001,lam=110.0333503301481,factorize_now=False)
        return solver

    def test_nontrivial_permutation_multiple_rhs_and_fresh_original_K(self):
        solver=self.fixture()
        p=np.arange(2*solver.n,dtype=np.int32)[::-1].copy()
        self.assertFalse(np.array_equal(p,np.arange(len(p))))
        factorize_with_amd(solver,p,expected_sha256=permutation_hash(p))
        self.assertIsInstance(solver.factor,PermutedSuperLU)
        rng=np.random.default_rng(245)
        B=rng.normal(size=(2*solver.n,3))
        e=solver.equilibration
        X=e[:,None]*solver.factor.solve(e[:,None]*B)
        fresh=solver.K@X
        rel=np.linalg.norm(B-fresh)/np.linalg.norm(B)
        self.assertLess(rel,1e-8)
        np.testing.assert_allclose(X[:,0],solver.solve_factor(B[:,0]),rtol=1e-11,atol=1e-11)
        with self.assertRaisesRegex(ValueError,'not a bijection'):
            validate_permutation(np.zeros(2*solver.n,dtype=np.int32),2*solver.n)
        with self.assertRaisesRegex(ValueError,'hash changed'):
            factorize_with_amd(self.fixture(),p,expected_sha256='0'*64)

    def test_reused_cholmod_amd_order_and_difficult_original_H_fixtures(self):
        for name,fixture,rhs in cases():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                solver=DirectStructuredMixed(fixture.M,fixture.S,fixture.R,
                    fixture.stiffness,kappa=fixture.kappa,lam=fixture.lam,
                    factorize_now=False)
                path=Path(d)/'amd.npy'
                report=symbolic_fill_report(solver.K,ordering=ORDER_AMD,
                                            permutation_path=path)
                saved=np.load(path,allow_pickle=False)
                self.assertEqual(report['permutation']['sha256'],permutation_hash(saved))
                self.assertEqual(report['permutation']['length'],2*solver.n)
                factorize_with_amd(solver,saved,
                                   expected_sha256=report['permutation']['sha256'])
                scaled=ScaledMixedFixture(fixture)
                u,t,result=solver.solve(rhs,scaled.original_action,
                                         max_refinement=6,rtol=1e-8)
                self.assertTrue(result['accepted'],(name,result))
                self.assertLessEqual(result['history'][-1]['original_relative_residual'],1e-8)
                target=np.r_[solver.coords.transpose(rhs),np.zeros(solver.n)]
                pair=np.r_[u,t]
                self.assertLessEqual(np.linalg.norm(target-solver.action(pair))/
                                     np.linalg.norm(target),1e-8)


if __name__=='__main__': unittest.main()
