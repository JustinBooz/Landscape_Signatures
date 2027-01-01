"""Tiny int64 UMFPACK mixed inverse tests; no national inputs."""
from pathlib import Path
import sys
import unittest

import numpy as np
import scipy.sparse as sp
from sksparse.umfpack import UMFControl, UMFFactor

sys.path.insert(0,str(Path(__file__).parent))
from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed
from bodily_mixed_scaling import ScaledMixedFixture, high_precision_reference
from scripts.landscape_qualification.national.bodily_scalar_factor_adapter import (ScalarFactorAdapter,BACKEND,PARDISO_BACKEND,COORDINATE_RULE)
from scripts.landscape_qualification.national.bodily_pardiso64 import Pardiso64
from scripts.landscape_qualification.national.bodily_compact_schur import CompactObservedInverse
from test_bodily_mixed_direct import cases


def fixture_adapter(fixture):
    mixed=DirectStructuredMixed(fixture.M,fixture.S,fixture.R,fixture.stiffness,
        kappa=fixture.kappa,lam=fixture.lam,factorize_now=False)
    D=sp.diags(mixed.equilibration,format='csc')
    A=(D@mixed.K@D).tocsc()
    A.indices=A.indices.astype(np.int64)
    A.indptr=A.indptr.astype(np.int64)
    factor=UMFFactor(A,control=UMFControl(strategy='symmetric',
        ordering_method='amd',row_scale='none',ir_steps=0,droptol=0.0))
    assert not factor.is_numeric and factor.itype==np.dtype('int64')
    mixed.factor=factor.factorize(A)
    mixed.factor_nnz=int(factor.lnz+factor.unz)
    binding=dict(n=mixed.n,kappa=mixed.kappa,**{'lambda':mixed.lam},
                 M_sha256='1'*64,S_sha256='2'*64,R_sha256='3'*64,
                 factor_backend=BACKEND,coordinate_rule=COORDINATE_RULE)
    return mixed,ScalarFactorAdapter(mixed,binding,max_columns=3,tile_rows=2)


class ScalarFactorAdapterTest(unittest.TestCase):
    def test_pardiso64_fixed_working_and_physical_rhs(self):
        import os
        if os.environ.get('MKL_NUM_THREADS')!='1':
            self.skipTest('tiny PARDISO64 fixture requires MKL_NUM_THREADS=1')
        _,fixture,rhs=cases()[0]
        mixed=DirectStructuredMixed(fixture.M,fixture.S,fixture.R,fixture.stiffness,
            kappa=fixture.kappa,lam=fixture.lam,factorize_now=False)
        D=sp.diags(mixed.equilibration,format='csc')
        upper=sp.triu(D@mixed.K@D,format='csr')
        upper.setdiag(upper.diagonal());upper.sort_indices()
        factor=Pardiso64(upper,threads=1)
        try:
            factor.analyze();factor.factorize();mixed.factor=factor
            binding=dict(n=mixed.n,kappa=mixed.kappa,**{'lambda':mixed.lam},
                M_sha256='1'*64,S_sha256='2'*64,R_sha256='3'*64,
                factor_backend=PARDISO_BACKEND,coordinate_rule=COORDINATE_RULE)
            adapter=ScalarFactorAdapter(mixed,binding,max_columns=2,tile_rows=2)
            b=np.column_stack((rhs,np.roll(rhs,1)))
            working=np.column_stack([mixed.coords.transpose(b[:,j]) for j in range(2)])
            from_physical=np.empty_like(b);from_working=np.empty_like(b)
            adapter.apply(b,from_physical)
            adapter.apply_working_rhs(working,from_working)
            np.testing.assert_allclose(from_working,from_physical,rtol=1e-10,atol=1e-10)
            for j in range(2):
                oracle=np.linalg.solve(mixed.K.toarray(),np.r_[working[:,j],np.zeros(mixed.n)])
                np.testing.assert_allclose(from_working[:,j],oracle[:mixed.n],rtol=1e-7,atol=1e-10)
            observed=np.unique(np.r_[np.flatnonzero(np.diff(mixed.R.indptr)),mixed.R.indices])
            compact=CompactObservedInverse(adapter,observed,max_columns=2,tile_rows=2)
            compact_out=np.empty((len(observed),2))
            compact.apply(b[observed],compact_out)
            physical=np.empty_like(b);adapter.reconstruct_physical(from_physical,physical)
            np.testing.assert_allclose(compact_out,physical[observed],rtol=1e-7,atol=1e-10)
            self.assertEqual(adapter.last_apply['backend'],PARDISO_BACKEND)
            factor.iparm[7]=1
            with self.assertRaisesRegex(RuntimeError,'options changed'):
                adapter.apply_working_rhs(working,from_working)
        finally:
            factor.iparm[7]=0
            factor.free()

    def test_multicolumn_mixed_dense_oracle_and_memory_contract(self):
        _,fixture,rhs=cases()[0]
        mixed,adapter=fixture_adapter(fixture)
        b=np.column_stack([rhs,np.roll(rhs,1),rhs*.25+np.roll(rhs,2)])
        u=np.empty_like(b)
        working=np.column_stack([mixed.coords.transpose(b[:,j]) for j in range(b.shape[1])])
        u_working=np.empty_like(b)
        adapter.apply(b,u)
        self.assertEqual(adapter.last_apply['rhs_coordinate_space'],'physical')
        adapter.apply_working_rhs(working,u_working)
        self.assertEqual(adapter.last_apply['rhs_coordinate_space'],'working')
        self.assertFalse(adapter.last_apply['original_RHS_transformed'])
        np.testing.assert_allclose(u_working,u,rtol=1e-12,atol=1e-12)
        self.assertFalse(np.shares_memory(b,u))
        for j in range(b.shape[1]):
            target=np.r_[working[:,j],np.zeros(mixed.n)]
            dense=np.linalg.solve(mixed.K.toarray(),target)
            np.testing.assert_allclose(u[:,j],dense[:mixed.n],rtol=1e-7,atol=1e-10)
            np.testing.assert_allclose(u_working[:,j],dense[:mixed.n],rtol=1e-7,atol=1e-10)
            self.assertLess(np.linalg.norm(target-mixed.action(np.r_[u[:,j],dense[mixed.n:]])) /
                            np.linalg.norm(target),1e-8)
        physical=np.empty_like(u)
        adapter.reconstruct_physical(u,physical)
        for j in range(3):
            c,d=mixed.coords.parts(u[:,j])
            np.testing.assert_allclose(physical[:,j],c+d,rtol=0,atol=1e-14)
        memory=adapter.memory_contract(3)
        self.assertEqual(memory['caller_input_bytes'],b.nbytes)
        self.assertEqual(memory['caller_output_bytes'],u.nbytes)
        self.assertEqual(memory['persistent_scaled_rhs_bytes'],16*mixed.n)
        self.assertTrue(adapter.last_apply['original_H_residual_checked'] is False)
        with self.assertRaisesRegex(ValueError,'batch size'):
            adapter.apply(np.column_stack([b,b[:,0]]),np.empty((mixed.n,4)))
        with self.assertRaisesRegex(ValueError,'alias'):
            adapter.apply_working_rhs(working,working)

    def test_package_class_identity(self):
        from scripts.landscape_qualification.national import bodily_mixed_direct
        _,fixture,_=cases()[0]
        mixed,adapter=fixture_adapter(fixture)
        self.assertIs(DirectStructuredMixed,bodily_mixed_direct.DirectStructuredMixed)
        self.assertIsInstance(adapter.mixed,bodily_mixed_direct.DirectStructuredMixed)

    def test_original_structured_H_on_four_difficult_fixtures(self):
        for name,fixture,rhs in cases():
            with self.subTest(name=name):
                mixed,adapter=fixture_adapter(fixture)
                out=np.empty((mixed.n,1),np.float64)
                adapter.apply(rhs[:,None],out)
                scaled=ScaledMixedFixture(fixture)
                rel=np.linalg.norm(rhs-scaled.original_action(out[:,0]))/np.linalg.norm(rhs)
                self.assertLessEqual(rel,1e-8,(name,rel))
                oracle=high_precision_reference(fixture,rhs,dps=80)
                self.assertLessEqual(oracle['high_precision_structured_residual'](
                    out[:,0],scaled.coords),1e-8)

    def test_binding_and_factor_mutation_rejected(self):
        _,fixture,_=cases()[0]
        mixed,adapter=fixture_adapter(fixture)
        mixed.factor=None
        with self.assertRaisesRegex(RuntimeError,'changed'):
            adapter.apply(np.ones((mixed.n,1)),np.empty((mixed.n,1)))


if __name__=='__main__': unittest.main()
