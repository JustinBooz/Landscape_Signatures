"""Native PARDISO64 eight-RHS fixture with unseen nodes and two components."""
import os
import unittest

import numpy as np

from .bodily_compact_schur import CompactObservedInverse
from .bodily_scalar_factor_adapter import ScalarFactorAdapter
from .test_bodily_schur_integration_gate import build_fixture


@unittest.skipUnless(os.environ.get('MKL_NUM_THREADS')=='1','MKL_NUM_THREADS=1 required')
class PardisoMultiRhsTest(unittest.TestCase):
    def test_native_eight_against_single_column_and_original_dense_H(self):
        gate,factor,_,_,_=build_fixture()
        try:
            single=gate.scalar;mixed=single.mixed;n=mixed.n
            self.assertEqual(mixed.coords.count,2)
            observed=np.asarray(gate.nodes,np.int64)
            self.assertEqual(set(range(n))-set(observed),{2,4})
            scratch=np.empty((2*n,8),dtype=np.float64,order='F')
            batched=ScalarFactorAdapter(mixed,single.binding,max_columns=8,
                batch_columns=8,batch_rhs=scratch,tile_rows=2)
            rng=np.random.default_rng(20270102)
            b=rng.normal(size=(n,8));u=np.empty_like(b);reference=np.empty_like(b)
            batched.apply(b,u);single.apply(b,reference)
            np.testing.assert_allclose(u,reference,rtol=1e-12,atol=1e-12)
            self.assertEqual(batched.last_apply['native_factor_calls'],1)
            self.assertEqual(batched.memory_contract(8)['persistent_scaled_rhs_bytes'],16*n*8)
            self.assertTrue(batched.memory_contract(8)['caller_owned_batch_rhs'])
            working=np.column_stack([mixed.coords.transpose(b[:,j]) for j in range(8)])
            u_work=np.empty_like(b);batched.apply_working_rhs(working,u_work)
            np.testing.assert_allclose(u_work,u,rtol=1e-12,atol=1e-12)
            for j in range(8):
                dense=np.linalg.solve(mixed.K.toarray(),np.r_[working[:,j],np.zeros(n)])
                np.testing.assert_allclose(u[:,j],dense[:n],rtol=1e-10,atol=1e-10)
            compact_b=rng.normal(size=(len(observed),8))
            native=CompactObservedInverse(batched,observed,max_columns=8,tile_rows=2)
            legacy=CompactObservedInverse(single,observed,max_columns=8,tile_rows=2)
            got=np.empty_like(compact_b);ref=np.empty_like(compact_b)
            native.apply(compact_b,got);legacy.apply(compact_b,ref)
            np.testing.assert_allclose(got,ref,rtol=1e-12,atol=1e-12)
            self.assertEqual(native.last_apply['native_factor_calls'],1)
            S=mixed.S.toarray();R=mixed.R.toarray();k=mixed.kappa
            AH=R+mixed.lam*(k**4*np.eye(n)+2*k*k*S+S@S)
            E=np.eye(n)[observed]
            np.testing.assert_allclose(got,E@np.linalg.solve(AH,E.T@compact_b),
                                       rtol=1e-10,atol=1e-10)
            # Compact forcing changes unseen nodes, but they remain in AH.
            self.assertGreater(np.linalg.norm(np.linalg.solve(AH,E.T@compact_b)[[2,4]]),1e-6)
        finally:
            factor.free()


if __name__=='__main__':unittest.main()
