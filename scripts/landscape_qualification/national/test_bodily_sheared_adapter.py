"""Original-H reference and Q working-coordinate checks for sheared adapter."""
import unittest
import hashlib
import importlib
from pathlib import Path
import tempfile
import mpmath as mp
import numpy as np
import sys
from .bodily_sheared_adapter import (ShearedScalarAdapter, ShearedQPreconditioner,
                                      BACKEND, REFINED_BACKEND, REFINED_NAME)
from .bodily_sheared_inverse import FixedShearedInverse
from .bodily_scalar_factor_adapter import COORDINATE_RULE
from .test_bodily_sheared_inverse import _fixture


class AdapterTest(unittest.TestCase):
    def adapter(self):
        base, shear, inverse, M, S, R = _fixture(False)
        n = base.n
        binding = dict(n=n, kappa=base.kappa, **{'lambda': base.lam},
            M_sha256='1'*64, S_sha256='2'*64, R_sha256='3'*64,
            factor_backend=BACKEND, coordinate_rule=COORDINATE_RULE,
            fixed_mixed_passes=2, pivot_exponent=None,
            factor_perturbed_pivots=None, factor_numeric_receipt_sha256='4'*64,
            inverse_source_sha256=hashlib.sha256(
                Path(__file__).with_name('bodily_sheared_inverse.py').read_bytes()).hexdigest())
        adapter = ShearedScalarAdapter(inverse, binding,
            working_rhs=np.empty((n,8)), auxiliary_w=np.empty((n,8)),
            residual=np.empty((2*n,8)), factor_rhs=np.empty((2*n,8),order='F'))
        return adapter, shear, M, S, R

    def test_physical_multi_batch_against_independent_H(self):
        adapter,shear,M,S,R = self.adapter()
        rhs = np.random.default_rng(392).normal(size=(adapter.n,19))
        rhs[adapter.roots] = 0  # Roots have no forcing; T' must still sum component.
        out = np.empty_like(rhs)
        adapter.apply(rhs,out)
        x = np.empty_like(rhs)
        adapter.reconstruct_physical(out,x)
        with mp.workdps(70):
            mm,ss,rr = (mp.matrix(a.tolist()) for a in (M,S,R))
            b = ss+mp.mpf(adapter.mixed.kappa)**2*mm
            H = rr+mp.mpf(adapter.mixed.lam)*b*(mm**-1)*b
            for j in range(rhs.shape[1]):
                reference = np.array(list(mp.lu_solve(H,mp.matrix(rhs[:,j].tolist()))),float)
                np.testing.assert_allclose(x[:,j],reference,rtol=2e-9,atol=2e-9)
        self.assertEqual(adapter.last_apply['native_factor_calls'],6)
        self.assertEqual(adapter.last_apply['last_auxiliary_columns'],[16,19])

    def test_working_Q64_no_double_transform(self):
        adapter, shear, *_ = self.adapter()
        physical = np.random.default_rng(34).normal(size=(adapter.n,64))
        working = np.column_stack([adapter.mixed.coords.transpose(v) for v in physical.T])
        expected = np.empty_like(physical);actual = np.empty_like(physical)
        adapter.apply(physical,expected)
        ShearedQPreconditioner(adapter).apply(working,actual)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=0)
        self.assertEqual(adapter.last_apply['native_factor_calls'],16)
        self.assertFalse(adapter.last_apply['original_RHS_transformed'])

    def test_alias_and_changed_binding_rejected(self):
        adapter,*_ = self.adapter()
        rhs=np.zeros((adapter.n,8));out=np.empty_like(rhs)
        with self.assertRaises(ValueError):adapter.apply(rhs,rhs)
        adapter.binding['lambda'] *= 2
        with self.assertRaises(RuntimeError):adapter.apply(rhs,out)

    def test_fixed_refinement_arbitrary_working_load_reciprocity(self):
        from scipy import sparse as sp
        from scipy.sparse.linalg import splu
        from .bodily_mixed_direct import DirectStructuredMixed
        from .bodily_mixed_shear import ShearedStructuredMixed
        legacy0,_,M,S,R=self.adapter()
        base=DirectStructuredMixed(sp.csr_matrix(M),sp.csr_matrix(S),
            sp.csr_matrix(R),legacy0.mixed.stiffness,
            kappa=legacy0.mixed.kappa,lam=legacy0.mixed.lam,factorize_now=False)
        base.M=sp.csr_matrix(M);base.S=sp.csr_matrix(S);base.R=sp.csr_matrix(R)
        shear=ShearedStructuredMixed(base)
        d=sp.diags(shear.equilibration)
        inverse=FixedShearedInverse(shear,splu((d@shear.K@d).tocsc(),
            permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.))
        legacy_binding=legacy0.binding
        n=base.n
        roots=np.ascontiguousarray(base.coords.roots[base.coords.labels],dtype=np.int32)
        row_upper=np.ascontiguousarray(np.abs(M).sum(axis=1),dtype=np.float64)
        with tempfile.TemporaryDirectory() as td:
            profile=dict(name=REFINED_NAME,inner_passes=2,outer_corrections=2,
                roots_sha256=hashlib.sha256(roots.tobytes()).hexdigest(),
                row_upper_sha256=hashlib.sha256(row_upper.tobytes()).hexdigest(),
                interval_source_sha256=hashlib.sha256(Path(__file__).with_name(
                    'bodily_interval_refinement.py').read_bytes()).hexdigest(),
                native_dir=str(Path(td).resolve()),threads=1)
            binding=dict(legacy_binding,factor_backend=REFINED_BACKEND,
                         refinement_profile=profile)
            refined=ShearedScalarAdapter(inverse,binding,
                working_rhs=np.empty((n,8)),auxiliary_w=np.empty((n,8)),
                residual=np.empty((2*n,8)),factor_rhs=np.empty((2*n,8),order='F'),
                refinement_roots=roots,refinement_row_upper=row_upper)
            rng=np.random.default_rng(902)
            a=rng.normal(size=(n,2));b=rng.normal(size=(n,2))
            ua=np.empty_like(a);ub=np.empty_like(b)
            refined.apply_working_rhs(a,ua)
            refined.apply_working_rhs(b,ub)
            self.assertEqual(refined.last_apply['native_factor_calls'],6)
            self.assertEqual(refined.last_apply['fixed_refinement_profile'],REFINED_NAME)
            self.assertGreater(refined.memory_contract(2)['refinement_additional_logical_peak_bytes'],0)
            with mp.workdps(90):
                K=mp.matrix(shear.K.toarray().tolist())
                for j in range(2):
                    rhs=mp.matrix(list(b[:,j])+[0.]*n)
                    expected=np.array(list(mp.lu_solve(K,rhs))[:n],float)
                    np.testing.assert_allclose(ub[:,j],expected,rtol=1e-9,atol=1e-9)
            np.testing.assert_allclose(np.sum(a*ub,axis=0),np.sum(b*ua,axis=0),
                                       rtol=1e-9,atol=1e-9)
            physical=np.random.default_rng(23).normal(size=(n,64))
            working=np.column_stack([base.coords.transpose(physical[:,j])
                                     for j in range(64)])
            expected=np.empty_like(physical);actual=np.empty_like(physical)
            refined.apply(physical,expected)
            ShearedQPreconditioner(refined).apply(working,actual)
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(refined.last_apply['native_factor_calls'],48)
            from .bodily_joint_production import _ShearedCompactInverse
            observed=np.array([0,2,3,4,5],dtype=np.int64)
            compact=_ShearedCompactInverse(refined,observed,np.empty((n,8)),
                np.empty((n,8)),max_columns=8)
            compact_rhs=rng.normal(size=(len(observed),2))
            compact_out=np.empty_like(compact_rhs)
            compact.apply(compact_rhs,compact_out)
            full_rhs=np.zeros((n,2));full_rhs[observed]=compact_rhs
            full_u=np.empty_like(full_rhs);refined.apply(full_rhs,full_u)
            full_x=np.empty_like(full_rhs);refined.reconstruct_physical(full_u,full_x)
            np.testing.assert_allclose(compact_out,full_x[observed],rtol=0,atol=0)
            self.assertEqual(compact.last_apply['native_factor_calls'],6)
            with self.assertRaises(ValueError):
                ShearedScalarAdapter(inverse,legacy_binding,
                    working_rhs=np.empty((n,8)),auxiliary_w=np.empty((n,8)),
                    residual=np.empty((2*n,8)),factor_rhs=np.empty((2*n,8),order='F'),
                    refinement_roots=roots,refinement_row_upper=row_upper)

    def test_exact_direct_driver_inverse_class_and_spoof_rejection(self):
        adapter,shear,*_=self.adapter()
        source_dir=Path(__file__).parent
        sys.path.insert(0,str(source_dir))
        try:
            direct_shear=importlib.import_module('bodily_mixed_shear')
            direct_inverse=importlib.import_module('bodily_sheared_inverse')
            self.assertIsNot(direct_inverse.FixedShearedInverse,FixedShearedInverse)
            live_shear=direct_shear.ShearedStructuredMixed(adapter.mixed)
            live=direct_inverse.FixedShearedInverse(live_shear,adapter.inverse.factor)
            kwargs=dict(working_rhs=np.empty((adapter.n,8)),
                auxiliary_w=np.empty((adapter.n,8)),
                residual=np.empty((2*adapter.n,8)),
                factor_rhs=np.empty((2*adapter.n,8),order='F'))
            direct_adapter=ShearedScalarAdapter(live,adapter.binding,**kwargs)
            rhs=np.zeros((adapter.n,8));rhs[1,:]=.125
            result=np.empty_like(rhs);direct_adapter.apply(rhs,result)
            self.assertTrue(np.isfinite(result).all())
            wrong=dict(adapter.binding,inverse_source_sha256='0'*64)
            with self.assertRaises(TypeError):
                ShearedScalarAdapter(live,wrong,**kwargs)
            spoof=type('FixedShearedInverse',(),{})()
            with self.assertRaises(TypeError):
                ShearedScalarAdapter(spoof,adapter.binding,**kwargs)
        finally:
            sys.path.pop(0)


if __name__ == '__main__':unittest.main()
