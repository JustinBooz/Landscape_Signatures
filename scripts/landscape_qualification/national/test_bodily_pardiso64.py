"""Installed MKL PARDISO64 ABI, ordering and original-equation fixtures."""
import numpy as np
import scipy.sparse as sp
import pytest

from scripts.landscape_qualification.national.bodily_pardiso64 import Pardiso64
from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed
from scripts.landscape_qualification.national.bodily_mixed_scaling import ScaledMixedFixture
from scripts.landscape_qualification.national.test_bodily_mixed_direct import cases


def upper_csr(dense):
    upper = sp.triu(sp.csr_matrix(dense), format='csr')
    upper.setdiag(np.diag(dense))  # retain structural zero diagonals
    upper.sort_indices()
    return upper


def test_real_indefinite_vector_fortran_multi_rhs_and_lifecycle():
    A = np.array([[0., 1., 0., 0.], [1., 3., .2, 0.],
                  [0., .2, -2., .3], [0., 0., .3, 1.5]])
    B = np.asfortranarray(np.array([[2., -1., .5], [1., 2., -1.],
                                     [3., .5, 2.], [-.2, 1., 4.]]))
    with Pardiso64(upper_csr(A), threads=2) as factor:
        assert 'Intel' in factor.mkl_version()
        forecast = factor.analyze()
        assert forecast['mkl_phase11_reported_peak_bytes'] > 0
        assert factor.phase_info[11]['mkl_threads'] <= 16
        assert factor.iparm[1] == 3 and factor.iparm[10] == 1
        assert factor.iparm[12] == 1 and factor.iparm[20] == 3
        assert factor.iparm[34] == 1 and factor.iparm[7] == 0
        factor.factorize()
        got = factor.solve(B)
        assert got.flags.f_contiguous
        np.testing.assert_allclose(got, np.linalg.solve(A, B), rtol=1e-12, atol=1e-12)
        assert np.linalg.norm(A@got-B)/np.linalg.norm(B) < 1e-12
        assert abs(B[:, 0] @ (A @ B[:, 1]) - (A @ B[:, 0]) @ B[:, 1]) < 1e-12
        vec = factor.solve(B[:, 1].copy())
        np.testing.assert_allclose(vec, got[:, 1], rtol=1e-12, atol=1e-12)
        with pytest.raises(ValueError, match='Fortran'):
            factor.solve(np.ascontiguousarray(B))
    assert factor.state == 'freed'
    assert factor.phase_info[-1]['error'] == 0
    factor.free()  # idempotent lifecycle
    with pytest.raises(RuntimeError, match='phase 33'):
        factor.solve(B[:, 0].copy())


def test_mixed_short_edge_original_equation_and_dense_oracle():
    name, fixture, rhs = cases()[-1]
    assert name == 'edge_0p0001_m'
    mixed = DirectStructuredMixed(fixture.M, fixture.S, fixture.R,
        fixture.stiffness, kappa=fixture.kappa, lam=fixture.lam,
        factorize_now=False)
    dense = mixed.K.toarray()
    target = np.r_[mixed.coords.transpose(rhs), np.zeros(mixed.n)]
    with Pardiso64(upper_csr(dense), threads=2) as factor:
        factor.analyze(); factor.factorize()
        pair = factor.solve(target)
        np.testing.assert_allclose(pair, np.linalg.solve(dense, target), rtol=5e-7, atol=1e-8)
        mixed_relative = np.linalg.norm(target-mixed.action(pair))/np.linalg.norm(target)
        original = ScaledMixedFixture(fixture).original_action(pair[:mixed.n])
        original_relative = np.linalg.norm(rhs-original)/np.linalg.norm(rhs)
        assert np.isfinite([mixed_relative, original_relative]).all()
        assert mixed_relative < 1e-7
        assert original_relative < 1e-7
        probe = np.arange(1., dense.shape[0]+1.)
        other = np.arange(dense.shape[0], 0., -1.)
        adjoint_error = abs(probe @ (dense @ other) - (dense @ probe) @ other)
        assert adjoint_error < 1e-8
        # This bare-factor test records original accuracy; a national
        # acceptance floor is not inferred from a tiny ill-conditioned case.


def test_input_guards():
    with pytest.raises(ValueError, match='thread'):
        Pardiso64(upper_csr(np.eye(2)), threads=17)
    wrong = sp.csr_matrix(np.array([[1., 1.], [1., 2.]]))
    with pytest.raises(ValueError, match='upper CSR'):
        Pardiso64(wrong)
