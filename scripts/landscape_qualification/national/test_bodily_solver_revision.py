"""Independent small dense oracles for the solver-revision algebra."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, cg

try:
    from .bodily_metric_operator import assemble_p1, Alpha2Action
    from .bodily_conditional_solver import HNormal
    from .bodily_solver_revision import (BalancedMixed, BalancedMixedPreconditioner, ChebyshevMassInverse,
                                         FixedMassAlpha2, FixedAuxiliary, ConvergedAuxiliary,
                                         flexible_gmres, national_memory_count)
except ImportError:
    from bodily_metric_operator import assemble_p1, Alpha2Action
    from bodily_conditional_solver import HNormal
    from bodily_solver_revision import (BalancedMixed, BalancedMixedPreconditioner, ChebyshevMassInverse,
                                        FixedMassAlpha2, FixedAuxiliary, ConvergedAuxiliary,
                                        flexible_gmres, national_memory_count)


def _fixture():
    # Parallel 0--1 segments, a self-loop, a short edge, and two components.
    u = np.array([0, 0, 1, 2, 3, 4, 5], np.int32)
    v = np.array([1, 1, 2, 3, 3, 5, 6], np.int32)
    length = np.array([1.3, 2.1, 0.13, 3.7, 0.8, 5.1, 0.07])
    M, S = assemble_p1(u, v, length, 7)
    attachment = np.array([0.3, 0.2, 0.4, 0.1, 0.5, 0.0, 0.0])
    R = sp.diags([0.2, 0.0, 0.3, 0.0, 0.1, 0.0, 0.0], format='csr')
    R = R + sp.csr_matrix(np.outer(attachment, attachment))
    kappa, lam = 0.2, 1.7
    normal = HNormal(R, Alpha2Action(M, S, kappa), lam)
    md, sd, rd = M.toarray(), S.toarray(), R.toarray()
    A = kappa**2 * md + sd
    H = rd + lam * A @ np.linalg.solve(md, A)
    return normal, H, md, sd, rd


def test_mixed_dense_oracle_constant_smooth_irregular():
    normal, H, md, sd, rd = _fixture()
    rho = 0.17
    mixed = BalancedMixed(normal, rho)
    alpha = np.sqrt(normal.lam * rho)
    C = rd + normal.lam * (normal.metric.kappa**4 * md
                           + 2 * normal.metric.kappa**2 * sd)
    K = np.block([[C, alpha * sd], [alpha * sd, -rho * md]])
    W = np.diag(mixed.w)
    block_W = np.block([[W, np.zeros_like(W)], [np.zeros_like(W), W]])
    scaled_K = block_W @ K @ block_W / rho
    assert np.allclose(scaled_K, scaled_K.T, atol=2e-13)
    assert np.allclose(mixed.aslinearoperator() @ np.arange(14, dtype=float),
                       scaled_K @ np.arange(14, dtype=float), atol=2e-13)
    fields = [np.ones(7),
              np.array([0.0, 0.2, 0.6, 0.9, 1.2, 1.25, 1.3]),
              np.array([0.4, -1.3, 2.1, -0.2, 0.8, 3.2, -2.4])]
    for x_true in fields:
        rhs = H @ x_true
        uv = np.linalg.solve(scaled_K, mixed.rhs(rhs))
        x, y = mixed.solution(uv)
        assert np.allclose(x, x_true, rtol=1e-9, atol=1e-9)
        assert np.allclose(y, alpha / rho * np.linalg.solve(md, sd @ x_true),
                           rtol=1e-9, atol=1e-9)
        residuals = mixed.fresh_residuals(uv, rhs)
        assert residuals['mixed_relative_residual'] < 1e-9
        assert residuals['original_schur_relative_residual'] < 1e-9


def test_converged_auxiliary_and_flexible_gmres():
    normal, H, md, sd, _ = _fixture()
    d = md.sum(axis=1)
    shift = np.sqrt(d * np.maximum(normal.R.diagonal(), 0.0) / normal.lam)
    B = sd + normal.metric.kappa**2 * md + np.diag(shift)
    exact_cycle = LinearOperator(B.shape, matvec=lambda x: np.linalg.solve(B, x), dtype=np.float64)
    aux = SimpleNamespace(normal=normal, d=d, cycle=exact_cycle)
    pre = ConvergedAuxiliary(normal, aux, inner_rtol=1e-11, inner_maxiter=10)
    v = np.arange(1, 8, dtype=np.float64)
    assert np.allclose(pre(v), np.linalg.solve(B, d * np.linalg.solve(B, v)) / normal.lam)
    assert len(pre.last_solves) == 2
    assert all(item['fresh_relative_residual'] <= 1e-11 for item in pre.last_solves)
    x_true = np.array([0.4, -1.3, 2.1, -0.2, 0.8, 3.2, -2.4])
    rhs = H @ x_true
    # Variable preconditioning is allowed: alternate two positive scalings.
    calls = [0]

    def variable(v):
        calls[0] += 1
        return pre(v) * (1.0 if calls[0] % 2 else 1.1)

    x, report = flexible_gmres(normal, rhs, variable, restart=7,
                               maxiter=14, rtol=1e-9)
    assert report['converged'], report
    assert report['fresh_relative_residual'] <= 1e-9
    assert np.allclose(x, x_true, rtol=1e-8, atol=1e-8)

    mixed = BalancedMixed(normal, 0.17)
    block_pre = BalancedMixedPreconditioner(mixed, pre)
    uv, block_report = flexible_gmres(mixed, mixed.rhs(rhs), block_pre,
                                      restart=14, maxiter=28, rtol=1e-9)
    assert block_report['converged'], block_report
    x_mixed, _ = mixed.solution(uv)
    assert np.allclose(x_mixed, x_true, rtol=1e-8, atol=1e-8)
    assert mixed.fresh_residuals(uv, rhs)['original_schur_relative_residual'] < 1e-9


def test_memory_count_national():
    count = national_memory_count(17_136_631, 52_941_873,
                                  52_941_873, 10_856_267, restart=20)
    assert count['scalar_vector_bytes'] == 137_093_048
    assert count['mixed_vector_bytes'] == 274_186_096
    assert count['mixed_fgmres_basis_bytes'] == 41 * 274_186_096


def test_fixed_mass_polynomial_and_stationary_preconditioner():
    normal, H, md, sd, _ = _fixture()
    inverse = ChebyshevMassInverse(normal.metric.M, degree=30)
    assert inverse.uniform_truncation_bound < 1e-15
    for rhs in [np.ones(7), np.linspace(-1, 2, 7), np.array([1., -2., 3., 4., -5., 6., -7.])]:
        assert np.allclose(inverse(rhs), np.linalg.solve(md, rhs), rtol=2e-14, atol=2e-14)
    fixed_metric = FixedMassAlpha2(normal.metric, degree=30)
    fixed_normal = HNormal(normal.R, fixed_metric, normal.lam)
    for field in [np.ones(7), np.linspace(0, 1, 7),
                  np.array([0.4, -1.3, 2.1, -0.2, 0.8, 3.2, -2.4])]:
        assert np.allclose(fixed_normal(field), H @ field, rtol=3e-12, atol=3e-12)
    # A 1-mm edge tests a much larger stiffness without changing the
    # row-normalized P1 mass spectrum or relying on solver convergence.
    em, es = assemble_p1(np.array([0, 1], np.int32), np.array([1, 2], np.int32),
                         np.array([1e-3, 100.0]), 3)
    einv = ChebyshevMassInverse(em, degree=30)
    e_rhs = np.array([1.0, -0.2, 0.3])
    assert np.allclose(einv(e_rhs), np.linalg.solve(em.toarray(), e_rhs), rtol=3e-14, atol=3e-12)
    e_metric = FixedMassAlpha2(Alpha2Action(em, es, .001), degree=30)
    e_field = np.array([1.0, 1.000001, -0.5])
    exact = (es.toarray() + .001**2 * em.toarray())
    dense_q = exact @ np.linalg.solve(em.toarray(), exact @ e_field)
    # The dense S@x path cancels diagonal/off-diagonal terms on the 1-mm
    # edge; the production difference form is more stable here.
    assert np.allclose(e_metric(e_field), dense_q, rtol=1e-10, atol=2e-7)

    d = md.sum(axis=1)
    shift = np.sqrt(d * np.maximum(normal.R.diagonal(), 0.0) / normal.lam)
    B = sd + normal.metric.kappa**2 * md + np.diag(shift)
    cycle = LinearOperator(B.shape, matvec=lambda v: 0.7 * v / np.diag(B), dtype=np.float64)
    aux = SimpleNamespace(normal=fixed_normal, d=d, cycle=cycle)
    one = FixedAuxiliary(fixed_normal, aux, cycles=1)
    five = FixedAuxiliary(fixed_normal, aux, cycles=5)
    probe = np.arange(1, 8, dtype=np.float64)
    one(probe)
    one_residuals = [s['fresh_relative_residual'] for s in one.last_solves]
    five(probe)
    five_residuals = [s['fresh_relative_residual'] for s in five.last_solves]
    assert max(five_residuals) < max(one_residuals)
    x_true = np.array([0.4, -1.3, 2.1, -0.2, 0.8, 3.2, -2.4])
    rhs = H @ x_true
    x, info = cg(fixed_normal.aslinearoperator(), rhs,
                 M=LinearOperator(H.shape, matvec=five, dtype=np.float64),
                 rtol=1e-10, atol=0, maxiter=30)
    assert info == 0
    assert np.linalg.norm(rhs - normal(x)) / np.linalg.norm(rhs) < 1e-10
    assert np.allclose(x, x_true, rtol=1e-8, atol=1e-8)
