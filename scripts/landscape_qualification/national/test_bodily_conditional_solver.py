"""Independent dense checks of the exact normal equations and AMG proposal."""

import numpy as np
import scipy.sparse as sp

from bodily_conditional_solver import AMGGuard, AuxiliaryAMG, HNormal, solve_scalar
from bodily_metric_operator import Alpha2Action, assemble_p1


def _fixture(nx=9, ny=8):
    u, v = [], []
    for j in range(ny):
        for i in range(nx):
            k = j * nx + i
            if i + 1 < nx:
                u.append(k); v.append(k + 1)
            if j + 1 < ny:
                u.append(k); v.append(k + nx)
    # Distinct parallel geometry contributes twice to the same endpoint pair.
    u.append(0); v.append(1)
    length = np.linspace(12.0, 70.0, len(u))
    n = nx * ny
    M, S = assemble_p1(np.array(u), np.array(v), length, n)
    rng = np.random.default_rng(20270101)
    rows, cols, vals = [], [], []
    for a, b in zip(u, v):
        t = rng.uniform(0.1, 0.9)
        w = rng.uniform(0.3, 1.7)
        for x, y, z in ((a, a, w*(1-t)**2), (b, b, w*t*t),
                        (a, b, w*t*(1-t)), (b, a, w*t*(1-t))):
            rows.append(x); cols.append(y); vals.append(z)
    R = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return M, S, R


def test_exact_normal_and_auxiliary_amg_known_answer():
    M, S, R = _fixture()
    kappa, lam = 0.001, 0.08
    metric = Alpha2Action(M, S, kappa)
    normal = HNormal(R, metric, lam)
    md = M.toarray()
    sd = S.toarray()
    a = kappa**2 * md + sd
    hd = R.toarray() + lam * (a @ np.linalg.solve(md, a))
    rng = np.random.default_rng(54)
    planted = rng.standard_normal(M.shape[0])
    rhs = hd @ planted
    np.testing.assert_allclose(normal(planted), rhs, rtol=2e-10, atol=1e-10)
    guard = AMGGuard(max_coarse=12, max_coarse_component=20,
                     max_coarse_dense_fill_bytes=10_000_000)
    pre = AuxiliaryAMG(normal, guard)
    assert pre.levels >= 2
    assert pre.operator_complexity <= guard.max_operator_complexity
    z = rng.standard_normal(len(rhs))
    p = rng.standard_normal(len(rhs))
    assert np.dot(z, pre(z)) > 0
    np.testing.assert_allclose(np.dot(z, pre(p)), np.dot(p, pre(z)), rtol=1e-8)
    x, report = solve_scalar(normal, rhs, pre, rtol=1e-8, maxiter=300,
                             checkpoint_every=10)
    assert report['converged'], report
    np.testing.assert_allclose(x, planted, rtol=2e-5, atol=2e-5)
    expected_obj = 0.5 * np.dot(x, hd @ x) - np.dot(rhs, x)
    np.testing.assert_allclose(report['normal_objective'], expected_obj, rtol=1e-10)
    assert report['normal_objective'] < normal.objective(np.zeros_like(x), rhs)
    assert report['checkpoints'][0]['iteration'] == 1


def test_forecast_guard_rejects_before_hierarchy():
    M, S, R = _fixture(4, 4)
    normal = HNormal(R, Alpha2Action(M, S, 0.001), 0.1)
    try:
        AuxiliaryAMG(normal, AMGGuard(max_estimated_build_bytes=1))
    except MemoryError as exc:
        assert 'forecast' in str(exc)
    else:
        raise AssertionError('setup guard did not reject')


def test_unobserved_disconnected_component_remains_explicit():
    u = np.array([0, 1, 3, 4], np.int32)
    v = np.array([1, 2, 4, 5], np.int32)
    M, S = assemble_p1(u, v, np.array([20., 25., 30., 35.]), 6)
    R = sp.diags([1., 0., 0., 0., 0., 0.], format='csr')
    normal = HNormal(R, Alpha2Action(M, S, .001), .1)
    pre = AuxiliaryAMG(normal, AMGGuard(max_coarse=2))
    planted = np.array([1., -1., 0.5, 0., 0., 0.])
    rhs = normal(planted)
    x, report = solve_scalar(normal, rhs, pre, rtol=1e-8, maxiter=100)
    assert report['converged'], report
    np.testing.assert_allclose(x[:3], planted[:3], rtol=2e-5, atol=2e-5)
    np.testing.assert_array_equal(x[3:], np.zeros(3))
