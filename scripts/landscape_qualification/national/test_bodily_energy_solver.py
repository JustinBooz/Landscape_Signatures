"""Independent dense SPD oracle and checkpoint/STOP tests for candidate only."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from bodily_energy_solver import energy_minimizing_flexible_cg, EnergyStop


def test_existing_checkpoint_is_never_overwritten(tmp_path):
    path = tmp_path/'protected.npy'
    expected = np.array([7., 8.])
    np.save(path, expected)
    try:
        energy_minimizing_flexible_cg(lambda v: v, np.ones(2), lambda r: r,
                                      path, maxiter=1)
    except FileExistsError:
        pass
    else:
        raise AssertionError('existing checkpoint was accepted')
    assert np.array_equal(np.load(path), expected)


def test_variable_positive_preconditioner_dense_oracle(tmp_path):
    rng = np.random.default_rng(51)
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    A = q @ np.diag([.1, .3, .8, 1.5, 3., 8., 20., 60.]) @ q.T
    x_true = rng.normal(size=8)
    b = A @ x_true
    calls = 0

    def variable_pre(r):
        nonlocal calls
        calls += 1
        scale = .08 if calls % 2 else .22
        return np.linalg.solve(A, r) + scale * r / np.diag(A)

    path = tmp_path/'latest.npy'
    x, rec = energy_minimizing_flexible_cg(lambda v: A @ v, b, variable_pre,
                                            path, maxiter=80, rtol=1e-10)
    assert rec['converged'], rec
    residual = np.linalg.norm(b-A@x)/np.linalg.norm(b)
    assert residual <= 1e-10
    oracle = np.linalg.solve(A, b)
    forward = np.linalg.norm(x-oracle)/np.linalg.norm(oracle)
    assert forward <= np.linalg.cond(A) * residual * (1+1e-10) + 1e-13
    assert np.array_equal(np.load(path), x)
    assert all(v['original_objective_increment'] < 0 for v in rec['checkpoints'])
    assert all(v['directional_derivative'] < 0 and v['curvature'] > 0
               for v in rec['checkpoints'])


def test_ill_scaled_rhs_and_original_action_authority(tmp_path):
    A = np.diag([1e-6, 1., 1e6])
    b = np.array([1e-5, 2., -1e5])
    exact = np.linalg.solve(A, b)
    path = tmp_path/'ill.npy'
    x, rec = energy_minimizing_flexible_cg(lambda v: A @ v, b,
        lambda r: np.linalg.solve(A, r), path, maxiter=3, rtol=1e-8)
    assert rec['converged'], rec
    assert np.allclose(x, exact, rtol=1e-12, atol=1e-12)
    assert np.array_equal(np.load(path), x)
    # This preconditioner reports an exact correction for I, but the actual
    # original action is 2I; only the original residual may certify success.
    _, wrong = energy_minimizing_flexible_cg(lambda v: 2*v, np.ones(3),
        lambda r: r, tmp_path/'original.npy', maxiter=0, rtol=1e-8)
    assert not wrong['converged']


def test_stop_after_checkpoint_and_before_first_preconditioner(tmp_path):
    A = np.diag([1., 3.])
    b = np.ones(2)
    seen = []

    def stop_after_one():
        if seen:
            raise EnergyStop('STOP')

    path = tmp_path/'one.npy'
    x, rec = energy_minimizing_flexible_cg(lambda v: A @ v, b,
        lambda r: r, path, maxiter=5, stop_check=stop_after_one,
        progress=lambda _: seen.append(True))
    assert rec['status'] == 'stopped:STOP' and rec['iterations'] == 1
    assert np.array_equal(np.load(path), x)

    zero = tmp_path/'zero.npy'
    x0, initial = energy_minimizing_flexible_cg(lambda v: A @ v, b,
        lambda _: (_ for _ in ()).throw(AssertionError('preconditioner reached')),
        zero, maxiter=5,
        stop_check=lambda: (_ for _ in ()).throw(EnergyStop('before pre')))
    assert initial['status'] == 'stopped:before pre'
    assert initial['iterations'] == 0
    assert np.array_equal(np.load(zero), x0)
    assert np.array_equal(x0, np.zeros(2))


def test_failure_preserves_last_accepted_iterate(tmp_path):
    A = np.diag([1., 2.])
    b = np.ones(2)
    calls = 0

    def pre(r):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('stage failure')
        return r

    path = tmp_path/'failed.npy'
    x, rec = energy_minimizing_flexible_cg(lambda v: A @ v, b, pre,
                                            path, maxiter=3, rtol=1e-12)
    assert rec['status'] == 'failed:RuntimeError:stage failure'
    assert rec['iterations'] == 1
    assert np.array_equal(np.load(path), x)
