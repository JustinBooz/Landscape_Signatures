"""Independent tiny coupled H oracle and durable checkpoint failure tests."""

from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

sys.path.insert(0, str(Path(__file__).parent))
from bodily_metric_operator import Alpha2Action
from bodily_conditional_solver import HNormal
from bodily_stable_chain_preconditioner import StablePhysicalChainB
from bodily_chain_inverse import ChainAuxInverse
from bodily_chain_flexible_probe import checkpointed_flexible_gmres, CooperativeStop, qualify_original_candidate


def p1_fixture():
    n = 8
    edges = [(0, 1, .13), (1, 2, .18), (2, 3, .08), (3, 4, .23),
             (4, 5, .17), (5, 6, .21), (6, 7, .14), (1, 5, .36)]
    M = np.zeros((n, n))
    S = np.zeros((n, n))
    for a, b, length in edges:
        M[a, a] += length/3; M[b, b] += length/3
        M[a, b] += length/6; M[b, a] += length/6
        S[a, a] += 1/length; S[b, b] += 1/length
        S[a, b] -= 1/length; S[b, a] -= 1/length
    R = np.diag(np.linspace(2e-5, 8e-5, n))
    return M, S, R


def exact_reduced_cycle(chain):
    eye = np.eye(chain.retained_nodes.size)
    A = np.column_stack([chain.reduced_action(eye[:, j]) for j in range(eye.shape[0])])
    return LinearOperator(A.shape, matvec=lambda x: np.linalg.solve(A, x), dtype=np.float64)


def test_two_stage_chain_inverse_and_coupled_dense_H(tmp_path):
    M, S, R = p1_fixture()
    kappa, lam = .001, 110.0333503301481
    chain = StablePhysicalChainB(sp.csr_matrix(M), sp.csr_matrix(S), np.diag(R),
                                  kappa=kappa, lam=lam)
    inverse = ChainAuxInverse(chain, M.sum(axis=1), lam, exact_reduced_cycle(chain),
                              inner_rtol=1e-8, inner_maxiter=200)
    metric = Alpha2Action(sp.csr_matrix(M), sp.csr_matrix(S), kappa)
    normal = HNormal(sp.csr_matrix(R), metric, lam)
    A = S + kappa**2*M
    H = R + lam * A @ np.linalg.solve(M, A)
    x_true = np.linspace(-.3, .7, len(M))
    rhs = H @ x_true
    checkpoint = tmp_path/'latest.npy'
    x, report = checkpointed_flexible_gmres(normal, rhs, inverse, checkpoint,
        # This weak constant mode needs a stricter fixture tolerance to
        # compare forward solutions; national acceptance remains 1e-8.
        restart=20, maxiter=20, rtol=1e-12, stop_check=lambda: None,
        progress=lambda _: None)
    oracle = np.linalg.solve(H, rhs)
    assert report['status'] == 'outer_converged'
    assert np.linalg.norm(rhs-H@x)/np.linalg.norm(rhs) < 1e-8
    assert np.allclose(x, oracle, rtol=1e-6, atol=1e-6)
    assert np.array_equal(np.load(checkpoint), x)
    assert len(inverse.last_solves) == 2
    assert all(s['fresh_physical_relative_residual'] <= 1e-8 for s in inverse.last_solves)


def test_preconditioner_failure_keeps_last_completed_candidate(tmp_path):
    A = lambda x: np.array([x[0], 2*x[1]])
    b = np.ones(2)
    calls = 0

    def pre(v):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('diagnosed preconditioner failure')
        return v

    latest = tmp_path/'latest.npy'
    x, report = checkpointed_flexible_gmres(A, b, pre, latest,
        restart=2, maxiter=2, rtol=1e-12, stop_check=lambda: None,
        progress=lambda _: None)
    assert report['status'].startswith('failed:RuntimeError:diagnosed')
    assert report['iterations'] == 1
    assert np.array_equal(np.load(latest), x)
    assert np.linalg.norm(x) > 0


def test_stop_after_checkpoint_and_before_first_preconditioner(tmp_path):
    A = lambda x: np.array([x[0], 2*x[1]])
    b = np.ones(2)
    latest = tmp_path/'latest.npy'
    seen = []

    def after_one():
        if seen:
            raise CooperativeStop('test STOP')

    x, report = checkpointed_flexible_gmres(A, b, lambda v: v, latest,
        restart=2, maxiter=2, rtol=1e-12, stop_check=after_one,
        progress=lambda _: seen.append(1))
    assert report['status'] == 'stopped:test STOP'
    assert report['iterations'] == 1
    assert np.array_equal(np.load(latest), x)

    first = tmp_path/'first.npy'
    x0, failed = checkpointed_flexible_gmres(A, b, lambda _: (_ for _ in ()).throw(RuntimeError('should not run')),
        first, restart=2, maxiter=2, rtol=1e-12,
        stop_check=lambda: (_ for _ in ()).throw(CooperativeStop('before pre')),
        progress=lambda _: None)
    assert failed['status'] == 'stopped:before pre'
    assert np.array_equal(np.load(first), x0)
    assert np.array_equal(x0, np.zeros(2))


def test_original_action_rejects_fixed_action_candidate():
    b = np.ones(3)
    x = b.copy()  # Exact candidate for fixed identity action only.
    result = qualify_original_candidate(x, b, lambda v: v,
        lambda v: 2*v, outer_converged=True, rtol=1e-8)
    assert result['original_fresh_relative_residual'] == 1.0
    assert result['gpu_vs_original_cpu_action_discrepancy_relative_rhs'] == 1.0
    assert not result['converged']
