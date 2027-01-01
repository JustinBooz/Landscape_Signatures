"""Independent element and high-precision oracles for stable auxiliary B."""

import numpy as np
import scipy.sparse as sp
import mpmath as mp
import pytest

try:
    from .bodily_stable_chain_preconditioner import StablePhysicalChainB
except ImportError:
    from bodily_stable_chain_preconditioner import StablePhysicalChainB


KAPPA = .001
LAMBDA = 110.0333503301481


def elements(n, edges, rdiag):
    M = np.zeros((n, n))
    S = np.zeros((n, n))
    weights = np.zeros((n, n))
    for a, b, length in edges:
        if a == b:
            M[a, a] += length
            continue
        M[a, a] += length / 3
        M[b, b] += length / 3
        M[a, b] += length / 6
        M[b, a] += length / 6
        S[a, a] += 1 / length
        S[b, b] += 1 / length
        S[a, b] -= 1 / length
        S[b, a] -= 1 / length
        w = 1 / length - KAPPA**2 * length / 6
        weights[a, b] += w
        weights[b, a] += w
    d = M.sum(axis=1)
    g = KAPPA**2 * d + np.sqrt(d * np.asarray(rdiag) / LAMBDA)
    assembled = S + KAPPA**2 * M + np.diag(np.sqrt(d * np.asarray(rdiag) / LAMBDA))
    return sp.csr_matrix(M), sp.csr_matrix(S), weights, g, assembled


def represented_high_precision_solve(weights, ground, rhs):
    # mpmath solves the *represented* floating coefficients to separate solve
    # error from P1 coefficient rounding. It does not reconstruct lost bits.
    mp.mp.dps = 70
    n = len(ground)
    A = mp.matrix(n)
    for i in range(n):
        A[i, i] = mp.mpf(str(ground[i]))
        for j in range(n):
            if i != j and weights[i, j]:
                w = mp.mpf(str(weights[i, j]))
                A[i, i] += w
                A[i, j] -= w
    result = mp.lu_solve(A, mp.matrix([mp.mpf(str(v)) for v in rhs]))
    return np.array([float(v) for v in result])


def diagnostics(op, x, rhs, assembled):
    stable_residual = np.asarray(rhs) - op.action(x)
    csr_residual = np.asarray(rhs) - assembled @ x
    # Dense spectral norm of the represented physical B is fixture-only.
    W = op.W.toarray()
    bnorm = np.linalg.norm(np.diag(W.sum(axis=1) + op.ground) - W, ord=2)
    return (np.linalg.norm(stable_residual) / np.linalg.norm(rhs),
            np.linalg.norm(csr_residual) / np.linalg.norm(rhs),
            np.linalg.norm(stable_residual) / (bnorm * np.linalg.norm(x) + np.linalg.norm(rhs)))


def test_tiny_chain_constant_solution_and_rhs_stress():
    n = 64
    edges = [(j, j + 1, .003) for j in range(n - 1)]
    M, S, W, g, assembled = elements(n, edges, np.full(n, 1e-9))
    op = StablePhysicalChainB(M, S, np.full(n, 1e-9), kappa=KAPPA, lam=LAMBDA)
    assert op.retained_nodes.tolist() == [0, n - 1]
    assert np.array_equal(op.action(np.ones(n)), op.ground)
    assert np.array_equal(op.reduced_action(np.ones(2)), op.reduced_ground)
    assert np.max(np.abs(op.ground - g)) < 1e-18
    assert op.negative_pair_count == 0
    for rhs in (op.action(np.ones(n)), np.ones(n),
                np.linspace(-.5, .6, n), np.random.default_rng(20270101).normal(size=n)):
        x, status = op.solve_fixture(rhs)
        ref = represented_high_precision_solve(W, g, rhs)
        stable_rel, csr_rel, backward = diagnostics(op, x, rhs, assembled)
        assert np.isfinite([stable_rel, csr_rel, backward]).all()
        assert stable_rel == status['stable_relative_residual']
        assert backward < 2e-15
        assert np.linalg.norm(x-ref)/np.linalg.norm(ref) < 1e-7
    known_rhs = op.action(np.ones(n))
    x, status = op.solve_fixture(known_rhs)
    assert np.max(np.abs(x-1)) < 1e-7
    assert status['stable_relative_residual'] < 1e-8


def test_signed_long_edge_retained_parallel_cycle_disconnected():
    edges = [(0, 1, .003), (1, 2, .005), (2, 3, .004),
             (3, 4, 5000.), (0, 5, .7), (5, 2, .9),
             (6, 7, .2), (7, 8, .3), (8, 6, .4),
             (9, 9, .5)]
    n = 10
    rdiag = np.full(n, 1e-9)
    M, S, W, g, assembled = elements(n, edges, rdiag)
    op = StablePhysicalChainB(M, S, rdiag, kappa=KAPPA, lam=LAMBDA)
    assert W[3, 4] < 0
    assert op.negative_pair_count == 1
    assert {3,4}.issubset(set(op.retained_nodes))
    assert 6 in op.retained_nodes and 7 not in op.retained_nodes and 8 not in op.retained_nodes
    assert 9 in op.retained_nodes
    assert np.max(np.abs(op.action(np.ones(n)) - g)) < 1e-18
    rr = op.retained_nodes
    ii = np.setdiff1d(np.arange(n), rr)
    physical = np.diag(W.sum(axis=1) + g) - W
    oracle_schur = physical[np.ix_(rr, rr)] - physical[np.ix_(rr, ii)] @ np.linalg.solve(
        physical[np.ix_(ii, ii)], physical[np.ix_(ii, rr)])
    reduced_probe = np.linspace(-.4, .8, len(rr))
    assert np.allclose(op.reduced_action(reduced_probe), oracle_schur @ reduced_probe,
                       rtol=1e-10, atol=1e-10)
    for rhs in (op.action(np.ones(n)), np.ones(n),
                np.linspace(-1, 1, n), np.random.default_rng(13).normal(size=n)):
        x, _ = op.solve_fixture(rhs)
        ref = represented_high_precision_solve(W, g, rhs)
        stable_rel, _, backward = diagnostics(op, x, rhs, assembled)
        assert stable_rel < 1e-8
        assert backward < 2e-15
        assert np.linalg.norm(x-ref)/np.linalg.norm(ref) < 1e-7


def test_material_asymmetry_is_rejected_per_pair():
    M, S, _, _, _ = elements(3, [(0, 1, .003), (1, 2, 2.)], np.full(3, 1e-9))
    S = S.tolil()
    S[0, 1] += 1e-8
    with pytest.raises(ValueError, match='material asymmetric off-diagonal pair'):
        StablePhysicalChainB(M, S.tocsr(), np.full(3, 1e-9), kappa=KAPPA, lam=LAMBDA)


def test_compiled_ten_thousand_node_chain_reconstructs_all_nodes():
    n, length = 10_000, .2
    mdiag = np.full(n, 2 * length / 3)
    mdiag[0] = mdiag[-1] = length / 3
    sdiag = np.full(n, 2 / length)
    sdiag[0] = sdiag[-1] = 1 / length
    M = sp.diags((np.full(n - 1, length / 6), mdiag,
                  np.full(n - 1, length / 6)), (-1, 0, 1), format='csr')
    S = sp.diags((np.full(n - 1, -1 / length), sdiag,
                  np.full(n - 1, -1 / length)), (-1, 0, 1), format='csr')
    op = StablePhysicalChainB(M, S, np.full(n, 1e-6), kappa=KAPPA, lam=LAMBDA)
    assert op.retained_nodes.tolist() == [0, n - 1]
    assert op.longest_chain == n - 2
    assert op.accumulated_rounding_chain_count == 1
    assert 0 < op.max_cross_rel_disagreement < 1e-10
    assert op.reduced_W[0, 1] > 0  # Tiny coupling is retained, not deleted.
    b = op.action(np.ones(n))
    x, status = op.solve_fixture(b)
    assert np.max(np.abs(x - 1)) < 1e-7
    assert status['stable_relative_residual'] < 1e-8
    assert op.memory_count()['interior_nodes'] == n - 2
