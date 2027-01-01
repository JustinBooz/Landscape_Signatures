"""Independent dense P1/B oracle for exact degree-2 auxiliary condensation."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

try:
    from .bodily_chain_preconditioner import Degree2ChainCondensation
except ImportError:
    from bodily_chain_preconditioner import Degree2ChainCondensation


KAPPA = 0.001
LAMBDA = 110.0333503301481


def _independent_dense_B(n, edges, rdiag):
    """Accumulate dense element matrices without calling production assembly."""
    mass = np.zeros((n, n), np.float64)
    stiff = np.zeros((n, n), np.float64)
    for a, b, length in edges:
        if a == b:
            mass[a, a] += length
        else:
            mass[a, a] += length / 3
            mass[b, b] += length / 3
            mass[a, b] += length / 6
            mass[b, a] += length / 6
            stiff[a, a] += 1 / length
            stiff[b, b] += 1 / length
            stiff[a, b] -= 1 / length
            stiff[b, a] -= 1 / length
    d = mass.sum(axis=1)
    shift = np.sqrt(d * np.asarray(rdiag) / LAMBDA)
    return stiff + KAPPA**2 * mass + np.diag(shift)


def _main_graph():
    # Two separate paths between 0 and 3; 0--1 is also a parallel segment.
    # A pure triangle, a self-loop-only node, and a 5-km signed B off-diagonal
    # coexist with 3–5-mm edges and disconnected components.
    edges = [(0, 1, .003), (0, 1, .007), (1, 3, 1.2),
             (0, 2, .005), (2, 3, 2.0), (0, 4, .4), (3, 5, 1.1),
             (0, 0, .25),
             (6, 7, .08), (7, 8, .11), (8, 6, .13),
             (9, 9, .7),
             (10, 11, 5000.), (11, 12, .005), (12, 13, .003),
             (14, 15, .2), (14, 15, .4)]
    rdiag = np.array([1e-9 if i % 3 != 0 else 4e-9 for i in range(16)])
    B = _independent_dense_B(16, edges, rdiag)
    return B


def test_dense_national_scale_constant_smooth_random_and_structure():
    dense_B = _main_graph()
    assert dense_B[10, 11] > 0  # Long edge makes signed off-diagonal positive.
    assert np.min(np.linalg.eigvalsh(dense_B)) > 0
    condensed = Degree2ChainCondensation(sp.csr_matrix(dense_B))
    retained = set(condensed.retained_nodes.tolist())
    assert 6 in retained  # Anchor retained for all-degree-2 triangle.
    assert 7 not in retained and 8 not in retained
    assert 9 in retained  # Positive self-loop diagonal, no off-diagonal neighbors.
    assert condensed.chain_count >= 4
    assert condensed.memory_count()['interior_nodes'] + condensed.memory_count()['retained_nodes'] == 16
    assert condensed.memory_count()['persistent_total_bytes'] >= condensed.memory_count()['chain_array_bytes']
    assert np.linalg.eigvalsh(condensed.reduced.toarray()).min() > 0
    # Independent block-matrix Schur complement checks both multiple paths
    # and the all-degree-2 cycle's same-endpoint correction.
    rr = condensed.retained_nodes
    ii = np.setdiff1d(np.arange(16), rr)
    oracle_schur = (dense_B[np.ix_(rr, rr)] -
                    dense_B[np.ix_(rr, ii)] @
                    np.linalg.solve(dense_B[np.ix_(ii, ii)], dense_B[np.ix_(ii, rr)]))
    assert np.allclose(condensed.reduced.toarray(), oracle_schur, rtol=1e-12, atol=1e-10)

    rng = np.random.default_rng(20270101)
    rhs_cases = [np.ones(16), np.linspace(-.5, .6, 16), rng.normal(size=16)]
    for rhs in rhs_cases:
        oracle = np.linalg.solve(dense_B, rhs)
        got = condensed.solve(rhs)
        assert np.linalg.norm(rhs - dense_B @ got) / np.linalg.norm(rhs) < 1e-8
        assert np.allclose(got, oracle, rtol=1e-6, atol=1e-5)
        c = condensed.condense_rhs(rhs)
        retained_solution = np.linalg.solve(condensed.reduced.toarray(), c.reduced_rhs)
        assert np.allclose(condensed.reconstruct(retained_solution, c), got,
                           rtol=1e-8, atol=1e-8)


def test_single_long_chain_compiles_linear_traversal():
    n = 10_000
    edges = np.arange(n - 1)
    # Ordinary second-order tridiagonal B, exact and SPD; this checks that
    # traversal does not recurse per node and keeps original ordering.
    main = np.full(n, 2.0)
    main[0] = main[-1] = 1.0
    B = sp.diags((-np.ones(n - 1), main + 1e-3, -np.ones(n - 1)),
                 offsets=(-1, 0, 1), format='csr')
    condensed = Degree2ChainCondensation(B, check_symmetry=False)
    assert condensed.chain_count == 1
    assert condensed.retained_nodes.tolist() == [0, n - 1]
    assert condensed.nodes.size == n - 2
    rhs = np.sin(edges * .01)
    rhs = np.concatenate((rhs, [0.2]))
    got = condensed.solve(rhs)
    assert np.linalg.norm(rhs - B @ got) / np.linalg.norm(rhs) < 1e-8


def test_national_scale_constant_mode_cancellation_is_detected():
    # A tiny-edge chain has a weakly constrained constant mode: this is an
    # intentionally difficult national-scale fixture, not a claimed B solve.
    n = 64
    dense_B = _independent_dense_B(n,
        [(j, j + 1, .003) for j in range(n - 1)], np.full(n, 1e-9))
    condensed = Degree2ChainCondensation(sp.csr_matrix(dense_B))
    rr = condensed.retained_nodes
    ii = np.setdiff1d(np.arange(n), rr)
    oracle_schur = (dense_B[np.ix_(rr, rr)] -
                    dense_B[np.ix_(rr, ii)] @
                    np.linalg.solve(dense_B[np.ix_(ii, ii)], dense_B[np.ix_(ii, rr)]))
    got_schur = condensed.reduced.toarray()
    assert np.linalg.norm(got_schur - oracle_schur) / np.linalg.norm(oracle_schur) < 1e-11
    # Tiny absolute Schur errors can be material relative to a near-cancelled
    # row sum. The fixture-only solve must report its fresh original residual.
    constant = np.ones(rr.size)
    row_diff = np.max(np.abs((got_schur - oracle_schur) @ constant))
    row_scale = np.min(np.abs(oracle_schur @ constant))
    assert row_diff / row_scale > 1e-9
    with pytest.raises(RuntimeError, match='full original-B fresh residual failed'):
        condensed.solve(np.ones(n))
    # A separately known constant *solution* isolates forward error from the
    # scaled fresh residual: excellent x accuracy does not certify 1e-8 here.
    known = np.ones(n)
    known_rhs = dense_B @ known
    state = condensed.condense_rhs(known_rhs)
    got = condensed.reconstruct(
        np.linalg.solve(condensed.reduced.toarray(), state.reduced_rhs), state)
    assert np.max(np.abs(got - known)) < 1e-8
    assert np.linalg.norm(known_rhs - dense_B @ got) / np.linalg.norm(known_rhs) > 1e-8


def test_nonpositive_and_cancellation_pivots_raise():
    bad = sp.csr_matrix(np.array([[1., 2., 0.], [2., 1., 2.], [0., 2., 1.]]))
    with pytest.raises(ValueError, match='positive diagonal'):
        Degree2ChainCondensation(bad)
    # Interior 2x2 is SPD but almost singular; flag the loss of digits rather
    # than quietly producing an inaccurate Schur complement.
    tiny = 1e-9
    near = np.array([[2., tiny, 0., 0.],
                     [tiny, 1., 1. - 1e-14, 0.],
                     [0., 1. - 1e-14, 1., tiny],
                     [0., 0., tiny, 2.]])
    with pytest.raises(ValueError, match='cancellation'):
        Degree2ChainCondensation(sp.csr_matrix(near))
