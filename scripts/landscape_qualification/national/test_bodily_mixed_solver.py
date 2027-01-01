"""Dense small checks of the mixed system against the original consistent-M H."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from bodily_completion_solver import FixtureOperator, make_p1_fixture
from bodily_mixed_solver import FixedBlockInverse, MixedOperator, minres_vector_forecast, solve_mixed


def fixed_exact_blocks(op: MixedOperator, alpha: float = 1.0) -> FixedBlockInverse:
    p1, p2 = op.balanced_block_actions(alpha)
    eye = np.eye(op.n)
    a = np.column_stack([p1(eye[:, j]) for j in range(op.n)])
    b = np.column_stack([p2(eye[:, j]) for j in range(op.n)])
    ca, cb = la.cho_factor(a), la.cho_factor(b)
    return FixedBlockInverse(lambda x: la.cho_solve(ca, x),
                             lambda x: la.cho_solve(cb, x))


def disconnected_fixture() -> FixtureOperator:
    a = make_p1_fixture(np.array([.4, 1.1]), branch=True)
    b = make_p1_fixture(np.array([.7, .2]), branch=False)
    return FixtureOperator(sp.block_diag((a.M, b.M), format='csc'),
                           sp.block_diag((a.S, b.S), format='csc'),
                           sp.block_diag((a.R, b.R), format='csc'),
                           a.kappa, a.lam)


class MixedSolverTests(unittest.TestCase):
    def test_exact_schur_symmetry_and_original_residual(self):
        cases = (
            ('line', make_p1_fixture(np.array([.4, 1.2, .6]))),
            ('branch', make_p1_fixture(np.array([.3, 1.4, .8]), branch=True)),
            ('disconnected', disconnected_fixture()),
            ('tiny_edge', make_p1_fixture(np.array([1e-4, .3, 2.0]), branch=True)),
        )
        for name, fixture in cases:
            with self.subTest(name=name):
                op = MixedOperator(fixture.M, fixture.R, fixture.stiffness,
                                   fixture.lam, fixture.kappa)
                rng = np.random.default_rng(723 + op.n)
                u, v = rng.standard_normal(2*op.n), rng.standard_normal(2*op.n)
                self.assertAlmostEqual(float(u @ op.action(v)), float(v @ op.action(u)), places=8)
                x0 = rng.standard_normal(op.n)
                t0 = op.g*la.solve(fixture.M.toarray(), op.b_action(x0))
                self.assertTrue(np.allclose(op.action(np.r_[x0, t0])[:op.n], fixture.h(x0),
                                            rtol=1e-9, atol=1e-9))
                rhs = rng.standard_normal(op.n)
                callback_items = []
                x, t, report = solve_mixed(op, rhs, fixed_exact_blocks(op), fixture.h,
                                           minres_rtol=1e-12, maxiter=120, max_restarts=4,
                                           progress=callback_items.append)
                self.assertEqual(len(callback_items), report['iterations'])
                self.assertEqual(report['total_cycles'], len(report['cycles']))
                self.assertLessEqual(report['total_cycles'], 5)
                self.assertTrue(all('callback_original_H_relative_residual' in item
                                    for item in callback_items))
                self.assertEqual(report['accepted'],
                                 report['fresh_original_H_relative_residual'] <= 1e-8 and
                                 report['fresh_scaled_constraint_residual'] <= 1e-8 and
                                 report['fresh_mixed_relative_residual'] <= 1e-8)
                if name in ('line', 'branch'):
                    self.assertTrue(report['accepted'], report)
                    self.assertLessEqual(report['fresh_original_H_relative_residual'], 1e-8)
                    self.assertLessEqual(report['fresh_scaled_constraint_residual'], 1e-8)
                    h_dense = np.column_stack([fixture.h(np.eye(op.n)[:, j]) for j in range(op.n)])
                    self.assertTrue(np.allclose(x, la.solve(h_dense, rhs), rtol=1e-7, atol=1e-7))
                # Disconnected and tiny-edge outcomes are measured, not assumed.

    def test_iteration_limit_retains_unaccepted_candidate(self):
        fixture = make_p1_fixture(np.array([1e-4, .3, 2.0]), branch=True)
        op = MixedOperator(fixture.M, fixture.R, fixture.stiffness,
                           fixture.lam, fixture.kappa)
        rhs = np.arange(1, op.n+1, dtype=np.float64)
        with tempfile.TemporaryDirectory() as temp:
            prefix = Path(temp) / 'mixed_candidate'
            x, t, report = solve_mixed(op, rhs, fixed_exact_blocks(op), fixture.h,
                                       minres_rtol=1e-14, maxiter=1, candidate_prefix=prefix)
            self.assertFalse(report['accepted'])
            self.assertEqual(report['iterations'], 1)
            self.assertTrue(prefix.with_suffix('.npy').exists())
            self.assertEqual(np.load(prefix.with_suffix('.npy')).shape, (2*op.n,))
            self.assertEqual(json.loads(prefix.with_suffix('.json').read_text())['accepted'], False)
            self.assertEqual(x.shape, t.shape)

    def test_vector_forecast_counts_full_coupled_q64(self):
        forecast = minres_vector_forecast()
        self.assertEqual(forecast['scipy_minres_live_mixed_vector_equivalents'], 9)
        self.assertEqual(forecast['wrapper_additional_mixed_vector_equivalents'], 3)
        self.assertEqual(forecast['scalar_mixed_vector_bytes'], 274_186_096)
        self.assertEqual(forecast['q64_mixed_vector_bytes'], 17_547_910_144)
        self.assertEqual(forecast['q64_twelve_vector_bytes'], 210_574_921_728)


if __name__ == '__main__':
    unittest.main()
