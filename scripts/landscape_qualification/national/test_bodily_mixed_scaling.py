"""Tiny, deterministic checks for exact component coordinates and export precision."""
from __future__ import annotations

import unittest

import numpy as np

from bodily_completion_solver import make_p1_fixture
from bodily_mixed_solver import MixedOperator
from bodily_mixed_scaling import ComponentCoordinates, ScaledMixedFixture, high_precision_reference
from test_bodily_mixed_solver import disconnected_fixture


def cases():
    return (
        ('line', make_p1_fixture(np.array([.4, 1.2, .6]))),
        ('disconnected', disconnected_fixture()),
        ('edge_0p00754_m', make_p1_fixture(np.array([.00754, .3, 2.0]), branch=True)),
        ('edge_0p0001_m', make_p1_fixture(np.array([.0001, .3, 2.0]), branch=True)),
    )


def registered_rhs(fixture):
    n = fixture.M.shape[0]
    rng = np.random.default_rng(723+n)
    rng.standard_normal(2*n)
    rng.standard_normal(2*n)
    rng.standard_normal(n)
    return rng.standard_normal(n)


class ScalingTests(unittest.TestCase):
    def test_congruence_preserves_mixed_operator(self):
        for name, fixture in cases():
            with self.subTest(name=name):
                scaled = ScaledMixedFixture(fixture)
                op = MixedOperator(fixture.M, fixture.R, fixture.stiffness,
                                   fixture.lam, fixture.kappa)
                coords = ComponentCoordinates(fixture.S)
                rng = np.random.default_rng(22+op.n)
                pair = rng.normal(size=2*op.n)
                c, d = coords.parts(pair[:op.n])
                mapped = np.r_[c+d, pair[op.n:]]
                physical = op.action(mapped)
                expected = np.r_[coords.transpose(physical[:op.n]), physical[op.n:]]
                np.testing.assert_allclose(scaled.action(pair), expected,
                                           rtol=2e-13, atol=3e-13)
                np.testing.assert_allclose(scaled.original_action(pair[:op.n]),
                                           fixture.h(c+d), rtol=1e-10, atol=3e-10)

    def test_structured_float64_reference_can_retain_fixture_criterion(self):
        for name, fixture in cases():
            with self.subTest(name=name):
                rhs = registered_rhs(fixture)
                reference = high_precision_reference(fixture, rhs)
                coords = ComponentCoordinates(fixture.S)
                u = coords.encode_high_precision(reference['x_high_precision_decimal'])
                scaled = ScaledMixedFixture(fixture)
                structured_float = np.linalg.norm(rhs-scaled.original_action(u))/np.linalg.norm(rhs)
                structured_mp = reference['high_precision_structured_residual'](u, coords)
                self.assertLess(structured_float, 1e-8)
                self.assertLess(structured_mp, 1e-8)
                self.assertLess(abs(structured_float-structured_mp), 3e-12)
                if name != 'line':
                    self.assertGreater(reference['rounded_x_high_precision_original_residual'], 1e-8)


if __name__ == '__main__':
    unittest.main()
