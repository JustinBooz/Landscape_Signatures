"""Small synthetic checks for the metric-edge regional spectral basis."""

import unittest

import numpy as np
from scipy import sparse

from pedestrian_field_basis import MetricGraphBasis
from pedestrian_metric_graph import MetricGraphSPDE


def chain(segments: int, *, kappa: float = 0.7) -> MetricGraphSPDE:
    endpoints = np.column_stack((np.arange(segments), np.arange(1, segments + 1)))
    return MetricGraphSPDE(segments + 1, endpoints, np.ones(segments), kappa)


class MetricGraphBasisTests(unittest.TestCase):
    def test_generalized_modes_mean_length_norm_and_penalty(self):
        graph = chain(8)
        basis = MetricGraphBasis.build(graph, 5)
        self.assertTrue(sparse.isspmatrix_csr(basis.phi))
        self.assertEqual(basis.phi.shape, (9, 5))
        self.assertEqual(basis.modes_per_component.tolist(), [5])
        self.assertGreater(basis.factor_nnz_per_component[0], 0)
        self.assertGreater(basis.storage_bytes()["factor_lu_total"], 0)
        estimate = MetricGraphBasis.preflight_storage_estimate(graph, 5)
        self.assertGreater(estimate["basis_csr_upper_storage_bytes"], basis.storage_bytes()["phi_csr"])
        self.assertFalse(estimate["factor_peak_memory_bounded_by_estimate"])
        phi = basis.phi.toarray()  # synthetic fixture: nine nodes
        length = basis.component_lengths[0]
        np.testing.assert_allclose(phi.T @ graph.mass @ phi / length, np.eye(5), atol=1e-9)
        np.testing.assert_allclose(
            graph.stiffness @ phi,
            graph.mass @ phi @ np.diag(basis.eigenvalues),
            atol=1e-8,
        )
        np.testing.assert_allclose(phi[:, 0], 1, atol=1e-10)
        self.assertEqual(basis.eigenvalues[0], 0)
        coefficients = np.array([0.2, -1.3, 0.4, 0.7, -0.5])
        field = phi @ coefficients
        actual = graph.energy(field) / (length * graph.kappa**4)
        expected = coefficients @ (basis.penalty * coefficients)
        self.assertAlmostEqual(actual, expected, places=8)

    def test_disconnected_components_have_separate_constants_and_blocks(self):
        graph = MetricGraphSPDE(
            7, np.array([[0, 1], [1, 2], [2, 3], [4, 5], [5, 6]]),
            np.array([1.0, 2.0, 1.0, 2.0, 2.0]), 0.8,
        )
        basis = MetricGraphBasis.build(graph, 4)
        np.testing.assert_array_equal(basis.component_lengths, [4.0, 4.0])
        np.testing.assert_array_equal(basis.modes_per_component, [2, 2])
        np.testing.assert_array_equal(basis.eigenvalues[[0, 2]], [0, 0])
        phi = basis.phi.toarray()
        np.testing.assert_allclose(phi[:4, 2:], 0, atol=1e-15)
        np.testing.assert_allclose(phi[4:, :2], 0, atol=1e-15)
        design = basis.design(np.array([0, 4]), np.array([0.3, 0.8])).toarray()
        np.testing.assert_allclose(design[0, 2:], 0, atol=1e-15)
        np.testing.assert_allclose(design[1, :2], 0, atol=1e-15)

    def test_exact_edge_fraction_interpolation(self):
        graph = chain(4)
        basis = MetricGraphBasis.build(graph, 3)
        coefficients = np.array([0.4, 1.1, -0.7])
        field = np.asarray(basis.phi @ coefficients).ravel()
        edges = np.array([0, 2, 3, 1])
        fractions = np.array([0.0, 0.25, 1.0, 0.7])
        actual = np.asarray(basis.design(edges, fractions) @ coefficients).ravel()
        expected = [graph.interpolate(field, int(e), float(f * graph.lengths[e]))
                    for e, f in zip(edges, fractions)]
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertTrue(sparse.isspmatrix_csr(basis.design(edges, fractions)))

    def test_budget_convergence_on_fixed_smooth_fixture(self):
        graph = chain(12)
        x = np.linspace(0, 1, graph.node_count)
        target = np.cos(1.4 * np.pi * x) + 0.2 * x
        m = graph.mass
        errors = []
        for budget in (1, 3, 7):
            basis = MetricGraphBasis.build(graph, budget)
            coefficients = (basis.phi.T @ (m @ target)) / basis.component_lengths[0]
            projection = np.asarray(basis.phi @ coefficients).ravel()
            residual = target - projection
            errors.append(np.sqrt(residual @ (m @ residual)))
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])

    def test_reject_invalid_topology_budget_and_hybrid_mass(self):
        graph = chain(4)
        with self.assertRaisesRegex(ValueError, "mode_budget"):
            MetricGraphBasis.build(graph, 0)
        with self.assertRaisesRegex(ValueError, "capacity"):
            MetricGraphBasis.build(graph, 5)
        disjoint = MetricGraphSPDE(
            4, np.array([[0, 1], [2, 3]]), np.ones(2), 0.7
        )
        with self.assertRaisesRegex(ValueError, "every disconnected component"):
            MetricGraphBasis.build(disjoint, 1)
        hybrid = MetricGraphSPDE(
            5, graph.endpoints, graph.lengths, graph.kappa, mass_lumped=True
        )
        with self.assertRaisesRegex(ValueError, "consistent FEM mass"):
            MetricGraphBasis.build(hybrid, 2)
        isolate = MetricGraphSPDE(
            6, graph.endpoints, graph.lengths, graph.kappa, isolated_mass=1.0
        )
        with self.assertRaisesRegex(ValueError, "isolated vertices"):
            MetricGraphBasis.build(isolate, 2)

    def test_invalid_observation_coordinates(self):
        basis = MetricGraphBasis.build(chain(3), 2)
        for edges, fractions in [
            ([3], [0.5]), ([0], [-0.1]), ([0], [1.1]),
            ([0], [np.nan]), ([0, 1], [0.5]),
        ]:
            with self.subTest(edges=edges, fractions=fractions), self.assertRaises(ValueError):
                basis.design(np.array(edges), np.array(fractions))


if __name__ == "__main__":
    unittest.main()
