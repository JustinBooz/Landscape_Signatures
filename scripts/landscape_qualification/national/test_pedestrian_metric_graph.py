"""Small synthetic numerical qualification; no geography or visual data reads."""

import unittest

import numpy as np

from pedestrian_metric_graph import MetricGraphSPDE


class MetricGraphSPDETests(unittest.TestCase):
    def test_small_dense_oracle_spd_and_constant_mode(self):
        graph = MetricGraphSPDE(
            4, np.array([[0, 1], [1, 2], [1, 3]]),
            np.array([2.0, 3.0, 5.0]), 0.7,
        )
        m = graph.mass.toarray()
        k = graph.stiffness.toarray()
        m_ref = np.array([
            [2/3, 1/3, 0, 0],
            [1/3, 2/3 + 1 + 5/3, 1/2, 5/6],
            [0, 1/2, 1, 0],
            [0, 5/6, 0, 5/3],
        ])
        k_ref = np.array([
            [1/2, -1/2, 0, 0],
            [-1/2, 1/2 + 1/3 + 1/5, -1/3, -1/5],
            [0, -1/3, 1/3, 0],
            [0, -1/5, 0, 1/5],
        ])
        np.testing.assert_allclose(m, m_ref, rtol=0, atol=1e-14)
        np.testing.assert_allclose(k, k_ref, rtol=0, atol=1e-14)
        b = 0.7**2 * m_ref + k_ref
        q = b @ np.linalg.solve(m_ref, b)
        x = np.array([0.4, -0.7, 1.2, 2.0])
        np.testing.assert_allclose(graph.action(x), q @ x, rtol=1e-12)
        np.testing.assert_allclose(graph.linear_operator() @ x, q @ x, rtol=1e-12)
        np.testing.assert_allclose(k @ np.ones(4), 0, atol=1e-14)
        np.testing.assert_allclose(
            graph.action(np.ones(4)), 0.7**4 * m @ np.ones(4), rtol=1e-12
        )
        self.assertGreater(np.linalg.eigvalsh(q).min(), 0)
        self.assertGreater(graph.energy(x), 0)

    def test_branch_renaming_and_disconnected_blocks(self):
        endpoints = np.array([[0, 1], [1, 2], [1, 3], [4, 5]])
        lengths = np.array([1.0, 1.7, 0.9, 2.3])
        graph = MetricGraphSPDE(6, endpoints, lengths, 1.2)
        x = np.array([0.2, 1.4, -0.8, 3.0, 0.5, -2.0])
        permutation = np.array([3, 0, 5, 1, 4, 2])
        renamed = MetricGraphSPDE(6, permutation[endpoints], lengths, 1.2)
        renamed_x = np.empty_like(x)
        renamed_x[permutation] = x
        np.testing.assert_allclose(
            renamed.action(renamed_x)[permutation],
            graph.action(x), rtol=1e-12,
        )
        isolated_component_input = x.copy()
        isolated_component_input[4:] = 0
        np.testing.assert_allclose(graph.action(isolated_component_input)[4:], 0, atol=1e-14)

    def test_isolates_require_explicit_atomic_mass(self):
        with self.assertRaisesRegex(ValueError, "isolated vertices"):
            MetricGraphSPDE(3, np.array([[0, 1]]), np.array([2.0]), 0.5)
        graph = MetricGraphSPDE(
            3, np.array([[0, 1]]), np.array([2.0]), 0.5,
            isolated_mass=4.0,
        )
        np.testing.assert_array_equal(graph.isolated_nodes, [2])
        x = np.array([0.0, 0.0, 3.0])
        self.assertAlmostEqual(graph.action(x)[2], 0.5**4 * 4.0 * 3.0)
        np.testing.assert_allclose(graph.action(x)[:2], 0, atol=1e-14)

    def test_interpolation_and_invalid_inputs(self):
        graph = MetricGraphSPDE(2, np.array([[0, 1]]), np.array([8.0]), 0.8)
        x = np.array([10.0, 22.0])
        self.assertEqual(graph.interpolate(x, 0, 0), 10.0)
        self.assertEqual(graph.interpolate(x, 0, 2), 13.0)
        self.assertEqual(graph.interpolate(x, 0, 8), 22.0)
        with self.assertRaises(ValueError):
            graph.interpolate(x, 0, 9)
        for ends, lengths in [
            ([[0, 0]], [1.0]), ([[0, 1], [1, 0]], [1.0, 2.0]),
            ([[0, 1]], []), ([[0, 1]], [0.0]), ([[0, 1]], [np.nan]),
        ]:
            with self.subTest(ends=ends, lengths=lengths), self.assertRaises(ValueError):
                MetricGraphSPDE(2, np.asarray(ends), np.asarray(lengths), 0.8)
        with self.assertRaises(ValueError):
            MetricGraphSPDE(2, np.array([[0, 2]]), np.array([1.0]), 0.8)
        with self.assertRaises(ValueError):
            MetricGraphSPDE(2, np.array([[0, 1]]), np.array([1.0]), 0.0)

    def test_mass_lumped_is_explicit_approximation(self):
        ends = np.array([[0, 1], [1, 2]])
        lengths = np.array([1.0, 2.0])
        graph = MetricGraphSPDE(3, ends, lengths, 0.8, mass_lumped=True)
        x = np.array([1.0, -0.4, 2.0])
        b = graph.b.toarray()
        diagonal = graph.mass.toarray().sum(axis=1)
        np.testing.assert_allclose(graph.action(x), b @ ((b @ x) / diagonal))

    def test_subdivision_converges_at_original_endpoints(self):
        # Compare endpoint covariance on one physical interval. A finite mesh
        # is not expected to reproduce another mesh's covariance exactly.
        def endpoint_covariance(segments):
            ends = np.column_stack((np.arange(segments), np.arange(1, segments + 1)))
            graph = MetricGraphSPDE(
                segments + 1, ends, np.full(segments, 4.0 / segments), 0.65
            )
            m = graph.mass.toarray()  # fixture only: at most 17 nodes
            b = graph.b.toarray()
            covariance = np.linalg.solve(b, m) @ np.linalg.inv(b)
            return covariance[np.ix_([0, segments], [0, segments])]

        reference = endpoint_covariance(16)
        errors = [np.linalg.norm(endpoint_covariance(n) - reference) for n in (1, 2, 4, 8)]
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertGreater(errors[2], errors[3])
        self.assertGreater(errors[0], 1e-6)


if __name__ == "__main__":
    unittest.main()
