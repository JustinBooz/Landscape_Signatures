"""Independent tiny dense oracle for the frozen H/Q loss and spatial moments."""

import unittest

import numpy as np

from scripts.landscape_qualification.national.pedestrian_field_objective import BasisMoments, FrozenFieldQuadratic


class FrozenFieldObjectiveTest(unittest.TestCase):
    def test_coupled_footprint_and_reduced_basis(self):
        rng = np.random.default_rng(731)
        n, hdim, qdim, p = 7, 4, 3, 5
        B = rng.normal(size=(64, hdim, qdim)) * 0.2
        cells = rng.dirichlet(np.ones(64), size=n)
        phi = rng.normal(size=(n, p))
        h = rng.normal(size=(n, hdim + qdim))
        d1 = rng.uniform(2, 4, size=n)
        weight = rng.uniform(0.1, 1.0, size=n)
        delta = np.array([True, True, False, True, True, False, True])
        U = rng.normal(size=(p, hdim + qdim))
        ridge = 0.37
        field = FrozenFieldQuadratic(B)
        f = phi @ U

        # Build M independently from A_c.T @ A_c, without using the implementation's blocks.
        A = np.concatenate((np.broadcast_to(np.eye(hdim), (64, hdim, hdim)), B), axis=2)
        dense_M = np.einsum("nc,chk,chl->nkl", cells, A, A)
        dense_action = np.einsum("nkl,nl->nk", dense_M, f)
        dense_loss = d1 - 2 * np.sum(h * f, axis=1) + np.sum(f * dense_action, axis=1)
        g = weight * delta
        dense_objective = float(g @ dense_loss + ridge * np.sum(U * U))
        dense_grad = 2 * phi.T @ (g[:, None] * (dense_action - h)) + 2 * ridge * U

        np.testing.assert_allclose(field.apply(cells, f), dense_action, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(field.row_loss(cells, h, d1, f), dense_loss, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(field.gradient_f(cells, h, weight, delta, f),
                                   2 * g[:, None] * (dense_action - h), rtol=1e-12, atol=1e-12)
        moments = BasisMoments.from_blocks([
            dict(phi=phi[:3], cells=cells[:3], h=h[:3], d1=d1[:3], weight=weight[:3], delta=delta[:3]),
            dict(phi=phi[3:], cells=cells[3:], h=h[3:], d1=d1[3:], weight=weight[3:], delta=delta[3:]),
        ], field)
        np.testing.assert_allclose(moments.action(U, field, ridge),
                                   phi.T @ (g[:, None] * dense_action) + ridge * U, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(moments.objective(U, field, ridge), dense_objective, places=11)
        np.testing.assert_allclose(moments.gradient(U, field, ridge), dense_grad, rtol=1e-12, atol=1e-12)

    def test_q_zero_is_weighted_ridge(self):
        rng = np.random.default_rng(812)
        field = FrozenFieldQuadratic(np.empty((64, 3, 0)))
        cells = rng.dirichlet(np.ones(64), size=4)
        f = rng.normal(size=(4, 3))
        np.testing.assert_array_equal(field.apply(cells, f), f)


if __name__ == "__main__":
    unittest.main()
