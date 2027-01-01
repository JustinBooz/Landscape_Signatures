"""Small independent dense normal-system oracle for the coupled solver."""

import unittest

import numpy as np
import torch

from scripts.landscape_qualification.national.pedestrian_field_objective import FrozenFieldQuadratic
from scripts.landscape_qualification.national.pedestrian_field_solver import ReducedFieldSystem


class ReducedFieldSolverTest(unittest.TestCase):
    def _case(self, device, full_penalty):
        rng = np.random.default_rng(1391)
        n, p, hdim, qdim = 11, 3, 2, 2  # 12 unknowns: independent dense solve is cheap
        B = rng.normal(size=(64, hdim, qdim)) * 0.1
        phi = rng.normal(size=(n, p))
        cells = rng.dirichlet(np.ones(64), size=n)
        h = rng.normal(size=(n, hdim + qdim))
        d1 = rng.uniform(2, 5, size=n)
        weight = rng.uniform(0.2, 1, size=n)
        delta = np.array([True, True, False, True, True, True, False, True, True, True, True])
        if full_penalty:
            R = rng.normal(size=(p, p))
            penalty = R.T @ R + 0.2 * np.eye(p)
        else:
            penalty = np.array([0.4, 0.8, 1.2])
        S = np.diag(penalty) if penalty.ndim == 1 else penalty
        lam = 0.13
        field = FrozenFieldQuadratic(B)
        blocks = [dict(phi=phi[sl], cells=cells[sl], h=h[sl], d1=d1[sl], weight=weight[sl], delta=delta[sl])
                  for sl in (slice(0, 4), slice(4, 8), slice(8, n))]
        penalty_arg = torch.as_tensor(penalty, dtype=torch.float64, device=device) if device == "cuda" else penalty
        sys = ReducedFieldSystem.from_blocks(blocks, field, penalty=penalty_arg, lambda_penalty=lam, device=device)

        # Independent dense K×K footprint M and full (P K)×(P K) normal matrix.
        A = np.concatenate((np.broadcast_to(np.eye(hdim), (64, hdim, hdim)), B), axis=2)
        M = np.einsum("nc,chk,chl->nkl", cells, A, A)
        g = weight * delta
        mass = g.sum()
        normal = sum(g[i] * np.kron(np.outer(phi[i], phi[i]), M[i]) for i in range(n)) / mass
        normal += lam * np.kron(S, np.eye(hdim + qdim))
        rhs = (phi.T @ (g[:, None] * h) / mass).reshape(-1)
        expected = np.linalg.solve(normal, rhs).reshape(p, hdim + qdim)
        fit = sys.solve(rtol=1e-10, maxiter=100)
        self.assertTrue(fit.converged, fit.reason)
        self.assertLessEqual(fit.relative_residual, 1e-10)
        np.testing.assert_allclose(fit.coefficients, expected, rtol=1e-9, atol=1e-9)
        x = rng.normal(size=expected.shape)
        np.testing.assert_allclose(sys.action(torch.as_tensor(x, dtype=torch.float64, device=device)).cpu().numpy().reshape(-1),
                                   normal @ x.reshape(-1), rtol=1e-11, atol=1e-11)
        f = phi @ x
        loss = d1 - 2 * np.sum(h * f, axis=1) + np.einsum("nk,nkl,nl->n", f, M, f)
        objective = float(g @ loss / mass + lam * np.sum(x * (S @ x)))
        self.assertAlmostEqual(sys.value(torch.as_tensor(x, dtype=torch.float64, device=device))[0], objective, places=10)
        gradient = 2 * (normal @ x.reshape(-1) - rhs)
        np.testing.assert_allclose(sys.gradient(torch.as_tensor(x, dtype=torch.float64, device=device)).cpu().numpy().reshape(-1),
                                   gradient, rtol=1e-11, atol=1e-11)
        warm = sys.solve(initial=fit.coefficients, rtol=1e-9, maxiter=2)
        self.assertTrue(warm.converged)
        self.assertEqual(warm.iterations, 0)

    def test_cpu_diagonal_penalty(self):
        self._case("cpu", False)

    def test_cpu_symmetric_penalty(self):
        self._case("cpu", True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_symmetric_penalty(self):
        self._case("cuda", True)


if __name__ == "__main__":
    unittest.main()
