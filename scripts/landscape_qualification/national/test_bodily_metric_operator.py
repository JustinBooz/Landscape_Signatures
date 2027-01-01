"""Tiny independent P1 and alpha-2 dense oracle."""

import unittest

import numpy as np

from scripts.landscape_qualification.national.bodily_metric_operator import Alpha2Action, assemble_p1


class BodilyMetricOperatorTest(unittest.TestCase):
    def test_parallel_selfloop_isolate_and_alpha2(self):
        u = np.array([0, 0, 1, 2], np.int32)
        v = np.array([1, 1, 2, 2], np.int32)
        length = np.array([2., 3., 4., 5.])
        M, S = assemble_p1(u, v, length, 4)
        md = np.zeros((4, 4))
        sd = np.zeros((4, 4))
        for a, b, ell in zip(u, v, length):
            for i, j, mm, ss in ((a, a, ell/3, 1/ell), (a, b, ell/6, -1/ell),
                                 (b, a, ell/6, -1/ell), (b, b, ell/3, 1/ell)):
                md[i, j] += mm
                sd[i, j] += ss
        np.testing.assert_allclose(M.toarray(), md, atol=1e-15)
        np.testing.assert_allclose(S.toarray(), sd, atol=1e-15)
        self.assertAlmostEqual(md[2, 2], 5 + 4/3)
        self.assertEqual(md[3, 3], 0)
        kappa = 0.2
        op = Alpha2Action(M, S, kappa)
        x = np.array([0.7, -1.1, 0.4, 2.0])
        a = kappa*kappa*md+sd
        expected = a[:, :3] @ np.linalg.solve(md[:3, :3], a[:3, :] @ x)
        np.testing.assert_allclose(op(x), expected, rtol=1e-10, atol=1e-10)
        self.assertTrue(op.last_mass_solve['converged'])
        np.testing.assert_allclose(op(np.ones(4)), kappa**4 * md @ np.ones(4), rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(op.stiffness(np.ones(4)), np.zeros(4))
        y = np.array([-0.3, 0.9, 1.2, -0.7])
        q_dense = a[:, :3] @ np.linalg.solve(md[:3, :3], a[:3, :])
        qx, qy = op(x), op(y)
        np.testing.assert_allclose(qx, q_dense @ x, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(qy, q_dense @ y, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(op(1.7*x - 0.4*y), 1.7*qx - 0.4*qy,
                                   rtol=1e-10, atol=1e-10)
        self.assertAlmostEqual(float(x @ qy), float(y @ qx), places=10)
        self.assertGreater(float(x @ qx), 0.0)


if __name__ == '__main__':
    unittest.main()
