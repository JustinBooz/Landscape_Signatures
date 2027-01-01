"""Dense independent Q64, two-component and mixed-preconditioner checks."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from scripts.landscape_qualification.national.bodily_metric_operator import Alpha2Action, assemble_p1
from scripts.landscape_qualification.national.bodily_mixed_direct import DirectStructuredMixed
from scripts.landscape_qualification.national.bodily_q_action import AttachmentChunk, QObservationOperator
from scripts.landscape_qualification.national.bodily_structured_q import (
    MixedUpperLeftPreconditioner, StructuredQAction)


class StructuredQTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(194)
        M, S = assemble_p1(np.array([0, 2]), np.array([1, 3]),
                           np.array([0.7, 1.3]), 4)
        R = sp.eye(4, format='csr') * 0.8
        self.kappa, self.lam = 0.13, 1.7
        self.mixed = DirectStructuredMixed(M, S, R,
            lambda d: S @ d,
            kappa=self.kappa, lam=2.2)
        # The bound metric shares the matrices stored inside the factor.
        self.metric = Alpha2Action(self.mixed.M, self.mixed.S, self.kappa)
        self.mixed.stiffness = self.metric.stiffness
        self.B = rng.normal(size=(64, 7, 64)) / 3
        cells = np.zeros((2, 64)); cells[0, 0] = 1.; cells[1, 1] = 1.
        self.chunk = AttachmentChunk(np.array([0, 1, 2]),
            np.array([0, 2]), np.array([1, 3]),
            np.full((2, 2), 0.5),
            np.tile(np.array([1/3, 1/6, 1/3]), (2, 1)), cells,
            np.array([1., 1.]))
        self.observation = QObservationOperator(self.B, 4, 2., capture_tile=2,
                                                 candidate_tile=1)
        self.rng = rng
        self.T = np.array([[1., 0., 0., 0.], [1., 1., 0., 0.],
                           [0., 0., 1., 0.], [0., 0., 1., 1.]])
        self.dense = self._dense_normal()

    def _dense_normal(self):
        O = np.zeros((256, 256))
        G = np.array([[1/3, 1/6], [1/6, 1/3]])
        for edge, cell in enumerate((0, 1)):
            C = self.B[cell].T @ self.B[cell]
            for a in range(2):
                for b in range(2):
                    i, j = 2*edge+a, 2*edge+b
                    O[i*64:(i+1)*64, j*64:(j+1)*64] += 0.5 * G[a,b] * C
        M = self.metric.M.toarray()
        S = self.metric.S.toarray()
        np.fill_diagonal(S, 0.)
        np.fill_diagonal(S, -S.sum(axis=1))
        spatial = self.kappa**4 * M + 2*self.kappa**2*S + S @ np.linalg.solve(M,S)
        return O + self.lam * np.kron(spatial, np.eye(64))

    def test_exact_action_symmetry_and_physical_residual(self):
        with tempfile.TemporaryDirectory() as d:
            physical = np.memmap(Path(d)/'physical.dat', mode='w+',
                                  dtype='float64', shape=(4,64))
            adapter = StructuredQAction(self.observation, lambda: [self.chunk],
                self.metric, self.mixed, physical, lambda_q=self.lam,
                mass_rtol=1e-13, mass_maxiter=100, tile_rows=2)
            u = self.rng.normal(size=(4,64))
            v = self.rng.normal(size=(4,64))
            au = np.empty_like(u); av = np.empty_like(v)
            adapter.action(u, au); adapter.action(v, av)
            Tq = np.kron(self.T, np.eye(64))
            expected = (Tq.T @ self.dense @ Tq @ u.ravel()).reshape(4,64)
            np.testing.assert_allclose(au, expected, rtol=2e-10, atol=2e-10)
            self.assertAlmostEqual(float(np.sum(u*av)), float(np.sum(v*au)), delta=1e-8)
            self.assertGreater(float(np.sum(u*au)), 0.)
            self.assertGreater(abs(self.dense[0,1]), 1e-5)
            self.assertEqual(adapter.mixed.coords.count, 2)
            self.assertTrue(all(m['converged'] for m in adapter.last_mass_diagnostics))
            physical_rhs = (self.dense @ Tq @ u.ravel()).reshape(4,64)
            physical_rhs = physical_rhs + 1e-6 * v
            residual = np.empty_like(u)
            measured = adapter.physical_residual(u, physical_rhs, residual)
            reference = np.linalg.norm(1e-6*v) / np.linalg.norm(physical_rhs)
            self.assertAlmostEqual(measured, reference, delta=1e-10)

    def test_fixed_mixed_preconditioner_is_symmetric_positive(self):
        pre = MixedUpperLeftPreconditioner(self.mixed)
        a = self.rng.normal(size=(4,64)); b = self.rng.normal(size=(4,64))
        pa = np.empty_like(a); pb = np.empty_like(b)
        pre.apply(a, pa); pre.apply(b, pb)
        self.assertGreater(float(np.sum(a*pa)), 0.)
        self.assertAlmostEqual(float(np.sum(a*pb)), float(np.sum(b*pa)), delta=1e-8)
        reference = np.linalg.solve(self.mixed.K.toarray(),
            np.r_[a[:,0], np.zeros(4)])[:4]
        np.testing.assert_allclose(pa[:,0], reference, rtol=1e-10, atol=1e-10)


if __name__ == '__main__': unittest.main()
