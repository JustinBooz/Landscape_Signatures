import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp

from .bodily_constant_baseline import solve_constant
from .bodily_constant_statistics import stream_npy_columns, sum_mass_npz


class ConstantStatisticsTests(unittest.TestCase):
    def test_single_payload_pass_checks_full_and_payload_hashes(self):
        values = np.array([[1., 0., 3.], [2., -4., 5.], [1e-15, 2., 7.]],
                          dtype=np.float64)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'block.npy'
            np.save(path, values, allow_pickle=False)
            sums, full_sha, payload_sha, read_bytes = stream_npy_columns(
                path, values.shape, row_tile=1, guard=lambda: None)
            np.testing.assert_array_equal(sums, values.sum(axis=0, dtype=np.longdouble))
            self.assertEqual(full_sha, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(payload_sha, hashlib.sha256(values.tobytes()).hexdigest())
            self.assertEqual(read_bytes, path.stat().st_size)
            with self.assertRaises(ValueError):
                stream_npy_columns(path, (3, 4), guard=lambda: None)

    def test_consistent_mass_uses_all_entries(self):
        mass = sp.csr_matrix([[2., .5], [.5, 3.]])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'M.npz'
            sp.save_npz(path, mass)
            total, digest = sum_mass_npz(path, guard=lambda: None)
            self.assertEqual(total, np.longdouble(6.))
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_quadrature_moments_reproduce_original_constant_objective(self):
        # Two cells and two disjoint fitting intervals. The cell targets vary
        # along each interval; integrating their linear statistics is essential.
        B = np.array([[[.4], [-1.2]], [[1.5], [.7]]])
        nodes, weights = np.polynomial.legendre.leggauss(7)
        t = (nodes + 1.) / 2.
        weights = weights / 2.
        rows, targets, cell_mass = [], [], np.zeros(2)
        hsum, qsum = np.zeros(2), np.zeros(1)
        for interval_weight, offset in ((.35, 0.), (.65, 1.)):
            for c in range(2):
                probability = (.3 + .2 * offset) if c == 0 else (.7 - .2 * offset)
                for ti, wi in zip(t, weights):
                    y = np.array([1. + offset + ti * ti, -.4 + .3 * ti + offset])
                    weight = interval_weight * probability * wi
                    design = np.c_[np.eye(2), B[c]]
                    rows.append(np.sqrt(weight) * design)
                    targets.append(np.sqrt(weight) * y)
                    cell_mass[c] += weight
                    hsum += weight * y
                    qsum += weight * B[c].T @ y
        X = np.vstack(rows)
        y = np.concatenate(targets)
        lam, kappa, mass_total = .6, .5, 3.25
        penalty = lam * kappa**4 * mass_total
        exact = np.linalg.lstsq(np.r_[X, np.sqrt(penalty)*np.eye(3)],
                                np.r_[y, np.zeros(3)], rcond=None)[0]
        h, q, report = solve_constant(B, cell_mass, hsum, qsum,
                                      mass_total=mass_total, lam=lam, kappa=kappa)
        np.testing.assert_allclose(np.r_[h, q], exact, rtol=1e-13, atol=1e-13)
        self.assertLess(report['relative_normal_residual'], 1e-12)


if __name__ == '__main__':
    unittest.main()
