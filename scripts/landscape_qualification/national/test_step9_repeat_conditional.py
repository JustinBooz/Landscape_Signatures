"""Independent small feature-map checks for full implicit K2 residual algebra."""
import unittest

import numpy as np

from step9_repeat_conditional import (coefficients, fit_model, k2, mean_errors,
                                      prediction_errors, residual_cross)


def explicit_k2_feature(moment):
    # |<u,v>|^2 is the inner product of vec(u outer conjugate(u)) features.
    return np.concatenate([
        np.outer(moment[:, :, m].ravel(), np.conjugate(moment[:, :, m].ravel())).ravel()
        for m in (1, 2)])


class ResidualIdentityTest(unittest.TestCase):
    def test_full_target_residual_and_error(self):
        rng = np.random.default_rng(37)
        moments = (rng.normal(size=(8, 2, 3, 3)) +
                   1j * rng.normal(size=(8, 2, 3, 3)))
        controls = moments[:, :, :, 0].reshape(8, -1)
        keys = [f'capture:{i:02d}' for i in range(8)]
        train = np.arange(6)
        model = fit_model(moments, controls, keys, train, 1.0)
        feature = np.array([explicit_k2_feature(m) for m in moments])
        np.testing.assert_allclose(
            [[k2(a, b) for b in moments] for a in moments],
            (feature @ feature.conj().T).real, rtol=1e-12, atol=1e-10)
        beta = coefficients(model, controls)
        predicted = beta @ feature[model['landmarks']]
        residual = feature - predicted
        for i, j in ((0, 1), (6, 7), (2, 6)):
            self.assertAlmostEqual(residual_cross(model, moments, controls, i, j, beta),
                                   float(np.vdot(residual[i], residual[j]).real), places=8)
        np.testing.assert_allclose(prediction_errors(model, moments, controls, np.array([6, 7])),
                                   np.sum(abs(residual[6:])**2, axis=1), rtol=1e-12, atol=1e-8)
        mean_feature = feature[train].mean(axis=0)
        np.testing.assert_allclose(mean_errors(moments, train, np.array([6, 7])),
                                   np.sum(abs(feature[6:] - mean_feature)**2, axis=1),
                                   rtol=1e-12, atol=1e-8)
        self.assertGreater(float(np.min(np.sum(abs(residual[6:])**2, axis=1))), 1e-8)


if __name__ == '__main__':
    unittest.main()
