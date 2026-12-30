"""Known-answer tests for the CPU-only Step 9 spherical geometry prototype."""

import unittest

import numpy as np

from panorama_geometry import (
    bispectrum,
    cross_spectrum,
    erp_cell_weights,
    spherical_moments,
)


def equal_area_grid(rows=8, columns=32):
    lon_edges = np.linspace(-np.pi, np.pi, columns + 1)
    lat_edges = np.arcsin(np.linspace(-1, 1, rows + 1))
    weights = erp_cell_weights(lon_edges, lat_edges)
    phi, theta = np.meshgrid(
        (lon_edges[1:] + lon_edges[:-1]) / 2,
        np.arcsin((np.sin(lat_edges[1:]) + np.sin(lat_edges[:-1])) / 2),
    )
    return phi.ravel(), theta.ravel(), weights.ravel()


class PanoramaGeometryTests(unittest.TestCase):
    def test_exact_erp_area_and_constant_field(self):
        phi, theta, weight = equal_area_grid(13, 41)
        self.assertAlmostEqual(weight.sum(), 4 * np.pi, places=12)
        found = spherical_moments(phi, theta, weight,
                                  np.full((len(phi), 1), 3.25),
                                  max_elevation_order=2, max_azimuth_order=3)
        np.testing.assert_allclose(found.content, [3.25], atol=1e-12, rtol=0)
        self.assertAlmostEqual(found.observed_area, 4 * np.pi, places=12)
        self.assertAlmostEqual(found.coverage, 1, places=12)

    def test_yaw_equivariance_and_invariant_complex_products(self):
        phi, theta, weight = equal_area_grid()
        field = np.column_stack([
            2 + 0.3 * np.cos(phi) + 0.2 * np.sin(2 * phi + theta),
            1 + 0.4 * np.sin(phi - theta) + 0.15 * np.cos(3 * phi),
        ])
        ref = spherical_moments(phi, theta, weight, field,
                                max_elevation_order=2, max_azimuth_order=3)
        terms = ((0, 1, 1), (1, 2, 1))
        triple = ((0, 0, 1), (1, 1, 1), (0, 2, 2))
        for delta in (0.37, -2.8, 4.9):
            turned = spherical_moments(phi + delta, theta, weight, field,
                                       max_elevation_order=2, max_azimuth_order=3)
            for m in range(4):
                np.testing.assert_allclose(turned.values[:, :, m],
                    ref.values[:, :, m] * np.exp(-1j * m * delta),
                    atol=1e-10, rtol=0)
            np.testing.assert_allclose(turned.content, ref.content, atol=1e-10, rtol=0)
            np.testing.assert_allclose(cross_spectrum(turned, *terms),
                                       cross_spectrum(ref, *terms), atol=1e-10, rtol=0)
            np.testing.assert_allclose(bispectrum(turned, *triple),
                                       bispectrum(ref, *triple), atol=1e-10, rtol=0)

    def test_seam_periodicity_and_row_permutation(self):
        phi, theta, weight = equal_area_grid(5, 17)
        field = np.column_stack([1 + np.sin(phi) * np.cos(theta), np.cos(2 * phi)])
        ref = spherical_moments(phi, theta, weight, field,
                                max_elevation_order=2, max_azimuth_order=3)
        seam = spherical_moments(phi + 2 * np.pi, theta, weight, field,
                                 max_elevation_order=2, max_azimuth_order=3)
        rng = np.random.default_rng(32)
        order = rng.permutation(len(phi))
        permuted = spherical_moments(phi[order], theta[order], weight[order],
                                     field[order], max_elevation_order=2,
                                     max_azimuth_order=3)
        np.testing.assert_allclose(seam.values, ref.values, atol=1e-12, rtol=0)
        np.testing.assert_allclose(permuted.values, ref.values, atol=1e-12, rtol=0)

    def test_exact_pole_longitude_is_irrelevant(self):
        phi = np.array([0.0, 1.1, -2.4, 0.3])
        theta = np.array([np.pi / 2, np.pi / 2, -np.pi / 2, 0.0])
        weight = np.full(4, np.pi)
        field = np.array([[2.0], [3.0], [4.0], [5.0]])
        ref = spherical_moments(phi, theta, weight, field,
                                max_elevation_order=3, max_azimuth_order=3)
        phi_changed = phi.copy()
        phi_changed[:3] = [-2.9, 2.2, 0.8]
        changed = spherical_moments(phi_changed, theta, weight, field,
                                    max_elevation_order=3, max_azimuth_order=3)
        np.testing.assert_array_equal(changed.values, ref.values)

    def test_equal_content_distinct_horizontal_and_vertical_arrangement(self):
        phi, theta, weight = equal_area_grid()
        flat = np.ones((len(phi), 1))
        horizontal = (1 + 0.4 * np.cos(2 * phi))[:, None]
        vertical = (1 + 0.4 * np.sin(theta))[:, None]
        opts = dict(max_elevation_order=1, max_azimuth_order=2)
        a = spherical_moments(phi, theta, weight, flat, **opts)
        b = spherical_moments(phi, theta, weight, horizontal, **opts)
        c = spherical_moments(phi, theta, weight, vertical, **opts)
        np.testing.assert_allclose(a.content, b.content, atol=1e-12, rtol=0)
        np.testing.assert_allclose(a.content, c.content, atol=1e-12, rtol=0)
        self.assertGreater(abs(b.get(0, 0, 2)), 0.1)
        self.assertLess(abs(a.get(0, 0, 2)), 1e-12)
        self.assertGreater(abs(c.get(0, 1, 0)), 0.1)
        self.assertLess(abs(a.get(0, 1, 0)), 1e-12)

    def test_fixed_semantic_histogram_rearrangement_at_each_elevation(self):
        phi, theta, weight = equal_area_grid(4, 8)
        alternating = np.tile(np.array([0, 1, 0, 1, 0, 1, 0, 1]), 4)[:, None]
        contiguous = np.tile(np.array([0, 0, 0, 0, 1, 1, 1, 1]), 4)[:, None]
        for row in range(4):
            np.testing.assert_array_equal(
                np.sort(alternating[row * 8:(row + 1) * 8, 0]),
                np.sort(contiguous[row * 8:(row + 1) * 8, 0]))
        opts = dict(max_elevation_order=1, max_azimuth_order=4)
        a = spherical_moments(phi, theta, weight, alternating, **opts)
        b = spherical_moments(phi, theta, weight, contiguous, **opts)
        np.testing.assert_allclose(a.content, b.content, atol=1e-12, rtol=0)
        self.assertGreater(abs(a.get(0, 0, 4)), 0.05)
        self.assertGreater(abs(b.get(0, 0, 1)), 0.05)
        self.assertLess(abs(a.get(0, 0, 1)), 1e-12)
        self.assertLess(abs(b.get(0, 0, 4)), 1e-12)

    def test_bispectrum_resolves_power_only_phase_ambiguity(self):
        phi, theta, weight = equal_area_grid(4, 64)
        def field(phase):
            return (2 + 0.3 * np.cos(phi) + 0.2 * np.cos(2 * phi + phase))[:, None]
        opts = dict(max_elevation_order=0, max_azimuth_order=2)
        a = spherical_moments(phi, theta, weight, field(0), **opts)
        b = spherical_moments(phi, theta, weight, field(np.pi / 2), **opts)
        np.testing.assert_allclose(abs(a.values) ** 2, abs(b.values) ** 2,
                                   atol=1e-12, rtol=0)
        term = ((0, 0, 1), (0, 0, 1), (0, 0, 2))
        self.assertGreater(abs(bispectrum(a, *term) - bispectrum(b, *term)), 1e-4)

    def test_unknown_mask_is_not_zero_content_and_coverage_is_retained(self):
        phi, theta, weight = equal_area_grid(2, 4)
        observed = np.ones(len(phi), dtype=bool)
        observed[0] = False
        field = np.full((len(phi), 1), 2.0)
        field[0, 0] = np.nan
        result = spherical_moments(phi, theta, weight, field, observed=observed,
                                   max_elevation_order=0, max_azimuth_order=0)
        np.testing.assert_allclose(result.content, [2], atol=1e-12, rtol=0)
        self.assertAlmostEqual(result.observed_area, 7 * np.pi / 2, places=12)
        self.assertAlmostEqual(result.declared_area, 4 * np.pi, places=12)
        self.assertAlmostEqual(result.coverage, 7 / 8, places=12)
        zero_filled = field.copy()
        zero_filled[0, 0] = 0
        wrong = spherical_moments(phi, theta, weight, zero_filled,
                                  max_elevation_order=0, max_azimuth_order=0)
        self.assertNotAlmostEqual(result.content[0], wrong.content[0])


if __name__ == "__main__":
    unittest.main()
