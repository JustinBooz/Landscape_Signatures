#!/usr/bin/env python3
"""Bounded independent known answers for the resolution delivery checker."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import adjusted_rand_score

import verify_multilevel_region_resolution_20261009 as S


class ResolutionTests(unittest.TestCase):
    def test_all_axis_group_sums_and_balanced_corruption(self):
        rng = np.random.default_rng(75)
        fine = dict(cell_ids=np.array([0, 1, 6, 7, 1, 2, 3, 3, 8, 9, 35]),
                    source_codes=np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1]),
                    block_ids=np.array([7, 7, 7, 7, 7, 8, 8, 9, 8, 8, 9]))
        values = rng.normal(size=(len(fine['cell_ids']), 2112))
        _, order, starts, keys = S.ordered_coarse_groups(fine, dict(H=6, W=6))
        expected = {}
        for i, cell in enumerate(fine['cell_ids']):
            y, x = divmod(int(cell), 6)
            key = (3 * (y // 2) + x // 2, int(fine['source_codes'][i]), int(fine['block_ids'][i]))
            expected[key] = expected.get(key, np.zeros(2112)) + values[i]
        np.testing.assert_array_equal(keys, sorted(expected))
        coarse = np.stack([expected[key] for key in sorted(expected)])
        self.assertLess(S.exhaustive_sums(values, coarse, order, starts, axis_chunk=47), 1e-12)
        self.assertEqual(len(keys[(keys[:, 0] == 1) & (keys[:, 1] == 0)]), 2)
        corrupt = coarse.copy()
        corrupt[0, -1] += .25
        corrupt[-1, -1] -= .25
        np.testing.assert_allclose(corrupt.sum(0), coarse.sum(0), atol=1e-14)
        with self.assertRaises(AssertionError):
            S.exhaustive_sums(values, corrupt, order, starts, axis_chunk=47)

    def test_literal_gaussian_mass_at_borders(self):
        count = np.arange(20).reshape(4, 5).astype(float)
        for sigma in [1., 2.]:
            mass, support, factor = S.gaussian_mass(count, sigma)
            radius = int(4 * sigma + .5)
            normalizer = sum(np.exp(-.5 * (q / sigma) ** 2) for q in range(-radius, radius + 1)) ** 2
            expected = np.zeros_like(count)
            for y in range(4):
                for x in range(5):
                    for yy in range(4):
                        for xx in range(5):
                            dy, dx = yy - y, xx - x
                            if abs(dy) <= radius and abs(dx) <= radius:
                                expected[y, x] += count[yy, xx] * np.exp(-(dx * dx + dy * dy) / (2 * sigma ** 2)) / normalizer
            np.testing.assert_allclose(mass, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(support, expected * 2 * np.pi * sigma ** 2, rtol=1e-12)
            self.assertAlmostEqual(factor, 2 * np.pi * sigma ** 2 / normalizer, places=14)

    def test_ari_and_maximum_overlap(self):
        rng = np.random.default_rng(99)
        cases = [(np.zeros(5, int), np.zeros(5, int), 1),
                 (np.arange(5), np.arange(5)[::-1], 5)]
        cases += [(rng.integers(0, 7, 317), rng.integers(0, 7, 317), 7) for _ in range(5)]
        for a, b, k in cases:
            ari, forward, backward = S.overlap_metrics(a, b, k)
            self.assertAlmostEqual(ari, adjusted_rand_score(a, b), places=12)
            matched_f = sum(max(sum((a == i) & (b == j)) for j in range(k)) for i in range(k))
            matched_c = sum(max(sum((a == i) & (b == j)) for i in range(k)) for j in range(k))
            self.assertEqual(int((~forward).sum()), matched_f)
            self.assertEqual(int((~backward).sum()), matched_c)

    def test_support_areas_and_packed_labels(self):
        gf = dict(H=4, W=4, cell_m=500., x0=1000., y0=2000.)
        gc = dict(H=2, W=2)
        fine = dict(cells=np.array([0, 1, 2, 3, 4, 5, 8, 9, 12]), K=np.array([2]),
                    labels=np.array([[0, 0, 1, 1, 0, 1, 0, 1, 1]]))
        coarse = dict(cells=np.array([0, 3]), K=np.array([2]), labels=np.array([[0, 1]]))
        common = np.array([0, 1, 4, 5])
        a, b = np.array([0, 0, 0, 1]), np.zeros(4, int)
        ari, forward, backward = S.overlap_metrics(a, b, 2)
        report = dict(map_geometry=gf, support=dict(fine_cells=9, coarse_cells=2, common_area_km2=1.,
                      fine_only_area_km2=1.25, coarse_only_area_km2=1.,
                      common_fraction_of_fine_support=4 / 9, common_fraction_of_coarse_support=.5),
                      cuts=[dict(K=2, common_fine_cells=4, adjusted_rand=ari,
                                 disagreement_fine_to_best_coarse=float(forward.mean()),
                                 disagreement_coarse_to_best_fine=float(backward.mean()))])
        with tempfile.TemporaryDirectory(prefix='resolution-metric-test-') as temporary:
            path = Path(temporary) / 'comparison.npz'
            arrays = dict(cells=common, corresponding_coarse_cells=np.zeros(4, int), K=np.array([2]),
                          labels_500m=a[None], labels_1km_comparison_only=b[None],
                          disagreement_fine_to_coarse=forward[None], disagreement_coarse_to_fine=backward[None])
            np.savez(path, **arrays)
            with patch.object(S, 'CUTS', (2,)):
                _, area = S.check_comparison_arrays(fine, coarse, gf, gc, report, path)
                self.assertEqual(area['fine_only_area_km2'], 1.25)
                arrays['labels_1km_comparison_only'][0, 0] = 1
                np.savez(path, **arrays)
                with self.assertRaises(AssertionError):
                    S.check_comparison_arrays(fine, coarse, gf, gc, report, path)

    def test_immutable_resume_and_model_guard(self):
        with tempfile.TemporaryDirectory(prefix='resolution-resume-test-') as temporary:
            root = Path(temporary)
            data, path = root / 'data', root / 'receipt.json'
            data.write_bytes(b'unchanged')
            receipt = dict(schema=S.SCHEMA, complete=True, model=S.MODEL,
                           resume_fingerprint=S.V.fingerprint([data]))
            S.V.savej(path, receipt)
            digest = S.V.sha(path)
            self.assertEqual(S.reuse(path, [data]), receipt)
            self.assertEqual(S.V.sha(path), digest)
            data.write_bytes(b'changed')
            self.assertIsNone(S.reuse(path, [data]))
            receipt.update(model='wrong-model', resume_fingerprint=S.V.fingerprint([data]))
            S.V.savej(path, receipt)
            self.assertIsNone(S.reuse(path, [data]))


if __name__ == '__main__':
    unittest.main()
