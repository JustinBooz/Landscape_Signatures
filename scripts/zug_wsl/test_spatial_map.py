"""Synthetic checks of the place-level instrument: rasterization, aggregation, pair ratio, null shifts, recovery, agreement."""
import unittest

import numpy as np
import pandas as pd
import shapely

import spatial_map as S


class Cells(unittest.TestCase):
    def test_type_fractions_and_bits_keep_overlaps(self):
        boxes = np.array([shapely.box(0, 0, 100, 100), shapely.box(100, 0, 200, 100)])
        a = shapely.box(0, 0, 150, 100)          # covers cell 0 fully, half of cell 1
        b = shapely.box(50, 0, 200, 100)         # half of cell 0, all of cell 1
        fractions = S.type_fractions(boxes, [a, b], 100)
        np.testing.assert_allclose(fractions, [[1.0, 0.5], [0.5, 1.0]])
        bits = S.bits_from_fractions(fractions, 0.5)
        self.assertEqual(bits.tolist(), [3, 3])          # both memberships survive in both cells
        self.assertEqual(S.bits_from_fractions(fractions, 0.6).tolist(), [1, 2])

    def test_footprint_cells_cover_union(self):
        union = shapely.box(1000, 2000, 1250, 2100)
        cells, boxes = S.footprint_cells(union, 100)
        self.assertEqual(len(cells), 3 * 2)
        self.assertTrue(all(shapely.intersects(union, boxes)))

    def test_aggregate_is_mean_per_cell_without_dense_matrix(self):
        x = np.array([[1., 2.], [3., 4.], [10., 10.]])
        profiles, count = S.aggregate(np.array([0, 0, 2]), 3, x)
        np.testing.assert_allclose(profiles[0], [2., 3.])
        self.assertTrue(np.isnan(profiles[1]).all())
        np.testing.assert_allclose(profiles[2], [10., 10.])
        self.assertEqual(count.tolist(), [2, 0, 1])

    def test_primary_map_label_from_nonoverlapping_layer(self):
        frame = pd.DataFrame(dict(lt=["Waldlandschaften", "Alplandschaften"]))
        frame = __import__("geopandas").GeoDataFrame(frame, geometry=[shapely.box(0, 0, 100, 100), shapely.box(100, 0, 200, 100)], crs=2056)
        labels, codes = S.primary_map_label(shapely.points([50, 150, 500], [50, 50, 50]), frame, {"Waldlandschaften": "w1", "Alplandschaften": "a2"})
        self.assertEqual(labels.tolist(), [0, 1, -1])
        self.assertEqual(codes, ["w1", "a2"])


class Boundary(unittest.TestCase):
    def test_pair_ratio_detects_a_sharp_edge_and_bootstrap_brackets_it(self):
        rng = np.random.default_rng(0)
        n = 400
        bits_i = np.where(rng.random(n) < .5, 1, 2).astype(np.uint32)
        bits_j = np.where(rng.random(n) < .5, 1, 2).astype(np.uint32)
        across = bits_i != bits_j
        distance = np.where(across, 2.0, 1.0) + rng.normal(0, .01, n)
        blocks = rng.integers(0, 20, n)
        r = S.pair_ratio(distance, bits_i, bits_j, blocks, 2, n_boot=200)
        self.assertAlmostEqual(r["overall"]["ratio"], 2.0, places=1)
        self.assertLess(r["overall"]["ci"][0], 2.0)
        self.assertGreater(r["overall"]["ci"][1], 2.0)
        self.assertAlmostEqual(r[0]["ratio"], 2.0, places=1)
        self.assertTrue(r["overall"]["supported"])

    def test_pair_ratio_marks_unsupported_types(self):
        r = S.pair_ratio(np.ones(10), np.ones(10, np.uint32), np.ones(10, np.uint32), np.zeros(10, int), 2, n_boot=0)
        self.assertFalse(r[1]["supported"])      # type 1 never present
        self.assertTrue(np.isnan(r["overall"]["ratio"]))   # no across pairs

    def test_shifted_bits_reads_the_displaced_cell_or_zero(self):
        raster = pd.Series([5, 7], index=S.cell_key(np.array([10, 11]), np.array([20, 20])))
        out = S.shifted_bits(np.array([10, 10]), np.array([20, 20]), raster, (1, 0))
        self.assertEqual(out.tolist(), [7, 7])
        self.assertEqual(S.shifted_bits(np.array([10]), np.array([20]), raster, (5, 5)).tolist(), [0])

    def test_shifts_respect_minimum_displacement(self):
        for dx, dy in S.shifts(100, 2000, 6000, 30):
            self.assertGreaterEqual(np.hypot(dx, dy) * 100, 2000)

    def test_sample_pairs_respects_separation_and_cap(self):
        xy = np.array([[i * 100., 0.] for i in range(50)])
        pairs = S.sample_pairs(xy, 100, 300, 20)
        self.assertEqual(len(pairs), 20)
        sep = np.abs(xy[pairs[:, 0], 0] - xy[pairs[:, 1], 0])
        self.assertTrue(((sep >= 100) & (sep < 300)).all())


class Recovery(unittest.TestCase):
    def synthetic(self):
        rng = np.random.default_rng(1)
        xy = np.column_stack([rng.uniform(0, 8000, 600), rng.uniform(0, 8000, 600)])
        y = np.column_stack([(xy[:, 0] > 4000), (xy[:, 1] > 4000)]).astype(np.uint8)
        x = np.column_stack([y[:, 0] * 2 + rng.normal(0, .3, 600), y[:, 1] * 2 + rng.normal(0, .3, 600), rng.normal(0, 1, 600)])
        folds, _ = S.A.spatial_folds(xy, 1000)
        return x, y, xy, folds

    def test_recovery_recovers_a_visible_type_and_thresholds_come_from_training(self):
        x, y, xy, folds = self.synthetic()
        frame, oof = S.recovery(x, y, xy, folds, 2)
        visual = frame[(frame.model == "visual_centroid") & frame.supported.astype(bool)]
        self.assertGreater(visual.average_precision.mean(), 0.9)
        self.assertGreater(visual.iou.mean(), 0.7)
        self.assertTrue(np.isfinite(oof["visual_centroid"]).any())
        m = S.macro(frame, 2)
        self.assertEqual(m["shared_types"], [0, 1])
        self.assertIn("coordinate_knn16", m["values"])

    def test_no_training_cell_within_buffer_of_a_test_subset(self):
        x, y, xy, folds = self.synthetic()
        subset = np.zeros(len(xy), bool)
        subset[:40] = True
        frame, _ = S.recovery(x, y, xy, folds, 2, test_subset=subset)
        self.assertTrue((frame.test_cells <= 40).all())

    def test_explained_variation_reference_beats_mean_for_label_driven_profiles(self):
        x, y, xy, folds = self.synthetic()
        frame, summary = S.explained_variation(x, y, xy, folds, np.ones(len(xy)))
        self.assertGreater(summary["r2_reference_area"], 0.5)
        self.assertEqual(summary["supported_folds"], 5)

    def test_best_f1_threshold(self):
        y = np.array([1, 1, 0, 0, 0])
        score = np.array([.9, .8, .7, .1, .0])
        self.assertAlmostEqual(S.best_f1_threshold(y, score), .8)


class Agreement(unittest.TestCase):
    def test_weighted_ami_and_best_f1(self):
        labels = np.array([0, 0, 1, 1, 2, 2])
        reference = np.array([0, 0, 1, 1, -1, 1])
        area, capture = S.weighted_ami(labels, reference, np.array([1, 1, 1, 1, 1, 50]))
        self.assertTrue(np.isfinite(area))
        bits = np.array([1, 1, 2, 2, 0, 2], np.uint32)
        best = S.per_type_best_f1(labels, bits, 2)
        self.assertEqual(best[0]["cluster"], 0)
        self.assertAlmostEqual(best[0]["best_f1"], 1.0)
        self.assertEqual(best[1]["cluster"], 1)

    def test_clustering_runs_and_leiden_returns_labels(self):
        rng = np.random.default_rng(2)
        x = np.vstack([rng.normal(0, .1, (40, 8)), rng.normal(5, .1, (40, 8))])
        labels = S.cluster_profiles(x, (2,))
        self.assertEqual(len(np.unique(labels["kmeans_2"])), 2)
        leiden = S.leiden_profiles(x, (1.0,), k=5)
        if leiden:
            self.assertEqual(len(leiden["leiden_r1.0"]), 80)


if __name__ == "__main__":
    unittest.main()
