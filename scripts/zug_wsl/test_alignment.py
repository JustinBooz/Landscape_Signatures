"""Known-answer checks for overlap, fold leakage and native-space readout."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).parent))
from alignment import bit_targets, centroid_scores, spatial_folds, training_mask, fold_predict, dictionary_exposure


class AlignmentTests(unittest.TestCase):
    def test_dictionary_exposure_joins_original_rows_not_hashed_uid(self):
        frames = pd.DataFrame(dict(uid=[f"key{i}::img1" for i in range(20)],
            stem=["shard"]*20, row=np.arange(20), block5km=np.arange(20)))
        views = pd.DataFrame(dict(embedding_file=["/data/shard.pt", "/data/shard.pt"],
            row_index_in_file=[0, 99], sample_key=["key0", "not_in_panel"],
            image_type=["img1", "img1"], image_uid=["a"*40, "b"*40]))
        with patch("alignment.pq.read_table", return_value=pa.Table.from_pandas(frames)), patch("alignment.sha", return_value="fixture"):
            role, _ = dictionary_exposure(views)
            self.assertIn(role[0], ["dictionary_fit", "dictionary_stopping_eval"])
            self.assertEqual(role[1], "not_in_dictionary_fit_panel")
            views.loc[0, "sample_key"] = "wrong_same_row"
            with self.assertRaises(ValueError):
                dictionary_exposure(views)

    def test_overlap_and_unknown(self):
        y, known = bit_targets([0, 1, 3, 4, 5], 3)
        np.testing.assert_array_equal(y, [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1]])
        np.testing.assert_array_equal(known, [False, True, True, True, True])
        with self.assertRaises(ValueError):
            bit_targets([8], 3)

    def test_centroid_equals_full_euclidean_contrast(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(31, 13))
        y = rng.integers(0, 2, (31, 3))
        query = rng.normal(size=(9, 13))
        scores, valid = centroid_scores(x, y, query)
        self.assertTrue(valid.all())
        for j in range(3):
            positive = x[y[:, j] == 1].mean(0)
            negative = x[y[:, j] == 0].mean(0)
            expected = .5*((query-negative)**2).sum(1)-.5*((query-positive)**2).sum(1)
            np.testing.assert_allclose(scores[:, j], expected, atol=1e-13)

    def test_single_class_is_unsupported(self):
        scores, valid = centroid_scores(np.ones((5, 2)), np.ones((5, 1)), np.ones((2, 2)))
        self.assertFalse(valid.any())
        self.assertTrue(np.isnan(scores).all())

    def test_capture_groups_and_buffer(self):
        test = np.array([True, False, False, False, False])
        groups = np.array([7, 7, 8, 9, -1])
        xy = np.array([[0, 0], [1000, 0], [100, 0], [300, 0], [400, 0]])
        np.testing.assert_array_equal(training_mask(test, groups, xy, 250), [False, False, False, True, True])

    def test_folds_are_coordinate_only_and_block_disjoint(self):
        xy = np.array([[1, 1], [2, 2], [1001, 1], [2001, 1], [3001, 1], [4001, 1]])
        a, b = spatial_folds(xy, 1000)
        self.assertEqual(a[0], a[1])
        for f in np.unique(a):
            self.assertEqual(len(np.intersect1d(b[a == f], b[a != f])), 0)
        np.testing.assert_array_equal(spatial_folds(xy[::-1], 1000)[0][::-1], a)

    def test_heldout_labels_cannot_change_predictions(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(20, 5))
        y = rng.integers(0, 2, (20, 3))
        xy = rng.normal(size=(20, 2))
        test = np.arange(20) >= 15
        source = np.array(["a", "b"]*10)
        first = fold_predict(x, y, xy, source, ~test, test)
        y[test] = 1-y[test]
        second = fold_predict(x, y, xy, source, ~test, test)
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])


if __name__ == "__main__":
    unittest.main()
