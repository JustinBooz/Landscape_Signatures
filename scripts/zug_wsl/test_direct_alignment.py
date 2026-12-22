"""Synthetic checks of the direct alignment summaries: weighted AP equals sklearn with unit weights; paired intervals are paired."""
import unittest

import numpy as np
from sklearn.metrics import average_precision_score

import direct_alignment as DA


def helper_ap(y, s, w):
    order = np.argsort(-s, kind="stable")
    return DA.weighted_ap(DA.tie_ends(s[order]), y[order], w[order])


class WeightedAP(unittest.TestCase):
    def test_unit_weights_match_sklearn(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            y = (rng.random(300) < .3).astype(float)
            s = rng.normal(size=300) + y
            self.assertAlmostEqual(helper_ap(y, s, np.ones(300)), average_precision_score(y, s), places=9)

    def test_tied_scores_match_sklearn_in_either_row_order(self):
        # the reviewer's reproduction: y=[1,0], scores tied, unit weights -> sklearn .5, not 1
        y, s, w = np.array([1., 0.]), np.array([.5, .5]), np.array([1., 1.])
        self.assertAlmostEqual(helper_ap(y, s, w), .5, places=12)
        self.assertAlmostEqual(helper_ap(y[::-1], s[::-1], w[::-1]), .5, places=12)
        self.assertAlmostEqual(average_precision_score(y, s), .5, places=12)
        # heavily tied scores (16 distinct values, as a 16-neighbour frequency) in random row orders
        rng = np.random.default_rng(3)
        y = (rng.random(400) < .3).astype(float)
        s = np.round(rng.random(400) * 16) / 16 + .2 * y
        s = np.round(s * 16) / 16
        w = rng.random(400) * 3
        expected = average_precision_score(y, s, sample_weight=w)
        for _ in range(5):
            perm = rng.permutation(400)
            self.assertAlmostEqual(helper_ap(y[perm], s[perm], w[perm]), expected, places=9)
        self.assertAlmostEqual(helper_ap(y, np.full(400, .3), w), average_precision_score(y, np.full(400, .3), sample_weight=w), places=9)

    def test_unequal_and_zero_weights_match_sklearn_sample_weight(self):
        rng = np.random.default_rng(1)
        for _ in range(10):
            y = (rng.random(200) < .4).astype(float)
            s = np.round(rng.normal(size=200) + y, 1)      # ties
            w = rng.integers(0, 4, 200).astype(float)      # includes zero weights
            if (w * y).sum() == 0:
                continue
            self.assertAlmostEqual(helper_ap(y, s, w), average_precision_score(y, s, sample_weight=w), places=9)
            rep = np.repeat(np.arange(200), w.astype(int))
            self.assertAlmostEqual(helper_ap(y, s, w), average_precision_score(y[rep], s[rep]), places=9)
        # a tie group made only of zero-weight rows contributes nothing
        y, s, w = np.array([1., 0., 1., 0.]), np.array([.9, .5, .5, .1]), np.array([1., 0., 0., 1.])
        self.assertAlmostEqual(helper_ap(y, s, w), average_precision_score(y, s, sample_weight=w), places=12)


class Paired(unittest.TestCase):
    def test_paired_difference_detects_a_better_method_and_marks_unsupported(self):
        rng = np.random.default_rng(2)
        n = 2000
        y = np.column_stack([(rng.random(n) < .3), np.zeros(n)]).astype(np.uint8)
        good = y[:, 0] * 2 + rng.normal(size=n)
        poor = y[:, 0] * .3 + rng.normal(size=n)
        preds = {"a": np.column_stack([good, np.full(n, np.nan)]), "b": np.column_stack([poor, np.full(n, np.nan)]), "c": np.column_stack([np.full(n, .3), np.full(n, .3)])}
        blocks = rng.integers(0, 50, n)
        points, pairs = DA.paired_bootstrap(preds, y, blocks, ["a", "b", "c"], [("a", "b"), ("a", "c")], n_boot=100)
        self.assertTrue(points.iloc[0].supported)
        self.assertFalse(points.iloc[1].supported)
        d = pairs[(pairs.class_index == 0) & (pairs.better == "a") & (pairs.than == "b")].iloc[0]
        self.assertGreater(d.ci_low, 0)
        self.assertGreater(d.difference, 0)
        self.assertEqual(d.blocks, 50)
        self.assertAlmostEqual(points.iloc[0].ap_pooled_a, average_precision_score(y[:, 0], good), places=9)


if __name__ == "__main__":
    unittest.main()


class FoldMean(unittest.TestCase):
    def test_foldmean_point_equals_mean_of_fold_ap_and_interval_is_paired(self):
        rng = np.random.default_rng(5)
        n = 3000
        y = np.column_stack([(rng.random(n) < .3)]).astype(np.uint8)
        good = y[:, 0] * 2 + rng.normal(size=n)
        tied = np.round(rng.random(n) * 16) / 16 + .3 * y[:, 0]      # 16-neighbour style ties
        preds = {"a": good[:, None], "b": tied[:, None], "c": np.full((n, 1), .3)}
        blocks = rng.integers(0, 60, n)
        folds = blocks % 5
        points, pairs = DA.paired_bootstrap_foldmean(preds, y, blocks, folds, ["a", "b", "c"], [("a", "b"), ("a", "c")], n_boot=60)
        expected = np.mean([average_precision_score(y[folds == f, 0], good[folds == f]) for f in range(5)])
        self.assertAlmostEqual(points.iloc[0].ap_foldmean_a, expected, places=9)
        self.assertEqual(points.iloc[0].supported_folds, 5)
        d = pairs[(pairs.better == "a") & (pairs.than == "b")].iloc[0]
        self.assertGreater(d.ci_low, 0)
        self.assertAlmostEqual(d.difference, points.iloc[0].ap_foldmean_a - points.iloc[0].ap_foldmean_b, places=9)
