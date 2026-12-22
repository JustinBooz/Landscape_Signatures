#!/usr/bin/env python3
"""Known-answer checks for temporal location diversity, entirely CPU/std-library."""
import unittest

from study_pair_alternatives_20261011 import ranked_pair_alternatives


class PairAlternativesTest(unittest.TestCase):
    def test_places_and_image_variants_are_separate(self):
        pairs = [dict(place=p, xy=xy) for p, xy in (
            ("current", (0, 0)), ("current", (0, 0)), ("current", (0, 0)),
            ("near_current", (999, 0)), ("east", (1000, 0)), ("east", (1000, 0)),
            ("near_east", (1500, 0)), ("far_east", (2000, 0)), ("north", (0, 1000)),
            ("infeasible", (-1000, 0)), ("unknown_score", (-2000, 0)),
            ("positive_infinity", (-3000, 0)), ("bad_coordinate", (float("nan"), 0)),
        )]
        scores = [100, 99, 98, 97, 96, 95, 94, 93, 92, -float("inf"), float("nan"), float("inf"), 200]
        places, variants = ranked_pair_alternatives(scores, pairs, 0, 1000, 6)
        self.assertEqual(places, [4, 7, 8])
        self.assertEqual(variants, [1, 2])

    def test_limit_and_stable_ties(self):
        pairs = [dict(place=p, xy=xy) for p, xy in (
            (0, (0, 0)), (0, (0, 0)), (0, (0, 0)), (1, (1000, 0)), (2, (0, 1000))) ]
        self.assertEqual(ranked_pair_alternatives([1] * 5, pairs, 0, 1000, 1), ([3], [1]))
        self.assertEqual(ranked_pair_alternatives([1] * 5, pairs, 0, 1000, 0), ([], []))

    def test_same_place_excluded_even_at_zero_separation(self):
        pairs = [dict(place=0, xy=(0, 0)), dict(place=0, xy=(0, 0)), dict(place=1, xy=(1, 0)), dict(place=1, xy=(1, 0))]
        self.assertEqual(ranked_pair_alternatives([4, 3, 2, 1], pairs, 0, 0, 6), ([2], [1]))

    def test_invalid_inputs_fail(self):
        pairs = [dict(place=0, xy=(0, 0))]
        for scores, index, separation, limit in (([], 0, 1000, 6), ([1], 1, 1000, 6), ([1], 0, -1, 6), ([1], 0, float("nan"), 6), ([1], 0, 1000, -1)):
            with self.assertRaises(ValueError):
                ranked_pair_alternatives(scores, pairs, index, separation, limit)


if __name__ == "__main__":
    unittest.main()
