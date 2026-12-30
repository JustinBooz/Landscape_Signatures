"""Focused deterministic tests for the metadata comparison and small-K scorer."""

from __future__ import annotations

import unittest
import numpy as np

from biel_pedestrian_comparison import (energy_parts, matched_control_draws,
                                        month_index, physical_spread,
                                        select_network, total_variation_uniform)


class ComparisonTest(unittest.TestCase):
    def test_nested_ball_selection_and_full_pool_tv(self):
        pool = [{"parent_key": f"p{i}", "site_id": f"s{i}"} for i in range(9)]
        a = select_network(pool[:6], target="target", k=4)
        b = select_network(pool, target="target", k=4)
        self.assertEqual(a, select_network(pool[:6], target="target", k=4))
        self.assertEqual(len(b), 4)
        self.assertEqual(total_variation_uniform({"a", "b"}, {"a", "b", "c", "d"}), 0.5)
        self.assertEqual(total_variation_uniform({"a"}, {"a"}), 0.0)

    def test_control_draws_exact_campaign_caliper_injectivity(self):
        cases = [{"site_id": "n1", "campaign_key": "google:2022-12", "euclidean_m": 40.0},
                 {"site_id": "n2", "campaign_key": "google:2023-06", "euclidean_m": 80.0}]
        pool = cases + [
            {"site_id": "a", "campaign_key": "google:2022-12", "euclidean_m": 41.0},
            {"site_id": "b", "campaign_key": "google:2023-06", "euclidean_m": 82.0},
            {"site_id": "bad_campaign", "campaign_key": "google:2023-06", "euclidean_m": 40.0},
            {"site_id": "far", "campaign_key": "google:2022-12", "euclidean_m": 50.0}]
        draws, attempts, sizes = matched_control_draws(cases, pool, seed_key="t", scale=100, k=2)
        self.assertEqual(len(draws), 20)
        self.assertEqual(sizes, [2, 2])
        self.assertEqual(draws, matched_control_draws(cases, pool, seed_key="t", scale=100, k=2)[0])
        for draw in draws:
            self.assertEqual(len({c["site_id"] for c in draw}), 2)
            self.assertEqual([c["campaign_key"] for c in draw],
                             [c["campaign_key"] for c in cases])
        self.assertGreaterEqual(attempts, 20)

    def test_infeasible_injective_assignment_reports_failure(self):
        cases = [{"site_id": f"n{i}", "campaign_key": "c", "euclidean_m": 20.0} for i in range(2)]
        pool = [{"site_id": "only", "campaign_key": "c", "euclidean_m": 20.0}]
        draws, attempts, sizes = matched_control_draws(cases, pool, seed_key="t", scale=25,
                                                       k=2, attempts=7)
        self.assertEqual(draws, [])
        self.assertEqual(attempts, 0)
        self.assertEqual(sizes, [1, 1])

    def test_energy_terms_and_physical_dispersion(self):
        result = energy_parts(np.array([0.0]), np.array([[1.0], [3.0]]))
        self.assertAlmostEqual(result["target_distance"], 2.0)
        self.assertAlmostEqual(result["internal_spread"], 1.0)
        self.assertAlmostEqual(result["energy_score"], 1.5)
        self.assertAlmostEqual(physical_spread(np.array([[0.0, 0.0], [3.0, 4.0]])), 5.0)
        with self.assertRaises(ValueError):
            energy_parts(np.array([0.0]), np.array([[np.nan]]))

    def test_month_proxy(self):
        self.assertEqual(month_index("google:2024-08") - month_index("google:2024-07"), 1)
        self.assertEqual(month_index("apple:2021-09-03"), 2021 * 12 + 9)
        self.assertIsNone(month_index("invalid"))


if __name__ == "__main__":
    unittest.main()
