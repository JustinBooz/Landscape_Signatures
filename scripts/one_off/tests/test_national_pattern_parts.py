"""Known-answer checks for fixed-axis cells and same-view conjunctions."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1]
ROOT = SCRIPTS.parents[1]
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT / "graph_pipeline"))
import national_pattern_parts as pattern


class PatternPartsTests(unittest.TestCase):
    def test_same_raw_axis_has_signed_additive_grids_in_distinct_captures(self):
        axis = 7
        cells_a = np.full((2, 64), np.nan)
        cells_a[:, :2] = [[.4, -.2], [-.3, .1]]
        cells_b = np.full((2, 64), np.nan)
        cells_b[:, :2] = [[-.6, .1], [.2, -.3]]
        results = []
        for capture_id, cells in ((10, cells_a), (20, cells_b)):
            batch = SimpleNamespace(capture=np.array([capture_id, capture_id]),
                rows=np.array([capture_id * 10, capture_id * 10 + 1]),
                bits=np.array([3, 3], np.uint64), n_cells=np.array([2, 2]))
            projected = np.nansum(cells, axis=1) + .3
            scores = np.zeros((2, pattern.N_AXES))
            scores[:, axis] = projected
            profile = scores.mean(axis=0)
            capture, error = pattern._axis_capture(capture_id, axis, profile, batch,
                scores, dict(cells=cells, score=projected, offset=.3))
            self.assertLess(error, 1e-12)
            self.assertLess(capture["projection_error"], capture["quantization_error_bound"])
            for view in capture["views"]:
                self.assertEqual(len(view["cell_values"]), 64)
                self.assertEqual(sum(value is not None for value in view["cell_values"]), 2)
                self.assertAlmostEqual(sum(value for value in view["cell_values"] if value is not None) + .3,
                    view["projection"])
            results.append(capture)
        # The selected direction remains raw axis 7 even when the two profiles
        # have different values; it is not redefined from their difference.
        self.assertAlmostEqual(results[0]["reconstructed_projection"], .3)
        self.assertAlmostEqual(results[1]["reconstructed_projection"], .0)
        self.assertEqual(results[0]["views"][0]["usable_bits_hex"], "0000000000000003")

    def test_cell_support_and_reconstruction_refuse_wrong_grid(self):
        axis = 0
        batch = SimpleNamespace(capture=np.array([1]), rows=np.array([10]),
            bits=np.array([1], np.uint64), n_cells=np.array([1]))
        scores = np.zeros((1, pattern.N_AXES)); scores[0, axis] = 1.
        profile = scores[0].copy()
        cells = np.full((1, 64), np.nan); cells[0, 0] = 1.
        bad = dict(cells=cells.copy(), score=np.array([1.]), offset=0.)
        bad["cells"][0, 1] = 0.
        with self.assertRaisesRegex(ValueError, "support mask"):
            pattern._axis_capture(1, axis, profile, batch, scores, bad)
        bad = dict(cells=cells, score=np.array([1.]), offset=.1)
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            pattern._axis_capture(1, axis, profile, batch, scores, bad)

    def test_capture_means_can_pass_across_views_without_same_view_pass(self):
        index = pd.DataFrame(dict(global_index=[40, 41], capture_id=[7, 7],
            usable_bits=np.array([1, 1], np.uint64), n_usable=[1, 1]))
        scores = np.zeros((2, pattern.N_AXES))
        scores[:, 0] = [2., 0.]
        scores[:, 1] = [0., 2.]
        diagnostics = dict(score_source="released_float16_per_view", views_read=2,
            score_shards_read=1, score_shard_indices=[0], sparse_bytes_read=0, gpu_used=False)
        conditions = [dict(axis=0, pole="high", threshold=1.),
                      dict(axis=1, pole="high", threshold=1.)]
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(pattern, "_provenance", return_value={"test": True}), \
                patch.object(pattern, "_view_index", return_value=index), \
                patch.object(pattern, "_archived_view_scores", return_value=(scores, diagnostics)):
            result = pattern.view_conditions(7, conditions, directory)
        self.assertEqual(result["schema"], "national-pattern-view-conditions-v1")
        self.assertFalse(result["any_view_all_conditions"])
        self.assertTrue(result["capture_mean_all_conditions"])
        self.assertEqual([v["condition_passes"] for v in result["views"]], [[True, False], [False, True]])
        self.assertEqual(result["views"][0]["scores"], [2., 0.])
        self.assertEqual([v["global_index"] for v in result["views"]], [40, 41])
        self.assertFalse(any(v["any_threshold_ambiguous"] for v in result["views"]))

    def test_threshold_rounding_ambiguity_is_per_view(self):
        batch = SimpleNamespace(rows=np.array([2]), bits=np.array([1], np.uint64), n_cells=np.array([1]))
        scores = np.zeros((1, pattern.N_AXES)); scores[0, 3] = 1.
        row = pattern._condition_rows(batch, scores, [dict(axis=3, pole="high", threshold=1.)])[0]
        self.assertEqual(row["scores"], [1.])
        self.assertEqual(row["condition_passes"], [True])
        self.assertTrue(row["score_details"][0]["threshold_ambiguous"])
        self.assertGreater(row["score_details"][0]["float16_rounding_bound"], 0)

    def test_fresh_axis_must_agree_with_published_view_score(self):
        batch = SimpleNamespace(rows=np.array([12]), capture=np.array([5]),
            bits=np.array([1], np.uint64), n_cells=np.array([1]))
        capture = dict(capture_id=5, views=[dict(global_index=12)])
        fresh = np.zeros((1, pattern.N_AXES)); fresh[0, 2] = 1.0001
        archived = np.zeros_like(fresh); archived[0, 2] = 1.
        diagnostic = dict(score_source="released_float16_per_view", score_shards_read=1,
            score_shard_indices=[21])
        with patch.object(pattern, "_archived_view_scores", return_value=(archived, diagnostic)):
            check = pattern._published_axis_check(capture, 2, batch, fresh)
            self.assertEqual(check["score_shard_indices"], [21])
            self.assertAlmostEqual(capture["views"][0]["stored_projection"], 1.)
            fresh[0, 2] = 1.01
            with self.assertRaisesRegex(ValueError, "released score"):
                pattern._published_axis_check(dict(capture_id=5, views=[dict(global_index=12)]), 2,
                    batch, fresh)

    def test_addressed_archived_score_shards_read_only_selected_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            release = Path(directory)
            (release / "release").mkdir()
            files = []
            for shard_number, ids in enumerate(([10, 11], [20, 21], [30, 31])):
                path = release / f"{shard_number:07d}.npz"
                scores = np.zeros((2, pattern.N_AXES), np.float16)
                scores[:, 4] = [shard_number + .5, shard_number + 1.5]
                np.savez_compressed(path, global_index=np.array(ids, np.int64),
                    capture_id=np.array([5, 5], np.int64), scores=scores,
                    support_bits=np.array([1, 1], np.uint64), observed_cells=np.array([1, 1]))
                stat = path.stat()
                files.append(dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
            (release / "release/scores.json").write_text(json.dumps(dict(model=pattern.MODEL,
                axes=pattern.N_AXES, view_scores=dict(dtype="float16",
                    identity=dict(model=pattern.MODEL), files=files))))
            views = pd.DataFrame(dict(global_index=[11, 30], capture_id=[5, 5],
                usable_bits=np.array([1, 1], np.uint64), n_usable=[1, 1]))
            pattern._score_shard_range.cache_clear()
            with patch.object(pattern.parts, "RELEASE", release):
                selected, diagnostics = pattern._archived_view_scores(5, views)
            self.assertEqual(selected[:, 4].tolist(), [1.5, 2.5])
            self.assertEqual(diagnostics["score_shard_indices"], [0, 2])
            self.assertEqual(diagnostics["score_shards_read"], 2)

    def test_invalid_axes_and_conditions_rejected(self):
        for axis in (-1, pattern.N_AXES, True, 2.0):
            with self.assertRaises(ValueError):
                pattern._axis_index(axis)
        for conditions in ([], [dict(axis=0, pole="sideways", threshold=1.)],
                           [dict(axis=0, pole="high", threshold=float("nan"))]):
            with self.assertRaises(ValueError):
                pattern._conditions(conditions)


if __name__ == "__main__":
    unittest.main()
