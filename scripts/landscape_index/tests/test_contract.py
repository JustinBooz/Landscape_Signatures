#!/usr/bin/env python3
"""Independent scientific contracts for the Landscape Index consumer.

Run with the project conda Python and unittest discovery.  Source tests inspect
small receipts, the 15 MB block table, one metadata column/row group and a few
memory-mapped score/mask rows. They never refit a model, decode sparse input,
rewrite a frozen artifact, or read all score tiles.
"""
from __future__ import annotations

import importlib.util
import copy
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve()
SERVICE = HERE.parents[1] / "service.py"
DATA = Path(os.environ.get(
    "LANDSCAPE_INDEX_DATA",
    "/media/jubooz/EXTERNAL_2/national_image_structure_20261014",
))


def read(path):
    return json.loads(Path(path).read_text())


def backend():
    # Importing a module must not start a server or instantiate the 16 M-row
    # index. A live service process is tested separately from these fixtures.
    if not SERVICE.is_file():
        raise unittest.SkipTest("Landscape Index service has not been written")
    spec = importlib.util.spec_from_file_location("landscape_index_contract_target", SERVICE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class ScientificHelperContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = backend()

    def test_poles_are_inclusive_low_high_and_never_capture_averaged(self):
        # Two views of one hypothetical capture have opposite extremes. The
        # capture average satisfies neither condition, although each view does.
        threshold = np.stack([np.full(2112, -1.0), np.full(2112, 1.0)])
        left = np.zeros(2112)
        right = np.zeros(2112)
        left[:4] = [-1, 1, -.999, .999]
        right[:4] = [1, -1, .999, -.999]
        a = self.target.active_features(left, threshold)
        b = self.target.active_features(right, threshold)
        mean = self.target.active_features((left + right) / 2, threshold)
        self.assertEqual(np.asarray(a).dtype, np.dtype(bool))
        self.assertEqual(np.asarray(a).shape, (4224,))
        self.assertEqual(np.flatnonzero(a).tolist(), [0, 3])
        self.assertEqual(np.flatnonzero(b).tolist(), [1, 2])
        self.assertFalse(np.any(mean))

    def test_nonfinite_scores_are_not_silent_nonmembers(self):
        threshold = np.stack([np.full(2112, -1.0), np.full(2112, 1.0)])
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=bad):
                values = np.zeros(2112)
                values[1500] = bad
                with self.assertRaises(ValueError):
                    self.target.active_features(values, threshold)

    def test_comparison_uses_each_population_denominator(self):
        # Equal raw counts imply unequal prevalence at different coverage.
        result = self.target.compare_rates(np.array([10, 20, 0]),
                                           np.array([10, 40, 5]), 100, 200)
        np.testing.assert_allclose(result["left_rate"], [.1, .2, 0])
        np.testing.assert_allclose(result["right_rate"], [.05, .2, .025])
        np.testing.assert_allclose(result["difference"], [.05, 0, -.025])
        reverse = self.target.compare_rates(np.array([10, 40, 5]),
                                            np.array([10, 20, 0]), 200, 100)
        np.testing.assert_allclose(reverse["difference"], -result["difference"])

    def test_comparison_has_no_fabricated_rate_without_observations(self):
        for left_n, right_n in ((0, 100), (100, 0), (-1, 100)):
            with self.subTest(left_n=left_n, right_n=right_n):
                with self.assertRaises(ValueError):
                    self.target.compare_rates(np.array([0]), np.array([0]),
                                               left_n, right_n)

    def test_example_selection_returns_rows_not_sparse_global_ids(self):
        meta = pd.DataFrame({
            "global_index": [101, 500, 501, 900, 1000, 2000, 3000, 4000, 5000],
            "capture_id": [10, 10, 20, 30, 40, 50, 60, 70, 80],
            "group_id": [1, 1, 2, 3, 4, 5, 6, 7, 8],
            "block": [0, 0, 1, 2, 3, 4, 5, 6, 7],
            "family": [0, 0, 1, 2, 3, 4, 0, 1, 2],
            "source_code": [0, 0, 1, 2, 3, 4, 0, 1, 2],
            "n_usable": [64, 64, 32, 8, 64, 64, 4, 64, 64],
            "capture_e": np.arange(9) * 10000 + 2600000,
            "capture_n": np.arange(9) * 10000 + 1200000,
        })
        eligible = np.array([0, 1, 2, 3, 4, 5, 6, 8], dtype=np.int32)
        result = np.asarray(self.target.select_examples(meta, eligible, 0, 4))
        self.assertEqual(result.dtype, np.dtype(np.int32))
        self.assertEqual(len(result), 4)
        self.assertEqual(len(np.unique(result)), len(result))
        self.assertTrue(set(result).issubset(set(eligible)))
        self.assertEqual(meta.iloc[result].capture_id.nunique(), len(result))
        self.assertEqual(meta.iloc[result].group_id.nunique(), len(result))
        np.testing.assert_array_equal(result, self.target.select_examples(meta, eligible, 0, 4))
        first = self.target.select_examples(meta, eligible, 0, 2)
        next_page = self.target.select_examples(meta, eligible, 2, 2)
        np.testing.assert_array_equal(np.concatenate([first, next_page]), result)
        self.assertEqual(len(self.target.select_examples(meta, np.array([], dtype=np.int32), 0, 6)), 0)

    def test_metadata_preserves_uint64_crop_mask_and_exact_identities(self):
        # A mixed numeric pandas row is coerced to float64, which cannot
        # represent this actual released 64-cell support mask. The consumer
        # must read exact identity columns before producing its JSON record.
        instance = self.target.Index.__new__(self.target.Index)
        instance.families = ["apple"]
        instance.meta = pd.DataFrame({
            "global_index": np.array([5674608], np.int64),
            "capture_id": np.array([2**54 + 1], np.int64),
            "group_id": np.array([2**54 + 3], np.int64),
            "family": np.array([0], np.uint8),
            "source_code": np.array([0], np.int8),
            "capture_e": [2600123.5], "capture_n": [1200456.25],
            "n_usable": np.array([25], np.int8),
            "usable_bits": np.array([0x3A0007F7F3830104], np.uint64),
            "block": [19],
        })
        record = instance.metadata(0)
        self.assertEqual(record["usable_bits_hex"], "3a0007f7f3830104")
        self.assertEqual(int(record["usable_bits_hex"], 16).bit_count(), record["n_usable"])
        self.assertEqual(record["capture_id"], 2**54 + 1)
        self.assertEqual(record["group_id"], 2**54 + 3)

    def test_contrast_separates_raw_capture_weighted_and_common_support_rates(self):
        instance = self.target.Index.__new__(self.target.Index)
        instance.blocks = np.array([[260, 120], [261, 120]])
        instance.population = {"strata_count": 4}
        instance.families = ["source_a", "source_b"]
        instance.meta = pd.DataFrame({
            "block": [0, 0, 0, 0, 1, 1, 1, 1],
            "stratum": [0, 0, 1, 2, 0, 0, 0, 3],
            "family": [0, 0, 0, 1, 0, 0, 0, 1],
            "n_views_capture": [2, 2, 1, 1, 1, 2, 2, 1],
        })
        instance.member_rows = lambda cid: np.array([0, 4, 5], np.int32)
        result = instance.contrast("fixture", [0], [1])
        self.assertEqual(result["raw"]["left_rate"], 1 / 4)
        self.assertEqual(result["raw"]["right_rate"], 1 / 2)
        self.assertAlmostEqual(result["capture_balanced"]["left_rate"], 1 / 6)
        self.assertAlmostEqual(result["capture_balanced"]["right_rate"], 1 / 2)
        common = result["common_strata"]
        self.assertEqual(common["strata"], 1)
        self.assertEqual(common["left_coverage"], 1 / 2)
        self.assertEqual(common["right_coverage"], 3 / 4)
        self.assertEqual(common["left_rate"], 1 / 2)
        self.assertEqual(common["right_rate"], 2 / 3)
        self.assertEqual(sum(r["left_matches"] for r in result["sources"]), 1)
        self.assertEqual(sum(r["right_matches"] for r in result["sources"]), 2)

    def test_membership_overlap_is_not_shared_constituent_or_geographic_similarity(self):
        instance = self.target.Index.__new__(self.target.Index)
        memberships = {"A": np.array([0, 1, 3], np.int32), "B": np.array([1, 4], np.int32)}
        instance.member_rows = memberships.__getitem__
        result = instance.overlap("A", "B")
        self.assertEqual(result["intersection"], 1)
        self.assertEqual(result["union"], 4)
        self.assertEqual(result["jaccard"], 1 / 4)
        self.assertEqual(result["left_fraction"], 1 / 3)
        self.assertEqual(result["right_fraction"], 1 / 2)

    def test_attribution_rejects_invalid_axis_and_does_not_queue_duplicate_work(self):
        instance = self.target.Index.__new__(self.target.Index)
        instance.axes = [None] * 2112
        instance.row = lambda gid: 0
        instance.metadata = lambda row: {"global_index": 5674608, "capture_id": 99}
        instance.attribution_lock = threading.Lock()
        for axis in (-1, 2112):
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                instance.attribution(5674608, axis)
        instance.attribution_lock.acquire()
        try:
            # No sparse adapter import or score lookup is needed for a busy
            # response. Bounded explanations never pile up as duplicate jobs.
            result = instance.attribution(5674608, 0)
            self.assertEqual(result["status"], "busy")
            self.assertTrue(instance.attribution_lock.locked())
        finally:
            instance.attribution_lock.release()

    def test_cached_attribution_keeps_exact_view_cells_and_published_score(self):
        instance = self.target.Index.__new__(self.target.Index)
        instance.axes = [None] * 2112
        instance.row = lambda gid: 0
        instance.metadata = lambda row: dict(global_index=5674608, capture_id=99,
                                             n_usable=1, usable_bits_hex='0000000000000004')
        instance.meta = pd.DataFrame({'capture_id': [99, 99]})
        instance.lock = threading.RLock()
        instance.attribution_lock = threading.Lock()
        instance.cache = Path('/unused-fixture-cache')
        def scores(row):
            result = np.zeros(2112)
            result[0] = .5 if row == 0 else -.1
            return result
        instance.scores = scores
        values = [None] * 64
        values[2] = .3
        view = dict(global_index=5674608, n_usable=1, usable_bits_hex='0000000000000004',
                    cell_values=values, projection=.5, stored_projection=.5,
                    stored_float16_rounding_bound=.0001)
        valid = dict(captures=[{'views': [dict(view, global_index=12345), view]}],
                     offset=.2, meaning='Additive cells, fixed footprint',
                     validation={'stored_numeric_slack': 1e-6}, provenance={},
                     seconds=0, cache_hit=True)
        def adapter(result):
            def explain(cid, axis, profile, cache, threads):
                self.assertEqual(cid, 99)
                self.assertEqual(axis, 0)
                self.assertAlmostEqual(profile[0], .2)  # adapter check only
                return result
            return SimpleNamespace(explain_axis=explain)
        with patch.dict(sys.modules, {'national_pattern_parts': adapter(copy.deepcopy(valid))}):
            result = instance.attribution(5674608, 0)
            self.assertEqual(result['status'], 'available')
            self.assertEqual(result['view']['global_index'], 5674608)
            self.assertEqual(result['stored_score'], .5)  # never the capture mean
        corruptions = []
        moved = copy.deepcopy(valid)
        moved['captures'][0]['views'][1]['cell_values'][2] = None
        moved['captures'][0]['views'][1]['cell_values'][3] = .3
        corruptions.append(moved)
        stale = copy.deepcopy(valid)
        stale['captures'][0]['views'][1]['stored_projection'] = .6
        corruptions.append(stale)
        nonfinite = copy.deepcopy(valid)
        nonfinite['offset'] = float('nan')
        corruptions.append(nonfinite)
        wrong_view = copy.deepcopy(valid)
        wrong_view['captures'][0]['views'][1]['global_index'] = 12346
        corruptions.append(wrong_view)
        for i, record in enumerate(corruptions):
            with self.subTest(corruption=i), patch.dict(sys.modules, {'national_pattern_parts': adapter(record)}):
                self.assertEqual(instance.attribution(5674608, 0)['status'], 'unavailable')
                self.assertFalse(instance.attribution_lock.locked())


@unittest.skipUnless((DATA / "COMPLETE.json").is_file(), "National release is not mounted")
class ReleasedArtifactContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nom = read(DATA / "NOMINATIONS.json")["pairs"]
        cls.meta_receipt = read(DATA / "METADATA.json")
        cls.tiles = read(DATA / "TILES.json")

    def test_primary_block_rows_align_candidate_identity_not_display_sort(self):
        block_counts = np.load(DATA / "primary_block_counts.npy", mmap_mode="r")
        recurrence = np.load(DATA / "primary_recurrence.npy", mmap_mode="r")
        block_coordinates = np.load(DATA / "blocks.npy", mmap_mode="r")
        self.assertEqual(block_counts.shape, (len(self.nom), len(block_coordinates)))
        totals = np.array([record["joint_count"] for record in self.nom], dtype=np.uint64)
        np.testing.assert_array_equal(block_counts.sum(axis=1, dtype=np.uint64), totals)
        np.testing.assert_array_equal(recurrence[:, 0], totals)
        for index in (0, 10, 13, len(self.nom) - 1):
            record = read(DATA / "candidates" / f'{self.nom[index]["id"]}.json')
            self.assertEqual(record["unique_captures"], int(recurrence[index, 1]))
            self.assertEqual(record["unique_acquisition_groups"], int(recurrence[index, 2]))
            self.assertEqual(record["blocks_with_matches"], int(np.count_nonzero(block_counts[index])))

    def test_primary_thresholds_and_new_only_flag(self):
        q = np.load(DATA / "thresholds.npy")
        self.assertEqual(q.shape, (3, 2, 2112))
        for row in self.nom:
            for feature, threshold in zip(row["features"], row["thresholds"]):
                self.assertEqual(threshold, q[1, feature % 2, feature // 2])
        # New nominations and prior pairs overlap; counting every nomination as
        # a newly discovered orientation would overstate the actual increment.
        new_only = sum(r["new_nomination"] and not r["prior_pair"] for r in self.nom)
        self.assertEqual(new_only, read(DATA / "COMPLETE.json")["new_only"])
        self.assertTrue(any(r["new_nomination"] and r["prior_pair"] for r in self.nom))

    def test_global_id_gaps_and_tile_local_mask_identity(self):
        import pyarrow.parquet as pq
        # First metadata row group only (~8 MB decoded). Original global IDs
        # have gaps caused by unsupported images and are not packed row numbers.
        metadata = pq.ParquetFile(DATA / "metadata.parquet")
        gids = metadata.read_row_group(0, columns=["global_index"]).column(0).to_numpy()
        gaps = np.flatnonzero(np.diff(gids) > 1)
        self.assertGreater(len(gaps), 0)
        samples = [0, int(gaps[0]), int(gaps[0] + 1), self.tiles[1]["start_row"]]
        q = np.load(DATA / "thresholds.npy")
        for row in samples:
            tile = next(t for t in self.tiles if t["start_row"] <= row < t["start_row"] + t["rows"])
            local = row - tile["start_row"]
            scores = np.load(DATA / "tiles" / f'{tile["tile"]:05d}.npy', mmap_mode="r")[local]
            bits = np.load(DATA / "bits" / f'{tile["tile"]:05d}_t1.npy', mmap_mode="r")
            # Test every signed coordinate at these exact original-view rows.
            observed = ((bits[:, local // 64] >> np.uint64(local % 64)) & np.uint64(1)).astype(bool)
            expected = np.empty(4224, dtype=bool)
            expected[0::2] = scores <= q[1, 0]
            expected[1::2] = scores >= q[1, 1]
            np.testing.assert_array_equal(observed, expected)
        self.assertNotEqual(int(gids[samples[2]]), samples[2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
