"""Known-answer checks for real-value aggregation, geometry and crash-safe resume."""
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).with_name("build_multilevel_axis_display_50m_20261011.py")
spec = importlib.util.spec_from_file_location("axis_display_50m_builder", SCRIPT)
B = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = B
spec.loader.exec_module(B)


class Fixture:
    def __init__(self, root):
        self.root = Path(root)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        west, south = B.BOUNDS[:2]
        # 49.99 changes side if first quantized to float32 at national LV95 scale.
        self.east = np.array([west + .1, west + 49.99, west + 50., west + 50.1,
                              west + 50.2, west + 1., west + 5., np.nan], np.float64)
        self.north = np.array([south + 2., south + 3., south + 4., south + 50.,
                               south + 55., south + 51., south + 2., south + 3.], np.float64)
        self.supported = np.array([1, 1, 1, 1, 1, 1, 0, 1], bool)
        self.values = np.array([[1, 2, -1, .25], [5, -6, 3, .75], [7, 8, -3, 1.25],
                                [11, 3, -5, 1.75], [13, 5, 7, 2.25], [17, -2, 9, 2.75],
                                [100, 100, 100, 100], [200, 200, 200, 200]], np.float32)
        self.predicted = (self.values * np.float32(.1337)).astype(np.float16)
        metadata = self.root / "capture_locations.parquet"
        perm = [5, 7, 2, 0, 4, 6, 3, 1]
        pd.DataFrame(dict(capture_id=np.arange(8, dtype=np.int64), capture_e=self.east,
                          capture_n=self.north, capture_supported=self.supported)).iloc[perm].to_parquet(metadata)
        shards, predictions = [], []
        # Same cells span shard boundaries; view counts deliberately differ.
        for index, ids in enumerate(([0, 2, 6], [1, 4, 7], [3, 5])):
            ids = np.array(ids, np.int64)
            original = self.root / f"captures_{index:03d}.mean.npy"
            np.save(original, self.values[ids])
            cached = self.cache / original.name
            shutil.copyfile(original, cached)
            B.atomic_json(cached.with_suffix(".json"), dict(
                source=dict(path=str(original), **B.stat_identity(original)),
                sha256=B.sha(cached), cache_mtime_ns=cached.stat().st_mtime_ns))
            shard = self.root / f"captures_{index:03d}.npz"
            np.savez(shard, capture_id=ids, mean_path=str(original), n_views=ids * 7 + 1)
            prediction = self.root / f"captures_{index:03d}.place.npz"
            np.savez(prediction, capture_id=ids, scores=self.predicted[ids],
                     reference_cells=np.int64(64), reference_support_extrapolated=np.bool_(False),
                     unsupported_training_cells=np.array([], np.int64))
            shards.append(str(shard))
            predictions.append(str(prediction))
        self.manifest = self.root / "places.json"
        B.atomic_json(self.manifest, dict(model="synthetic-model", axes=4, observed_captures=8,
                                        metadata=str(metadata), observed_shards=shards,
                                        place_predictions=predictions))
        self.style = self.root / "STYLED_MAPS.json"
        B.atomic_json(self.style, dict(model="synthetic-model", axes=[dict(
            axis=i + 1, axis_zero_based=i, limit_abs=float(i + 1), zero=0,
            colour="clip(0.5 + value / (2 * limit_abs), 0, 1) -> matplotlib coolwarm",
            clip_rule="98th percentile of |observed| over supported cells") for i in range(4)]))

    def binding(self, mode="observed"):
        return B.freeze_inputs(self.manifest, self.cache, self.style,
                               expected_model="synthetic-model", expected_axes=4, mode=mode)

    def prepared(self, name, mode="observed"):
        out = self.root / name / mode
        geometry, plan = B.prepare(out, self.binding(mode), expected_cells=4)
        return out, geometry, plan


class AxisDisplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.fx = Fixture(self.temp.name)

    def test_actual_capture_means_and_sparse_unsupported_geometry(self):
        out, geometry, plan = self.fx.prepared("complete")
        B.run(out, plan, geometry, checkpoint_shards=2, block_rows=2)
        result = np.load(out.parent / "observed.npy")
        expected = np.stack([self.fx.values[[0, 1]].mean(0), self.fx.values[2],
                             self.fx.values[5], self.fx.values[[3, 4]].mean(0)])
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(np.load(out.parent / "cell_ids.npy"), [0, 1, 7200, 7201])
        np.testing.assert_array_equal(np.load(out.parent / "capture_counts.npy"), [2, 1, 1, 2])
        np.testing.assert_allclose(np.load(out.parent / "mean_e.npy"),
                                    [self.fx.east[[0, 1]].mean(), self.fx.east[2], self.fx.east[5],
                                     self.fx.east[[3, 4]].mean()], rtol=0, atol=1e-9)
        mapping = np.load(out.parent / "capture_id_to_cellindex.npy")
        np.testing.assert_array_equal(mapping, [0, 0, 1, 3, 3, 2, B.SENTINEL, B.SENTINEL])
        receipt = json.loads((out / "READY.json").read_text())
        self.assertEqual(receipt["recorded_captures_in_means"], 6)
        self.assertEqual(receipt["release_captures_seen"], 8)
        self.assertEqual(receipt["seen_excluded_from_display"], 2)
        self.assertEqual(receipt["independent_verification"], "pending; this receipt reports producer checks only")
        self.assertFalse((out.parent / "predicted.npy").exists())

    def test_global_floor_negative_exact_boundary_and_float64_contract(self):
        e = np.array([-50.001, -50., -.001, 0., 49.999, 50.], np.float64)
        a, b = B.global_cell_coordinates(e, e)
        np.testing.assert_array_equal(a, [-2, -1, -1, 0, 0, 1])
        np.testing.assert_array_equal(a, b)
        with self.assertRaisesRegex(ValueError, "original float64"):
            B.global_cell_coordinates(e.astype(np.float32), e)
        self.assertEqual(int(np.floor(np.float32(self.fx.east[1]) / 50)), 49601)
        self.assertEqual(int(np.floor(self.fx.east[1] / 50)), 49600)

    def test_resume_is_byte_equal_to_uninterrupted_and_ignores_partial(self):
        full, gf, pf = self.fx.prepared("full")
        B.run(full, pf, gf, checkpoint_shards=2, block_rows=2)
        resume, gr, pr = self.fx.prepared("resume")
        stopped = B.run(resume, pr, gr, checkpoint_shards=2, block_rows=2, stop_after_shards=1)
        self.assertFalse(stopped["complete"])
        self.assertFalse((resume / "READY.json").exists())
        pointer_before = (resume / "CURRENT.json").read_bytes()
        snapshot = resume / json.loads(pointer_before)["directory"] / "sums.npy"
        snapshot_sha = B.sha(snapshot)
        # Simulate work after the checkpoint and a crash before any atomic commit.
        offset, sums, counts, seen = B.restore_checkpoint(resume, pr["binding_sha256"], gr, 4, 3)
        B.consume_shard(pr["binding"]["shards"][offset], gr, sums, counts, seen, 4, 2)
        partial = resume / "checkpoints" / ".checkpoint_interrupted.partial"
        partial.mkdir()
        (partial / "sums.npy").write_bytes(b"uncommitted garbage")
        self.assertEqual(B.sha(snapshot), snapshot_sha)
        self.assertEqual((resume / "CURRENT.json").read_bytes(), pointer_before)
        B.run(resume, pr, gr, checkpoint_shards=2, block_rows=2)
        self.assertEqual(B.sha(resume.parent / "observed.npy"), B.sha(full.parent / "observed.npy"))
        # Repeated completed runs only verify; no output generation changes.
        ready_before = (resume / "READY.json").read_bytes()
        B.run(resume, pr, gr, checkpoint_shards=2, block_rows=2)
        self.assertEqual((resume / "READY.json").read_bytes(), ready_before)

    def test_checkpoint_binding_and_corruption_rejected(self):
        out, geometry, plan = self.fx.prepared("resume")
        B.run(out, plan, geometry, checkpoint_shards=2, block_rows=2, stop_after_shards=1)
        with self.assertRaisesRegex(ValueError, "binding changed"):
            B.restore_checkpoint(out, "different-binding", geometry, 4, 3)
        pointer = json.loads((out / "CURRENT.json").read_text())
        snapshot = out / pointer["directory"] / "sums.npy"
        with snapshot.open("r+b") as f:
            f.seek(-1, 2)
            original = f.read(1)
            f.seek(-1, 2)
            f.write(bytes([original[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, "SHA256 changed"):
            B.restore_checkpoint(out, plan["binding_sha256"], geometry, 4, 3)

    def test_input_binding_and_frozen_palette_changes_rejected(self):
        out, geometry, plan = self.fx.prepared("prepared")
        changed = copy.deepcopy(plan["binding"])
        changed["code_sha256"] = "changed-code"
        with self.assertRaisesRegex(ValueError, "binding changed"):
            B.prepare(out, changed)
        style = json.loads(self.fx.style.read_text())
        style["axes"][0]["limit_abs"] += 1
        B.atomic_json(self.fx.style, style)
        with self.assertRaisesRegex(ValueError, "binding changed"):
            B.prepare(out, self.fx.binding())

    def test_exact_released_float16_predictions_and_shared_geometry(self):
        observed, go, po = self.fx.prepared("both")
        B.run(observed, po, go, checkpoint_shards=2, block_rows=2)
        geometry_before = B.sha(observed.parent / "GEOMETRY.json")
        predicted, gp, pp = self.fx.prepared("both", "predicted")
        B.run(predicted, pp, gp, checkpoint_shards=2, block_rows=2)
        values = self.fx.predicted.astype(np.float64)
        expected = np.stack([values[[0, 1]].mean(0), values[2], values[5],
                             values[[3, 4]].mean(0)]).astype(np.float32)
        np.testing.assert_array_equal(np.load(predicted.parent / "predicted.npy"), expected)
        self.assertEqual(B.sha(predicted.parent / "GEOMETRY.json"), geometry_before)
        self.assertEqual(po["geometry_receipt"], pp["geometry_receipt"])
        self.assertTrue((observed / "READY.json").exists())
        B.run(observed, po, go, checkpoint_shards=2, block_rows=2)

    def test_predicted_capture_id_misalignment_rejected(self):
        path = Path(json.loads(self.fx.manifest.read_text())["place_predictions"][0])
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["capture_id"] = arrays["capture_id"][::-1]
        np.savez(path, **arrays)
        with self.assertRaisesRegex(ValueError, "Predicted capture IDs differ"):
            self.fx.binding("predicted")

    def test_duplicate_capture_across_shards_and_missing_metadata_rejected(self):
        out, geometry, plan = self.fx.prepared("duplicate")
        sums = np.zeros((4, 4), np.float64)
        counts = np.zeros(4, np.int64)
        seen = np.zeros(8, bool)
        entry = plan["binding"]["shards"][0]
        B.consume_shard(entry, geometry, sums, counts, seen, 4, 2)
        with self.assertRaisesRegex(ValueError, "multiple score shards"):
            B.consume_shard(entry, geometry, sums, counts, seen, 4, 2)
        bad_geometry = copy.deepcopy(geometry)
        bad_geometry.capture_ids[-1] = 6
        with self.assertRaisesRegex(ValueError, "absent from metadata"):
            B.consume_shard(plan["binding"]["shards"][1], bad_geometry,
                            sums, counts, np.zeros(8, bool), 4, 2)

    def test_mean_full_sha_detects_same_stat_corruption(self):
        out, geometry, plan = self.fx.prepared("corrupt")
        entry = plan["binding"]["shards"][0]
        path = Path(entry["mean"])
        before = path.stat()
        with path.open("r+b") as f:
            f.seek(-1, 2)
            original = f.read(1)
            f.seek(-1, 2)
            f.write(bytes([original[0] ^ 1]))
        B.os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "content SHA mismatch"):
            B.consume_shard(entry, geometry, np.zeros((4, 4)), np.zeros(4, np.int64),
                            np.zeros(8, bool), 4, 2)

    def test_nonfinite_scores_no_completion_and_incomplete_population_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            B.sparse_add(np.zeros((2, 4)), np.zeros(2, np.int64), np.array([0]),
                         np.array([[1, np.nan, 2, 3]], np.float32))
        out, geometry, plan = self.fx.prepared("incomplete")
        with self.assertRaisesRegex(ValueError, "capture count not conserved"):
            B.finalize(out, plan, geometry, np.zeros((4, 4)), np.zeros(4, np.int64),
                       np.zeros(8, bool), 2)
        self.assertFalse((out / "READY.json").exists())

    def test_out_of_bounds_and_metadata_duplicates_fail_closed(self):
        ids = np.array([0, 1], np.int64)
        supported = np.ones(2, bool)
        with self.assertRaisesRegex(ValueError, "outside declared"):
            B.make_geometry(ids, np.array([-50., 2480000.]),
                            np.array([1070000., 1070000.]), supported)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            B.make_geometry(np.array([1, 1], np.int64), self.fx.east[:2], self.fx.north[:2], supported)


if __name__ == "__main__":
    unittest.main()
