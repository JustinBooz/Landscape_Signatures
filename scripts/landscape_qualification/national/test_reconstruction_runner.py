"""Generated-only C1 runner integration, numerical oracle and crash tests."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from . import reconstruction as K
from . import reconstruction_runner as R


class GeneratedSource:
    """Finite recipe with repeated nonadjacent keys; no stored dataset or reader."""
    def __init__(self, seed=20261223, images=11, family="region", dimension=5):
        self.seed, self.images, self.family, self.dimension = seed, images, family, dimension
        self.reads, self.poison = [], False

    def binding(self):
        return dict(scope=R.SCOPE, recipe="runner_fixture_v1", seed=self.seed, images=self.images,
                    family=self.family, dimension=self.dimension,
                    weights="a=[0,1,2,3,4,5]; b=(1+ordinal%3)*[1..6]/17; no renormalization")

    def make(self, ordinal):
        rng = np.random.default_rng(self.seed + ordinal)
        target = rng.integers(-8, 9, size=(6, self.dimension), dtype=np.int8)
        target[1] = 0
        present = np.ones(6, bool); present[4] = bool(ordinal % 2)
        retained = np.ones(6, bool); retained[3] = False
        scale = np.linspace(.02, .12, 6).astype(np.float16)
        scale[~present] = np.nan  # missing placeholders must not be normalized
        if self.family == "scene":
            x = target.astype(np.float32)
            x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
            target, scale = x.astype(np.float16), None
            target[~present] = np.nan
        ptr, ids, vals = [0], [], []
        for slot in range(6):
            if present[slot] and slot != 2:
                ids += [(ordinal + slot) % 9, (ordinal + slot + 3) % 9]
                vals += [0., 0.] if slot == 5 else [0.137 + ordinal / 91, 0.319 + slot / 47]
            ptr.append(len(ids))
        return R.ImageInput(ordinal, f"synthetic-{ordinal:04}", target, scale, np.array(ptr, np.int64),
                            np.array(ids, np.uint16), np.array(vals, np.float16 if self.family == "region" else np.float32),
                            retained, present, {"mass_a": np.arange(6, dtype=np.float64),
                            "mass_b": (1 + ordinal % 3) * np.arange(1, 7, dtype=np.float64) / 17})

    def manifest(self):
        for i in range(self.images):
            record = self.make(i)
            yield R.ManifestEntry(i, record.image_uid, 6,
                                  (("source", f"s{i%2}"), ("capture", f"c{i%3}"), ("place", f"p{i%2}")),
                                  R.input_digest(record))

    def read(self, ordinal):
        self.reads.append(ordinal)
        record = self.make(ordinal)
        if self.poison:
            record.values[0] += 1
        return record


def setup(source=None, **limit_changes):
    source = source or GeneratedSource()
    normalization = "q_int8_scale_fp16_l2_fp32_epsilon_1e-6" if source.family == "region" else "stored_l2_fp16_promote_fp32"
    accounts = tuple((name, K.AccountBinding(source.family, "generated_dense:v1", "generated_codes:v1", "generated_decoder:v1",
                     "generated_mask:v1", normalization, "generated_manifest:v1", name + ":explicit_mass_v1",
                     "source,capture,place:v1", policy)) for name, policy in
                     (("mass_a", "include_present_zero"), ("mass_b", "exclude_zero_for_direction_only")))
    contract = R.RunnerContract(R.SCOPE, accounts, ("source", "capture", "place"),
                                K.fingerprint(source.binding()), R.manifest_digest(source.manifest()), source.images)
    limits = R.Limits(100, 6, 12, 256 << 10, 3, 9, 40, 16 << 20, 1 << 20, 2 << 30, 90., 1 << 20)
    limits = replace(limits, **limit_changes)
    rng = np.random.default_rng(90210)
    weights = rng.normal(0, .2, (9, source.dimension)).astype(np.float32)
    bias = np.linspace(-.3, .5, source.dimension).astype(np.float32)
    decoders = {name: K.ProductionDecoder(weights, bias, binding, max_rows=6, max_nnz=12, max_nnz_per_row=2)
                for name, binding in accounts}
    return source, contract, limits, decoders


def direct_rows(source, decoder, account, key=None):
    """Independent producer arithmetic and direct centred NumPy FP64 moments."""
    xx, yy, ww = [], [], []
    for entry in source.manifest():
        if key and dict(entry.keys)[key[0]] != key[1]:
            continue
        record = source.make(entry.ordinal)
        x = np.zeros((6, source.dimension), np.float32)
        p = record.present
        if source.family == "region":
            raw = record.target[p].astype(np.float32) * record.scale[p].astype(np.float32)[:, None]
            x[p] = raw / np.maximum(np.sqrt(np.sum(raw * raw, axis=1, dtype=np.float32))[:, None], np.float32(1e-6))
        else:
            x[p] = record.target[p].astype(np.float32)
        y = np.empty_like(x)
        for i in range(6):
            value = np.zeros(source.dimension, np.float32)
            for j in range(record.indptr[i], record.indptr[i + 1]):
                value += np.float32(record.values[j]) * decoder.weights[record.indices[j]]
            y[i] = value + decoder.bias
        eligible = p & record.retained
        if decoder.binding.zero_target_policy == "exclude_zero_for_direction_only":
            eligible &= np.any(x != 0, axis=1)
        eligible &= record.weights[account] > 0
        xx.append(x[eligible].astype(np.float64)); yy.append(y[eligible].astype(np.float64)); ww.append(record.weights[account][eligible])
    x, y, w = np.concatenate(xx), np.concatenate(yy), np.concatenate(ww)
    e = x - y
    out = dict(n=len(w), weight=float(w.sum()), weight2=float(w @ w))
    for name, array in (("x", x), ("y", y), ("e", e)):
        mean = np.sum(w[:, None] * array, axis=0) / w.sum()
        out["mean_" + name] = mean
        out["m2_" + name] = np.sum(w[:, None] * (array - mean) ** 2, axis=0)
    out["cross_ye"] = np.sum(w[:, None] * (y - out["mean_y"]) * (e - out["mean_e"]), axis=0)
    return out


def hard_crash(out):
    source, contract, limits, decoders = setup()
    with R.ReconstructionRunner(out, contract, limits, source, decoders) as runner:
        def crash(event, ordinal):
            if event == "before_commit" and ordinal == 6:
                os._exit(23)
        runner.run(fault_hook=crash)


class RunnerTests(unittest.TestCase):
    def assert_moments(self, actual, expected):
        self.assertEqual(actual.n, expected["n"])
        self.assertAlmostEqual(actual.weight, expected["weight"], places=12)
        self.assertAlmostEqual(actual.weight2, expected["weight2"], places=12)
        for name in K.WeightedMoments.fields:
            np.testing.assert_allclose(getattr(actual, name), expected[name], rtol=3e-12, atol=3e-12)

    def test_full_region_and_scene_direct_reconciliation_and_retained_precision(self):
        for family in ("region", "scene"):
            with self.subTest(family=family), tempfile.TemporaryDirectory() as folder:
                source, contract, limits, decoders = setup(GeneratedSource(family=family))
                with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                    report = runner.run()
                    self.assertEqual(report["status"], "synthetic_complete")
                    self.assertEqual(source.reads, list(range(source.images)))
                    self.assertEqual(report["costs"]["counters"]["decoder_calls"], source.images)
                    self.assertEqual(report["costs"]["counters"]["image_weight_reductions"], 2 * source.images)
                    for name in runner.names:
                        self.assert_moments(runner.total(name), direct_rows(source, decoders[name], name))
                        keys = []
                        for key, value, moment in runner.groups(name):
                            keys.append((key, value))
                            self.assert_moments(moment, direct_rows(source, decoders[name], name, (key, value)))
                        self.assertEqual(len(keys), 7)
                    images = list(runner.image_records())
                    a, b = images[0]["accounts"]["mass_a"], images[0]["accounts"]["mass_b"]
                    self.assertEqual(a["counts"], dict(total_slots=6, masked=1, missing_input=1, retained_missing=1,
                                     retained_zero_target=1, excluded_zero_target=0, eligible=4, eligible_zero_code=2))
                    self.assertEqual(b["counts"]["excluded_zero_target"], 1)
                    self.assertEqual(a["positive_weight_rows"], 3)
                    self.assertGreater(a["raw_e_energy"], 0.)
                    # Every persistent moment is the exact seven FP64 vectors.
                    for blob, checksum in runner.db.execute("SELECT state,sha FROM groups"):
                        self.assertEqual(R._pack(R._unpack(blob, checksum, source.dimension)), blob)

    def test_boundary_stop_resume_reads_only_uncommitted_images(self):
        with tempfile.TemporaryDirectory() as folder:
            source, contract, limits, decoders = setup()
            with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                self.assertEqual(runner.run(stop_after_partitions=1)["status"], "synthetic_checkpoint")
            source.reads.clear()
            with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                self.assertEqual(runner.run()["status"], "synthetic_complete")
                self.assertEqual(source.reads, list(range(3, 11)))
                self.assert_moments(runner.total("mass_b"), direct_rows(source, decoders["mass_b"], "mass_b"))
            source.reads.clear()
            with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                runner.run()
                self.assertEqual(source.reads, [])

    def test_exception_rolls_back_images_moments_and_cursor_together(self):
        for failure in ("after_image_insert", "before_commit"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as folder:
                source, contract, limits, decoders = setup()
                with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                    runner.run(stop_after_partitions=1)
                    before = {name: R._pack(runner.total(name)) for name in runner.names}
                    def stop(event, ordinal):
                        if event == failure and ordinal in (4, 6):
                            raise RuntimeError("synthetic interruption")
                    with self.assertRaisesRegex(RuntimeError, "interruption"):
                        runner.run(fault_hook=stop)
                    runner.verify()
                    self.assertEqual(runner._meta("cursor")["next_ordinal"], 3)
                    self.assertEqual(len(list(runner.image_records())), 3)
                    self.assertEqual({name: R._pack(runner.total(name)) for name in runner.names}, before)
                with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                    runner.run()
                    self.assert_moments(runner.total("mass_a"), direct_rows(source, decoders["mass_a"], "mass_a"))

    def test_acknowledgement_failure_after_commit_does_not_recount_images(self):
        with tempfile.TemporaryDirectory() as folder:
            source, contract, limits, decoders = setup()
            with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                def stop(event, ordinal):
                    if event == "after_commit":
                        raise RuntimeError("acknowledgement lost")
                with self.assertRaisesRegex(RuntimeError, "acknowledgement"):
                    runner.run(fault_hook=stop)
            source.reads.clear()
            with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                runner.run()
                self.assertEqual(source.reads, list(range(3, 11)))
                self.assert_moments(runner.total("mass_a"), direct_rows(source, decoders["mass_a"], "mass_a"))

    def test_all_missing_input_remains_coverage_not_zero_measurements(self):
        class MissingSource(GeneratedSource):
            def make(self, ordinal):
                record = super().make(ordinal)
                return replace(record, target=np.full((6, self.dimension), np.nan, np.float16),
                               present=np.zeros(6, bool), indptr=np.zeros(7, np.int64),
                               indices=np.array([], np.uint16), values=np.array([], np.float32))
        with tempfile.TemporaryDirectory() as folder:
            source, contract, limits, decoders = setup(MissingSource(family="scene"))
            with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                result = runner.run()
                for name in runner.names:
                    self.assertEqual(runner.total(name).n, 0)
                    self.assertEqual(result["coverage"][name]["missing_input"], 66)
                    self.assertEqual(result["coverage"][name]["eligible_zero_code"], 0)
                    self.assertIsNone(result["totals"][name]["centered_residual_fraction"])

    def test_process_death_inside_transaction_recovers_hot_journal(self):
        with tempfile.TemporaryDirectory() as folder:
            command = "from scripts.landscape_qualification.national.test_reconstruction_runner import hard_crash; hard_crash(" + repr(folder) + ")"
            result = subprocess.run([sys.executable, "-B", "-c", command], capture_output=True, text=True)
            self.assertEqual(result.returncode, 23, result.stderr)
            source, contract, limits, decoders = setup()
            with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                self.assertEqual(runner._meta("cursor")["next_ordinal"], 3)
                runner.run()
                self.assertEqual(source.reads, list(range(3, 11)))
                self.assert_moments(runner.total("mass_b"), direct_rows(source, decoders["mass_b"], "mass_b"))

    def test_resume_refuses_content_changes_even_rehashed_aggregate(self):
        for attack in ("group", "rehashed_group", "image", "missing_image", "cursor", "schema"):
            with self.subTest(attack=attack), tempfile.TemporaryDirectory() as folder:
                source, contract, limits, decoders = setup()
                with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                    runner.run()
                with sqlite3.connect(Path(folder) / "account.sqlite") as db:
                    if attack in ("group", "rehashed_group"):
                        name, key, value, blob, checksum = db.execute("SELECT * FROM groups LIMIT 1").fetchone()
                        moment = R._unpack(blob, checksum, source.dimension); moment.mean_e[0] += 1
                        blob = R._pack(moment)
                        db.execute("UPDATE groups SET state=?,sha=? WHERE account=? AND name=? AND value=?",
                                   (blob, R.sha(blob) if attack == "rehashed_group" else checksum, name, key, value))
                    elif attack == "missing_image":
                        db.execute("DELETE FROM images WHERE ordinal=1")
                    elif attack == "schema":
                        db.execute("CREATE TABLE unexpected(x)")
                    elif attack == "cursor":
                        row = json.loads(db.execute("SELECT payload FROM metadata WHERE name='cursor'").fetchone()[0])
                        row["next_ordinal"] -= 1
                        text = R._json(row)
                        db.execute("UPDATE metadata SET payload=?,sha=? WHERE name='cursor'", (text, R.sha(text.encode())))
                    else:
                        text = db.execute("SELECT payload FROM images WHERE ordinal=1").fetchone()[0].replace('synthetic-0001', 'changed')
                        db.execute("UPDATE images SET payload=?,sha=? WHERE ordinal=1", (text, R.sha(text.encode())))
                with self.assertRaises(K.ReconstructionContractError):
                    R.ReconstructionRunner(folder, contract, limits, source, decoders)

    def test_changed_source_policy_decoder_and_limits_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            source, contract, limits, decoders = setup()
            with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                runner.run(stop_after_partitions=1)
            with self.assertRaisesRegex(K.ReconstructionContractError, "source binding"):
                R.ReconstructionRunner(folder, contract, limits, GeneratedSource(seed=3), decoders)
            for modified in (replace(limits, partition_images=4), replace(limits, max_total_groups=50)):
                with self.assertRaisesRegex(K.ReconstructionContractError, "Changed runner"):
                    R.ReconstructionRunner(folder, contract, modified, source, decoders)
            accounts = tuple((n, replace(b, zero_target_policy="include_present_zero")) for n, b in contract.accounts)
            changed_contract = replace(contract, accounts=accounts)
            changed_decoders = {n: K.ProductionDecoder(decoders[n].weights, decoders[n].bias, b, max_rows=6, max_nnz=12, max_nnz_per_row=2) for n, b in accounts}
            with self.assertRaisesRegex(K.ReconstructionContractError, "Changed runner"):
                R.ReconstructionRunner(folder, changed_contract, limits, source, changed_decoders)

    def test_input_drift_and_resource_budgets_leave_no_partial_population(self):
        for cause in ("input", "groups", "bytes", "sqlite"):
            with self.subTest(cause=cause), tempfile.TemporaryDirectory() as folder:
                source, contract, limits, decoders = setup(GeneratedSource(dimension=512 if cause == "sqlite" else 5))
                if cause == "groups": limits = replace(limits, max_total_groups=1)
                if cause == "bytes": limits = replace(limits, max_input_bytes=1)
                if cause == "sqlite": limits = replace(limits, max_output_bytes=1 << 20)
                with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                    source.poison = cause == "input"
                    with self.assertRaises((K.ReconstructionContractError, sqlite3.DatabaseError)):
                        runner.run()
                    runner.verify()
                    cursor = runner._meta("cursor")["next_ordinal"]
                    self.assertEqual(len(list(runner.image_records())), cursor)
                    self.assertLess(cursor, source.images)

    def test_writer_ownership_and_output_directory_replacement(self):
        with tempfile.TemporaryDirectory() as parent:
            folder = Path(parent) / "owned"
            source, contract, limits, decoders = setup()
            with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                with self.assertRaises(BlockingIOError):
                    R.ReconstructionRunner(folder, contract, limits, source, decoders)
                folder.rename(Path(parent) / "moved"); folder.mkdir()
                with self.assertRaisesRegex(K.ReconstructionContractError, "identity changed"):
                    runner.run()
                self.assertEqual(list(folder.iterdir()), [])

    def test_database_replacement_or_removal_blocks_live_reads_and_success(self):
        for replacement in (False, True):
            with self.subTest(replacement=replacement), tempfile.TemporaryDirectory() as parent:
                folder = Path(parent) / "owned"
                source, contract, limits, decoders = setup()
                with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                    runner.run()
                    path = folder / "account.sqlite"
                    path.rename(Path(parent) / "retained.sqlite")
                    if replacement:
                        path.write_bytes(b"not a SQLite database\n")
                    for operation in (runner.run, runner.verify, runner.costs,
                                      lambda: runner.total("mass_a"), lambda: list(runner.groups("mass_a")),
                                      lambda: list(runner.image_records())):
                        with self.assertRaisesRegex(K.ReconstructionContractError, "account.sqlite identity changed"):
                            operation()
                    if replacement:
                        self.assertEqual(path.read_bytes(), b"not a SQLite database\n")
                    else:
                        self.assertFalse(path.exists())

    def test_replacing_lock_cannot_admit_second_writer_and_current_writer_stops(self):
        for replacement in (False, True):
            with self.subTest(replacement=replacement), tempfile.TemporaryDirectory() as parent:
                folder = Path(parent) / "owned"
                source, contract, limits, decoders = setup()
                with R.ReconstructionRunner(folder, contract, limits, source, decoders) as first:
                    first.run(stop_after_partitions=1)
                    path = folder / "writer.lock"
                    path.rename(Path(parent) / "retained.lock")
                    if replacement:
                        path.touch()
                    with self.assertRaises(BlockingIOError):
                        R.ReconstructionRunner(folder, contract, limits, source, decoders)
                    with self.assertRaisesRegex(K.ReconstructionContractError, "writer.lock identity changed"):
                        first.run()
                    self.assertEqual(path.exists(), replacement)

    def test_resumed_byte_identical_replacement_requires_original_file_identity(self):
        # Content equality cannot silently replace the authoritative inode. This
        # also rejects a new lock after the previous writer closed normally.
        for name in ("account.sqlite", "writer.lock"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as parent:
                folder = Path(parent) / "owned"
                source, contract, limits, decoders = setup()
                with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                    runner.run(stop_after_partitions=1)
                path, old = folder / name, Path(parent) / name
                path.rename(old); shutil.copyfile(old, path)
                before = (folder / "account.sqlite").read_bytes()
                with self.assertRaisesRegex(K.ReconstructionContractError, "Changed runner"):
                    R.ReconstructionRunner(folder, contract, limits, source, decoders)
                self.assertEqual((folder / "account.sqlite").read_bytes(), before)
                path.unlink(); old.rename(path)
                with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                    self.assertEqual(runner.run()["status"], "synthetic_complete")
                    self.assert_moments(runner.total("mass_a"), direct_rows(source, decoders["mass_a"], "mass_a"))

    def test_replaced_database_before_partition_commit_is_not_reported_committed(self):
        with tempfile.TemporaryDirectory() as parent:
            folder = Path(parent) / "owned"
            source, contract, limits, decoders = setup()
            with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                runner.run(stop_after_partitions=1)
                def change(event, ordinal):
                    if event == "before_commit":
                        (folder / "account.sqlite").rename(Path(parent) / "retained.sqlite")
                        (folder / "account.sqlite").write_bytes(b"replacement must stay untouched")
                with self.assertRaisesRegex(K.ReconstructionContractError, "account.sqlite identity changed"):
                    runner.run(fault_hook=change)
                self.assertEqual(runner.metrics["counters"]["partitions_committed"], 1)
                self.assertEqual((folder / "account.sqlite").read_bytes(), b"replacement must stay untouched")

    def test_symlink_owned_file_is_rejected_without_following(self):
        for name in ("account.sqlite", "writer.lock"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as parent:
                folder = Path(parent) / "owned"; folder.mkdir()
                target = Path(parent) / "outside"; target.write_bytes(b"unrelated")
                (folder / name).symlink_to(target)
                source, contract, limits, decoders = setup()
                with self.assertRaises((OSError, K.ReconstructionContractError)):
                    R.ReconstructionRunner(folder, contract, limits, source, decoders)
                self.assertEqual(target.read_bytes(), b"unrelated")

    def test_manifest_order_and_production_scope_fail_closed(self):
        source, contract, limits, decoders = setup()
        with self.assertRaises(K.ReconstructionContractError):
            replace(contract, scope="real_development")
        with self.assertRaises(K.ReconstructionContractError):
            replace(contract, accounts=(contract.accounts[0],))
        with tempfile.TemporaryDirectory() as folder:
            original = source.manifest
            source.manifest = lambda: iter(reversed(list(original())))
            with self.assertRaisesRegex(K.ReconstructionContractError, "manifest ordinal"):
                R.ReconstructionRunner(folder, contract, limits, source, decoders)

    def test_partition_and_external_group_replay_use_indexed_queries(self):
        with tempfile.TemporaryDirectory() as folder:
            source, contract, limits, decoders = setup()
            with R.ReconstructionRunner(folder, contract, limits, source, decoders) as runner:
                runner.run()
                plan = runner.db.execute("EXPLAIN QUERY PLAN SELECT payload FROM images WHERE partition_id=1 ORDER BY ordinal").fetchall()
                self.assertTrue(any("images_partition" in row[-1] for row in plan))
                plan = runner.db.execute("EXPLAIN QUERY PLAN SELECT state,sha FROM contributions WHERE account='mass_a' AND kind=1 AND name='capture' AND value='c0' ORDER BY partition_id").fetchall()
                self.assertTrue(any("contributions_key" in row[-1] for row in plan))
                self.assertFalse(any("TEMP B-TREE" in row[-1] for row in plan))


if __name__ == "__main__":
    unittest.main()
