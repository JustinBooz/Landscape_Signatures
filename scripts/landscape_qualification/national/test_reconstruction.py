"""Independent finite numerical oracles; never open real data or use a GPU."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse

from scripts.landscape_qualification.national.reconstruction import (
    AccountBinding, KeyedAccount, ProductionDecoder, ReconstructionContractError,
    WeightedMoments, image_dispositions, region_target, scene_target,
)


def binding(family="region", **changes):
    b = AccountBinding(family, "dense:test", "codes:test", "dictionary:test", "mask:test",
                       "q_int8_scale_fp16_l2_fp32_epsilon_1e-6" if family == "region"
                       else "stored_l2_fp16_promote_fp32", "synthetic_population:test",
                       "explicit_row_mass:test", "source,capture:test", "include_present_zero")
    return replace(b, **changes)


def direct(x, y, w):
    """Independent high-precision direct calculation, no online formulas."""
    x, y, w = (np.asarray(z, np.longdouble) for z in (x, y, w))
    e = x - y
    mass = w.sum()
    out = {}
    for name, v in (("x", x), ("y", y), ("e", e)):
        mean = np.average(v, weights=w, axis=0)
        out["mean_" + name] = mean
        out["m2_" + name] = ((v - mean)**2 * w[:, None]).sum(0)
        out["raw_" + name] = (v**2 * w[:, None]).sum()
    out["cross_ye"] = ((y - out["mean_y"]) * (e - out["mean_e"]) * w[:, None]).sum(0)
    out["mass"] = mass
    return out


class TargetAndDecoderTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261223)
        self.w = self.rng.normal(size=(11, 7)).astype(np.float32)
        self.b = np.array([.1, -.8, .4, .9, -.3, .2, 1.5], np.float32)
        self.ptr = np.array([0, 3, 3, 5, 6], np.int64)
        self.ids = np.array([4, 0, 7, 2, 8, 1], np.uint16)
        self.values = np.array([.23, 1.7, .9, 0, 0, .1], np.float16)

    def test_decoder_against_dense_float64_with_bias_and_zero_codes(self):
        model = ProductionDecoder(self.w, self.b, binding())
        got, zero = model.decode(self.ptr, self.ids, self.values, binding=binding())
        dense = np.zeros((4, 11), np.float64)
        dense[0, [4, 0, 7]] = self.values[:3]
        dense[3, 1] = self.values[-1]
        expected = dense @ self.w.astype(np.float64) + self.b.astype(np.float64)
        np.testing.assert_allclose(got, expected, rtol=3e-7, atol=2e-7)
        np.testing.assert_array_equal(zero, [False, True, True, False])
        np.testing.assert_array_equal(got[1], self.b)
        np.testing.assert_array_equal(got[2], self.b)

    def test_scene_original_float32_codes_not_downcast(self):
        values = self.values.astype(np.float32)
        values[0] += np.float32(1e-5)
        model = ProductionDecoder(self.w, self.b, binding("scene"))
        got, _ = model.decode(self.ptr, self.ids, values, binding=binding("scene"))
        reference = sparse.csr_matrix((values, self.ids, self.ptr), shape=(4, 11)).toarray() @ self.w + self.b
        np.testing.assert_allclose(got, reference, atol=4e-7)
        with self.assertRaises(ReconstructionContractError):
            model.decode(self.ptr, self.ids, values.astype(np.float16), binding=binding("scene"))

    def test_decoder_owned_copy_content_binding_and_changed_generation(self):
        model = ProductionDecoder(self.w, self.b, binding())
        digest = model.digest
        self.w[:] = 0; self.b[:] = 0
        self.assertTrue(np.any(model.weights)); self.assertTrue(np.any(model.bias))
        self.assertEqual(model.digest, digest)
        altered = ProductionDecoder(self.w, self.b, binding())
        self.assertNotEqual(model.digest, altered.digest)
        with self.assertRaises(ReconstructionContractError):
            model.decode(self.ptr, self.ids, self.values, binding=binding(sparse_generation="changed"))

    def test_decoder_rejects_corruption_and_unbounded_requests(self):
        model = ProductionDecoder(self.w, self.b, binding(), max_rows=4, max_nnz=6)
        cases = [([0, 3, 2, 5, 6], self.ids, self.values),
                 (self.ptr, [4, 4, 7, 2, 8, 1], self.values),
                 (self.ptr, [4, -1, 7, 2, 8, 1], self.values),
                 (self.ptr, [4, 11, 7, 2, 8, 1], self.values),
                 (self.ptr, self.ids, np.array([1, 2, np.nan, 3, 4, 5], np.float16)),
                 (self.ptr, self.ids, np.array([1, 2, -1, 3, 4, 5], np.float16)),
                 ([0, 0, 0, 0, 0, 0], np.array([], np.int64), np.array([], np.float16))]
        for ptr, ids, values in cases:
            with self.subTest(ptr=ptr, ids=ids), self.assertRaises(ReconstructionContractError):
                model.decode(np.array(ptr), np.array(ids), values, binding=binding())

    def test_quantized_target_matches_producer_float32_not_rounded_norm(self):
        q = self.rng.integers(-127, 128, size=(8, 7), dtype=np.int8)
        scale = np.array([.1, .3, .01, 1.5, 0, 6e-8, .9, .7], np.float16)
        got, norms = region_target(q, scale)
        raw = q.astype(np.float32) * scale.astype(np.float32)[:, None]
        expected = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(norms, np.linalg.norm(raw, axis=1))
        self.assertTrue(np.any(norms != norms.astype(np.float16).astype(np.float32)))
        np.testing.assert_array_equal(got[4], 0)
        self.assertLess(np.linalg.norm(got[5]), 1.01)

    def test_scene_no_second_normalization(self):
        x = np.array([[.707, .707], [0, 0]], np.float16)
        got = scene_target(x)
        np.testing.assert_array_equal(got, x.astype(np.float32))
        self.assertNotEqual(float(np.linalg.norm(got[0])), 1)
        for source in (x.astype(np.float32), np.full((2, 2), np.nan, np.float16)):
            with self.assertRaises(ReconstructionContractError):
                scene_target(source)

    def test_missing_mask_and_zero_codes_are_distinct(self):
        x = np.array([[1, 0], [1, 1], [np.nan, np.nan], [0, 0], [1, 0]])
        eligible, counts = image_dispositions(retained=np.array([1, 0, 1, 1, 1], bool),
            input_present=np.array([1, 1, 0, 1, 1], bool), target=x,
            zero_code=np.array([1, 0, 1, 1, 0], bool), binding=binding(zero_target_policy="exclude_zero_for_direction_only"))
        np.testing.assert_array_equal(eligible, [True, False, False, False, True])
        self.assertEqual(counts, dict(total_slots=5, masked=1, missing_input=1,
            retained_missing=1, retained_zero_target=1, excluded_zero_target=1, eligible=2, eligible_zero_code=1))
        with self.assertRaises(ReconstructionContractError):
            image_dispositions(retained=np.ones(5, bool), input_present=np.ones(5, bool),
                               target=x, zero_code=np.zeros(5, bool), binding=binding())


    def test_zero_target_policy_is_required_and_bias_error_is_retained(self):
        with self.assertRaises(TypeError):
            AccountBinding(**{k: v for k, v in vars(binding()).items() if k != "zero_target_policy"})
        with self.assertRaises(ReconstructionContractError):
            binding(zero_target_policy="automatic")
        for policy, eligible_count, excluded_count in (("include_present_zero", 1, 0),
                                                       ("exclude_zero_for_direction_only", 0, 1)):
            b = binding(zero_target_policy=policy)
            decoder = ProductionDecoder(self.w, self.b, b)
            y, zero = decoder.decode(np.array([0, 0]), np.array([], np.int64),
                                      np.array([], np.float16), binding=b)
            x = np.zeros_like(y)
            eligible, counts = image_dispositions(retained=np.ones(1, bool), input_present=np.ones(1, bool),
                                                  target=x, zero_code=zero, binding=b)
            self.assertEqual(counts["retained_zero_target"], 1)
            self.assertEqual(counts["excluded_zero_target"], excluded_count)
            account = KeyedAccount(b, decoder.digest, 7, [])
            row = account.add_image(0, "zero-input", x, y, np.ones(1), eligible, counts, {},
                                    binding=b, decoder_digest=decoder.digest)
            self.assertEqual(row["positive_weight_rows"], eligible_count)
            expected = float(np.dot(self.b.astype(np.float64), self.b.astype(np.float64))) if eligible_count else 0.
            self.assertAlmostEqual(row["raw_e_energy"], expected, places=13)
            self.assertIsNone(row["reconstruction_sse_over_centered_x"])

    def test_over_budget_row_is_rejected_whole_and_can_be_rebudgeted(self):
        tight = ProductionDecoder(self.w, self.b, binding(), max_nnz_per_row=2)
        with self.assertRaisesRegex(ReconstructionContractError, "configured memory budget"):
            tight.decode(self.ptr, self.ids, self.values, binding=binding())
        admitted = ProductionDecoder(self.w, self.b, binding(), max_nnz_per_row=3)
        got, _ = admitted.decode(self.ptr, self.ids, self.values, binding=binding())
        self.assertEqual(len(got), 4)


class MomentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.x = rng.normal(size=(103, 7)) + np.arange(7) * 1.7
        # Non-orthogonal residual with nonzero mean deliberately defeats an additive variance waterfall.
        self.y = self.x * .6 + rng.normal(size=self.x.shape) * .1 + .7
        self.w = rng.uniform(.1, 2, 103); self.w[::11] = 0

    def assertOracle(self, moment, x=None, y=None, w=None, *, rtol=1e-12, atol=2e-12):
        oracle = direct(self.x if x is None else x, self.y if y is None else y, self.w if w is None else w)
        for name in WeightedMoments.fields:
            np.testing.assert_allclose(getattr(moment, name), np.asarray(oracle[name], np.float64), rtol=rtol, atol=atol)
        scalars = moment.scalars()
        for name in ("x", "y", "e"):
            self.assertAlmostEqual(scalars["raw_" + name + "_energy"], float(oracle["raw_" + name]), delta=1e-9)
        self.assertAlmostEqual(scalars["centered_identity_error"], 0, delta=1e-9)

    def test_weighted_diagonal_and_raw_energy_match_direct_oracle(self):
        moment = WeightedMoments.from_rows(self.x, self.y, self.w)
        self.assertOracle(moment)
        self.assertGreater(abs(moment.cross_ye.sum()), 10)
        self.assertNotAlmostEqual(moment.scalars()["centered_residual_fraction"],
                                  moment.scalars()["reconstruction_sse_over_centered_x"])

    def test_uneven_merge_tree_and_serialization_match_oracle(self):
        chunks = [np.arange(a, min(a+11, len(self.x))) for a in range(0, len(self.x), 11)]
        partials = [WeightedMoments.from_rows(self.x[i], self.y[i], self.w[i]) for i in chunks]
        result = WeightedMoments(7)
        for part in partials[::-1]:
            result.merge(WeightedMoments.from_state(json.loads(json.dumps(part.state()))))
        self.assertOracle(result)
        self.assertEqual(result.n, int((self.w > 0).sum()))
        self.assertAlmostEqual(result.weight2, float(np.dot(self.w, self.w)))

    def test_large_common_offset_is_stable(self):
        x = 1e9 + self.x / 100
        y = 1e9 + self.y / 100
        moment = WeightedMoments.from_rows(x, y, self.w)
        reference = direct(x, y, self.w)
        for name in ("m2_x", "m2_y", "m2_e", "cross_ye"):
            np.testing.assert_allclose(getattr(moment, name), reference[name], rtol=1e-10, atol=1e-13)
        # A raw-second-moment subtraction would lose the entire ~0.01 energy here.
        naive = np.sum(x*x*self.w[:, None], axis=0) - np.sum(x*self.w[:, None], axis=0)**2/self.w.sum()
        self.assertGreater(np.max(abs(naive - moment.m2_x)), 1)

    def test_constant_target_undefined_ratio_and_zero_code_bias(self):
        x = np.tile([1., 2.], (5, 1)); y = np.tile([.2, -.3], (5, 1))
        moment = WeightedMoments.from_rows(x, y, np.ones(5))
        self.assertIsNone(moment.scalars()["centered_residual_fraction"])
        self.assertIsNone(moment.scalars()["reconstruction_sse_over_centered_x"])
        self.assertEqual(moment.scalars()["centered_e_energy"], 0)
        self.assertGreater(moment.scalars()["raw_e_energy"], 0)

    def test_empty_zero_weight_invalid_weight_and_repeated_merge(self):
        empty = WeightedMoments.from_rows(self.x, self.y, np.zeros(103))
        self.assertEqual(empty.n, 0)
        result = WeightedMoments.from_rows(self.x, self.y, self.w)
        before = result.state(); result.merge(empty)
        self.assertEqual(result.state(), before)
        for value in (-1., np.nan, np.inf):
            w = self.w.copy(); w[0] = value
            with self.assertRaises(ReconstructionContractError):
                WeightedMoments.from_rows(self.x, self.y, w)
        self.assertOracle(result)


class KeyedAndResumeTests(unittest.TestCase):
    def setUp(self):
        self.binding, self.digest = binding(), "a" * 64
        rng = np.random.default_rng(33)
        self.x = rng.normal(size=(5, 4, 3))
        self.y = self.x * .5 + .2
        self.weights = np.array([[1, 1, 2, 0], [1, 0, 0, 0], [2, 1, 1, 1], [1, 1, 1, 1], [1, 2, 3, 1.]])
        self.account = KeyedAccount(self.binding, self.digest, 3, ["source", "capture"])

    def add(self, account, i, **overrides):
        args = dict(ordinal=i, image_uid=f"synthetic:{i}", x=self.x[i], y=self.y[i], weights=self.weights[i],
            eligible=np.ones(4, bool), counts=dict(total_slots=4, masked=0, missing_input=0,
                retained_missing=0, retained_zero_target=0, excluded_zero_target=0, eligible=4, eligible_zero_code=0),
            keys=dict(source="a" if i % 2 else "b", capture=f"c{i // 2}"),
            binding=self.binding, decoder_digest=self.digest)
        args.update(overrides)
        return account.add_image(**args)

    def test_per_image_scalar_and_fixed_group_vector_aggregation(self):
        for i in range(5):
            row = self.add(self.account, i)
            expected = direct(self.x[i], self.y[i], self.weights[i])
            self.assertAlmostEqual(row["raw_e_energy"], float(expected["raw_e"]), places=12)
        for name, value in self.account.groups:
            selected = [i for i in range(5) if ("a" if i % 2 else "b") == value] if name == "source" else [i for i in range(5) if f"c{i // 2}" == value]
            expected = direct(self.x[selected].reshape(-1, 3), self.y[selected].reshape(-1, 3), self.weights[selected].ravel())
            for field in WeightedMoments.fields:
                np.testing.assert_allclose(getattr(self.account.groups[(name, value)], field), expected[field], atol=2e-14)
        expected = direct(self.x.reshape(-1, 3), self.y.reshape(-1, 3), self.weights.ravel())
        np.testing.assert_allclose(self.account.total.m2_e, expected["m2_e"], atol=1e-14)

    def test_interrupted_resume_equal_uninterrupted_and_binding_rejection(self):
        whole = KeyedAccount(self.binding, self.digest, 3, ["source", "capture"])
        for i in range(5): self.add(whole, i)
        for i in range(2): self.add(self.account, i)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            self.account.save(path)
            restored = KeyedAccount.load(path, binding=self.binding, decoder_digest=self.digest)
            for i in range(2, 5): self.add(restored, i)
            self.assertEqual(restored.state(), whole.state())
            for b, d in ((binding(mask_generation="new mask"), self.digest),
                         (binding(zero_target_policy="exclude_zero_for_direction_only"), self.digest),
                         (self.binding, "b" * 64)):
                with self.assertRaises(ReconstructionContractError):
                    KeyedAccount.load(path, binding=b, decoder_digest=d)
            data = json.loads(path.read_text()); data["payload"]["next_ordinal"] = 99
            path.write_text(json.dumps(data))
            with self.assertRaises(ReconstructionContractError):
                KeyedAccount.load(path, binding=self.binding, decoder_digest=self.digest)

    def test_invalid_image_does_not_modify_account_and_duplicate_rejected(self):
        before = self.account.state()
        for overrides in (dict(ordinal=1), dict(keys={"source": "a"}), dict(decoder_digest="b" * 64),
                          dict(binding=binding(weight_policy="different")), dict(weights=np.full(4, -1)),
                          dict(eligible=np.array([1, 1, 1, 1], np.int8))):
            with self.assertRaises(ReconstructionContractError): self.add(self.account, 0, **overrides)
            self.assertEqual(self.account.state(), before)
        self.add(self.account, 0)
        with self.assertRaises(ReconstructionContractError): self.add(self.account, 0)

    def test_group_budget_fails_before_unbounded_growth(self):
        account = KeyedAccount(self.binding, self.digest, 3, ["source", "capture"], max_groups=2)
        self.add(account, 0)
        before = account.state()
        with self.assertRaises(ReconstructionContractError): self.add(account, 1)
        self.assertEqual(account.state(), before)

    def test_excluded_slots_never_enter_moments_even_with_placeholders(self):
        x = self.x[0].copy(); y = self.y[0].copy(); x[1:] = y[1:] = np.nan
        counts = dict(total_slots=4, masked=1, missing_input=2, retained_missing=2,
                      retained_zero_target=0, excluded_zero_target=0, eligible=1, eligible_zero_code=1)
        row = self.add(self.account, 0, x=x, y=y, eligible=np.array([1, 0, 0, 0], bool), counts=counts)
        self.assertEqual(row["positive_weight_rows"], 1)
        self.assertEqual(self.account.dispositions["missing_input"], 2)
        self.assertEqual(self.account.total.n, 1)


if __name__ == "__main__":
    unittest.main()
