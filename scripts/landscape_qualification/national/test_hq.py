"""Independent small known answers and failures; no empirical data access."""
import dataclasses
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.landscape_qualification.national.hq import (
    FrozenHQTransform, TransformBinding, arrays_digest, single_rounding_bound,
)


def binding(V, mean, **kwargs):
    fields = dict(generation="synthetic-only", model_id="1" * 64, visual_state_sha256="2" * 64,
                  axes_file_sha256="3" * 64, arrays_sha256=arrays_digest(V, mean), h=1, q=1)
    fields.update(kwargs)
    return TransformBinding(**fields)


class HQTests(unittest.TestCase):
    def setUp(self):
        # Non-symmetric right-angle rotation distinguishes V from V.T.
        self.V = np.array([[0., -1.], [1., 0.]])
        self.mean = np.array([10., -3.])
        self.b = binding(self.V, self.mean)
        self.t = FrozenHQTransform(self.V, self.mean, self.b)

    def test_hand_computed_orientation_offset_and_split(self):
        result = self.t.recover(np.array([[2., -4.], [-1., 5.]]), binding=self.b,
                                storage_kind="inference_float64")
        np.testing.assert_array_equal(result.h[:, 0], [14., 5.])
        np.testing.assert_array_equal(result.q[:, 0], [-1., -4.])
        np.testing.assert_array_equal(result.storage_error_bound_h, 0.)

    def test_cross_family_rotation_not_raw_slice(self):
        c = np.sqrt(.5)
        V = np.array([[c, -c], [c, c]])
        mean = np.array([2., 3.])
        b = binding(V, mean)
        got = FrozenHQTransform(V, mean, b).recover(np.array([[2*c, 0.]]), binding=b,
                                                    storage_kind="inference_float64")
        np.testing.assert_allclose(got.h, [[3.]], rtol=0, atol=1e-14)
        np.testing.assert_allclose(got.q, [[4.]], rtol=0, atol=1e-14)

    def test_zero_variance_coordinate_not_dropped(self):
        # A constant score is not a missing basis column.
        got = self.t.recover(np.zeros((2, 2)), binding=self.b, storage_kind="inference_float64")
        np.testing.assert_array_equal(got.h, [[10.], [10.]])
        np.testing.assert_array_equal(got.q, [[-3.], [-3.]])
        self.assertEqual(self.t.rank, 2)

    def test_arrays_are_owned_and_bound(self):
        self.V[:] = 0
        self.mean[:] = 999
        got = self.t.recover(np.zeros((1, 2)), binding=self.b, storage_kind="inference_float64")
        np.testing.assert_array_equal(got.h, [[10.]])
        with self.assertRaisesRegex(ValueError, "binding"):
            FrozenHQTransform(self.V, self.mean, self.b)

    def test_binding_changes_rejected(self):
        for field, value in (("generation", "other"), ("visual_state_sha256", "4"*64),
                             ("model_id", "5"*64), ("axes_file_sha256", "6"*64),
                             ("arrays_sha256", "7"*64)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "binding"):
                self.t.recover(np.zeros((1, 2)), binding=dataclasses.replace(self.b, **{field: value}),
                               storage_kind="inference_float64")

    def test_whitened_or_geographic_definition_rejected(self):
        for definition in ("whitened", "geographic", "visual_scaled"):
            with self.subTest(definition=definition), self.assertRaises(ValueError):
                dataclasses.replace(self.b, score_definition=definition)

    def test_projection_rank_and_nonorthonormal_rejected(self):
        for V in (np.array([[1., 0.], [0., 0.]]), np.eye(2)*2,
                  np.array([[1., 1.], [0., 1.]])):
            with self.subTest(V=V), self.assertRaisesRegex(ValueError, "rotation"):
                FrozenHQTransform(V, self.mean, binding(V, self.mean))
        with self.assertRaisesRegex(ValueError, "square"):
            FrozenHQTransform(np.ones((2, 1)), self.mean, binding(np.ones((2, 1)), self.mean))

    def test_bad_transform_precision_and_finite_values(self):
        with self.assertRaisesRegex(ValueError, "float64"):
            arrays_digest(self.V.astype(np.float32), self.mean)
        V = self.V.copy(); V[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            FrozenHQTransform(V, self.mean, binding(V, self.mean))
        with self.assertRaises(ValueError):
            FrozenHQTransform(self.V, self.mean, self.b, orthogonality_tolerance=1.)

    def test_bounded_rows_shape_dtype_and_finite(self):
        t = FrozenHQTransform(self.V, self.mean, self.b, max_batch_rows=2)
        for z in (np.zeros(2), np.zeros((3, 2)), np.zeros((0, 2)), np.zeros((1, 1)),
                  np.array([[np.inf, 0.]]), np.zeros((1, 2), np.float32)):
            with self.subTest(shape=z.shape), self.assertRaises(ValueError):
                t.recover(z, binding=self.b, storage_kind="inference_float64")

    def test_fp16_storage_bound_covers_normal_subnormal_and_zero(self):
        exact = np.array([[1.0003, -4.001], [2**-26, -2**-26], [65503., -65001.], [0., 0.]])
        stored = exact.astype(np.float16)
        got = self.t.recover(stored, binding=self.b, storage_kind="view_float16")
        expected = np.column_stack([10-exact[:, 1], -3+exact[:, 0]])
        recovered = np.column_stack([got.h, got.q])
        bound = np.column_stack([got.storage_error_bound_h, got.storage_error_bound_q])
        self.assertTrue(np.all(np.abs(recovered-expected) <= bound+1e-12))
        self.assertTrue(np.any(np.abs(recovered-expected) > 0))

    def test_fp32_view_single_cast_bound_through_dense_rotation(self):
        # Independent known answer: arbitrary-angle orthogonal rotation and
        # complete FP32 score cast, then error propagation through every axis.
        c, s = np.cos(.37), np.sin(.37)
        V = np.array([[c, -s], [s, c]], dtype=np.float64)
        mean = np.array([2.25, -7.5], dtype=np.float64)
        b = binding(V, mean)
        t = FrozenHQTransform(V, mean, b)
        exact_scores = np.array([[1.00000013, -4.00000031],
                                 [0.33333337, 9.87654321]], dtype=np.float64)
        stored = exact_scores.astype(np.float32)
        got = t.recover(stored, binding=b, storage_kind="view_float32")
        exact_theta = exact_scores @ V.T + mean
        recovered = np.column_stack((got.h[:, 0], got.q[:, 0]))
        propagated = np.column_stack((got.storage_error_bound_h[:, 0],
                                      got.storage_error_bound_q[:, 0]))
        self.assertTrue(np.any(np.abs(recovered - exact_theta) > 0))
        # Both two-term dot products plus their mean additions are rounded.
        # gamma_3 times the absolute expression bounds each evaluation error.
        u64 = np.finfo(np.float64).eps / 2
        gamma3 = 3*u64 / (1-3*u64)
        evaluation_bound = gamma3 * ((np.abs(exact_scores) + np.abs(stored.astype(np.float64)))
                                      @ np.abs(V.T) + 2*np.abs(mean))
        self.assertTrue(np.all(np.abs(recovered - exact_theta) <= propagated + evaluation_bound))
        np.testing.assert_allclose(propagated, single_rounding_bound(stored) @ np.abs(V.T),
                                   rtol=0, atol=0)

    def test_fp32_subnormal_large_and_overflow(self):
        # Identity/zero mean makes this comparison independent of inverse-dot
        # roundoff; both endpoints of the FP32 scale range remain represented.
        V, mean = np.eye(2), np.zeros(2)
        b = binding(V, mean)
        t = FrozenHQTransform(V, mean, b)
        largest = float(np.finfo(np.float32).max)
        exact = np.array([[1e-44, -1e-44], [largest*(1-1e-8), -largest*(1-1e-8)]])
        stored = exact.astype(np.float32)
        got = t.recover(stored, binding=b, storage_kind="view_float32")
        reconstructed = np.concatenate((got.h, got.q), axis=1)
        bound = np.concatenate((got.storage_error_bound_h, got.storage_error_bound_q), axis=1)
        self.assertTrue(np.all(np.abs(reconstructed-exact) <= bound))
        with np.errstate(over="ignore"):
            overflowed = np.array([[2*largest, 0.]]).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "Nonfinite/overflowed"):
            t.recover(overflowed, binding=b, storage_kind="view_float32")

    def test_fp32_view_requires_float32_and_rejects_external_bound(self):
        for scores, bound in ((np.zeros((1, 2), dtype=np.float64), None),
                              (np.zeros((1, 2), dtype=np.float32), np.zeros((1, 2)))):
            with self.subTest(dtype=scores.dtype, external_bound=bound is not None), \
                    self.assertRaises(ValueError):
                self.t.recover(scores, binding=self.b, storage_kind="view_float32",
                               score_error_bound=bound)
        with self.assertRaisesRegex(ValueError, "binding"):
            self.t.recover(np.zeros((1, 2), dtype=np.float32),
                           binding=dataclasses.replace(self.b, generation="different"),
                           storage_kind="view_float32")

    def test_dense_rotation_propagates_error_in_all_coordinates(self):
        c = np.sqrt(.5); V = np.array([[c, -c], [c, c]])
        b = binding(V, self.mean); t = FrozenHQTransform(V, self.mean, b)
        original = np.array([[1.0003, -4.001]])
        got = t.recover(original.astype(np.float16), binding=b, storage_kind="view_float16")
        theta = original @ V.T + self.mean
        err = np.abs(np.concatenate((got.h, got.q), axis=1)-theta)
        self.assertTrue(np.all(err <= np.concatenate((got.storage_error_bound_h, got.storage_error_bound_q), axis=1)))

    def test_capture_cancellation_cannot_use_mean_rounding_bound(self):
        exact_views = np.array([[1000.1, 1.], [-999.9, -1.]])
        rounded = exact_views.astype(np.float16)
        archive_mean = rounded.astype(np.float64).mean(axis=0, keepdims=True).astype(np.float32)
        actual_mean = exact_views.mean(axis=0, keepdims=True)
        self.assertGreater(abs(actual_mean[0, 0]-archive_mean[0, 0]), single_rounding_bound(archive_mean)[0, 0])
        with self.assertRaisesRegex(ValueError, "constituent"):
            self.t.recover(archive_mean, binding=self.b, storage_kind="capture_mean_float32")
        bound = single_rounding_bound(rounded).mean(axis=0, keepdims=True)+single_rounding_bound(archive_mean)
        got = self.t.recover(archive_mean, binding=self.b, storage_kind="capture_mean_float32", score_error_bound=bound)
        err = abs(got.q[0, 0]-(actual_mean[0, 0]-3))
        self.assertLessEqual(err, got.storage_error_bound_q[0, 0])

    def test_invalid_capture_bounds_rejected(self):
        for bound in (np.array([1., 2.]), np.array([[-1., 1.]]), np.array([[np.nan, 1.]])):
            with self.subTest(bound=bound), self.assertRaises(ValueError):
                self.t.recover(np.zeros((1, 2), np.float32), binding=self.b,
                               storage_kind="capture_mean_float32", score_error_bound=bound)

    def test_full_file_binding_on_npz_loader(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"axes.npz"
            np.savez(p, scene_V=self.V, scene_mean=self.mean, scene_scale=np.array([99., 0.]))
            b = dataclasses.replace(self.b, axes_file_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            t = FrozenHQTransform.from_npz(p, b)
            # Saved scale is deliberately irrelevant to the raw transform.
            got = t.recover(np.array([[2., -4.]]), binding=b, storage_kind="inference_float64")
            np.testing.assert_array_equal(got.h, [[14.]])
            with self.assertRaisesRegex(ValueError, "identity"):
                FrozenHQTransform.from_npz(p, self.b)


if __name__ == "__main__":
    unittest.main()
