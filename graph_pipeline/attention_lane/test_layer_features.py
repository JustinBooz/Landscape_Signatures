"""Check layer identity, support and pooling without weights or a GPU."""
from contextlib import nullcontext
import hashlib
from types import SimpleNamespace
import unittest

import numpy as np

if __package__:
    from .layer_features import measure
else:
    from layer_features import measure


LAYERS = (6, 12, 18, 24)
MODEL = {key + "_sha256": hashlib.sha256(key.encode()).hexdigest()
         for key in ("backbone", "head")}


class Tensor:
    def __init__(self, x):
        self.x = x

    def __getitem__(self, index):
        return Tensor(self.x[index])

    def to(self, device):
        if device != "cpu":
            raise AssertionError("Unexpected device")
        return self

    def detach(self):
        return self

    cpu = float = detach

    def numpy(self):
        return self.x


class Tower:
    device = "cpu"
    torch = SimpleNamespace(from_numpy=Tensor, no_grad=nullcontext)

    def __init__(self):
        self.layers = list(LAYERS)
        self.blocks0 = [layer - 1 for layer in self.layers]
        self.provenance = {"dinotxt": dict(MODEL)}
        self.tokens = {}
        for layer in LAYERS:
            # Distinct layers and positions, with one broadcast vector per patch.
            x = np.arange(1089, dtype=np.float32)[None, :, None] + layer * 2048
            self.tokens[layer] = Tensor(np.broadcast_to(x, (1, 1089, 1024)))
        self.errors = dict.fromkeys(LAYERS, 1e-6)
        self.raw = self.tokens[24]
        self.calls = []

    def forward(self, x, check=False):
        self.calls.append((x.numpy(), check))
        return dict(tokens=self.tokens, pt_raw=self.raw, hook_rel_err=self.errors,
                    l24_tokens_vs_pt_raw_maxabs=0.0)


def counts(labels):
    return np.array([np.bincount(row[row != 255], minlength=8)
                     for row in labels], dtype=np.uint16)


class LayerFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.tower = Tower()
        self.image = np.arange(3 * 518 * 518, dtype=np.uint8).reshape(3, 518, 518)
        labels = np.full((4, 1089), 255, np.uint8)
        # The same patch support, but different assignments at every layer.
        patches = [0, 1, 9, 27, 35, 50, 87, 120, 605, 1088]
        for i in range(4):
            labels[i, patches] = np.roll([0, 0, 1, 1, 2, 3, 4, 4, 6, 7], i)
        self.kw = dict(pixel_sha256=hashlib.sha256(self.image.tobytes()).hexdigest(),
                       dinotxt=dict(MODEL), labels=labels, cnt=counts(labels))

    def run_measure(self, **changes):
        return measure(self.tower, self.image, **{**self.kw, **changes})

    def test_part_means_use_each_blocks_own_tokens_and_labels(self):
        out = self.run_measure()
        self.assertNotIn("tokens", out)
        self.assertEqual(len(self.tower.calls), 1)
        batch, checked = self.tower.calls[0]
        np.testing.assert_array_equal(batch, self.image[None])
        self.assertTrue(checked)
        np.testing.assert_array_equal(out["layers"], LAYERS)
        np.testing.assert_array_equal(out["counts"], self.kw["cnt"])
        np.testing.assert_array_equal(out["valid"], self.kw["cnt"] > 0)
        self.assertEqual(out["valid"].dtype, np.bool_)
        means = out["part_means"]
        self.assertEqual(means.shape, (4, 8, 1024))
        self.assertEqual(means.dtype, np.float32)
        for i, layer in enumerate(LAYERS):
            for part in range(8):
                patches = np.flatnonzero(self.kw["labels"][i] == part)
                if len(patches):
                    expected = layer * 2048 + patches.mean()
                    np.testing.assert_array_equal(means[i, part], expected)
                else:
                    self.assertTrue(np.isnan(means[i, part]).all())

    def test_dense_tokens_only_on_request(self):
        tokens = self.run_measure(include_tokens=True)["tokens"]
        self.assertEqual(tokens.shape, (4, 1089, 1024))
        self.assertEqual(tokens.dtype, np.float32)
        for i, layer in enumerate(LAYERS):
            np.testing.assert_array_equal(tokens[i], self.tower.tokens[layer].numpy()[0])

    def test_wrong_image_or_model(self):
        with self.assertRaises(ValueError):
            self.run_measure(pixel_sha256="b" * 64)
        for key in MODEL:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.run_measure(dinotxt={**MODEL, key: "e" * 64})
        bad = {"backbone_sha256": "invalid", "head_sha256": MODEL["head_sha256"]}
        self.tower.provenance["dinotxt"] = bad
        with self.assertRaises(ValueError):
            self.run_measure(dinotxt=dict(bad))

    def test_invalid_membership_or_counts(self):
        wrong = self.kw["cnt"].copy()
        wrong[2, 0] += 1
        with self.assertRaises(ValueError):
            self.run_measure(cnt=wrong)
        wrong = self.kw["labels"].copy()
        wrong[0, 0] = 8
        with self.assertRaises(ValueError):
            self.run_measure(labels=wrong)
        shifted = self.kw["labels"].copy()
        shifted[1, [0, 2]] = shifted[1, [2, 0]]
        with self.assertRaises(ValueError):
            self.run_measure(labels=shifted)
        few = self.kw["labels"].copy()
        few[:, 100:] = 255
        with self.assertRaises(ValueError):
            self.run_measure(labels=few, cnt=counts(few))

    def test_hook_verification_and_block_identity(self):
        for err in (1e-4, float("nan"), None):
            self.tower.errors[12] = err
            with self.subTest(err=err), self.assertRaises(ValueError):
                self.run_measure()
        self.tower.errors[12] = 1e-6
        self.tower.blocks0[0] = 6
        with self.assertRaises(ValueError):
            self.run_measure()

    def test_raw_final_mismatch_even_when_reported_error_is_zero(self):
        self.tower.raw = self.tower.tokens[18]
        with self.assertRaises(ValueError):
            self.run_measure()


if __name__ == "__main__":
    unittest.main()
