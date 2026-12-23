"""CPU-only checks of selected attention rows, including the five prefix tokens."""

import hashlib
import unittest
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np

if __package__:
    from .layer_features import measure
    from .test_layer_features import LAYERS, MODEL, Tensor, Tower, counts
else:
    from layer_features import measure
    from test_layer_features import LAYERS, MODEL, Tensor, Tower, counts


class QK(Tensor):
    @property
    def shape(self):
        return self.x.shape

    def __getitem__(self, index):
        # Torch keeps the head axis before the advanced query-row index.
        if isinstance(index, tuple):
            return QK(self.x[index[0]][index[1:]])
        return QK(self.x[index])

    def transpose(self, first, second):
        return QK(self.x.swapaxes(first, second))

    def __matmul__(self, other):
        return self.x @ other.x


def softmax(x, dim):
    weights = np.exp(x - x.max(axis=dim, keepdims=True))
    return Tensor(weights / weights.sum(axis=dim, keepdims=True))


class AttentionTower(Tower):
    torch = SimpleNamespace(from_numpy=Tensor, no_grad=nullcontext, softmax=softmax)
    fp32_matmul = staticmethod(nullcontext)

    def __init__(self):
        super().__init__()
        self.scale = {5: 0.125, 11: 0.25, 17: 0.5, 23: 1.0}
        self.q = np.zeros((1, 16, 1094, 64), dtype=np.float32)
        self.k = np.zeros_like(self.q)
        self.q[0, :, 0, 0] = 1  # CLS
        self.q[0, :, 5, 0] = -2  # patch 0
        self.q[0, :, 1093, 0] = 3  # patch 1088
        self.k[0, :, 0, 0] = -1
        self.k[0, :, 1:5, 0] = 0.5
        self.k[0, :, 5, 0] = np.arange(1, 17) / 8
        self.k[0, :, -1, 0] = 1.25

    def forward(self, x, check=False):
        result = super().forward(x, check)
        result["qk"] = {layer: (QK(self.q), QK(self.k)) for layer in LAYERS}
        return result


class AttentionQueryTests(unittest.TestCase):
    def setUp(self):
        self.tower = AttentionTower()
        self.image = np.zeros((3, 518, 518), dtype=np.uint8)
        labels = np.full((4, 1089), 255, np.uint8)
        labels[:, :8] = np.arange(8)
        self.kw = {
            "pixel_sha256": hashlib.sha256(self.image.tobytes()).hexdigest(),
            "dinotxt": MODEL,
            "labels": labels,
            "cnt": counts(labels),
        }

    def test_selected_heads_include_registers_and_excluded_patch_keys(self):
        queries = (np.int32(1088), -1, 0)
        result = measure(self.tower, self.image, attention_queries=queries, **self.kw)
        np.testing.assert_array_equal(result["attention_query_ids"], queries)
        actual = result["attention"]
        self.assertEqual(actual.shape, (4, 16, 3, 1094))
        np.testing.assert_allclose(actual.sum(-1), 1, atol=1e-6)
        # Independent scalar scores, ordered by requested query, with all keys.
        for i, scale in enumerate((0.125, 0.25, 0.5, 1.0)):
            for head in range(16):
                keys = np.array([-1, *([0.5] * 4), (head + 1) / 8, *([0] * 1087), 1.25])
                weights = np.exp(np.outer([3, 1, -2], keys) * scale)
                expected = weights / weights.sum(axis=1, keepdims=True)
                np.testing.assert_allclose(actual[i, head], expected, rtol=2e-6)

    def test_reject_invalid_queries_before_forward(self):
        for ids in (
            (-2,),
            (1089,),
            (0, 0),
            (True,),
            (np.bool_(False),),
            (0.0,),
            range(17),
        ):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                measure(self.tower, self.image, attention_queries=ids, **self.kw)
        self.assertFalse(self.tower.calls)

    def test_optional_and_invalid_attention(self):
        self.tower.k[0, 1, 2, 0] = np.nan
        result = measure(self.tower, self.image, **self.kw)
        self.assertNotIn("attention", result)
        with self.assertRaises(ValueError):
            measure(self.tower, self.image, attention_queries=(-1,), **self.kw)
        self.tower.k[0, 1, 2, 0] = 0.5
        self.tower.k = self.tower.k[:, :, :-1]
        with self.assertRaises(ValueError):
            measure(self.tower, self.image, attention_queries=(0,), **self.kw)


if __name__ == "__main__":
    unittest.main()
