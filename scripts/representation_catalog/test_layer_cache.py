"""CPU-only checks of a single image's layer export and its receipt."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.representation_catalog.layer_cache import layer_identity, read_layers


class LayerCacheTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.data = self.path / "57.npz"
        self.receipt = self.path / "57.receipt.json"
        self.row = dict(global_index=57, image_uid="u", pixel_sha256="a" * 64,
                        source_receipt_sha256="d" * 64)
        model = dict(backbone_sha256="c" * 64, head_sha256="e" * 64)
        provenance = dict(sha256="b" * 64, dependencies={"models": {"dinotxt": model}})
        counts = np.tile(np.arange(8, dtype=np.uint16), (4, 1))
        self.attention = dict(metadata={"provenance": provenance}, arrays={"cnt": counts})
        self.binding = dict(identity=self.row, attention_sha256="b" * 64, dinotxt=model)
        means = np.arange(4 * 8 * 1024, dtype=np.float32).reshape(4, 8, 1024)
        means[counts == 0] = np.nan
        self.arrays = dict(layers=np.array([6, 12, 18, 24], np.int16), part_means=means,
                           counts=counts.copy(), valid=counts > 0, hook_rel_err=np.zeros(4),
                           attention_query_ids=np.array([-1, 0, 544], np.int16),
                           attention=np.full((4, 16, 3, 1094), 1 / 1094, np.float32))

    def write(self, **changes):
        arrays = {**self.arrays, **changes}
        np.savez_compressed(self.data, **arrays)
        receipt = dict(complete=True, binding=self.binding, bytes=self.data.stat().st_size,
                       sha256=sha256(self.data.read_bytes()).hexdigest(),
                       checks=dict(layer24_quantization_parity=True, earlier_layers_distinct=[True] * 3),
                       arrays={k: dict(array=k, shape=list(v.shape), dtype=str(v.dtype))
                               for k, v in arrays.items()})
        self.receipt.write_text(json.dumps(receipt), encoding="utf-8")
        return receipt

    def test_missing_and_verified(self):
        for path in (None, self.path):
            self.assertIsNone(layer_identity(path, self.row))
            result = read_layers(path, self.row, self.attention)
            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(result["arrays"], {})
        self.write()
        self.assertIsNotNone(layer_identity(self.path, self.row))
        result = read_layers(self.path, self.row, self.attention)
        self.assertEqual(result["status"], "available")
        for k, v in self.arrays.items():
            np.testing.assert_array_equal(result["arrays"][k], v)

    def test_partial_or_changed_payload(self):
        for missing in (self.data, self.receipt):
            self.write()
            missing.unlink()
            with self.subTest(missing=missing.name), self.assertRaises(ValueError):
                read_layers(self.path, self.row, self.attention)
        self.write()
        payload = bytearray(self.data.read_bytes())
        payload[20] ^= 1
        self.data.write_bytes(payload)
        with self.assertRaises(ValueError):
            read_layers(self.path, self.row, self.attention)

    def test_binding_and_checks(self):
        self.write()
        for key in ("image_uid", "pixel_sha256", "source_receipt_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_layers(self.path, dict(self.row, **{key: "f" * 64}), self.attention)
        for section, key, value in (
            ("binding", "attention_sha256", "f" * 64),
            ("binding", "dinotxt", dict(self.binding["dinotxt"], head_sha256="f" * 64)),
            ("checks", "layer24_quantization_parity", False),
            ("checks", "earlier_layers_distinct", [True, False, True]),
        ):
            receipt = self.write()
            receipt[section] = dict(receipt[section], **{key: value})
            self.receipt.write_text(json.dumps(receipt), encoding="utf-8")
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_layers(self.path, self.row, self.attention)

    def test_corrupt_arrays_even_with_matching_receipt(self):
        a = self.arrays
        for key, value in (("part_means", a["part_means"][:, :, :-1]),
                           ("valid", ~a["valid"]), ("counts", a["counts"][:, [0, 2, 1, 3, 4, 5, 6, 7]]),
                           ("attention", a["attention"] * 0.5), ("hook_rel_err", np.ones(4))):
            self.write(**{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_layers(self.path, self.row, self.attention)


if __name__ == "__main__":
    unittest.main()
