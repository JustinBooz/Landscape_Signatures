"""Validate native-worker receipts without loading weights or CUDA."""
import copy
import hashlib
import unittest

import numpy as np

import new_images_native7b as N


class Receipts(unittest.TestCase):
    def fixture(self):
        v = np.zeros(4096, np.float32); v[0] = 1
        binding = dict(source_sha256={"native7b_worker.py": "worker", "native7b_query.py": "query"},
                       weights_identity=dict(path="frozen", size=123, mtime_ns=456), card_uuid="GPU-test")
        view = dict(input_sha256="input")
        doc = dict(schema="candidate-upload-native7b-v1", contract=N.CONTRACT, dim=4096,
                   input_sha256="input", worker_sha256="worker", query_code_sha256="query",
                   weights_identity=binding["weights_identity"], device="cuda", admission=dict(uuid="GPU-test"),
                   vector=v.tolist(), vector_sha256=hashlib.sha256(v.tobytes()).hexdigest())
        return doc, view, binding

    def test_valid_and_corrupt_vectors(self):
        d, v, b = self.fixture()
        self.assertEqual(N.validate(d, v, b).shape, (4096,))
        d["vector"][0] = 2
        with self.assertRaisesRegex(ValueError, "invalid normalized"):
            N.validate(d, v, b)

    def test_input_and_card_must_match(self):
        d, v, b = self.fixture()
        d["input_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "identity"):
            N.validate(d, v, b)
        d, v, b = self.fixture(); d["admission"]["uuid"] = "other-card"
        with self.assertRaisesRegex(ValueError, "another GPU"):
            N.validate(d, v, b)


if __name__ == "__main__":
    unittest.main()
