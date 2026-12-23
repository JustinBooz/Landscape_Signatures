"""Bounded synthetic checks for bank identity, sparse transport and access limits."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from unittest.mock import patch

from scripts.representation_catalog.banks import (
    AccessBudgetExceeded, BankContractError, RepresentationBanks,
)


class BankFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        r = self.root
        self.n, self.dim, self.m = 4, 3, 5
        self.stem = "native__fixture"
        scene = np.arange(self.n * self.dim, dtype=np.float16).reshape(self.n, self.dim)
        scene.tofile(r / "scene.mmap")
        (r / "shape.json").write_text(json.dumps(dict(shape=list(scene.shape), dtype="float16", complete=True)))
        manifest = pa.table(dict(global_index=list(range(self.n)), image_uid=["uid-a", "uid-b", "uid-c", "uid-d"],
                                 sample_key=["a", "b", "c", "d"], image_type=["img"]*4,
                                 embedding_file=[self.stem + ".pt"]*4, row_index_in_file=list(range(self.n))))
        pq.write_table(manifest, r / "manifest.parquet", row_group_size=2)
        self.write_attestation()
        self.scene = sparse.csr_matrix(np.array([[0, .5, 0, 2, 0], [0, 0, 0, 0, 0],
                                                [1, 0, .25, 0, 3], [0, 1, 0, 0, 0]], np.float32))
        sparse.save_npz(r / "scene.npz", self.scene)
        W = torch.arange(self.m * self.dim, dtype=torch.float32).reshape(self.m, self.dim) / 10
        b = torch.tensor([.2, -.1, .3], dtype=torch.float32)
        torch.save(dict(params=dict(W_dec=W, b_dec=b)), r / "scene.pt")
        np.save(r / "atoms.npy", W.numpy())
        np.save(r / "region_atoms.npy", W.numpy().astype(np.float16))
        torch.save(dict(W_dec=W, b_dec=b), r / "region.pt")
        (r / "index.json").write_text(json.dumps({self.stem: str(r)}))
        q = torch.arange(self.n * 64 * self.dim).remainder(127).to(torch.int8).reshape(self.n, 64, self.dim)
        scale = torch.full((self.n, 64), .03125, dtype=torch.float16)
        contract = "vitl-patch8x8-int8-maxabs-v1"
        torch.save(dict(q=q, scale=scale, contract=contract,
                        sample_keys=["a", "b", "c", "d"], image_type=["img"]*4),
                   r / (self.stem + ".vitl.patch8x8_1024.pt"))
        (r / (self.stem + ".vitl.rows.json")).write_text(json.dumps(dict(rows=4, contract=contract, missing_rows=[])))
        ptr = np.arange(self.n * 64 + 1, dtype=np.int64)
        ids = np.arange(self.n * 64, dtype=np.uint16) % self.m
        val = np.linspace(.01, 2, self.n*64).astype(np.float16)
        np.save(r / "indptr.npy", ptr)
        ids.tofile(r / "indices_uint16.mmap")
        val.view(np.uint16).tofile(r / "values_uint16.mmap")
        np.save(r / "token_l2.npy", val.astype(np.float32))
        layout = dict(rows=self.n, tokens=self.n*64, nnz=self.n*64,
                      index_dtype="uint16", value_dtype="float16_bits_uint16", pointer_dtype="int64",
                      parts=[dict(stem=self.stem, row_start=0, row_end=self.n)])
        (r / "layout.json").write_text(json.dumps(layout))
        (r / "complete.json").write_text(json.dumps(dict(complete=True, rows=self.n, tokens=self.n*64,
            nnz=self.n*64, layout_sha256=hashlib.sha256((r / "layout.json").read_bytes()).hexdigest())))
        self.config = dict(scene_embeddings=str(r / "scene.mmap"), scene_shape=str(r / "shape.json"),
                           scene_manifest=str(r / "manifest.parquet"), scene_alignment=str(r / "alignment.json"),
                           scene_codes=str(r / "scene.npz"), scene_checkpoint=str(r / "scene.pt"),
                           scene_decoder_atoms=str(r / "atoms.npy"), patch_index=str(r / "index.json"),
                           region_dictionary=str(r / "region.pt"), region_flat_dir=str(r),
                           region_decoder_atoms=str(r / "region_atoms.npy"),
                           scene_dim=self.dim, region_dim=self.dim, dictionary_size=self.m)
        self.banks = RepresentationBanks(self.config)
        self.addCleanup(self.banks.close)

    def write_attestation(self, variant="7b_v2"):
        stat = (self.root / "manifest.parquet").stat()
        (self.root / "alignment.json").write_text(json.dumps(dict(schema="v2_alignment_attestation/v1",
            variant=variant, n_rows=self.n, manifest_size=stat.st_size, manifest_mtime_ns=stat.st_mtime_ns)))

    def test_exact_sparse_values_cell_order_and_decoder_bias(self):
        result = self.banks.read_image(2, self.stem + ".pt", 2)
        self.assertEqual({x["status"] for x in result.values()}, {"available"})
        scene = result["scene_sparse"]["arrays"]
        np.testing.assert_array_equal(scene["indices"], self.scene[2].indices)
        np.testing.assert_array_equal(scene["values"], self.scene[2].data)
        region = result["region_sparse"]["arrays"]
        np.testing.assert_array_equal(region["indptr"], np.arange(65))
        expected = np.linspace(.01, 2, 256).astype(np.float16)[128:192]
        np.testing.assert_array_equal(region["values"].view(np.uint16), expected.view(np.uint16))
        dense = result["region_dense"]["arrays"]
        np.testing.assert_array_equal(dense["tokens"], dense["q"].astype(np.float32) * dense["scale"][:, None])
        for record in result.values():
            json.dumps(record["provenance"])
            for array in record["arrays"].values():
                self.assertFalse(array.flags.writeable)
        decoder = self.banks.decoder_rows("scene", [4, 1])
        np.testing.assert_array_equal(decoder["arrays"]["W_dec"], np.load(self.root / "atoms.npy")[[4, 1]])
        self.assertTrue(np.any(decoder["arrays"]["b_dec"] != 0))

    def test_empty_sparse_row_and_batch_prefetch(self):
        receipt = self.banks.prefetch_scene_rows([3, 1, 2, 1], 4096)
        self.assertEqual(receipt["requested_rows"], 3)
        self.assertLess(receipt["decoded_prefix_bytes"], 4096)
        result = self.banks.read_image(1, self.stem + ".pt", 1)
        self.assertEqual(result["scene_sparse"]["arrays"]["values"].size, 0)

    def test_budget_refusal_does_not_make_up_zeros(self):
        banks = RepresentationBanks(dict(self.config, max_scene_stream_bytes=1))
        result = banks.read_image(3, self.stem + ".pt", 3)
        self.assertEqual(result["scene_sparse"]["status"], "access_budget_exceeded")
        self.assertEqual(result["scene_sparse"]["arrays"], {})
        with self.assertRaises(AccessBudgetExceeded):
            banks.prefetch_scene_rows([3], 1)
        banks.prefetch_scene_rows([3], 4096)
        self.assertEqual(banks.read_image(3, self.stem + ".pt", 3)["scene_sparse"]["status"], "available")

    def test_wrong_native_to_shard_mapping_fails(self):
        result = self.banks.read_image(2, self.stem + ".pt", 1)
        self.assertEqual(result["region_dense"]["status"], "invalid")
        self.assertEqual(result["region_sparse"]["status"], "invalid")
        self.assertEqual(result["scene_dense"]["status"], "invalid")
        self.assertEqual(result["scene_sparse"]["status"], "invalid")
        with self.assertRaises(BankContractError):
            self.banks.read_image(2, "../" + self.stem + ".pt", 2)

    def test_manifest_identity_mismatch_is_not_silently_joined(self):
        result = self.banks.read_image(2, self.stem + ".pt", 2,
                                       sample_key="wrong", image_type="img", image_uid="canonical")
        self.assertEqual(result["region_dense"]["status"], "invalid")
        self.assertEqual(result["region_sparse"]["status"], "invalid")
        self.assertEqual(result["scene_dense"]["status"], "invalid")
        self.assertEqual(result["scene_sparse"]["status"], "invalid")
        result = self.banks.read_image(2, self.stem + ".pt", 2,
                                       sample_key="c", image_type="img", image_uid="uid-c")
        self.assertTrue(result["region_dense"]["provenance"]["manifest_compound_identity_checked"])
        self.assertTrue(result["scene_dense"]["provenance"]["native_identity"]["checks"]["image_uid"])

    def test_scene_uid_mismatch_stops_before_any_value_read(self):
        with patch.object(self.banks, "_scene_dense", side_effect=AssertionError("Dense bank accessed")), \
             patch.object(self.banks, "_scene_sparse", side_effect=AssertionError("Sparse bank accessed")):
            result = self.banks.read_image(2, self.stem + ".pt", 2, image_uid="wrong-variant-uid")
        self.assertEqual(result["scene_dense"]["status"], "invalid")
        self.assertEqual(result["scene_sparse"]["status"], "invalid")

    def test_wrong_variant_attestation_and_reordered_manifest_rejected(self):
        self.write_attestation(variant="aim_v2")
        result = RepresentationBanks(self.config).read_image(0, self.stem + ".pt", 0, image_uid="uid-a")
        self.assertEqual(result["scene_dense"]["status"], "invalid")
        original = pq.read_table(self.root / "manifest.parquet")
        pq.write_table(original.take(pa.array([1, 0, 2, 3])), self.root / "manifest.parquet", row_group_size=2)
        self.write_attestation()
        result = RepresentationBanks(self.config).read_image(0, self.stem + ".pt", 0, image_uid="uid-a")
        self.assertEqual(result["scene_sparse"]["status"], "invalid")

    def test_changed_cached_artifact_is_rejected(self):
        self.banks.read_image(0, self.stem + ".pt", 0)
        (self.root / "shape.json").write_text((self.root / "shape.json").read_text() + " ")
        with self.assertRaises(BankContractError):
            self.banks.read_image(0, self.stem + ".pt", 0)

    def test_truncated_scene_and_changed_layout_rejected(self):
        with (self.root / "scene.mmap").open("r+b") as handle:
            handle.truncate(2)
        result = self.banks.read_image(0, self.stem + ".pt", 0)
        self.assertEqual(result["scene_dense"]["status"], "invalid")
        (self.root / "layout.json").write_text((self.root / "layout.json").read_text() + " ")
        result = RepresentationBanks(self.config).read_image(0, self.stem + ".pt", 0)
        self.assertEqual(result["region_sparse"]["status"], "invalid")

    def test_decoder_mismatch_and_bounds_rejected(self):
        atoms = np.load(self.root / "atoms.npy")
        atoms[1, 0] += 1
        np.save(self.root / "atoms.npy", atoms)
        with self.assertRaises(BankContractError):
            self.banks.decoder_rows("scene", [1])
        with self.assertRaises(BankContractError):
            self.banks.decoder_rows("region", [-1])
        with self.assertRaises(BankContractError):
            self.banks.decoder_rows("region", np.zeros(1025, dtype=np.int64))


if __name__ == "__main__":
    unittest.main()
