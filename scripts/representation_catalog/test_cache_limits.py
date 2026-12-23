"""Bounded reads across shards, repeated prefetches and identity failures."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.representation_catalog import banks, test_banks


class CacheLimits(unittest.TestCase):
    setUp = test_banks.BankFixture.setUp
    write_attestation = test_banks.BankFixture.write_attestation

    def test_shard_eviction_preserves_change_detection(self):
        for i in range(20):
            meta = self.root / f"{i}.vitl.rows.json"
            blob = self.root / f"{i}.pt"
            meta.write_text(str(i))
            torch.save({"i": i}, blob)
            self.assertEqual(self.banks._json(meta), i)
            self.assertEqual(self.banks._torch(blob)["i"], i)
        self.assertLessEqual(len(self.banks._torch_cache), 2)
        self.assertLessEqual(len(self.banks._json_cache), 16)
        for path, read in [(self.root / "0.pt", self.banks._torch),
                           (self.root / "0.vitl.rows.json", self.banks._json)]:
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(banks.BankContractError, "changed"):
                read(path)

    def test_batch_preserved_under_cumulative_byte_limit(self):
        reader = banks.RepresentationBanks(dict(self.config, max_scene_retained_bytes=64))
        for batch in ([2], [1, 2], [0, 3], [3, 0], [np.int64(2), 1]):
            reader.prefetch_scene_rows(batch)
            self.assertTrue(set(batch).issubset(reader._scene_rows))
            retained = sum(a.nbytes for item in reader._scene_rows.values()
                           for a in item["arrays"].values())
            self.assertLessEqual(retained, 64)
            self.assertEqual(retained, reader._scene_bytes)
        with self.assertRaises(banks.BankContractError):
            reader.prefetch_scene_rows([0, 1, 2, 3])
        self.assertTrue({1, 2}.issubset(reader._scene_rows))

    def test_row_bound_and_invalid_indices(self):
        with patch.object(banks, "_MAX_SCENE_ROWS", 2):
            self.banks.prefetch_scene_rows([0, 1])
            self.banks.prefetch_scene_rows([2, 0])
            self.assertEqual(set(self.banks._scene_rows), {0, 2})
            with self.assertRaises(banks.BankContractError):
                self.banks.prefetch_scene_rows([0, 1, 2])
        for index in (True, np.bool_(False), -1, 4, 1.5, "1", None):
            with self.subTest(index=index), self.assertRaises(banks.BankContractError):
                self.banks.prefetch_scene_rows([index])

    def test_manifest_eviction_and_batch_independent_receipt(self):
        with patch.object(banks, "_MAX_MANIFEST_ROWS", 2):
            for i in (0, 1, 0, 2):
                self.banks._scene_identity(i, self.stem + ".pt", i, None, "img", None)
            self.assertEqual([key[-1] for key in self.banks._manifest_rows], [0, 2])
        first = self.banks._scene_sparse(0)
        receipt = self.banks.prefetch_scene_rows([0, 3])
        self.assertGreater(receipt["decoded_prefix_bytes"], 0)
        self.assertEqual(first["provenance"], self.banks._scene_sparse(0)["provenance"])
        self.banks.close()
        self.assertEqual(self.banks._scene_bytes, 0)
        self.assertFalse(self.banks._manifest_rows)
        np.testing.assert_array_equal(first["arrays"]["values"], self.scene[0].data)

    def test_wrong_uid_invalidates_all_families_on_cached_match(self):
        def read(uid):
            return self.banks.read_image(2, self.stem + ".pt", 2, sample_key="c",
                                         image_type="img", image_uid=uid)
        self.assertEqual(read("uid-c")["region_dense"]["status"], "available")
        result = read("wrong-variant-uid")
        self.assertEqual(len(result), 4)
        for item in result.values():
            self.assertEqual(item["status"], "invalid")
            self.assertEqual(item["arrays"], {})
            self.assertIsNone(item["provenance"]["canonical_image_uid"])

    def test_unattested_regions_not_labelled_verified(self):
        self.write_attestation("other")
        result = self.banks.read_image(2, self.stem + ".pt", 2, sample_key="c",
                                       image_type="img", image_uid="uid-c")
        for name in ("region_dense", "region_sparse"):
            provenance = result[name]["provenance"]
            self.assertFalse(provenance["manifest_compound_identity_checked"])
            self.assertIsNone(provenance["canonical_image_uid"])
