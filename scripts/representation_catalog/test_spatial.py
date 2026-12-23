"""Identity, provenance and geometry checks using small constructed archives."""
from __future__ import annotations

import hashlib
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.representation_catalog.spatial import LAYERS, SCHEMA, read_spatial


class SpatialReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "graphs").mkdir()
        (self.root / "store").mkdir()
        self.stem = "native__example"
        self.uid = "a" * 40
        self.row = dict(global_index=57, image_uid=self.uid, embedding_file=self.stem + ".pt",
                        row_index_in_file=45, sample_key="scene", image_type="img1",
                        pixel_sha256="b" * 64, atom_codes_sha256="c" * 64,
                        array_row=1, support_patches=1089, status="ok")
        self.write_json(self.root / "verify_complete.json", dict(
            schema=SCHEMA, complete=True, all_rows_covered=True, bad_count=0,
            uid_mismatches=0, scope="gallery", production_complete=False, rows_covered=1))
        self.write_table("store", "sidecar", [self.row])
        scene = dict(self.row, schema=SCHEMA, camera_json='{"gravity_up": null}')
        self.write_table("graphs", "scenes", [scene])
        self.nodes = [dict(global_index=57, layer=layer, heap_id=node, exists=True)
                      for layer in LAYERS for node in range(7, 15)]
        self.edges = [dict(global_index=57, layer=layer, node_a=a, node_b=b,
                           attention_a_to_b=0.125, attention_b_to_a=0.375,
                           relative_depth=None, depth_reason="unsupported")
                      for layer in LAYERS for a, b in combinations(range(7, 15), 2)]
        relations = [dict(global_index=57, layer=layer, node_middle=m, node_a=a, node_b=b,
                          interpretation="centroid projection and depth order only")
                     for layer in LAYERS for m in range(7, 15)
                     for a, b in combinations([x for x in range(7, 15) if x != m], 2)]
        self.write_table("graphs", "nodes", self.nodes)
        self.write_table("graphs", "edges", self.edges)
        self.write_table("graphs", "relations", relations)
        support = np.zeros((2, 1089), bool)
        support[1] = True
        self.arrays = dict(
            global_index=np.array([999, 57], np.int32), row_ok=np.array([False, True]),
            labels=np.zeros((2, 4, 1089), np.uint8), support=np.packbits(support, axis=1),
            cell_depth=np.ones((2, 33, 33), np.float32),
            cell_valid=np.ones((2, 33, 33), np.float32),
            cell_normals=np.zeros((2, 33, 33, 3), np.float32),
        )
        self.arrays["cell_depth"][1, 0, 0] = np.inf
        np.savez(self.root / "store" / (self.stem + ".npz"), **self.arrays)
        np.savez_compressed(self.root / "graphs" / (self.stem + ".part_atoms.npz"),
                            format=np.array("part_atom_csr_v1"), index=np.array([[57, 6, 7]]))
        self.bind()

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value), encoding="utf8")

    def write_table(self, folder, kind, rows):
        pq.write_table(pa.Table.from_pylist(rows), self.root / folder / f"{self.stem}.{kind}.parquet")

    def digest(self, path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def bind(self):
        side = self.digest(self.root / "store" / f"{self.stem}.sidecar.parquet")
        store = self.digest(self.root / "store" / (self.stem + ".npz"))
        self.write_json(self.root / "store" / f"{self.stem}.receipt.json", dict(
            schema=SCHEMA, complete=True, stem=self.stem, npz_sha256=store, sidecar_sha256=side))
        receipt = dict(schema=SCHEMA, complete=True, stem=self.stem, atoms_format="part_atom_csr_v1",
                       dependencies=dict(store_sha256=store, sidecar_sha256=side))
        for name in ("scenes", "nodes", "edges", "relations"):
            receipt[name + "_sha256"] = self.digest(self.root / "graphs" / f"{self.stem}.{name}.parquet")
        receipt["part_atoms_sha256"] = self.digest(self.root / "graphs" / f"{self.stem}.part_atoms.npz")
        self.write_json(self.root / "graphs" / f"{self.stem}.receipt.json", receipt)

    def read(self, **kwargs):
        args = dict(graph_root=self.root, embedding_file=self.stem + ".pt", global_index=57, image_uid=self.uid)
        args.update(kwargs)
        return read_spatial(**args)

    def test_selected_array_row_preserves_geometry_and_asymmetric_evidence(self):
        before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in self.root.rglob("*") if p.is_file()}
        result = self.read()
        self.assertEqual(result["identity"]["array_row"], 1)
        self.assertEqual(result["identity"]["stream_key"], "scene::img1")
        self.assertEqual(result["identity"]["image_uid"], self.uid)
        self.assertEqual(len(result["nodes"]), 32)
        self.assertEqual(len(result["edges"]), 112)
        self.assertEqual(len(result["relations"]), 672)
        self.assertEqual(result["edges"][0]["attention_a_to_b"], .125)
        self.assertEqual(result["edges"][0]["attention_b_to_a"], .375)
        self.assertIsNone(result["edges"][0]["relative_depth"])
        self.assertIsNone(result["arrays"]["cell_depth"]["values"][0][0])
        self.assertEqual(sum(result["arrays"]["retained"]["values"]), 1089)
        self.assertFalse(result["source"]["production_complete"])
        self.assertFalse(result["part_atoms"]["coefficients_loaded"])
        json.dumps(result, allow_nan=False)
        self.assertEqual(before, {p: (p.stat().st_size, p.stat().st_mtime_ns)
                                  for p in self.root.rglob("*") if p.is_file()})

    def test_rejects_canonical_uid_mismatch_and_compound_stream_key(self):
        for uid in ("f" * 40, "scene::img1"):
            with self.subTest(uid=uid), self.assertRaises(ValueError):
                self.read(image_uid=uid)

    def test_rejects_store_local_row_confused_with_native_index(self):
        self.arrays["global_index"][1] = 1
        np.savez(self.root / "store" / (self.stem + ".npz"), **self.arrays)
        self.bind()
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.read()

    def test_rejects_fractional_sidecar_array_row(self):
        self.write_table("store", "sidecar", [dict(self.row, array_row=1.5)])
        self.bind()
        with self.assertRaisesRegex(ValueError, "integer sidecar array_row"):
            self.read()

    def test_rejects_rehashed_duplicate_edges(self):
        self.edges[1] = self.edges[0].copy()
        self.write_table("graphs", "edges", self.edges)
        self.bind()
        with self.assertRaisesRegex(ValueError, "Duplicate spatial edges"):
            self.read()

    def test_rejects_changed_artifact_before_reading(self):
        path = self.root / "graphs" / f"{self.stem}.nodes.parquet"
        path.write_bytes(path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.read()

    def test_rejects_unverified_generation_and_path_escape(self):
        with self.assertRaises(ValueError):
            self.read(embedding_file="../example.pt")
        marker = self.root / "verify_complete.json"
        doc = json.loads(marker.read_text())
        doc["all_rows_covered"] = False
        self.write_json(marker, doc)
        with self.assertRaisesRegex(ValueError, "verified native city"):
            self.read()

    def test_rejects_support_count_and_padding_disagreement(self):
        self.arrays["support"][1, -1] |= 1
        np.savez(self.root / "store" / (self.stem + ".npz"), **self.arrays)
        self.bind()
        with self.assertRaisesRegex(ValueError, "support padding"):
            self.read()


if __name__ == "__main__":
    unittest.main()
