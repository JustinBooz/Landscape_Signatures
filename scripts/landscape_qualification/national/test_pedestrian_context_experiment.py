"""Small outcome-blind fixtures for the Biel support pilot."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import pyarrow.parquet as pq

from pedestrian_context_experiment import load_sites, run, select_targets


FIELDS = ("source", "pano_id", "eligibility_basis", "regions", "spatial_splits",
          "exact_lv95_locations_m", "coordinate_conflict_over_10m")


def parent(source, pano, x, y, region="core", split="dev"):
    return {"source": source, "pano_id": pano,
            "eligibility_basis": "eligible_provider_pano_parent",
            "regions": json.dumps({region: 1}), "spatial_splits": json.dumps({split: 1}),
            "exact_lv95_locations_m": json.dumps([[x, y]]),
            "coordinate_conflict_over_10m": "False"}


class PilotTests(unittest.TestCase):
    def test_explicit_mapillary_eligibility_and_provider_family(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parents.csv"
            rows = [parent("mapillary_pano", "m1", 0, 0),
                    parent("mapillary_pano_ch", "m2", 0, 0)]
            for row in rows:
                row["eligibility_basis"] = "eligible_explicit_mapillary_spherical_camera"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            sites, counts = load_sites(path)
            self.assertEqual(counts["eligible_parents"], 2)
            self.assertEqual(len(sites), 1)
            self.assertEqual(sites[0].providers, ("mapillary",))
            self.assertEqual(sites[0].parent_ids, ("mapillary_pano:m1", "mapillary_pano_ch:m2"))

    def test_exact_site_dedup_and_split_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parents.csv"
            rows = [parent("apple", "a", 0, 0), parent("google", "g", 0, 0),
                    parent("apple", "near", 0.001, 0),
                    parent("apple", "buffer", 50, 0, region="context", split="buffer"),
                    parent("apple", "holdout", 60, 0, split="holdout")]
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            sites, counts = load_sites(path)
            self.assertEqual(counts["eligible_parents"], 3)
            self.assertEqual(counts["eligible_sites"], 2)
            self.assertEqual(counts["exact_coordinate_duplicate_parents"], 1)
            self.assertEqual(sites[0].providers, ("apple", "google"))
            self.assertEqual(len(select_targets(sites, count=2)), 2)

    def test_cli_core_outputs_bind_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            parents = directory / "parents.csv"
            with parents.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows([parent("apple", "a", 2, 0),
                                  parent("google", "b", 12, 0),
                                  parent("apple", "c", 22, 0, region="context"),
                                  parent("apple", "hold", 8, 0, split="holdout")])
            crs = {"type": "name", "properties": {"name": "EPSG:2056"}}
            edges = directory / "edges.geojson"
            edges.write_text(json.dumps({"type": "FeatureCollection", "crs": crs,
                "features": [{"type": "Feature", "properties": {
                    "edge_id": "e", "u": "u", "v": "v", "classification": "explicit",
                    "foot_direction": "both", "length_m": 30},
                    "geometry": {"type": "LineString", "coordinates": [[0, 0], [30, 0]]}}]}))
            nodes = directory / "nodes.geojson"
            nodes.write_text(json.dumps({"type": "FeatureCollection", "crs": crs, "features": []}))
            output_root = directory / "output"
            result = run(parents, edges, nodes, output_root, max_targets=2)
            self.assertEqual(run(parents, edges, nodes, output_root, max_targets=2), result)
            manifest = json.loads((result / "manifest.json").read_text())
            self.assertEqual(manifest["target_count"], 2)
            self.assertEqual(manifest["population"]["eligible_sites"], 3)
            attachments = pq.read_table(result / "attachments.parquet").to_pylist()
            self.assertEqual(len(attachments), 12)  # four arms × three sites
            self.assertEqual({r["status"] for r in attachments}, {"matched"})
            summaries = pq.read_table(result / "scale_support.parquet").to_pylist()
            self.assertEqual(len(summaries), 160)  # four arms × two targets × ten scales × two pools
            primary_10 = [r for r in summaries if r["arm"] == "primary_public_10m"
                          and r["scale_m"] == 10 and r["population"] == "arm_attached"]
            self.assertEqual(len(primary_10), 2)
            self.assertEqual({r["jaccard"] for r in primary_10}, {1.0})
            pairs = pq.read_table(result / "sparse_pairs.parquet").to_pylist()
            self.assertTrue(pairs)
            self.assertTrue(all(r["contributor_site_id"] != r["target_site_id"] for r in pairs))
            self.assertTrue(all(r["contributor_site_id"] != "site_000003" for r in pairs))


if __name__ == "__main__":
    unittest.main()
