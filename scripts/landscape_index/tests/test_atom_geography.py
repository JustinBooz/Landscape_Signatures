"""Known-answer observed atom map: counts and denominators survive display aggregation."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.landscape_index.atom_geography import AtomGeography


class AtomGeographyTest(unittest.TestCase):
    def test_observed_counts_and_unknown_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "fields").mkdir()
            gx = np.array([2482, 2483, 2490, 2491])
            gy = np.array([1100, 1100, 1100, 1100])
            n = np.array([10, 20, 4, 6])
            pd.DataFrame(dict(cell=gx * (1 << 20) + gy, gx=gx, gy=gy,
                              n=n, powered=[True, True, True, True])).to_parquet(root / "cells.parquet")
            field = np.zeros((4, 32768), np.float32)
            field[:, 1537] = [0.2, 0.5, 0.0, 0.0]
            np.save(root / "fields/field_incidence.npy", field)
            (root / "fields/fields_meta.json").write_text(json.dumps(dict(n_cells=4, n_frames=40)))
            atlas = AtomGeography(root)
            out = atlas.map(1537, [2480000, 1090000, 2580000, 1190000], 1000)
            self.assertEqual(out["totals"], dict(views=40, matches=12, cells=4))
            self.assertEqual(out["population"]["selector_views"], 40)
            self.assertEqual(sum(row["views"] for row in out["items"]), 40)
            self.assertEqual(sum(row["matches"] for row in out["items"]), 12)
            self.assertTrue(any(row["matches"] == 0 and row["views"] > 0 for row in out["items"]))
            self.assertEqual(atlas.map(1537, [2600000, 1200000, 2610000, 1210000])["items"], [])
            with self.assertRaises(ValueError):
                atlas.map(32768, [2480000, 1090000, 2580000, 1190000])


if __name__ == "__main__":
    unittest.main()
