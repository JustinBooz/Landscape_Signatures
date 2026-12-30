import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.landscape_qualification.national.national_network_catalog import build


class CatalogTest(unittest.TestCase):
    def test_partial_panorama_and_closed_test_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = pd.DataFrame({
                "capture_id": np.arange(6), "source_code": [0, 1, 2, 3, 6, 0],
                "capture_e": [2600000.0]*5+[np.nan], "capture_n": [1200000.0]*6,
                "group_id": np.arange(6), "capture_track": [0, 1, 2, 3, 0, 0],
                "n_canonical_views": [4, 4, 2, 4, 1, 4],
                "n_supported_views": [4, 1, 2, 4, 1, 4],
                "capture_supported": [True]*6, "development_only": [False]*6,
                "season": [4]*6, "year": [2020]*6, "identity_stratum": [2]*6,
                "coord_basis": [0]*6, "population": [True]*6})
            source = root/"source.parquet"; frame.to_parquet(source)
            result = build(source, root/"out")
            got = pd.read_parquet(root/"out/catalog.parquet")
            self.assertEqual(got.capture_id.tolist(), [0, 1, 2, 3])
            self.assertEqual(got.score_access.tolist(), [True, True, True, False])
            self.assertEqual(got.fit_context_access.tolist(), [True, False, False, False])
            self.assertEqual(got.complete_four_supported.tolist(), [True, False, False, True])
            self.assertEqual(result["census"]["panorama_missing_coordinates"], 1)
            self.assertEqual(result["census"]["non_panorama_source"], 1)
            self.assertEqual(build(source, root/"out"), result)
            frame.loc[0, "capture_track"] = 3; frame.to_parquet(source)
            with self.assertRaisesRegex(ValueError, "binding changed"):
                build(source, root/"out")


if __name__ == "__main__":
    unittest.main()
