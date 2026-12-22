"""No-network, no-model checks of development selection and panorama handling."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image

import new_images as N


class Preparation(unittest.TestCase):
    def test_absent_apple_sequence_is_json_null(self):
        import json
        for value in (None, np.nan, pd.NA):
            self.assertIsNone(N.optional_text(value))
            self.assertEqual(json.dumps(N.optional_text(value), allow_nan=False), "null")
        self.assertEqual(N.optional_text("sequence"), "sequence")

    def test_manifest_preserves_exact_order_and_does_not_reselect(self):
        candidates = pd.DataFrame([
            dict(provider="mapillary", provider_id="a", status="downloaded", held=0, is_pano=0, e=1., n=2.),
            dict(provider="apple", provider_id="b_1", status="downloaded", held=0, is_pano=1, e=3., n=4.),
            dict(provider="mapillary", provider_id="extra", status="downloaded", held=0, is_pano=0, e=5., n=6.)])
        manifest = candidates.iloc[[1, 0]][["provider", "provider_id", "e", "n"]]
        result = N.manifest_selection(candidates.sample(frac=1, random_state=7), manifest, set(), True)
        self.assertEqual(result.provider_id.tolist(), ["b_1", "a"])
        with self.assertRaisesRegex(ValueError, "previously prepared"):
            N.manifest_selection(candidates, manifest, {("mapillary", "a")}, True)
        with self.assertRaisesRegex(ValueError, "include-panoramas"):
            N.manifest_selection(candidates, manifest, set(), False)
        with self.assertRaisesRegex(ValueError, "coordinates changed"):
            N.manifest_selection(candidates.assign(e=candidates.e+1), manifest, set(), True)
        with self.assertRaisesRegex(ValueError, "missing acquisition"):
            N.manifest_selection(candidates.iloc[[1, 2]], manifest, set(), True)
        for change in (dict(status="candidate"), dict(held=1)):
            with self.assertRaisesRegex(ValueError, "held or not-downloaded"):
                N.manifest_selection(candidates.assign(**change), manifest, set(), True)
        with self.assertRaisesRegex(ValueError, "duplicate identities"):
            N.manifest_selection(candidates, pd.concat([manifest, manifest]), set(), True)

    def test_selection_is_order_invariant_and_uses_cells(self):
        rows = pd.DataFrame([dict(provider="mapillary", provider_id=str(i), e=2680000+(i%3)*500,
                                  n=1220000) for i in range(12)])
        a = N.spatial_selection(rows, 3)
        b = N.spatial_selection(rows.sample(frac=1, random_state=3), 3)
        self.assertEqual(a.provider_id.tolist(), b.provider_id.tolist())
        self.assertEqual(a.e.nunique(), 3)
        self.assertNotIn("_rank", rows.columns)

    def test_native_bytes_remain_unchanged(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"opaque.bin"
            Image.fromarray(np.zeros((64, 80, 3), np.uint8)).save(p, format="JPEG")
            a = dict(path=str(p), sha256=N.sha(p), bytes=p.stat().st_size)
            result = N.prepared_views(SimpleNamespace(provider="mapillary", provider_id="123", is_pano=0),
                                      {"native_2048": a}, {}, Path(tmp)/"crops", None)
            self.assertEqual(result[0]["input_sha256"], a["sha256"])
            self.assertEqual(result[0]["input_path"], str(p))
            self.assertFalse((Path(tmp)/"crops").exists())

    def test_panorama_is_rendered_by_the_existing_operator(self):
        module = N.producer()
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"opaque.bin"
            y, x = np.indices((256, 512))
            gray = ((x//2+y//3)%256).astype(np.uint8)
            array = np.stack((gray, gray, gray), axis=-1)
            Image.fromarray(array).save(p, format="PNG")
            a = dict(path=str(p), sha256=N.sha(p), bytes=p.stat().st_size)
            result = N.prepared_views(SimpleNamespace(provider="mapillary", provider_id="456", is_pano=1),
                                      {"native_2048": a}, {}, Path(tmp)/"crops", module)
            self.assertEqual(len(result), 4)
            self.assertEqual(len({v["input_sha256"] for v in result}), 4)
            import io
            with Image.open(p) as original:
                direct = module.equi_to_pers(original, 0., 90.)
            buf = io.BytesIO(); direct.save(buf, format="JPEG", quality=90)
            self.assertEqual(result[0]["input_sha256"], hashlib.sha256(buf.getvalue()).hexdigest())
            for view in result:
                with Image.open(view["input_path"]) as im:
                    self.assertEqual(im.size, (518, 518))

    def test_no_apple_calibration_or_google_intermediate_jpeg(self):
        with TemporaryDirectory() as tmp:
            row = SimpleNamespace(provider="apple", provider_id="1_2", is_pano=1)
            with self.assertRaisesRegex(ValueError, "camera_metadata"):
                N.prepared_views(row, {}, {}, Path(tmp), None)
            row.provider = "google"
            with self.assertRaisesRegex(ValueError, "lossless PNG"):
                N.prepared_views(row, {"equirect": dict(path="bad.jpg")}, {}, Path(tmp), None)

    def test_asset_bytes_are_verified(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"a.bin"; p.write_bytes(b"original")
            assets = pd.DataFrame([dict(provider="mapillary", provider_id="1", part="native_2048",
                                        path="a.bin", bytes=8, sha256=N.sha(p))])
            self.assertEqual(N.checked_assets(assets, Path(tmp))["native_2048"]["sha256"], N.sha(p))
            p.write_bytes(b"changed!")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                N.checked_assets(assets, Path(tmp))


if __name__ == "__main__":
    unittest.main()
