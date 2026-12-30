"""One-source CPU pixel parity against the qualified old phase fixtures."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

import step9_crop_phase as base


class PreparedFaceParity(unittest.TestCase):
    def test_all_eight_face_pixel_hashes(self):
        source_rgb = None
        first_source = None
        count = 0
        for phase in (0, 45):
            sid = f'q00_w1024_p{phase*10:03d}'
            manifest = base.OUT/'sets'/sid/'input.json'
            self.assertLess(manifest.stat().st_size, 2*1024**2)
            item = json.loads(manifest.read_text())['captures'][0]
            source = Path(item['source_path'])
            self.assertLess(source.stat().st_size, 8*1024**2)
            if source_rgb is None:
                with Image.open(source) as im:
                    source_rgb = np.asarray(im.convert('RGB'), dtype=np.uint8)
                self.assertEqual(source_rgb.shape, (512,1024,3))
                first_source = source
            self.assertEqual(source, first_source)
            for old_face in item['faces']:
                path = Path(old_face['path'])
                self.assertLess(path.stat().st_size, 8*1024**2)
                new_pixels, support, _ = base.render(
                    source_rgb, np.ones((512,1024),bool), base.SIDE, old_face['yaw_deg'])
                self.assertTrue(support.all())
                with Image.open(path) as im:
                    qualified = np.asarray(im.convert('RGB'), dtype=np.uint8)
                self.assertTrue(np.array_equal(new_pixels,qualified))
                self.assertEqual(hashlib.sha256(new_pixels.tobytes()).hexdigest(),
                                 old_face['rgb_sha256'])
                count += 1
        self.assertEqual(count,8)


if __name__ == '__main__':
    unittest.main()
