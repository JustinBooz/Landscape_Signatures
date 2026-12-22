"""Small publication-boundary tests, with no production writes or search work."""
from pathlib import Path
import copy
import json
import tempfile
import unittest
from study_sets_package import ROOT, PUBLIC_STAGE, validate, package, safe_relative, sha, update_tool_headers

MANIFEST = ROOT / 'outputs/human_study_20261001/full_database_sets_20261014/website_preview/SOURCE_MANIFEST.json'


class PackageBoundaryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST.read_text())

    def test_unfinished_fixture_cannot_publish(self):
        with self.assertRaises(ValueError):
            validate(self.manifest)

    def test_preview_cannot_touch_public_stage(self):
        with self.assertRaises(ValueError):
            package(MANIFEST, PUBLIC_STAGE, preview=True)

    def test_changed_image_is_rejected(self):
        bad = copy.deepcopy(self.manifest)
        next(iter(bad['assets'].values()))['sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            validate(bad, preview=True)

    def test_wrong_allocation_is_rejected(self):
        bad = copy.deepcopy(self.manifest)
        bad['public']['sets'][0]['singles'].pop()
        with self.assertRaises(ValueError):
            validate(bad, preview=True)

    def test_unlisted_asset_and_path_escape_are_rejected(self):
        bad = copy.deepcopy(self.manifest)
        bad['assets']['media/unused.jpg'] = next(iter(bad['assets'].values()))
        with self.assertRaises(ValueError):
            validate(bad, preview=True)
        for path in ('../image.jpg', '/media/image.jpg', 'media/../../image.jpg', 'media/index.html', 'media\\image.jpg'):
            with self.assertRaises(ValueError):
                safe_relative(path)

    def test_tool_only_replacement_and_exact_restore_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stage = root / 'stage'
            (stage / 'tool').mkdir(parents=True)
            (stage / 'tool/old.txt').write_text('preserved old tool')
            (stage / 'index.html').write_text('unrelated site')
            before = sha(stage / 'index.html')
            record = package(MANIFEST, stage, preview=True, backup_root=root / 'restore')
            self.assertEqual(before, sha(stage / 'index.html'))
            self.assertEqual((Path(record['private_backup']) / 'old.txt').read_text(), 'preserved old tool')
            self.assertFalse((stage / 'tool/old.txt').exists())
            public = json.loads((stage / 'tool/selection.json').read_text())
            self.assertFalse(public['readiness']['ready_for_publication'])
            for file, digest in record['files'].items():
                self.assertEqual(sha(stage / 'tool' / file), digest)

    def test_headers_keep_other_routes_and_are_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            unrelated = '/atlas/field/*\n  Content-Type: application/octet-stream\n  Cache-Control: public\n/archive/v1/*\n  Cache-Control: public, max-age=86400\n'
            (root / '_headers').write_text('/tool/style.css\n  Cache-Control: no-cache\n' + unrelated)
            update_tool_headers(root)
            first = (root / '_headers').read_text()
            self.assertIn(unrelated, first)
            self.assertNotIn('/tool/style.css', first)
            update_tool_headers(root)
            self.assertEqual(first, (root / '_headers').read_text())


if __name__ == '__main__':
    unittest.main()
