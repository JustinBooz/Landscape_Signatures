"""Generated filesystem tests for the resource-route owned-byte counter."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest


MODULE = Path(__file__).with_name('resource_route_bounded.py')
spec = importlib.util.spec_from_file_location('resource_route_bounded', MODULE)
bounded = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bounded)


class TreeAccountingTests(unittest.TestCase):
    def test_regular_files_nested_and_links_do_not_charge_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            owned = base / 'owned'
            owned.mkdir()
            (owned / 'nested').mkdir()
            (owned / 'plain').write_bytes(b'abc')
            (owned / 'nested' / 'other').write_bytes(b'12345')

            external = base / 'external'
            external.mkdir()
            target = external / 'large'
            with target.open('wb') as stream:
                stream.truncate(100_000)  # Sparse fixture; no payload copying.
            extdir = external / 'directory'
            extdir.mkdir()
            with (extdir / 'unowned').open('wb') as stream:
                stream.truncate(200_000)

            links = [owned / 'link-a', owned / 'link-b']
            for link in links:
                link.symlink_to(target)
            directory_link = owned / 'directory-link'
            directory_link.symlink_to(extdir, target_is_directory=True)
            broken = owned / 'broken-link'
            broken.symlink_to(external / 'absent')
            all_links = links + [directory_link, broken]
            link_bytes = sum(os.lstat(link).st_size for link in all_links)

            result = bounded.tree_accounting(owned)
            self.assertEqual(result['regular_file_bytes'], 8)
            self.assertEqual(result['symlink_entry_bytes'], link_bytes)
            self.assertEqual(result['owned_bytes'], 8 + link_bytes)
            self.assertEqual(result['symlink_count'], 4)
            self.assertEqual(result['directory_symlink_count'], 1)
            self.assertEqual(result['broken_symlink_count'], 1)
            self.assertEqual(
                result['linked_target_apparent_bytes_per_link'],
                200_000 + extdir.stat().st_size,
            )
            self.assertLess(result['owned_bytes'], 1_000)

    def test_empty_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = bounded.tree_accounting(tmp)
            self.assertEqual(result['owned_bytes'], 0)
            self.assertEqual(result['linked_target_apparent_bytes_per_link'], 0)


if __name__ == '__main__':
    unittest.main()
