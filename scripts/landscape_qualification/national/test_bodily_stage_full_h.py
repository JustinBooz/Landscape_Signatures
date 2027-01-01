"""Bit-exact column staging, interruption and immutable binding fixtures."""
import json
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.landscape_qualification.national.bodily_stage_full_h import stage


class StageFullHTest(unittest.TestCase):
    def data(self, path):
        bits = np.arange(45, dtype=np.uint32).reshape(9,5) + 0x3f800000
        bits[0,0] = 0x00000000
        bits[1,1] = 0x80000000  # signed negative zero
        bits[2,2] = 0x7fc00001  # quiet NaN with noncanonical payload
        bits[3,3] = 0x7fc0abcd
        np.save(path, bits.view(np.float32))
        return bits

    def test_interruption_resume_and_exact_column_order(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root/'source.npy'; out = root/'stage'
            bits = self.data(source)
            first = stage(source,out,tile_rows=4,expected_shape=(9,5),max_new_tiles=1)
            self.assertEqual(first['status'], 'partial')
            self.assertEqual(first['completed_tiles'],1)
            self.assertEqual(first['verified_tiles_this_invocation'],1)
            self.assertEqual(first['invocation_read_cost']['source_bytes'],160)
            self.assertEqual(first['invocation_read_cost']['target_bytes'],80)
            second = stage(source,out,tile_rows=4,expected_shape=(9,5))
            self.assertEqual(second['status'], 'complete')
            self.assertEqual(second['completed_tiles'],3)
            self.assertEqual(second['verified_tiles_this_invocation'],3)
            self.assertEqual(second['logical_sha256'],hashlib.sha256(bits.tobytes()).hexdigest())
            self.assertEqual(second['invocation_read_cost']['resume_recheck_bytes'],80)
            self.assertEqual(second['cumulative_read_cost']['source_bytes'],440)
            self.assertEqual(second['cumulative_read_cost']['target_bytes'],260)
            target = np.load(out/'h_columns.npy', mmap_mode='r')
            self.assertTrue(target.flags.f_contiguous)
            np.testing.assert_array_equal(target.view(np.uint32),bits)
            manifest = json.loads((out/'tiles.json').read_text())
            self.assertEqual(manifest['status'],'complete')
            self.assertEqual(len(manifest['done']),3)
            again = stage(source,out,tile_rows=4,expected_shape=(9,5))
            self.assertEqual(again['new_tiles'],0)
            self.assertEqual(again['verified_tiles_this_invocation'],3)
            self.assertEqual(again['invocation_read_cost']['source_bytes'],180)
            self.assertEqual(again['logical_sha256'],second['logical_sha256'])
            changed = np.lib.format.open_memmap(out/'h_columns.npy', mode='r+')
            changed.view(np.uint32)[8,4] ^= np.uint32(1)
            changed.flush(); del changed
            with self.assertRaisesRegex(ValueError,'failed resume readback'):
                stage(source,out,tile_rows=4,expected_shape=(9,5))

    def test_registered_memory_floor_refuses_before_stage_creation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/'source.npy'; out=root/'stage'
            self.data(source)
            with self.assertRaisesRegex(MemoryError,'registered floor'):
                stage(source,out,tile_rows=4,expected_shape=(9,5),
                      memory_floor_bytes=1<<60)
            self.assertFalse(out.exists())

    def test_changed_source_and_corrupt_done_tile_refuse_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/'source.npy'; out=root/'stage'
            self.data(source)
            stage(source,out,tile_rows=4,expected_shape=(9,5),max_new_tiles=1)
            st=source.stat()
            os.utime(source,ns=(st.st_atime_ns,st.st_mtime_ns+1_000_000_000))
            with self.assertRaisesRegex(ValueError,'changed source'):
                stage(source,out,tile_rows=4,expected_shape=(9,5))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/'source.npy'; out=root/'stage'
            self.data(source)
            stage(source,out,tile_rows=4,expected_shape=(9,5),max_new_tiles=1)
            target=np.lib.format.open_memmap(out/'h_columns.npy',mode='r+')
            target.view(np.uint32)[0,0] ^= np.uint32(1)
            target.flush(); del target
            with self.assertRaisesRegex(ValueError,'failed resume readback'):
                stage(source,out,tile_rows=4,expected_shape=(9,5))


if __name__=='__main__': unittest.main()
