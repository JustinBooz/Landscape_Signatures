"""CPU-only tests for direct reads of scene_graph_pass archives."""
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
import warnings
import zipfile

import numpy as np

if __package__:
    from .packed_rows import PackedRows
else:
    from packed_rows import PackedRows


class PackedRowsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "shard.npz"

    def digest(self):
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def rejected(self):
        # Even a matching file digest cannot make a malformed member usable.
        with self.assertRaises(ValueError):
            with PackedRows(self.path, sha256=self.digest()) as arrays:
                for key in arrays:
                    arrays[key]

    def test_original_shard_layout_and_unsorted_global_indices(self):
        rng = np.random.default_rng(45)
        fixture = dict(
            global_index=np.array([302, 5, 7801], np.int32),
            row_ok=np.array([True, False, True]),
            labels=rng.integers(8, size=(3, 4, 1089), dtype=np.uint8),
            pp=rng.normal(size=(3, 4, 8, 8)).astype(np.float16),
            cls_part=rng.normal(size=(3, 4, 16, 8)).astype(np.float16),
            raw_q=rng.integers(-127, 128, (3, 4, 8, 1024), dtype=np.int8),
            raw_s=rng.random((3, 4, 8)).astype(np.float16),
        )
        fixture["labels"][1] = 255
        fixture["pp"][1] = np.nan
        np.savez(self.path, **fixture)
        expected = self.digest()
        with PackedRows(self.path, sha256=expected) as arrays:
            self.assertEqual(set(arrays), set(fixture))
            self.assertEqual(len(arrays), len(fixture))
            self.assertEqual(arrays["global_index"][1], 5)
            self.assertFalse(arrays["row_ok"][1])
            for key, field in fixture.items():
                with self.subTest(key=key):
                    self.assertIsInstance(arrays[key], np.memmap)
                    self.assertFalse(arrays[key].flags.writeable)
                    self.assertEqual(arrays[key].dtype, field.dtype)
                    np.testing.assert_array_equal(arrays[key][[2, 0, 1]], field[[2, 0, 1]])
            with self.assertRaises(ValueError):
                arrays["pp"][0, 0, 2, 4] = 1
            with self.assertRaises(KeyError):
                arrays["absent"]
            picked = arrays.read_row(2, global_index=7801, fields=["pp", "labels"])
            for address, identity in [(0, 5), (1, 5), (-1, 7801), (True, 5), (2, -1), (3, 5)]:
                with self.assertRaises(ValueError):
                    arrays.read_row(address, global_index=identity, fields=["labels"])
        np.testing.assert_array_equal(picked["pp"], fixture["pp"][2])
        np.testing.assert_array_equal(picked["labels"], fixture["labels"][2])
        self.assertTrue(picked["pp"].flags.owndata)
        with self.assertRaises(ValueError):
            arrays["global_index"]
        self.assertEqual(self.digest(), expected)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_read_row_binds_native_id_and_rejects_missing_measurements(self):
        values = np.arange(18, dtype=np.float32).reshape((3, 6))
        np.savez(self.path, global_index=np.array([302, 5, 7801], np.int32),
                 row_ok=np.array([True, False, True]), x=values, short=values[:2])
        with PackedRows(self.path, sha256=self.digest()) as arrays:
            result = arrays.read_row(2, global_index=np.int64(7801), fields=["x"])
            self.assertFalse(np.shares_memory(result["x"], arrays["x"]))
            for row, uid in ((0, 7801), (1, 5), (-1, 7801), (3, 0), (False, 302), (0, 302.0)):
                with self.subTest(row=row, uid=uid), self.assertRaises(ValueError):
                    arrays.read_row(row, global_index=uid, fields=["x"])
            for fields in ("x", ["x", "x"], ["short"]):
                with self.subTest(fields=fields), self.assertRaises(ValueError):
                    arrays.read_row(0, global_index=302, fields=fields)
        np.testing.assert_array_equal(result["x"], values[2])

    def test_fortran_order_and_no_payload(self):
        field = np.arange(20, dtype=">i4").reshape((4, 5), order="F")
        np.savez(self.path, field=field, empty=np.empty((4, 0, 3), np.float16))
        with PackedRows(self.path, sha256=self.digest()) as arrays:
            np.testing.assert_array_equal(arrays["field"], field)
            self.assertTrue(arrays["field"].flags.f_contiguous)
            self.assertEqual(arrays["empty"].shape, (4, 0, 3))

    def test_wrong_receipt_and_changed_file(self):
        np.savez(self.path, global_index=np.array([2, 10]))
        original = self.digest()
        np.savez(self.path, global_index=np.array([10, 2]))
        for value in (original, "wrong", ""):
            with self.subTest(sha256=value), self.assertRaises(ValueError):
                with PackedRows(self.path, sha256=value) as arrays:
                    arrays["global_index"]
        with self.assertRaises(ValueError):
            with PackedRows(self.path, sha256=self.digest()):
                st = self.path.stat()
                os.utime(self.path, ns=(st.st_atime_ns, st.st_mtime_ns + 3_000_000_000))

    @unittest.skipIf(os.name == "nt", "Windows locks files in use")
    def test_same_size_same_timestamp_replacement(self):
        np.savez(self.path, x=np.array([3]))
        other = self.path.with_name("other.npz")
        np.savez(other, x=np.array([4]))
        st = self.path.stat()
        self.assertEqual(st.st_size, other.stat().st_size)
        os.utime(other, ns=(st.st_atime_ns, st.st_mtime_ns))
        with self.assertRaises(ValueError):
            with PackedRows(self.path, sha256=self.digest()) as arrays:
                self.assertEqual(arrays["x"][0], 3)
                other.replace(self.path)

    def test_unsupported_archives(self):
        np.savez_compressed(self.path, x=np.arange(10))
        self.rejected()
        np.savez(self.path, x=np.array([None], dtype=object))
        self.rejected()
        np.savez(self.path)
        self.rejected()

    def test_member_names_and_lengths(self):
        f = io.BytesIO()
        np.save(f, np.arange(8, dtype=np.uint32))
        payload = f.getvalue()
        cases = [
            [("x.npy", payload), ("x.npy", payload)],
            [("dir/x.npy", payload)],
            [("x.txt", payload)],
            [("x.npy", payload[:-1])],
            [("x.npy", payload + b"x")],
        ]
        for i, members in enumerate(cases):
            with self.subTest(case=i), warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Duplicate name")
                with zipfile.ZipFile(self.path, "w") as archive:
                    for name, content in members:
                        archive.writestr(name, content)
                self.rejected()

    def test_encrypted_member_refused(self):
        np.savez(self.path, x=np.arange(4))
        data = bytearray(self.path.read_bytes())
        data[data.index(b"PK\x03\x04") + 6] |= 1
        data[data.index(b"PK\x01\x02") + 8] |= 1
        self.path.write_bytes(data)
        self.rejected()


if __name__ == "__main__":
    unittest.main()
