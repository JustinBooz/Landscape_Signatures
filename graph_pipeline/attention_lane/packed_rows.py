"""Read numeric rows in place from the archive emitted by scene_graph_pass.

Use one context per shard, with the expected SHA-256 from its committed
receipt. Scan the container's bytes once for integrity. Map only
requested arrays from the same open descriptor, without expanding a shard or
materializing a whole member. The producer uses numpy.savez (ZIP_STORED).
Copy selected rows before leaving the context. Never write to a source shard.

The caller must verify its sidecar and join (image_uid, global_index), not
assume a native index equals an archive row. read_row checks the array side.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
import operator
import os
from pathlib import Path
import re
import stat
import struct
import zipfile

import numpy as np


def _identity(st):
    # Windows creation/change times can differ for stat and fstat.
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, (None if os.name == "nt" else st.st_ctime_ns)


def _directory(file):
    # See explanatory_axes/multilevel/archive.py::_npz_array. Do not fall back
    # to inflating compressed members. Keep ZIP64 variable-length headers.
    directory = {}
    with zipfile.ZipFile(file) as archive:
        for member in archive.infolist():
            match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\.npy", member.orig_filename)
            if not match or match[1] in directory:
                raise ValueError(f"Unexpected or duplicate NPZ member {member.orig_filename!r}")
            if (member.compress_type != zipfile.ZIP_STORED or member.flag_bits & 1
                    or member.compress_size != member.file_size):
                raise ValueError("Expected uncompressed, unencrypted np.savez arrays")
            # zipfile checks that central and local filenames agree and guards
            # against overlapping members. Read only the NPY metadata.
            with archive.open(member) as entry:
                version = np.lib.format.read_magic(entry)
                if version == (1, 0):
                    reader = np.lib.format.read_array_header_1_0
                elif version == (2, 0):
                    reader = np.lib.format.read_array_header_2_0
                else:
                    raise ValueError(f"Unexpected NPY version {version}")
                shape, fortran, dtype = reader(entry)
                overhead = entry.tell()
            file.seek(member.header_offset)
            header = file.read(30)
            if (len(header) != 30 or header[:4] != b"PK\x03\x04"
                    or struct.unpack_from("<HH", header, 6) != (member.flag_bits, member.compress_type)):
                raise ValueError("Inconsistent local ZIP header")
            name_len, extra_len = struct.unpack_from("<HH", header, 26)
            offset = file.tell() + name_len + extra_len + overhead
            if (dtype.hasobject or dtype.kind not in "biufc" or len(shape) > 32
                    or any(type(n) is not int or n < 0 or n > np.iinfo(np.intp).max for n in shape)
                    or math.prod(shape) * dtype.itemsize != member.file_size - overhead):
                raise ValueError(f"Unsafe dtype or inconsistent NPY size for {match[1]}")
            directory[match[1]] = (offset, shape, dtype, "F" if fortran else "C")
    if not directory:
        raise ValueError("Empty NPZ archive")
    return directory


class PackedRows(Mapping):
    """Context-managed read-only mapping of a committed, immutable shard."""

    def __init__(self, path, *, sha256):
        if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
            raise ValueError("A committed SHA-256 is required")
        self.path = Path(path)
        self.sha256 = sha256.lower()
        self._file = None
        self._arrays = {}
        self._fields = {}

    def _check(self):
        if self._file is None:
            raise ValueError("PackedRows is closed")
        try:
            if (self._identity != _identity(os.fstat(self._file.fileno()))
                    or self._identity != _identity(self.path.stat())):
                raise ValueError(f"Shard changed while open: {self.path.name}")
        except OSError as exc:
            raise ValueError("Shard unavailable while open") from exc

    def __enter__(self):
        if self._file is not None:
            raise ValueError("Shard is already open")
        self._file = self.path.open("rb")
        try:
            st = os.fstat(self._file.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("Expected a regular archive file")
            self._identity = _identity(st)
            h = hashlib.sha256()
            for block in iter(lambda: self._file.read(4 << 20), b""):
                h.update(block)
            if h.hexdigest() != self.sha256:
                raise ValueError(f"Shard SHA-256 mismatch: {self.path.name}")
            try:
                self._fields = _directory(self._file)
            except (zipfile.BadZipFile, EOFError, struct.error, OverflowError, SyntaxError,
                    TypeError, UnicodeError, NotImplementedError) as exc:
                raise ValueError("Invalid packed array directory") from exc
            self._check()
            return self
        except BaseException:
            self._close()
            raise

    def _close(self):
        self._arrays.clear()
        self._fields.clear()
        self._file.close()
        self._file = None

    def __exit__(self, kind, exc, tb):
        try:
            if kind is None:
                self._check()
        finally:
            self._close()

    def __iter__(self):
        self._check()
        return iter(self._fields)

    def __len__(self):
        self._check()
        return len(self._fields)

    def __contains__(self, key):
        self._check()
        return key in self._fields

    def __getitem__(self, key):
        self._check()
        if key not in self._arrays:
            offset, shape, dtype, order = self._fields[key]
            if math.prod(shape):
                arr = np.memmap(self._file, mode="r", offset=offset, dtype=dtype, shape=shape, order=order)
            else:
                arr = np.empty(shape, dtype=dtype, order=order)
                arr.flags.writeable = False
            self._arrays[key] = arr
        return self._arrays[key]

    def read_row(self, row, *, global_index, fields):
        """Copy named columns of one successfully measured, identity-matched row."""
        for value in (row, global_index):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError("Expected nonnegative integer row and native identity")
        row = operator.index(row)
        ids, ok = self["global_index"], self["row_ok"]
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or ok.shape != ids.shape
                or ok.dtype.kind != "b" or row >= ids.size or int(ids[row]) != int(global_index)):
            raise ValueError("Archive row does not match native global_index")
        if not ok[row]:
            raise ValueError("The requested row failed extraction")
        if isinstance(fields, str):
            raise ValueError("Pass an iterable of field names")
        result = {}
        for name in fields:
            arr = self[name]
            if arr.shape[:1] != ids.shape or name in result:
                raise ValueError(f"Duplicate or unaligned data column {name}")
            result[name] = np.array(arr[row], copy=True)
        self._check()
        return result
