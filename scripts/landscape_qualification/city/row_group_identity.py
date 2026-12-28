"""Generated-qualified primitive for a *projected* Parquet global_index membership gate.

This module does not admit actual rows and is not wired into ``BoundedShardSource``. A caller must
freeze an allowed per-shard metadata set and its digest independently of the Parquet file. This
function never requests a feature column. It returns ``qualified=False`` for any null, unknown,
unadmitted or foreign ID; the caller must refuse feature decoding unless every relevant group
is qualified and the same source identity remains pinned through that later operation.

The source binding here is a five-field file-state identity, not a content digest. A future
admission must bind it to the existing producer receipt and carry the check into the adapter.
"""
from __future__ import annotations

import hashlib
import io
import os
import stat
import struct
from dataclasses import dataclass
from pathlib import Path


class IdentityDrift(RuntimeError):
    """The file at the pinned path or its descriptor changed during qualification."""


class BudgetExceeded(RuntimeError):
    """A declared read, row, file or conservative RAM ceiling would be exceeded."""


class InvalidQualification(ValueError):
    """The frozen allowed set or projected column is not an admissible identity instrument."""


@dataclass(frozen=True)
class Limits:
    max_file_bytes: int
    max_read_bytes: int
    max_footer_bytes: int
    max_rows: int
    max_row_groups: int
    max_rows_per_group: int
    max_allowed_ids: int
    max_ram_bytes: int

    def __post_init__(self):
        if any(type(value) is not int or not 0 < value < (1 << 62) for value in vars(self).values()):
            raise ValueError('Every identity qualification limit must be a positive bounded integer')


def file_identity(path):
    """Five-field state to freeze before the call; this reads no file contents."""
    s = os.stat(path, follow_symlinks=False)
    if not stat.S_ISREG(s.st_mode):
        raise InvalidQualification('Expected a regular Parquet file')
    return _status_identity(s)


def _status_identity(s):
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _ids(values, limit, label):
    if not isinstance(values, (set, frozenset, tuple, list)) or len(values) > limit:
        raise BudgetExceeded(f'{label} exceeds its count limit or is not a finite collection')
    result = set()
    for value in values:
        if type(value) is not int or not 0 <= value < (1 << 63):
            raise InvalidQualification(f'{label} contains a non-int64 native ID')
        result.add(value)
    return result


def allowed_digest(values):
    """Canonical digest of a frozen, unique nonnegative int64 ID set."""
    ids = _ids(values, 1 << 40, 'allowed IDs')
    h = hashlib.sha256()
    h.update(b'landscape_qualification.allowed_native_ids/1\0')
    h.update(struct.pack('<Q', len(ids)))
    for value in sorted(ids):
        h.update(struct.pack('<Q', value))
    return h.hexdigest()


class _CappedReader(io.RawIOBase):
    """Seekable descriptor view; all Arrow reads, including footer and projected pages, are charged."""

    def __init__(self, fd, size, limits):
        super().__init__()
        self.fd, self.size, self.limits = fd, size, limits
        self.pos = self.bytes_read = self.footer_bytes = self.read_calls = 0
        self.phase = 'footer'

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=os.SEEK_SET):
        position = offset if whence == os.SEEK_SET else self.pos + offset if whence == os.SEEK_CUR else self.size + offset
        if type(position) is not int or not 0 <= position <= self.size:
            raise InvalidQualification('Arrow sought outside the pinned file')
        self.pos = position
        return position

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.pos
        size = min(size, self.size - self.pos)
        if self.bytes_read + size > self.limits.max_read_bytes:
            raise BudgetExceeded('Projected-column read budget would be exceeded')
        if self.phase == 'footer' and self.footer_bytes + size > self.limits.max_footer_bytes:
            raise BudgetExceeded('Parquet footer read budget would be exceeded')
        data = os.pread(self.fd, size, self.pos)
        if len(data) != size:
            raise IdentityDrift('Pinned Parquet file shortened during a read')
        self.pos += size
        self.bytes_read += size
        self.read_calls += 1
        if self.phase == 'footer':
            self.footer_bytes += size
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def qualify_row_groups(path, *, expected_identity, allowed_ids, expected_allowed_sha256,
                       limits: Limits, known_unadmitted_ids=(), foreign_ids=()):
    """Inspect every row group with ``columns=['global_index']`` and return a membership report.

    Only a previously frozen per-shard allowed set may be supplied. ``known_unadmitted_ids`` and
    ``foreign_ids`` classify refusals; IDs absent from all three sets are unknown. Repeated allowed
    IDs remain allowed because this checks membership, not row cardinality. All groups are read so
    a mixed file has complete refusal counts and projected-ID digests. The descriptor and path are
    checked against ``expected_identity`` before/after each projected read.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not isinstance(limits, Limits):
        raise ValueError('Explicit Limits required')
    collections = (('allowed IDs', allowed_ids), ('known unadmitted IDs', known_unadmitted_ids),
                   ('foreign IDs', foreign_ids))
    counts = []
    for label, values in collections:
        if not isinstance(values, (set, frozenset, tuple, list)) or len(values) > limits.max_allowed_ids:
            raise BudgetExceeded(f'{label} exceeds its count limit or is not a finite collection')
        counts.append(len(values))
    # Refuse before making the set, digest and sort copies. Count input entries, including duplicates.
    if 256 * sum(counts) + 256 * min(limits.max_rows_per_group, limits.max_rows) + (8 << 20) > limits.max_ram_bytes:
        raise BudgetExceeded('Conservative allowed-set and projected-group RAM budget would be exceeded')
    allowed = _ids(allowed_ids, limits.max_allowed_ids, 'allowed IDs')
    unadmitted = _ids(known_unadmitted_ids, limits.max_allowed_ids, 'known unadmitted IDs')
    foreign = _ids(foreign_ids, limits.max_allowed_ids, 'foreign IDs')
    if not allowed or allowed & unadmitted or allowed & foreign or unadmitted & foreign:
        raise InvalidQualification('Identity sets must be nonempty where admitted and pairwise disjoint')
    if allowed_digest(allowed) != expected_allowed_sha256:
        raise InvalidQualification('Allowed metadata set differs from its frozen digest')
    if not isinstance(expected_identity, (list, tuple)) or len(expected_identity) != 5 or any(
            type(x) is not int for x in expected_identity):
        raise InvalidQualification('Expected a frozen five-field source identity')
    path = Path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        initial = file_identity(path)
        if initial != list(expected_identity) or initial != _status_identity(os.fstat(fd)):
            raise IdentityDrift('Source differs from its frozen file identity before reading')
        if initial[2] > limits.max_file_bytes:
            raise BudgetExceeded('Parquet file exceeds its size ceiling')
        reader = _CappedReader(fd, initial[2], limits)

        def check():
            if file_identity(path) != initial or _status_identity(os.fstat(fd)) != initial:
                raise IdentityDrift('Parquet source changed during identity qualification')

        check()
        parquet = pq.ParquetFile(reader, pre_buffer=False)
        check()
        names = parquet.schema_arrow.names
        if names.count('global_index') != 1 or not pa.types.is_integer(parquet.schema_arrow.field('global_index').type):
            raise InvalidQualification('Expected one primitive integer global_index column')
        columns = [i for i in range(parquet.metadata.num_columns)
                   if parquet.metadata.schema.column(i).path == 'global_index']
        if len(columns) != 1:
            raise InvalidQualification('Expected one leaf global_index column')
        if not 0 < parquet.metadata.num_row_groups <= limits.max_row_groups:
            raise BudgetExceeded('Parquet row-group count outside declared bound')
        if not 0 < parquet.metadata.num_rows <= limits.max_rows:
            raise BudgetExceeded('Parquet row count outside declared bound')
        for index in range(parquet.metadata.num_row_groups):
            group = parquet.metadata.row_group(index)
            if group.num_rows > limits.max_rows_per_group:
                raise BudgetExceeded('A row group exceeds the declared row bound')
            if group.column(columns[0]).total_compressed_size > limits.max_read_bytes - reader.bytes_read:
                raise BudgetExceeded('Projected global_index column cannot fit the remaining read budget')

        reader.phase = 'projected'
        totals = dict(admitted=0, unadmitted=0, foreign=0, unknown=0, null=0)
        groups = []
        seen_allowed = set()
        decoded_projected_bytes_max = 0
        whole = hashlib.sha256()
        whole.update(b'landscape_qualification.projected_global_index/1\0')
        for index in range(parquet.metadata.num_row_groups):
            check()
            group = parquet.metadata.row_group(index)
            table = parquet.read_row_group(index, columns=['global_index'], use_threads=False)
            check()
            if table.num_columns != 1 or table.column_names != ['global_index'] or table.num_rows != group.num_rows:
                raise IdentityDrift('Projected row group differs from its footer')
            if table.nbytes > limits.max_ram_bytes:
                raise BudgetExceeded('Decoded projected column exceeds RAM ceiling')
            decoded_projected_bytes_max = max(decoded_projected_bytes_max, table.nbytes)
            counts = dict.fromkeys(totals, 0)
            h = hashlib.sha256()
            h.update(struct.pack('<Q', index))
            for chunk in table.column(0).chunks:
                for value in chunk.to_pylist():
                    if value is None:
                        kind, encoded = 'null', b'N'
                    elif type(value) is not int:
                        raise InvalidQualification('Projected integer column yielded a non-integer value')
                    elif 0 <= value < (1 << 63):
                        encoded = b'I' + struct.pack('<Q', value)
                        kind = ('admitted' if value in allowed else 'foreign' if value in foreign else
                                'unadmitted' if value in unadmitted else 'unknown')
                        if kind == 'admitted':
                            seen_allowed.add(value)
                    elif -(1 << 63) <= value < 0:
                        kind, encoded = 'unknown', b'S' + struct.pack('<q', value)
                    elif (1 << 63) <= value < (1 << 64):
                        kind, encoded = 'unknown', b'U' + struct.pack('<Q', value)
                    else:
                        raise InvalidQualification('Projected integer is outside int64/uint64 range')
                    counts[kind] += 1
                    totals[kind] += 1
                    h.update(encoded)
                    whole.update(encoded)
            groups.append({'index': index, 'rows': group.num_rows, 'counts': counts,
                           'qualified': sum(counts[k] for k in ('unadmitted', 'foreign', 'unknown', 'null')) == 0,
                           'projected_ids_sha256': h.hexdigest()})
        check()
        if sum(totals.values()) != parquet.metadata.num_rows:
            raise IdentityDrift('Projected row count differs from the footer')
        return {'schema': 'landscape_qualification.city_row_group_identity/1-proposed',
                'qualified': all(g['qualified'] for g in groups), 'source_path': str(path),
                'source_identity': initial, 'source_digest_verified': False,
                'allowed_ids_sha256': expected_allowed_sha256, 'allowed_id_count': len(allowed),
                'row_groups': groups, 'counts': totals, 'rows': sum(totals.values()),
                'distinct_admitted_ids_seen': len(seen_allowed),
                'repeated_admitted_rows': totals['admitted'] - len(seen_allowed),
                'projected_ids_sha256': whole.hexdigest(),
                'cost': {'read_bytes': reader.bytes_read, 'footer_bytes': reader.footer_bytes,
                         'read_calls': reader.read_calls,
                         'decoded_projected_bytes_max': decoded_projected_bytes_max}}
    finally:
        os.close(fd)
