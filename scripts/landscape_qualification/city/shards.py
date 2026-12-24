"""Bounded, exact-range reader for the city's two families in the producer's on-disk shape.

This is a city-owned reader. It does not call ``RepresentationReader``, ``Catalog.resolve``, ``read_spatial`` or
``PackedRows`` and imports no historical module, so nothing it does is an unbounded legacy call under a new name.
It reads the same files those readers read, with the same verification chain, but:

* everything about a source is established first from metadata only (``plan``): bounded JSON receipts, file
  sizes, Parquet footers, NPZ directories and NPY headers. Shapes, dtypes, digests named by receipts, the bytes
  each operation may read and the memory it may decode are checked against declared limits before any row of a
  measured array is touched. The plan is a document with a digest: the exact source-generation lineage;
* every container is opened once through a pinned descriptor (device, inode, size, mtime, ctime checked before
  and after each operation), hashed once per run as opaque bytes, and then read only by exact ranges;
* integrity hashing, metadata, and materialised observation bytes are three separate counters;
* SQLite is not used. Identity comes from the hash-verified shard sidecar, so no catalogue snapshot is involved;
* stored precision is never changed: uint16 indices, float16 activations and uint8 packed support are returned
  as stored.

Producer shape (see ``representation_catalog/spatial.py`` and ``banks.py``, read as text, not imported)::

    <graph_root>/verify_complete.json
    <graph_root>/store/<stem>.receipt.json  .sidecar.parquet  .npz        (np.savez, ZIP_STORED)
    <graph_root>/graphs/<stem>.receipt.json .scenes/.nodes/.edges/.relations.parquet  .part_atoms.npz
    <bank_root>/layout.json  indptr.npy  indices_uint16.mmap  values_uint16.mmap

QUALIFIED ON GENERATED FIXTURES ONLY. Whether actual files satisfy the plan (row-group sizes, sorted
``global_index`` statistics, stored members, column names) is unknown until a metadata-only admission inspects
their footers and headers. ``<stem>.part_atoms.npz`` is named in the lineage and never opened: the roster does not
use it. Hashing the regional bank is optional and priced, because each image's codes are verified against the
``atom_codes_sha256`` of its hash-verified sidecar row (the producer's own rule).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import stat
import struct
import time
import zipfile
from pathlib import Path

import numpy as np

from .adapter import IdentityError, ProtectedRowError, cells_of
from .contract import canonical, digest
from .receipts import ResourceBoundError

SCHEMA = 'scene_graph_v2_20260928'
PLAN_SCHEMA = 'landscape_qualification.city_shard_plan/2-proposed'
FIXTURE_MARKER = 'GENERATED_FIXTURE.json'
FIXTURE_SCHEMA = 'landscape_qualification.generated_city_fixture/1'
LAYERS = (6, 12, 18, 24)
ROWS_PER_IMAGE = {'scenes': 1, 'nodes': 32, 'edges': 112, 'relations': 672}
TABLES = ('scenes', 'nodes', 'edges', 'relations')
KEYS = {'nodes': ('layer', 'heap_id'), 'edges': ('layer', 'node_a', 'node_b'),
        'relations': ('layer', 'node_middle', 'node_a', 'node_b')}
#: Columns that leave the reader. Projection keeps decoded memory to what the roster consumes.
COLUMNS = {
    'sidecar': ('global_index', 'image_uid', 'embedding_file', 'row_index_in_file', 'array_row', 'status',
                'support_patches', 'sample_key', 'image_type', 'pixel_sha256', 'atom_codes_sha256', 'E_bits_hex'),
    'scenes': ('global_index', 'image_uid', 'embedding_file', 'row_index_in_file', 'sample_key', 'image_type',
               'pixel_sha256', 'atom_codes_sha256', 'schema', 'status', 'support_patches'),
    'nodes': ('global_index', 'layer', 'heap_id', 'exists', 'area_share', 'patches', 'centroid_row', 'centroid_col',
              'row_min', 'row_max', 'col_min', 'col_max', 'pieces', 'largest_piece_share', 'boundary_share',
              'nonE_attention_share', 'cls_attention_heads'),
    'edges': ('global_index', 'layer', 'node_a', 'node_b', 'both_exist', 'touches', 'shared_boundary_4c',
              'contact_8c_only', 'semantic_cos', 'relative_depth', 'occludes', 'a_above_b_in_image', 'a_left_of_b',
              'attention_a_to_b', 'attention_b_to_a', 'attention_a_to_b_head_sd', 'attention_b_to_a_head_sd'),
    'relations': ('global_index', 'layer', 'node_middle', 'node_a', 'node_b', 'depth_between')}
STORE_ARRAYS = {'global_index': None, 'support': (137,)}      # the only store members this reader touches
_STEM = re.compile(r'[A-Za-z0-9_.-]{1,120}\Z')
_SHA = re.compile(r'[0-9a-f]{64}\Z')
CELLS, GRID = 64, 1089


def codes_digest(cells):
    """The producer's digest of retained-cell codes (scene_graph_contract.digest, reproduced, not imported)."""
    return hashlib.sha256(json.dumps(cells, sort_keys=True, default=str).encode()).hexdigest()


class Limits:
    """Byte, memory and count bounds of one reader. All are checked before the operation they bound."""
    FIELDS = {'max_json_bytes': 1 << 20, 'max_footer_bytes': 8 << 20, 'max_container_bytes': 256 << 20,
              'max_bank_bytes': 1 << 40, 'max_row_group_decoded_bytes': 64 << 20, 'max_row_group_rows': 1 << 20,
              'max_variable_cell_bytes': 256, 'max_image_code_values': CELLS * 512, 'max_shards': 4096, 'max_images_per_shard': 1 << 20,
              'max_hash_bytes': 1 << 40, 'max_materialised_bytes': 1 << 40, 'hash_bank': True,
              # All row-group decodes of one reader, repeated decodes included (see ``traversal_ceiling``).
              'max_table_decoded_bytes_total': 1 << 40,
              # 'refuse': a row group is decoded only if its footer statistics prove that every row in it is an
              # admitted row. 'count': neighbours are decoded, discarded and counted. Which of the two an actual
              # admission permits is not this module's decision.
              'unrequested_decode': 'refuse'}

    def __init__(self, **values):
        unknown = set(values) - set(self.FIELDS)
        if unknown:
            raise ValueError(f'Unknown reader limits: {sorted(unknown)}')
        for name, default in self.FIELDS.items():
            value = values.get(name, default)
            if name == 'hash_bank':
                ok = type(value) is bool
            elif name == 'unrequested_decode':
                ok = value in ('refuse', 'count')
            else:
                ok = type(value) is int and 1 <= value < 1 << 62
            if not ok:
                raise ValueError(f'Reader limit {name} = {value!r} is outside its domain')
            setattr(self, name, value)

    def as_dict(self):
        return {name: getattr(self, name) for name in self.FIELDS}


def _identity(status):
    return [status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns]


class Pinned:
    """One read-only descriptor of one regular file; every read is an exact, counted range of that inode."""

    def __init__(self, path, account, limit):
        self.path, self.account = Path(path), account
        self.fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            status = os.fstat(self.fd)
            if not stat.S_ISREG(status.st_mode):
                raise IdentityError(f'{self.path.name} is not a regular file')
            self.identity, self.size = _identity(status), status.st_size
            if self.size > limit:
                raise ResourceBoundError(f'{self.path.name} holds {self.size} bytes, above its bound of {limit}')
            self.check()
        except BaseException:
            os.close(self.fd)
            raise
        account['files_opened'] += 1

    def check(self):
        try:
            same = (_identity(os.fstat(self.fd)) == self.identity
                    and _identity(os.stat(self.path, follow_symlinks=False)) == self.identity)
        except OSError:
            same = False
        if not same:
            raise IdentityError(f'{self.path.name} changed while it was pinned')

    def read(self, offset, size, kind):
        """Exactly ``size`` bytes at ``offset``, charged to ``kind`` (hash, metadata or materialised)."""
        if type(offset) is not int or type(size) is not int or offset < 0 or size < 0 or offset + size > self.size:
            raise IdentityError(f'Range outside {self.path.name}')
        self.account.charge(kind, size)
        parts, done = [], 0
        while done < size:
            part = os.pread(self.fd, min(size - done, 8 << 20), offset + done)
            if not part:
                raise IdentityError(f'{self.path.name} is shorter than its pinned size')
            parts.append(part)
            done += len(part)
        return b''.join(parts)

    def sha256(self):
        self.check()
        self.account.charge('hash', self.size)            # refused before reading if the hash budget would break
        h, done = hashlib.sha256(), 0
        while done < self.size:
            part = os.pread(self.fd, min(self.size - done, 8 << 20), done)
            if not part:
                raise IdentityError(f'{self.path.name} is shorter than its pinned size')
            h.update(part)
            done += len(part)
        self.check()
        self.account['containers_hashed'] += 1
        return h.hexdigest()

    def stream(self, kind):
        return _Stream(self, kind)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class _Stream(io.RawIOBase):
    """Seekable view for library parsers (ZIP directory, Parquet footer and row groups); every byte is counted."""

    def __init__(self, pinned, kind):
        super().__init__()
        self.pinned, self.kind, self.position = pinned, kind, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (offset if whence == 0 else self.position + offset if whence == 1
                         else self.pinned.size + offset)
        return self.position

    def readinto(self, buffer):
        size = max(0, min(len(buffer), self.pinned.size - self.position))
        data = self.pinned.read(self.position, size, self.kind)
        buffer[:size] = data
        self.position += size
        return size


class Account(dict):
    """Separate counters for integrity hashing, metadata parsing and materialised observation bytes."""

    def __init__(self, limits):
        super().__init__(hash_bytes=0, metadata_bytes=0, materialised_bytes=0, files_opened=0, containers_hashed=0,
                         range_reads=0, row_groups_decoded=0, row_group_rows_decoded=0, rows_returned=0,
                         rows_decoded_not_requested=0, store_rows_read=0, bank_images_read=0, identity_checks=0,
                         max_decoded_bytes=0)
        self.limits = limits

    def charge(self, kind, size):
        key = f'{kind}_bytes'
        bound = {'hash': self.limits.max_hash_bytes, 'materialised': self.limits.max_materialised_bytes}.get(kind)
        if bound is not None and self[key] + size > bound:
            raise ResourceBoundError(f'The declared {kind} byte budget of {bound} would be exceeded')
        self[key] += size
        self['range_reads'] += kind != 'hash'


def _json(path, account, limit):
    pinned = Pinned(path, account, limit)
    try:
        data = pinned.read(0, pinned.size, 'metadata')
        pinned.check()
    finally:
        pinned.close()
    try:
        value = json.loads(data)
    except ValueError as error:
        raise IdentityError(f'{Path(path).name} is not JSON') from error
    if not isinstance(value, dict):
        raise IdentityError(f'{Path(path).name} is not a JSON object')
    return value, hashlib.sha256(data).hexdigest()


def npz_directory(pinned):
    """name -> (offset, shape, dtype) of every stored member, from the ZIP directory and NPY headers only.

    Same acceptance rule as the producer-side ``packed_rows._directory``: uncompressed, unencrypted ``np.savez``
    members, numeric dtypes, C order, sizes consistent with the member length. No member data is read.
    """
    out, stream = {}, pinned.stream('metadata')
    try:
        with zipfile.ZipFile(stream) as archive:
            for member in archive.infolist():
                match = re.fullmatch(r'([A-Za-z_][A-Za-z0-9_]*)\.npy', member.orig_filename)
                if not match or match[1] in out:
                    raise IdentityError(f'Unexpected or duplicate NPZ member {member.orig_filename!r}')
                if (member.compress_type != zipfile.ZIP_STORED or member.flag_bits & 1
                        or member.compress_size != member.file_size):
                    raise IdentityError('Expected uncompressed, unencrypted np.savez arrays')
                local = pinned.read(member.header_offset, 30, 'metadata')
                if local[:4] != b'PK\x03\x04':
                    raise IdentityError('Inconsistent local ZIP header')
                name_len, extra_len = struct.unpack_from('<HH', local, 26)
                start = member.header_offset + 30 + name_len + extra_len
                head = io.BytesIO(pinned.read(start, min(4096, member.file_size), 'metadata'))
                version = np.lib.format.read_magic(head)
                if version not in ((1, 0), (2, 0)):
                    raise IdentityError(f'Unexpected NPY version {version}')
                shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                                         else np.lib.format.read_array_header_2_0)(head)
                overhead = head.tell()
                if (fortran or dtype.hasobject or dtype.kind not in 'biuf' or len(shape) > 8
                        or int(np.prod(shape, dtype=object)) * dtype.itemsize != member.file_size - overhead):
                    raise IdentityError(f'Unsafe dtype, order or size for NPZ member {match[1]}')
                out[match[1]] = (start + overhead, tuple(int(n) for n in shape), dtype)
    except (zipfile.BadZipFile, EOFError, struct.error, ValueError, OverflowError) as error:
        if isinstance(error, (IdentityError, ResourceBoundError)):
            raise
        raise IdentityError(f'Invalid NPZ directory: {pinned.path.name}') from error
    return out


def npy_header(pinned):
    head = io.BytesIO(pinned.read(0, min(4096, pinned.size), 'metadata'))
    version = np.lib.format.read_magic(head)
    shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                             else np.lib.format.read_array_header_2_0)(head)
    if fortran or int(np.prod(shape, dtype=object)) * dtype.itemsize != pinned.size - head.tell():
        raise IdentityError(f'Inconsistent NPY header: {pinned.path.name}')
    return head.tell(), tuple(int(n) for n in shape), dtype


def _footer(pinned, name, limits):
    """Row-group facts of one table from its footer: rows, decoded bytes and global_index range per group."""
    import pyarrow.parquet as pq
    before = pinned.account['metadata_bytes']
    handle = pq.ParquetFile(pinned.stream('metadata'))
    if pinned.account['metadata_bytes'] - before > limits.max_footer_bytes:
        raise ResourceBoundError(f'Footer of {pinned.path.name} exceeds its bound')
    meta, names = handle.metadata, handle.schema_arrow.names
    missing = [c for c in COLUMNS[name] if c not in names]
    if missing:
        raise IdentityError(f'{pinned.path.name} lacks columns {missing}')
    column = names.index('global_index')
    # Memory of a decoded row, from the schema. The footer's "uncompressed size" is the encoded page size and
    # understates decoded memory, so it is not used. Variable-width cells are charged their declared maximum;
    # the decoded table is checked against the same ceiling.
    import pyarrow.types as kinds
    per_row = 0.0
    for name_ in COLUMNS[name]:
        kind = handle.schema_arrow.field(name_).type
        if kinds.is_boolean(kind):
            per_row += 0.25
        elif kinds.is_integer(kind) or kinds.is_floating(kind):
            per_row += kind.bit_width / 8 + 0.125
        elif kinds.is_string(kind) or (kinds.is_list(kind) and kinds.is_floating(kind.value_type)):
            per_row += limits.max_variable_cell_bytes + 4 + 0.25
        else:
            raise IdentityError(f'{pinned.path.name}: column {name_} has an unsupported type {kind}')
    groups = []
    for index in range(meta.num_row_groups):
        group = meta.row_group(index)
        stats = group.column(column).statistics
        if stats is None or not stats.has_min_max:
            raise IdentityError(f'{pinned.path.name} has no global_index statistics; rows cannot be located '
                                'without decoding the whole table')
        decoded = int(math.ceil(per_row * group.num_rows)) + 64 * len(COLUMNS[name])
        if decoded > limits.max_row_group_decoded_bytes or group.num_rows > limits.max_row_group_rows:
            raise ResourceBoundError(f'A row group of {pinned.path.name} would decode {decoded} bytes / '
                                     f'{group.num_rows} rows, above the declared bound; repartition, do not sample')
        groups.append({'rows': group.num_rows, 'decoded_bytes': int(decoded), 'min': int(stats.min),
                       'max': int(stats.max)})
    return handle, {'rows': meta.num_rows, 'row_groups': groups}


def plan(graph_root, bank_root, shards, limits=None, expect_fixture=None):
    """Metadata-only preflight of the named shards. Returns (plan document, its SHA-256).

    Reads receipts, file sizes, Parquet footers, NPZ directories and NPY headers. Reads no row of any measured
    array and hashes no container. The document is the lineage a run binds and the ceiling a run is checked
    against: per-shard containers with the digests their receipts commit, shapes, row-group facts, and the bytes
    a complete read of the listed shards will hash and may decode.
    """
    limits, started = limits or Limits(), time.perf_counter()
    account = Account(limits)
    graph_root, bank_root, shards = Path(graph_root), Path(bank_root), sorted(shards)
    if len(shards) > limits.max_shards or len(set(shards)) != len(shards):
        raise ResourceBoundError('Too many or duplicate shards for one reader')
    marker = graph_root / FIXTURE_MARKER
    fixture = marker.exists()
    if expect_fixture is not None and fixture is not expect_fixture:
        raise IdentityError('Generated-fixture marker contradicts the declared kind of the source')
    marker_sha = None
    if fixture:
        body, marker_sha = _json(marker, account, limits.max_json_bytes)
        if body.get('schema') != FIXTURE_SCHEMA or body.get('contains_measurements') is not False:
            raise IdentityError('Unrecognised generated-fixture marker')
    verified, verified_sha = _json(graph_root / 'verify_complete.json', account, limits.max_json_bytes)
    if (verified.get('schema') != SCHEMA or verified.get('complete') is not True
            or verified.get('all_rows_covered') is not True or verified.get('bad_count') != 0
            or verified.get('uid_mismatches') != 0):
        raise IdentityError('Graph generation is not a complete verified native city generation')
    out = {'schema': PLAN_SCHEMA, 'generation': graph_root.name, 'generated_fixture': fixture,
           'fixture_marker_sha256': marker_sha, 'verification_sha256': verified_sha,
           'verification_scope': verified.get('scope'), 'limits': limits.as_dict(), 'shards': {}}
    hash_bytes = decoded = 0
    for stem in shards:
        if not _STEM.match(stem) or stem.startswith('.'):
            raise IdentityError(f'Unsafe shard name: {stem!r}')
        graph, graph_sha = _json(graph_root / 'graphs' / f'{stem}.receipt.json', account, limits.max_json_bytes)
        store, store_sha = _json(graph_root / 'store' / f'{stem}.receipt.json', account, limits.max_json_bytes)
        for record in (graph, store):
            if record.get('schema') != SCHEMA or record.get('complete') is not True or record.get('stem') != stem:
                raise IdentityError(f'Shard receipt of {stem} is incomplete or has a different identity')
        if graph.get('atoms_format') != 'part_atom_csr_v1':
            raise IdentityError('Unsupported atom-association format')
        dependencies = graph.get('dependencies') or {}
        if (dependencies.get('sidecar_sha256') != store.get('sidecar_sha256')
                or dependencies.get('store_sha256') != store.get('npz_sha256')):
            raise IdentityError(f'Graph and store receipts of {stem} describe different inputs')
        files = {'sidecar': ('store', f'{stem}.sidecar.parquet', store.get('sidecar_sha256')),
                 'store': ('store', f'{stem}.npz', store.get('npz_sha256')),
                 **{name: ('graphs', f'{stem}.{name}.parquet', graph.get(f'{name}_sha256')) for name in TABLES}}
        entry = {'graph_receipt_sha256': graph_sha, 'store_receipt_sha256': store_sha, 'containers': {},
                 'part_atoms': {'sha256_committed': graph.get('part_atoms_sha256'), 'opened': False}}
        for name, (folder, filename, committed) in files.items():
            if not isinstance(committed, str) or not _SHA.match(committed):
                raise IdentityError(f'Receipt of {stem} commits no digest for {name}')
            pinned = Pinned(graph_root / folder / filename, account, limits.max_container_bytes)
            try:
                record = {'path': f'{folder}/{filename}', 'bytes': pinned.size, 'sha256_committed': committed,
                          'identity': pinned.identity}
                if name == 'store':
                    directory = npz_directory(pinned)
                    rows = directory.get('global_index', (0, (0,), None))[1]
                    for member, tail in STORE_ARRAYS.items():
                        if member not in directory:
                            raise IdentityError(f'Store of {stem} lacks {member}')
                        offset, shape, dtype = directory[member]
                        expected = rows if tail is None else (*rows, *tail)
                        if len(rows) != 1 or shape != expected or (member == 'support' and dtype != np.uint8) or (
                                member == 'global_index' and dtype.kind not in 'iu'):
                            raise IdentityError(f'Unexpected shape or dtype of store member {member} in {stem}')
                    if rows[0] > limits.max_images_per_shard:
                        raise ResourceBoundError(f'{stem} holds more images than the declared bound')
                    record['members'] = {m: {'offset': directory[m][0], 'shape': list(directory[m][1]),
                                             'dtype': directory[m][2].str} for m in STORE_ARRAYS}
                    record['members_not_read'] = sorted(set(directory) - set(STORE_ARRAYS))
                    record['rows'] = rows[0]
                else:
                    _, record['table'] = _footer(pinned, name, limits)
                    decoded += sum(g['decoded_bytes'] for g in record['table']['row_groups'])
                pinned.check()
            finally:
                pinned.close()
            hash_bytes += record['bytes']
            entry['containers'][name] = record
        rows = entry['containers']['store']['rows']
        if entry['containers']['sidecar']['table']['rows'] != rows:
            raise IdentityError(f'Sidecar and store of {stem} hold different numbers of images')
        for name in TABLES:
            if entry['containers'][name]['table']['rows'] != rows * ROWS_PER_IMAGE[name]:
                raise IdentityError(f'Table {name} of {stem} does not hold {ROWS_PER_IMAGE[name]} rows per image')
        out['shards'][stem] = entry
    layout, layout_sha = _json(bank_root / 'layout.json', account, limits.max_json_bytes)
    parts, tokens, nnz = layout.get('parts'), layout.get('tokens'), layout.get('nnz')
    if (not isinstance(parts, list) or type(tokens) is not int or type(nnz) is not int or tokens < 0 or nnz < 0
            or tokens % CELLS or layout.get('cells') != CELLS or type(layout.get('dictionary_size')) is not int):
        raise IdentityError('Regional bank layout is not the 64-cell flat layout')
    bank = {'layout_sha256': layout_sha, 'tokens': tokens, 'nnz': nnz, 'dictionary_size': layout['dictionary_size'],
            'dictionary_sha256': layout.get('dictionary_sha256'), 'parts': {}, 'containers': {}}
    if not isinstance(bank['dictionary_sha256'], str) or not _SHA.match(bank['dictionary_sha256']):
        raise IdentityError('Regional bank layout commits no dictionary digest')
    for part in parts:
        if (not isinstance(part, dict) or type(part.get('row_start')) is not int or type(part.get('row_end')) is not int
                or not 0 <= part['row_start'] <= part['row_end'] <= tokens // CELLS):
            raise IdentityError('Malformed regional bank part')
        if part.get('stem') in out['shards']:
            bank['parts'][part['stem']] = [part['row_start'], part['row_end']]
    for name, width, count in (('indptr.npy', 8, tokens + 1), ('indices_uint16.mmap', 2, nnz),
                               ('values_uint16.mmap', 2, nnz)):
        pinned = Pinned(bank_root / name, account, limits.max_bank_bytes)
        try:
            record = {'bytes': pinned.size, 'identity': pinned.identity, 'data_offset': 0}
            if name.endswith('.npy'):
                offset, shape, dtype = npy_header(pinned)
                if shape != (count,) or dtype != np.dtype('<i8'):
                    raise IdentityError('Regional pointer array has an unexpected shape or dtype')
                record['data_offset'] = offset
            elif pinned.size < count * width:
                raise IdentityError(f'Regional flat member {name} is truncated')
        finally:
            pinned.close()
        bank['containers'][name] = record
        hash_bytes += record['bytes'] if limits.hash_bank else 0
    out['bank'] = bank
    out['ceilings'] = {'containers': 6 * len(shards) + (3 if limits.hash_bank else 0), 'hash_bytes': hash_bytes,
                       # Each row group once. NOT a maximum of a run: a traversal may decode a group again,
                       # and a row may lie in several groups. The maximum of a run is ``traversal_ceiling``.
                       'table_decoded_bytes_each_row_group_once': decoded,
                       'largest_row_group_decoded_bytes': max(
                           [g['decoded_bytes'] for s in out['shards'].values() for n in ('sidecar', *TABLES)
                            for g in s['containers'][n]['table']['row_groups']] or [0]),
                       'per_image_exact_range_bytes_max': 137 + 8 + 65 * 8 + 4 * limits.max_image_code_values}
    if hash_bytes > limits.max_hash_bytes:
        raise ResourceBoundError(f'Hashing the planned containers needs {hash_bytes} bytes, above the declared bound')
    out['plan_cost'] = {'metadata_bytes': account['metadata_bytes'], 'files_opened': account['files_opened'],
                        'hash_bytes': account['hash_bytes'], 'materialised_bytes': account['materialised_bytes']}
    return out, digest(out), {'wall_s': time.perf_counter() - started}


def traversal_ceiling(lineage, rows):
    """Largest number of bytes any traversal of ``rows`` can decode from the planned tables, and the decodes.

    A lookup of one native row in one table decodes every row group whose statistics can contain the row, each
    at most once within that lookup; nothing is assumed to be kept between lookups, so a group shared by many
    rows is priced once per row. One lookup per row and table. The sum is therefore an upper bound for every
    order of lookups, whatever the layout: sorted, overlapping or fully interleaved row groups. Rows outside
    the planned shards contribute nothing (they cannot be read).
    """
    total = decodes = 0
    largest = 0
    for stem, part in lineage['bank']['parts'].items():
        inside = [r for r in rows if part[0] <= r < part[1]]
        if not inside:
            continue
        for name in ('sidecar', *TABLES):
            groups = lineage['shards'][stem]['containers'][name]['table']['row_groups']
            for row in inside:
                hit = [g['decoded_bytes'] for g in groups if g['min'] <= row <= g['max']]
                total, decodes, largest = total + sum(hit), decodes + len(hit), max(largest, len(hit))
    return {'table_decoded_bytes_max': total, 'row_group_decodes_max': decodes,
            'row_groups_per_lookup_max': largest, 'lookups': 'one per admitted row and table'}


class BoundedShardSource:
    """The adapter's two-phase source over a planned generation: metadata first, then exact ranges.

    ``lineage`` is the plan document; ``expected_plan_sha256`` must be supplied by whoever admitted it. At
    construction the plan is recomputed from current metadata and must reproduce the digest exactly, so the
    files in use are the generation that was planned. Containers are then opened and hashed once, when their
    shard is first used, and stay pinned until the reader moves to the next shard.
    """
    SOURCE_KIND = 'actual'
    EXPECT_FIXTURE = False

    def __init__(self, graph_root, bank_root, lineage, expected_plan_sha256, *, admitted_rows=None, code=None):
        started = (time.perf_counter(), time.process_time())
        if digest(lineage) != expected_plan_sha256:
            raise IdentityError('Lineage document differs from the independently expected plan digest')
        self.graph_root, self.bank_root = Path(graph_root), Path(bank_root)
        self.limits = Limits(**lineage['limits'])
        current, current_sha, _ = plan(self.graph_root, self.bank_root, list(lineage['shards']), self.limits,
                                       expect_fixture=self.EXPECT_FIXTURE)
        if current_sha != expected_plan_sha256:
            raise IdentityError('Source metadata no longer reproduces the planned lineage')
        self.plan, self.plan_sha256 = current, current_sha
        self.accounting = Account(self.limits)
        self.accounting.update(plan_metadata_bytes=current['plan_cost']['metadata_bytes'], binding_checks=0,
                               metadata_calls=0, region_sparse_calls=0, graph_calls=0, shards_opened=0)
        self._code = dict(code or {})
        if admitted_rows is None and self.limits.unrequested_decode == 'refuse':
            raise ProtectedRowError('A reader that refuses unrequested rows needs the admitted native rows')
        self.admitted = None if admitted_rows is None else frozenset(int(i) for i in admitted_rows)
        # Decode budget of this reader, fixed before any read. With admitted rows it is the ceiling of every
        # possible traversal of them; without (only possible under 'count') it is the declared limit itself.
        if self.admitted is None:
            self.traversal = {'table_decoded_bytes_max': self.limits.max_table_decoded_bytes_total,
                              'row_group_decodes_max': None, 'row_groups_per_lookup_max': None,
                              'lookups': 'unknown rows: the declared limit is the budget'}
        else:
            self.traversal = traversal_ceiling(current, sorted(self.admitted))
            if self.traversal['table_decoded_bytes_max'] > self.limits.max_table_decoded_bytes_total:
                raise ResourceBoundError(
                    f"Reading the admitted rows may decode {self.traversal['table_decoded_bytes_max']} bytes of "
                    f"row groups ({self.traversal['row_group_decodes_max']} decodes, up to "
                    f"{self.traversal['row_groups_per_lookup_max']} per lookup), above the declared total of "
                    f'{self.limits.max_table_decoded_bytes_total}; repartition the tables, do not sample')
        self.accounting.update(decoded_bytes_charged=0, decoded_bytes=0)
        self._open, self._stem, self._bank, self._index = {}, None, None, {}
        self._binding = {
            'generation': current['generation'], 'synthetic': self.EXPECT_FIXTURE,
            # The catalogue of this reader is its lineage document; no SQLite catalogue is opened.
            'catalogue_sha256': current_sha, 'catalogue_kind': 'shard_lineage_plan',
            'dictionary_sha256': current['bank']['dictionary_sha256'],
            'dictionary_size': current['bank']['dictionary_size'], 'families': ['region_sparse', 'graph'],
            'reader': 'city.shards.BoundedShardSource', 'reader_code': self._code,
            'verification_sha256': current['verification_sha256'], 'shards': sorted(current['shards'])}
        self.accounting.update(init_wall_s=time.perf_counter() - started[0],
                               init_cpu_s=time.process_time() - started[1])

    # ------------------------------------------------------------------ lifecycle
    def close(self):
        for pinned, *_ in self._open.values():
            pinned.close()
        self._open, self._stem = {}, None
        for pinned in (self._bank or {}).values():
            pinned.close()
        self._bank = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def binding(self):
        """Every pinned container must still be the planned inode; cheap, called at each boundary."""
        self.accounting['binding_checks'] += 1
        for pinned, *_ in self._open.values():
            pinned.check()
        for pinned in (self._bank or {}).values():
            pinned.check()
        for stem, entry in self.plan['shards'].items():
            for name, record in entry['containers'].items():
                self.accounting['identity_checks'] += 1
                try:
                    current = _identity(os.stat(self.graph_root / record['path'], follow_symlinks=False))
                except OSError:
                    current = None
                if current != record['identity']:
                    raise IdentityError(f'A planned container changed during the run: {stem}/{name}')
        return json.loads(canonical(self._binding))

    def source_operations(self, images):
        """Counts and byte ceilings of a complete first read of ``images`` images over the planned shards."""
        shards = len(self.plan['shards'])
        return {'shards_opened_max': shards, 'containers_hashed_max': self.plan['ceilings']['containers'],
                'hash_bytes_max': self.plan['ceilings']['hash_bytes'], 'metadata_calls': images,
                'region_sparse_calls': images, 'graph_calls': images, 'store_rows_read': images,
                'bank_images_read': images, 'rows_returned': images * (1 + sum(ROWS_PER_IMAGE.values())),
                'table_decoded_bytes_max': self.traversal['table_decoded_bytes_max'],
                'row_group_decodes_max': self.traversal['row_group_decodes_max'],
                'row_groups_per_lookup_max': self.traversal['row_groups_per_lookup_max'],
                'scope': 'hashing is a ceiling reached when every planned shard is used, once per run in shard '
                         'order; calls and returned rows are exact; decoded bytes and decodes are the ceiling of '
                         'any traversal of the admitted rows (one lookup per row and table, every containing row '
                         'group priced at each lookup) and are enforced as a budget'}

    # ------------------------------------------------------------------ shard session
    def _session(self, stem):
        if stem not in self.plan['shards']:
            raise IdentityError(f'Shard {stem} is not part of the planned lineage')
        if self._stem == stem:
            return
        for pinned, *_ in self._open.values():
            pinned.close()
        self._open, self._stem, self._index = {}, None, {}
        entry = self.plan['shards'][stem]
        try:
            for name, record in entry['containers'].items():
                pinned = Pinned(self.graph_root / record['path'], self.accounting, self.limits.max_container_bytes)
                self._open[name] = (pinned, None, None)
                if pinned.identity != record['identity']:
                    raise IdentityError(f'{record["path"]} is not the planned file')
                if pinned.sha256() != record['sha256_committed']:
                    raise IdentityError(f'{record["path"]} does not match the digest its receipt commits')
                if name != 'store':
                    import pyarrow.parquet as pq
                    stream = pinned.stream('metadata')          # the footer is metadata; row groups are not
                    handle = pq.ParquetFile(stream)
                    stream.kind = 'materialised'
                    self._open[name] = (pinned, handle, {})
        except BaseException:
            for pinned, *_ in self._open.values():
                pinned.close()
            self._open = {}
            raise
        self._stem = stem
        self.accounting['shards_opened'] += 1

    def _bank_files(self):
        if self._bank is None:
            opened = {}
            try:
                for name, record in self.plan['bank']['containers'].items():
                    pinned = Pinned(self.bank_root / name, self.accounting, self.limits.max_bank_bytes)
                    opened[name] = pinned
                    if pinned.identity != record['identity']:
                        raise IdentityError(f'Regional bank member {name} is not the planned file')
                    if self.limits.hash_bank:
                        pinned.sha256()                   # counted once; content is also verified per image
            except BaseException:
                for pinned in opened.values():
                    pinned.close()
                raise
            self._bank = opened
        return self._bank

    def _rows(self, name, global_index):
        """Rows of one image from one table: decode only row groups whose statistics can contain it."""
        pinned, handle, cache = self._open[name]
        groups = self.plan['shards'][self._stem]['containers'][name]['table']['row_groups']
        rows = []
        for index, group in enumerate(groups):
            if not group['min'] <= global_index <= group['max']:
                continue
            if index not in cache:
                if self.limits.unrequested_decode == 'refuse':
                    span = group['max'] - group['min'] + 1
                    if span > self.limits.max_row_group_rows or any(
                            i not in self.admitted for i in range(group['min'], group['max'] + 1)):
                        raise ProtectedRowError(
                            f'A row group of {name} may hold rows that are not admitted; it is not decoded. '
                            'The footer statistics do not prove otherwise')
                cache.clear()                             # one decoded row group per table at a time
                cache['counted'] = set()
                pinned.check()
                budget = self.traversal['table_decoded_bytes_max']
                if self.accounting['decoded_bytes_charged'] + group['decoded_bytes'] > budget:
                    raise ResourceBoundError(f'Decoding another row group of {name} would exceed the decode '
                                             f'budget of {budget} bytes fixed for this reader')
                self.accounting['decoded_bytes_charged'] += group['decoded_bytes']   # charged before decoding
                table = handle.read_row_group(index, columns=list(COLUMNS[name]), use_threads=False)
                self.accounting['decoded_bytes'] += table.nbytes
                if table.nbytes > group['decoded_bytes']:
                    raise ResourceBoundError(f'Decoded row group of {name} holds {table.nbytes} bytes, above the '
                                             'ceiling planned from its schema; a variable-width cell is larger '
                                             'than declared')
                self.accounting['row_groups_decoded'] += 1
                self.accounting['row_group_rows_decoded'] += table.num_rows
                self.accounting['max_decoded_bytes'] = max(self.accounting['max_decoded_bytes'], table.nbytes)
                cache[index] = (table, np.asarray(table.column('global_index')))
            table, ids = cache[index]
            hit = np.flatnonzero(ids == global_index)
            if index not in cache.setdefault('counted', set()) and self.admitted is not None:
                cache['counted'].add(index)
                self.accounting['rows_decoded_not_requested'] += int((~np.isin(ids, list(self.admitted))).sum())
            rows += table.take(hit).to_pylist()
        self.accounting['rows_returned'] += len(rows)
        return rows

    # ------------------------------------------------------------------ source protocol
    def locate(self, embedding_file):
        if not isinstance(embedding_file, str) or not embedding_file.endswith('.pt'):
            raise IdentityError('Expected a native embedding shard name ending in .pt')
        return embedding_file[:-3]

    def metadata_for(self, row):
        """Identity of one ledger row from the hash-verified sidecar of its shard. No measured array is read."""
        self.accounting['metadata_calls'] += 1
        if type(row.get('global_index')) is not int or (
                self.admitted is not None and row['global_index'] not in self.admitted):
            raise ProtectedRowError('Native row is not among the admitted rows of this reader')
        self._session(self.locate(row['embedding_file']))
        found = self._rows('sidecar', row['global_index'])
        if len(found) != 1:
            raise IdentityError(f"Expected one sidecar row for {row['image_uid']}; found {len(found)}")
        return found[0]

    def metadata(self, image_uid):
        raise IdentityError('This source resolves identity by shard and native row; use metadata_for(ledger row)')

    def read(self, metadata, families):
        out, stem = {}, self.locate(metadata['embedding_file'])
        if self.admitted is not None and metadata.get('global_index') not in self.admitted:
            raise ProtectedRowError('Native row is not among the admitted rows of this reader')
        self._session(stem)
        if 'graph' in families:
            self.accounting['graph_calls'] += 1
            out['graph'] = self._graph(stem, metadata)
        if 'region_sparse' in families:
            self.accounting['region_sparse_calls'] += 1
            out['region_sparse'] = self._codes(stem, metadata)
        return out

    def _graph(self, stem, identity):
        index = identity['global_index']
        tables = {name: self._rows(name, index) for name in TABLES}
        if len(tables['scenes']) != 1:
            raise IdentityError('Expected one scene row')
        scene = tables.pop('scenes')[0]
        for key in ('image_uid', 'embedding_file', 'row_index_in_file', 'sample_key', 'image_type', 'pixel_sha256',
                    'atom_codes_sha256', 'support_patches'):
            if scene.get(key) != identity.get(key):
                raise IdentityError(f'Scene and sidecar disagree: {key}')
        if scene.get('schema') != SCHEMA or scene.get('status') != 'ok':
            raise IdentityError('Scene has an unsupported schema or failed extraction')
        for name, rows in tables.items():
            keys = [tuple(r.get(k) for k in KEYS[name]) for r in rows]
            if len(set(keys)) != len(keys) or len(rows) != ROWS_PER_IMAGE[name] or any(
                    k[0] not in LAYERS or any(x not in range(7, 15) for x in k[1:]) for k in keys):
                raise IdentityError(f'Incomplete, duplicate or invalid {name} rows')
            rows.sort(key=lambda r: tuple(r[k] for k in KEYS[name]))
        store, _, _ = self._open['store']
        members = self.plan['shards'][stem]['containers']['store']['members']
        row = identity['array_row']
        if type(row) is not int or not 0 <= row < members['global_index']['shape'][0]:
            raise IdentityError('Sidecar array_row is outside the store')
        dtype = np.dtype(members['global_index']['dtype'])
        stored = np.frombuffer(store.read(members['global_index']['offset'] + row * dtype.itemsize, dtype.itemsize,
                                          'materialised'), dtype)[0]
        if int(stored) != index:
            raise IdentityError('Store row and sidecar name different images')
        packed = np.frombuffer(store.read(members['support']['offset'] + row * 137, 137, 'materialised'), np.uint8)
        store.check()
        self.accounting['store_rows_read'] += 1
        bits = np.unpackbits(packed, bitorder='big')
        if bits[GRID:].any():
            raise IdentityError('Nonzero support padding')
        retained = bits[:GRID].astype(bool)
        if int(retained.sum()) != identity.get('support_patches'):
            raise IdentityError('Stored support differs from the sidecar patch count')
        return {'identity': {k: identity[k] for k in ('global_index', 'image_uid', 'embedding_file',
                                                      'row_index_in_file', 'array_row')},
                **tables, 'arrays': {'retained': {'dtype': 'bool', 'shape': [GRID], 'values': retained.tolist()}}}

    def _codes(self, stem, identity):
        bank, plan_bank = self._bank_files(), self.plan['bank']
        row, local = identity['global_index'], identity['row_index_in_file']
        part = plan_bank['parts'].get(stem)
        if part is None or not part[0] <= row < part[1] or row - part[0] != local:
            raise IdentityError('Native global row and shard-local row disagree with the bank layout')
        offset = plan_bank['containers']['indptr.npy']['data_offset']
        pointers = np.frombuffer(bank['indptr.npy'].read(offset + row * CELLS * 8, (CELLS + 1) * 8, 'materialised'),
                                 '<i8')
        low, high = int(pointers[0]), int(pointers[-1])
        if not 0 <= low <= high <= plan_bank['nnz'] or (np.diff(pointers) < 0).any():
            raise IdentityError('Invalid regional sparse pointers')
        if high - low > self.limits.max_image_code_values:   # checked before the value ranges are read
            raise ResourceBoundError(f'Image holds {high - low} code values, above the declared bound')
        indices = np.frombuffer(bank['indices_uint16.mmap'].read(low * 2, (high - low) * 2, 'materialised'), '<u2')
        values = np.frombuffer(bank['values_uint16.mmap'].read(low * 2, (high - low) * 2, 'materialised'),
                               '<u2').view('<f2')
        for pinned in bank.values():
            pinned.check()
        if (len(indices) and int(indices.max()) >= plan_bank['dictionary_size']) or not np.isfinite(values).all() or (
                values < 0).any():
            raise IdentityError('Invalid regional activations')
        relative = pointers - low
        cells = {}
        for cell in np.flatnonzero(cells_of(identity['E_bits_hex'])):
            start, end = int(relative[cell]), int(relative[cell + 1])
            if start < end:
                cells[str(int(cell))] = [indices[start:end].tolist(), values[start:end].astype(np.float32).tolist()]
        if codes_digest(cells) != identity['atom_codes_sha256']:
            raise IdentityError('Regional coefficients differ from the digest the scene graph commits')
        self.accounting['bank_images_read'] += 1
        return {'status': 'available', 'arrays': {'indptr': relative, 'indices': indices, 'values': values}}


class GeneratedShardSource(BoundedShardSource):
    """The same reader over a generation that carries the generated-fixture marker, and only such a generation."""
    SOURCE_KIND = 'synthetic_fixture'
    EXPECT_FIXTURE = True
