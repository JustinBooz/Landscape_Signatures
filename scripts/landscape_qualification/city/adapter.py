"""Bounded, metadata-first streaming of the two measured families the roster uses.

Order of work for every image, enforced here and counted in ``CityStream.access``:

1. the admission (contract + verified approval) must cover the image;
2. the source's *metadata* identity is fetched and compared with the ledger:
   image_uid, national global row, shard, shard-local row, compact array row and
   support. A mismatch stops the stream before any measured payload is touched;
3. only the declared families are read: ``region_sparse`` (regional codes) and
   ``graph`` (nodes / edges / triples / retained support). Dense banks, scene
   codes, attention arrays and layer caches are never requested;
4. identities nested in the payload must agree again.

Hashing a container file as opaque bytes (to verify it is the bound file) is
integrity work on bytes, not selection or evaluation of observations. Sources
report it separately as ``container_hash_bytes``.

Identity, generation, support, availability and the ledger row stay separate;
none substitutes for another, and nothing unavailable becomes zero.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import contract as _contract
from .contract import Admission
from .receipts import ResourceBoundError, process_io

FAMILIES = ('region_sparse', 'graph')
MAX_BATCH_ROWS = 1024
AVAILABLE = 'available'
METADATA_FIELDS = ('image_uid', 'global_index', 'embedding_file', 'row_index_in_file', 'array_row')
#: Final-layer vectors pooled on each layer's partition exist in the attention store. They are not
#: intermediate-layer measurements; this adapter has no family through which they could be requested.
FINAL_LAYER_POOLED = ('raw_q', 'raw_s', 'al_q', 'al_s')


class IdentityError(ValueError):
    """Source and ledger disagree about which photograph a row is."""


class ProtectedRowError(PermissionError):
    """A read was requested for a row the admission does not cover."""


def cells_of(integer_hex):
    """The campaign's integer-hex 8x8 E mask (same rule as scene_graph_contract.cells_of)."""
    value = int(integer_hex, 16)
    if value < 0 or value >= 1 << 64:
        raise IdentityError('E mask is not a uint64')
    return np.array([bool((value >> cell) & 1) for cell in range(64)])


SYNTHETIC_FIXTURE, ACTUAL = 'synthetic_fixture', 'actual'


def _file_identity(status):
    """One stat snapshot. ctime cannot be set back by a writer, unlike mtime."""
    return (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns)


def file_sha256(path, counter=None, with_identity=False):
    """SHA-256 of a file as opaque bytes, refused unless the file is the same before, during and after.

    The identity is taken once from the path, once from the open descriptor before hashing and again from both
    after hashing; any difference means the digest may not describe the file and is an error.
    """
    path = Path(path)
    before = _file_identity(os.stat(path))
    h, size = hashlib.sha256(), 0
    with path.open('rb') as handle:
        opened = _file_identity(os.fstat(handle.fileno()))
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
            size += len(block)
        closed = _file_identity(os.fstat(handle.fileno()))
    after = _file_identity(os.stat(path))
    if not before == opened == closed == after or size != before[2]:
        raise IdentityError(f'{path.name} changed while it was being hashed')
    if counter is not None:
        counter['container_hash_bytes'] = counter.get('container_hash_bytes', 0) + size
        counter['container_hash_files'] = counter.get('container_hash_files', 0) + 1
    return (h.hexdigest(), after) if with_identity else h.hexdigest()


def module_files(names):
    """Source file of each imported module, by name."""
    out = {}
    for name in sorted(names):
        path = getattr(sys.modules.get(name), '__file__', None)
        if path is None:
            raise IdentityError(f'Reader module is not imported and cannot be bound: {name}')
        out[name] = Path(path)
    return out


def module_hashes(names, counter=None):
    """SHA-256 of the source files of imported modules, read now.

    This is the source on disk at the time of the call. An already imported module does not change when its file
    does; a difference between two calls therefore proves drift of the files, and the bound digest describes the
    executed code only if the files were unchanged between import and the first call. That interval is not
    observable from here and is a stated limit.
    """
    out = {}
    for name, path in module_files(names).items():
        data = path.read_bytes()
        out[name] = hashlib.sha256(data).hexdigest()
        if counter is not None:
            counter['code_hash_bytes'] = counter.get('code_hash_bytes', 0) + len(data)
            counter['code_hash_files'] = counter.get('code_hash_files', 0) + 1
    return out


def _defining_file(function):
    function = getattr(function, 'func', function)        # functools.partial
    function = getattr(function, '__func__', function)    # bound method
    code = getattr(function, '__code__', None)
    return None if code is None else Path(code.co_filename)


class SelectiveCatalogueSource:
    """City-owned selective reads over an open ``RepresentationReader``; the historical readers are unchanged.

    ``metadata`` resolves the catalogue row only. ``read`` fetches the regional sparse row (through the
    reader's own bank accessor, followed by the reader's regional-code verification against the scene-graph
    producer digest) and the spatial graph (through ``read_spatial`` with the reader's verified shard handle).
    ``RepresentationReader.read_image`` is not called: it would also open the dense scene and region banks, the
    compressed scene codes, attention arrays and layer caches.

    Binding (computed, never supplied):
    * catalogue and dictionary files are hashed as opaque bytes with a before/during/after identity check, and
      their (device, inode, size, mtime, ctime) snapshot is compared at every ``binding()`` call;
    * the generation is the directory the catalogue itself records as its source; a reader whose catalogue
      metadata names another source is refused;
    * every function this class calls must be defined in one of the bound module files, and those files are
      re-hashed at every ``binding()`` call.

    UNQUALIFIED ON ACTUAL ROWS. Exercised only through generated stand-ins. In particular the historical
    ``Catalog.resolve`` and ``read_spatial`` hash sidecars, receipts, graph tables and part-atom containers
    for every image; this class cannot count those bytes separately. ``accounting`` reports the process
    read-byte counter around each call instead (hashing and materialisation together). A catalogue with a
    write-ahead log or journal beside it is refused: its snapshot policy is not qualified.
    """
    SOURCE_KIND = ACTUAL
    READER_MODULES = ('scripts.representation_catalog.reader', 'scripts.representation_catalog.catalog',
                      'scripts.representation_catalog.banks', 'scripts.representation_catalog.spatial',
                      'graph_pipeline.attention_lane.packed_rows', 'graph_pipeline.attention_lane.scene_graph_contract')
    SIDE_FILES = ('-wal', '-journal', '-shm')

    def __init__(self, reader, *, read_spatial=None, verify_regional_codes=None, modules=None):
        wall, cpu, io = time.perf_counter(), time.process_time(), _rchar()
        if read_spatial is None or verify_regional_codes is None:
            from scripts.representation_catalog.reader import verify_regional_codes as verify
            from scripts.representation_catalog.spatial import read_spatial as spatial
            read_spatial, verify_regional_codes = read_spatial or spatial, verify_regional_codes or verify
        if modules is None:
            for name in self.READER_MODULES:              # bind the code this path can execute
                importlib.import_module(name)
        self._reader, self._spatial, self._verify = reader, read_spatial, verify_regional_codes
        self._modules = tuple(self.READER_MODULES if modules is None else modules)
        self.accounting = {'container_hash_bytes': 0, 'container_hash_files': 0, 'code_hash_bytes': 0,
                           'code_hash_files': 0, 'binding_checks': 0, 'metadata_calls': 0, 'metadata_read_bytes': 0,
                           'region_sparse_calls': 0, 'graph_calls': 0, 'payload_read_bytes': 0,
                           'nested_hashing': 'not separable: performed inside the historical readers; included in '
                                             'metadata_read_bytes and payload_read_bytes'}
        files = set(module_files(self._modules).values())
        self._calls = {'catalog.resolve': reader.catalog.resolve, 'banks._region_sparse': reader.banks._region_sparse,
                       'reader._open_shard': reader._open_shard, 'read_spatial': read_spatial,
                       'verify_regional_codes': verify_regional_codes}
        for name, function in self._calls.items():
            where = _defining_file(function)
            if where is None or where.resolve() not in {f.resolve() for f in files}:
                raise IdentityError(f'{name} is not defined in a bound reader module; its code cannot be bound')
        config = reader.banks.config
        source = Path(reader.catalog.source)
        recorded = (getattr(reader.catalog, 'meta', None) or {}).get('source')
        if recorded is not None and Path(recorded) != source:
            raise IdentityError('The reader is not using the generation its catalogue records as checked')
        self._pinned = {'catalogue': Path(reader.catalog.path), 'dictionary': Path(config['region_dictionary'])}
        self._side_files()
        hashed = {name: file_sha256(path, self.accounting, with_identity=True) for name, path in self._pinned.items()}
        self._stat = {name: identity for name, (_, identity) in hashed.items()}
        self._binding = {
            'generation': source.name, 'generation_recorded_by_catalogue': recorded is not None, 'synthetic': False,
            'catalogue_sha256': hashed['catalogue'][0], 'dictionary_sha256': hashed['dictionary'][0],
            'dictionary_size': int(config['dictionary_size']), 'families': list(FAMILIES),
            'reader_code': module_hashes(self._modules, self.accounting)}
        self.accounting.update(init_wall_s=time.perf_counter() - wall, init_cpu_s=time.process_time() - cpu,
                               init_read_bytes=_rchar() - io)

    def _side_files(self):
        path = self._pinned['catalogue']
        present = [suffix for suffix in self.SIDE_FILES if path.with_name(path.name + suffix).exists()]
        if present:
            raise IdentityError(f'Catalogue has {present} beside it; its snapshot is not a single bound file')

    def binding(self):
        """Raises if a bound container, a reader source file or the bound call targets changed."""
        self.accounting['binding_checks'] += 1
        self._side_files()
        for name, path in self._pinned.items():
            try:
                current = _file_identity(os.stat(path))
            except OSError:
                current = None
            if current != self._stat[name]:
                raise IdentityError(f'A bound source container changed during the run: {name}')
        if module_hashes(self._modules, self.accounting) != self._binding['reader_code']:
            raise IdentityError('Reader source changed during the run; the bound code identity no longer holds')
        reader = self._reader
        live = {'catalog.resolve': reader.catalog.resolve, 'banks._region_sparse': reader.banks._region_sparse,
                'reader._open_shard': reader._open_shard}
        if any(_defining_file(live[name]) != _defining_file(self._calls[name]) for name in live):
            raise IdentityError('Reader call targets were replaced during the run')
        return {**self._binding, 'reader_code': dict(self._binding['reader_code'])}

    def metadata(self, image_uid):
        before = _rchar()
        try:
            return self._reader.catalog.resolve(image_uid=image_uid)
        except KeyError as error:
            raise IdentityError(f'Image is unknown to the catalogue: {image_uid}') from error
        finally:
            self.accounting['metadata_calls'] += 1
            self.accounting['metadata_read_bytes'] += _rchar() - before

    def read(self, metadata, families):
        out, before = {}, _rchar()
        try:
            if 'region_sparse' in families:
                self.accounting['region_sparse_calls'] += 1
                bank = self._reader.banks._region_sparse(int(metadata['global_index']), metadata['embedding_file'],
                                                         int(metadata['row_index_in_file']))
                self._verify(metadata, bank)              # producer digest over retained cells, as in the reader
                out['region_sparse'] = bank
            if 'graph' in families:
                self.accounting['graph_calls'] += 1
                out['graph'] = self._spatial(self._reader.catalog.source, metadata['embedding_file'],
                                             metadata['global_index'], metadata['image_uid'],
                                             reader_factory=self._reader._open_shard)
        finally:
            self.accounting['payload_read_bytes'] += _rchar() - before
        return out


def _rchar():
    return process_io().get('rchar', 0)


def nested_bytes(value):
    """Approximate bytes held by a payload: array buffers plus a flat charge per Python element."""
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, (bytes, str)):
        return len(value)
    if isinstance(value, dict):
        return 64 + sum(64 + nested_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return 64 + sum(8 + nested_bytes(v) for v in value)
    return 32


def _same(name, ledger, other, uid):
    if other is None or ledger != other or type(ledger) is not type(other):
        raise IdentityError(f'Conflicting {name} for {uid}: ledger {ledger!r}, source {other!r}')


def check_metadata(metadata, row):
    """Everything that can be verified without measured payload."""
    uid = row['image_uid']
    if not isinstance(metadata, dict):
        raise IdentityError(f'Source returned no metadata for {uid}')
    for name in METADATA_FIELDS:
        _same(name, row[name], metadata.get(name), uid)
    if metadata.get('status', 'ok') != 'ok':
        raise IdentityError(f'Source marks {uid} as not measured')
    if row['support_patches'] is not None:
        _same('support_patches', row['support_patches'], metadata.get('support_patches'), uid)
    if metadata.get('E_bits_hex') is None:
        return None
    return cells_of(metadata['E_bits_hex'])


def normalise(metadata, cells, payload, row):
    """Check nested payload identities and keep only what the roster uses."""
    uid, availability = row['image_uid'], {}
    out = {'identity': {k: row[k] for k in (*METADATA_FIELDS, 'generation')}, 'ledger': row}
    graph = payload.get('graph')
    retained = None
    if isinstance(graph, dict) and 'identity' in graph:
        for name in ('image_uid', 'global_index', 'row_index_in_file', 'array_row'):
            _same('graph ' + name, row[name], graph['identity'].get(name), uid)
        tables = {name: graph.get(name) for name in ('nodes', 'edges', 'relations')}
        complete = all(isinstance(v, list) and v for v in tables.values())
        availability['spatial'] = AVAILABLE if complete else 'incomplete_tables'
        out['spatial'] = tables if complete else None
        stored = ((graph.get('arrays') or {}).get('retained') or {}).get('values')
        if stored is not None:
            retained = np.asarray(stored, dtype=bool)
            if retained.shape != (1089,):
                raise IdentityError(f'Retained support of {uid} is not the 33x33 grid')
            if metadata.get('support_patches') is not None and int(retained.sum()) != metadata['support_patches']:
                raise IdentityError(f'Retained support of {uid} differs from its recorded patch count')
    else:
        availability['spatial'], out['spatial'] = 'missing', None
    out['support'] = {'ledger_patches': row['support_patches'], 'catalogue_patches': metadata.get('support_patches'),
                      'e_cells': None if cells is None else int(cells.sum()),
                      'retained_patches': None if retained is None else int(retained.sum())}
    bank = payload.get('region_sparse') or {'status': 'missing'}
    status = bank['status']
    if status == AVAILABLE and cells is None:
        status = 'unknown_support_cells'
    elif status == AVAILABLE and retained is None:
        status = 'unknown_retained_support'
    availability['content'] = status
    out['content'] = None
    if status == AVAILABLE:
        arrays = bank['arrays']
        out['content'] = {'indptr': np.asarray(arrays['indptr'], dtype=np.int64),
                          'indices': np.asarray(arrays['indices'], dtype=np.int64),
                          'values': np.asarray(arrays['values'], dtype=np.float64), 'cells': cells,
                          'retained': retained}
        if out['content']['indptr'].shape != (65,):
            raise IdentityError(f'Regional sparse row of {uid} is not 64 cells')
    out['availability'] = availability
    return out


class CityStream:
    """Yield normalised images in bounded batches, in the order requested."""

    def __init__(self, source, admission, *, batch_rows=64, timer=None, max_payload_bytes=None):
        if not isinstance(admission, Admission):
            raise ProtectedRowError('A stream needs an admission: a validated contract bound to a verified approval')
        if type(batch_rows) is not int or not 1 <= batch_rows <= MAX_BATCH_ROWS:
            raise ValueError(f'batch_rows must be within 1..{MAX_BATCH_ROWS}')
        self.source, self.admission, self.contract = source, admission, admission.contract
        self.batch_rows, self.timer, self.max_held = batch_rows, timer, 0
        self.max_payload_bytes, self.max_payload_seen = max_payload_bytes, 0
        self.access = {'boundary_checks': 0, 'metadata_lookups': 0, 'refused_before_metadata': 0,
                       'refused_before_payload': 0, 'payload_reads': {family: 0 for family in FAMILIES}}
        self.bound = self.check_boundary()

    def check_boundary(self):
        """Admission, approval artifact, contract and the classification of the source actually in use.

        Repeated at construction and before every batch. A source states its kind as a class constant; its
        binding must say the same, and an actual source is refused outright while real rows are disabled,
        whatever the admission says.
        """
        self.access['boundary_checks'] += 1
        binding = self.source.binding()
        kind = getattr(type(self.source), 'SOURCE_KIND', None)
        if kind not in (SYNTHETIC_FIXTURE, ACTUAL) or not isinstance(binding, dict):
            raise IdentityError('Source does not declare whether it is a synthetic fixture or an actual source')
        if type(binding.get('synthetic')) is not bool or binding['synthetic'] is not (kind == SYNTHETIC_FIXTURE):
            raise IdentityError('Source binding contradicts the declared kind of the source')
        if kind == ACTUAL and not _contract.REAL_ROWS_ENABLED:
            raise ProtectedRowError('Actual sources are refused: real rows are disabled in this instrument')
        try:
            self.admission.verify(binding)
        except _contract.ContractError as error:
            if 'Source' in str(error) or 'cannot be mixed' in str(error):
                raise IdentityError(str(error)) from error
            raise
        return binding

    def triplet_images(self, triplets=None):
        """Distinct members of the usable triplets, in first-use order."""
        seen = {}
        for row in (self.contract.usable if triplets is None else triplets):
            for key in ('anchor', 'repeat', 'control'):
                seen.setdefault(row[key], None)
        return list(seen)

    def authorise(self, uids):
        uids = list(uids)
        self.check_boundary()
        if len(set(uids)) != len(uids):
            raise IdentityError('A stream cannot request the same image twice')
        for uid in uids:
            if uid not in self.contract.images:
                self.access['refused_before_metadata'] += 1
                raise IdentityError(f'Image is unknown to the contract: {uid}')
            if uid not in self.admission.uids:
                self.access['refused_before_metadata'] += 1
                raise ProtectedRowError(f"Role {self.contract.images[uid]['role']!r} of {uid} is not covered "
                                        'by the admission')
        return uids

    def batches(self, uids):
        """All requested rows are authorised before the first lookup."""
        uids = self.authorise(uids)
        for start in range(0, len(uids), self.batch_rows):
            yield self.read(uids[start:start + self.batch_rows])

    def _timed(self, stage, function):
        if self.timer is None:
            return function()
        with self.timer.stage(stage, rows=1):
            return function()

    def read(self, uids):
        uids = self.authorise(uids)
        if len(uids) > self.batch_rows:
            raise ValueError('Batch exceeds the configured row bound')
        batch = []
        for uid in uids:
            row = self.contract.images[uid]
            self.access['metadata_lookups'] += 1
            by_row = getattr(self.source, 'metadata_for', None)      # sources that locate by shard and native row
            metadata = self._timed('metadata', (lambda: by_row(dict(row))) if by_row else
                                   (lambda: self.source.metadata(uid)))
            try:
                cells = check_metadata(metadata, row)
            except IdentityError:
                self.access['refused_before_payload'] += 1
                raise
            payload = self._timed('read', lambda: self.source.read(metadata, FAMILIES))
            if set(payload) - set(FAMILIES):
                raise IdentityError('Source returned a family that was not requested')
            for family in payload:
                self.access['payload_reads'][family] += 1
            held = nested_bytes(payload)
            self.max_payload_seen = max(self.max_payload_seen, held)
            if self.max_payload_bytes is not None and held > self.max_payload_bytes:
                raise ResourceBoundError(f'Payload of one image holds about {held} bytes, above the declared bound; '
                                         'detected after the read, the reader itself is not bounded here')
            batch.append(normalise(metadata, cells, payload, row))
        self.max_held = max(self.max_held, len(batch))
        return batch
