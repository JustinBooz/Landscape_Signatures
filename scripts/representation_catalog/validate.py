"""Bounded engineering validation of the unified reader against stored sources.

Run via the shared memory gate, for example::

    python -m scripts.representation_catalog.validate --catalog cities.sqlite \
      --output /media/jubooz/EXTERNAL_2/representation_validation_<generation>

This is an access/identity/serialization check, not scientific validation. It
does not initialize models, infer features, alter banks, or hash bulk banks.
The default sample is 32 early native rows and one additional row from each of
eight sources. Two scene-CSR prefix passes together may decode at most 16 GiB.
Only concise receipts are written; full representations are not duplicated.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import zipfile

import numpy as np

from .reader import RepresentationReader


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(got, expected, name):
    got, expected = np.asarray(got), np.asarray(expected)
    require(got.shape == expected.shape and got.dtype == expected.dtype,
            name + ': shape/dtype mismatch')
    require(np.array_equal(got, expected, equal_nan=True), name + ': values/order mismatch')


def atomic_json(path, value):
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def process_io():
    """Linux counters: rchar includes cache hits; read_bytes measures storage I/O."""
    try:
        return {key: int(value) for key, value in
                (line.split(':') for line in Path('/proc/self/io').read_text().splitlines())}
    except (OSError, ValueError):
        return {}


def array_bytes(value):
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, dict):
        return sum(array_bytes(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return sum(array_bytes(x) for x in value)
    return 0


def _header(stream):
    version = np.lib.format.read_magic(stream)
    readers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
    require(version in readers, 'Unsupported reference NPY version')
    shape, order, dtype = readers[version](stream)
    require(not order and not dtype.hasobject, 'Unsupported reference NPY layout')
    return tuple(shape), dtype, stream.tell()


class References:
    """Independent selected reads, retaining only metadata and read-only maps."""

    def __init__(self, config):
        self.config, self.cache, self.bindings = config, {}, {}
        self.selected_bytes = 0

    def pin(self, path):
        path = Path(path)
        stat = path.stat()
        state = (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)
        previous = self.bindings.setdefault(str(path), state)
        require(previous == state, 'Reference source changed: ' + path.name)
        return path

    def json(self, path):
        path = self.pin(path)
        key = ('json', str(path))
        if key not in self.cache:
            require(path.stat().st_size <= 64 << 20, 'Reference metadata exceeds bound')
            self.cache[key] = json.loads(path.read_text())
        return self.cache[key]

    def npy(self, path):
        path = self.pin(path)
        key = ('npy', str(path))
        if key not in self.cache:
            self.cache[key] = np.load(path, mmap_mode='r', allow_pickle=False)
        return self.cache[key]

    def mmap(self, path, dtype, shape):
        path = self.pin(path)
        key = ('mmap', str(path))
        if key not in self.cache:
            self.cache[key] = np.memmap(path, mode='r', dtype=dtype, shape=shape)
        return self.cache[key]

    def torch(self, path):
        path = self.pin(path)
        key = ('torch', str(path))
        if key not in self.cache:
            import torch
            self.cache[key] = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        return self.cache[key]

    def selected(self, value):
        value = np.array(value, copy=True)
        self.selected_bytes += value.nbytes
        return value

    def stored_row(self, path, key, row):
        """Map a ZIP_STORED member directly, independently of PackedRows."""
        path = self.pin(path)
        cache_key = ('stored', str(path), key)
        if cache_key not in self.cache:
            with zipfile.ZipFile(path) as archive:
                info = archive.getinfo(key + '.npy')
                require(info.compress_type == zipfile.ZIP_STORED, 'Expected uncompressed graph store')
                with archive.open(info) as stream:
                    shape, dtype, array_offset = _header(stream)
                require(info.file_size == array_offset + np.prod(shape) * dtype.itemsize,
                        'Stored reference member length mismatch')
                with path.open('rb') as stream:
                    stream.seek(info.header_offset)
                    header = stream.read(30)
                require(header[:4] == b'PK\x03\x04', 'Invalid local ZIP member')
                name_len, extra_len = struct.unpack_from('<HH', header, 26)
                offset = info.header_offset + 30 + name_len + extra_len + array_offset
                self.cache[cache_key] = np.memmap(path, mode='r', dtype=dtype, offset=offset, shape=shape)
        return self.selected(self.cache[cache_key][row])

    def verify_unchanged(self):
        for path in list(self.bindings):
            self.pin(path)


def reference_scene_rows(ref, indices, early_indices, budget):
    """One monotone decode/member; discard skipped bytes in <=1 MiB buffers.

    Read pointer prefixes for the requested selection first. If the complete
    value prefix exceeds the budget, only the early subset is read and the
    remainder is reported explicitly. Every decoded byte, including repeated
    header reads, is charged to this reference pass.
    """
    path = ref.pin(ref.config['scene_codes'])
    requested = sorted(set(indices))
    used = 0
    headers = {}
    with zipfile.ZipFile(path) as archive:
        for name in ('indptr', 'indices', 'data'):
            with archive.open(name + '.npy') as stream:
                headers[name] = _header(stream)
            used += headers[name][2]
        require(headers['indptr'][1] == np.int32 and headers['indices'][1] == np.int32
                and headers['data'][1] == np.float32, 'Scene reference CSR dtype mismatch')

        def slices(name, ranges):
            nonlocal used
            shape, dtype, offset = headers[name]
            result = []
            with archive.open(name + '.npy') as stream:
                position = 0
                for lo, hi in sorted(set(ranges)):
                    require(0 <= lo <= hi <= shape[0], 'Scene reference slice out of bounds')
                    target = offset + lo * dtype.itemsize
                    # Pointer ranges may overlap; retain a two-pointer lookup
                    # by using nonoverlapping single indices in the caller.
                    require(target >= position, 'Overlapping reference stream ranges')
                    needed = target - position + (hi - lo) * dtype.itemsize
                    require(used + needed <= budget, 'Scene reference decoded-prefix budget exceeded')
                    while position < target:
                        block = stream.read(min(1 << 20, target - position))
                        require(bool(block), 'Truncated reference scene prefix')
                        position += len(block); used += len(block)
                    blob = stream.read((hi - lo) * dtype.itemsize)
                    require(len(blob) == (hi - lo) * dtype.itemsize, 'Truncated reference scene row')
                    position += len(blob); used += len(blob)
                    result.append((lo, hi, np.frombuffer(blob, dtype=dtype).copy()))
            return result

        pointer_indices = sorted({x for row in requested for x in (row, row + 1)})
        pointer_rows = slices('indptr', [(x, x + 1) for x in pointer_indices])
        pointers = {lo: int(values[0]) for lo, _, values in pointer_rows}
        bounds = {row: (pointers[row], pointers[row + 1]) for row in requested}
        require(all(0 <= lo <= hi <= headers['data'][0][0] for lo, hi in bounds.values()),
                'Reference scene CSR pointers invalid')
        def remaining_cost(rows):
            end = max(bounds[row][1] for row in rows)
            return sum(headers[name][2] + end * headers[name][1].itemsize for name in ('indices', 'data'))
        selected = requested
        if used + remaining_cost(selected) > budget:
            selected = sorted(set(early_indices))
        require(used + remaining_cost(selected) <= budget, 'Early reference scene subset exceeds budget')
        ranges = sorted(set(bounds[row] for row in selected if bounds[row][0] < bounds[row][1]))
        chunks = {name: slices(name, ranges) for name in ('indices', 'data')}
        lookup = {name: {lo: values for lo, _, values in rows} for name, rows in chunks.items()}
    out = {}
    for row in selected:
        lo, hi = bounds[row]
        out[row] = dict(indices=lookup['indices'][lo] if hi > lo else np.empty(0, np.int32),
                        values=lookup['data'][lo] if hi > lo else np.empty(0, np.float32))
        ref.selected_bytes += sum(v.nbytes for v in out[row].values())
    return out, dict(decoded_prefix_bytes=used, selected_rows=selected,
                     omitted_rows=sorted(set(requested) - set(selected)), budget_bytes=budget)


def select_rows(reader, early_count, source_count):
    early = reader.catalog.select(early_count)
    require(len(early) == early_count, 'Catalog has too few early rows')
    picked = list(early)
    sources = [row[0] for row in reader.catalog.db.execute(
        'SELECT DISTINCT source FROM images WHERE source IS NOT NULL ORDER BY source LIMIT ?', (source_count,))]
    require(len(sources) == source_count, 'Catalog has too few distinct sources')
    for source in sources:
        placeholders = ','.join('?' for _ in picked)
        row = reader.catalog.db.execute(
            f'SELECT global_index FROM images WHERE source=? AND global_index NOT IN ({placeholders}) '
            'ORDER BY global_index LIMIT 1', (source, *picked)).fetchone()
        require(row is not None, 'Source has no additional row: ' + source)
        picked.append(row[0])
    return early, picked


def check_csr(record, rows, width):
    arrays = record['arrays']; ptr, ids, values = (arrays[k] for k in ('indptr', 'indices', 'values'))
    require(ptr.shape == (rows + 1,) and ptr.dtype.kind in 'iu', 'CSR pointer geometry')
    require(ptr[0] == 0 and ptr[-1] == len(ids) == len(values) and np.all(np.diff(ptr) >= 0), 'CSR offsets')
    require(ids.ndim == values.ndim == 1 and ids.dtype.kind in 'iu'
            and (not len(ids) or (ids.min() >= 0 and ids.max() < width)), 'CSR dictionary IDs')
    require(np.isfinite(values).all() and np.all(values >= 0), 'CSR activation validity')
    sorted_rows = 0
    for a, b in zip(ptr[:-1], ptr[1:]):
        part = ids[int(a):int(b)]
        require(len(np.unique(part)) == len(part), 'Duplicate atom within a CSR row')
        sorted_rows += int(len(part) < 2 or np.all(part[1:] > part[:-1]))
    return dict(rows=rows, nnz=len(ids), atom_sorted_rows=sorted_rows,
                order_check='Exact stored order; sorting is measured, never imposed')


def check_banks(value, ref, scene_refs):
    row = value['identity']; gi, ri = row['global_index'], row['row_index_in_file']
    banks, config, counts = value['banks'], ref.config, {}
    shape = tuple(ref.json(config['scene_shape'])['shape'])
    if banks['scene_dense']['status'] == 'available':
        expected = ref.selected(ref.mmap(config['scene_embeddings'], np.float16, shape)[gi])
        exact(banks['scene_dense']['arrays']['embedding'], expected, 'scene_dense')
        require(np.isfinite(expected).all(), 'Nonfinite scene dense source')
        counts['scene_dense'] = dict(dimensions=len(expected), comparison='exact')
    if banks['region_dense']['status'] == 'available':
        stem = Path(row['embedding_file']).stem
        folder = Path(ref.json(config['patch_index'])[stem])
        blob = ref.torch(folder / (stem + '.vitl.patch8x8_1024.pt'))
        require(str(blob['sample_keys'][ri]) == row['sample_key']
                and str(blob['image_type'][ri]) == row['image_type'], 'Reference patch identity')
        q, scale = ref.selected(blob['q'][ri].numpy()), ref.selected(blob['scale'][ri].numpy())
        arrays = banks['region_dense']['arrays']
        exact(arrays['q'], q, 'region q'); exact(arrays['scale'], scale, 'region scale')
        exact(arrays['tokens'], q.astype(np.float32) * scale.astype(np.float32)[:, None], 'region dequantization')
        require(q.shape == (64, 1024) and scale.shape == (64,), 'Region cell geometry')
        counts['region_dense'] = dict(cells=64, dimensions=1024, comparison='exact including dequantization')
    if banks['region_sparse']['status'] == 'available':
        arrays = banks['region_sparse']['arrays']; base = Path(config['region_flat_dir'])
        layout = ref.json(base / 'layout.json')
        ptr = ref.selected(ref.npy(base / 'indptr.npy')[gi*64:(gi+1)*64+1])
        lo, hi = int(ptr[0]), int(ptr[-1])
        exact(arrays['indptr'], ptr - lo, 'region CSR offsets')
        ids = ref.selected(ref.mmap(base / 'indices_uint16.mmap', np.uint16, (layout['nnz'],))[lo:hi])
        acts = ref.selected(ref.mmap(base / 'values_uint16.mmap', np.uint16, (layout['nnz'],))[lo:hi]).view(np.float16)
        exact(arrays['indices'], ids, 'region CSR atom order'); exact(arrays['values'], acts, 'region CSR values')
        exact(arrays['token_l2'], ref.selected(ref.npy(base / 'token_l2.npy')[gi*64:(gi+1)*64]), 'region norms')
        counts['region_sparse'] = check_csr(banks['region_sparse'], 64, 32768)
    if banks['scene_sparse']['status'] == 'available':
        counts['scene_sparse'] = check_csr(banks['scene_sparse'], 1, 32768)
        require(gi in scene_refs, 'Available scene row lacks independent reference')
        for key in ('indices', 'values'):
            exact(banks['scene_sparse']['arrays'][key], scene_refs[gi][key], 'scene CSR ' + key)
    for bank in banks.values():
        for array in bank['arrays'].values():
            require(not array.flags.writeable, 'Bank returned a writable numerical array')
    return counts


def support_from_cells(bits):
    """Independent exact crop-area overlap, preserving 8x8 and 33x33 row order."""
    e = np.round(np.arange(34) * 518 / 33)
    c = np.arange(9) * 518 / 8
    overlap = np.maximum(0, np.minimum(e[1:, None], c[None, 1:]) -
                         np.maximum(e[:-1, None], c[None, :-1]))
    cells = np.array([(bits >> i) & 1 for i in range(64)], bool).reshape(8, 8)
    # Sum the same 64 separate cell fractions as production to preserve exact
    # threshold behavior at 0.5; do not reorder the summation via a matrix product.
    weights = (overlap[:, None, :, None] * overlap[None, :, None, :]).reshape(1089, 64)
    weights /= (np.diff(e)[:, None] * np.diff(e)[None, :]).reshape(1089, 1)
    return weights[:, cells.ravel()].sum(axis=1) >= 0.5


def check_graph(value, ref, source):
    from .attention import FIELDS
    row, att, spatial = value['identity'], value['attention'], value['spatial']
    gi, ar = row['global_index'], row['array_row']; stem = Path(row['embedding_file']).stem
    path = source / 'store' / (stem + '.npz')
    require(int(ref.stored_row(path, 'global_index', ar)) == gi
            and bool(ref.stored_row(path, 'row_ok', ar)), 'Independent graph row identity')
    for key in FIELDS:
        exact(att['arrays'][key], ref.stored_row(path, key, ar), 'stored attention ' + key)
        require(not att['arrays'][key].flags.writeable, 'Writable attention array')
    identity = att['metadata']['provenance']
    for key in ('global_index', 'image_uid', 'array_row', 'sample_key', 'image_type', 'pixel_sha256'):
        require(identity[key] == row[key], 'Attention canonical identity ' + key)
    for key in ('global_index', 'image_uid', 'array_row', 'sample_key', 'image_type'):
        require(spatial['identity'][key] == row[key], 'Spatial canonical identity ' + key)
    arrays = att['arrays']; labels = arrays['labels']
    support = np.unpackbits(arrays['support'], bitorder='big')
    require(not support[1089:].any(), 'Nonzero support padding')
    support = support[:1089].astype(bool)
    require(int(support.sum()) == row['support_patches'], 'Support count differs')
    bits = int(row['E_bits_hex'], 16)
    require(bits.bit_count() == row['E'], 'E cell count differs')
    mask_path = Path(ref.config['scene_embeddings']).parent.parent / 'outputs_v2_vitl_exterior_mask_v1_20260925/primary_bits.npy'
    require(int(ref.selected(ref.npy(mask_path)[gi])) == bits, 'Native exterior mask/source identity differs')
    require(np.array_equal(support, support_from_cells(bits)), '8x8-to-33x33 mask/order differs')
    require(np.array_equal(labels != 255, np.broadcast_to(support, labels.shape)), 'Layer labels/support differ')
    counts = np.stack([np.bincount(layer[support], minlength=8) for layer in labels])
    exact(arrays['cnt'], counts.astype(np.uint16), 'Per-part counts')
    require(np.isfinite(arrays['pp']).all() and (arrays['pp'] >= 0).all(), 'Invalid part attention')
    valid = counts > 0
    sums = arrays['pp'].astype(np.float32).sum(axis=-1) + arrays['nonE_share'].astype(np.float32)
    error = float(np.max(np.abs(sums[valid] - 1))) if valid.any() else 0.0
    require(error <= 0.002, 'Conditional attention mass differs beyond fp16 rounding tolerance')
    for key in ('labels', 'support', 'cell_depth', 'cell_valid', 'cell_normals'):
        descriptor = spatial['arrays'][key]
        got = np.asarray(descriptor['values'], dtype=np.dtype(descriptor['dtype']))
        expected = ref.stored_row(path, key, ar)
        # The JSON adapter deliberately maps every nonfinite depth/normal value
        # to null; its decoded numeric representation is NaN, including old inf.
        if expected.dtype.kind == 'f':
            require(np.array_equal(np.isfinite(got), np.isfinite(expected)), 'Spatial missing-value mask differs')
            expected[~np.isfinite(expected)] = np.nan
        exact(got, expected, 'stored spatial ' + key)
    require(spatial['geometry']['patch_grid'] == [33, 33]
            and spatial['geometry']['crop_pixels'] == [518, 518], 'Spatial geometry differs')
    for node in spatial['nodes']:
        li = (6, 12, 18, 24).index(node['layer']); slot = node['heap_id'] - 7
        require(node['global_index'] == gi and node['patches'] == int(counts[li, slot]), 'Graph node join/count differs')
    for edge in spatial['edges']:
        li = (6, 12, 18, 24).index(edge['layer']); a, b = edge['node_a'] - 7, edge['node_b'] - 7
        require(edge['global_index'] == gi, 'Graph edge native identity differs')
        for field, expected in (('attention_a_to_b', arrays['pp'][li, a, b]),
                                ('attention_b_to_a', arrays['pp'][li, b, a])):
            # Empty nodes have no edge measurement; do not turn null into zero.
            if edge.get('both_exist'):
                require(edge[field] == float(expected), 'Directed edge/attention join differs')
    require(len(spatial['nodes']) == 32 and len(spatial['edges']) == 112
            and len(spatial['relations']) == 672, 'Graph row counts differ')
    require(all(relation['global_index'] == gi for relation in spatial['relations']), 'Graph triple identity differs')
    return dict(nodes=32, edges=112, relations=672, retained_patches=int(support.sum()),
                exterior_cells=bits.bit_count(), attention_mass_max_abs_error=error,
                attention_tolerance=0.002,
                stored_arrays_comparison='Exact finite values; source nonfinite mask maps to JSON null')


def check_layers(value, ref, layer_dir):
    record = value['layers']
    if record['status'] != 'available':
        require(not record['arrays'], 'Unavailable layers substituted an array')
        return dict(status=record['status'])
    gi = value['identity']['global_index']
    path = ref.pin(Path(layer_dir) / f'{gi}.npz')
    require(path.stat().st_size <= 2 << 20, 'Layer reference exceeds bound')
    with np.load(path, allow_pickle=False) as source:
        require(set(source.files) == set(record['arrays']), 'Layer reference member set differs')
        for key, array in record['arrays'].items():
            exact(array, ref.selected(source[key]), 'true layer ' + key)
            require(not array.flags.writeable, 'Writable layer array')
    exact(record['arrays']['counts'], value['attention']['arrays']['cnt'], 'Layer/attention part order')
    return dict(status='available', layers=record['arrays']['layers'].tolist(),
                part_means_shape=list(record['arrays']['part_means'].shape),
                selected_attention_shape=list(record['arrays']['attention'].shape), comparison='exact stored values')


def check_export_resume(reader, indices, output):
    from .reader import separate_arrays
    destination = output / 'layer_export'
    first = reader.export(indices, destination, max_bytes=128 << 20)
    paths = sorted(p for p in destination.iterdir() if p.name != 'export.json')
    states = {p.name: (p.stat().st_size, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths}
    for gi in indices:
        value = reader.read_image(global_index=gi)
        metadata, arrays = separate_arrays(value)
        require(json.loads((destination / f'{gi}.json').read_text()) == metadata, 'Exported metadata differs')
        with np.load(destination / f'{gi}.npz', allow_pickle=False) as saved:
            require(set(saved.files) == set(arrays), 'Exported array member set differs')
            for key, array in arrays.items():
                exact(saved[key], array, 'export ' + key)
    second = reader.export(indices, destination, max_bytes=128 << 20)
    require(first == second, 'Export resume changed its returned receipt')
    for path in paths:
        state = (path.stat().st_size, path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest())
        require(state == states[path.name], 'Export resume rewrote a data or receipt artifact')
    return dict(indices=indices, count=first['count'], written_bytes=first['written_bytes'],
                resumed_without_artifact_rewrite=True, comparisons='All array values/dtypes/order and complete metadata exact')


def check_decoders(reader, ref, atom_ids):
    result = {}
    for kind in ('scene', 'region'):
        ids = sorted(atom_ids[kind])[:16]
        require(len(ids) >= 2, 'Too few measured atoms for ' + kind + ' decoder check')
        record = reader.banks.decoder_rows(kind, ids)
        path = ref.config['scene_checkpoint' if kind == 'scene' else 'region_dictionary']
        blob = ref.torch(path); params = blob['params'] if kind == 'scene' else blob
        expected = ref.selected(params['W_dec'][ids].numpy())
        exact(record['arrays']['W_dec'], expected, kind + ' decoder checkpoint')
        exact(record['arrays']['b_dec'], ref.selected(params['b_dec'].numpy()), kind + ' decoder bias')
        exact(record['arrays']['atom_ids'], np.asarray(ids, np.int64), kind + ' decoder atom order')
        published = ref.selected(ref.npy(ref.config[kind + '_decoder_atoms'])[ids])
        exact(expected.astype(published.dtype), published, kind + ' published decoder')
        result[kind] = dict(atom_ids=ids, shape=list(expected.shape), comparison='exact checkpoint and published rows',
                            centering_bias_checked=True)
    return result


def validate(catalog, output, *, early_count=32, source_count=8, scene_total_bytes=16 << 30,
             bank_config=None, layer_dir=None, extra_indices=()):
    require(1 <= early_count <= 64 and 1 <= source_count <= 16, 'Validation sample exceeds bound')
    require(0 < scene_total_bytes <= 16 << 30, 'Total scene prefix limit is at most 16 GiB')
    output = Path(output).resolve()
    require(output.is_relative_to(Path('/media/jubooz/EXTERNAL_2')),
            'Validation output must use a versioned directory on EXTERNAL_2')
    require(not output.exists() or not any(output.iterdir()), 'Choose an empty versioned validation directory')
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic(); before_io = process_io()
    config = dict(bank_config or {})
    # Unprefetched late rows fail at the header preflight, avoiding new prefix passes.
    config['max_scene_stream_bytes'] = 1
    reader = RepresentationReader(catalog, config, layer_dir=layer_dir)
    ref = References(reader.banks.config)
    report = dict(schema='representation_catalog_engineering_validation_v1', complete=False, passed=False,
                  purpose='Bounded engineering access/identity validation, not scientific validation',
                  started_utc=datetime.now(timezone.utc).isoformat(), scene_total_budget_bytes=scene_total_bytes,
                  comparisons='Exact stored values, dtype and order; conditional attention sum tolerance 0.002 for fp16',
                  records=[], failures=[], gaps=[], counts={})
    atomic_json(output / 'validation.json', report)
    try:
        early, selected = select_rows(reader, early_count, source_count)
        extra_indices = list(extra_indices)
        require(len(extra_indices) <= 16 and len(set(extra_indices)) == len(extra_indices)
                and all(type(i) is int and i >= 0 for i in extra_indices), 'Invalid additional native indices')
        selected += [i for i in extra_indices if i not in selected]
        report['selection'] = dict(early_native_indices=early, additional_native_indices=selected[len(early):],
                                   layer_export_indices=extra_indices,
                                   policy='Earliest native rows plus first unused row from each source and explicit extra indices')
        scene_refs, scene_info = reference_scene_rows(ref, selected, early, scene_total_bytes // 2)
        report['scene_reference'] = scene_info
        report['scene_prefetch'] = reader.banks.prefetch_scene_rows(
            list(scene_refs), max_stream_bytes=scene_total_bytes // 2)
        require(scene_info['decoded_prefix_bytes'] + report['scene_prefetch']['decoded_prefix_bytes']
                <= scene_total_bytes, 'Combined scene prefix budget exceeded')
        status_counts = Counter(); source_counts = Counter(); atoms = dict(scene=set(), region=set())
        returned_bytes = 0
        for gi in selected:
            row_started = time.monotonic()
            record = dict(global_index=gi, passed=False)
            try:
                value = reader.read_image(global_index=gi)
                row = value['identity']; record.update(image_uid=row['image_uid'], source=row['source'])
                source_counts[row['source']] += 1
                record['statuses'] = {key: bank['status'] for key, bank in value['banks'].items()}
                for key, bank in value['banks'].items():
                    status_counts[key + ':' + bank['status']] += 1
                    if bank['status'] != 'available':
                        report['gaps'].append(dict(global_index=gi, family=key, status=bank['status']))
                        require(bank['status'] in ('access_budget_exceeded', 'missing', 'missing_input'),
                                'Unexpected representation failure: ' + key)
                        require(gi not in early, 'Early sample has unavailable family: ' + key)
                    elif key.endswith('_sparse'):
                        kind = key.split('_')[0]; ids = bank['arrays']['indices']
                        atoms[kind].update(map(int, ids[:8])); atoms[kind].update(map(int, ids[-8:]))
                record['banks'] = check_banks(value, ref, scene_refs)
                record['graph'] = check_graph(value, ref, reader.catalog.source)
                record['layers'] = check_layers(value, ref, layer_dir)
                status_counts['layers:' + record['layers']['status']] += 1
                if gi in extra_indices and layer_dir is not None:
                    require(record['layers']['status'] == 'available', 'Requested layer row is unavailable')
                if record['layers']['status'] != 'available':
                    report['gaps'].append(dict(global_index=gi, family='intermediate_layer_parts', status='unavailable'))
                record['returned_array_bytes'] = array_bytes(value)
                returned_bytes += record['returned_array_bytes']
                report['gaps'].append(dict(global_index=gi, family='intermediate_patch_tokens', status='not_retained'))
                record['passed'] = True
            except Exception as error:
                record['error'] = type(error).__name__ + ': ' + str(error)
                report['failures'].append(dict(global_index=gi, error=record['error']))
            record['seconds'] = round(time.monotonic() - row_started, 3)
            report['records'].append(record)
            atomic_json(output / 'validation.json', report)
            print(json.dumps(dict(global_index=gi, passed=record['passed'], seconds=record['seconds'])), flush=True)
        report['decoders'] = check_decoders(reader, ref, atoms)
        if extra_indices and layer_dir is not None and not report['failures']:
            report['layer_export'] = check_export_resume(reader, extra_indices, output)
        ref.verify_unchanged()
        report['counts'] = dict(selected=len(selected), passed=sum(r['passed'] for r in report['records']),
                                sources=dict(source_counts), family_statuses=dict(status_counts))
        report['returned_array_bytes'] = returned_bytes
        report['complete'] = True
        report['passed'] = not report['failures']
    except Exception as error:
        report['failures'].append(dict(error=type(error).__name__ + ': ' + str(error)))
    finally:
        reader.close()
        report['seconds'] = round(time.monotonic() - started, 3)
        after_io = process_io()
        report['io'] = dict(process_counter_delta={k: after_io[k] - before_io[k] for k in before_io if k in after_io},
                            independent_selected_array_bytes=ref.selected_bytes,
                            notes='rchar includes cached reads and repeated receipt checks; read_bytes is physical storage I/O. '
                                  'Scene decoded prefixes are separately recorded. Memory-mapped reads are not counted in rchar.')
        report['source_binding_count'] = len(ref.bindings)
        report['source_bindings'] = [dict(name=Path(path).name, bytes=state[0], mtime_ns=state[1])
                                     for path, state in sorted(ref.bindings.items())]
        report['code_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in sorted(Path(__file__).parent.glob('*.py'))}
        report['output_bytes'] = 0
        # Iterate to include the receipt's own digit count, without large exports.
        for _ in range(4):
            atomic_json(output / 'validation.json', report)
            actual = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
            if actual == report['output_bytes']:
                break
            report['output_bytes'] = actual
        atomic_json(output / 'validation.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--early-count', type=int, default=32)
    parser.add_argument('--source-count', type=int, default=8)
    parser.add_argument('--scene-total-gib', type=float, default=16)
    parser.add_argument('--bank-config', type=Path)
    parser.add_argument('--layer-dir', type=Path)
    parser.add_argument('--extra-indices', type=int, nargs='*', default=[])
    args = parser.parse_args()
    report = validate(args.catalog, args.output, early_count=args.early_count, source_count=args.source_count,
                      scene_total_bytes=int(args.scene_total_gib * (1 << 30)),
                      bank_config=json.loads(args.bank_config.read_text()) if args.bank_config else None,
                      layer_dir=args.layer_dir, extra_indices=args.extra_indices)
    print(json.dumps({k: report[k] for k in ('complete', 'passed', 'counts', 'failures', 'seconds', 'output_bytes')}, indent=2))
    return 0 if report['complete'] and report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
