#!/usr/bin/env python3
"""Bind existing photograph points to native-coordinate 50 m display means.

The point producer retained float32 display coordinates but omitted capture IDs.
Replay its stable ordering from the frozen capture shards, verify every existing
XY byte, and export original-float64 cell indices as aligned uint32 sidecars.
No visual scores, website sources, or model outputs are changed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

MODEL = '9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'
PLACES = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release/places/places.json')
POINT_ROOT = Path('/media/jubooz/DISK_4/multilevel_region_explorer_20261009')
DEFAULT_OUT = Path('/media/jubooz/DISK_4/multilevel_axis_display_50m_20261011/point_indices')
BOUNDS = [2480000, 1070000, 2840000, 1310000]
CELL_M, WIDTH, HEIGHT = 50, 7200, 4800
STRIP_M, N_STRIPS, PART_SIZE = 2500, 144, 250000


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(path):
    stat = Path(path).stat()
    return dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def native_cells(east, north):
    east, north = np.asarray(east, np.float64), np.asarray(north, np.float64)
    if not (np.isfinite(east).all() and np.isfinite(north).all()):
        raise ValueError('Non-finite capture coordinate')
    col = np.floor(east / CELL_M).astype(np.int64) - 49600
    row = np.floor(north / CELL_M).astype(np.int64) - 21400
    if not ((col >= 0).all() and (col < WIDTH).all() and
            (row >= 0).all() and (row < HEIGHT).all()):
        raise ValueError('Capture outside registered display extent')
    return (row * WIDTH + col).astype('<u4')


def point_order(east32, north32, part_size=PART_SIZE):
    """Exactly replay build_point_field32.py's per-shard append and packing order.

    Input rows are already concatenated in observed_shards order. Stable global
    strip grouping is equivalent to stable grouping and append within each shard.
    The original producer north-sorts only strips larger than one output part.
    """
    strip = np.floor((east32 - BOUNDS[0]) / STRIP_M).astype(np.int16)
    if not ((strip >= 0).all() and (strip < N_STRIPS).all()):
        raise ValueError('Invalid point strip')
    order = np.argsort(strip, kind='stable')
    starts = np.searchsorted(strip[order], np.arange(N_STRIPS + 1))
    for j in range(N_STRIPS):
        selected = order[starts[j]:starts[j + 1]]
        if len(selected) > part_size:
            selected = selected[np.argsort(north32[selected], kind='stable')]
        for piece, begin in enumerate(range(0, len(selected), part_size)):
            yield j, piece, selected[begin:begin + part_size]


def atomic_bytes(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def compressed(data):
    buffer = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=buffer,
                       compresslevel=6, mtime=0) as stream:
        stream.write(data)
    return buffer.getvalue()


def self_test():
    x = np.array([2480000., 2480049.99, 2480050., 2480050.])
    y = np.array([1070000., 1070000., 1070000., 1070050.])
    assert native_cells(x, y).tolist() == [0, 0, 1, WIDTH + 1]
    assert native_cells(x.astype('float32'), y).tolist() == [0, 1, 1, WIDTH + 1]
    # Stable tied norths; oversized strip sorted; short strip stays in input order.
    e = np.array([2480001, 2480001, 2480001, 2482501, 2482501], np.float32)
    n = np.array([3, 1, 1, 8, 7], np.float32)
    assert [(j, k, a.tolist()) for j, k, a in point_order(e, n, 2)] == [
        (0, 0, [1, 2]), (0, 1, [0]), (1, 0, [3, 4])]
    raw = np.array([0, 10, 2 ** 24], dtype='<u4').tobytes()
    assert gzip.decompress(compressed(raw)) == raw
    try:
        native_cells([BOUNDS[2]], [BOUNDS[1]])
    except ValueError:
        pass
    else:
        raise AssertionError('East edge must be excluded')
    print('PASS known answers: original-coordinate boundaries, stable point order, uint32 roundtrip', flush=True)


def export(out):
    started = time.monotonic()
    places_bytes = PLACES.read_bytes()
    places = json.loads(places_bytes)
    points_path = POINT_ROOT / 'points/POINTS.json'
    points_bytes = points_path.read_bytes()
    points = json.loads(points_bytes)
    assert places['model'] == points['model'] == MODEL
    assert places['observed_captures'] == points['captures'] == 9570939
    metadata_path = Path(places['metadata'])
    metadata_identity = identity(metadata_path)
    meta = pd.read_parquet(metadata_path, columns=['capture_id', 'capture_e', 'capture_n'])
    assert meta.capture_id.is_unique and len(meta) == points['captures']
    size = int(meta.capture_id.max()) + 1
    east = np.full(size, np.nan, np.float64)
    north = np.full(size, np.nan, np.float64)
    east[meta.capture_id] = meta.capture_e
    north[meta.capture_id] = meta.capture_n
    del meta
    pieces, shard_records = [], []
    for path in places['observed_shards']:
        path = Path(path)
        before = identity(path)
        with np.load(path) as archive:
            ids = archive['capture_id'].astype('<i8', copy=False)
        assert identity(path) == before
        pieces.append(ids)
        shard_records.append(dict(path=str(path), **before, captures=len(ids),
                                  capture_ids_sha256=sha_bytes(ids.tobytes())))
    ids = np.concatenate(pieces)
    del pieces
    assert len(ids) == points['captures'] and len(np.unique(ids)) == len(ids)
    east32 = east[ids].astype('<f4')
    north32 = north[ids].astype('<f4')
    cells = native_cells(east[ids], north[ids])
    unique_cells, expected_counts = np.unique(cells, return_counts=True)
    assert len(unique_cells) == 1345937
    cell_order_sha = sha_bytes(unique_cells.astype('<u4', copy=False).tobytes())
    shifted = int(np.count_nonzero(cells != native_cells(east32, north32)))
    assert shifted == 36131
    metadata_sha = sha_file(metadata_path)
    assert identity(metadata_path) == metadata_identity
    out.mkdir(parents=True, exist_ok=True)
    source_parts = {part['file']: part for part in points['parts']}
    actual_counts = np.zeros(len(unique_cells), np.int64)
    delivered, total = [], 0
    for j, piece, rows in point_order(east32, north32):
        source_file = f'points/xy_{j:03}_{piece:02}.bin.gz'
        source = source_parts[source_file]
        blob = (POINT_ROOT / source_file).read_bytes()
        assert sha_bytes(blob) == source['sha256'], source_file
        xy = np.column_stack((east32[rows], north32[rows])).astype('<f4')
        assert gzip.decompress(blob) == xy.tobytes(), source_file
        assert len(rows) == source['points']
        index = np.searchsorted(unique_cells, cells[rows]).astype('<u4')
        assert np.array_equal(unique_cells[index], cells[rows])
        actual_counts += np.bincount(index, minlength=len(unique_cells))
        payload = index.tobytes()
        destination = out / f'cells_{j:03}_{piece:02}.bin.gz'
        packed = compressed(payload)
        if not destination.exists() or destination.read_bytes() != packed:
            atomic_bytes(destination, packed)
        readback = destination.read_bytes()
        assert readback == packed and gzip.decompress(readback) == payload
        delivered.append(dict(file=destination.name, points=len(rows), bytes=len(packed),
                              sha256=sha_bytes(packed), uncompressed_sha256=sha_bytes(payload),
                              source_xy_file=source_file, source_xy_sha256=source['sha256'],
                              capture_ids_sha256=sha_bytes(ids[rows].astype('<i8', copy=False).tobytes())))
        total += len(rows)
    assert len(delivered) == len(source_parts) == 149
    assert total == points['captures']
    assert np.array_equal(actual_counts, expected_counts)
    assert PLACES.read_bytes() == places_bytes and points_path.read_bytes() == points_bytes
    assert identity(metadata_path) == metadata_identity
    receipt = dict(
        schema='axis-display-native-point-cell-indices-v1', model=MODEL, complete=True,
        captures=total, cells=len(unique_cells), parts=delivered,
        dtype='little-endian uint32; no header; one cell-array index per source XY record',
        index_meaning='Position in ascending unique native cell IDs; not the cell ID itself.',
        geometry=dict(crs='EPSG:2056', bounds=BOUNDS, cell_m=CELL_M, width=WIDTH, height=HEIGHT,
                      cell_id='(floor(n / 50) - 21400) * 7200 + floor(e / 50) - 49600',
                      row_order='south-up', coordinate_source='original float64 canonical capture coordinates'),
        cell_order_sha256=cell_order_sha,
        cell_order_hash_encoding='ascending unique cell IDs as headerless little-endian uint32',
        source_xy_receipt=str(points_path), source_xy_receipt_sha256=sha_bytes(points_bytes),
        places_manifest=str(PLACES), places_manifest_sha256=sha_bytes(places_bytes),
        metadata=dict(path=str(metadata_path), sha256=metadata_sha, **metadata_identity),
        native_capture_order_sha256=sha_bytes(ids.astype('<i8', copy=False).tobytes()),
        source_shards=shard_records,
        ordering='Frozen observed-shard row order; stable grouping by float32 easting in 2,500 m strips; '
                 'stable float32 northing sort only for strips exceeding 250,000 records; parts of 250,000.',
        verification=dict(all_source_xy_hashes=True, every_source_xy_byte_reproduced=True,
                          every_mapping_decoded_and_compared=True, all_cell_capture_counts_equal=True,
                          float32_coordinate_cell_assignment_changes=shifted,
                          explanation='Explicit indices preserve original-coordinate cell membership despite display-coordinate rounding.'),
        code_sha256=sha_file(__file__), seconds=time.monotonic() - started)
    destination = out / 'POINT_INDICES.json'
    data = json.dumps(receipt, indent=2).encode() + b'\n'
    atomic_bytes(destination, data)
    assert json.loads(destination.read_text()) == receipt
    print(json.dumps(dict(complete=True, manifest=str(destination), manifest_sha256=sha_file(destination),
                          captures=total, cells=len(unique_cells), parts=len(delivered),
                          compressed_mapping_bytes=sum(p['bytes'] for p in delivered),
                          cell_order_sha256=cell_order_sha, rounding_assignments_preserved=shifted,
                          seconds=receipt['seconds'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--test-only', action='store_true')
    args = parser.parse_args()
    self_test()
    if not args.test_only:
        export(args.out)
