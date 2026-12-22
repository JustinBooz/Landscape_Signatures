#!/usr/bin/env python3
"""Dense, original-row-auditable geometry input from region-first ViT-L."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import build_landscape_content_geometry_variant as B

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
SOURCE = GP / 'outputs_v2_vitl_exterior_v1_primary'
META = GP / 'outputs_v2_vitl_iso'
OUT = GP / 'outputs_v2_vitl_exterior_v1_geometry'
SPEC = ROOT / 'v2/exterior_mask_v1_20260925.md'
N, D = 16_576_564, 1024


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def battery():
    global OUT, META
    eligibility = np.array([0, 1, 0, 1, 1, 0], dtype=np.uint8)
    rows = np.flatnonzero(eligibility).astype(np.int32)
    assert rows.tolist() == [1, 3, 4]
    assert np.array_equal(eligibility[rows], np.ones(3, np.uint8))
    assert np.array_equal(np.searchsorted(rows, [0, 3, 6]), [0, 1, 3])
    assert np.unique(rows).size == len(rows)
    old = (OUT, META, B.OUT, B.SOURCE, B.N, B.D, B.META)
    try:
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            OUT, META = temp / 'output', temp / 'metadata'
            OUT.mkdir(); META.mkdir()
            B.OUT, B.SOURCE, B.N, B.D, B.META = (
                OUT, temp / 'source.mmap', 6, 2, META)
            vectors = np.arange(12, dtype=np.float16).reshape(6, 2)
            vectors.tofile(B.SOURCE)
            schema = pa.schema([('global_index', pa.int64()),
                ('image_uid', pa.string()), ('image_id', pa.string())])
            for name in ('manifest.parquet', 'geodata_enriched.parquet'):
                with pq.ParquetWriter(META / name, schema) as writer:
                    for start in (0, 3):
                        writer.write_table(pa.table({
                            'global_index': pa.array(np.arange(start, start+3)),
                            'image_uid': pa.array([f'u{i}' for i in range(start,start+3)]),
                            'image_id': pa.array([f'i{i}' for i in range(start,start+3)]),
                        }, schema=schema))
            B.build_vector(eligibility, rows, [0, 3, 6])
            build_tables(eligibility, rows, [0, 3, 6])
            actual = np.memmap(OUT / 'embeddings_normed.mmap',
                               dtype=np.float16, mode='r', shape=(3, 2))
            assert np.array_equal(actual, vectors[rows])
            m = pq.read_table(OUT / 'manifest.parquet')
            g = pq.read_table(OUT / 'geodata_enriched.parquet')
            a = pq.read_table(OUT / 'cross_variant_alignment_vitl_exterior_v1.parquet')
            for t in (m, g):
                assert t['global_index'].to_pylist() == [0, 1, 2]
                assert t['original_global_index'].to_pylist() == [1, 3, 4]
                assert t['image_uid'].to_pylist() == ['u1', 'u3', 'u4']
            assert a['global_index_vitl_exterior_v1_v2'].to_pylist() == [0, 1, 2]
            assert a['global_index_vitl_v2'].to_pylist() == [1, 3, 4]
    finally:
        OUT, META, B.OUT, B.SOURCE, B.N, B.D, B.META = old
    OUT.mkdir(exist_ok=True)
    B.save(OUT / 'battery.json', dict(complete=True, checks=11,
        inputs={str(p): sha(p) for p in (SPEC, Path(__file__), Path(B.__file__))}))
    print('region-first variant battery PASS 11')


def build_tables(eligibility, rows, starts):
    names = ('manifest.parquet', 'geodata_enriched.parquet',
             'cross_variant_alignment_vitl_exterior_v1.parquet')
    targets = [OUT / n for n in names]
    if all(p.exists() for p in targets):
        assert all(pq.ParquetFile(p).metadata.num_rows == len(rows) for p in targets)
        return
    assert not any(p.exists() for p in targets), 'Partial final table generation'
    source_manifest = pq.ParquetFile(META / 'manifest.parquet')
    source_geo = pq.ParquetFile(META / 'geodata_enriched.parquet')
    assert source_manifest.num_row_groups == source_geo.num_row_groups == len(starts)-1
    temps = [p.with_suffix('.tmp.parquet') for p in targets]
    for p in temps:
        p.unlink(missing_ok=True)
    writers = [None] * 3
    try:
        for part in range(source_manifest.num_row_groups):
            start, end = starts[part:part+2]
            original = source_manifest.read_row_group(part)
            geo = source_geo.read_row_group(part)
            assert len(original) == len(geo) == end-start
            assert pc.all(pc.equal(original['image_uid'], geo['image_uid'])).as_py()
            assert np.array_equal(original['global_index'].to_numpy(),
                                  np.arange(start, end))
            assert np.array_equal(geo['global_index'].to_numpy(),
                                  np.arange(start, end))
            local = pa.array(np.asarray(eligibility[start:end], bool))
            original = original.filter(local)
            geo = geo.filter(local)
            lo = int(np.searchsorted(rows, start))
            hi = int(np.searchsorted(rows, end))
            assert len(original) == len(geo) == hi-lo
            old_rows = np.asarray(rows[lo:hi], np.int64)
            new_rows = np.arange(lo, hi, dtype=np.int64)
            original = original.append_column('original_global_index',
                                              pa.array(old_rows))
            geo = geo.append_column('original_global_index', pa.array(old_rows))
            original = B.put_column(original, 'global_index', new_rows)
            geo = B.put_column(geo, 'global_index', new_rows)
            align = pa.table({
                'image_uid': original['image_uid'],
                'image_id_vitl_v2': original['image_id'],
                'image_id_vitl_exterior_v1_v2': original['image_id'],
                'global_index_vitl_v2': pa.array(old_rows),
                'global_index_vitl_exterior_v1_v2': pa.array(new_rows),
                'confident': pa.array(np.ones(hi-lo, dtype=bool)),
            })
            for j, table in enumerate((original, geo, align)):
                if writers[j] is None:
                    writers[j] = pq.ParquetWriter(temps[j], table.schema,
                                                   compression='zstd')
                writers[j].write_table(table)
            print('tables', part+1, '/', source_manifest.num_row_groups,
                  hi, flush=True)
    finally:
        for w in writers:
            if w is not None:
                w.close()
    for temp, target in zip(temps, targets):
        assert pq.ParquetFile(temp).metadata.num_rows == len(rows)
        os.replace(temp, target)


def main():
    validation = json.loads((GP / 'outputs_v2_vitl_exterior_mask_v1_20260925/validation/mask_validation.json').read_text())
    assert validation['complete'] and validation['pass'], 'Mask validation did not pass'
    mask_root = GP / 'outputs_v2_vitl_exterior_mask_v1_20260925'
    assert validation['mask_complete_sha256'] == sha(mask_root / 'complete.json')
    assert validation['arms']['primary']['bits_sha256'] == sha(mask_root / 'primary_bits.npy')
    cert = json.loads((OUT / 'battery.json').read_text())
    assert cert['complete'] and cert['inputs'] == {
        str(p): sha(p) for p in (SPEC, Path(__file__), Path(B.__file__))}
    done = json.loads((SOURCE / 'complete.json').read_text())
    assert done['complete'] and done['rows'] == N and done['shards'] == 2028
    assert done['mask_generation_sha256'] == validation['mask_complete_sha256']
    assert (SOURCE / 'embeddings_normed.mmap').stat().st_size == N * D * 2
    eligibility = np.load(SOURCE / 'eligible.npy', mmap_mode='r')
    assert eligibility.shape == (N,) and eligibility.dtype == np.uint8
    rows = np.flatnonzero(eligibility).astype(np.int32)
    assert len(rows) == done['eligible'] and len(rows) > 0
    source = np.memmap(SOURCE / 'embeddings_normed.mmap',
                       dtype=np.float16, mode='r', shape=(N, D))
    spread = rows[np.unique(np.linspace(0, len(rows)-1, 257, dtype=np.int64))]
    assert np.all(np.any(source[spread] != 0, axis=1))
    del source
    B.ELIG = SOURCE
    B.SOURCE = SOURCE / 'embeddings_normed.mmap'
    B.META = META
    B.OUT = OUT
    B.SPEC = SPEC
    row_path = OUT / 'original_row.npy'
    if row_path.exists():
        assert np.array_equal(np.load(row_path, mmap_mode='r'), rows)
    else:
        np.save(row_path, rows)
    mf = pq.ParquetFile(META / 'manifest.parquet')
    starts = [0]
    for i in range(mf.num_row_groups):
        starts.append(starts[-1] + mf.metadata.row_group(i).num_rows)
    assert starts[-1] == N
    pieces = B.build_vector(eligibility, rows, starts)
    build_tables(eligibility, rows, starts)
    shape = dict(shape=[len(rows), D], dtype='float16', complete=True,
                 variant='vitl_exterior_v1_v2', original_rows=N,
                 original_row_sha256=sha(row_path),
                 source_receipt_sha256=sha(SOURCE / 'complete.json'))
    B.save(OUT / 'embeddings_normed_shape.json', shape)
    outputs = {name: sha(OUT / name) for name in (
        'embeddings_normed.mmap', 'manifest.parquet',
        'geodata_enriched.parquet',
        'cross_variant_alignment_vitl_exterior_v1.parquet',
        'embeddings_normed_shape.json', 'original_row.npy')}
    receipt = dict(complete=True, variant='vitl_exterior_v1_v2',
        rows=len(rows), original_rows=N, products=outputs, vector_parts=pieces,
        inputs={str(p): sha(p) for p in (
            SOURCE / 'complete.json', SOURCE / 'eligible.npy',
            META / 'manifest.parquet', META / 'geodata_enriched.parquet',
            mask_root / 'validation/mask_validation.json',
            SPEC, Path(__file__), Path(B.__file__))},
        scope='Exterior v1 retained-part cohort; measured residual errors in mask validation')
    target = OUT / 'complete.json'
    if target.exists():
        assert json.loads(target.read_text()) == receipt
    else:
        B.save(target, receipt)
    B.save(OUT / 'V2_ALIGNMENT_ATTESTED.marker', dict(
        schema='v2_alignment_attestation/v1',
        variant='vitl_exterior_v1_v2', rows=len(rows), original_rows=N,
        source_receipt_sha256=sha(target)))
    print('all-atom region-first geometry input complete', len(rows), flush=True)


if __name__ == '__main__':
    import sys
    assert len(sys.argv) == 2 and sys.argv[1] in ('battery', 'run')
    {'battery': battery, 'run': main}[sys.argv[1]]()
