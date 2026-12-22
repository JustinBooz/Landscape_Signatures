#!/usr/bin/env python3
"""Independent full-row identity and vector audit for region-first geometry."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
GP = ROOT / 'graph_pipeline'
OUT = GP / 'outputs_v2_vitl_regionfirst_all_atom_geometry'
SOURCE = GP / 'outputs_v2_vitl_iso'
FILTER = GP / 'outputs_v2_vitl_regionfirst_all_atoms_20260925'
N, D = 16_576_564, 1024


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    r = json.loads((OUT / 'complete.json').read_text())
    assert r['complete'] and r['variant'] == 'vitl_regionfirst_allatom_v2'
    assert r['original_rows'] == N
    m = r['rows']
    eligible = np.load(FILTER / 'eligible.npy', mmap_mode='r')
    original = np.load(OUT / 'original_row.npy', mmap_mode='r')
    assert eligible.shape == (N,) and eligible.dtype == np.uint8
    assert original.dtype == np.int32 and len(original) == m
    assert np.array_equal(np.flatnonzero(eligible), original)
    src = pq.ParquetFile(SOURCE / 'manifest.parquet')
    dst = pq.ParquetFile(OUT / 'manifest.parquet')
    geo = pq.ParquetFile(OUT / 'geodata_enriched.parquet')
    align = pq.ParquetFile(OUT / 'cross_variant_alignment_vitl_regionfirst_allatom.parquet')
    assert src.num_row_groups == dst.num_row_groups == geo.num_row_groups == align.num_row_groups
    source_start = output_start = 0
    groups = []
    for part in range(src.num_row_groups):
        a = src.read_row_group(part, columns=['image_uid', 'global_index'])
        b = dst.read_row_group(part, columns=['image_uid', 'global_index',
                                              'original_global_index'])
        g = geo.read_row_group(part, columns=['image_uid', 'global_index',
                                              'original_global_index'])
        c = align.read_row_group(part)
        source_end = source_start + len(a)
        mask = np.asarray(eligible[source_start:source_end], bool)
        output_end = output_start + int(mask.sum())
        assert len(b) == len(g) == len(c) == output_end-output_start
        filtered = a.filter(pa.array(mask))
        assert pc.all(pc.equal(filtered['image_uid'], b['image_uid'])).as_py()
        assert pc.all(pc.equal(b['image_uid'], g['image_uid'])).as_py()
        assert pc.all(pc.equal(b['image_uid'], c['image_uid'])).as_py()
        old = np.asarray(original[output_start:output_end], np.int64)
        new = np.arange(output_start, output_end, dtype=np.int64)
        assert np.array_equal(filtered['global_index'].to_numpy(), old)
        for table in (b, g):
            assert np.array_equal(table['original_global_index'].to_numpy(), old)
            assert np.array_equal(table['global_index'].to_numpy(), new)
        assert np.array_equal(c['global_index_vitl_v2'].to_numpy(), old)
        assert np.array_equal(c['global_index_vitl_regionfirst_allatom_v2'].to_numpy(), new)
        groups.append(dict(source_start=source_start, source_end=source_end,
                           output_start=output_start, output_end=output_end))
        source_start, output_start = source_end, output_end
        print('all-atom region-first identity group', part+1, '/', src.num_row_groups,
              output_end, flush=True)
    assert source_start == N and output_start == m
    before = np.memmap(FILTER / 'embeddings_normed.mmap',
                       dtype=np.float16, mode='r', shape=(N, D))
    after = np.memmap(OUT / 'embeddings_normed.mmap',
                      dtype=np.float16, mode='r', shape=(m, D))
    sample = np.unique(np.linspace(0, m-1, 257, dtype=np.int64))
    assert len(sample) == 257
    assert np.array_equal(before[original[sample]], after[sample])
    assert np.all(np.any(after[sample] != 0, axis=1))
    report = dict(ok=True, rows=m, original_rows=N, groups=groups,
        full_uid_index_rows=m, exact_vector_samples=len(sample),
        source_vector_sha256=sha(FILTER / 'embeddings_normed.mmap'),
        inputs={str(p): sha(p) for p in (
            OUT / 'complete.json', FILTER / 'complete.json',
            FILTER / 'eligible.npy', Path(__file__))},
        scope='Complete UID/index alignment and spread exact fp16 vector audit')
    path = OUT / 'audit.json'
    if path.exists():
        assert json.loads(path.read_text()) == report
    else:
        path.write_text(json.dumps(report, indent=2) + '\n')
    print('all-atom region-first geometry audit PASS', m, flush=True)


if __name__ == '__main__':
    main()
