"""Read the frozen four-view Biel content control, preserving source precision.

This is the October Q64 exterior-cell mean, not a Step 9 configuration descriptor.
The support phase never opens feature members. The values phase requires a frozen
protocol and reads only y_img members from already certified train/val chunks.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import time
import zipfile

import numpy as np
import pandas as pd


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''): h.update(b)
    return h.hexdigest()


def run(candidates, cache, output, phase, protocol=None, support=None):
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((cache / 'manifest.json').read_text())
    if manifest['status'] != 'complete' or manifest['outer_test_rows_read'] != 0:
        raise ValueError('expected completed train/val-only frozen cache')
    if phase == 'values':
        if not protocol or not support: raise ValueError('frozen protocol and support required')
        contract = json.loads(protocol.read_text())
        if contract.get('status') != 'frozen_before_features': raise ValueError('protocol not frozen')
        table = pd.read_parquet(support)
    else:
        table = pd.read_parquet(candidates)
        table = table[table.provider.eq('google')].sort_values('parent_key').reset_index(drop=True)
    if table.parent_key.duplicated().any(): raise ValueError('duplicate parent')
    rows = np.array([json.loads(s) for s in table.partition_global_indices_json], np.int64)
    if rows.shape != (len(table), 4) or len(np.unique(rows)) != rows.size:
        raise ValueError('four distinct unique rows required')
    wanted = {int(row): (i, j) for i, rr in enumerate(rows) for j, row in enumerate(rr)}
    found = np.zeros(rows.shape, bool)
    counts = np.zeros(rows.shape, np.int16)
    exterior = np.zeros(rows.shape, np.int16)
    means = np.zeros((len(table), 4, 1024), np.float64) if phase == 'values' else None
    member_receipts = []
    total_compressed = 0
    total_uncompressed = 0
    for entry in manifest['chunks']:
        p = cache / 'chunks' / f"{entry['index']:05d}.npz"
        names = ['rows.npy']
        with np.load(p, allow_pickle=False) as arrays:
            rr = arrays['rows']
            if hashlib.sha256(np.ascontiguousarray(rr).tobytes()).hexdigest() != entry['rows_sha256']:
                raise ValueError(f'row identity mismatch: {p}')
            selected = [(n, wanted[int(row)]) for n, row in enumerate(rr) if int(row) in wanted]
            if selected:
                if phase == 'support':
                    names += ['cells_ok.npy', 'exterior.npy']
                    ok = arrays['cells_ok']; ext = arrays['exterior']
                    for n, (i, j) in selected:
                        counts[i, j] = int(ok[n].sum()); exterior[i, j] = int(ext[n])
                else:
                    names += ['y_img.npy']
                    y = arrays['y_img']
                    if y.dtype != np.float16 or y.shape != (len(rr), 1024):
                        raise ValueError('stored content precision or shape changed')
                    for n, (i, j) in selected: means[i, j] = y[n].astype(np.float64)
                for _, (i, j) in selected:
                    if found[i, j]: raise ValueError('row found in multiple chunks')
                    found[i, j] = True
        with zipfile.ZipFile(p) as archive:
            members = []
            for name in names:
                z = archive.getinfo(name)
                total_compressed += z.compress_size; total_uncompressed += z.file_size
                members.append(dict(name=name, compressed=z.compress_size, uncompressed=z.file_size, crc32=z.CRC))
        member_receipts.append(dict(path=str(p.resolve()), source_payload_sha256=entry['payload_sha256'],
                                    selected_rows=len(selected), members=members))
    if not found.all(): raise ValueError('candidate row absent from certified cache')
    if phase == 'support':
        table['cells_ok_by_face_json'] = [json.dumps(v.tolist()) for v in counts]
        table['exterior_by_face_json'] = [json.dumps(v.tolist()) for v in exterior]
        table['eligible_content'] = (counts == 64).all(1) & (exterior >= 64).all(1)
        table['tunnel_free_certified'] = False
        table.to_parquet(output / 'support.parquet', index=False)
        result = dict(eligible_parents=int(table.eligible_content.sum()),
                      eligible_core=int((table.eligible_content & table.region.eq('core')).sum()),
                      rejected_insufficient_exterior=int((~table.eligible_content).sum()),
                      minimum_valid_cells=int(counts.min()), minimum_exterior_cells=int(exterior.min()))
    else:
        if not np.isfinite(means).all(): raise ValueError('nonfinite saved content')
        # Average exactly the four saved means; no normalization or fitted map.
        y = means.mean(axis=1, dtype=np.float64)
        np.save(output / 'content.npy', y)
        table[['parent_key', 'eligible_content']].to_parquet(output / 'index.parquet', index=False)
        saved = means.astype(np.float16)
        above = np.nextafter(saved, np.float16(np.inf)).astype(np.float64)
        below = np.nextafter(saved, np.float16(-np.inf)).astype(np.float64)
        half_ulp = 0.5 * np.maximum(above - means, means - below)
        rounding = np.linalg.norm(half_ulp.mean(axis=1), axis=1)
        np.save(output / 'rounding_l2_bounds.npy', rounding)
        # Worst case per-coordinate rounding for unit-vector means stored float16:
        # |coordinate|<=1, max round-to-nearest error <=2^-12. Averaging four
        # faces preserves this conservative bound; 1024D L2 error <=1/128.
        result = dict(shape=list(y.shape), stored_source_dtype='float16', output_dtype='float64',
                      panorama_l2_rounding_bound=32 * 2**-12,
                      paired_energy_delta_rounding_bound=8 * 32 * 2**-12,
                      value_specific_max_panorama_rounding_l2=float(rounding.max()),
                      value_specific_paired_energy_delta_bound=float(6 * rounding.max()),
                      rounding_bound_note='conservative storage-only bound; not upstream feature/crop error',
                      maximum_absolute_saved_coordinate=float(np.abs(means).max()),
                      finite=True, protocol_sha256=sha(protocol), support_sha256=sha(support))
    result.update(schema='biel_four_view_content/1', phase=phase,
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  candidates_sha256=sha(candidates), cache_manifest_sha256=sha(cache/'manifest.json'),
                  code_sha256=sha(Path(__file__)), selected_member_compressed_bytes=total_compressed,
                  selected_member_uncompressed_bytes=total_uncompressed,
                  payload_verification='reused frozen cache certificate; current row hashes and selected-member CRC verified; whole chunk payload not reread',
                  parent_count=len(table), source_row_count=int(rows.size),
                  new_inference=False, new_training=False, outer_test_rows_read=0,
                  support_note='Exterior-cell mask support is not a tunnel/interior exclusion certificate',
                  seconds=time.monotonic()-start, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  chunks=member_receipts)
    result['outputs'] = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in output.iterdir()}
    (output/'receipt.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('chunks','outputs')}, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase', choices=['support','values'])
    ap.add_argument('--candidates',type=Path,required=True)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--protocol',type=Path)
    ap.add_argument('--support',type=Path)
    a=ap.parse_args()
    run(a.candidates,a.cache,a.output,a.phase,a.protocol,a.support)
