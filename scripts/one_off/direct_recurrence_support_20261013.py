#!/usr/bin/env python3
"""Exact retained-footprint diagnostics for selected frozen-model capture IDs.

Reads existing ledgers and masks only. It does not score, filter, reweight or
change any profile. A capture profile is the mean of its supported canonical
views, so support is reported over those views and, separately, all canonical
views. Pixel-grid frequencies do not merge different camera directions into a
geographic footprint. Uint64 masks are hexadecimal strings for lossless JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[2]
REL = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007')
SOURCES = ['google', 'mapillary_pano', 'mapillary_pano_ch', 'apple', 'commons',
           'flickr', 'mapillary_sequence', 'mapillary_expansion']
FAMILIES = ['google', 'mapillary', 'mapillary', 'apple', 'commons', 'flickr',
            'mapillary', 'mapillary']
STRATA = ['verified_sequence', 'pair_only', 'parent_only', 'image_fallback']
STATUS = ['supported', 'fully_masked', 'no_patch_data', 'all_zero_code']
M64 = (1 << 64) - 1


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def stat_record(path):
    p = Path(path)
    s = p.stat()
    return dict(path=str(p), bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def check_bound(identity):
    actual = stat_record(identity['path'])
    if any(actual[k] != identity[k] for k in ['bytes', 'mtime_ns']):
        raise ValueError(f'Previously bound mask input changed: {identity["path"]}')


def _cells(bits):
    return [c for c in range(64) if (int(bits) >> c) & 1]


def _summarize(meta, rows):
    """Pure reducer; IDs and mask values have already been checked."""
    supported = [v for v in rows if int(v['n_usable']) > 0]
    if len(rows) != int(meta['n_canonical_views']):
        raise ValueError(f'Canonical-view count differs for capture {meta["capture_id"]}')
    if len(supported) != int(meta['n_supported_views']):
        raise ValueError(f'Supported-view count differs for capture {meta["capture_id"]}')
    counts = [int(v['n_usable']) for v in supported]
    footprint = np.zeros(64, dtype=np.int64)
    view_rows = []
    for v in rows:
        use, retained, zero = (int(v[k]) for k in ['usable_bits', 'retained_bits', 'zero_code_bits'])
        if use != (retained & (M64 ^ zero)) or use.bit_count() != int(v['n_usable']):
            raise ValueError(f'Inconsistent usable mask at global_index {v["global_index"]}')
        if retained.bit_count() != int(v['n_retained']):
            raise ValueError(f'Inconsistent retained count at global_index {v["global_index"]}')
        cells = _cells(use)
        if cells:
            footprint[cells] += 1
        view_rows.append(dict(global_index=int(v['global_index']), view_slot=v['view_slot'],
            n_usable=int(v['n_usable']), n_retained=int(v['n_retained']),
            usable_fraction=int(v['n_usable']) / 64, retained_fraction=int(v['n_retained']) / 64,
            support_status=STATUS[int(v['support_status'])],
            usable_bits_hex=f'{use:016x}', retained_bits_hex=f'{retained:016x}',
            zero_code_bits_hex=f'{zero:016x}', usable_cells=cells,
            intact=bool(v['intact']), included_in_capture_score=bool(cells)))
    code = int(meta['source_code'])
    out = dict(meta)
    sequence = str(meta.get('sequence_id') or '')
    verified = int(meta['identity_stratum']) == 0 and sequence not in ['', '-1', '0', 'None', 'nan']
    out.update(source=SOURCES[code], source_family=FAMILIES[code],
        identity_stratum_name=STRATA[int(meta['identity_stratum'])],
        independent_support_eligible=verified and int(meta['group_id']) >= 0,
        supported_cell_count=sum(counts),
        supported_cell_fraction=sum(counts) / (64 * len(supported)) if supported else None,
        canonical_cell_fraction=sum(counts) / (64 * len(rows)) if rows else None,
        supported_view_fraction=len(supported) / len(rows) if rows else None,
        min_supported_view_cells=min(counts) if counts else None,
        max_supported_view_cells=max(counts) if counts else None,
        intact_supported_views=sum(c == 64 for c in counts),
        footprint_supported_view_counts=footprint.tolist(),
        footprint_supported_view_fractions=(footprint / len(supported)).tolist() if supported else None,
        views=view_rows)
    return out


def capture_support(capture_ids, release=REL, verify_mask=True):
    """Return selected exact capture masks, support fractions and provenance."""
    started = time.monotonic()
    release = Path(release)
    ids = sorted(set(int(i) for i in capture_ids))
    if not ids or ids[0] < 0:
        raise ValueError('Expected at least one nonnegative capture ID')
    pa.set_cpu_count(min(4, os.cpu_count() or 1))
    pa.set_io_thread_count(2)
    columns = ['capture_id', 'capture_key', 'source_code', 'group_id', 'identity_stratum',
               'sequence_id', 'creator_id', 'n_rows', 'n_canonical_views', 'n_supported_views',
               'capture_supported', 'capture_e', 'capture_n', 'coord_basis', 'coord_version']
    meta_path = release / 'captures.parquet'
    row_path = release / 'rows.parquet'
    inputs_path = release / 'inputs.json'
    meta = ds.dataset(meta_path).to_table(columns=columns,
        filter=ds.field('capture_id').isin(ids)).to_pylist()
    if sorted(m['capture_id'] for m in meta) != ids:
        raise ValueError('Capture IDs are missing or duplicated in the authoritative ledger')
    row_columns = ['capture_id', 'global_index', 'canonical_row', 'row_role', 'view_slot',
                   'retained_bits', 'zero_code_bits', 'usable_bits', 'n_usable',
                   'n_retained', 'support_status', 'intact']
    rows = ds.dataset(row_path).to_table(columns=row_columns,
        filter=ds.field('capture_id').isin(ids) & (ds.field('row_role') == 0)).to_pylist()
    if any(r['global_index'] != r['canonical_row'] for r in rows):
        raise ValueError('Canonical row role and canonical_row disagree')
    if len({r['global_index'] for r in rows}) != len(rows):
        raise ValueError('Duplicated canonical global_index')
    view_path = release / 'views.parquet'
    views = ds.dataset(view_path).to_table(columns=['global_index', 'capture_id', 'n_usable', 'usable_bits'],
        filter=ds.field('capture_id').isin(ids)).to_pylist()
    support_tuple = lambda r: (int(r['global_index']), int(r['capture_id']), int(r['n_usable']), int(r['usable_bits']))
    if sorted(map(support_tuple, views)) != sorted(support_tuple(r) for r in rows if r['n_usable'] > 0):
        raise ValueError('Canonical supported rows differ from model view ledger')
    inputs = json.loads(inputs_path.read_text())
    checks = dict(canonical_identity=True, mask_original_selected_values=False,
                  usable_equals_retained_minus_zero=True, capture_counts=True, model_view_ledger=True)
    if verify_mask:
        check_bound(inputs['primary_bits'])
        primary = np.load(inputs['primary_bits']['path'], mmap_mode='r')
        for r in rows:
            if int(primary[r['global_index']]) != int(r['retained_bits']):
                raise ValueError(f'Ledger differs from original mask at {r["global_index"]}')
        checks['mask_original_selected_values'] = True
    by_capture = {cid: [] for cid in ids}
    for r in rows:
        by_capture[r['capture_id']].append(r)
    result = [_summarize(m, sorted(by_capture[m['capture_id']], key=lambda r: r['global_index']))
              for m in sorted(meta, key=lambda m: m['capture_id'])]
    selected_bytes = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return dict(schema='direct-recurrence-selected-capture-support-v1', complete=True,
        count=len(result), captures=result, selected_records_sha256=hashlib.sha256(selected_bytes).hexdigest(),
        provenance=dict(release=str(release), rows=stat_record(row_path), captures=stat_record(meta_path), views=stat_record(view_path),
            inputs=dict(**stat_record(inputs_path), sha256=sha(inputs_path)),
            mask={k: inputs[k] for k in ['primary_bits', 'invalid_bits', 'mask_contract', 'mask_complete']},
            producer=dict(path=str(Path(__file__)), sha256=sha(__file__))),
        checks=checks,
        definitions=dict(supported_cell_fraction='Usable cells / (64 × supported canonical views), matching equal-view capture scoring.',
            canonical_cell_fraction='Usable cells / (64 × all canonical views), including unsupported views.',
            footprint='64 camera-relative original-cell frequencies across supported views; cell c has row c//8 and column c%8. Different camera directions remain separate in views.',
            limits='Coverage describes observed support, not score uncertainty or semantic quality. Known dependence groups are not proof of independence for unresolved acquisition identities.'),
        seconds=time.monotonic() - started)


def _query_ids(value):
    if isinstance(value, list):
        return [int(v['capture_id']) if isinstance(v, dict) else int(v) for v in value]
    for k in ['capture_ids', 'query_ids', 'query_metadata', 'queries', 'captures']:
        if isinstance(value.get(k), list):
            return _query_ids(value[k])
    raise ValueError('Query JSON must contain capture_ids, query_ids, query_metadata or queries list')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query', type=Path, help='JSON query IDs or metadata')
    parser.add_argument('--ids', type=int, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--release', type=Path, default=REL)
    args = parser.parse_args()
    if bool(args.query) == bool(args.ids):
        parser.error('Use exactly one of --query and --ids')
    ids = _query_ids(json.loads(args.query.read_text())) if args.query else args.ids
    result = capture_support(ids, args.release)
    if args.query:
        result['query_identity'] = dict(**stat_record(args.query), sha256=sha(args.query))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(args.out.suffix + '.tmp')
    temp.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
    os.replace(temp, args.out)
    print(json.dumps(dict(output=str(args.out), captures=result['count'], seconds=result['seconds'], checks=result['checks'])))


if __name__ == '__main__':
    main()
