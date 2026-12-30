"""Exact-image identity sidecar for the national panorama conditioning roster.

R01 capture_key is the source identity: Google/Apple pano IDs carry their own
prefix and Mapillary panorama source codes 1/2 share ``mapillary:``. The
release capture_id is the byte-order rank of this key. R04 group_id is a
broader dependence component and is retained only as a conservative donor
exclusion, never used to merge separately recorded images or dates.

This program reads selected capture metadata columns only. No score row or
geographic place prediction is opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


RELEASE = Path('/media/jubooz/EXTERNAL_1/mlaxes_local2048_release_20261007/release')
SOURCE = RELEASE / 'places/capture_locations.parquet'
PLACES = RELEASE / 'places/places.json'
ROOT = Path('/media/jubooz/EXTERNAL_2/landscape_qualification_20261223/codex/'
            'national_network_conditioning_20261230')
CATALOG = ROOT / 'catalog/catalog.parquet'
OUTPUT = ROOT / 'identity'
SOURCE_COLUMNS = ('capture_id', 'capture_key', 'source_code', 'group_id', 'capture_track')
CATALOG_COLUMNS = ('capture_id', 'source_code', 'group_id', 'capture_track',
                   'score_access', 'fit_context_access')
PREFIX = {0: 'google:', 1: 'mapillary:', 2: 'mapillary:', 3: 'apple:'}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def source_selected(source, catalog_ids):
    """Select exact catalog IDs from source row groups without a full-row scan."""
    parquet = pq.ParquetFile(source)
    pieces = []
    compressed = 0
    for group in range(parquet.metadata.num_row_groups):
        for name in SOURCE_COLUMNS:
            col = parquet.schema.names.index(name)
            compressed += parquet.metadata.row_group(group).column(col).total_compressed_size
        block = parquet.read_row_group(group, columns=list(SOURCE_COLUMNS))
        source_ids = block['capture_id'].to_numpy()
        if len(source_ids) == 0 or np.any(np.diff(source_ids) <= 0):
            raise ValueError(f'Source capture IDs not strictly ascending in group {group}')
        left, right = np.searchsorted(catalog_ids, [source_ids[0], source_ids[-1] + 1])
        if left == right:
            continue
        positions = np.searchsorted(source_ids, catalog_ids[left:right])
        if np.any(positions == len(source_ids)) or not np.array_equal(
                source_ids[positions], catalog_ids[left:right]):
            raise ValueError(f'Catalog IDs absent from observed source group {group}')
        rows = pa.array(positions)
        pieces.append(block.take(rows))
    if not pieces:
        raise ValueError('Catalog has no IDs in source')
    selected = pa.concat_tables(pieces).combine_chunks()
    if not np.array_equal(selected['capture_id'].to_numpy(), catalog_ids):
        raise ValueError('Catalog IDs do not bind selected source rows')
    return selected, compressed


def build_identity(catalog: pa.Table, source: pa.Table):
    """Return a row-aligned identity table and exact alias/dependence counts."""
    ids = catalog['capture_id'].to_numpy().astype(np.int64, copy=False)
    if ids.ndim != 1 or not len(ids) or np.any(np.diff(ids) <= 0):
        raise ValueError('Catalog capture IDs must be nonempty and strictly ascending')
    for name in ('capture_id', 'source_code', 'group_id', 'capture_track'):
        if not np.array_equal(catalog[name].to_numpy(), source[name].to_numpy()):
            raise ValueError(f'Catalog/source mismatch: {name}')
    track = catalog['capture_track'].to_numpy()
    score_access = catalog['score_access'].to_numpy()
    fit_access = catalog['fit_context_access'].to_numpy()
    if not np.all(np.isin(track, [0, 1, 2, 3])):
        raise ValueError('Invalid capture track')
    if not np.array_equal(score_access, track != 3) or not np.array_equal(fit_access, track == 0):
        raise ValueError('Access flags differ from the national track rules')
    code = catalog['source_code'].to_numpy()
    keys = source['capture_key'].combine_chunks()
    if keys.null_count:
        raise ValueError('Null capture key')
    for code_value, prefix in PREFIX.items():
        mask = code == code_value
        actual = pc.starts_with(keys, prefix).to_numpy(zero_copy_only=False)
        if not np.all(actual[mask]):
            raise ValueError(f'R01 capture key prefix differs for source {code_value}')
    if not np.all(np.isin(code, list(PREFIX))):
        raise ValueError('Non-panorama source in catalog')

    # Arrow dictionary codes group the same exact image, even if a future
    # source unexpectedly contains more than one capture_id per R01 key.
    encoded = pc.dictionary_encode(keys)
    alias = encoded.indices.to_numpy().astype(np.int64, copy=False)
    n_alias = len(encoded.dictionary)
    sizes = np.bincount(alias, minlength=n_alias)
    representative = np.full(n_alias, np.iinfo(np.int64).max, np.int64)
    np.minimum.at(representative, alias, ids)
    protected = np.zeros(n_alias, np.int8)
    np.maximum.at(protected, alias, (track == 3).astype(np.int8))
    alias_representative = representative[alias]
    alias_size = sizes[alias].astype(np.int32)
    alias_has_test = protected[alias].astype(bool)

    # The broader dependence group is never an identity collapse, but a fit
    # donor cannot include a catalog component touching protected test.
    groups, group_inverse = np.unique(catalog['group_id'].to_numpy(), return_inverse=True)
    group_test = np.zeros(len(groups), np.int8)
    np.maximum.at(group_test, group_inverse, (track == 3).astype(np.int8))
    group_has_test = group_test[group_inverse].astype(bool)
    donor_fit = fit_access & ~alias_has_test & ~group_has_test
    sidecar = pa.table({
        'capture_id': ids,
        'identity_key': keys,
        'identity_representative_capture_id': alias_representative,
        'identity_member_count': alias_size,
        'identity_has_protected_test': alias_has_test,
        'group_id': catalog['group_id'],
        'group_has_protected_test': group_has_test,
        'source_code': catalog['source_code'],
        'capture_track': catalog['capture_track'],
        'score_access': score_access,
        'fit_context_access': fit_access,
        'donor_fit_eligible': donor_fit,
    })
    counts = {
        'catalog_rows': len(ids),
        'unique_exact_identity_keys': int(n_alias),
        'multi_capture_identity_keys': int(np.count_nonzero(sizes > 1)),
        'rows_in_multi_capture_identity': int(sizes[sizes > 1].sum()),
        'exact_identity_keys_touching_test': int(np.count_nonzero(protected)),
        'non_test_rows_in_test_identity': int(np.count_nonzero((track != 3) & alias_has_test)),
        'dependence_groups': int(len(groups)),
        'non_test_rows_in_test_dependence_group': int(np.count_nonzero((track != 3) & group_has_test)),
        'fit_context_access_rows': int(np.count_nonzero(fit_access)),
        'donor_fit_eligible_rows': int(np.count_nonzero(donor_fit)),
        'protected_test_rows': int(np.count_nonzero(track == 3)),
    }
    return sidecar, counts


def run(source=SOURCE, catalog=CATALOG, output=OUTPUT):
    start = time.monotonic()
    source, catalog, output = Path(source), Path(catalog), Path(output)
    if json.loads(PLACES.read_text())['metadata'] != str(source):
        raise ValueError('Source is not the release-bound capture metadata')
    roster = pq.read_table(catalog, columns=list(CATALOG_COLUMNS))
    selected, compressed_bytes = source_selected(source, roster['capture_id'].to_numpy())
    sidecar, counts = build_identity(roster, selected)

    # Hash the exact source column values consumed, in a deterministic Arrow
    # IPC encoding; this is explicitly not a whole-file SHA of the 1.18 GB file.
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, selected.schema) as writer:
        writer.write_table(selected)
    selected_sha = hashlib.sha256(sink.getvalue().to_pybytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'national_identity.parquet'
    temporary = destination.with_suffix('.tmp')
    pq.write_table(sidecar, temporary, compression='zstd')
    os.replace(temporary, destination)
    receipt = {
        'schema': 'national_network_exact_identity/1',
        'identity_rule': 'R01 exact capture_key; same key only, no coordinate/occasion merger',
        'mapillary_family_rule': 'source codes 1 and 2 share mapillary: prefix',
        'dependence_rule': 'R04 group_id retained separately; group touching test excluded from fit donors',
        'source_path': str(source), 'source_size_bytes': source.stat().st_size,
        'source_mtime_ns': source.stat().st_mtime_ns,
        'source_selected_columns': list(SOURCE_COLUMNS),
        'source_selected_columns_ipc_sha256': selected_sha,
        'source_selected_compressed_bytes': compressed_bytes,
        'catalog_path': str(catalog), 'catalog_sha256': sha256(catalog),
        'release_places_manifest': str(PLACES), 'release_places_manifest_sha256': sha256(PLACES),
        'output_path': str(destination), 'output_sha256': sha256(destination),
        'counts': counts, 'elapsed_seconds': round(time.monotonic()-start, 3),
        'score_rows_read': 0,
    }
    temp = output / 'receipt.json.tmp'
    temp.write_text(json.dumps(receipt, indent=2, sort_keys=True)+'\n')
    os.replace(temp, output / 'receipt.json')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--catalog', type=Path, default=CATALOG)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = run(args.source, args.catalog, args.output)
    print(json.dumps({'counts': result['counts'], 'elapsed_seconds': result['elapsed_seconds']}))
